"""Scene source training with resumable source-validation scheduling."""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[2]
BASIC = ROOT / "third_party" / "BasicIRSTD"
sys.path.insert(0, str(BASIC))

from dataset import TestSetLoader, TrainSetLoader  # noqa: E402
from net import Net  # noqa: E402


def build_training_model(model_name: str) -> torch.nn.Module:
    """Build a source detector while preserving its deployable state keys."""
    if model_name != "SCTransNet":
        return Net(model_name, mode="train")
    from exp.model_zoo import _load_from_file
    from exp.sctrans_compat import ensure_ml_collections

    ensure_ml_collections()
    sctrans_dir = ROOT / "third_party" / "SCTransNet"
    module = _load_from_file(
        "sct_train_net",
        str(sctrans_dir / "model" / "SCTransNet.py"),
        extra_path=str(sctrans_dir),
    )
    return module.SCTransNet(
        module.get_CTranS_config(), mode="train", deepsuper=True,
    )


def training_loss(
    net: torch.nn.Module,
    prediction,
    mask: torch.Tensor,
    model_name: str,
) -> torch.Tensor:
    if model_name != "SCTransNet":
        return net.loss(prediction, mask)
    outputs = prediction if isinstance(prediction, (list, tuple)) else (prediction,)
    # Match the official SCTransNet recipe: sum BCE over all six deep outputs.
    return sum(F.binary_cross_entropy(output, mask) for output in outputs)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ThermalGuard:
    def __init__(self, gpu_index: int, pause_at: int, resume_at: int) -> None:
        self.gpu_index = gpu_index
        self.pause_at = pause_at
        self.resume_at = resume_at
        self.warned = False

    def temperature(self) -> int | None:
        try:
            output = subprocess.check_output(
                [
                    "nvidia-smi", f"--id={self.gpu_index}",
                    "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=5,
            )
            return int(output.strip().splitlines()[0])
        except Exception as error:
            if not self.warned:
                print(f"thermal_guard unavailable: {error}", flush=True)
                self.warned = True
            return None

    def wait_if_hot(self) -> None:
        temperature = self.temperature()
        if temperature is None or temperature < self.pause_at:
            return
        print(
            f"thermal_guard pause: GPU{self.gpu_index}={temperature}C "
            f"(resume <= {self.resume_at}C)",
            flush=True,
        )
        while temperature is not None and temperature > self.resume_at:
            time.sleep(15)
            temperature = self.temperature()
            print(f"thermal_guard cooling: {temperature}C", flush=True)
        print("thermal_guard resume", flush=True)


@torch.no_grad()
def validate(
    net: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    guard: ThermalGuard,
    threshold: float,
    thermal_check_interval: int,
    model_name: str,
) -> dict[str, float]:
    net.eval()
    intersection = union = 0.0
    niou_sum = 0.0
    niou_count = 0
    losses = []
    for index, (image, mask, size, _) in enumerate(loader):
        image = image.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        prediction = net(image)
        losses.append(float(training_loss(
            net, prediction, mask, model_name,
        ).detach().cpu()))
        evaluated_prediction = (
            prediction[-1]
            if isinstance(prediction, (list, tuple))
            else prediction
        )
        height, width = int(size[0]), int(size[1])
        pred = evaluated_prediction[0, 0, :height, :width] > threshold
        target = mask[0, 0, :height, :width] > 0.5
        item_intersection = float((pred & target).sum())
        item_union = float((pred | target).sum())
        intersection += item_intersection
        union += item_union
        if item_union > 0:
            niou_sum += item_intersection / item_union
            niou_count += 1
        if (index + 1) % max(int(thermal_check_interval), 1) == 0:
            guard.wait_if_hot()
    net.train()
    return {
        "loss": float(np.mean(losses)),
        "iou": intersection / max(union, 1.0),
        "niou": niou_sum / max(niou_count, 1),
    }


def save_checkpoint(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--dataset-name", default="IRDST-N1-FRAME80-V3")
    parser.add_argument(
        "--model", choices=("ACM", "DNANet", "SCTransNet"), default="ACM"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mean", type=float, required=True)
    parser.add_argument("--std", type=float, required=True)
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-epochs", type=int, default=300)
    parser.add_argument("--min-epochs", type=int, default=50)
    parser.add_argument("--eval-interval", type=int, default=5)
    parser.add_argument("--early-stop-patience", type=int, default=6)
    parser.add_argument("--min-delta", type=float, default=0.001)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument(
        "--optimizer", choices=("auto", "Adam", "Adagrad"), default="auto"
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--physical-gpu-index", type=int, default=1)
    parser.add_argument("--pause-temperature", type=int, default=78)
    parser.add_argument("--resume-temperature", type=int, default=70)
    parser.add_argument("--thermal-check-interval", type=int, default=100)
    parser.add_argument("--epoch-cooldown-seconds", type=float, default=3.0)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda:0")
    normalization = {"mean": args.mean, "std": args.std}
    train_set = TrainSetLoader(
        str(args.dataset_dir), args.dataset_name, args.patch_size, normalization,
    )
    val_set = TestSetLoader(
        str(args.dataset_dir), args.dataset_name, args.dataset_name, normalization,
    )
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
        pin_memory=True, drop_last=True, persistent_workers=args.workers > 0,
    )
    val_loader = DataLoader(
        val_set, batch_size=1, shuffle=False, num_workers=args.workers,
        pin_memory=True, persistent_workers=args.workers > 0,
    )
    net = build_training_model(args.model).to(device)
    optimizer_name = (
        ("Adagrad" if args.model == "DNANet" else "Adam")
        if args.optimizer == "auto"
        else args.optimizer
    )
    learning_rate = (
        (0.05 if optimizer_name == "Adagrad" else 5e-4)
        if args.learning_rate is None
        else args.learning_rate
    )
    if optimizer_name == "Adagrad":
        optimizer = torch.optim.Adagrad(
            net.parameters(), lr=learning_rate
        )
    else:
        optimizer = torch.optim.Adam(
            net.parameters(), lr=learning_rate
        )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
        min_lr=1e-5 if optimizer_name == "Adagrad" else 1e-6,
    )
    guard = ThermalGuard(
        args.physical_gpu_index, args.pause_temperature, args.resume_temperature,
    )
    start_epoch = 1
    best_iou = -1.0
    best_epoch = 0
    bad_evaluations = 0
    history: list[dict] = []
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        net.load_state_dict(checkpoint["state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])
        if "rng_state" in checkpoint:
            random.setstate(checkpoint["rng_state"]["python"])
            np.random.set_state(checkpoint["rng_state"]["numpy"])
            torch.set_rng_state(checkpoint["rng_state"]["torch"].cpu())
            torch.cuda.set_rng_state_all([v.cpu() for v in checkpoint["rng_state"]["cuda"]])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_iou = float(checkpoint.get("best_iou", -1.0))
        best_epoch = int(checkpoint.get("best_epoch", 0))
        bad_evaluations = int(checkpoint.get("bad_evaluations", 0))
        history = checkpoint.get("history", [])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "train_config.json").write_text(
        json.dumps(vars(args), default=str, indent=2) + "\n",
    )
    print(
        f"model={args.model} train={len(train_set)} val={len(val_set)} "
        f"patch={args.patch_size} batch={args.batch_size} "
        f"optimizer={optimizer_name} lr={learning_rate} "
        f"max_epochs={args.max_epochs}",
        flush=True,
    )
    print(
        f"thermal_guard GPU{args.physical_gpu_index}: pause={args.pause_temperature}C "
        f"resume={args.resume_temperature}C initial={guard.temperature()}C",
        flush=True,
    )

    for epoch in range(start_epoch, args.max_epochs + 1):
        net.train()
        epoch_losses = []
        started = time.time()
        for iteration, (image, mask) in enumerate(train_loader, start=1):
            image = image.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            prediction = net(image)
            loss = training_loss(net, prediction, mask, args.model)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.detach().cpu()))
            if iteration % args.thermal_check_interval == 0:
                guard.wait_if_hot()
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(epoch_losses)),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "seconds": time.time() - started,
            "temperature_c": guard.temperature(),
        }
        should_validate = epoch % args.eval_interval == 0 or epoch == args.max_epochs
        if should_validate:
            metrics = validate(
                net,
                val_loader,
                device,
                guard,
                args.threshold,
                args.thermal_check_interval,
                args.model,
            )
            guard.wait_if_hot()
            row["validation"] = metrics
            scheduler.step(metrics["iou"])
            improved = metrics["iou"] > best_iou + args.min_delta
            if improved:
                best_iou = metrics["iou"]
                best_epoch = epoch
                bad_evaluations = 0
            else:
                bad_evaluations += 1
            state = {
                "epoch": epoch,
                "state_dict": net.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "rng_state": {"python": random.getstate(), "numpy": np.random.get_state(),
                              "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()},
                "best_iou": best_iou,
                "best_epoch": best_epoch,
                "bad_evaluations": bad_evaluations,
                "history": history + [row],
                "normalization": normalization,
                "dataset_name": args.dataset_name,
                "model": args.model,
            }
            save_checkpoint(
                args.output_dir / f"{args.model}_last.pth.tar", state
            )
            if improved:
                save_checkpoint(
                    args.output_dir / f"{args.model}_best.pth.tar", state
                )
            print(
                f"epoch={epoch:03d} loss={row['train_loss']:.6f} "
                f"val_iou={metrics['iou']:.6f} val_niou={metrics['niou']:.6f} "
                f"best={best_iou:.6f}@{best_epoch} bad={bad_evaluations}/"
                f"{args.early_stop_patience} temp={row['temperature_c']}C",
                flush=True,
            )
        else:
            print(
                f"epoch={epoch:03d} loss={row['train_loss']:.6f} "
                f"lr={row['lr']:.2e} temp={row['temperature_c']}C "
                f"seconds={row['seconds']:.1f}",
                flush=True,
            )
        history.append(row)
        (args.output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        if (
            should_validate
            and epoch >= args.min_epochs
            and bad_evaluations >= args.early_stop_patience
        ):
            print(f"early_stop epoch={epoch} best={best_iou:.6f}@{best_epoch}", flush=True)
            break
        if args.epoch_cooldown_seconds > 0:
            time.sleep(args.epoch_cooldown_seconds)

    summary = {
        "status": "complete",
        "model": args.model,
        "optimizer": optimizer_name,
        "learning_rate": learning_rate,
        "best_epoch": best_epoch,
        "best_iou_at_0.5": best_iou,
        "last_epoch": history[-1]["epoch"],
        "early_stopped": history[-1]["epoch"] < args.max_epochs,
        "best_checkpoint": str(
            args.output_dir / f"{args.model}_best.pth.tar"
        ),
    }
    (args.output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
    )
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
