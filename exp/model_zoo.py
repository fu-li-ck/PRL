from __future__ import annotations

import os, sys, importlib.util, types

import numpy as np, torch, torch.nn as nn

from PIL import Image

def _load_from_file(mod_name, file_path, extra_path=None):
    """Import a module by file path under a unique name (avoids the `model`
    package-name collision between BasicIRSTD / MSHNet / SCTransNet)."""
    if extra_path and extra_path not in sys.path:
        sys.path.insert(0, extra_path)
    spec = importlib.util.spec_from_file_location(mod_name, file_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BID = os.path.join(ROOT, "third_party", "BasicIRSTD")

MSHNET_DIR = os.path.join(ROOT, "third_party", "MSHNet")

SCTRANS_DIR = os.path.join(ROOT, "third_party", "SCTransNet")

PINDGA_DIR = os.path.join(ROOT, "third_party", "PIN-DGA")

BASICIRSTD_MODELS = {"ACM", "DNANet", "UIUNet", "ISNet", "RDIAN", "ISTDU-Net",
                     "ResUNet", "U-Net", "ALCNet", "RISTDnet"}

IMAGENET_MEAN = (0.485, 0.456, 0.406)

IMAGENET_STD = (0.229, 0.224, 0.225)

def kind_of(model_name):
    if model_name in BASICIRSTD_MODELS:
        return "basic"
    if model_name == "MSHNet":
        return "mshnet"
    if model_name == "SCTransNet":
        return "sctrans"
    if model_name == "PINDGAYNet":
        return "pin_dga"
    raise ValueError(f"unknown model {model_name}")

class Wrapped(nn.Module):
    """Normalises every backbone to a (0,1) probability map output."""
    def __init__(self, core, kind):
        super().__init__()
        self.core, self.kind = core, kind

    def forward(self, x):
        if self.kind == "basic":
            return self.core(x)                       # already sigmoid
        if self.kind == "mshnet":
            _, out = self.core(x, False)              # (masks, logits)
            return out.sigmoid()
        if self.kind == "sctrans":
            out = self.core(x)
            if isinstance(out, (list, tuple)):
                out = out[-1]
            return out if out.min() >= 0 and out.max() <= 1 else out.sigmoid()
        if self.kind == "pin_dga":
            out = self.core(x)
            if isinstance(out, (list, tuple)):
                out = out[0]
            return out.sigmoid()
        raise ValueError(self.kind)

    def recover_raw_input(self, x, source_mean, source_std):
        """Invert model-specific normalization to a grayscale raw batch.

        This keeps physical TTA components independent from the detector's
        channel count and input normalization.  The returned array has shape
        [B,H,W] in the original 0--255 radiometric scale.
        """
        values = x.detach().float().cpu()
        if self.kind == "mshnet":
            raw = (
                values[:, 0] * IMAGENET_STD[0] + IMAGENET_MEAN[0]
            ) * 255.0
        elif self.kind == "pin_dga":
            raw = values[:, 0] * 255.0
        else:
            raw = values[:, 0] * float(source_std) + float(source_mean)
        return raw.numpy()

    def prepare_raw_input(
        self, raw, source_mean, source_std, device, dtype,
    ):
        """Normalize one grayscale raw frame for this wrapped detector."""
        array = np.asarray(raw, dtype=np.float32)
        if self.kind == "mshnet":
            tensor = torch.from_numpy(array / 255.0)[None, None].repeat(
                1, 3, 1, 1
            )
            for channel in range(3):
                tensor[:, channel].sub_(IMAGENET_MEAN[channel]).div_(
                    IMAGENET_STD[channel]
                )
        elif self.kind == "pin_dga":
            tensor = torch.from_numpy(array / 255.0)[None, None]
        else:
            tensor = torch.from_numpy(
                (array - float(source_mean)) / float(source_std)
            )[None, None]
        return tensor.to(device=device, dtype=dtype)

def build_model(model_name, ckpt, dev="cuda:0"):
    kind = kind_of(model_name)
    if kind == "basic":
        sys.path.insert(0, BID)
        from net import Net
        net = Net(model_name, mode="test")
        sd = torch.load(ckpt, map_location=dev, weights_only=False)["state_dict"]
        net.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()})
    elif kind == "mshnet":
        msh = _load_from_file("msh_net", os.path.join(MSHNET_DIR, "model", "MSHNet.py"))
        net = msh.MSHNet(3)
        sd = torch.load(ckpt, map_location=dev, weights_only=False)["state_dict"]
        net.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()})
    elif kind == "sctrans":
        from exp.sctrans_compat import ensure_ml_collections
        ensure_ml_collections()
        cfgmod = _load_from_file("sct_config", os.path.join(SCTRANS_DIR, "model", "Config.py"))
        sct = _load_from_file("sct_net", os.path.join(SCTRANS_DIR, "model", "SCTransNet.py"),
                              extra_path=SCTRANS_DIR)
        cfg = cfgmod.get_SCTrans_config()
        net = sct.SCTransNet(cfg, mode="test", deepsuper=True)
        ck = torch.load(ckpt, map_location=dev, weights_only=False)
        sd = ck.get("state_dict", ck)
        net.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=False)
    elif kind == "pin_dga":
        # The official release uses absolute ``model.*`` imports but its model
        # folder is a namespace package.  Pin that package name process-locally
        # so an already imported BasicIRSTD ``model`` cannot shadow it.
        if "ptflops" not in sys.modules and importlib.util.find_spec("ptflops") is None:
            stub = types.ModuleType("ptflops")
            stub.get_model_complexity_info = lambda *_a, **_k: (_ for _ in ()).throw(
                RuntimeError("ptflops is unnecessary for PIN-DGA inference")
            )
            sys.modules["ptflops"] = stub
        prior_model_modules = {
            module_name: module
            for module_name, module in list(sys.modules.items())
            if module_name == "model" or module_name.startswith("model.")
        }
        for module_name in prior_model_modules:
            del sys.modules[module_name]
        try:
            package = types.ModuleType("model")
            package.__package__ = "model"
            package.__path__ = [os.path.join(PINDGA_DIR, "model")]
            sys.modules["model"] = package
            pin = _load_from_file(
                "model.model_HoLoCoNet",
                os.path.join(PINDGA_DIR, "model", "model_HoLoCoNet.py"),
                extra_path=PINDGA_DIR,
            )
            net = pin.Y_HoLoCoNet()
        finally:
            for module_name in list(sys.modules):
                if module_name == "model" or module_name.startswith("model."):
                    del sys.modules[module_name]
            sys.modules.update(prior_model_modules)
        sd = torch.load(ckpt, map_location=dev, weights_only=False)
        net.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=True)
    return Wrapped(net, kind).to(dev), kind

def prep_input(raw_u8, kind, src_cfg, SZ):
    """Prepare an input tensor; SZ<=0 preserves aspect ratio and pads to /32."""
    if SZ > 0:
        r = np.array(
            Image.fromarray(raw_u8).resize((SZ, SZ), Image.BILINEAR)
        ).astype(np.float32)
    else:
        r = raw_u8.astype(np.float32)
        height, width = r.shape
        pad_h = (-height) % 32
        pad_w = (-width) % 32
        if pad_h or pad_w:
            r = np.pad(r, ((0, pad_h), (0, pad_w)), mode="constant")
    if kind in {"basic", "sctrans"}:
        img = (r - src_cfg["mean"]) / src_cfg["std"]
        return torch.from_numpy(img)[None].float()                  # [1,SZ,SZ]
    if kind == "pin_dga":
        minimum, maximum = float(r.min()), float(r.max())
        if maximum <= minimum:
            raise ValueError("PIN-DGA per-image normalization received a constant frame")
        img = (r - minimum) / (maximum - minimum)
        return torch.from_numpy(img)[None].float()
    # MSHNet is trained from a three-channel ImageNet-normalised copy.
    t = torch.from_numpy(r / 255.0)[None].repeat(3, 1, 1).float()    # [3,SZ,SZ]
    for c in range(3):
        t[c] = (t[c] - IMAGENET_MEAN[c]) / IMAGENET_STD[c]
    return t
