from __future__ import annotations

from typing import Any, Mapping

import torch

from torch import nn

from thermaltta.components.normalization import BatchNormPolicy, freeze_parameters

from thermaltta.components.parameters import ParameterSnapshot

from thermaltta.contracts import AdaptationSchedule, MethodSpec, ReferenceSpec, TTAOutput

from thermaltta.methods.base import BaseTTAMethod

DGA_SPEC = MethodSpec(
    name="dga_current_batch", version="1.0",
    schedule=AdaptationSchedule("after_update", "before_deployment", "student", True),
    update_scope="bn_stats", forwards_per_frame=3, backwards_per_frame=0,
    state_scopes={"parameters": "stream", "updates": "stream", "singleton": "stream"},
    reporting_name="DGA (PIN off; batch=1 port)",
    reference=ReferenceSpec(
        citation="Chen et al., TGRS 2024, 10.1109/TGRS.2024.3486751",
        implementation="third_party/PIN-DGA/inference.py@19ee94767d1ee2576b72fea5ccead1596893762b",
        equivalence="same-batch schedule; mask-name or all-BN fallback; singleton BN uses source statistics; no PIN",
        locked_parameters={"momentum_scale": 1.0, "layer_filter": "mask"},
    ),
)

def gaussian_discrepancy(mean_a, var_a, mean_b, var_b):
    """Release's Gaussian surrogate JS, NOT exact JS of a Gaussian mixture."""
    for value in (mean_a, var_a, mean_b, var_b):
        if not torch.isfinite(value).all():
            raise FloatingPointError("Non-finite DGA statistics")
    if (var_a <= 0).any() or (var_b <= 0).any():
        raise FloatingPointError("DGA requires strictly positive running variance")
    mean = (mean_a + mean_b) / 2
    var = (var_a + var_b) / 2
    def kl(mu, v):
        return torch.log(torch.sqrt(var) / torch.sqrt(v)) + (v + (mu-mean).square()) / (2*var) - .5
    return (kl(mean_a, var_a) + kl(mean_b, var_b)) / 2

class DGAMethod(BaseTTAMethod):
    def __init__(self, detector, parameters: Mapping[str, Any] | None = None):
        options = dict(parameters or {})
        self.scale = float(options.pop("momentum_scale", 1.0))
        self.layer_filter = str(options.pop("layer_filter", "mask"))
        if options or self.scale < 0 or not torch.isfinite(torch.tensor(self.scale)):
            raise ValueError("Invalid DGA parameters")
        self.bn = {n:m for n,m in detector.module.named_modules() if isinstance(m, nn.BatchNorm2d)}
        if not self.bn:
            raise ValueError("DGA requires BatchNorm2d")
        if any(m.running_mean is None or m.running_var is None for m in self.bn.values()):
            raise ValueError("DGA requires source running statistics")
        self.selected = [n for n in self.bn if self.layer_filter and self.layer_filter in n]
        self.selection = "substring:" + self.layer_filter
        if not self.selected:
            self.selected = list(self.bn)
            self.selection = "fallback_all_bn"
        freeze_parameters(detector.module)
        # Shared batch-one compatibility policy used by BN-adapt/Tent. The
        # release uses batch=6; ACM has pooled [1,C,1,1] BN where no batch-one
        # variance can be estimated. Do not duplicate the image to hide this.
        self.policy = BatchNormPolicy(detector.module, mode="adapt")
        detector.module.eval()
        self.updates = 0
        super().__init__(detector, DGA_SPEC)
        self.seal_initial_state()

    def _capture_payload(self):
        return {"parameters": ParameterSnapshot.capture(self.detector.module), "updates": self.updates,
                "singleton": {"events": self.policy.singleton_fallback_events,
                              "layers": [n for n,m in self.bn.items() if id(m) in self.policy.singleton_fallback_layers]}}

    def _load_payload(self, payload):
        payload["parameters"].restore(self.detector.module)
        self.updates = int(payload["updates"])
        self.policy.singleton_fallback_events = payload["singleton"]["events"]
        self.policy.singleton_fallback_layers = {id(self.bn[n]) for n in payload["singleton"]["layers"]}
        self.detector.module.eval()

    def _train_statistics(self, momentum):
        self.detector.module.train()
        for bn in self.bn.values():
            bn.track_running_stats = True
            bn.momentum = momentum

    @torch.no_grad()
    def adapt_and_predict(self, batch):
        # Reuse the network as a temporary probe, restoring EVERY buffer before
        # adapting. Weights are frozen. This avoids a second detector allocation
        # while preserving the release's three-forward computation and RNG order.
        module = self.detector.module
        saved = {n:b.detach().clone() for n,b in module.named_buffers()}
        reference = {n:(m.running_mean.clone(), m.running_var.clone()) for n,m in self.bn.items()}
        try:
            self._train_statistics(1.0)
            module(batch.image)
            self.detector.forward_count += 1
            values = [gaussian_discrepancy(*reference[n], self.bn[n].running_mean,
                                          self.bn[n].running_var).mean() for n in self.selected]
            discrepancy = float(torch.stack(values).mean())
        finally:
            for n,b in module.named_buffers():
                b.copy_(saved[n])
            module.eval()
        momentum = min(max(self.scale * discrepancy, 0.), 1.)
        self._train_statistics(momentum)
        module(batch.image)
        self.detector.forward_count += 1
        module.eval()
        result = self.detector.infer(batch.image)
        self.updates += 1
        return TTAOutput.from_detector(result, {
            "updates": self.updates, "momentum": momentum,
            "discrepancy": discrepancy, "selected_bn": self.selected,
            "layer_selection": self.selection, "forwards": 3, "backwards": 0,
            "PIN_source_training": False, "schedule": "probe_update_predict_current_frame",
            **self.policy.diagnostics(),
        })

    def close(self):
        self.policy.close()
        super().close()
