from __future__ import annotations

import math, copy

import numpy as np

import torch, torch.nn as nn

import torch.nn.functional as F

LOG2 = math.log(2.0)

def binary_entropy_map(p, eps=1e-6):
    p = p.clamp(eps, 1 - eps)
    return -(p * p.log() + (1 - p) * (1 - p).log())          # [B,1,H,W]

def temp_scale(p, T, eps=1e-6):
    """Temperature-scale a (0,1) prob map: recover logit, divide by T, re-sigmoid.
    T>1 DE-SATURATES (pulls probs toward 0.5) -> non-zero entropy gradient. The 0.5
    decision boundary is invariant to T (logit>0 <=> p>0.5), so binary detections are
    unchanged; only the entropy/gradient magnitude changes. Used for the calibration
    ablation: does de-saturating the source model un-freeze entropy TTA?"""
    if T == 1.0:
        return p
    p = p.clamp(eps, 1 - eps)
    logit = (p / (1 - p)).log()
    return torch.sigmoid(logit / T)

def _tta_temp():
    import os
    return float(os.environ.get("TTA_TEMP", "1.0"))

def per_image_entropy(p):
    return binary_entropy_map(p).flatten(1).mean(1)           # [B]

def configure_entropy_tta_norm(net):
    """Match Tent/EATA/SAR BN statistics with a batch-one safety fallback.

    The reference implementations put the complete model in train mode and
    force every BatchNorm layer to use current-batch statistics by disabling
    its running-statistics buffers.  ACM also contains channel-attention BNs
    whose input is [1,C,1,1]; PyTorch cannot compute a batch variance there.
    We therefore retain a private copy of the source buffers and use it only
    for such singleton calls.  All spatial BN calls still use the official
    current-batch-statistics path, and the fallback never updates the buffers.
    """
    net.train()
    net._tta_singleton_bn_fallback_events = 0
    net._tta_singleton_bn_fallback_layers = set()
    for module in net.modules():
        if isinstance(module, nn.BatchNorm2d):
            if not getattr(module, "_tta_entropy_batch1_hooks", False):
                source_mean = (
                    None if module.running_mean is None
                    else module.running_mean.detach().clone()
                )
                source_var = (
                    None if module.running_var is None
                    else module.running_var.detach().clone()
                )
                source_batches = (
                    None if module.num_batches_tracked is None
                    else module.num_batches_tracked.detach().clone()
                )

                def use_source_stats_for_singleton(
                    current, inputs, owner=net,
                    mean=source_mean, var=source_var, batches=source_batches,
                ):
                    x = inputs[0]
                    current._tta_entropy_singleton_active = False
                    if x.numel() // max(x.shape[1], 1) > 1:
                        return
                    if mean is None or var is None:
                        raise RuntimeError(
                            "batch-one entropy TTA requires source BN buffers "
                            "for singleton feature maps"
                        )
                    current._tta_entropy_singleton_active = True
                    current._tta_entropy_restore = (
                        current.training,
                        current.track_running_stats,
                        current.running_mean,
                        current.running_var,
                        current.num_batches_tracked,
                    )
                    current.training = False
                    current.track_running_stats = True
                    current.running_mean = mean
                    current.running_var = var
                    current.num_batches_tracked = batches
                    owner._tta_singleton_bn_fallback_events += 1
                    owner._tta_singleton_bn_fallback_layers.add(id(current))

                def restore_official_batch_statistics(current, inputs, output):
                    if not current._tta_entropy_singleton_active:
                        return
                    (
                        current.training,
                        current.track_running_stats,
                        current.running_mean,
                        current.running_var,
                        current.num_batches_tracked,
                    ) = current._tta_entropy_restore
                    current._tta_entropy_singleton_active = False

                module.register_forward_pre_hook(use_source_stats_for_singleton)
                module.register_forward_hook(restore_official_batch_statistics)
                module._tta_entropy_batch1_hooks = True
            module.track_running_stats = False
            module.running_mean = None
            module.running_var = None

def entropy_tta_runtime_metadata(net):
    return {
        "singleton_bn_fallback_events": int(getattr(
            net, "_tta_singleton_bn_fallback_events", 0
        )),
        "singleton_bn_fallback_layers": len(getattr(
            net, "_tta_singleton_bn_fallback_layers", set()
        )),
    }

def collect_bn_affine(net):
    ps = []
    for m in net.modules():
        if isinstance(m, nn.BatchNorm2d):
            ps += [p for p in (m.weight, m.bias) if p is not None]
    return ps

def maximum_parameter_displacement(parameters, source_parameters):
    if not parameters:
        return 0.0
    return max(float((current.detach() - source).abs().max().cpu())
               for current, source in zip(parameters, source_parameters))

def collect_prediction_head(net):
    """Select the final single-channel convolution used as prediction head.

    BasicIRSTD DNANet registers ``final4`` last and ACM registers the final
    classifier as the last convolution in ``head.block``.  Falling back to the
    last single-output convolution keeps the adapter architecture-agnostic
    while exposing only a tiny, auditable parameter set.
    """
    candidates = [
        (name, module)
        for name, module in net.named_modules()
        if isinstance(module, nn.Conv2d) and module.out_channels == 1
    ]
    if not candidates:
        raise ValueError("no single-channel convolutional prediction head")
    preferred_suffixes = (
        "core.mask_decoder.head.block.4", "mask_decoder.head.block.4",
        "core.output_0", "output_0",
        "core.outc", "outc",
        "core.final4", "final4", "core.final", "final",
        "core.head.block.4", "head.block.4",
    )
    for suffix in preferred_suffixes:
        for name, module in reversed(candidates):
            if name == suffix or name.endswith("." + suffix):
                return name, module
    return candidates[-1]

class _PredictionHeadRecorder:
    """Record unbounded final-head logits for an adapter-owned deployment path."""

    def __init__(self, net):
        self.name, module = collect_prediction_head(net)
        self.outputs = []
        self.handle = module.register_forward_hook(self._record)

    def _record(self, _module, _inputs, output):
        self.outputs.append(output.detach())

    def clear(self):
        self.outputs.clear()

    def closest_to_probability(self, probability):
        if not self.outputs:
            raise RuntimeError(f"no logits captured from {self.name}")
        target = probability.detach().to(dtype=torch.float64)
        aligned = []
        resized = []
        for value in self.outputs:
            candidate = value.detach().to(dtype=torch.float64)
            was_resized = candidate.shape[-2:] != target.shape[-2:]
            if was_resized:
                candidate = F.interpolate(
                    candidate,
                    size=target.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
            aligned.append(candidate)
            resized.append(was_resized)
        errors = [
            float((torch.sigmoid(value) - target).abs().mean().cpu())
            for value in aligned
        ]
        selected = int(np.argmin(errors))
        return aligned[selected], {
            "selected_forward": selected,
            "selection_mean_abs_errors": errors,
            "selected_forward_resized": resized[selected],
            "resized_forward_count": sum(resized),
        }

class SAM(torch.optim.Optimizer):
    """Minimal Sharpness-Aware Minimization wrapper (Foret'21), as used by SAR."""
    def __init__(self, params, base_optimizer=torch.optim.SGD, rho=0.05, **kw):
        defaults = dict(rho=rho, **kw)
        super().__init__(params, defaults)
        self.base_optimizer = base_optimizer(self.param_groups, **kw)
        self.param_groups = self.base_optimizer.param_groups

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        grad_norm = torch.norm(torch.stack([
            p.grad.norm(p=2) for g in self.param_groups for p in g["params"]
            if p.grad is not None]), p=2)
        for g in self.param_groups:
            scale = g["rho"] / (grad_norm + 1e-12)
            for p in g["params"]:
                if p.grad is None: continue
                e_w = p.grad * scale
                p.add_(e_w); self.state[p]["e_w"] = e_w
        if zero_grad: self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None or "e_w" not in self.state[p]: continue
                p.sub_(self.state[p]["e_w"])
        self.base_optimizer.step()
        if zero_grad: self.zero_grad()

    @torch.no_grad()
    def restore_step(self, zero_grad=False):
        """Undo the SAM perturbation when the second reliability gate rejects.

        The classification reference assumes at least one reliable sample.
        Dense binary IRSTD can reject the whole batch, so the perturbation must
        be rolled back without applying an optimizer update.
        """
        for group in self.param_groups:
            for parameter in group["params"]:
                perturbation = self.state[parameter].pop("e_w", None)
                if perturbation is not None:
                    parameter.sub_(perturbation)
        if zero_grad:
            self.zero_grad()

class Tent:
    name = "tent"
    def __init__(self, net, lr=1e-3, steps=1, **kw):
        self.net = net
        configure_entropy_tta_norm(net)
        for p in net.parameters(): p.requires_grad_(False)
        self.params = collect_bn_affine(net)
        for p in self.params: p.requires_grad_(True)
        self.opt = torch.optim.SGD(self.params, lr=lr, momentum=0.9)
        self.steps = steps; self.T = _tta_temp()
        self.source_params = [parameter.detach().clone() for parameter in self.params]
        self.frames = 0; self.update_steps = 0
        self.loss_sum = 0.0; self.last_loss = None
    def predict(self, x):
        output = None
        for _ in range(self.steps):
            self.opt.zero_grad()
            p = self.net(x)
            output = p.detach()
            loss = binary_entropy_map(temp_scale(p, self.T)).mean()
            loss.backward(); self.opt.step()
            self.update_steps += 1
            self.last_loss = float(loss.detach())
            self.loss_sum += self.last_loss
        self.frames += int(x.shape[0])
        return output

    def benchmark_metadata(self):
        return {
            "method": self.name,
            "reference_configuration": "official_tent_batch_statistics_with_batch1_safety",
            "normalization": "batch_statistics_with_source_fallback_for_singleton_bn",
            "causality": "predict_then_update",
            "strict_online": True,
            "runtime_batch_size": 1,
            "source_data_used_at_test_time": False,
            "target_labels_used": False,
            "trainable_parameters": int(sum(p.numel() for p in self.params)),
            "forwards_per_frame": self.steps,
            "backwards_per_frame": self.steps,
        }

    def runtime_metadata(self):
        return {
            **entropy_tta_runtime_metadata(self.net),
            "frames": self.frames, "update_steps": self.update_steps,
            "last_loss": self.last_loss,
            "mean_loss": self.loss_sum / max(self.update_steps, 1),
            "maximum_adapter_displacement": maximum_parameter_displacement(
                self.params, self.source_params
            ),
        }

class SAR:
    """Sharpness-aware reliable entropy minimisation + model recovery reset."""
    name = "sar"
    def __init__(self, net, lr=1e-3, e_margin=0.4 * LOG2, reset_em=0.2 * LOG2, rho=0.05, **kw):
        self.net = net
        configure_entropy_tta_norm(net)
        for p in net.parameters(): p.requires_grad_(False)
        self.params = collect_bn_affine(net)
        for p in self.params: p.requires_grad_(True)
        self.opt = SAM(self.params, torch.optim.SGD, rho=rho, lr=lr, momentum=0.9)
        self.e_margin, self.reset_em = e_margin, reset_em
        self.ema = None; self.T = _tta_temp()
        self.bn_state = copy.deepcopy([p.detach().clone() for p in self.params])
        self.optimizer_state = copy.deepcopy(self.opt.state_dict())
        self.frames = 0; self.reliable_first_samples = 0
        self.reliable_second_samples = 0; self.update_steps = 0
        self.perturbation_rollbacks = 0; self.resets = 0
    def predict(self, x):
        self.opt.zero_grad()
        p = self.net(x)
        ent = per_image_entropy(temp_scale(p, self.T))
        keep = ent < self.e_margin
        self.reliable_first_samples += int(keep.sum())
        if keep.any():
            ent[keep].mean().backward()
            self.opt.first_step(zero_grad=True)
            ent2 = per_image_entropy(temp_scale(self.net(x), self.T))
            keep2 = keep & (ent2 < self.e_margin)
            self.reliable_second_samples += int(keep2.sum())
            if keep2.any():
                l2 = ent2[keep2].mean()
                l2.backward(); self.opt.second_step(zero_grad=True)
                self.update_steps += 1
                e = l2.item()
                self.ema = e if self.ema is None else 0.9 * self.ema + 0.1 * e
            else:
                self.opt.restore_step(zero_grad=True)
                self.perturbation_rollbacks += 1
        if self.ema is not None and self.ema < self.reset_em:     # recovery
            with torch.no_grad():
                for pcur, psaved in zip(self.params, self.bn_state):
                    pcur.copy_(psaved)
            self.opt.load_state_dict(copy.deepcopy(self.optimizer_state))
            self.ema = None
            self.resets += 1
        self.frames += int(x.shape[0])
        return p.detach()

    def benchmark_metadata(self):
        return {
            "method": self.name,
            "reference_configuration": "official_sar_batch_statistics_with_batch1_safety",
            "normalization": "batch_statistics_with_source_fallback_for_singleton_bn",
            "causality": "predict_then_update",
            "strict_online": True,
            "runtime_batch_size": 1,
            "source_data_used_at_test_time": False,
            "target_labels_used": False,
            "e_margin": self.e_margin,
            "reset_em": self.reset_em,
            "trainable_parameters": int(sum(p.numel() for p in self.params)),
            "forwards_per_frame": 2,
            "maximum_backwards_per_frame": 2,
        }

    def runtime_metadata(self):
        return {
            **entropy_tta_runtime_metadata(self.net),
            "frames": self.frames,
            "reliable_first_samples": self.reliable_first_samples,
            "reliable_second_samples": self.reliable_second_samples,
            "update_steps": self.update_steps,
            "perturbation_rollbacks": self.perturbation_rollbacks,
            "resets": self.resets, "ema_entropy": self.ema,
            "maximum_adapter_displacement": maximum_parameter_displacement(
                self.params, self.bn_state
            ),
        }

class CoTTAACDCOfficialPort:
    """Faithful binary-segmentation port of the official CoTTA ACDC code.

    The supplementary implementation in ``papers/tta/CoTTA/acdc-submission``
    evaluates a 14-view (seven scales, with/without horizontal flip) EMA
    teacher, retains the frozen anchor prediction wherever its per-pixel
    maximum-class confidence exceeds 0.69, trains the complete student on the
    resulting hard pseudo mask, updates the EMA with alpha=0.999, and restores
    1% of student weights/biases to the source value. Its optimizer is Adam at
    0.00006/8 for batch size one and all networks remain in eval mode.

    The original ACDC evaluator returns only a hard semantic mask. IRSTD FROC
    evaluation additionally requires a continuous score. We therefore return
    the exact probability analogue of the official hard fusion: anchor
    probability on anchor-confident pixels and the 14-view EMA mean elsewhere.
    Thresholding it at 0.5 reproduces the official pseudo mask exactly.
    """

    name = "cotta_acdc_official"
    official_scales = (0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0)

    def __init__(
        self, net, lr=0.00006 / 8.0, alpha=0.999, restore_p=0.01,
        anchor_confidence=0.69, **kw,
    ):
        import os

        self.net = net.eval()
        self.teacher = copy.deepcopy(net).eval()
        self.anchor = copy.deepcopy(net).eval()
        for parameter in self.net.parameters():
            parameter.requires_grad_(True)
        for model in (self.teacher, self.anchor):
            for parameter in model.parameters():
                parameter.requires_grad_(False)
        self.named_params = list(self.net.named_parameters())
        self.params = [parameter for _, parameter in self.named_params]
        self.teacher_params = list(self.teacher.parameters())
        self.teacher_head_recorder = _PredictionHeadRecorder(self.teacher)
        self.anchor_head_recorder = _PredictionHeadRecorder(self.anchor)
        self.source_params = [
            parameter.detach().clone() for parameter in self.params
        ]
        self.lr = float(os.environ.get("COTTA_ACDC_LR", str(lr)))
        self.alpha = float(os.environ.get("COTTA_ACDC_ALPHA", str(alpha)))
        self.restore_p = float(os.environ.get(
            "COTTA_ACDC_RESTORE_P", str(restore_p)
        ))
        self.anchor_confidence = float(os.environ.get(
            "COTTA_ACDC_ANCHOR_CONFIDENCE", str(anchor_confidence)
        ))
        self.optimizer = torch.optim.Adam(
            self.params, lr=self.lr, betas=(0.9, 0.999)
        )
        self.last_deployment_score = None
        self.last_deployment_probability = None
        self.last_pseudo_mask = None
        self.frames = 0
        self.updates = 0
        self.loss_sum = 0.0
        self.anchor_selected_pixels = 0
        self.total_pixels = 0
        self.saturation_extended_pixels = 0
        self.minimum_deployment_score = float("inf")
        self.maximum_deployment_score = float("-inf")

    @staticmethod
    def _resize_probability(probability, size):
        if probability.shape[-2:] == size:
            return probability
        return F.interpolate(
            probability, size=size, mode="bilinear", align_corners=False,
        )

    @staticmethod
    def _single_recorded_raw_score(recorder, probability):
        if len(recorder.outputs) != 1:
            raise RuntimeError(
                "official CoTTA expected exactly one prediction-head capture "
                f"per view, got {len(recorder.outputs)}"
            )
        raw_score = recorder.outputs[0].detach().to(
            dtype=probability.dtype
        )
        if raw_score.shape[-2:] != probability.shape[-2:]:
            raw_score = F.interpolate(
                raw_score,
                size=probability.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        return raw_score

    def _multi_scale_flip_probabilities(self, model, recorder, x):
        height, width = x.shape[-2:]
        outputs, raw_scores = [], []
        default, default_raw_score = None, None
        for scale in self.official_scales:
            scaled_height = max(1, int(round(height * scale)))
            scaled_width = max(1, int(round(width * scale)))
            scaled = F.interpolate(
                x, size=(scaled_height, scaled_width), mode="bilinear",
                align_corners=False,
            ) if scale != 1.0 else x
            # MMSeg's segmentors used by the official supplement accept these
            # arbitrary resized shapes. BasicIRSTD encoder/decoder skip paths
            # require divisibility by 32, so pad only the right/bottom context
            # and remove it again before mapping the prediction back.
            pad_height = (-scaled.shape[-2]) % 32
            pad_width = (-scaled.shape[-1]) % 32
            if pad_height or pad_width:
                scaled = F.pad(
                    scaled, (0, pad_width, 0, pad_height), mode="replicate"
                )
            for flipped in (False, True):
                view = torch.flip(scaled, dims=[3]) if flipped else scaled
                recorder.clear()
                probability = model(view)
                raw_score = self._single_recorded_raw_score(
                    recorder, probability
                )
                if flipped:
                    probability = torch.flip(probability, dims=[3])
                    raw_score = torch.flip(raw_score, dims=[3])
                probability = probability[..., :scaled_height, :scaled_width]
                raw_score = raw_score[..., :scaled_height, :scaled_width]
                probability = self._resize_probability(
                    probability, (height, width)
                )
                raw_score = self._resize_probability(
                    raw_score, (height, width)
                )
                outputs.append(probability)
                raw_scores.append(raw_score)
                if scale == 1.0 and not flipped:
                    default = probability
                    default_raw_score = raw_score
        if default is None or len(outputs) != 14:
            raise RuntimeError("official CoTTA ACDC requires exactly 14 views")
        return (
            torch.stack(outputs, dim=0).mean(dim=0),
            default,
            torch.stack(raw_scores, dim=0).mean(dim=0),
            default_raw_score,
        )

    def _official_teacher_target(self, x):
        teacher_mean, _, teacher_raw_mean, _ = (
            self._multi_scale_flip_probabilities(
                self.teacher, self.teacher_head_recorder, x
            )
        )
        _, anchor_default, _, anchor_raw_default = (
            self._multi_scale_flip_probabilities(
                self.anchor, self.anchor_head_recorder, x
            )
        )
        anchor_confidence = torch.maximum(
            anchor_default, 1.0 - anchor_default
        )
        anchor_mask = anchor_confidence > self.anchor_confidence
        deployment = torch.where(
            anchor_mask, anchor_default, teacher_mean
        ).clamp(1e-6, 1.0 - 1e-6)
        pseudo = (deployment >= 0.5).to(dtype=deployment.dtype)
        teacher_probability64 = teacher_mean.to(dtype=torch.float64)
        teacher_probability_score = (
            torch.log(teacher_probability64)
            - torch.log1p(-teacher_probability64)
        )
        # The float32 sigmoid may be exactly 0/1 for strong detector logits.
        # At those pixels use the mean raw head score to retain FROC ranking;
        # its sign is guaranteed to agree because every saturated view lies on
        # the same side of 0.5.  Anchor-selected pixels always use the raw
        # unbounded source-head score.  This changes neither the official hard
        # mask nor the student/EMA/restoration trajectory.
        teacher_score = torch.where(
            torch.isfinite(teacher_probability_score),
            teacher_probability_score,
            teacher_raw_mean.to(dtype=torch.float64),
        )
        deployment_score = torch.where(
            anchor_mask,
            anchor_raw_default.to(dtype=torch.float64),
            teacher_score,
        )
        if not torch.equal(deployment_score >= 0.0, pseudo.to(torch.bool)):
            raise RuntimeError(
                "official CoTTA raw score does not preserve its hard mask"
            )
        return deployment, pseudo, anchor_mask, deployment_score

    def _update(self, x, pseudo):
        self.optimizer.zero_grad()
        student = self.net(x).clamp(1e-6, 1.0 - 1e-6)
        loss = F.binary_cross_entropy(student, pseudo.detach())
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite official CoTTA ACDC loss")
        loss.backward()
        self.optimizer.step()
        with torch.no_grad():
            for teacher, student in zip(self.teacher_params, self.params):
                teacher.mul_(self.alpha).add_(student, alpha=1.0 - self.alpha)
            if self.restore_p > 0.0:
                for (name, student), source in zip(
                    self.named_params, self.source_params
                ):
                    if name.rsplit(".", 1)[-1] not in {"weight", "bias"}:
                        continue
                    restore = torch.rand_like(student) < self.restore_p
                    student.copy_(torch.where(restore, source, student))
        self.updates += 1
        self.loss_sum += float(loss.detach().cpu())

    def predict(self, x):
        if x.shape[0] != 1:
            raise ValueError(
                "official CoTTA ACDC strict-online protocol requires batch size 1"
            )
        self.net.eval()
        self.teacher.eval()
        self.anchor.eval()
        with torch.no_grad():
            deployment, pseudo, anchor_mask, score = (
                self._official_teacher_target(x)
            )
        self.last_deployment_probability = deployment.detach()
        self.last_deployment_score = score.detach()
        self.last_pseudo_mask = pseudo.detach()
        self.anchor_selected_pixels += int(anchor_mask.sum().cpu())
        self.total_pixels += int(anchor_mask.numel())
        self.saturation_extended_pixels += int((
            (deployment <= 1e-6) | (deployment >= 1.0 - 1e-6)
        ).sum().cpu())
        self.minimum_deployment_score = min(
            self.minimum_deployment_score, float(score.min().cpu())
        )
        self.maximum_deployment_score = max(
            self.maximum_deployment_score, float(score.max().cpu())
        )
        self._update(x, pseudo)
        self.frames += 1
        return deployment

    def benchmark_metadata(self):
        return {
            "method": self.name,
            "reporting_name": "CoTTA-ACDC-official-port",
            "reference": "Wang et al., CVPR 2022 official ACDC supplement",
            "reference_equivalence": "official_semantic_segmentation_task_port",
            "official_source": "papers/tta/CoTTA/acdc-submission/mmseg/apis/test.py",
            "official_source_sha256": (
                "ff69c56d4977a344ab3101118cad4cfd4288bf8fe30701ea3d028df49c5c8110"
            ),
            "causality": "teacher_predict_then_student_update",
            "normalization": "all_models_eval_frozen_bn_buffers",
            "teacher_views": "seven_scales_times_horizontal_flip",
            "scales": list(self.official_scales),
            "task_architecture_shape_compatibility": (
                "right_bottom_replicate_pad_each_view_to_multiple_32_then_crop"
            ),
            "forwards_per_frame": 29,
            "backwards_per_frame": 1,
            "optimizer": "Adam(beta1=0.9,beta2=0.999)",
            "lr": self.lr,
            "ema_alpha": self.alpha,
            "restore_probability": self.restore_p,
            "anchor_confidence": self.anchor_confidence,
            "anchor_rule": "per_pixel_max_class_confidence",
            "trainable_parameters": int(sum(
                parameter.numel() for parameter in self.params
            )),
            "continuous_score_extension": (
                "anchor_raw_head_or_teacher_probability_logit_with_raw_head_"
                "saturation_extension_whose_zero_threshold_exactly_matches_"
                "official_hard_pseudo_mask"
            ),
            "score_export_implementation": (
                "single_head_capture_no_error_sync_v2"
            ),
            "target_labels_used": False,
        }

    def runtime_metadata(self):
        with torch.no_grad():
            student_squared_delta = 0.0
            teacher_squared_delta = 0.0
            student_changed = 0
            teacher_changed = 0
            for student, teacher, source in zip(
                self.params, self.teacher_params, self.source_params
            ):
                student_delta = student.detach() - source
                teacher_delta = teacher.detach() - source
                student_squared_delta += float(
                    student_delta.double().square().sum().cpu()
                )
                teacher_squared_delta += float(
                    teacher_delta.double().square().sum().cpu()
                )
                student_changed += int(torch.count_nonzero(student_delta).cpu())
                teacher_changed += int(torch.count_nonzero(teacher_delta).cpu())
        return {
            "frames": self.frames,
            "updates": self.updates,
            "mean_loss": self.loss_sum / max(self.updates, 1),
            "anchor_selected_fraction": (
                self.anchor_selected_pixels / max(self.total_pixels, 1)
            ),
            "saturation_extended_pixels": self.saturation_extended_pixels,
            "minimum_deployment_score": self.minimum_deployment_score,
            "maximum_deployment_score": self.maximum_deployment_score,
            "student_parameter_delta_l2": math.sqrt(student_squared_delta),
            "teacher_parameter_delta_l2": math.sqrt(teacher_squared_delta),
            "student_changed_parameter_elements": student_changed,
            "teacher_changed_parameter_elements": teacher_changed,
            "optimizer_state_parameter_count": len(self.optimizer.state),
        }

class GraTaAAAI2025Port:
    """Binary dense-prediction port of the official GraTa optimizer.

    GraTa first computes an auxiliary entropy gradient, perturbs the BN affine
    parameters by subtracting that raw gradient, and then computes a spatial /
    style-consistency gradient at the perturbed point. The parameters are
    restored before the consistency gradient is applied, while its learning
    rate is multiplied by ``((cos(g_aux, g_consistency) + 1) ** 2) / 4``.

    The official AAAI 2025 implementation is already a batch-one segmentation
    method. Its five invertible spatial views are preserved exactly. The
    external ``batchgenerators`` intensity transform is represented by the
    same brightness/contrast/gamma/noise/blur family in native torch so the
    baseline remains runnable in this repository's environment. For a binary
    probability map, the multi-class entropy is translated to full Bernoulli
    entropy rather than dropping the background term.
    """

    name = "grata_aaai2025_port"

    def __init__(self, net, lr=1e-4, perturb_eps=1e-12, **kw):
        import os

        self.net = net
        configure_entropy_tta_norm(self.net)
        for parameter in self.net.parameters():
            parameter.requires_grad_(False)
        self.params = collect_bn_affine(self.net)
        if not self.params:
            raise ValueError("GraTa requires normalization affine parameters")
        for parameter in self.params:
            parameter.requires_grad_(True)
        self.lr = float(os.environ.get("GRATA_LR", str(lr)))
        self.perturb_eps = float(os.environ.get(
            "GRATA_PERTURB_EPS", str(perturb_eps)
        ))
        self.optimizer = torch.optim.Adam(
            self.params, lr=self.lr, betas=(0.9, 0.999)
        )
        self.source_mean = float(os.environ.get("SRC_MEAN", "0.0"))
        self.source_std = float(os.environ.get("SRC_STD", "1.0"))
        self.head_recorder = _PredictionHeadRecorder(self.net)
        self.last_deployment_score = None
        self.frames = 0
        self.updates = 0
        self.aux_loss_sum = 0.0
        self.consistency_loss_sum = 0.0
        self.cosine_sum = 0.0
        self.lr_multiplier_sum = 0.0

    @staticmethod
    def _spatial_view(x, factor):
        if factor == 0:
            return torch.flip(x, dims=[3])
        if factor == 1:
            return torch.flip(x, dims=[2])
        if factor == 2:
            return torch.rot90(x, 1, dims=[2, 3])
        if factor == 3:
            return torch.rot90(x, 2, dims=[2, 3])
        if factor == 4:
            return torch.rot90(x, 3, dims=[2, 3])
        raise ValueError(f"unknown GraTa spatial factor {factor}")

    @staticmethod
    def _inverse_spatial_view(x, factor):
        if factor == 0:
            return torch.flip(x, dims=[3])
        if factor == 1:
            return torch.flip(x, dims=[2])
        if factor == 2:
            return torch.rot90(x, 3, dims=[2, 3])
        if factor == 3:
            return torch.rot90(x, 2, dims=[2, 3])
        if factor == 4:
            return torch.rot90(x, 1, dims=[2, 3])
        raise ValueError(f"unknown GraTa spatial factor {factor}")

    def _strong_style_view(self, x):
        """Torch-native equivalent of GraTa's stochastic style family."""
        raw = (x * self.source_std + self.source_mean) / 255.0
        raw = raw.clamp(0.0, 1.0)
        if torch.rand((), device=x.device) < 0.75:
            raw = raw * torch.empty((), device=x.device).uniform_(0.5, 1.5)
        if torch.rand((), device=x.device) < 0.75:
            mean = raw.mean(dim=(2, 3), keepdim=True)
            factor = torch.empty((), device=x.device).uniform_(0.5, 1.5)
            raw = mean + factor * (raw - mean)
        if torch.rand((), device=x.device) < 0.75:
            gamma = torch.empty((), device=x.device).uniform_(0.5, 2.0)
            raw = 1.0 - (1.0 - raw.clamp(0.0, 1.0)).pow(gamma)
        if torch.rand((), device=x.device) < 0.5:
            std = torch.empty((), device=x.device).uniform_(0.0, math.sqrt(0.05))
            raw = raw + torch.randn_like(raw) * std
        if torch.rand((), device=x.device) < 0.5:
            kernel = torch.tensor(
                [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]],
                device=x.device, dtype=x.dtype,
            ) / 16.0
            channels = raw.shape[1]
            raw = F.conv2d(
                raw, kernel.view(1, 1, 3, 3).repeat(channels, 1, 1, 1),
                padding=1, groups=channels,
            )
        raw = raw.clamp(0.0, 1.0) * 255.0
        return (raw - self.source_mean) / max(self.source_std, 1e-12)

    @staticmethod
    def _auxiliary_entropy_loss(probability):
        """Binary-task translation used by the established dense port."""
        return binary_entropy_map(probability).mean()

    def _consistency_target(self, x):
        predictions = [self.net(x)]
        for factor in range(5):
            view = self._spatial_view(x, factor)
            probability = self.net(view)
            predictions.append(self._inverse_spatial_view(probability, factor))
        return torch.stack(predictions, dim=0).mean(dim=0).detach()

    @staticmethod
    def _gradient_norm(gradients, eps=1e-30):
        available = [
            gradient.norm(p=2) for gradient in gradients
            if gradient is not None
        ]
        if not available:
            return torch.tensor(eps)
        return torch.stack(available).norm(p=2).clamp_min(eps)

    def _adapt(self, x):
        self.optimizer.zero_grad()
        auxiliary_probability = self.net(x)
        auxiliary_loss = self._auxiliary_entropy_loss(auxiliary_probability)
        auxiliary_loss.backward()
        auxiliary_gradients = [
            None if parameter.grad is None else parameter.grad.detach().clone()
            for parameter in self.params
        ]
        old_parameters = [parameter.detach().clone() for parameter in self.params]
        with torch.no_grad():
            for parameter, gradient in zip(self.params, auxiliary_gradients):
                if gradient is not None:
                    parameter.sub_(gradient)

        self.optimizer.zero_grad()
        with torch.no_grad():
            target = self._consistency_target(x)
        strong_probability = self.net(self._strong_style_view(x)).clamp(
            1e-6, 1.0 - 1e-6
        )
        consistency_loss = F.binary_cross_entropy(
            strong_probability, target.clamp(1e-6, 1.0 - 1e-6)
        )
        consistency_loss.backward()
        consistency_gradients = [
            None if parameter.grad is None else parameter.grad.detach().clone()
            for parameter in self.params
        ]
        terms = [
            (auxiliary * consistency).sum()
            for auxiliary, consistency in zip(
                auxiliary_gradients, consistency_gradients
            )
            if auxiliary is not None and consistency is not None
        ]
        if not terms:
            raise RuntimeError("GraTa found no aligned gradient parameters")
        dot = torch.stack(terms).sum()
        auxiliary_norm = self._gradient_norm(auxiliary_gradients)
        consistency_norm = self._gradient_norm(consistency_gradients)
        cosine = (dot / (
            auxiliary_norm * consistency_norm + self.perturb_eps
        )).clamp(-1.0, 1.0)
        multiplier = 0.25 * (cosine + 1.0).square()

        with torch.no_grad():
            for parameter, old in zip(self.params, old_parameters):
                parameter.copy_(old)
        self.optimizer.param_groups[0]["lr"] = self.lr * float(multiplier)
        self.optimizer.step()
        self.optimizer.zero_grad()

        self.updates += 1
        self.aux_loss_sum += float(auxiliary_loss.detach().cpu())
        self.consistency_loss_sum += float(consistency_loss.detach().cpu())
        self.cosine_sum += float(cosine.detach().cpu())
        self.lr_multiplier_sum += float(multiplier.detach().cpu())

    def predict(self, x):
        if x.shape[0] != 1:
            raise ValueError("GraTa official protocol requires batch size 1")
        self._adapt(x)
        self.head_recorder.clear()
        with torch.no_grad():
            probability = self.net(x)
            score, _ = self.head_recorder.closest_to_probability(probability)
        self.last_deployment_score = score.detach()
        self.frames += 1
        return probability

    def benchmark_metadata(self):
        return {
            "method": self.name,
            "reporting_name": "GraTa-AAAI2025-dense-port",
            "reference": "Chen et al., AAAI 2025",
            "official_source": (
                "papers/tta/GraTa/GraTa-master/custom_optimizers/grata.py"
            ),
            "official_source_commit": (
                "33ae20d664f305af34739ec54a5bec7da53ffa0b"
            ),
            "reference_equivalence": "binary_dense_prediction_task_port",
            "task_port_differences": [
                "full_Bernoulli_entropy_includes_background_class",
                "torch_native_same_family_style_augmentation",
            ],
            "normalization": (
                "official_batch_statistics_with_batch1_singleton_safety"
            ),
            "parameters": "batchnorm_affine",
            "optimizer": "Adam(beta1=0.9,beta2=0.999)",
            "base_lr": self.lr,
            "gradient_alignment_activation": "((cosine+1)^2)/4",
            "auxiliary_loss": "binary_entropy",
            "pseudo_loss": "six_view_to_strong_style_consistency",
            "spatial_views": [
                "identity", "hflip", "vflip", "rot90", "rot180", "rot270"
            ],
            "forwards_per_frame": 9,
            "backwards_per_frame": 2,
            "causality": "current_frame_unlabeled_adapt_then_predict",
            "trainable_parameters": int(sum(
                parameter.numel() for parameter in self.params
            )),
            "target_labels_used": False,
        }

    def runtime_metadata(self):
        updates = max(self.updates, 1)
        metadata = entropy_tta_runtime_metadata(self.net)
        metadata.update({
            "frames": self.frames,
            "updates": self.updates,
            "mean_auxiliary_loss": self.aux_loss_sum / updates,
            "mean_consistency_loss": self.consistency_loss_sum / updates,
            "mean_gradient_cosine": self.cosine_sum / updates,
            "mean_lr_multiplier": self.lr_multiplier_sum / updates,
        })
        return metadata

class SFRETICCV2025Port:
    """Dense-prediction port of the official S-FRET objective.

    Official S-FRET standardizes a batch of feature embeddings along each
    feature dimension and minimizes the mean absolute off-diagonal feature
    correlation. For dense prediction with strict batch size one, the spatial
    sites of the feature map entering the final prediction head form the
    embedding batch. This is the direct pixel-task analogue: no target labels,
    class prototypes, thresholds, or artificial image batching are introduced.
    """

    name = "sfret_iccv2025_port"

    def __init__(self, net, lr=1e-4, **kw):
        import os

        self.net = net
        configure_entropy_tta_norm(self.net)
        for parameter in self.net.parameters():
            parameter.requires_grad_(False)
        self.params = collect_bn_affine(self.net)
        if not self.params:
            raise ValueError("S-FRET requires normalization affine parameters")
        for parameter in self.params:
            parameter.requires_grad_(True)
        self.lr = float(os.environ.get("SFRET_LR", str(lr)))
        self.optimizer = torch.optim.Adam(self.params, lr=self.lr)
        self.head_name, head = collect_prediction_head(self.net)
        self.head_feature = None
        self.feature_hook = head.register_forward_pre_hook(self._record_feature)
        self.head_recorder = _PredictionHeadRecorder(self.net)
        self.last_deployment_score = None
        self.frames = 0
        self.updates = 0
        self.loss_sum = 0.0
        self.feature_channels = None
        self.feature_sites = None

    def _record_feature(self, _module, inputs):
        if not inputs:
            raise RuntimeError("S-FRET prediction head received no feature input")
        self.head_feature = inputs[0]

    def predict(self, x):
        if x.shape[0] != 1:
            raise ValueError("S-FRET dense port requires strict batch size 1")
        self.optimizer.zero_grad()
        self.head_feature = None
        self.head_recorder.clear()
        probability = self.net(x)
        if self.head_feature is None or self.head_feature.ndim != 4:
            raise RuntimeError(
                "S-FRET dense port requires a BCHW prediction-head feature map"
            )
        score, _ = self.head_recorder.closest_to_probability(probability)
        self.last_deployment_score = score.detach()

        feature = self.head_feature.permute(0, 2, 3, 1).reshape(
            -1, self.head_feature.shape[1]
        )
        norms = feature.norm(p=2, dim=0).clamp_min(1e-12)
        standardized = feature / norms
        covariance = torch.abs(standardized.transpose(0, 1) @ standardized)
        identity = torch.eye(
            covariance.shape[0], device=covariance.device,
            dtype=covariance.dtype,
        )
        loss = (covariance - identity).mean()
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite S-FRET redundancy loss")
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad()

        self.frames += 1
        self.updates += 1
        self.loss_sum += float(loss.detach().cpu())
        self.feature_channels = int(feature.shape[1])
        self.feature_sites = int(feature.shape[0])
        return probability.detach()

    def benchmark_metadata(self):
        return {
            "method": self.name,
            "reporting_name": "S-FRET-ICCV2025-dense-port",
            "reference": "You et al., ICCV 2025",
            "official_source": "papers/tta/FRET/FRET/adapt_algorithm.py:SFRET",
            "official_source_commit": (
                "176fc01556f7212ea24ad19fcade1eb7606779ab"
            ),
            "reference_equivalence": "dense_prediction_task_port",
            "task_port_difference": (
                "spatial_feature_sites_replace_classification_batch_samples"
            ),
            "objective": (
                "mean_absolute_off_diagonal_prediction_head_feature_correlation"
            ),
            "normalization": (
                "official_batch_statistics_with_batch1_singleton_safety"
            ),
            "parameters": "batchnorm_affine",
            "optimizer": "Adam",
            "lr": self.lr,
            "forwards_per_frame": 1,
            "backwards_per_frame": 1,
            "causality": "predict_then_current_frame_unlabeled_update",
            "trainable_parameters": int(sum(
                parameter.numel() for parameter in self.params
            )),
            "target_labels_used": False,
        }

    def runtime_metadata(self):
        metadata = entropy_tta_runtime_metadata(self.net)
        metadata.update({
            "frames": self.frames,
            "updates": self.updates,
            "mean_redundancy_loss": self.loss_sum / max(self.updates, 1),
            "feature_channels": self.feature_channels,
            "feature_sites": self.feature_sites,
        })
        return metadata
