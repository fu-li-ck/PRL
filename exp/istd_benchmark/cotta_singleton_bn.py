from __future__ import annotations

from types import MethodType

import torch

from torch import nn

from torch.nn import functional as F

from exp.istd_benchmark.cotta_acdc_batchstats import CoTTAACDCBatchStats

def _forward_with_singleton_reference(layer, x):
    layer._check_input_dim(x)
    if x.numel() // x.shape[1] == 1:
        layer._singleton_calls += 1
        return F.batch_norm(x, layer._singleton_source_mean, layer._singleton_source_var,
                            layer.weight, layer.bias, training=False, momentum=0., eps=layer.eps)
    return layer._batch_stats_forward(x)

class CoTTASingletonSafeBatchStats(CoTTAACDCBatchStats):
    def __init__(self, net, **kwargs):
        references = {}
        for name, layer in net.named_modules():
            if isinstance(layer, nn.modules.batchnorm._BatchNorm):
                if layer.running_mean is None or layer.running_var is None:
                    raise ValueError('Source BN references required for singleton compatibility: '+name)
                if not torch.isfinite(layer.running_mean).all() or not torch.isfinite(layer.running_var).all():
                    raise ValueError('Non-finite source BN references: '+name)
                if (layer.running_var < 0).any():
                    raise ValueError('Negative source BN variance: '+name)
                references[name] = (layer.running_mean.detach().clone(), layer.running_var.detach().clone())
        super().__init__(net, **kwargs)
        self.singleton_layers = []
        for role, model in (('student', self.net), ('teacher', self.teacher), ('anchor', self.anchor)):
            for name, layer in model.named_modules():
                if not isinstance(layer, nn.modules.batchnorm._BatchNorm):
                    continue
                mean, var = references[name]
                layer.register_buffer('_singleton_source_mean', mean.clone(), persistent=False)
                layer.register_buffer('_singleton_source_var', var.clone(), persistent=False)
                layer._singleton_calls = 0
                layer._batch_stats_forward = layer.forward
                layer.forward = MethodType(_forward_with_singleton_reference, layer)
                self.singleton_layers.append((role+':'+name, layer))

    def benchmark_metadata(self):
        result = super().benchmark_metadata()
        result.update(
            normalization='current_batch_statistics_in_student_teacher_anchor; singleton_uses_frozen_source_statistics',
            singleton_bn_policy='N*spatial_size==1: source mean/variance; otherwise unchanged current-batch BN',
            singleton_affine_policy='unchanged CoTTA optimization, EMA and restoration; anchor parameters frozen',
            compatibility_scope='single-frame pooled BN only; no repeated inputs or future frames')
        return result

    def runtime_metadata(self):
        return dict(super().runtime_metadata(), singleton_bn_calls={
            name: layer._singleton_calls for name, layer in self.singleton_layers if layer._singleton_calls})
