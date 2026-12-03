from __future__ import annotations

from torch import nn

from exp.tta_methods import CoTTAACDCOfficialPort

class CoTTAACDCBatchStats(CoTTAACDCOfficialPort):
    name = 'cotta_acdc_batchstats'

    def __init__(self, net, **kwargs):
        super().__init__(net, **kwargs)
        self.batch_stats_layers = []
        for role, model in (('student', self.net), ('teacher', self.teacher), ('anchor', self.anchor)):
            for name, layer in model.named_modules():
                if isinstance(layer, nn.modules.batchnorm._BatchNorm):
                    layer.track_running_stats = False
                    layer.running_mean = None
                    layer.running_var = None
                    self.batch_stats_layers.append(role + ':' + name)
        if not self.batch_stats_layers:
            raise ValueError('BN control requires a model containing BatchNorm')

    def benchmark_metadata(self):
        result = super().benchmark_metadata()
        result.update(method=self.name, reporting_name='CoTTA (current-batch BN)',
            reference_equivalence='ACDC_segmentation_with_classification_BN_policy',
            normalization='current_batch_statistics_in_student_teacher_anchor; no_running_mean_or_variance',
            changed_from_acdc='BN statistics policy only; loss, learning rate, views, gate, EMA, restoration unchanged')
        return result

    def runtime_metadata(self):
        return dict(super().runtime_metadata(), batch_stats_layers=len(self.batch_stats_layers))
