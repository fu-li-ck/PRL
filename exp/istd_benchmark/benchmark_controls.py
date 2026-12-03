"""Fixed-feature learning rules and online detector baselines."""
import hashlib
import random

import numpy as np
import torch

from exp.istd_benchmark.check_reference_density_readout import readout
from exp.istd_benchmark.complete_paired_response import Unpaired
from exp.istd_benchmark.cotta_singleton_bn import CoTTASingletonSafeBatchStats
from exp.istd_benchmark.paired_classical_controls import ClassicalSuite
from exp.istd_benchmark.prl_second_order_review_20261030 import direction
from exp.tta_methods import Tent, SAR, GraTaAAAI2025Port, SFRETICCV2025Port, collect_prediction_head
from thermaltta.components.paired_response_evidence import PairedResponseEvidence
from thermaltta.contracts import AdaptationBatch
from thermaltta.methods.dga import DGAMethod
from thermaltta.models.adapters import ModuleDetectorAdapter
from thermaltta.models.native_bilinear_head import NativeBilinearHeadAdapter

ADAPTERS = {
    'tent': Tent,
    'sar': SAR,
    'cotta_acdc_batchstats': CoTTASingletonSafeBatchStats,
    'grata_aaai2025_port': GraTaAAAI2025Port,
    'sfret_iccv2025_port': SFRETICCV2025Port,
}
BASELINES = (*ADAPTERS, 'dga_current_batch')
ABLATIONS = ('union', 'shuffled', 'response_only', 'background_only',
             'mean_only', 'mean_template', 'amf_b1', 'lda')


class LearningControls:
    def __init__(self):
        self.shuffled = Unpaired(background_weight=2)
        self.response_only = PairedResponseEvidence(background_weight=0)
        self.classical = ClassicalSuite()

    def masks(self, stream, prediction):
        query, positive, background = stream.last_observations
        for learner in (self.shuffled, self.response_only, self.classical):
            learner.update(positive, background)
        output = {'union': prediction.labels > 0}
        if prediction.cold or not len(query):
            return {name: output['union'] for name in ABLATIONS}
        scores = {name: value for name, value in self.classical.score(query).items()
                  if name in ('mean_template', 'amf_b1', 'lda')}
        scores['shuffled'] = self.shuffled.score(query)
        scores['response_only'] = self.response_only.score(query)
        learner = stream.learner
        modified, references = learner.data / learner.whitening
        mean = (modified - references).mean(axis=0)
        center = references.mean(axis=0)
        candidates = learner.encoder.features(query) / learner.whitening - center - .5 * mean
        for name, beta in [('background_only', 2.), ('mean_only', 0.)]:
            scores[name] = candidates @ direction(mean, references-center, None, beta, learner.ridge)
        for name, values in scores.items():
            output[name] = readout(prediction.labels, prediction.ids, values, False, 0.)
        return output


def seed_baseline(target):
    datasets = {'nuaa': 'NUAA-SIRST', 'nudt': 'NUDT-SIRST', 'irstd': 'IRSTD-1K'}
    name = datasets[target] + '_test_frame_tta_official' if target in datasets else target
    digest = hashlib.sha256(name.encode()).digest()
    seed = (17 + int.from_bytes(digest[:4], 'little')) % (2**31)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class OnlineBaseline:
    def __init__(self, name, net, architecture):
        self.name = name
        if name == 'dga_current_batch':
            _, head = collect_prediction_head(net)
            factory = NativeBilinearHeadAdapter if architecture == 'ACM' else ModuleDetectorAdapter
            self.adapter = DGAMethod(factory(net, output_kind='probability',
                                             prediction_head=head, score_dtype=torch.float64))
        else:
            self.adapter = ADAPTERS[name](net)

    def mask(self, x, frame, key, raw):
        height, width = raw.shape
        if self.name == 'dga_current_batch':
            batch = AdaptationBatch(x, str(frame), key, 'all', frame, raw_image=raw,
                                    metadata={'original_hw': raw.shape})
            output = self.adapter.adapt_and_predict(batch).resolved_deployment_mask()
        else:
            prediction = self.adapter.predict(x)
            score = getattr(self.adapter, 'last_deployment_score', None)
            output = prediction.detach() > .5 if score is None else score.detach() > 0
        return output[0, 0, :height, :width].cpu().numpy()

    def close(self):
        if hasattr(self.adapter, 'close'):
            self.adapter.close()
