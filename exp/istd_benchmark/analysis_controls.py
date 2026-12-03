"""Paper controls for patch representation, probe shape and matched-Pd evaluation."""
from collections import defaultdict
import json

import numpy as np
import torch

from exp.istd_benchmark.arrival_core_controls import matched_pd
from exp.istd_benchmark.logit_object_curve import local_logit_steps, logit_curve
from exp.istd_benchmark.prl_component_ablation_20261104 import paired_patches
from exp.istd_benchmark.prl_physical_probes_20261127 import controlled
from exp.istd_benchmark.signal_identity_geometry import geometries
from thermaltta.components.infmae_local_features import local68, encode_local
from thermaltta.components.paired_response_evidence import PairedResponseEvidence
from thermaltta.components.regularized_feature_evidence import RegularizedFeatureEvidence

PROBES = ('shared_gaussian', 'airy', 'finite_disk')


class PatchControls:
    def __init__(self, detector_encoder=None, probes=False):
        self.detector = detector_encoder
        self.probes = probes
        self.models = {}
        if probes:
            self.models.update({key: PairedResponseEvidence(background_weight=2) for key in PROBES})
        if detector_encoder:
            self.models['detector_features'] = PairedResponseEvidence(background_weight=2)
            self.models['detector_features'].encoder = RegularizedFeatureEvidence(channels=detector_encoder.channels)

    @torch.no_grad()
    def score(self, raw, prediction, stream, index):
        s, c = prediction.source_logits, prediction.frame_logits
        patches, references = paired_patches(raw, s, c, prediction.labels, index)
        query, _, background = stream.last_observations
        output = {}
        if self.probes:
            observations = np.empty((3, 0, 2304), dtype=np.float32)
            if len(patches):
                increments = np.asarray(patches, dtype=np.float64) - references
                modified, _ = controlled(np.asarray(references)[None], increments[:, 16:49, 16:49])
                observations = encode_local(stream.encoder, list(modified.reshape(-1, 68, 68))).reshape(3, len(references), 2304)
            for name, positive in zip(PROBES, observations):
                self.models[name].update(positive, background)
                output[name] = self.models[name].score(query)
        if self.detector:
            centers, _, _ = geometries(prediction.labels, prediction.ids, np.maximum(s, c))
            query_patches = [local68(raw, center) for center in centers]
            features = self.detector.encode(query_patches + patches + references)
            q, p, b = np.split(features, [len(centers), len(centers) + len(patches)])
            head = self.models['detector_features']
            head.update(p, b)
            output['detector_features'] = head.score(q)
        return output


class OperatingCurves:
    def __init__(self):
        self.initial = defaultdict(lambda: np.zeros(6, dtype=np.int64))
        self.events = defaultdict(lambda: defaultdict(lambda: np.zeros(6, dtype=np.int64)))

    def update(self, prediction, scores, target):
        records = [dict(label=int(label)) for label in prediction.ids]
        for name, values in scores.items():
            base, steps = local_logit_steps(prediction.labels, records, values, target, prediction.cold)
            self.initial[name] += base
            for threshold, change in steps.items():
                self.events[name][threshold] += change

    def write(self, path, anchor):
        curves = {name: logit_curve(base, self.events[name]) for name, base in self.initial.items()}
        results = {name: matched_pd(curves['paired'], curve, anchor) for name, curve in curves.items() if name != 'paired'}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({'anchor_Pd': anchor, 'matched': results, 'curves': curves}, allow_nan=False))


class BranchControls:
    """Rebuild supports, feature pairs and FIFO state separately for each branch."""
    def __init__(self):
        self.models = {key: PairedResponseEvidence(background_weight=2) for key in ('source_only', 'frame_only')}

    def masks(self, raw, prediction, stream, index):
        from scipy.ndimage import label
        from exp.istd_benchmark.check_reference_density_readout import readout
        output = {}
        for name, logits, threshold in [('source_only', prediction.source_logits, 0.),
                                        ('frame_only', prediction.frame_logits, np.log(.4/.6))]:
            labels, count = label(logits > threshold, np.ones((3, 3)))
            ids = np.arange(1, count + 1)
            centers = geometries(labels, ids, logits)[0]
            patches, references = paired_patches(raw, logits, logits, labels, index)
            features = encode_local(stream.encoder, [local68(raw, center) for center in centers] + patches + references)
            q, p, b = np.split(features, [count, count + len(patches)])
            learner = self.models[name]
            learner.update(p, b)
            output[name] = readout(labels, ids, learner.score(q), learner.updates == 0, 0.)
        return output
