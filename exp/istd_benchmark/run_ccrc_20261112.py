from __future__ import annotations

import copy

import hashlib

import random

from pathlib import Path

import numpy as np

import torch

from torch import nn

from torch.nn import functional as F

from exp.tta_methods import collect_prediction_head

from thermaltta.components.ccrc import binary_class_logits, class_relationship_loss, parameter_ema

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

class LogitModel(nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network
        self.current_logits = None
        self.head_name, head = collect_prediction_head(network)
        self.handle = head.register_forward_hook(self.capture)

    def capture(self, module, inp, output):
        self.current_logits = output

    def forward(self, image):
        self.current_logits = None
        self.network(image)
        if self.current_logits is None:
            raise RuntimeError('Prediction-head hook did not run')
        return F.interpolate(self.current_logits, image.shape[-2:], mode='bilinear', align_corners=False)

def snapshot(student, teacher, optimizer, progress, contract):
    return copy.deepcopy(dict(student=student.state_dict(), teacher=teacher.state_dict(), optimizer=optimizer.state_dict(),
        progress=progress, contract=contract, python_rng=random.getstate(), numpy_rng=np.random.get_state(),
        torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None))

def restore(state, student, teacher, optimizer):
    student.load_state_dict(state['student'])
    teacher.load_state_dict(state['teacher'])
    optimizer.load_state_dict(state['optimizer'])
    random.setstate(state['python_rng'])
    np.random.set_state(state['numpy_rng'])
    torch.set_rng_state(state['torch_rng'].cpu())
    if state['cuda_rng'] is not None:
        torch.cuda.set_rng_state_all([v.cpu() for v in state['cuda_rng']])
    return copy.deepcopy(state['progress'])

def save_checkpoint(path, value):
    temporary = path.with_suffix('.tmp')
    torch.save(value, temporary)
    temporary.replace(path)

def update(student, teacher, optimizer, weak, strong):
    optimizer.zero_grad(set_to_none=True)
    prediction = binary_class_logits(student(strong))
    with torch.no_grad():
        pseudo_prediction = binary_class_logits(teacher(weak))
    losses = class_relationship_loss(prediction, pseudo_prediction)
    if not all(torch.isfinite(value) for value in losses.values()):
        raise RuntimeError('Nonfinite CCRC objective')
    losses['total'].backward()
    for parameter in student.parameters():
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
            raise RuntimeError('Nonfinite CCRC gradient')
    optimizer.step()
    parameter_ema(student, teacher)
    return {name: value.detach().item() for name, value in losses.items()}
