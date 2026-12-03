from __future__ import annotations

import torch

import torch.nn.functional as F

def class_relationship_loss(student_logits, teacher_logits, threshold=.75, temperature=.07):
    if student_logits.shape != teacher_logits.shape or student_logits.ndim != 4:
        raise ValueError('Aligned BCHW logits are required')
    if student_logits.shape[1] < 2 or not 0 < threshold < 1 or temperature <= 0:
        raise ValueError('At least two classes and valid threshold/temperature required')
    teacher_logits = teacher_logits.detach()
    log_u = F.log_softmax(student_logits, dim=1)
    u, v = log_u.exp(), F.softmax(teacher_logits, dim=1)
    hard = (v > threshold).to(u.dtype)
    # Stable log(1-u_c), including saturated single-foreground heads.
    normalizer = torch.logsumexp(student_logits, dim=1)
    log_not_u = torch.stack([
        torch.logsumexp(torch.cat([student_logits[:, :c], student_logits[:, c+1:]], dim=1), dim=1) - normalizer
        for c in range(student_logits.shape[1])
    ], dim=1)
    segmentation = -(hard * log_u + (1-hard) * log_not_u).mean()
    positive = (u * v).sum(dim=1)
    inter_negative = u.sum(dim=1) * v.sum(dim=1) - positive
    intra_negative = u.sum(dim=1).square() - u.square().sum(dim=1)
    # Eq.3: the three class-relation sums, exponentiated with temperature.
    # Logsumexp gives the same ratio without exponentiation overflow.
    logits = torch.stack([positive, inter_negative, intra_negative], dim=1) / temperature
    contrastive = -F.log_softmax(logits, dim=1)[:, 0].mean()
    consistency = inter_negative.mean()
    return dict(segmentation=segmentation, contrastive=contrastive, consistency=consistency,
                total=segmentation + contrastive + consistency)

def binary_class_logits(foreground_logits):
    if foreground_logits.ndim != 4 or foreground_logits.shape[1] != 1:
        raise ValueError('Expected a single foreground logit map')
    return torch.cat([torch.zeros_like(foreground_logits), foreground_logits], dim=1)

@torch.no_grad()
def parameter_ema(student, teacher, rate=.98):
    if not 0 <= rate <= 1:
        raise ValueError('Invalid EMA rate')
    for current, historical in zip(student.parameters(), teacher.parameters(), strict=True):
        historical.mul_(rate).add_(current, alpha=1-rate)
