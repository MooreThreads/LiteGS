"""Select the primitives to retain after coverage-budgeted growth."""

import math
from typing import NamedTuple

import torch


_RGB_THRESHOLD = 1.0861312095724554e-05
_ALIGNMENT = 128


class PrimitiveSelection(NamedTuple):
    keep_mask: torch.Tensor
    raw_count: int
    retained_count: int
    threshold: float


@torch.no_grad()
def select_primitives(scores: torch.Tensor, threshold_scale: float = 1.0) -> PrimitiveSelection:
    """Rank by score, breaking ties in original primitive order."""
    if scores.ndim != 1 or scores.numel() == 0 or scores.is_complex():
        raise ValueError("Expected a nonempty vector of real primitive scores")
    scores = scores.to(torch.float64)
    if not (torch.isfinite(scores) & (scores >= 0)).all():
        raise ValueError("Primitive scores must be finite and nonnegative")
    if not math.isfinite(threshold_scale) or threshold_scale < 0:
        raise ValueError("Threshold scale must be finite and nonnegative")

    threshold = _RGB_THRESHOLD * threshold_scale
    raw_count = int((scores > threshold).count_nonzero())
    population = scores.numel()
    minimum = max(raw_count, (population + 9) // 10)
    retained_count = min(population, (minimum + _ALIGNMENT - 1) // _ALIGNMENT * _ALIGNMENT)
    if retained_count == population:
        keep = torch.ones_like(scores, dtype=torch.bool)
    else:
        keep = torch.zeros_like(scores, dtype=torch.bool)
        order = scores.argsort(descending=True, stable=True)
        keep[order[:retained_count]] = True
    return PrimitiveSelection(keep, raw_count, retained_count, threshold)
