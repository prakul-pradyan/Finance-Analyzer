"""
Probability calibration checks.

The categorizer's confidence decides when a transaction is sent to the LLM, so
that confidence should mean what it says: a 0.8 prediction should be right about
80% of the time. Expected calibration error (ECE) measures the gap.
"""
from __future__ import annotations

import numpy as np


def expected_calibration_error(confidence, correct, bins: int = 10) -> float:
    """
    Top-label ECE: bucket predictions by confidence and average the gap between
    each bucket's mean confidence and its accuracy, weighted by bucket size.
    """
    conf = np.asarray(confidence, dtype=float)
    hit = np.asarray(correct, dtype=float)
    if conf.size == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, bins + 1)
    ids = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        mask = ids == b
        if mask.any():
            ece += mask.mean() * abs(conf[mask].mean() - hit[mask].mean())
    return float(ece)
