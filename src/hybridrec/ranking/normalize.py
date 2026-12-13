"""Score normalisation utilities."""

from __future__ import annotations

import numpy as np


def minmax_rows(scores: np.ndarray) -> np.ndarray:
    """Scale every row to ``[0, 1]``; constant rows become all zeros.

    Non-finite values (e.g. ``-inf`` used as a mask) are ignored when computing
    the range and mapped to ``0``.
    """
    scores = np.asarray(scores, dtype=np.float32)
    if scores.ndim != 2:
        raise ValueError("minmax_rows expects a 2-D array")
    finite = np.isfinite(scores)
    safe_low = np.where(finite, scores, np.inf).min(axis=1, keepdims=True)
    safe_high = np.where(finite, scores, -np.inf).max(axis=1, keepdims=True)
    span = safe_high - safe_low
    valid = np.isfinite(span) & (span > 1e-12)
    span = np.where(valid, span, 1.0)
    low = np.where(valid, safe_low, 0.0)
    out = np.where(valid, (np.where(finite, scores, low) - low) / span, 0.0)
    return out.astype(np.float32)
