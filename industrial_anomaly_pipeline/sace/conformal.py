"""Asset-level split-conformal calibration and dependency-free metrics."""
from __future__ import annotations

import math

import numpy as np


def conformal_threshold(asset_maxima: np.ndarray, alpha: float) -> float:
    """Threshold t such that P(max healthy score of a new asset > t) <= alpha.

    `asset_maxima` holds ONE number per calibration asset: the largest score it
    reached over its healthy life. Samples within an asset are strongly
    autocorrelated, so they are not exchangeable and a per-sample quantile has
    no validity; whole assets drawn from one fleet are. The bound is finite
    sample and distribution free, given exchangeable assets that were not used
    to fit the model. Returns inf when there are too few assets for `alpha`
    (fewer than ceil(1/alpha) - 1): no finite threshold could honour it.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    m = np.sort(np.asarray(asset_maxima, dtype=np.float64))
    if np.isnan(m).any():
        raise ValueError("asset_maxima contains NaN")
    k = math.ceil((len(m) + 1) * (1 - alpha) - 1e-9)
    return float(m[k - 1]) if 1 <= k <= len(m) else float("inf")


def roc_auc(y_true: np.ndarray, score: np.ndarray) -> float:
    """Tie-aware AUC-ROC (Mann-Whitney U)."""
    y = np.asarray(y_true).astype(bool)
    _, inv, cnt = np.unique(np.asarray(score, dtype=np.float64), return_inverse=True, return_counts=True)
    rank = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]
    p, n = int(y.sum()), int((~y).sum())
    if p == 0 or n == 0:
        return float("nan")
    return float((rank[y].sum() - p * (p + 1) / 2) / (p * n))
