from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import stats as sps


def bootstrap_dist(values: np.ndarray, fn: Callable[[np.ndarray], float], clusters: np.ndarray | None = None, n: int = 2000, seed: int = 0) -> tuple[float, np.ndarray]:
    """Point estimate and bootstrap replicates, resampling clusters (default: rows) with replacement."""
    values = np.asarray(values)
    est = float(fn(values))
    if len(values) < 2:
        return est, np.full(n, np.nan)
    rng = np.random.default_rng(seed)
    if clusters is None:
        return est, np.array([fn(values[i]) for i in rng.integers(0, len(values), size=(n, len(values)))])
    uniq, inv = np.unique(clusters, return_inverse=True)
    members = [np.flatnonzero(inv == c) for c in range(len(uniq))]
    boots = np.empty(n)
    for b in range(n):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        boots[b] = fn(values[np.concatenate([members[c] for c in pick])])
    return est, boots


def cluster_bootstrap(values: np.ndarray, fn: Callable[[np.ndarray], float], clusters: np.ndarray | None = None, n: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Percentile CI resampling clusters (default: rows) with replacement."""
    est, boots = bootstrap_dist(values, fn, clusters, n, seed)
    if np.isnan(boots).all():
        return est, float("nan"), float("nan")
    lo, hi = np.nanquantile(boots, [alpha / 2, 1 - alpha / 2])
    return est, float(lo), float(hi)


def equivalence(values: np.ndarray, margin: float, clusters: np.ndarray | None = None, alpha: float = 0.05, n: int = 2000, seed: int = 0) -> dict:
    """TOST on the mean: equivalent iff the (1 - 2 alpha) bootstrap CI lies inside (-margin, margin)."""
    est, boots = bootstrap_dist(np.asarray(values, dtype=np.float64), np.nanmean, clusters, n, seed)
    lo, hi = np.nanquantile(boots, [alpha, 1 - alpha])
    p = max(float(np.nanmean(boots <= -margin)), float(np.nanmean(boots >= margin)))
    return {"effect": est, "lo90": float(lo), "hi90": float(hi), "margin": margin, "p_tost": p, "equivalent": bool(-margin < lo and hi < margin)}


def mean_ci(x: np.ndarray, clusters: np.ndarray | None = None, **kw) -> tuple[float, float, float]:
    return cluster_bootstrap(np.asarray(x, dtype=np.float64), np.nanmean, clusters, **kw)


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Mann-Whitney AUC; higher score = more likely member."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float("nan")
    r = sps.rankdata(np.concatenate([pos, neg]))
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def auc_delong(pos: np.ndarray, neg: np.ndarray) -> tuple[float, float]:
    """AUC and its DeLong standard error."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    m, n = len(pos), len(neg)
    a = auc(pos, neg)
    if m < 2 or n < 2:
        return a, float("nan")
    tz = sps.rankdata(np.concatenate([pos, neg]))
    v10 = (tz[:m] - sps.rankdata(pos)) / n
    v01 = 1 - (tz[m:] - sps.rankdata(neg)) / m
    return a, float(np.sqrt(v10.var(ddof=1) / m + v01.var(ddof=1) / n))


def auc_ci(pos: np.ndarray, neg: np.ndarray, alpha: float = 0.05) -> tuple[float, float, float]:
    """AUC with a DeLong normal-approximation CI, clipped to [0, 1]."""
    a, se = auc_delong(pos, neg)
    if not np.isfinite(se):
        return a, float("nan"), float("nan")
    z = sps.norm.ppf(1 - alpha / 2)
    return a, float(max(0.0, a - z * se)), float(min(1.0, a + z * se))


def roc(pos: np.ndarray, neg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scores = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    order = np.argsort(-scores, kind="stable")
    tp, fp = np.cumsum(labels[order]), np.cumsum(1 - labels[order])
    return np.concatenate([[0], fp / max(1, len(neg))]), np.concatenate([[0], tp / max(1, len(pos))])


def tpr_at_fpr(pos: np.ndarray, neg: np.ndarray, fpr: float) -> float:
    """TPR at the largest threshold with FPR <= fpr."""
    if len(neg) * fpr < 1:
        return float("nan")
    f, t = roc(np.asarray(pos, float), np.asarray(neg, float))
    return float(t[f <= fpr].max())


def mutual_information_bits(a: np.ndarray, b: np.ndarray) -> float:
    """MI in bits between two discrete label arrays, from Miller-Madow-corrected entropies."""
    a, b = np.unique(a, return_inverse=True)[1], np.unique(b, return_inverse=True)[1]
    n = len(a)
    joint = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(joint, (a, b), 1)

    def h(counts: np.ndarray) -> float:
        p = counts[counts > 0] / n
        return float(-(p * np.log2(p)).sum() + (len(p) - 1) / (2 * n * np.log(2)))

    return h(joint.sum(1)) + h(joint.sum(0)) - h(joint.ravel())


def permutation_null(fn: Callable[[np.ndarray], float], y: np.ndarray, n: int = 200, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.array([fn(rng.permutation(y)) for _ in range(n)])


def holm(pvals: dict[str, float]) -> dict[str, float]:
    keys = sorted(pvals, key=pvals.get)
    m, out, running = len(keys), {}, 0.0
    for i, k in enumerate(keys):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        out[k] = running
    return out
