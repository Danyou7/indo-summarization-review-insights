"""Bootstrap confidence intervals and paired significance tests for per-example scores.

Paired bootstrap (Koehn, 2004): resample test articles with replacement, recompute
the mean score of both systems on the same resample, and look at the distribution of
the difference. The difference is significant at 5% when its 95% CI excludes 0.
"""

from __future__ import annotations

import numpy as np


def _resample_means(values: np.ndarray, idx: np.ndarray) -> np.ndarray:
    return values[idx].mean(axis=1)


def _indices(n: int, n_resamples: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(n_resamples, n))


def bootstrap_ci(scores, n_resamples: int = 1000, seed: int = 42, alpha: float = 0.05) -> dict:
    """Mean and percentile CI of one system's per-example scores."""
    x = np.asarray(scores, dtype=float)
    means = _resample_means(x, _indices(len(x), n_resamples, seed))
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"mean": x.mean(), "ci_low": lo, "ci_high": hi}


def paired_bootstrap(a, b, n_resamples: int = 1000, seed: int = 42, alpha: float = 0.05) -> dict:
    """Difference mean(a) - mean(b) on the same examples, with CI and one-sided p-value.

    p_value is the share of resamples where a does not beat b (diff <= 0).
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"paired scores need the same examples: {a.shape} vs {b.shape}")
    diffs = _resample_means(a - b, _indices(len(a), n_resamples, seed))
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"diff": (a - b).mean(), "ci_low": lo, "ci_high": hi, "p_value": float((diffs <= 0).mean())}


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    base = rng.normal(30, 10, 2000)
    better = base + 1.0 + rng.normal(0, 3, 2000)  # truly better by ~1 point
    same = base + rng.normal(0, 3, 2000)  # no real difference
    r = paired_bootstrap(better, base)
    assert r["ci_low"] > 0 and r["p_value"] < 0.05, r
    r = paired_bootstrap(same, base)
    assert r["ci_low"] < 0 < r["ci_high"], r
    ci = bootstrap_ci(base)
    assert ci["ci_low"] < ci["mean"] < ci["ci_high"]
    # Same seed -> same result (reproducible).
    assert paired_bootstrap(better, base) == paired_bootstrap(better, base)
    print("bootstrap self-check passed")
