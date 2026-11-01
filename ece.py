"""Calibration metrics.

D2 scope:
- Standard 10-bin equal-width ECE (Guo et al. 2017), for direct comparison
  with Tian 2023.

D7 extension plan (methodology Section 6.2):
- KDE-ECE (Zhang et al. 2020, arXiv:2003.07329), via netcal or a local
  implementation.
- KS calibration error (Gupta et al. 2021, ICLR, arXiv:2006.12800).
- Smoothed ECE (Blasiok & Nakkiran 2024, arXiv:2309.12236), using RBF kernel
  smoothing.

Bootstrap CI: Section 9.4, enabled in D9.
"""

from __future__ import annotations

import numpy as np


def expected_calibration_error(
    confidences: np.ndarray,
    correctness: np.ndarray,
    num_bins: int = 10,
) -> float:
    """Standard equal-width ECE (Guo et al. 2017).

    confidences: [N] in [0, 1].
    correctness: [N] in {0, 1}.
    """
    confidences = np.asarray(confidences, dtype=np.float64)
    correctness = np.asarray(correctness, dtype=np.float64)
    n = len(confidences)
    if n == 0:
        return float("nan")

    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    for b in range(num_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        if b == num_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        count = int(mask.sum())
        if count == 0:
            continue
        bin_conf = confidences[mask].mean()
        bin_acc = correctness[mask].mean()
        ece += (count / n) * abs(bin_conf - bin_acc)
    return float(ece)


def bin_counts(confidences: np.ndarray, num_bins: int = 10) -> np.ndarray:
    """Counts of confidences per bin for the D4 verbalized-output histogram."""
    edges = np.linspace(0.0, 1.0, num_bins + 1)
    counts, _ = np.histogram(np.asarray(confidences), bins=edges)
    return counts


def grid_concentration_ratio(confidences: np.ndarray, grid: np.ndarray, eps: float = 0.01) -> float:
    """Fraction of confidences within ±eps of any grid point.

    Tests the H2 empirical premise (methodology Sections 3.2 and 10/F0).
    Example grid: np.linspace(0.0, 1.0, 11) for 0.0, 0.1, ..., 1.0.
    """
    confidences = np.asarray(confidences, dtype=np.float64)
    if len(confidences) == 0:
        return float("nan")
    distances = np.min(np.abs(confidences[:, None] - grid[None, :]), axis=1)
    return float(np.mean(distances <= eps))


def gini_coefficient(confidences: np.ndarray, num_bins: int = 100) -> float:
    """Discreteness measure: Gini over fine-grained histogram.

    1.0 means mass concentrated in one bin; 0.0 means uniform.
    """
    counts = bin_counts(confidences, num_bins=num_bins).astype(np.float64)
    total = counts.sum()
    if total == 0:
        return float("nan")
    sorted_counts = np.sort(counts)
    n = len(sorted_counts)
    cumulative = np.cumsum(sorted_counts) / total
    # Gini = 1 - 2 * AUC of Lorenz curve approximation
    gini = 1.0 - 2.0 * np.mean(cumulative) + 1.0 / n
    return float(gini)


# ---------------------------------------------------------------------------
# D7: Robust ECE estimators (methodology §6.2)
# ---------------------------------------------------------------------------

def kde_ece(
    confidences: np.ndarray,
    correctness: np.ndarray,
    bandwidth: float = 0.05,
) -> float:
    """KDE-ECE (Zhang et al. 2020, Mix-n-Match, arXiv:2003.07329).

    Nadaraya-Watson reliability + KDE density:
        E[Y|C=c_i] = Σ_j K_h(c_i − c_j) y_j / Σ_j K_h(c_i − c_j)
        ECE_KDE = (1/N) Σ_i |E[Y|C=c_i] − c_i|

    Bin-free estimator used to check whether the Section 3.2 grid-alignment
    artifact is removed.
    """
    c = np.asarray(confidences, dtype=np.float64)
    y = np.asarray(correctness, dtype=np.float64)
    n = len(c)
    if n == 0:
        return float("nan")
    diff = c[:, None] - c[None, :]
    K = np.exp(-0.5 * (diff / bandwidth) ** 2)
    denom = K.sum(axis=1)
    num = K @ y
    reliability = np.where(denom > 0, num / denom, 0.0)
    return float(np.mean(np.abs(reliability - c)))


def ks_calibration(
    confidences: np.ndarray,
    correctness: np.ndarray,
) -> float:
    """KS calibration error (Gupta et al. 2021, ICLR, arXiv:2006.12800).

    Sort by confidence, then normalize the maximum absolute cumulative
    deviation of (y - c) by N.
    Binning-free, distribution-free global statistic. 0 = well calibrated.
    """
    c = np.asarray(confidences, dtype=np.float64)
    y = np.asarray(correctness, dtype=np.float64)
    n = len(c)
    if n == 0:
        return float("nan")
    order = np.argsort(c)
    cum_dev = np.cumsum(y[order] - c[order]) / n
    return float(np.max(np.abs(cum_dev)))


def smoothed_ece(
    confidences: np.ndarray,
    correctness: np.ndarray,
    bandwidth: float | None = None,
    grid_size: int = 1001,
) -> float:
    """Smoothed ECE (Błasiok & Nakkiran 2024, arXiv:2309.12236, ICLR).

    Estimate both reliability and density after RBF kernel smoothing, yielding
    a consistent estimator.
        smoothed_reliability(c) = Σ_i K_h(c − c_i) y_i / Σ_i K_h(c − c_i)
        smoothed_density(c)     ∝ Σ_i K_h(c − c_i)
        ECE_sm = ∫ |reliability(c) − c| · density(c) dc / ∫ density(c) dc

    Automatic bandwidth: Silverman's rule of thumb (1.06 sigma N^{-1/5}),
    with lower bound 1e-3.
    """
    c = np.asarray(confidences, dtype=np.float64)
    y = np.asarray(correctness, dtype=np.float64)
    n = len(c)
    if n == 0:
        return float("nan")
    if bandwidth is None:
        bandwidth = max(1.06 * float(np.std(c)) * n ** (-1.0 / 5.0), 1e-3)
    grid = np.linspace(0.0, 1.0, grid_size)
    diff = grid[:, None] - c[None, :]
    K = np.exp(-0.5 * (diff / bandwidth) ** 2)
    denom = K.sum(axis=1)
    num = K @ y
    reliability = np.where(denom > 0, num / denom, 0.0)
    density = denom  # unnormalized; the constant cancels in the ratio
    total = density.sum()
    if total == 0:
        return float("nan")
    weights = density / total
    return float(np.sum(np.abs(reliability - grid) * weights))
