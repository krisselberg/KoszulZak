"""
Single unified threshold, fixed-LER, paired-bootstrap CI, and Fisher exact test module
for KoszulZak (v2 referee remediation).

Replaces all legacy crossing estimators across the repository.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import fisher_exact

LER_FLOOR = 0.015
DEFAULT_BOOTSTRAP_RESAMPLES = 2000
DEFAULT_BOOTSTRAP_SEED = 2026120899


def sig_to_db(sig: float) -> float:
    return float(-10.0 * math.log10(2.0 * sig * sig))


def unified_crossing(
    x_grid: Sequence[float],
    y_small: Sequence[float],
    y_large: Sequence[float],
    ler_floor: float = LER_FLOOR,
    to_db: bool = True,
) -> Optional[Dict[str, float]]:
    """
    ONE unified finite-size crossing estimator across all files and arms.
    Requires:
      1) max(y_small[i], y_large[i], y_small[i+1], y_large[i+1]) >= ler_floor
      2) strict sign change: d[i] < 0 and d[i+1] >= 0, where d = y_large - y_small
    """
    xs = np.asarray(x_grid, dtype=np.float64)
    y1 = np.asarray(y_small, dtype=np.float64)
    y2 = np.asarray(y_large, dtype=np.float64)
    d = y2 - y1
    for i in range(len(xs) - 1):
        if max(y1[i], y2[i], y1[i + 1], y2[i + 1]) < ler_floor:
            continue
        if d[i] < 0.0 and d[i + 1] >= 0.0:
            denom = d[i + 1] - d[i]
            t = (-d[i] / denom) if denom > 1e-15 else 0.5
            x_star = float(xs[i] + t * (xs[i + 1] - xs[i]))
            ler_at = float(y1[i] + t * (y1[i + 1] - y1[i]))
            out = {"x_th": x_star, "ler_at_crossing": ler_at}
            if to_db:
                out["sigma_th"] = x_star
                out["squeezing_dB"] = sig_to_db(x_star)
            else:
                out["gamma_th"] = x_star
                out["gamma_th_pct"] = 100.0 * x_star
            return out
    return None


def fixed_ler_x(
    x_grid: Sequence[float],
    y_vals: Sequence[float],
    target_ler: float,
    to_db: bool = True,
) -> Optional[Dict[str, float]]:
    """
    Linearly interpolate x where y(x) crosses target_ler from below:
    uses the highest index i with y[i] <= target_ler such that y[i+1] >= target_ler
    (and y[i+1] > y[i]).
    """
    xs = np.asarray(x_grid, dtype=np.float64)
    ys = np.asarray(y_vals, dtype=np.float64)
    best_i = None
    for i in range(len(xs) - 1):
        if ys[i] <= target_ler and ys[i + 1] >= target_ler and ys[i + 1] > ys[i]:
            best_i = i
    if best_i is None:
        return None
    i = best_i
    t = (target_ler - ys[i]) / (ys[i + 1] - ys[i])
    x_star = float(xs[i] + t * (xs[i + 1] - xs[i]))
    out = {"target_ler": float(target_ler), "x_star": x_star}
    if to_db:
        out["sigma_star"] = x_star
        out["squeezing_dB"] = sig_to_db(x_star)
    else:
        out["gamma_star"] = x_star
        out["gamma_star_pct"] = 100.0 * x_star
    return out


def _percentile_ci(samples: np.ndarray) -> Dict[str, Optional[float]]:
    valid = samples[np.isfinite(samples)]
    if len(valid) == 0:
        return {"mean": None, "ci95_lo": None, "ci95_hi": None, "n_valid": 0}
    return {
        "mean": float(np.mean(valid)),
        "ci95_lo": float(np.percentile(valid, 2.5)),
        "ci95_hi": float(np.percentile(valid, 97.5)),
        "n_valid": int(len(valid)),
    }


def bootstrap_fixed_ler(
    x_grid: Sequence[float],
    fail_bits_by_x: Sequence[np.ndarray],
    target_ler: float,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    to_db: bool = True,
) -> Tuple[Dict[str, Optional[float]], np.ndarray]:
    """
    Bootstrap 95% CI for fixed-LER squeezing (or gamma) from per-shot binary fail arrays.
    Returns (summary_dict, boot_samples_array) so paired differences can use identical draws!
    """
    xs = np.asarray(x_grid, dtype=np.float64)
    means = [float(np.mean(arr)) for arr in fail_bits_by_x]
    point = fixed_ler_x(xs, means, target_ler, to_db=to_db)
    rng = np.random.default_rng(seed)
    n_x = len(xs)
    boot_vals = np.full(n_resamples, np.nan, dtype=np.float64)
    # Vectorized index resampling per x point
    boot_curves = np.empty((n_resamples, n_x), dtype=np.float64)
    for j, arr in enumerate(fail_bits_by_x):
        n = len(arr)
        idx = rng.integers(0, n, size=(n_resamples, n))
        boot_curves[:, j] = arr[idx].mean(axis=1)
    for b in range(n_resamples):
        res = fixed_ler_x(xs, boot_curves[b], target_ler, to_db=to_db)
        if res is not None:
            boot_vals[b] = res["squeezing_dB"] if to_db else res["gamma_star_pct"]
    ci = _percentile_ci(boot_vals)
    out = {
        "point": (point["squeezing_dB"] if (point and to_db) else (point["gamma_star_pct"] if point else None)),
        "sigma_star": (point["sigma_star"] if (point and to_db) else None),
        "gamma_star": (point["gamma_star"] if (point and not to_db) else None),
        "ci95_lo": ci["ci95_lo"],
        "ci95_hi": ci["ci95_hi"],
        "n_valid_boot": ci["n_valid"],
        "n_resamples": n_resamples,
    }
    return out, boot_vals


def bootstrap_crossing(
    x_grid: Sequence[float],
    fails_small_by_x: Sequence[np.ndarray],
    fails_large_by_x: Sequence[np.ndarray],
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    to_db: bool = True,
    ler_floor: float = LER_FLOOR,
) -> Tuple[Dict[str, Optional[float]], np.ndarray]:
    """
    Bootstrap 95% CI for unified_crossing from per-shot binary fail arrays.
    Uses identical resample indices when called with the same seed across paired arms!
    """
    xs = np.asarray(x_grid, dtype=np.float64)
    y1 = [float(np.mean(a)) for a in fails_small_by_x]
    y2 = [float(np.mean(a)) for a in fails_large_by_x]
    point = unified_crossing(xs, y1, y2, ler_floor=ler_floor, to_db=to_db)
    rng = np.random.default_rng(seed)
    n_x = len(xs)
    b1 = np.empty((n_resamples, n_x), dtype=np.float64)
    b2 = np.empty((n_resamples, n_x), dtype=np.float64)
    for j in range(n_x):
        a1, a2 = fails_small_by_x[j], fails_large_by_x[j]
        i1 = rng.integers(0, len(a1), size=(n_resamples, len(a1)))
        i2 = rng.integers(0, len(a2), size=(n_resamples, len(a2)))
        b1[:, j] = a1[i1].mean(axis=1)
        b2[:, j] = a2[i2].mean(axis=1)
    boot_vals = np.full(n_resamples, np.nan, dtype=np.float64)
    for b in range(n_resamples):
        res = unified_crossing(xs, b1[b], b2[b], ler_floor=ler_floor, to_db=to_db)
        if res is not None:
            boot_vals[b] = res["squeezing_dB"] if to_db else res["gamma_th_pct"]
    ci = _percentile_ci(boot_vals)
    out = {
        "point": (point["squeezing_dB"] if (point and to_db) else (point["gamma_th_pct"] if point else None)),
        "sigma_th": (point["sigma_th"] if (point and to_db) else None),
        "gamma_th": (point["gamma_th"] if (point and not to_db) else None),
        "ler_at_crossing": (point["ler_at_crossing"] if point else None),
        "ci95_lo": ci["ci95_lo"],
        "ci95_hi": ci["ci95_hi"],
        "n_valid_boot": ci["n_valid"],
        "n_resamples": n_resamples,
    }
    return out, boot_vals


def bootstrap_diff_summary(
    point_a: Optional[float],
    boot_a: np.ndarray,
    point_b: Optional[float],
    boot_b: np.ndarray,
) -> Dict[str, Optional[float]]:
    """Difference summary (A - B) with 95% CI from paired (or independent) bootstrap draws."""
    diff_samples = boot_a - boot_b
    ci = _percentile_ci(diff_samples)
    pt = (float(point_a - point_b)) if (point_a is not None and point_b is not None) else None
    return {
        "diff_point": pt,
        "ci95_lo": ci["ci95_lo"],
        "ci95_hi": ci["ci95_hi"],
        "n_valid_boot": ci["n_valid"],
    }


def fisher_ablation_test(fails_a: np.ndarray, fails_b: np.ndarray) -> Dict[str, float]:
    """Two-sided Fisher exact test comparing logical error counts of arm A vs arm B."""
    ka, na = int(np.sum(fails_a)), int(len(fails_a))
    kb, nb = int(np.sum(fails_b)), int(len(fails_b))
    odds, pval = fisher_exact([[ka, na - ka], [kb, nb - kb]], alternative="two-sided")
    return {
        "k_a": ka,
        "n_a": na,
        "ler_a": ka / na,
        "k_b": kb,
        "n_b": nb,
        "ler_b": kb / nb,
        "odds_ratio": float(odds) if np.isfinite(odds) else float("inf"),
        "p_value": float(pval),
    }
