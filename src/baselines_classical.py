"""
Strictly train-calibrated, seam-free classical/SPC baselines for WaterQuality-FaultBench:
  - RuleBaseline (causal rolling median + explicit constant-run flatline counter + physical range check)
  - Seasonal_Robust_Z (causal rolling diurnal/seasonal robust z-score)
  - EWMA_Chart (exponentially weighted moving average control chart)
"""
from typing import List
import numpy as np


def _causal_roll_stats(x: np.ndarray, win: int) -> tuple:
    n = len(x)
    med = np.zeros(n, dtype=np.float64)
    mad = np.ones(n, dtype=np.float64)
    for t in range(n):
        lo = max(0, t - win)
        w = x[lo : t + 1]
        fin = w[np.isfinite(w)]
        if len(fin) >= 3:
            m = np.median(fin)
            med[t] = m
            mad[t] = max(1.4826 * np.median(np.abs(fin - m)), 1e-3)
        elif t > 0:
            med[t] = med[t - 1]
            mad[t] = mad[t - 1]
    return med, mad


def score_rule_baseline(
    values_fold: np.ndarray,
    train_ref: np.ndarray,
    is_4h_var: List[bool],
    grid_4h_mask: np.ndarray,
    win_1h: int = 48,
    win_4h: int = 18,
) -> np.ndarray:
    """Seam-free RuleBaseline combining causal robust residual, constant-run counter, and train bounds."""
    S, L, C = values_fold.shape
    scores = np.zeros((S, L, C), dtype=np.float64)
    for s in range(S):
        for c in range(C):
            tr = train_ref[s, :, c]
            tr_fin = tr[np.isfinite(tr)]
            lo_q = np.percentile(tr_fin, 0.5) if len(tr_fin) > 10 else -1e9
            hi_q = np.percentile(tr_fin, 99.5) if len(tr_fin) > 10 else 1e9
            span = max(hi_q - lo_q, 1e-3)

            idx = np.where(grid_4h_mask)[0] if is_4h_var[c] else np.arange(L)
            x = values_fold[s, idx, c]
            med, mad = _causal_roll_stats(x, win_4h if is_4h_var[c] else win_1h)
            z = np.abs(x - med) / mad

            # Explicit constant-run counter (structural flatline detector)
            run = np.zeros(len(x), dtype=np.float64)
            for i in range(1, len(x)):
                if np.isfinite(x[i]) and np.isfinite(x[i - 1]) and abs(x[i] - x[i - 1]) < 1e-9:
                    run[i] = run[i - 1] + 1.0
            flat_score = np.maximum(0.0, run - 3.0) * 1.5

            # Soft bound violation relative to training fold span
            bound_score = np.maximum(0.0, np.maximum(lo_q - x, x - hi_q)) / (0.15 * span)
            sc = np.nan_to_num(np.maximum.reduce([z, flat_score, bound_score]), nan=0.0)
            scores[s, idx, c] = sc
    return scores


def score_seasonal_robust_z(
    values_fold: np.ndarray,
    is_4h_var: List[bool],
    grid_4h_mask: np.ndarray,
    win_1h: int = 168,
    win_4h: int = 42,
) -> np.ndarray:
    """Seam-free causal seasonal-adaptive robust z-score."""
    S, L, C = values_fold.shape
    scores = np.zeros((S, L, C), dtype=np.float64)
    for s in range(S):
        for c in range(C):
            idx = np.where(grid_4h_mask)[0] if is_4h_var[c] else np.arange(L)
            x = values_fold[s, idx, c]
            med, mad = _causal_roll_stats(x, win_4h if is_4h_var[c] else win_1h)
            scores[s, idx, c] = np.nan_to_num(np.abs(x - med) / mad, nan=0.0)
    return scores


def score_ewma_chart(
    values_fold: np.ndarray,
    is_4h_var: List[bool],
    grid_4h_mask: np.ndarray,
    lam: float = 0.25,
) -> np.ndarray:
    """Seam-free causal EWMA control chart."""
    S, L, C = values_fold.shape
    scores = np.zeros((S, L, C), dtype=np.float64)
    for s in range(S):
        for c in range(C):
            idx = np.where(grid_4h_mask)[0] if is_4h_var[c] else np.arange(L)
            x = values_fold[s, idx, c]
            n = len(x)
            ewma = np.zeros(n, dtype=np.float64)
            ewvar = np.ones(n, dtype=np.float64)
            sc = np.zeros(n, dtype=np.float64)
            init = x[np.isfinite(x)][0] if np.any(np.isfinite(x)) else 0.0
            ewma[0] = init
            for i in range(1, n):
                val = x[i] if np.isfinite(x[i]) else ewma[i - 1]
                diff = val - ewma[i - 1]
                sc[i] = abs(diff) / max(np.sqrt(ewvar[i - 1]), 1e-3)
                ewma[i] = lam * val + (1.0 - lam) * ewma[i - 1]
                ewvar[i] = lam * (diff ** 2) + (1.0 - lam) * ewvar[i - 1]
            scores[s, idx, c] = np.nan_to_num(sc, nan=0.0)
    return scores
