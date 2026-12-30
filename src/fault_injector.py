"""
Six-fault-type sensor fault injector supporting both synchronous 1 h and dual-rate (1 h + 4 h) grids.

Fault types:
  - flatline: constant-value sensor freeze
  - step: abrupt level shift
  - drift: linear ramp drift (zero at onset t0)
  - spike: isolated impulse
  - zero_or_overflow: sustained drop to zero or range overflow
  - noise_amp: localized variance amplification
"""
from typing import Dict, List, Tuple
import numpy as np

FAULT_TYPES = ["flatline", "step", "drift", "spike", "zero_or_overflow", "noise_amp"]


def robust_mad(x: np.ndarray, floor: float = 1e-3) -> float:
    fin = x[np.isfinite(x)]
    if len(fin) < 5:
        return floor
    med = np.median(fin)
    mad = 1.4826 * np.median(np.abs(fin - med))
    return float(max(mad, floor))


def inject_faults_on_fold(
    raw_fold: np.ndarray,
    clean_fold: np.ndarray,
    is_4h_var: List[bool],
    grid_4h_mask: np.ndarray,
    events_per_type: int = 6,
    seed: int = 2020,
    buffer_steps: int = 12,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, object]]]:
    """
    Inject non-overlapping single-station faults onto clean intervals within one CV fold.
    Args:
      raw_fold: (S, L, C) float array
      clean_fold: (S, L, C) bool array
      is_4h_var: length-C bool list indicating 4-hour wet-chemistry channels
      grid_4h_mask: length-L bool array marking 4-hour sampling timestamps
    Returns:
      inj_fold (S, L, C), gt_mask (S, L, C) bool, events metadata list
    """
    rng = np.random.default_rng(seed)
    S, L, C = raw_fold.shape
    inj = raw_fold.copy()
    gt = np.zeros((S, L, C), dtype=bool)
    occupied = np.zeros((S, L, C), dtype=bool)
    events: List[Dict[str, object]] = []

    mad_table = np.zeros((S, C), dtype=np.float64)
    for s in range(S):
        for c in range(C):
            m = clean_fold[s, :, c] & (grid_4h_mask if is_4h_var[c] else True)
            mad_table[s, c] = robust_mad(raw_fold[s, m, c])

    intensities = [("weak", 3.0, 2.0), ("medium", 6.0, 4.0), ("strong", 10.0, 6.0)]

    for ft in FAULT_TYPES:
        placed = 0
        tries = 0
        while placed < events_per_type and tries < events_per_type * 80:
            tries += 1
            s = int(rng.integers(0, S))
            c = int(rng.integers(0, C))
            lvl_name, k_mad, k_noise = intensities[placed % len(intensities)]
            step_stride = 4 if is_4h_var[c] else 1
            if ft == "spike":
                dur_steps = 1
            elif ft in ("flatline", "zero_or_overflow"):
                dur_steps = int(rng.integers(6, 16)) if step_stride == 1 else int(rng.integers(4, 9))
            else:
                dur_steps = int(rng.integers(8, 24)) if step_stride == 1 else int(rng.integers(4, 10))
            dur_h = dur_steps * step_stride
            if L - dur_h - buffer_steps <= buffer_steps:
                continue
            t0 = int(rng.integers(buffer_steps, L - dur_h - buffer_steps))
            if step_stride == 4:
                t0 = t0 - (t0 % 4)
            t1 = t0 + dur_h
            b0, b1 = max(0, t0 - buffer_steps), min(L, t1 + buffer_steps)
            if np.any(occupied[s, b0:b1, c]):
                continue

            idx = np.arange(t0, t1, step_stride)
            if not np.all(clean_fold[s, idx, c]):
                continue
            seg = raw_fold[s, idx, c].copy()
            if not np.all(np.isfinite(seg)):
                continue

            mad = mad_table[s, c]
            sign = 1.0 if rng.random() > 0.5 else -1.0
            if ft == "flatline":
                new_seg = np.full_like(seg, seg[0])
            elif ft == "step":
                new_seg = seg + sign * k_mad * mad
            elif ft == "drift":
                ramp = np.linspace(0.0, sign * k_mad * mad, len(seg))
                new_seg = seg + ramp
            elif ft == "spike":
                new_seg = seg + sign * k_mad * mad
            elif ft == "zero_or_overflow":
                if rng.random() < 0.5:
                    new_seg = np.zeros_like(seg)
                else:
                    new_seg = seg + 15.0 * mad
            else:  # noise_amp
                new_seg = seg + rng.normal(0.0, k_noise * mad, size=len(seg))

            inj[s, idx, c] = new_seg
            gt[s, idx, c] = True
            occupied[s, b0:b1, c] = True
            events.append({
                "fault_type": ft,
                "intensity": lvl_name,
                "station_idx": s,
                "var_idx": c,
                "start_h": int(t0),
                "end_h": int(t1),
                "is_4h": bool(is_4h_var[c]),
            })
            placed += 1

    return inj, gt, events
