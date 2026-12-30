"""
Model-agnostic evaluation metrics and estimator-aligned block-concatenated
full-fold paired bootstrap inference for WaterQuality-FaultBench.

All thresholds are calibrated strictly on training-fold clean scores (zero test leakage).
"""
from typing import Dict, List, Tuple
import numpy as np


def extract_segments(binary: np.ndarray) -> List[Tuple[int, int]]:
    segs: List[Tuple[int, int]] = []
    n = len(binary)
    in_seg = False
    s = 0
    for i in range(n):
        if binary[i] and not in_seg:
            in_seg = True
            s = i
        elif not binary[i] and in_seg:
            segs.append((s, i))
            in_seg = False
    if in_seg:
        segs.append((s, n))
    return segs


def calibrate_threshold_from_train(train_scores: np.ndarray, target_fpr: float = 0.01) -> float:
    """Strictly leakage-free threshold calibration using ONLY train-fold clean scores."""
    fin = train_scores[np.isfinite(train_scores)]
    if len(fin) == 0:
        return float("inf")
    q = 100.0 * (1.0 - float(target_fpr))
    return float(np.percentile(fin, np.clip(q, 0.0, 100.0)))


def compute_vus_pr(gt: np.ndarray, scores: np.ndarray, max_buffer: int = 10) -> float:
    """
    Buffer-tolerant Volume Under the Precision-Recall Surface (VUS-PR; Paparrizos et al., 2022)
    integrated over buffer widths l = 0..max_buffer.
    """
    gt_b = (gt > 0).astype(np.float64)
    if gt_b.sum() == 0:
        return 0.0
    n = len(gt_b)
    segs = extract_segments(gt_b > 0)
    order = np.argsort(-scores, kind="mergesort")
    ranks = np.arange(1, n + 1, dtype=np.float64)

    pr_areas = []
    for buf in range(0, max_buffer + 1):
        soft_gt = gt_b.copy()
        if buf > 0:
            for s, e in segs:
                for d in range(1, buf + 1):
                    w = 1.0 - d / (buf + 1.0)
                    if s - d >= 0 and w > soft_gt[s - d]:
                        soft_gt[s - d] = w
                    if e - 1 + d < n and w > soft_gt[e - 1 + d]:
                        soft_gt[e - 1 + d] = w
        sorted_soft = soft_gt[order]
        cum_tp = np.cumsum(sorted_soft)
        prec = np.minimum(1.0, cum_tp / ranks)
        rec = np.minimum(1.0, cum_tp / (gt_b.sum() + 1e-12))
        hit_one = np.where(rec >= 1.0 - 1e-12)[0]
        if len(hit_one) > 0:
            end_i = int(hit_one[0]) + 1
            rec = rec[:end_i]
            prec = prec[:end_i]
        rec_full = np.concatenate([[0.0], rec])
        prec_full = np.concatenate([[prec[0]], prec])
        pr_areas.append(float(np.trapz(prec_full, rec_full)))
    return float(np.mean(pr_areas))


def compute_event_f1(gt: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    gt_segs = extract_segments(gt > 0)
    pred_segs = extract_segments(pred > 0)
    if not gt_segs:
        return {"event_precision": 0.0, "event_recall": 0.0, "event_f1": 0.0}
    tp_gt = sum(1 for gs, ge in gt_segs if np.any(pred[gs:ge] > 0))
    tp_pred = sum(1 for ps, pe in pred_segs if np.any(gt[ps:pe] > 0))
    rec = tp_gt / len(gt_segs)
    prec = (tp_pred / len(pred_segs)) if pred_segs else 0.0
    f1 = 2.0 * prec * rec / (prec + rec + 1e-12)
    return {"event_precision": round(prec, 4), "event_recall": round(rec, 4), "event_f1": round(f1, 4)}


def block_concat_paired_bootstrap_ci(
    gt_folds: List[np.ndarray],
    scores_a_folds: List[np.ndarray],
    scores_b_folds: List[np.ndarray],
    block_len: int = 168,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Estimator-aligned block-concatenated full-fold paired bootstrap CI for (Model A - Model B).
    Resamples contiguous blocks with replacement within each fold using identical indices for A and B,
    concatenates back to full-fold length, recomputes exact full-fold VUS-PR, and averages across folds.
    """
    n_folds = len(gt_folds)
    rng = np.random.default_rng(seed)

    pt_deltas = []
    boot_deltas = np.zeros((n_boot, n_folds), dtype=np.float64)

    for k in range(n_folds):
        g = gt_folds[k]
        sa = scores_a_folds[k]
        sb = scores_b_folds[k]
        n = len(g)
        pt_deltas.append(compute_vus_pr(g, sa) - compute_vus_pr(g, sb))

        slices = [(bs, min(bs + block_len, n)) for bs in range(0, n, block_len)]
        kf = len(slices)
        b_idx = rng.integers(0, kf, size=(n_boot, kf))
        for b in range(n_boot):
            idx = b_idx[b]
            g_cat = np.concatenate([g[slices[j][0] : slices[j][1]] for j in idx])
            if g_cat.sum() == 0:
                boot_deltas[b, k] = np.nan
                continue
            sa_cat = np.concatenate([sa[slices[j][0] : slices[j][1]] for j in idx])
            sb_cat = np.concatenate([sb[slices[j][0] : slices[j][1]] for j in idx])
            boot_deltas[b, k] = compute_vus_pr(g_cat, sa_cat) - compute_vus_pr(g_cat, sb_cat)

    mean_boot = np.nanmean(boot_deltas, axis=1)
    lo, hi = np.nanpercentile(mean_boot, [2.5, 97.5])
    return {
        "point_delta": round(float(np.mean(pt_deltas)), 4),
        "boot_mean_delta": round(float(np.nanmean(mean_boot)), 4),
        "ci_95": [round(float(lo), 4), round(float(hi), 4)],
        "significant": bool(lo > 0.0 or hi < 0.0),
        "n_boot": n_boot,
        "block_len": block_len,
    }
