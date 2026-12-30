"""
Pure-Synthetic Dual-Rate Demo (5 stations x 11 variables: 7 x 1 h + 4 x 4 h).
Runs completely offline in ~10 seconds on CPU with ZERO restricted data.

Demonstrates end-to-end:
  1. Synthetic multi-station dual-rate water-quality stream generation (diurnal + seasonal shift).
  2. Contiguous 4-fold seam-free CV + 6-fault MAD-scaled injection aligned to 1 h and 4 h grids.
  3. Oracle self-check (exact 1.000 on step/spike/zero_or_overflow/noise_amp; expected onset <1.0 on flatline/drift).
  4. Strictly train-calibrated classical baselines (RuleBaseline, Seasonal_Robust_Z, EWMA_Chart).
  5. Lightweight PyTorch Autoencoder (Base vs. +RevIN) demonstrating seasonal alarm-rate reduction
     alongside sustained zero_or_overflow attenuation.
  6. Estimator-aligned block-concatenated 7 d paired bootstrap 95% confidence interval.

Usage:
  python scripts/run_synthetic_dual_rate_demo.py
"""
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from src.baselines_classical import score_ewma_chart, score_rule_baseline, score_seasonal_robust_z
from src.fault_injector import FAULT_TYPES, inject_faults_on_fold
from src.metrics_evaluator import (
    block_concat_paired_bootstrap_ci,
    calibrate_threshold_from_train,
    compute_vus_pr,
)


def generate_synthetic_dual_rate_network(S: int = 5, T: int = 1600, seed: int = 42):
    """Generate 100% synthetic 5-station x 11-variable (7x1h + 4x4h) dual-rate data with seasonal shift."""
    rng = np.random.default_rng(seed)
    t = np.arange(T, dtype=np.float64)
    grid_4h = (np.arange(T) % 4) == 0
    is_4h = [False] * 7 + [True] * 4  # 7 hourly optical/physical + 4 four-hour wet-chemistry

    raw = np.full((S, T, 11), np.nan, dtype=np.float64)
    clean = np.zeros((S, T, 11), dtype=bool)

    # Shared seasonal trend (+2.5 sigma shift across the record) + diurnal cycle + station offset
    seasonal = 2.5 * np.sin(2.0 * np.pi * t / (2.0 * T)) + 1.5 * (t / T)
    diurnal = 0.6 * np.sin(2.0 * np.pi * t / 24.0)

    for c in range(11):
        base_scale = 10.0 if c < 7 else 2.0
        for s in range(S):
            st_bias = rng.normal(0.0, 0.4)
            series = base_scale + 1.2 * seasonal + (diurnal if c < 7 else 0.0) + st_bias + rng.normal(0.0, 0.25, T)
            if is_4h[c]:
                raw[s, grid_4h, c] = series[grid_4h]
                clean[s, grid_4h, c] = True
            else:
                raw[s, :, c] = series
                clean[s, :, c] = True
    return raw, clean, is_4h, grid_4h


class SimpleWindowAE(nn.Module):
    """Minimal reconstruction autoencoder with optional per-window RevIN for fast CPU demo."""
    def __init__(self, win: int = 16, use_revin: bool = False):
        super().__init__()
        self.win = win
        self.use_revin = use_revin
        self.net = nn.Sequential(
            nn.Linear(win, 12),
            nn.ReLU(),
            nn.Linear(12, 6),
            nn.ReLU(),
            nn.Linear(6, 12),
            nn.ReLU(),
            nn.Linear(12, win),
        )

    def forward(self, x):
        if self.use_revin:
            mu = x.mean(dim=-1, keepdim=True)
            sd = x.std(dim=-1, keepdim=True).clamp(min=1e-3)
            xn = (x - mu) / sd
            return self.net(xn) * sd + mu
        return self.net(x)


def fit_and_score_ae(train_raw: np.ndarray, test_inj: np.ndarray, test_unfilt: np.ndarray, use_revin: bool, seed: int = 101):
    """Train a fast per-channel windowed AE on 1h channels (seam-free) to illustrate RevIN trade-off."""
    torch.manual_seed(seed)
    win = 16
    S, L_tr, C = train_raw.shape
    L_te = test_inj.shape[1]

    # Global train z-norm (standard static normalization before optional RevIN)
    mu_g = np.nanmean(train_raw, axis=1, keepdims=True)
    sd_g = np.maximum(np.nanstd(train_raw, axis=1, keepdims=True), 1e-3)

    def make_windows(arr):
        norm = np.nan_to_num((arr - mu_g) / sd_g, nan=0.0)
        ws = []
        for s in range(S):
            for c in range(7):  # 1h channels
                x = norm[s, :, c]
                for i in range(0, len(x) - win, 4):
                    ws.append(x[i : i + win])
        return torch.tensor(np.array(ws, dtype=np.float32))

    X_tr = make_windows(train_raw)
    model = SimpleWindowAE(win=win, use_revin=use_revin)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(12):
        opt.zero_grad()
        loss = ((model(X_tr) - X_tr) ** 2).mean()
        loss.backward()
        opt.step()

    def score_tensor(arr):
        norm = np.nan_to_num((arr - mu_g) / sd_g, nan=0.0)
        L = arr.shape[1]
        sc = np.zeros((S, L, C), dtype=np.float64)
        model.eval()
        with torch.no_grad():
            for s in range(S):
                for c in range(7):
                    x = norm[s, :, c]
                    if L < win:
                        continue
                    w_arr = np.lib.stride_tricks.sliding_window_view(x, win)
                    wt = torch.tensor(w_arr, dtype=torch.float32)
                    rec = model(wt).numpy()
                    err = np.abs(rec[:, -1] - w_arr[:, -1])
                    sc[s, win - 1 :, c] = err
        return sc

    return score_tensor(train_raw), score_tensor(test_inj), score_tensor(test_unfilt)


def main():
    t0 = time.perf_counter()
    print("=== WaterQuality-FaultBench: Pure-Synthetic Dual-Rate Demo (5 st x 11 vars: 7x1h + 4x4h) ===")
    raw, clean, is_4h, grid_4h_all = generate_synthetic_dual_rate_network(S=5, T=1600, seed=42)
    S, T, C = raw.shape
    fold_len = T // 4

    oracle_by_ft = {ft: [] for ft in FAULT_TYPES}
    scores_collect = {m: [] for m in ["RuleBaseline", "Seasonal_Robust_Z", "EWMA_Chart", "AE_Base", "AE_RevIN"]}
    gt_collect = []
    ov_scores = {"AE_Base": [], "AE_RevIN": []}
    ov_gt = []
    alarms = {m: [] for m in ["RuleBaseline", "Seasonal_Robust_Z", "AE_Base", "AE_RevIN"]}

    for k in range(4):
        s_i, e_i = k * fold_len, (k + 1) * fold_len
        test_raw, test_cln = raw[:, s_i:e_i, :], clean[:, s_i:e_i, :]
        grid_4h = grid_4h_all[s_i:e_i]
        train_raw = np.concatenate([raw[:, :s_i, :], raw[:, e_i:, :]], axis=1)
        train_cln = np.concatenate([clean[:, :s_i, :], clean[:, e_i:, :]], axis=1)
        grid_4h_tr = np.concatenate([grid_4h_all[:s_i], grid_4h_all[e_i:]])

        inj_fold, gt_fold, events = inject_faults_on_fold(test_raw, test_cln, is_4h, grid_4h, events_per_type=6, seed=2020 + k)
        ora = np.nan_to_num(np.abs(inj_fold - test_raw), nan=0.0)

        for ft in FAULT_TYPES:
            sub_gt = np.zeros_like(gt_fold)
            for ev in events:
                if ev["fault_type"] == ft:
                    stride = 4 if ev["is_4h"] else 1
                    idx = np.arange(ev["start_h"], ev["end_h"], stride)
                    sub_gt[ev["station_idx"], idx, ev["var_idx"]] = True
            if sub_gt.any():
                m_f = (test_cln | sub_gt) & (~(gt_fold & (~sub_gt)))
                oracle_by_ft[ft].append(compute_vus_pr(sub_gt[m_f], ora[m_f]))

        sc_rule_tr = score_rule_baseline(train_raw, train_raw, is_4h, grid_4h_tr)
        sc_rule_te = score_rule_baseline(inj_fold, train_raw, is_4h, grid_4h)
        sc_rule_un = score_rule_baseline(test_raw, train_raw, is_4h, grid_4h)

        sc_seas_tr = score_seasonal_robust_z(train_raw, is_4h, grid_4h_tr)
        sc_seas_te = score_seasonal_robust_z(inj_fold, is_4h, grid_4h)
        sc_seas_un = score_seasonal_robust_z(test_raw, is_4h, grid_4h)

        sc_ewma_te = score_ewma_chart(inj_fold, is_4h, grid_4h)

        ae_b_tr, ae_b_te, ae_b_un = fit_and_score_ae(train_raw, inj_fold, test_raw, use_revin=False, seed=101 + k)
        ae_r_tr, ae_r_te, ae_r_un = fit_and_score_ae(train_raw, inj_fold, test_raw, use_revin=True, seed=101 + k)

        for name, tr_s, un_s in [("RuleBaseline", sc_rule_tr, sc_rule_un), ("Seasonal_Robust_Z", sc_seas_tr, sc_seas_un), ("AE_Base", ae_b_tr, ae_b_un), ("AE_RevIN", ae_r_tr, ae_r_un)]:
            m_tr = train_cln[:, :, :7] if name.startswith("AE") else train_cln
            m_te = test_cln[:, :, :7] if name.startswith("AE") else test_cln
            thr = calibrate_threshold_from_train((tr_s[:, :, :7] if name.startswith("AE") else tr_s)[m_tr], target_fpr=0.01)
            alarms[name].append(float(100.0 * np.mean((un_s[:, :, :7] if name.startswith("AE") else un_s)[m_te] > thr)))

        m_eval = test_cln | gt_fold
        gt_collect.append(gt_fold[m_eval].astype(np.float64))
        scores_collect["RuleBaseline"].append(sc_rule_te[m_eval])
        scores_collect["Seasonal_Robust_Z"].append(sc_seas_te[m_eval])
        scores_collect["EWMA_Chart"].append(sc_ewma_te[m_eval])
        scores_collect["AE_Base"].append(ae_b_te[m_eval])
        scores_collect["AE_RevIN"].append(ae_r_te[m_eval])

        # Sustained zero_or_overflow subset on 1h channels
        sub_ov = np.zeros((S, fold_len, 7), dtype=bool)
        for ev in events:
            if ev["fault_type"] == "zero_or_overflow" and not ev["is_4h"]:
                sub_ov[ev["station_idx"], ev["start_h"] : ev["end_h"], ev["var_idx"]] = True
        if sub_ov.any():
            ov_gt.append(sub_ov.reshape(-1).astype(np.float64))
            ov_scores["AE_Base"].append(ae_b_te[:, :, :7].reshape(-1))
            ov_scores["AE_RevIN"].append(ae_r_te[:, :, :7].reshape(-1))

    print("\n1. Oracle Self-Check (4-fold mean VUS-PR):")
    for ft in FAULT_TYPES:
        print(f"   {ft:18s}: {np.mean(oracle_by_ft[ft]):.4f}")

    print("\n2. Dual-Rate 4-Fold Mean VUS-PR & Unfiltered Alarm Rate (1% train-clean FPR):")
    for m in ["RuleBaseline", "Seasonal_Robust_Z", "EWMA_Chart", "AE_Base", "AE_RevIN"]:
        v = float(np.mean([compute_vus_pr(g, s) for g, s in zip(gt_collect, scores_collect[m])]))
        al = f"{np.mean(alarms[m]):.2f}%" if m in alarms else "—"
        print(f"   {m:18s}: VUS-PR = {v:.4f} | Unfiltered Alarm = {al}")

    ci_demo = block_concat_paired_bootstrap_ci(gt_collect, scores_collect["AE_RevIN"], scores_collect["RuleBaseline"], block_len=168, n_boot=200, seed=42)
    print(f"\n3. Block-Concatenated 7 d Paired CI (AE_RevIN - RuleBaseline): delta={ci_demo['point_delta']:+.4f}, 95% CI={ci_demo['ci_95']}")
    if ov_gt:
        ov_b = float(np.mean([compute_vus_pr(g, s) for g, s in zip(ov_gt, ov_scores["AE_Base"])]))
        ov_r = float(np.mean([compute_vus_pr(g, s) for g, s in zip(ov_gt, ov_scores["AE_RevIN"])]))
        print(f"4. RevIN Zero/Overflow Trade-Off (1h channels): AE_Base={ov_b:.4f} -> AE_RevIN={ov_r:.4f} (delta={ov_r-ov_b:+.4f})")
    print(f"\nDemo completed cleanly in {time.perf_counter() - t0:.1f}s (ZERO restricted data used).")


if __name__ == "__main__":
    main()
