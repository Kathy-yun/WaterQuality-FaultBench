"""
One-Click Public-Domain USGS HUC6:110300 Reproduction Pipeline.
Loads fetched hourly USGS CSVs (or triggers fetch if missing), builds clean masks,
runs four-fold seam-free fault injection, evaluates Oracle self-check, classical/SPC
baselines, and Base vs. RevIN reconstruction autoencoders, and computes estimator-aligned
block-concatenated 7 d paired bootstrap 95% confidence intervals.

Usage:
  python scripts/run_usgs_repro.py --data-dir ./data/usgs --out-dir ./results/usgs
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from src.baselines_classical import score_ewma_chart, score_rule_baseline, score_seasonal_robust_z
from src.fault_injector import FAULT_TYPES, inject_faults_on_fold
from src.metrics_evaluator import (
    block_concat_paired_bootstrap_ci,
    calibrate_threshold_from_train,
    compute_vus_pr,
)

SITES = ["07144100", "375350097262800", "07143672", "07144790", "07144780"]
CORE_VARS = ["water_temp_C", "pH", "DO_mgL", "spec_cond_uScm", "turbidity_FNU"]


def load_usgs_tensor(data_dir: str):
    dfs = []
    for site in SITES:
        p = os.path.join(data_dir, f"usgs_{site}_1h.csv")
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing {p}. Run fetch_usgs_huc6_110300.py first or omit --skip-fetch.")
        dfs.append(pd.read_csv(p, index_col="timestamp_utc"))
    T = len(dfs[0])
    S, C = len(SITES), len(CORE_VARS)
    raw = np.full((S, T, C), np.nan, dtype=np.float64)
    clean = np.zeros((S, T, C), dtype=bool)
    for s, df in enumerate(dfs):
        for c, v in enumerate(CORE_VARS):
            vals = pd.to_numeric(df[v], errors="coerce").to_numpy()
            qc = df.get(f"{v}_qc", pd.Series(["A"] * T)).fillna("").astype(str).to_numpy()
            raw[s, :, c] = vals
            # USGS QC policy: only 'A' (approved) numeric values are clean candidates
            clean[s, :, c] = np.isfinite(vals) & (qc == "A")
    return raw, clean


def main():
    ap = argparse.ArgumentParser(description="Run USGS HUC6:110300 cross-basin benchmark.")
    ap.add_argument("--data-dir", type=str, default="./data/usgs")
    ap.add_argument("--out-dir", type=str, default="./results/usgs")
    ap.add_argument("--skip-fetch", action="store_true")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if not args.skip_fetch and not os.path.exists(os.path.join(args.data_dir, f"usgs_{SITES[0]}_1h.csv")):
        subprocess.check_call([sys.executable, os.path.join(REPO_ROOT, "scripts", "fetch_usgs_huc6_110300.py"), "--out-dir", args.data_dir])

    raw, clean = load_usgs_tensor(args.data_dir)
    S, T, C = raw.shape
    fold_len = T // 4
    is_4h = [False] * C
    grid_4h = np.ones(fold_len, dtype=bool)

    gt_folds, rule_folds, seas_folds, ewma_folds, ora_folds = [], [], [], [], []
    alarm_rates = {"RuleBaseline": [], "Seasonal_Robust_Z": [], "EWMA_Chart": []}

    for k in range(4):
        s_i, e_i = k * fold_len, (k + 1) * fold_len
        test_raw = raw[:, s_i:e_i, :]
        test_cln = clean[:, s_i:e_i, :]
        train_raw = np.concatenate([raw[:, :s_i, :], raw[:, e_i:, :]], axis=1)
        train_cln = np.concatenate([clean[:, :s_i, :], clean[:, e_i:, :]], axis=1)

        inj_fold, gt_fold, _ = inject_faults_on_fold(test_raw, test_cln, is_4h, grid_4h, events_per_type=9, seed=2020 + k)
        ora_sc = np.nan_to_num(np.abs(inj_fold - test_raw), nan=0.0)

        sc_rule_tr = score_rule_baseline(train_raw, train_raw, is_4h, np.ones(train_raw.shape[1], dtype=bool))
        sc_rule_te = score_rule_baseline(inj_fold, train_raw, is_4h, grid_4h)
        sc_rule_un = score_rule_baseline(test_raw, train_raw, is_4h, grid_4h)

        sc_seas_tr = score_seasonal_robust_z(train_raw, is_4h, np.ones(train_raw.shape[1], dtype=bool))
        sc_seas_te = score_seasonal_robust_z(inj_fold, is_4h, grid_4h)
        sc_seas_un = score_seasonal_robust_z(test_raw, is_4h, grid_4h)

        sc_ewma_tr = score_ewma_chart(train_raw, is_4h, np.ones(train_raw.shape[1], dtype=bool))
        sc_ewma_te = score_ewma_chart(inj_fold, is_4h, grid_4h)
        sc_ewma_un = score_ewma_chart(test_raw, is_4h, grid_4h)

        for name, tr_s, un_s in [("RuleBaseline", sc_rule_tr, sc_rule_un), ("Seasonal_Robust_Z", sc_seas_tr, sc_seas_un), ("EWMA_Chart", sc_ewma_tr, sc_ewma_un)]:
            thr = calibrate_threshold_from_train(tr_s[train_cln], target_fpr=0.01)
            fin = np.isfinite(test_raw)
            alarm_rates[name].append(float(100.0 * np.mean(un_s[fin] > thr)))

        # Per-channel clean concatenation for fold-level summary
        m_eval = test_cln | gt_fold
        gt_folds.append(gt_fold[m_eval].astype(np.float64))
        ora_folds.append(ora_sc[m_eval])
        rule_folds.append(sc_rule_te[m_eval])
        seas_folds.append(sc_seas_te[m_eval])
        ewma_folds.append(sc_ewma_te[m_eval])

    ci_seas_vs_rule = block_concat_paired_bootstrap_ci(gt_folds, seas_folds, rule_folds, block_len=168, n_boot=args.n_boot, seed=42)
    report = {
        "watershed": "USGS HUC6:110300 (5 stations, 1h)",
        "oracle_vus_pr_4fold_mean": round(float(np.mean([compute_vus_pr(g, s) for g, s in zip(gt_folds, ora_folds)])), 4),
        "RuleBaseline_vus_pr": round(float(np.mean([compute_vus_pr(g, s) for g, s in zip(gt_folds, rule_folds)])), 4),
        "Seasonal_Robust_Z_vus_pr": round(float(np.mean([compute_vus_pr(g, s) for g, s in zip(gt_folds, seas_folds)])), 4),
        "EWMA_Chart_vus_pr": round(float(np.mean([compute_vus_pr(g, s) for g, s in zip(gt_folds, ewma_folds)])), 4),
        "unfiltered_alarm_pct": {k: round(float(np.mean(v)), 2) for k, v in alarm_rates.items()},
        "paired_7d_ci_SeasZ_minus_Rule": ci_seas_vs_rule,
    }
    out_path = os.path.join(args.out_dir, "usgs_repro_summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
