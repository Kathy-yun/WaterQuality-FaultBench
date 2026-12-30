# WaterQuality-FaultBench

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)

Official de-identified code release for:

> **Fewer false alarms, weaker overflow detection: A cross-basin benchmark of water-quality anomaly detectors**  
> *Submitted to Environmental Modelling & Software (Elsevier)*

`WaterQuality-FaultBench` is a leak-free, cross-basin fault-injection and diagnostic benchmark for multi-station water-quality anomaly detection. It evaluates classical/statistical process control (SPC) baselines (`RuleBaseline`, `Seasonal_Robust_Z`, `EWMA_Chart`, `STL_RPCA`) alongside hyperparameter-tuned deep architectures (`GDN`, `TimesNet`, `Anomaly Transformer`, `USAD`, each with and without Reversible Instance Normalization, `RevIN`) under contiguous seam-free four-fold time-block cross-validation, per-channel VUS-PR evaluation, unfiltered operational alarm-rate auditing, and block-concatenated full-fold paired bootstrap confidence intervals.

---

## Repository Structure

```text
WaterQuality-FaultBench/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── metrics_evaluator.py       # Exact VUS-PR (buffer 0..10), Event-F1, train-only threshold calibration, block-concat paired CI
│   ├── fault_injector.py          # 6 fault types (flatline, step, drift, spike, zero_or_overflow, noise_amp), 1h & dual-rate 1h/4h
│   └── baselines_classical.py     # Strictly train-calibrated RuleBaseline, Seasonal_Robust_Z, EWMA_Chart (seam-free)
└── scripts/
    ├── run_synthetic_dual_rate_demo.py  # Pure-synthetic 5-station x 11-variable (7x1h + 4x4h) end-to-end demo (<15 s on CPU)
    ├── fetch_usgs_huc6_110300.py        # Public-domain USGS NWIS fetcher (5 stations in Kansas, Jan-Sep 2023)
    ├── run_usgs_repro.py                # One-click public USGS HUC6:110300 reproduction pipeline
    └── verify_privacy_and_hashes.py     # Automated privacy audit (0 local paths, 0 restricted data) & SHA256 checksum utility
```

---

## Installation

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Tested on Python 3.9–3.12 with PyTorch 2.1+ (CPU or CUDA GPU; paper experiments ran on Windows 11 with an NVIDIA RTX 4050 6 GB GPU).

---

## Quick Start 1: Pure-Synthetic Dual-Rate Demo (No Network Required, ~10 s)

Verify the complete dual-rate (`7 × 1 h` physical/optical + `4 × 4 h` wet-chemistry, 5 stations) pipeline—including clean-segment extraction, four-fold seam-free CV, six-fault injection, Oracle self-check, classical baselines, RevIN vs. Base autoencoder comparison, and block-concatenated paired bootstrap CIs—on 100% synthetic data:

```bash
python scripts/run_synthetic_dual_rate_demo.py
```

---

## Quick Start 2: Public-Domain USGS HUC6:110300 Reproduction

Download the five public-domain U.S. Geological Survey monitoring stations in Kansas (`07144100`, `375350097262800`, `07143672`, `07144790`, `07144780`; 1 January – 30 September 2023; DOI: `10.5066/F7P55KJN`) and execute the end-to-end benchmark:

```bash
# Step 1: Fetch public-domain USGS RDB streams (resumable, cached locally in ./data/usgs/)
python scripts/fetch_usgs_huc6_110300.py --out-dir ./data/usgs

# Step 2: Run seam-free fault-injection benchmark & block-concatenated 7d/14d paired CIs
python scripts/run_usgs_repro.py --data-dir ./data/usgs --out-dir ./results/usgs
```

---

## Pre-Upload Privacy Verification

Run the built-in auditor at any time to confirm that zero restricted files, zero local drive paths, and zero non-anonymized station identifiers exist in the repository:

```bash
python scripts/verify_privacy_and_hashes.py
```

---

## Restricted Data Statement

The Baiyangdian Lake (2020) multi-station monitoring dataset used in the accompanying manuscript consists of restricted institutional/third-party environmental monitoring records and is **not** redistributed or uploaded in this repository. Only non-reversible aggregated evaluation metrics and anonymized station trajectories (`S1–S5`) appear in the paper. Reviewers and practitioners can verify the entire software pipeline end-to-end using:
1. the public-domain USGS HUC6:110300 watershed pipeline (`scripts/fetch_usgs_huc6_110300.py` + `scripts/run_usgs_repro.py`), and
2. the pure-synthetic dual-rate demo (`scripts/run_synthetic_dual_rate_demo.py`).

---

## Citation

If you use `WaterQuality-FaultBench` in your research, please cite:

```bibtex
@article{waterquality_faultbench_2026,
  title   = {Fewer false alarms, weaker overflow detection: A cross-basin benchmark of water-quality anomaly detectors},
  author  = {[Author 1] and [Author 2] and [Author 3]},
  journal = {Environmental Modelling \& Software},
  year    = {2026},
  note    = {Submitted}
}
```

## License

Released under the [MIT License](LICENSE).
