"""
Public-Domain USGS NWIS Multi-Station Water-Quality Fetcher (RDB + gzip).
Targets five co-located monitoring stations in Kansas HUC6:110300
(Little Arkansas River & Cheney Reservoir, 1 January - 30 September 2023).
Reference: U.S. Geological Survey (2023), https://doi.org/10.5066/F7P55KJN

Usage:
  python scripts/fetch_usgs_huc6_110300.py --out-dir ./data/usgs
"""
import argparse
import gzip
import json
import os
import time
import urllib.error
import urllib.request
from typing import Dict, List

import numpy as np
import pandas as pd

WATERSHED_ID = "HUC6:110300 (Little Arkansas River & Cheney Reservoir, KS)"
DATE_CHUNKS = [
    ("2023Q1", "2023-01-01", "2023-03-31"),
    ("2023Q2", "2023-04-01", "2023-06-30"),
    ("2023Q3", "2023-07-01", "2023-09-30"),
]

STATIONS = [
    {"site_no": "07144100", "name": "L ARKANSAS R NR SEDGWICK, KS", "params": ["00010", "00095", "00300", "00400", "63680", "99133"]},
    {"site_no": "375350097262800", "name": "L ARKANSAS R UPSTREAM OF ASR FAC NR SEDGWICK, KS", "params": ["00010", "00095", "00300", "00400", "63680", "99133"]},
    {"site_no": "07143672", "name": "L ARKANSAS R AT HWY 50 NR HALSTEAD, KS", "params": ["00010", "00095", "00300", "00400", "63680", "99133"]},
    {"site_no": "07144790", "name": "CHENEY RE NR CHENEY, KS", "params": ["00010", "00095", "00300", "00400", "63680"]},
    {"site_no": "07144780", "name": "NF NINNESCAH R AB CHENEY RE, KS", "params": ["00010", "00095", "00300", "00400", "63680"]},
]

PARAM_NAMES = {
    "00010": "water_temp_C",
    "00400": "pH",
    "00300": "DO_mgL",
    "00095": "spec_cond_uScm",
    "63680": "turbidity_FNU",
    "99133": "nitrate_nitrite_mgL",
}

TZ_OFFSETS = {"UTC": 0, "GMT": 0, "CST": -6, "CDT": -5, "EST": -5, "EDT": -4}
HEADERS = {"User-Agent": "WaterQuality-FaultBench/1.0 (academic reproducibility)", "Accept-Encoding": "gzip"}


def fetch_rdb_text(url: str, timeout: int = 90) -> str:
    last_err = None
    for wait_s in [3, 6, 12, 20, 30]:
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                if (resp.headers.get("Content-Encoding") or "").lower() == "gzip" or raw[:2] == b"\x1f\x8b":
                    raw = gzip.decompress(raw)
                return raw.decode("utf-8", errors="replace")
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
            last_err = exc
            time.sleep(wait_s)
    raise RuntimeError(f"Failed to fetch {url}: {last_err}")


def parse_rdb_to_hourly(rdb_texts: List[str], params: List[str]) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for txt in rdb_texts:
        lines = [ln for ln in txt.splitlines() if ln and not ln.startswith("#")]
        if len(lines) < 3:
            continue
        cols = lines[0].split("\t")
        dt_i = cols.index("datetime")
        tz_i = cols.index("tz_cd") if "tz_cd" in cols else -1
        p_cols = {}
        for p in params:
            matches = [i for i, c in enumerate(cols) if c.endswith(f"_{p}")]
            if matches:
                p_cols[p] = (matches[0], matches[0] + 1 if matches[0] + 1 < len(cols) else -1)
        for ln in lines[2:]:
            parts = ln.split("\t")
            if len(parts) <= dt_i:
                continue
            dt_str = parts[dt_i]
            tz = parts[tz_i] if (tz_i >= 0 and tz_i < len(parts)) else "UTC"
            ts = pd.Timestamp(dt_str) - pd.Timedelta(hours=TZ_OFFSETS.get(tz, 0))
            rec: Dict[str, object] = {"timestamp_utc": ts}
            for p, (vi, ci) in p_cols.items():
                pname = PARAM_NAMES[p]
                raw_v = parts[vi] if vi < len(parts) else ""
                raw_c = parts[ci] if (ci >= 0 and ci < len(parts)) else ""
                try:
                    rec[pname] = float(raw_v)
                except ValueError:
                    rec[pname] = np.nan
                rec[f"{pname}_qc"] = raw_c
            rows.append(rec)

    full_idx = pd.date_range("2023-01-01 00:00:00", "2023-09-30 23:00:00", freq="1h")
    if not rows:
        return pd.DataFrame(index=full_idx)
    df = pd.DataFrame(rows).set_index("timestamp_utc").sort_index()
    num_cols = [PARAM_NAMES[p] for p in params if PARAM_NAMES[p] in df.columns]
    qc_cols = [f"{c}_qc" for c in num_cols if f"{c}_qc" in df.columns]
    hourly_num = df[num_cols].resample("1h").mean().reindex(full_idx)
    hourly_qc = df[qc_cols].resample("1h").first().reindex(full_idx)
    return pd.concat([hourly_num, hourly_qc], axis=1)


def main():
    ap = argparse.ArgumentParser(description="Fetch public-domain USGS HUC6:110300 hourly water-quality data.")
    ap.add_argument("--out-dir", type=str, default="./data/usgs", help="Local output directory")
    args = ap.parse_args()

    cache_dir = os.path.join(args.out_dir, "raw_cache")
    os.makedirs(cache_dir, exist_ok=True)
    summary = {"watershed": WATERSHED_ID, "stations": []}

    for st in STATIONS:
        site_no = st["site_no"]
        rdb_texts = []
        for tag, d0, d1 in DATE_CHUNKS:
            cpath = os.path.join(cache_dir, f"{site_no}_{tag}.rdb")
            if os.path.exists(cpath):
                txt = open(cpath, "r", encoding="utf-8").read()
            else:
                p_str = ",".join(st["params"])
                url = (
                    f"https://waterservices.usgs.gov/nwis/iv/?format=rdb&sites={site_no}"
                    f"&startDT={d0}&endDT={d1}&parameterCd={p_str}&siteStatus=all"
                )
                print(f"Fetching USGS {site_no} ({tag})...", flush=True)
                txt = fetch_rdb_text(url)
                with open(cpath, "w", encoding="utf-8") as f:
                    f.write(txt)
                time.sleep(1.0)
            rdb_texts.append(txt)

        df_h = parse_rdb_to_hourly(rdb_texts, st["params"])
        out_csv = os.path.join(args.out_dir, f"usgs_{site_no}_1h.csv")
        df_h.to_csv(out_csv, index_label="timestamp_utc")
        summary["stations"].append({"site_no": site_no, "rows": len(df_h), "csv": os.path.basename(out_csv)})
        print(f"  Saved {out_csv} ({len(df_h)} hourly rows)", flush=True)

    with open(os.path.join(args.out_dir, "usgs_fetch_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("USGS HUC6:110300 fetch complete.", flush=True)


if __name__ == "__main__":
    main()
