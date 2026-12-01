"""Step 4: build the calibrated half-hourly price forward curve.

Usage:
    python scripts/build_hpfc.py
    python scripts/build_hpfc.py --method additive
"""
import argparse
from pathlib import Path

import pandas as pd

from gbpricing.holidays import load_bank_holidays
from gbpricing.hpfc import build_hpfc, check_calibration, load_forwards

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--method", default="ratio", choices=["ratio", "additive"])
    a = p.parse_args()

    fwd = load_forwards(ROOT / "data/inputs/forwards_monthly.csv")
    shape = pd.read_parquet(ROOT / f"data/processed/shape_factors_{a.method}.parquet")
    hols = load_bank_holidays(ROOT / "data/raw/bank_holidays.json")

    curve = build_hpfc(fwd, shape, hols, method=a.method)
    curve.to_parquet(ROOT / "data/processed/hpfc.parquet", index=False)

    chk = check_calibration(curve, fwd)
    print(f"Saved hpfc.parquet: {len(curve)} half-hours, "
          f"{curve['month'].min():%b %Y} to {curve['month'].max():%b %Y}\n")
    print(chk[["base_gbp_mwh", "curve_base", "peak_gbp_mwh", "curve_peak"]].round(2).to_string())
    print(f"\nLargest calibration error: {chk[['base_error', 'peak_error']].abs().max().max():.2e} GBP/MWh")