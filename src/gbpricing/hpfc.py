"""Step 4: half-hourly price forward curve (HPFC), calibrated to forward prices.

Inputs
    forwards: one row per delivery month with baseload and peak prices (£/MWh).
    shape:    smoothed shape factors from Step 3.

Method
    1. Build every half-hour in the forward months and add time features.
    2. Raw curve = month's baseload x shape factor (ratio) or + offset (additive).
    3. Calibrate: within each month, shift the peak half-hours so their average
       equals the peak forward, and the off-peak half-hours so their average equals
       the implied off-peak price

           offpeak = (base x N_all - peak x N_peak) / (N_all - N_peak)

       Baseload and peak are time-weighted averages, so after this step the curve
       reproduces both forward prices exactly. That is what makes it arbitrage-free:
       buying the curve's half-hours in a block costs the same as the traded block.

A constant shift (not a scaling) is used because it works even when the raw
block average is near zero, and it preserves the shape's half-hour differences.
"""
from __future__ import annotations

import pandas as pd

from .calendar import settlement_index
from .features import add_time_features


def load_forwards(path) -> pd.DataFrame:
    """Read the forwards CSV: columns month (YYYY-MM), base_gbp_mwh, peak_gbp_mwh."""
    f = pd.read_csv(path, comment="#")
    f["month"] = pd.to_datetime(f["month"]).dt.to_period("M").dt.to_timestamp()
    if (f["peak_gbp_mwh"] < f["base_gbp_mwh"]).any():
        raise ValueError("peak below base in some month: check the forwards file")
    return f[["month", "base_gbp_mwh", "peak_gbp_mwh"]]


def implied_offpeak(base: float, peak: float, n_all: int, n_peak: int) -> float:
    return (base * n_all - peak * n_peak) / (n_all - n_peak)


def build_hpfc(forwards: pd.DataFrame, shape: pd.DataFrame, bank_holidays=(),
               method: str = "ratio", peak_includes_bank_holidays: bool = True) -> pd.DataFrame:
    """Calibrated half-hourly curve covering every month in ``forwards``."""
    start = forwards["month"].min()
    end = forwards["month"].max() + pd.offsets.MonthEnd(0)
    grid = add_time_features(settlement_index(start, end), bank_holidays, peak_includes_bank_holidays)
    grid["month_of_year"] = grid["month"].dt.month
    grid = grid.merge(shape, on=["month_of_year", "day_type", "slot"], how="left")
    if grid["shape_factor"].isna().any():
        raise ValueError("shape factors missing for some half-hours")
    grid = grid.merge(forwards, on="month", how="left")

    if method == "ratio":
        grid["raw_gbp_mwh"] = grid["base_gbp_mwh"] * grid["shape_factor"]
    elif method == "additive":
        grid["raw_gbp_mwh"] = grid["base_gbp_mwh"] + grid["shape_factor"]
    else:
        raise ValueError("method must be 'ratio' or 'additive'")

    parts = []
    for month, g in grid.groupby("month"):
        g = g.copy()
        base, peak = g["base_gbp_mwh"].iat[0], g["peak_gbp_mwh"].iat[0]
        n_all, n_peak = len(g), int(g["is_peak"].sum())
        targets = {True: peak, False: implied_offpeak(base, peak, n_all, n_peak)}
        for flag, target in targets.items():
            m = g["is_peak"] == flag
            g.loc[m, "price_gbp_mwh"] = g.loc[m, "raw_gbp_mwh"] + (target - g.loc[m, "raw_gbp_mwh"].mean())
        parts.append(g)
    out = pd.concat(parts, ignore_index=True)
    return out[["utc_start", "settlement_date", "settlement_period", "local_start", "month",
                "day_type", "slot", "is_peak", "shape_factor", "raw_gbp_mwh", "price_gbp_mwh"]]


def check_calibration(hpfc: pd.DataFrame, forwards: pd.DataFrame) -> pd.DataFrame:
    """Curve averages next to the forward prices; errors should be ~0."""
    g = hpfc.groupby("month")
    out = pd.DataFrame({
        "curve_base": g["price_gbp_mwh"].mean(),
        "curve_peak": hpfc[hpfc["is_peak"]].groupby("month")["price_gbp_mwh"].mean(),
    }).join(forwards.set_index("month"))
    out["base_error"] = out["curve_base"] - out["base_gbp_mwh"]
    out["peak_error"] = out["curve_peak"] - out["peak_gbp_mwh"]
    return out