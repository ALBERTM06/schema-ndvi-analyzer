# src/analysis.py
"""Pure-pandas analysis: no Earth Engine and no Streamlit, so it is fully unit-testable."""
from __future__ import annotations

import pandas as pd

from src.config import (
    DEGRADATION_WINDOWS_DAYS,
    GRID_DEGRADED_DELTA,
    GRID_WATCH_DELTA,
    HIGH_STRESS_PCT,
    LOW_NDVI_FLOOR,
    LOW_CONFIDENCE_SCENES,
    MILD_WATCH_PCT,
    MIN_AOI_COVERAGE,
    MIN_SCENES_PER_WINDOW,
    PRIMARY_WINDOW_DAYS,
)

TABLE_COLUMNS = ["date", "mean_ndvi", "valid_frac", "rolling_mean", "change_pct", "status"]


def merge_scenes(df_scenes: pd.DataFrame, min_coverage: float = MIN_AOI_COVERAGE) -> pd.DataFrame:
    """Collapse per-scene rows to one row per date, then drop low-coverage dates.

    Same-day tiles are combined with a coverage-weighted mean. Summed coverage is capped at 1.0
    (overlapping tiles can double count a little, which is acceptable for screening).
    """
    empty = pd.DataFrame(
        {
            "date": pd.Series(dtype="datetime64[ns]"),
            "mean_ndvi": pd.Series(dtype="float64"),
            "valid_frac": pd.Series(dtype="float64"),
        }
    )
    if df_scenes is None or df_scenes.empty:
        return empty

    df = df_scenes.dropna(subset=["mean_ndvi", "valid_frac"]).copy()
    df = df[df["valid_frac"] > 0]
    if df.empty:
        return empty

    df["weighted"] = df["mean_ndvi"] * df["valid_frac"]
    daily = df.groupby("date", as_index=False).agg(
        weighted=("weighted", "sum"), valid_frac=("valid_frac", "sum")
    )
    daily["mean_ndvi"] = daily["weighted"] / daily["valid_frac"]
    daily["valid_frac"] = daily["valid_frac"].clip(upper=1.0)
    daily = daily[daily["valid_frac"] >= min_coverage]
    return daily[["date", "mean_ndvi", "valid_frac"]].sort_values("date").reset_index(drop=True)


def window_stats(df: pd.DataFrame, ref_date, window_days: int) -> dict:
    """Mean NDVI of (ref-N, ref] versus (ref-2N, ref-N], both in calendar days."""
    ref = pd.Timestamp(ref_date)
    span = pd.Timedelta(days=window_days)
    dates = df["date"]
    current = df.loc[(dates > ref - span) & (dates <= ref), "mean_ndvi"]
    previous = df.loc[(dates > ref - 2 * span) & (dates <= ref - span), "mean_ndvi"]

    current_mean = float(current.mean()) if len(current) else None
    previous_mean = float(previous.mean()) if len(previous) else None

    pct_change = None
    enough = len(current) >= MIN_SCENES_PER_WINDOW and len(previous) >= MIN_SCENES_PER_WINDOW
    if enough and previous_mean is not None and previous_mean > 0:
        pct_change = (current_mean - previous_mean) / previous_mean * 100.0

    return {
        "window_days": window_days,
        "current_mean": current_mean,
        "previous_mean": previous_mean,
        "n_current": int(len(current)),
        "n_previous": int(len(previous)),
        "pct_change": pct_change,
    }

def is_low_confidence(stats: dict) -> bool:
    """True when either comparison window rests on very few clear dates."""
    return min(stats["n_current"], stats["n_previous"]) < LOW_CONFIDENCE_SCENES


def longer_term_declines(summary: dict, primary_window: int = PRIMARY_WINDOW_DAYS) -> list[str]:
    """Labels like '90-day -15.1%' for non-primary windows at or beyond the high-stress threshold."""
    return [
        f"{w}-day {s['pct_change']:+.1f}%"
        for w, s in summary["deltas"].items()
        if w != primary_window and s["pct_change"] is not None and s["pct_change"] <= HIGH_STRESS_PCT
    ]

def classify_status(pct_change, current_mean) -> str:
    """Heuristic canopy status from the primary-window change and level."""
    if current_mean is not None and current_mean < LOW_NDVI_FLOOR:
        return "High Stress"
    if pct_change is None:
        return "Insufficient data"
    if pct_change <= HIGH_STRESS_PCT:
        return "High Stress"
    if pct_change <= MILD_WATCH_PCT:
        return "Mild Watch"
    return "Healthy"


def build_timeseries_table(daily: pd.DataFrame) -> pd.DataFrame:
    """Add a time-based rolling mean and an as-of-date change % and status to each row."""
    if daily.empty:
        dtypes = {"date": "datetime64[ns]", "status": "object"}
        return pd.DataFrame(
            {c: pd.Series(dtype=dtypes.get(c, "float64")) for c in TABLE_COLUMNS}
        )

    out = daily.sort_values("date").reset_index(drop=True).copy()
    out["rolling_mean"] = (
        out.set_index("date")["mean_ndvi"].rolling(f"{PRIMARY_WINDOW_DAYS}D").mean().to_numpy()
    )

    changes, statuses = [], []
    for ref in out["date"]:
        stats = window_stats(out, ref, PRIMARY_WINDOW_DAYS)
        changes.append(stats["pct_change"])
        statuses.append(classify_status(stats["pct_change"], stats["current_mean"]))

    out["change_pct"] = pd.Series(changes, dtype="float64")
    out["status"] = statuses
    return out[TABLE_COLUMNS]


def latest_summary(table: pd.DataFrame, ref_date, windows=DEGRADATION_WINDOWS_DAYS) -> dict:
    """Window deltas and status as of ref_date (the user's selected end date)."""
    deltas = {w: window_stats(table, ref_date, w) for w in windows}
    primary = deltas[windows[0]]
    return {
        "ref_date": pd.Timestamp(ref_date),
        "deltas": deltas,
        "status": classify_status(primary["pct_change"], primary["current_mean"]),
    }


def classify_cell(delta_ndvi) -> str:
    """Label a grid cell from its NDVI change (recent window minus prior window)."""
    if delta_ndvi is None or pd.isna(delta_ndvi):
        return "No data"
    if delta_ndvi <= GRID_DEGRADED_DELTA:
        return "Degraded"
    if delta_ndvi <= GRID_WATCH_DELTA:
        return "Watch"
    return "Stable"
