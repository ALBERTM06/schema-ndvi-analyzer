# tests/test_analysis.py
import pandas as pd
import pytest

from src.analysis import (
    build_timeseries_table,
    classify_cell,
    classify_status,
    latest_summary,
    merge_scenes,
    window_stats,
    is_low_confidence,
    longer_term_declines,
)
from src.config import ESTATES, get_bbox_center
from src.grid import build_grid


def _series(values, start="2026-01-01"):
    """One clear scene per day with full coverage."""
    dates = pd.date_range(start, periods=len(values), freq="D")
    return pd.DataFrame({"date": dates, "mean_ndvi": values, "valid_frac": 1.0})


def _drop_series():
    """30 days at 0.8, then 30 days at 0.6 -> a -25% change in the latest 30-day window."""
    return _series([0.8] * 30 + [0.6] * 30)


# --- config helpers -------------------------------------------------------------
def test_bbox_center_matches_known_estate():
    lat, lon = get_bbox_center(ESTATES["Ithekahuno Estate (Nyeri)"]["bbox"])
    assert lat == pytest.approx(-0.505)
    assert lon == pytest.approx(37.045)


# --- merge_scenes ---------------------------------------------------------------
def test_merge_scenes_weights_same_day_tiles_by_coverage():
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-01-01", "2026-01-01"]),
            "mean_ndvi": [0.8, 0.4],
            "valid_frac": [0.75, 0.25],
        }
    )
    out = merge_scenes(df)
    assert len(out) == 1
    assert out.loc[0, "mean_ndvi"] == pytest.approx(0.7)
    assert out.loc[0, "valid_frac"] == pytest.approx(1.0)


def test_merge_scenes_drops_low_coverage_dates():
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-01-01", "2026-01-06"]),
            "mean_ndvi": [0.7, 0.02],
            "valid_frac": [0.9, 0.2],
        }
    )
    out = merge_scenes(df)
    assert list(out["date"]) == [pd.Timestamp("2026-01-01")]


def test_merge_scenes_handles_empty_input():
    empty = pd.DataFrame(columns=["date", "mean_ndvi", "valid_frac"])
    assert merge_scenes(empty).empty


# --- window logic ---------------------------------------------------------------
def test_window_stats_detects_25_percent_drop():
    df = _drop_series()
    stats = window_stats(df, "2026-03-01", 30)
    assert stats["n_current"] == 30
    assert stats["n_previous"] == 30
    assert stats["pct_change"] == pytest.approx(-25.0)


def test_window_stats_needs_enough_scenes():
    df = _series([0.8])
    stats = window_stats(df, "2026-01-01", 30)
    assert stats["pct_change"] is None
    assert stats["current_mean"] == pytest.approx(0.8)


def test_latest_summary_reports_all_windows():
    summary = latest_summary(_drop_series(), "2026-03-01")
    assert set(summary["deltas"]) == {30, 60, 90}
    assert summary["deltas"][30]["pct_change"] == pytest.approx(-25.0)
    assert summary["deltas"][60]["pct_change"] is None  # no data before the 60-day window
    assert summary["status"] == "High Stress"

# --- confidence + longer-term decline note ---------------------------------------
def test_is_low_confidence_flags_sparse_windows():
    assert is_low_confidence({"n_current": 2, "n_previous": 2}) is True
    assert is_low_confidence({"n_current": 3, "n_previous": 2}) is True
    assert is_low_confidence({"n_current": 3, "n_previous": 3}) is False


def test_longer_term_declines_reports_only_non_primary_windows_past_threshold():
    summary = {"deltas": {30: {"pct_change": -20.0}, 60: {"pct_change": -5.1}, 90: {"pct_change": -15.1}}}
    assert longer_term_declines(summary) == ["90-day -15.1%"]


def test_longer_term_declines_ignores_missing_values():
    summary = {"deltas": {30: {"pct_change": 4.0}, 60: {"pct_change": None}, 90: {"pct_change": -2.0}}}
    assert longer_term_declines(summary) == []

# --- status classification ------------------------------------------------------
@pytest.mark.parametrize(
    "pct, mean, expected",
    [
        (-20.0, 0.6, "High Stress"),
        (-15.0, 0.6, "High Stress"),
        (-10.0, 0.6, "Mild Watch"),
        (-8.0, 0.6, "Mild Watch"),
        (-2.0, 0.6, "Healthy"),
        (None, 0.6, "Insufficient data"),
        (-2.0, 0.2, "High Stress"),
    ],
)
def test_classify_status(pct, mean, expected):
    assert classify_status(pct, mean) == expected


def test_build_timeseries_table_columns_and_status():
    table = build_timeseries_table(_drop_series())
    assert list(table.columns) == [
        "date", "mean_ndvi", "valid_frac", "rolling_mean", "change_pct", "status",
    ]
    assert table["status"].iloc[0] == "Insufficient data"
    assert table["status"].iloc[-1] == "High Stress"


def test_build_timeseries_table_empty():
    empty = merge_scenes(pd.DataFrame(columns=["date", "mean_ndvi", "valid_frac"]))
    assert build_timeseries_table(empty).empty


# --- grid -----------------------------------------------------------------------
@pytest.mark.parametrize(
    "delta, expected",
    [(-0.2, "Degraded"), (-0.07, "Watch"), (0.01, "Stable"), (None, "No data"), (float("nan"), "No data")],
)
def test_classify_cell(delta, expected):
    assert classify_cell(delta) == expected


def test_build_grid_covers_bbox_exactly():
    bbox = ESTATES["Sagana Estate (Kirinyaga/Nyeri Border)"]["bbox"]
    grid = build_grid(bbox, 8)
    assert len(grid) == 64
    assert grid["cell_id"].is_unique
    assert grid.crs.to_string() == "EPSG:4326"
    assert list(grid.total_bounds) == pytest.approx(bbox)
