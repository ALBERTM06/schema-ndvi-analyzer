# app.py
import datetime as dt

import ee
import folium
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from matplotlib.lines import Line2D
from streamlit_folium import st_folium

from src.analysis import (
    build_timeseries_table,
    classify_cell,
    is_low_confidence,
    latest_summary,
    longer_term_declines,
    merge_scenes,
)
from src.config import (
    CHANGE_VIS_PARAMS,
    DEFAULT_MAX_CLOUD_PCT,
    DEGRADATION_WINDOWS_DAYS,
    ESTATES,
    GRID_CELLS_PER_SIDE,
    GRID_COLORS,
    HIGH_STRESS_PCT,
    MAX_QUERY_SPAN_DAYS,
    MIN_SCENES_PER_WINDOW,
    NDVI_VIS_PARAMS,
    PRIMARY_WINDOW_DAYS,
    STATUS_COLORS,
    get_bbox_center,
)
from src.gee_pipeline import (
    change_map_tile_url,
    extract_scene_stats,
    get_ndvi_collection,
    init_ee,
    median_tile_url,
    score_grid,
)
from src.grid import build_grid

ESRI_IMAGERY = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"

# ----------------------------------------------------------------------- page + auth
st.set_page_config(page_title="SCHEMA | Satellite Crop Health Analyzer", page_icon="🛰️", layout="wide")


@st.cache_resource(show_spinner="Connecting to Google Earth Engine...")
def bootstrap_ee():
    """Service account on Streamlit Cloud (from secrets); local login otherwise."""
    try:
        has_service_account = "gcp_service_account" in st.secrets
    except FileNotFoundError:
        has_service_account = False
    info = dict(st.secrets["gcp_service_account"]) if has_service_account else None
    init_ee(info)


try:
    bootstrap_ee()
except Exception as exc:  # UI boundary: show a readable message instead of a traceback
    st.error(
        f"Could not connect to Google Earth Engine: {exc}\n\n"
        "Locally: run `earthengine authenticate` once. Deployed: check the `gcp_service_account` secret."
    )
    st.stop()

# -------------------------------------------------------------------------- sidebar
today = dt.date.today()
st.sidebar.title("🛰️ SCHEMA Controls")
st.sidebar.markdown("Configure estate AOI and Sentinel-2 acquisition window.")

selected_estate_name = st.sidebar.selectbox("Select Agricultural Estate", list(ESTATES.keys()))
estate_meta = ESTATES[selected_estate_name]
bbox = tuple(estate_meta["bbox"])

start_date = st.sidebar.date_input("Start Date", value=today - dt.timedelta(days=120), max_value=today)
end_date = st.sidebar.date_input("End Date", value=today, max_value=today)
max_cloud = st.sidebar.slider(
    "Max Scene Cloud Cover (%)", min_value=5, max_value=60, value=DEFAULT_MAX_CLOUD_PCT, step=5
)
analysis_window = st.sidebar.selectbox(
    "Degradation window (days)", DEGRADATION_WINDOWS_DAYS, index=0,
    help="Used by the change map and the grid: last N days vs the N days before.",
)
show_grid = st.sidebar.checkbox("Show degradation grid", value=True)

st.sidebar.divider()
st.sidebar.markdown(
    f"**Estate Metadata**\n"
    f"- **Crops:** {estate_meta['primary_crops']}\n"
    f"- **Elevation:** ~{estate_meta['elevation_m']} m\n"
    f"- **Sensor:** Sentinel-2 L2A (10 m)\n"
    f"- **Area:** ~5 km x 5 km AOI around the estate"
)

# ------------------------------------------------------------------------ validation
st.title("SCHEMA — Satellite Crop Health & Estate Monitoring Analyzer")
st.caption(f"Monitoring **{selected_estate_name}** | Primary Crops: {estate_meta['primary_crops']}")

if start_date >= end_date:
    st.error("Start Date must be earlier than End Date.")
    st.stop()

# The 90-day comparison needs 180 days of history before the end date.
fetch_start = min(start_date - dt.timedelta(days=90), end_date - dt.timedelta(days=180))
if (end_date - fetch_start).days > MAX_QUERY_SPAN_DAYS:
    st.error(
        f"Date range too long: the app also loads lookback history, and the total must stay within "
        f"{MAX_QUERY_SPAN_DAYS} days. Shorten the range (about {MAX_QUERY_SPAN_DAYS - 90} days max)."
    )
    st.stop()

start_iso, end_iso, fetch_iso = start_date.isoformat(), end_date.isoformat(), fetch_start.isoformat()


# -------------------------------------------------------------------- cached fetchers
@st.cache_data(ttl=3600, show_spinner="Querying Sentinel-2 imagery and computing NDVI...")
def fetch_scene_stats(bbox_t: tuple, start_str: str, end_str: str, cloud_pct: int) -> pd.DataFrame:
    collection, aoi = get_ndvi_collection(list(bbox_t), start_str, end_str, cloud_pct)
    return extract_scene_stats(collection, aoi)


@st.cache_data(ttl=3600, show_spinner="Rendering median NDVI layer...")
def fetch_median_tile(bbox_t: tuple, start_str: str, end_str: str, cloud_pct: int):
    collection, aoi = get_ndvi_collection(list(bbox_t), start_str, end_str, cloud_pct)
    return median_tile_url(collection, aoi, NDVI_VIS_PARAMS)


@st.cache_data(ttl=3600, show_spinner="Rendering change map...")
def fetch_change_tile(bbox_t: tuple, start_str: str, end_str: str, cloud_pct: int, window: int):
    collection, aoi = get_ndvi_collection(list(bbox_t), start_str, end_str, cloud_pct)
    return change_map_tile_url(collection, aoi, end_str, window, CHANGE_VIS_PARAMS)


@st.cache_data(ttl=3600, show_spinner="Scoring grid cells...")
def fetch_grid_scores(bbox_t: tuple, start_str: str, end_str: str, cloud_pct: int, window: int):
    collection, _ = get_ndvi_collection(list(bbox_t), start_str, end_str, cloud_pct)
    grid = build_grid(bbox_t, GRID_CELLS_PER_SIDE)
    return score_grid(grid, collection, end_str, window)


def safe_call(label: str, fn, *args):
    """Optional layers must not take the whole dashboard down."""
    try:
        return fn(*args)
    except Exception as exc:
        st.warning(f"{label} unavailable: {exc}")
        return None


# ------------------------------------------------------------------------ main data
try:
    scenes = fetch_scene_stats(bbox, fetch_iso, end_iso, max_cloud)
except ee.EEException as exc:
    st.error(f"Google Earth Engine request failed: {exc}")
    st.stop()
except Exception as exc:
    st.error(f"Unexpected error while fetching satellite data: {exc}")
    st.stop()

daily = merge_scenes(scenes)
if daily.empty:
    st.warning(
        "No usable Sentinel-2 observations (at least 50% of the AOI clear) were found. "
        "Try a longer range or a higher cloud-cover limit."
    )
    st.stop()

table = build_timeseries_table(daily)
display = table[table["date"] >= pd.Timestamp(start_date)].reset_index(drop=True)
summary = latest_summary(table, end_date)


def fmt_ndvi(value):
    return "n/a" if value is None else f"{value:.3f}"


# ---------------------------------------------------------------------------- KPIs
primary = summary["deltas"][PRIMARY_WINDOW_DAYS]
last_overpass = (display["date"].max() if not display.empty else table["date"].max()).strftime("%Y-%m-%d")

c1, c2, c3, c4 = st.columns(4)
c1.metric(
    f"{PRIMARY_WINDOW_DAYS}-Day Mean NDVI",
    fmt_ndvi(primary["current_mean"]),
    delta=(
        f"{primary['pct_change']:+.1f}% vs prior {PRIMARY_WINDOW_DAYS}d"
        if primary["pct_change"] is not None
        else None
    ),
)
c2.metric(
    f"{PRIMARY_WINDOW_DAYS}-Day Status",
    summary["status"],
    help=f"Based on the {PRIMARY_WINDOW_DAYS}-day change only. Longer windows are shown below.",
)
c3.metric("Last Clear Overpass", last_overpass)
c4.metric("Clear Dates in Range", f"{len(display)}")

window_cols = st.columns(len(DEGRADATION_WINDOWS_DAYS))
for col, w in zip(window_cols, DEGRADATION_WINDOWS_DAYS):
    s = summary["deltas"][w]
    col.metric(
        f"{w}-day change",
        "n/a" if s["pct_change"] is None else f"{s['pct_change']:+.1f}%",
        help=(
            f"Mean NDVI of the last {w} days vs the {w} days before. "
            f"Clear dates: {s['n_current']} vs {s['n_previous']} "
            f"(needs at least {MIN_SCENES_PER_WINDOW} in each)."
        ),
    )

counts = " · ".join(
    f"{w}d: {s['n_current']} vs {s['n_previous']}" for w, s in summary["deltas"].items()
)
st.caption(f"Clear dates compared (recent vs prior window): {counts}")

if primary["pct_change"] is not None and is_low_confidence(primary):
    st.caption(
        f"⚠️ Low confidence: the {PRIMARY_WINDOW_DAYS}-day change compares only "
        f"{primary['n_current']} clear dates with {primary['n_previous']}. Treat it as indicative."
    )

declines = longer_term_declines(summary)
if declines and summary["status"] != "High Stress":
    st.caption(
        "📉 Longer-term decline: " + ", ".join(declines)
        + f" (beyond the {HIGH_STRESS_PCT:.0f}% screening threshold) while the "
        f"{PRIMARY_WINDOW_DAYS}-day status is {summary['status']}. "
        "Check seasonality before reading this as crop stress."
    )

st.divider()


def legend_html(vis: dict, left_label: str, right_label: str) -> str:
    gradient = ", ".join(vis["palette"])
    return f"""
    <div style="display:flex; align-items:center; justify-content:space-between; font-size:0.85rem; margin-top:-10px;">
        <span><b>{vis['min']}</b> {left_label}</span>
        <div style="flex-grow:1; height:10px; margin:0 10px; border-radius:4px;
             background:linear-gradient(to right, {gradient});"></div>
        <span><b>{vis['max']}</b> {right_label}</span>
    </div>
    """


# -------------------------------------------------------------------- map + chart
left_col, right_col = st.columns([1.1, 1])

with left_col:
    st.subheader("Spatial NDVI & Degradation Map")
    view = st.radio("Map layer", ["Median NDVI", "Change map"], horizontal=True)

    median_url = safe_call("Median NDVI layer", fetch_median_tile, bbox, start_iso, end_iso, max_cloud)
    change_url = safe_call(
        "Change map", fetch_change_tile, bbox, fetch_iso, end_iso, max_cloud, analysis_window
    )
    grid_scores = (
        safe_call("Degradation grid", fetch_grid_scores, bbox, fetch_iso, end_iso, max_cloud, analysis_window)
        if show_grid
        else None
    )

    m = folium.Map(
        location=get_bbox_center(estate_meta["bbox"]),
        zoom_start=estate_meta["zoom"],
        tiles="OpenStreetMap",
    )
    folium.TileLayer(
        tiles=ESRI_IMAGERY, attr="Esri World Imagery", name="Satellite basemap", overlay=False, show=False
    ).add_to(m)

    attribution = "Google Earth Engine | Copernicus Sentinel-2"
    if median_url:
        folium.TileLayer(
            tiles=median_url, attr=attribution, name="Median NDVI",
            overlay=True, opacity=0.85, show=(view == "Median NDVI"),
        ).add_to(m)
    if change_url:
        folium.TileLayer(
            tiles=change_url, attr=attribution,
            name=f"Change ({analysis_window}d vs prior {analysis_window}d)",
            overlay=True, opacity=0.85, show=(view == "Change map"),
        ).add_to(m)

    grid_gdf = None
    if grid_scores is not None and not grid_scores.empty:
        grid_gdf = build_grid(bbox, GRID_CELLS_PER_SIDE).merge(grid_scores, on="cell_id", how="left")
        grid_gdf["delta_ndvi"] = grid_gdf["delta_ndvi"].round(3)
        grid_gdf["cell_status"] = grid_gdf["delta_ndvi"].map(classify_cell)

        def grid_style(feature):
            status = feature["properties"]["cell_status"]
            return {
                "fillColor": GRID_COLORS[status],
                "color": "#333333",
                "weight": 0.5,
                "fillOpacity": 0.05 if status == "Stable" else 0.4,
            }

        folium.GeoJson(
            grid_gdf.to_json(),
            name="Degradation grid",
            style_function=grid_style,
            tooltip=folium.GeoJsonTooltip(
                fields=["cell_id", "delta_ndvi", "cell_status"],
                aliases=["Cell", "NDVI change", "Status"],
            ),
        ).add_to(m)
    elif show_grid and grid_scores is None:
        st.caption("Grid unavailable: both comparison windows need at least one clear scene.")

    west, south, east, north = estate_meta["bbox"]
    folium.Rectangle(
        bounds=[[south, west], [north, east]], color="#1a9850", weight=2, fill=False,
        tooltip=selected_estate_name,
    ).add_to(m)
    folium.LayerControl().add_to(m)
    st_folium(m, width=None, height=430, returned_objects=[])

    if view == "Median NDVI":
        st.markdown(legend_html(NDVI_VIS_PARAMS, "(Bare / Stressed)", "(Dense Canopy)"), unsafe_allow_html=True)
        if median_url is None:
            st.caption("No scenes in the selected range for the median layer.")
    else:
        st.markdown(legend_html(CHANGE_VIS_PARAMS, "(Declining)", "(Improving)"), unsafe_allow_html=True)
        if change_url is None:
            st.caption(
                f"Change map needs clear scenes in both the last {analysis_window} days and the "
                f"{analysis_window} days before the end date."
            )

with right_col:
    st.subheader("Multi-Temporal Vegetation Trend")
    if display.empty:
        st.info("No clear observations inside the selected range (only in the lookback period).")
    else:
        fig, ax = plt.subplots(figsize=(7, 4.3))
        fig.patch.set_alpha(0.0)
        ax.set_facecolor("none")
        ax.tick_params(colors="#888888")
        ax.yaxis.label.set_color("#888888")
        for spine in ax.spines.values():
            spine.set_edgecolor("#444444")

        ax.plot(display["date"], display["mean_ndvi"], color="#1a9850", linewidth=1.5, alpha=0.6)
        ax.scatter(
            display["date"], display["mean_ndvi"],
            c=display["status"].map(STATUS_COLORS), s=45, zorder=5, edgecolors="white", linewidths=0.5,
        )
        ax.plot(
            display["date"], display["rolling_mean"], linestyle="--", color="#666666", alpha=0.8,
            label=f"{PRIMARY_WINDOW_DAYS}-day rolling mean",
        )
        low = max(0.0, display["mean_ndvi"].min() - 0.1)
        high = min(1.0, display["mean_ndvi"].max() + 0.1)
        ax.set_ylim(low, high)
        ax.set_ylabel("Mean NDVI (clear pixels)")
        ax.grid(True, alpha=0.3)

        handles, _ = ax.get_legend_handles_labels()
        for status, color in STATUS_COLORS.items():
            handles.append(
                Line2D([0], [0], marker="o", color="none", markerfacecolor=color, markersize=8, label=status)
            )
        ax.legend(handles=handles, fontsize=8, loc="best")
        fig.autofmt_xdate(rotation=30)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

# --------------------------------------------------------------- telemetry + exports
with st.expander("📋 View Observation Telemetry & Export"):
    shown = display.round(4)
    st.dataframe(shown)
    slug = selected_estate_name.split()[0].lower()
    st.download_button(
        "Download NDVI Time-Series CSV",
        data=shown.to_csv(index=False).encode("utf-8"),
        file_name=f"schema_ndvi_{slug}.csv",
        mime="text/csv",
    )
    if grid_gdf is not None:
        st.download_button(
            "Download Degradation Grid (GeoJSON)",
            data=grid_gdf.to_json().encode("utf-8"),
            file_name=f"schema_grid_{slug}.geojson",
            mime="application/geo+json",
        )

# ------------------------------------------------------------------------- footer
years = sorted(display["date"].dt.year.unique()) if not display.empty else [end_date.year]
st.caption(
    f"Contains modified Copernicus Sentinel data {', '.join(str(y) for y in years)} | "
    "Processed with Google Earth Engine. "
    "NDVI thresholds are heuristic screening indicators; routine estate practices (pruning, "
    "plucking) and seasonal growth can lower NDVI without crop stress. AOIs are ~5 km boxes "
    "around each estate and include non-crop land cover."
)
