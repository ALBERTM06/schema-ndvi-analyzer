# src/config.py
"""Central configuration for SCHEMA. Every tunable value lives here."""

GCP_PROJECT_ID = "schema-ndvi-analyzer"

# --- Sentinel-2 / Earth Engine ----------------------------------------------
S2_COLLECTION_ID = "COPERNICUS/S2_SR_HARMONIZED"
SPATIAL_SCALE_M = 10
# Whole-tile filter only. Pixel-level SCL masking + the coverage rule below do the real work.
DEFAULT_MAX_CLOUD_PCT = 30

# --- Quality control ---------------------------------------------------------
MIN_AOI_COVERAGE = 0.50      # a date is dropped if < 50% of the AOI has clear pixels
MAX_QUERY_SPAN_DAYS = 365    # total fetched span (incl. lookback); protects getInfo() timeouts

# --- Degradation logic (heuristic screening thresholds, NOT validated) -------
DEGRADATION_WINDOWS_DAYS = (30, 60, 90)
PRIMARY_WINDOW_DAYS = DEGRADATION_WINDOWS_DAYS[0]   # drives status + rolling mean
MIN_SCENES_PER_WINDOW = 2    # need this many clear dates in BOTH windows to compute a change
LOW_CONFIDENCE_SCENES = 3    # fewer clear dates than this in either window = low-confidence change
MILD_WATCH_PCT = -8.0        # % change vs prior window
HIGH_STRESS_PCT = -15.0
LOW_NDVI_FLOOR = 0.30        # window-mean NDVI below this is always "High Stress"

# --- Spatial grid ------------------------------------------------------------
GRID_CELLS_PER_SIDE = 8      # 8 x 8 = 64 cells per estate
GRID_DEGRADED_DELTA = -0.10  # NDVI units (recent window minus prior window)
GRID_WATCH_DELTA = -0.05

# --- Estates (areas of interest, NOT surveyed estate boundaries) --------------
ESTATES = {
    "Ithekahuno Estate (Nyeri)": {
        "bbox": [37.02, -0.53, 37.07, -0.48],  # [west, south, east, north] = [lon, lat]
        "zoom": 13,
        "primary_crops": "Coffee & Tea",
        "elevation_m": 1820,  # approximate
    },
    "Sagana Estate (Kirinyaga/Nyeri Border)": {
        "bbox": [37.175, -0.69, 37.225, -0.64],
        "zoom": 13,
        "primary_crops": "Coffee",
        "elevation_m": 1250,  # approximate
    },
}


def get_bbox_center(bbox):
    """Return [lat, lon] (Folium order) for a [west, south, east, north] bbox."""
    west, south, east, north = bbox
    return [(south + north) / 2, (west + east) / 2]


# --- Map styling ---------------------------------------------------------------
NDVI_VIS_PARAMS = {
    "min": 0.25,
    "max": 0.85,
    "palette": ["#d73027", "#fc8d59", "#fee08b", "#d9ef8b", "#91cf60", "#1a9850"],
}

CHANGE_VIS_PARAMS = {
    "min": -0.25,
    "max": 0.25,
    "palette": ["#d73027", "#f7f7f7", "#1a9850"],
}

STATUS_COLORS = {
    "Healthy": "#1a9850",
    "Mild Watch": "#fc8d59",
    "High Stress": "#d73027",
    "Insufficient data": "#9e9e9e",
}

GRID_COLORS = {
    "Degraded": "#d73027",
    "Watch": "#fc8d59",
    "Stable": "#1a9850",
    "No data": "#9e9e9e",
}
