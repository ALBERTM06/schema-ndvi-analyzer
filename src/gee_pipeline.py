# src/gee_pipeline.py
"""Earth Engine side of SCHEMA: auth, cloud masking, NDVI, per-scene stats, map layers."""
from __future__ import annotations

import json
from datetime import date, timedelta

import ee
import pandas as pd

from src.config import GCP_PROJECT_ID, S2_COLLECTION_ID, SPATIAL_SCALE_M


# --------------------------------------------------------------------------- auth
def init_ee(service_account_info: dict | None = None) -> None:
    """Initialise Earth Engine.

    Deployed: pass the service-account key (as a dict). Local: leave it None and rely on the
    credentials saved by `earthengine authenticate`.
    """
    if service_account_info:
        credentials = ee.ServiceAccountCredentials(
            service_account_info["client_email"],
            key_data=json.dumps(service_account_info),
        )
        ee.Initialize(credentials=credentials, project=GCP_PROJECT_ID)
    else:
        ee.Initialize(project=GCP_PROJECT_ID)


# ---------------------------------------------------------------- masking + NDVI
def _mask_and_add_ndvi(image: ee.Image) -> ee.Image:
    """Keep only vegetation (SCL 4) and bare-soil (SCL 5) pixels, compute NDVI, add a 'valid' band.

    'valid' is 1 where the pixel is clear and 0 where it is masked or outside the tile footprint,
    so its mean over the AOI is the fraction of the AOI that has usable pixels.
    """
    scl = image.select("SCL")
    clear = scl.eq(4).Or(scl.eq(5))

    ndvi = (
        image.select(["B8", "B4"])
        .updateMask(clear)
        .normalizedDifference(["B8", "B4"])
        .rename("NDVI")
    )
    valid = clear.unmask(0).rename("valid")
    return ndvi.addBands(valid).copyProperties(image, ["system:time_start"])


def get_ndvi_collection(bbox: list[float], start_date: str, end_date: str, max_cloud_pct: int):
    """Sentinel-2 SR collection for the AOI with NDVI + valid bands.

    start_date / end_date are inclusive ISO strings. Earth Engine's filterDate end is exclusive,
    so one day is added to end_date.
    """
    aoi = ee.Geometry.Rectangle(bbox, proj="EPSG:4326", geodesic=False)
    end_exclusive = (date.fromisoformat(end_date) + timedelta(days=1)).isoformat()

    collection = (
        ee.ImageCollection(S2_COLLECTION_ID)
        .filterBounds(aoi)
        .filterDate(start_date, end_exclusive)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", max_cloud_pct))
        .map(_mask_and_add_ndvi)
    )
    return collection, aoi


# ----------------------------------------------------------------- time series
def extract_scene_stats(collection: ee.ImageCollection, aoi: ee.Geometry) -> pd.DataFrame:
    """One row per scene: date, mean NDVI over clear pixels, and AOI coverage fraction."""

    def _reduce_scene(image: ee.Image) -> ee.Feature:
        stats = image.select(["NDVI", "valid"]).reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=aoi,
            scale=SPATIAL_SCALE_M,
            maxPixels=1e8,
        )
        return ee.Feature(
            None,
            {
                "date": image.date().format("YYYY-MM-dd"),
                "mean_ndvi": stats.get("NDVI"),
                "valid_frac": stats.get("valid"),
            },
        )

    features = collection.map(_reduce_scene).getInfo().get("features", [])
    rows = [
        f["properties"]
        for f in features
        if f["properties"].get("mean_ndvi") is not None
        and f["properties"].get("valid_frac") is not None
    ]
    df = pd.DataFrame(rows, columns=["date", "mean_ndvi", "valid_frac"])
    df["date"] = pd.to_datetime(df["date"])
    return df


# ------------------------------------------------------------------ map layers
def median_tile_url(collection: ee.ImageCollection, aoi: ee.Geometry, vis_params: dict):
    """Tile URL of the median NDVI composite, or None if the collection is empty."""
    if collection.size().getInfo() == 0:
        return None
    image = collection.select("NDVI").median().clip(aoi)
    return image.getMapId(vis_params)["tile_fetcher"].url_format


def _slice(collection: ee.ImageCollection, ref: date, days_back_start: int, days_back_end: int):
    """Scenes dated in (ref - days_back_start, ref - days_back_end], at day resolution."""
    first = ref - timedelta(days=days_back_start - 1)
    last_exclusive = ref - timedelta(days=days_back_end - 1)
    return collection.filterDate(first.isoformat(), last_exclusive.isoformat())


def change_image(collection: ee.ImageCollection, ref_date: str, window_days: int):
    """Median NDVI of the last N days minus the N days before that, or None if either is empty."""
    ref = date.fromisoformat(ref_date)
    recent = _slice(collection, ref, window_days, 0)
    prior = _slice(collection, ref, 2 * window_days, window_days)
    if recent.size().getInfo() == 0 or prior.size().getInfo() == 0:
        return None
    recent_median = recent.select("NDVI").median()
    prior_median = prior.select("NDVI").median()
    return recent_median.subtract(prior_median).rename("delta")


def change_map_tile_url(collection, aoi, ref_date: str, window_days: int, vis_params: dict):
    image = change_image(collection, ref_date, window_days)
    if image is None:
        return None
    return image.clip(aoi).getMapId(vis_params)["tile_fetcher"].url_format


def score_grid(grid_gdf, collection, ref_date: str, window_days: int):
    """Mean NDVI change per grid cell. Returns DataFrame[cell_id, delta_ndvi] or None."""
    image = change_image(collection, ref_date, window_days)
    if image is None:
        return None

    features = [
        ee.Feature(
            ee.Geometry.Polygon(
                [list(row.geometry.exterior.coords)], proj="EPSG:4326", geodesic=False
            ),
            {"cell_id": row.cell_id},
        )
        for row in grid_gdf.itertuples()
    ]
    reduced = image.reduceRegions(
        collection=ee.FeatureCollection(features),
        reducer=ee.Reducer.mean(),
        scale=SPATIAL_SCALE_M,
    )
    result = reduced.getInfo().get("features", [])
    rows = [
        {"cell_id": f["properties"]["cell_id"], "delta_ndvi": f["properties"].get("mean")}
        for f in result
    ]
    return pd.DataFrame(rows, columns=["cell_id", "delta_ndvi"])
