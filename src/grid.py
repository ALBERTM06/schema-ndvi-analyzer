# src/grid.py
"""Fishnet grid over an estate bbox, as a GeoPandas GeoDataFrame (EPSG:4326)."""
from __future__ import annotations

import geopandas as gpd
from shapely.geometry import box


def build_grid(bbox, n: int = 8) -> gpd.GeoDataFrame:
    """Split a [west, south, east, north] bbox into n x n rectangular cells."""
    west, south, east, north = bbox
    dx = (east - west) / n
    dy = (north - south) / n

    rows = []
    for col in range(n):
        for row in range(n):
            rows.append(
                {
                    "cell_id": f"r{row}c{col}",
                    "geometry": box(
                        west + col * dx,
                        south + row * dy,
                        west + (col + 1) * dx,
                        south + (row + 1) * dy,
                    ),
                }
            )
    return gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")
