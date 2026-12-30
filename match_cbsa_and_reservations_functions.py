import re

import geopandas as gpd
import numpy as np
from pygris import core_based_statistical_areas, native_areas, states
from shapely.geometry import Point
from shapely.geometry.base import BaseGeometry
from sklearn.metrics import pairwise_distances_argmin_min

METERS_PER_MILE = 1609.344


def convert_str_snakecase(value: str) -> str:
    value = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", value)
    value = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", value)
    return re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower()


def get_conus_native_areas(year: int) -> gpd.GeoDataFrame:
    na = native_areas(cb=True, year=year)
    st = states(cb=True, year=year)
    conus = st[~st["STUSPS"].isin(["AK", "HI", "PR"])]
    return gpd.sjoin(na, conus[["geometry"]], predicate="intersects").drop(
        columns="index_right"
    )


def get_conus_cbsa(year: int) -> gpd.GeoDataFrame:
    cbsa = core_based_statistical_areas(cb=True, year=year)
    st = states(cb=True, year=year)
    conus = st[~st["STUSPS"].isin(["AK", "HI", "PR"])]
    return gpd.sjoin(cbsa, conus[["geometry"]], predicate="intersects").drop(
        columns="index_right"
    )


def calc_distance_miles(p1: np.ndarray, p2: np.ndarray) -> float:
    """Calculate Euclidean distance between two points in miles.

    Args:
        p1: First point as [x, y] in EPSG:5070 (meters).
        p2: Second point as [x, y] in EPSG:5070 (meters).

    Returns:
        Distance in miles.

    Notes:
        This helper assumes projected coordinates in meters and should not be
        used with longitude/latitude coordinates in degrees.
    """
    return float(np.linalg.norm(p1 - p2)) / METERS_PER_MILE


def distance_to_nearest_centroid_miles(
    a: np.ndarray, b: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Calculate distance to nearest centroid in b for each centroid in a.

    Args:
        a: Array of centroids as [x, y] in EPSG:5070 (meters).
        b: Array of centroids as [x, y] in EPSG:5070 (meters).

    Returns:
        Tuple whose first array contains the nearest centroid index for each row
        in a and whose second array contains the corresponding distances in miles.
    """

    return pairwise_distances_argmin_min(a, b, metric=calc_distance_miles)


def centroid_edge_distances(geom: BaseGeometry) -> tuple[float, float]:
    """Compute min/max distance from centroid to polygon boundary.

    Args:
        geom: Shapely polygon or multipolygon geometry.

    Returns:
        Tuple of (min_distance, max_distance).
    """
    centroid = geom.centroid
    min_dist = geom.boundary.distance(centroid) / METERS_PER_MILE

    if geom.geom_type == "MultiPolygon":
        coords = [c for poly in geom.geoms for c in poly.exterior.coords]
    else:
        coords = list(geom.exterior.coords)

    max_dist = max(centroid.distance(Point(c)) for c in coords) / METERS_PER_MILE
    return min_dist, max_dist
