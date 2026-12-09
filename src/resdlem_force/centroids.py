"""Reservoir centroids and internal points (no Earth Engine).

select_centroids() gives, for each reservoir polygon, its area centroid and
its internal point -- the same point the package uses for the URMA cell
selection (geometry.internal_points): the centroid when it falls inside the
polygon, otherwise the pole of inaccessibility of the largest part, so it
is always inside. Both are computed in a projected CRS (the input CRS if
projected, else EPSG:5070).
"""

from __future__ import annotations

import logging
import os

import numpy as np
import polars as pl
import shapely

from .geometry import centroids_and_internal_points, load_geometries, \
    reproject

log = logging.getLogger('resdlem_force')

# output columns (10 characters or fewer, so they survive a shapefile)
CEN_LON, CEN_LAT = 'CEN_LON', 'CEN_LAT'
INT_LON, INT_LAT = 'INT_LON', 'INT_LAT'
CEN_INSIDE = 'CEN_INSIDE'
NEW_COLS = (CEN_LON, CEN_LAT, INT_LON, INT_LAT, CEN_INSIDE)


def _points(native: pl.DataFrame, id_col: str, crs, geometry_col='geometry'):
    gs = load_geometries(native, id_col, geometry_col, crs,
                         label='reservoir')
    cen, ipt, inside = centroids_and_internal_points(gs)
    return gs.ids, cen, ipt, inside


def select_centroids(geometry, *, id_col: str, layer: str | None = None,
                     method: str = 'internal', crs=None,
                     geometry_col: str = 'geometry'):
    """Centroid and internal point of each reservoir polygon.

    geometry : the reservoir polygons -- a geopandas GeoDataFrame, a path to
               a .shp / .gpkg, or a polars DataFrame with id_col and WKB/WKT
               geometry_col (then `crs` is required).
    method   : which point becomes the output geometry (GeoDataFrame /
               path input): 'internal' (default), the internal point, or
               'standard', the area centroid. Both are returned as columns
               either way.

    GeoDataFrame / path -> GeoDataFrame: every original column, unchanged,
    plus CEN_LON, CEN_LAT (area centroid), INT_LON, INT_LAT (internal
    point), all in EPSG:4326 degrees, and CEN_INSIDE (True when the centroid
    falls inside the polygon, i.e. the two points are the same); geometry =
    the point chosen by `method`, in the input CRS.
    polars DataFrame -> polars DataFrame: id_col + those five columns.

    Runs locally, no Earth Engine.
    """
    if method not in ('internal', 'standard'):
        raise ValueError(f"method must be 'internal' or 'standard', got "
                         f"{method!r}")
    if isinstance(geometry, pl.DataFrame):
        if crs is None:
            raise ValueError('crs is required when geometry is a DataFrame')
        ids, cen, ipt, inside = _points(geometry, id_col, crs, geometry_col)
        return pl.DataFrame({
            id_col: ids, CEN_LON: shapely.get_x(cen),
            CEN_LAT: shapely.get_y(cen), INT_LON: shapely.get_x(ipt),
            INT_LAT: shapely.get_y(ipt), CEN_INSIDE: inside})

    from .files import _checked, _geopandas, _input, _native, \
        is_geodataframe
    if not (is_geodataframe(geometry)
            or isinstance(geometry, (str, os.PathLike))):
        raise TypeError('geometry must be a GeoDataFrame, a file path '
                        '(.shp / .gpkg) or a polars DataFrame, got '
                        f'{type(geometry).__name__}')
    gpd = _geopandas()
    gdf = _input(geometry, layer=layer)
    gdf = _checked(gdf, id_col=id_col, new_cols=NEW_COLS, sample=None,
                   sample_seed=1)
    ids, cen, ipt, inside = _points(_native(gdf, id_col), id_col,
                                    gdf.crs.to_wkt())
    pos = {i: k for k, i in enumerate(ids)}
    order = np.array([pos[i] for i in gdf[id_col].astype(str)])
    out = gdf.drop(columns=[gdf.geometry.name]).copy()
    out[CEN_LON] = shapely.get_x(cen)[order]
    out[CEN_LAT] = shapely.get_y(cen)[order]
    out[INT_LON] = shapely.get_x(ipt)[order]
    out[INT_LAT] = shapely.get_y(ipt)[order]
    out[CEN_INSIDE] = inside[order]
    chosen = (ipt if method == 'internal' else cen)[order]
    geoms = reproject(chosen, 'EPSG:4326', gdf.crs.to_wkt())
    n_out = int((~inside).sum())
    log.info('select_centroids: %d reservoirs, %d centroids outside their '
             'polygon (internal point used instead)', len(out), n_out)
    return gpd.GeoDataFrame(out, geometry=list(geoms), crs=gdf.crs)
