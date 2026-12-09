"""Reservoir fetch length at every wind direction (no Earth Engine).

Fetch at angle theta = polygon area / polygon width, where the width is the
x-extent (max x - min x) of the polygon after rotating it counter-clockwise
by theta about its centroid (Zhao and Gao, 2019). theta is the direction the
wind blows FROM: 90 = wind from the east.

How it is computed
------------------
Rotating (x, y) CCW by theta gives x' = x*cos(theta) - y*sin(theta) + offset;
the offset (the rotation origin) cancels in max(x') - min(x'). So the width
at every angle is one matrix product of the vertices with a (2, n_angles)
matrix [cos; -sin], then max - min down each column. A linear function's
max and min over a polygon are always at a vertex of its convex hull, so
only hull vertices are used. Results match shapely.affinity.rotate(geom,
theta, 'centroid').bounds to ~1e-12 relative (cos/sin below 2.5e-16 are set
to 0, as shapely does).

Reference: Zhao, G. and Gao, H. (2019). Estimating reservoir evaporation
losses for the United States: Fusing remote sensing and modeling
approaches. Remote Sensing of Environment, 226, 109-124.
"""

from __future__ import annotations

import logging
import os

import numpy as np
import polars as pl
import pyproj
import shapely

from .geometry import CENTROID_CRS, load_geometries, reproject

log = logging.getLogger('resdlem_force')

AREA_COL = 'Area'
UNIT_COL = 'Unit'
ANGLE_PREFIX = 'angle_'
DEFAULT_ANGLES = tuple(range(0, 360))

# shapely.affinity.rotate sets |cos|, |sin| below this to exactly 0
_SHAPELY_ZERO_TOL = 2.5e-16


def angle_matrix(angles_deg) -> np.ndarray:
    """(2, n_angles) projection matrix [[cos], [-sin]] for angles in
    degrees."""
    rad = np.asarray(angles_deg, dtype=float) * np.pi / 180.0
    cosp, sinp = np.cos(rad), np.sin(rad)
    cosp[np.abs(cosp) < _SHAPELY_ZERO_TOL] = 0.0
    sinp[np.abs(sinp) < _SHAPELY_ZERO_TOL] = 0.0
    return np.vstack([cosp, -sinp])


def widths(geom, proj_matrix: np.ndarray, hull=None) -> np.ndarray:
    """Width of one polygon at every angle of proj_matrix (CRS units).
    hull: its convex hull, if already computed."""
    if hull is None:
        hull = shapely.convex_hull(geom)
    xy = shapely.get_coordinates(hull)          # 2D; Z dropped
    # centre on the mean vertex: the width does not change, the numbers
    # stay small (projected coordinates can be ~1e6) -> better precision
    xy = xy - xy.mean(axis=0)
    proj = xy @ proj_matrix                     # (n_vertices, n_angles)
    return proj.max(axis=0) - proj.min(axis=0)


def _check_angles(angles) -> np.ndarray:
    a = np.asarray(list(angles), dtype=float)
    if a.ndim != 1 or a.size == 0:
        raise ValueError('angles must be a non-empty 1-D sequence of '
                         'degrees')
    if not np.isfinite(a).all():
        raise ValueError('angles must be finite numbers')
    return a


def _angle_cols(angles) -> list:
    # 0, 1, ... -> 'angle_0', 'angle_1'; 22.5 -> 'angle_22.5'
    return [f'{ANGLE_PREFIX}{int(x) if float(x).is_integer() else x}'
            for x in angles]


def _unit_name(crs: pyproj.CRS) -> str:
    unit = crs.axis_info[0].unit_name
    return 'meter' if unit == 'metre' else unit


def _work_geoms(gs, work_crs=None, metres=False):
    """The polygons in the CRS the fetch is computed in -> (geoms, CRS).

    work_crs given (e.g. 'EPSG:5070', 32611, a WKT): reproject to it; it must
    be projected (a fetch in degrees means nothing). Not given: the input
    CRS if it is projected (and, with metres=True, in metres), otherwise
    EPSG:5070 (CONUS Albers, metres)."""
    if work_crs is not None:
        crs = pyproj.CRS.from_user_input(work_crs)
        if crs.is_geographic:
            raise ValueError(f'work_crs must be a projected CRS (fetch is a '
                             f'length); {crs.name} is geographic')
        geoms = gs.geoms if crs.equals(gs.crs) else reproject(
            gs.geoms, gs.crs, crs.to_wkt())
        log.info('fetch: computed in %s', crs.name)
        return geoms, crs
    if gs.crs.is_geographic or (metres and _unit_name(gs.crs) != 'meter'):
        log.info('fetch: input CRS %s is %s; computed in %s', gs.crs.name,
                 'geographic' if gs.crs.is_geographic else 'not in metres',
                 CENTROID_CRS)
        return (reproject(gs.geoms, gs.crs, CENTROID_CRS),
                pyproj.CRS.from_user_input(CENTROID_CRS))
    return gs.geoms, gs.crs


def _fetch_arrays(native: pl.DataFrame, id_col: str, crs, angles,
                  geometry_col='geometry', work_crs=None):
    """(ids, areas, fetch (n_res, n_angles), unit name)."""
    gs = load_geometries(native, id_col, geometry_col, crs,
                         label='reservoir')
    geoms, work_crs = _work_geoms(gs, work_crs)

    pm = angle_matrix(angles)
    areas = shapely.area(geoms)
    hulls = shapely.convex_hull(geoms)
    w = np.empty((len(geoms), pm.shape[1]))
    for i in range(len(geoms)):
        w[i] = widths(geoms[i], pm, hull=hulls[i])
    with np.errstate(divide='ignore', invalid='ignore'):
        fetch = np.where(w > 0, areas[:, None] / w, np.nan)
    n_nan = int(np.isnan(fetch).any(axis=1).sum())
    if n_nan:
        log.warning('extract_fetch: %d reservoirs have zero width at some '
                    'angle (fetch = NaN)', n_nan)
    return gs.ids, areas, fetch, _unit_name(work_crs)


def extract_fetch(geometry, *, id_col: str, angles=DEFAULT_ANGLES,
                  layer: str | None = None, crs=None,
                  geometry_col: str = 'geometry', out_csv=None,
                  work_crs=None):
    """Fetch length (area / width) of each reservoir at each wind angle.

    geometry : the reservoir polygons -- a geopandas GeoDataFrame, a path to
               a .shp / .gpkg, or a polars DataFrame with id_col and WKB/WKT
               geometry_col (then `crs` is required).
    angles   : wind-from directions in degrees (90 = wind from the east);
               default 0, 1, ..., 359.
    out_csv  : optional path: also write the table there as CSV (no index,
               full precision): id_col, Area, Unit, angle_0 ... angle_359.
    work_crs : optional projected CRS to compute in (e.g. 'EPSG:5070',
               'EPSG:32611', 26911): the polygons are reprojected to it
               whatever CRS the file is in, and Area / fetch / Unit are in
               its units. Default: the input CRS if projected, otherwise
               EPSG:5070.

    Computed in work_crs if given, else in the input CRS if it is
    projected, otherwise in EPSG:5070.
    Invalid polygons are repaired with make_valid (as elsewhere in the
    package); null / empty geometries, missing or duplicate IDs raise.

    GeoDataFrame / path -> pandas DataFrame, one row per reservoir in input
    order: id_col (original values), Area (squared CRS units), Unit (linear
    unit name, e.g. 'meter'), then one column per angle, angle_0 ...
    angle_359, holding the fetch (linear CRS units). NaN where the width is
    0 (degenerate polygon).
    polars DataFrame -> polars DataFrame, same columns, id_col as str.

    Not a GeoDataFrame: 360+ columns do not fit a shapefile; join it on
    id_col if needed. Runs locally, no Earth Engine.
    """
    angles = _check_angles(angles)
    cols = _angle_cols(angles)

    if isinstance(geometry, pl.DataFrame):
        if crs is None:
            raise ValueError('crs is required when geometry is a DataFrame')
        ids, areas, fetch, unit = _fetch_arrays(geometry, id_col, crs,
                                                angles, geometry_col,
                                                work_crs)
        head = pl.DataFrame({id_col: ids, AREA_COL: areas,
                             UNIT_COL: [unit] * len(ids)})
        out = pl.concat([head, pl.DataFrame(fetch, schema=cols)],
                        how='horizontal')
        if out_csv is not None:
            _write_csv(out.to_dict(as_series=False), list(out.columns),
                       out_csv)
        return out

    from .files import _checked, _input, _native, is_geodataframe
    if not (is_geodataframe(geometry)
            or isinstance(geometry, (str, os.PathLike))):
        raise TypeError('geometry must be a GeoDataFrame, a file path '
                        '(.shp / .gpkg) or a polars DataFrame, got '
                        f'{type(geometry).__name__}')
    import pandas as pd
    gdf = _input(geometry, layer=layer)
    gdf = _checked(gdf, id_col=id_col, new_cols=(), sample=None,
                   sample_seed=1)
    ids, areas, fetch, unit = _fetch_arrays(_native(gdf, id_col), id_col,
                                            gdf.crs.to_wkt(), angles,
                                            work_crs=work_crs)
    pos = {i: k for k, i in enumerate(ids)}
    order = np.array([pos[i] for i in gdf[id_col].astype(str)])
    out = pd.DataFrame(fetch[order], columns=cols)
    out.insert(0, UNIT_COL, unit)
    out.insert(0, AREA_COL, areas[order])
    out.insert(0, id_col, gdf[id_col].to_numpy())
    log.info('extract_fetch: %d reservoirs x %d angles', len(out),
             len(cols))
    if out_csv is not None:
        out.to_csv(out_csv, index=False)
        log.info('extract_fetch: written to %s', out_csv)
    return out


def _write_csv(data: dict, columns: list, path):
    """polars output -> CSV in the same layout as the pandas one (pandas
    writes it: same number formatting; no pyarrow needed)."""
    import pandas as pd
    pd.DataFrame({c: data[c] for c in columns}).to_csv(path, index=False)
    log.info('extract_fetch: written to %s', path)


# ---------------------------------------------------------------------------
# Daily fetch for extract_urma (wind direction th -> fetch, metres)
# ---------------------------------------------------------------------------
FETCH_COL = 'fch_m'


def fetch_by_degree(data, *, id_col: str, reservoir_col: str,
                    reservoir_crs=None, work_crs=None):
    """Reservoir polygons in `data` -> ({id: row}, fetch array (n, 360) in
    METRES, angles 0..359). Computed in work_crs if given (projected; a
    non-metre unit is converted to metres), else in the polygons' CRS when
    it is projected in metres, otherwise in EPSG:5070.

    data: the extract_urma input table -- a GeoDataFrame (reservoir_col a
    GeoSeries with its CRS, or WKB / WKT with reservoir_crs) or a polars
    DataFrame (WKB / WKT, reservoir_crs required)."""
    from .extract import _gpd_column, _is_geodataframe
    if _is_geodataframe(data):
        if id_col not in data.columns:
            raise KeyError(f'column {id_col!r} not in {list(data.columns)}')
        vals, crs = _gpd_column(data, reservoir_col, reservoir_crs)
        ids = [str(v) for v in data[id_col].tolist()]
    elif isinstance(data, pl.DataFrame):
        for c in (id_col, reservoir_col):
            if c not in data.columns:
                raise KeyError(f'column {c!r} not in {data.columns}')
        if reservoir_crs is None:
            raise ValueError('reservoir_crs (CRS of the reservoir polygon '
                             'column) is required for polars input')
        vals, crs = data.get_column(reservoir_col).to_list(), reservoir_crs
        ids = data.get_column(id_col).cast(pl.Utf8).to_list()
    else:
        raise TypeError('data must be a polars DataFrame or a geopandas '
                        f'GeoDataFrame, got {type(data).__name__}')
    kinds = {type(v) for v in vals if v is not None}
    native = pl.DataFrame([
        pl.Series(id_col, ids, dtype=pl.Utf8),
        pl.Series('geometry', vals,
                  dtype=pl.Utf8 if kinds == {str} else pl.Binary)])
    crs = pyproj.CRS.from_user_input(crs)
    gs = load_geometries(native, id_col, 'geometry', crs.to_wkt(),
                         label='reservoir polygon')
    geoms, wcrs = _work_geoms(gs, work_crs, metres=True)
    to_m = float(wcrs.axis_info[0].unit_conversion_factor)
    pm = angle_matrix(DEFAULT_ANGLES)
    areas = shapely.area(geoms)
    hulls = shapely.convex_hull(geoms)
    w = np.empty((len(geoms), 360))
    for i in range(len(geoms)):
        w[i] = widths(geoms[i], pm, hull=hulls[i])
    with np.errstate(divide='ignore', invalid='ignore'):
        fetch = np.where(w > 0, areas[:, None] / w, np.nan) * to_m
    log.info('fetch: %d reservoir polygons x 360 angles', len(geoms))
    return {i: k for k, i in enumerate(gs.ids)}, fetch


def daily_fetch(row_of: dict, fetch: np.ndarray, ids, th) -> np.ndarray:
    """Fetch (metres) for each (id, th): the angle nearest th (degrees, wind
    FROM, as URMA WDIR). NaN where th is missing or the id has no polygon."""
    th = np.asarray(th, dtype=float)
    rows = np.array([row_of.get(str(i), -1) for i in ids])
    ok = (rows >= 0) & np.isfinite(th)
    out = np.full(len(th), np.nan)
    deg = np.mod(np.rint(th[ok]).astype(int), 360)
    out[ok] = fetch[rows[ok], deg]
    return out
