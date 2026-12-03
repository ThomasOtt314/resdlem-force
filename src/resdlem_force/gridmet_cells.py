"""gridMET 4 km cell selection, for extract_cfs_gridmet.

select_gridmet_cells() picks, for each reservoir, the gridMET 4 km cells
that the CFS-gridMET forecast is averaged over, with the same rule as
select_prism_cells (grid_cells): the cells sharing area with the polygon,
taken by overlap, largest first, until their total area reaches the
polygon's area; a polygon smaller than one cell -> the cell it overlaps
most. Stored as polygons (union of the cell squares). Built locally from
the grid definition; the only Earth Engine call reads the grid of the
gridMET reference image (resdlem_force.grids, 'gridmet').
"""

from __future__ import annotations

import logging
import os

import polars as pl

from .config import RunConfig
from .prism_cells import _select_frame

log = logging.getLogger('resdlem_force')


def select_gridmet_cells(geometry, *, id_col: str, config: RunConfig,
                         layer: str | None = None,
                         sample: int | None = None, sample_seed: int = 1,
                         crs=None, geometry_col: str = 'geometry'):
    """gridMET 4 km cell selection (CFS-gridMET forecast).

    geometry : the reservoir polygons -- a geopandas GeoDataFrame, a path
               to a .shp / .gpkg, or a polars DataFrame with id_col and
               WKB/WKT geometry_col (then `crs` is required).

    GeoDataFrame / path -> GeoDataFrame: every original column + N_CELLS;
    geometry = the selected cells, in the input CRS.
    polars DataFrame -> polars DataFrame: id_col, cell_geometry (WKB,
    EPSG:4326), n_cells.

    layer          : layer to read from a multi-layer GeoPackage (path input)
    sample         : random N reservoirs, for a trial (path / GeoDataFrame)
    """
    log.info('select_gridmet_cells: started')
    if isinstance(geometry, pl.DataFrame):
        if crs is None:
            raise ValueError('crs is required when geometry is a DataFrame')
        out = _select_frame(geometry, id_col=id_col, crs=crs, config=config,
                            source='gridmet', geometry_col=geometry_col)
    else:
        from .files import gridmet_cells, is_geodataframe
        if not (is_geodataframe(geometry)
                or isinstance(geometry, (str, os.PathLike))):
            raise TypeError('geometry must be a GeoDataFrame, a file path '
                            '(.shp / .gpkg) or a polars DataFrame, got '
                            f'{type(geometry).__name__}')
        out = gridmet_cells(geometry, id_col=id_col, config=config,
                            layer=layer, sample=sample,
                            sample_seed=sample_seed)
    log.info('select_gridmet_cells: finished')
    return out
