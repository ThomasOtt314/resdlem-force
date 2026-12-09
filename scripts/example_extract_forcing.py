"""Daily URMA forcing (met + PRISM precip) for 10 reservoirs, with the daily
fetch (fch_m) from the original reservoir polygons."""

import logging

import geopandas as gpd
import resdlem_force

RESERVOIR_FILE = '/Users/Thomas.Ott@dri.edu/Documents/Work_Projects/nasa_revap/gis/owen_master_v2/owen_master_v2.shp'
ID_COL = 'OWEN_ID'
N_RESERVOIRS = 10              # the first 10 reservoirs in the file
START, END = '2020-07-01', '2020-07-31'
PROJECT_ID = 'nasa-revap'
N_WORKERS = 8
OUT_CSV = 'urma_forcing.csv'

if __name__ == '__main__':
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger('resdlem_force').setLevel(logging.INFO)
    cfg = resdlem_force.RunConfig(project=PROJECT_ID, n_workers=N_WORKERS)

    res = gpd.read_file(RESERVOIR_FILE)[[ID_COL, 'geometry']].head(N_RESERVOIRS)
    urma = resdlem_force.select_urma_cells(res, id_col=ID_COL, config=cfg)
    prism = resdlem_force.select_prism_cells(res, id_col=ID_COL, config=cfg)

    # one row per reservoir: URMA cells, PRISM cells, original polygon
    table = urma[[ID_COL, 'geometry']].rename_geometry('urma_cells')
    p = prism.set_index(ID_COL).geometry
    table['prism_cells'] = gpd.GeoSeries(p.reindex(table[ID_COL]).values,
                                         index=table.index, crs=p.crs)
    r = res.set_index(ID_COL).geometry
    table['reservoir'] = gpd.GeoSeries(r.reindex(table[ID_COL]).values,
                                       index=table.index, crs=r.crs)

    df = resdlem_force.extract_urma(table, id_col=ID_COL, config=cfg,
                                    start=START, end=END,
                                    reservoir_col='reservoir')
    df.to_csv(OUT_CSV, index=False)
    print(df[[ID_COL, 'date', 'th', 'fch_m', 'vs2m', 'tmax', 'pr']].head())
    print(f'{len(df)} rows -> {OUT_CSV}')
