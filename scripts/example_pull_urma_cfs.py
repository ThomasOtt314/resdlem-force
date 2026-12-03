"""Pull a 30-day URMA/PRISM bias-corrected CFS forecast (met from URMA, precip
from PRISM) for 10 reservoirs and one ensemble member."""

import datetime as dt

import geopandas as gpd
import resdlem_force

RESERVOIR_FILE = '/Users/Thomas.Ott@dri.edu/Documents/Work_Projects/nasa_revap/gis/owen_master_v2/owen_master_v2.shp'
ID_COL = 'OWEN_ID'
N_RESERVOIRS = 10          # the first 10 reservoirs in the file
MEMBER = 'ens01'           # or ens02-ens16, ens_mean, ens_p10, ...
N_DAYS = 30                # forecast days, starting today
OUT_CSV = 'urma_prism_cfs_forecast.csv'

if __name__ == '__main__':
    cfg = resdlem_force.RunConfig(project='nasa-revap', n_workers=4)

    # reservoirs -> their URMA cells (met) and PRISM cells (precip)
    res = gpd.read_file(RESERVOIR_FILE)[[ID_COL, 'geometry']].head(N_RESERVOIRS)
    urma = resdlem_force.select_urma_cells(res, id_col=ID_COL, config=cfg)
    prism = resdlem_force.select_prism_cells(res, id_col=ID_COL, config=cfg)

    table = urma[[ID_COL, 'geometry']].rename_geometry('urma_cells')
    p = prism.set_index(ID_COL).geometry
    table['prism_cells'] = gpd.GeoSeries(p.reindex(table[ID_COL]).values,
                                         index=table.index, crs=p.crs)

    # newest CFS run, only today .. today + 29
    today = dt.date.today()
    df = resdlem_force.extract_urma_cfs(
        table, id_col=ID_COL, config=cfg, members=[MEMBER],
        start=today, end=today + dt.timedelta(days=N_DAYS - 1))

    df.to_csv(OUT_CSV, index=False)
    print(df.head())
    print(f"{df[ID_COL].nunique()} reservoirs, days {df['date'].min()}.."
          f"{df['date'].max()} ({df['date'].nunique()}), run "
          f"{df['init_date'].iloc[0]} -> {OUT_CSV}")
