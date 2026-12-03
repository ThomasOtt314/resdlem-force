"""Pull a 14-day CFS-gridMET forecast (RTMA-gridMET bias-corrected) for 10
reservoirs and one ensemble member."""

import datetime as dt

import geopandas as gpd
import resdlem_force

RESERVOIR_FILE = '/Users/Thomas.Ott@dri.edu/Documents/Work_Projects/nasa_revap/gis/owen_master_v2/owen_master_v2.shp'
ID_COL = 'OWEN_ID'
N_RESERVOIRS = 10          # the first 10 reservoirs in the file
MEMBER = 'ens01'           # ens01-ens48
N_DAYS = 14                # forecast days, starting today (28 are stored)
OUT_CSV = 'cfs_gridmet_forecast.csv'

if __name__ == '__main__':
    cfg = resdlem_force.RunConfig(project='nasa-revap', n_workers=4)

    # reservoirs -> their gridMET 4 km cells
    res = gpd.read_file(RESERVOIR_FILE)[[ID_COL, 'geometry']].head(N_RESERVOIRS)
    cells = resdlem_force.select_gridmet_cells(res, id_col=ID_COL, config=cfg)
    table = cells[[ID_COL, 'geometry']].rename_geometry('gridmet_cells')

    today = dt.date.today()
    df = resdlem_force.extract_cfs_gridmet(
        table, id_col=ID_COL, config=cfg, members=[MEMBER],
        start=today, end=today + dt.timedelta(days=N_DAYS - 1))

    df.to_csv(OUT_CSV, index=False)
    print(df.head())
    print(f"{df[ID_COL].nunique()} reservoirs, dates {df['date'].min()}.."
          f"{df['date'].max()} ({df['date'].nunique()}) -> {OUT_CSV}")
