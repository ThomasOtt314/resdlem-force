"""Fetch length of every reservoir at every wind direction (0-359 deg), on
its own (no Earth Engine), written as a CSV: OWEN_ID, Area, Unit,
angle_0 ... angle_359. extract_urma(..., reservoir_col=...) uses the same
calculation for the daily fetch (fch_m) at each day's wind direction."""

import resdlem_force

RESERVOIR_FILE = '/Users/Thomas.Ott@dri.edu/Documents/Work_Projects/nasa_revap/gis/owen_master_v2/owen_master_v2.shp'
ID_COL = 'OWEN_ID'
OUT_CSV = 'owen_fetchlengths.csv'
# projected CRS to compute in; the file is reprojected to it. None = the
# file's own CRS if projected, otherwise EPSG:5070 (CONUS Albers, metres)
WORK_CRS = 'EPSG:5070'

if __name__ == '__main__':
    fetch = resdlem_force.extract_fetch(RESERVOIR_FILE, id_col=ID_COL,
                                        out_csv=OUT_CSV,
                                        work_crs=WORK_CRS)
    print(fetch.iloc[:5, :6])
    print(f'{len(fetch)} reservoirs x {fetch.shape[1] - 3} angles '
          f'({fetch["Unit"].iloc[0]}) -> {OUT_CSV}')
