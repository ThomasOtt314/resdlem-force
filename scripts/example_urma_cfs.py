import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import logging
import geopandas as gpd
import resdlem_force

RESERVOIR_FILE = '/Users/Thomas.Ott@dri.edu/Documents/Work_Projects/nasa_revap/gis/owen_master_v2/owen_master_v2.shp'
ID_COL = 'OWEN_ID'
IDS = ['BORGIS_146', 'BORGIS_64']
PROJECT_ID = 'nasa-revap'
N_WORKERS = 20
INIT_DATE = None          # None = newest CFS run
MEMBERS = [f'ens{i:02d}' for i in range(1, 17)] + ['ens_mean', 'ens_p10', 'ens_p90']
PRECIP = True

if __name__ == '__main__':
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger('resdlem_force').setLevel(logging.INFO)
    cfg = resdlem_force.RunConfig(project=PROJECT_ID, n_workers=N_WORKERS)

    res = gpd.read_file(RESERVOIR_FILE)
    res = res[res[ID_COL].isin(IDS)][[ID_COL, 'geometry']]
    urma = resdlem_force.select_urma_cells(res, id_col=ID_COL, config=cfg)
    prism = resdlem_force.select_prism_cells(res, id_col=ID_COL, config=cfg)
    table = urma[[ID_COL, 'geometry']].rename_geometry('urma_cells')
    p = prism.set_index(ID_COL).geometry
    table['prism_cells'] = gpd.GeoSeries(
        p.reindex(table[ID_COL]).values, index=table.index, crs=p.crs)

    df = resdlem_force.extract_urma_cfs(table, id_col=ID_COL, config=cfg,
                                        init_date=INIT_DATE, members=MEMBERS,
                                        precip=PRECIP)
    print(df)
