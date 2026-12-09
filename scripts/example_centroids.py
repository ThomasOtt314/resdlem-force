"""Centroid and internal point of every reservoir, saved as a GeoPackage."""

import resdlem_force

RESERVOIR_FILE = '/Users/Thomas.Ott@dri.edu/Documents/Work_Projects/nasa_revap/gis/owen_master_v2/owen_master_v2.shp'
ID_COL = 'OWEN_ID'
OUT_FILE = 'owen_master_v2_points.gpkg'

if __name__ == '__main__':
    # method='internal' (default): geometry = the internal point, always
    # inside the polygon; method='standard': geometry = the area centroid.
    # Both points are in the columns either way.
    pts = resdlem_force.select_centroids(RESERVOIR_FILE, id_col=ID_COL,
                                         method='internal')
    pts.to_file(OUT_FILE)
    outside = pts[~pts['CEN_INSIDE']]
    print(f'{len(pts)} reservoirs -> {OUT_FILE}; {len(outside)} have their '
          f'centroid outside the polygon')
    print(outside[[ID_COL, 'CEN_LON', 'CEN_LAT', 'INT_LON', 'INT_LAT']]
          .head())
