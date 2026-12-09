"""Tests for extract_fetch (no Earth Engine).

Run either way, no install needed:
  - in Spyder / plain Python: run this file (it calls pytest on itself)
  - from a terminal:          pytest tests/test_fetch.py
"""

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / 'src'
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import polars as pl
import pytest
import shapely
import shapely.affinity
from shapely.geometry import MultiPolygon, Polygon, box

import resdlem_force
from resdlem_force.fetch import angle_matrix, widths

X0, Y0 = -2_000_000, 2_000_000                       # EPSG:5070 metres


def _rotate_reference(geom, angles):
    """The original method: rotate about the centroid, width from bounds."""
    out = []
    for a in angles:
        b = shapely.affinity.rotate(geom, a, 'centroid').bounds
        out.append(geom.area / abs(b[2] - b[0]))
    return np.array(out)


def _wiggly_lake(rng, n, cx, cy, r):
    t = np.sort(rng.uniform(0, 2 * np.pi, n))
    rad = r * (1 + 0.5 * np.sin(5 * t)
               + 0.2 * rng.standard_normal(n).clip(-1, 1))
    rad = np.abs(rad) + 0.05 * r
    return Polygon(np.c_[cx + rad * np.cos(t), cy + rad * np.sin(t)]
                   ).buffer(0)


def _inputs():
    import geopandas as gpd
    rect = box(X0, Y0, X0 + 1000, Y0 + 200)           # 1000 m E-W, 200 m N-S
    holed = Polygon([(0, 0), (1000, 0), (1000, 300), (0, 300)],
                    [[(100, 100), (200, 100), (200, 200), (100, 200)]])
    holed = shapely.affinity.translate(holed, X0 + 5000, Y0)
    multi = MultiPolygon([box(X0, Y0 + 9000, X0 + 100, Y0 + 9100),
                          box(X0 + 500, Y0 + 9000, X0 + 600, Y0 + 9100)])
    return gpd.GeoDataFrame({'OWEN_ID': ['rect', 'holed', 'multi'],
                             'NAME': ['Rect', None, 'Multi']},
                            geometry=[rect, holed, multi], crs='EPSG:5070')


def test_rectangle_known_values():
    gdf = _inputs()
    out = resdlem_force.extract_fetch(gdf, id_col='OWEN_ID')
    r = out.set_index('OWEN_ID').loc['rect']
    assert r['Area'] == pytest.approx(200_000)
    assert r['Unit'] == 'meter'
    assert r['angle_0'] == pytest.approx(200.0)       # width 1000
    assert r['angle_90'] == pytest.approx(1000.0)     # width 200
    assert r['angle_180'] == pytest.approx(200.0)


def test_matches_rotate_method():
    rng = np.random.default_rng(0)
    gdf = _inputs()
    lakes = [_wiggly_lake(rng, int(rng.integers(50, 2000)),
                          X0 + rng.uniform(0, 1e5), Y0 + rng.uniform(0, 1e5),
                          rng.uniform(50, 5000)) for _ in range(20)]
    geoms = list(gdf.geometry) + lakes
    pm = angle_matrix(range(360))
    for g in geoms:
        ref = _rotate_reference(g, range(360))
        new = g.area / widths(g, pm)
        assert np.max(np.abs(new - ref) / ref) < 1e-9


def test_output_shape_order_and_columns():
    gdf = _inputs()
    out = resdlem_force.extract_fetch(gdf, id_col='OWEN_ID')
    assert list(out.columns[:3]) == ['OWEN_ID', 'Area', 'Unit']
    assert list(out.columns[3:]) == [f'angle_{a}' for a in range(360)]
    assert out['OWEN_ID'].tolist() == ['rect', 'holed', 'multi']
    # hole subtracted from the area
    assert out['Area'].iloc[1] == pytest.approx(300_000 - 10_000)
    # custom angles
    out2 = resdlem_force.extract_fetch(gdf, id_col='OWEN_ID',
                                       angles=[0, 22.5, 90])
    assert list(out2.columns[3:]) == ['angle_0', 'angle_22.5', 'angle_90']
    assert out2['angle_90'].tolist() == pytest.approx(out['angle_90'].tolist())


def test_geographic_path_and_polars(tmp_path):
    gdf = _inputs()
    ref = resdlem_force.extract_fetch(gdf, id_col='OWEN_ID')
    # lon/lat GeoPackage -> computed in EPSG:5070 -> same numbers
    path = tmp_path / 'res.gpkg'
    gdf.to_crs(4326).to_file(path, layer='reservoirs', driver='GPKG')
    out = resdlem_force.extract_fetch(str(path), id_col='OWEN_ID',
                                      layer='reservoirs')
    assert out['Unit'].unique().tolist() == ['meter']
    for c in ('Area', 'angle_0', 'angle_45', 'angle_90'):
        assert out[c].tolist() == pytest.approx(ref[c].tolist(), rel=1e-6)
    # polars in -> polars out
    tbl = pl.DataFrame({'OWEN_ID': gdf['OWEN_ID'].tolist(),
                        'geometry': list(shapely.to_wkb(gdf.geometry.values))})
    p = resdlem_force.extract_fetch(tbl, id_col='OWEN_ID', crs='EPSG:5070')
    assert isinstance(p, pl.DataFrame)
    assert p.columns == list(ref.columns)
    assert p['angle_45'].to_list() == pytest.approx(ref['angle_45'].tolist())
    with pytest.raises(ValueError, match='crs is required'):
        resdlem_force.extract_fetch(tbl, id_col='OWEN_ID')


def test_errors():
    import geopandas as gpd
    gdf = _inputs()
    with pytest.raises(ValueError, match='angles'):
        resdlem_force.extract_fetch(gdf, id_col='OWEN_ID', angles=[])
    with pytest.raises(KeyError):
        resdlem_force.extract_fetch(gdf, id_col='NOPE')
    dup = gpd.GeoDataFrame({'OWEN_ID': ['a', 'a']},
                           geometry=[box(0, 0, 1, 1), box(2, 2, 3, 3)],
                           crs='EPSG:5070')
    with pytest.raises(ValueError, match='duplicate'):
        resdlem_force.extract_fetch(dup, id_col='OWEN_ID')
    with pytest.raises(TypeError):
        resdlem_force.extract_fetch(123, id_col='OWEN_ID')


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-v']))


def test_out_csv_layout(tmp_path):
    """out_csv: same layout as owen_fetchlengths_v2.csv -- OWEN_ID, Area,
    Unit, angle_0 ... angle_359, no index, full precision."""
    import pandas as pd
    gdf = _inputs()
    path = tmp_path / 'fetch.csv'
    out = resdlem_force.extract_fetch(gdf, id_col='OWEN_ID', out_csv=path)
    back = pd.read_csv(path)
    assert list(back.columns) == ['OWEN_ID', 'Area', 'Unit'] + \
        [f'angle_{a}' for a in range(360)]
    assert back['OWEN_ID'].tolist() == ['rect', 'holed', 'multi']
    assert back['Unit'].unique().tolist() == ['meter']
    np.testing.assert_array_equal(back.iloc[:, 3:].to_numpy(),
                                  out.iloc[:, 3:].to_numpy())   # exact
    # polars input writes the same file
    tbl = pl.DataFrame({'OWEN_ID': gdf['OWEN_ID'].tolist(),
                        'geometry': list(shapely.to_wkb(gdf.geometry.values))})
    p2 = tmp_path / 'fetch_pl.csv'
    resdlem_force.extract_fetch(tbl, id_col='OWEN_ID', crs='EPSG:5070',
                                out_csv=p2)
    assert p2.read_text() == path.read_text()


def test_work_crs():
    """work_crs: reproject to the CRS the user wants, whatever the input."""
    gdf = _inputs()                                    # EPSG:5070
    ref = resdlem_force.extract_fetch(gdf, id_col='OWEN_ID')
    # lon/lat input, computed in EPSG:5070 on request -> same as the 5070 input
    out = resdlem_force.extract_fetch(gdf.to_crs(4326), id_col='OWEN_ID',
                                      work_crs='EPSG:5070')
    assert out['angle_90'].tolist() == pytest.approx(ref['angle_90'].tolist(),
                                                     rel=1e-6)
    # a feet CRS: rectangle drawn 1000 m E-W / 200 m N-S IN that CRS, sent in
    # lon/lat -> back in that CRS: Area / fetch / Unit in US feet
    import geopandas as gpd
    ft_m = 1200 / 3937                                 # US survey foot, m
    x0, y0 = 6_000_000, 2_000_000                      # EPSG:2227 feet
    r = box(x0, y0, x0 + 1000 / ft_m, y0 + 200 / ft_m)
    g = gpd.GeoDataFrame({'OWEN_ID': ['r']}, geometry=[r], crs='EPSG:2227')
    ft = resdlem_force.extract_fetch(g.to_crs(4326), id_col='OWEN_ID',
                                     work_crs='EPSG:2227')
    assert 'foot' in ft['Unit'].iloc[0]
    assert ft['angle_90'].iloc[0] == pytest.approx(1000 / ft_m, rel=1e-6)
    assert ft['angle_0'].iloc[0] == pytest.approx(200 / ft_m, rel=1e-6)
    # the same polygon computed in Albers (EPSG:5070) is rotated by the
    # difference in grid north between the two projections -> different
    # numbers at a given angle: the CRS choice matters for the direction
    alb = resdlem_force.extract_fetch(g, id_col='OWEN_ID',
                                      work_crs='EPSG:5070')
    assert alb['angle_90'].iloc[0] < 0.9 * 1000
    with pytest.raises(ValueError, match='projected'):
        resdlem_force.extract_fetch(gdf, id_col='OWEN_ID', work_crs=4326)
