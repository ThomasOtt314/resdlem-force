# resdlem-force

This package is designed to run with resdlem. This package streamlines the cell geometry selection and the extraction of URMA and PRISM data from earth engine for running the dlem model.

## Install

```bash
pip install resdlem-force
```

Needs an authenticated Earth Engine account (see google earth engine api for setting this up).

## Example Python Code

```python
import geopandas as gpd
import resdlem_force

# Run under this guard: extract_urma starts worker processes,
# which needs it on macOS and Windows.
if __name__ == '__main__':

    # Set up configuratio file (based off of Google Cloud Project)
    cfg = resdlem_force.RunConfig(project='your-ee-project')
    gdf = gpd.read_file('reservoirs.gpkg') # can be shapfile

    # cell selection
    urma = resdlem_force.select_urma_cells(gdf, id_col='ID', config=cfg)
    prism = resdlem_force.select_prism_cells(gdf, id_col='ID', config=cfg)

    # Build pandas dataframe from both
    table = urma[['ID', 'geometry']].rename_geometry('urma_cells')
    p = prism.set_index('ID').geometry
    table['prism_cells'] = gpd.GeoSeries(
        p.reindex(table['ID']).values, index=table.index, crs=p.crs)

    # Note: "table" must have and ID column, and two geometry columns, one labled "urma_cells" and another labeled "prism_cells".
    df = resdlem_force.extract_urma(table, id_col='ID', config=cfg,
                                    start='2020-07-01', end='2020-07-31')
```

- `select_urma_cells` / `select_prism_cells`: reservoir polygons in, GeoDataFrame of the selected grid cells out.
- `extract_urma`: daily forcing data as a pandas DataFrame. `precip=False` skips precipitation (no `pr` / `pr_source`, no PRISM cells needed).
- `plot_cells`: maps of a reservoir and its selected cells.

See `scripts/` folder for full examples.

## Available Functions

| function | what it does |
| --- | --- |
| [`RunConfig`](#runconfig) | settings for a run: Earth Engine project, workers, quota check etc. |
| [`select_urma_cells`](#select_urma_cells) | reservoir polygons → URMA 2.5 km cells (met variables) |
| [`select_prism_cells`](#select_prism_cells) | reservoir polygons → PRISM 800 m cells (precipitation) |
| [`select_gridmet_cells`](#select_gridmet_cells) | reservoir polygons → gridMET 4 km cells (CFS-gridMET forecast) |
| [`select_centroids`](#select_centroids) | reservoir polygons → area centroid and internal point of each (no Earth Engine) |
| [`extract_fetch`](#extract_fetch) | reservoir polygons → fetch length (area / width) at each wind direction (no Earth Engine) |
| [`extract_urma`](#extract-forcing-data) | URMA and PRISM cells → daily forcing data (pandas DataFrame) |
| [`extract_urma_cfs`](#extract-urma-cfs-forecast) | URMA and PRISM cells → 42-day CFS forecast bias-corrected to URMA (`urma_cfs`) and PRISM precipitation (`prism_cfs`), 16 members and ensemble statistics (pandas DataFrame) |
| [`extract_cfs_gridmet`](#extract-cfs-gridmet-forecast) | gridMET cells → 28-day CFS-gridMET forecast with the RTMA-gridMET bias correction, 48 members (pandas DataFrame) |
| [`plot_cells`](#plot_cells) | maps of a reservoir and its selected cells |

---

### RunConfig

`resdlem_force.RunConfig(project, ...)`

Settings passed to every function as `config`. Only `project` is required; the rest have defaults.

#### Inputs

| argument | description | default |
| --- | --- | --- |
| `project` | Google Cloud project used for Earth Engine | required |
| `n_workers` | parallel worker processes; 1 = run in this process (for debugging) | `8` |
| `days_per_request` | consecutive dates stacked into one Earth Engine request | `5` |
| `features_per_request` | max reservoirs per request (for chunking) | `1000` |
| `max_request_bytes` | max geometry size per request (Earth Engine's limit is \~10.5 MB) | `4000000` |
| `tile_scale` | Earth Engine `tileScale`; raise to 2 or 4 only on a memory error | `1` |
| `max_retries` | attempts per Earth Engine call or download | `5` |
| `retry_wait_secs` | base wait between retries (grows each attempt) | `10.0` |
| `download_timeout_secs` | timeout for each data download | `600.0` |
| `check_quota` | before extracting, estimate the run's compute and stop if it is more than the project's remaining monthly Earth Engine quota | `True` |
| `eecu_s_per_reservoir_day` | `extract_urma` cost per reservoir-day used for that estimate (EECU-seconds; measured 0.024 for a one-day update, less per day for multi-day runs) | `0.03` |
| `eecu_s_per_reservoir_day_cfs` | `extract_urma_cfs` cost per reservoir × forecast day (EECU-seconds; members add little; measured ~0.002) | `0.004` |
| `eecu_s_per_reservoir_member_day_cfs` | `extract_urma_cfs` with `engine='ee'`: cost per reservoir × member × forecast day (measured 0.0099) | `0.012` |
| `eecu_s_per_reservoir_member_day_cfs_gridmet` | `extract_cfs_gridmet` cost per reservoir × member × forecast day (EECU-seconds; measured 0.00013) | `0.0003` |
| `quota_fraction` | stop if the estimate is more than this fraction of the remaining quota | `1.0` |
| `base_url` | Earth Engine endpoint; `None` = the standard endpoint | high-volume endpoint |

---

### select_urma_cells

`resdlem_force.select_urma_cells(geometry, id_col, config, ...)`

Reservoir polygons in, the URMA 2.5 km cells used for the met variables out. The cell geometries are used to control what cells we are using.

#### Inputs

| argument | description |
| --- | --- |
| `geometry` | reservoir polygons: a GeoDataFrame, or a path to a .shp / .gpkg |
| `id_col` | name of the unique reservoir ID column |
| `config` | `resdlem_force.RunConfig(project='your-ee-project')` |
| `layer` | optional: layer to read from a multi-layer .gpkg |
| `water_mask_col` | optional: existing 0/1 column that sets which reservoirs use the water mask (default: decided from the water mask) |
| `sample` | optional: run on a random N reservoirs, for a trial |

#### Output

A GeoDataFrame with every column of the input, plus:

| column | description | units |
| --- | --- | --- |
| `N_CELLS` | number of URMA cells selected for each geometry | # |
| `ELEV_M` | mean elevation of the selected cells | m |
| `WATER_MASK` | 1 = cells selected with the water mask, 0 = with the overlap/elevation rule |  |
| `geometry` | the selected URMA cells (2.5 km), in the input CRS; empty if no cells were selected |  |

#### How cells are selected

1. Candidates are the URMA cells that intersect with the reservoir polygon. Cells that only touch it along an edge or at a corner are not counted.
2. **Water-mask rule:** if any candidate cell is water in the URMA water mask they are selected. `WATER_MASK = 1`
3. **Overlap/elevation rule**: keep the candidate cells whose overlap with the polygon is at least the 50% overlap; of those, keep the bottom 50% elevation cells.`WATER_MASK = 0`

---

### select_prism_cells

`resdlem_force.select_prism_cells(geometry, id_col, config, ...)`

Reservoir polygons in, the PRISM 800 m cells used for precipitation out.

#### Inputs

| argument | description |
| --- | --- |
| `geometry` | reservoir polygons: a GeoDataFrame, or a path to a .shp / .gpkg |
| `id_col` | name of the unique reservoir ID column |
| `config` | `resdlem_force.RunConfig(project='your-ee-project')` |
| `layer` | optional: layer to read from a multi-layer .gpkg |
| `sample` | optional: run on a random N reservoirs, for a trial |

#### Output

A GeoDataFrame with every column of the input, plus:

| column | description | units |
| --- | --- | --- |
| `N_CELLS` | number of PRISM 800 m cells selected |  |
| `geometry` | the selected PRISM 800 m cells, in the input CRS |  |

#### How cells are selected

1. Candidates are the PRISM 800 m cells that intersect with the reservoir polygon. Cells that only touch it along an edge or at a corner are not counted.
2. Cells are taken in order of overlap with the polygon, largest first (fully covered cells first), until their total area reaches the polygon's area. The selection is at most one cell larger than the polygon.
3. A reservoir smaller than one cell gets the one cell it overlaps most.

#### Example

BORGIS_146, water-mask rule; yellow = URMA cells, magenta = PRISM 800 m cells.

![BORGIS_146 selected cells](images/borgis_146_cells.jpg)

---

### Extract Forcing Data

`resdlem_force.extract_urma(table, id_col, config, start, end, ...)`

URMA and PRISM cells in, daily forcing data out.

#### Inputs

| argument | description |
| --- | --- |
| `table` | one row per reservoir: the ID column, a `urma_cells` geometry column (from `select_urma_cells`) and a `prism_cells` geometry column (from `select_prism_cells`) |
| `id_col` | name of the unique reservoir ID column |
| `config` | `resdlem_force.RunConfig(project='your-ee-project')` |
| `start`, `end` | first and last date, both included (`'YYYY-MM-DD'`); or `dates=` one date or a list |
| `precip` | optional: `False` skips precipitation (no `pr` / `pr_source`, no `prism_cells` column needed); default `True` |
| `urma_cells_col`, `prism_cells_col` | optional: other names for the two geometry columns |
| `allow_partial` | optional: `True` returns the rows that succeeded instead of raising on a failure; default `False` |
| `engine` | optional: `'local'` (default) reads the stored URMA and PRISM values at every pixel of the cells with Earth Engine `getRegion` and computes the derived variables, the means and the precipitation fallback on your computer; `'ee'` does it in Earth Engine with `reduceRegions` (versions 1.0–1.3). Same values; for a 30-day pull `'local'` used about 37% less Earth Engine compute and half the time (about the same for a single day) |
| `reservoir_col` | optional: a column holding the **reservoir polygons** (the original outlines, not the cells). When given, the output gets `fch`, the daily fetch. A GeoSeries column carries its own CRS; for WKB/WKT or polars input also pass `reservoir_crs` |
| `fetch_crs` | optional: projected CRS to compute the fetch in (e.g. `'EPSG:5070'`). Default: the polygons' CRS if projected in metres, otherwise EPSG:5070. `fch` is in metres either way. |

#### Output

A pandas DataFrame, one row per reservoir and day.

| column | description | units |
| --- | --- | --- |
| ID (id\_col) | your reservoir ID, as text |  |
| `date` | date, `YYYYMMDD` |  |
| `tmin` | minimum temperature | deg C |
| `tmax` | maximum temperature | deg C |
| `tavg` | mean temperature, (`tmax` + `tmin`) / 2 | deg C |
| `pres` | atmospheric pressure | Pa |
| `sph` | specific humidity | kg/kg |
| `ws2m` | 2 m wind speed | m/s |
| `wdir` | wind direction (median over the cells) | deg |
| `srad` | solar radiation | W/m² |
| `vpd` | vapor pressure deficit | kPa |
| `etr` | alfalfa reference ET | mm/day |
| `eto` | grass reference ET | mm/day |
| `pr` | precipitation (PRISM 800 m, then PRISM 4 km, then URMA) | mm |
| `fch` | fetch: the reservoir's fetch length (`extract_fetch`, area / width) at that day's wind direction `wdir`, nearest whole degree. Only with `reservoir_col` | m |
| `pr_source` | `prism800`, `prism4k` or `urma` |  |
| `urma_status` | `permanent`, `provisional` or `unknown` |  |
| `processed_date` | date the rows were produced, `YYYY-MM-DD` |  |

Renamed in 2.0.0 (all three `extract_*` functions): `vs2m` → `ws2m`, `th` → `wdir`, `fch_m` → `fch`; `tavg` added. The values are unchanged.

---

### select_gridmet_cells

`resdlem_force.select_gridmet_cells(geometry, id_col, config, ...)`

Reservoir polygons in, the gridMET 4 km cells used by `extract_cfs_gridmet` out. Same inputs, output and selection rule as [`select_prism_cells`](#select_prism_cells), on the gridMET 4 km grid (1/24°, EPSG:4326).

---

### select_centroids

`resdlem_force.select_centroids(geometry, id_col, method='internal', ...)`

Reservoir polygons in, two points per reservoir out. Runs on your computer; no Earth Engine and no `config` needed.

- **Centroid:** the area centroid of the polygon. For a C- or U-shaped reservoir, or one in several parts, it can fall outside the polygon.
- **Internal point:** the centroid when it is inside the polygon, otherwise the pole of inaccessibility of the largest part, so it is always inside. It is the point `select_urma_cells` uses.

Both are computed in a projected CRS (yours if it is projected, otherwise EPSG:5070).

#### Inputs

| argument | description |
| --- | --- |
| `geometry` | the reservoir polygons: a GeoDataFrame, a `.shp` / `.gpkg` path, or a polars DataFrame with WKB/WKT geometry (then `crs` is required) |
| `id_col` | name of the unique reservoir ID column |
| `method` | optional: which point becomes the output geometry: `'internal'` (default), the internal point, or `'standard'`, the area centroid. Both points are returned as columns either way |
| `layer` | optional: layer of a multi-layer GeoPackage |

#### Output

A GeoDataFrame with every original column unchanged, plus:

| column | description |
| --- | --- |
| `CEN_LON`, `CEN_LAT` | area centroid, degrees (EPSG:4326) |
| `INT_LON`, `INT_LAT` | internal point, degrees (EPSG:4326) |
| `CEN_INSIDE` | `True` when the centroid is inside the polygon (then both points are the same) |
| `geometry` | the point chosen by `method`, in the input CRS |

The column names are 10 characters or fewer, so the result can be saved as a shapefile. A polars DataFrame in gives a polars DataFrame out: the ID and the five columns.

#### Example

```python
import resdlem_force

pts = resdlem_force.select_centroids('reservoirs.gpkg', id_col='ID')
pts.to_file('reservoir_points.gpkg')
print(pts[~pts['CEN_INSIDE']])          # reservoirs whose centroid is outside
```

---

### extract_fetch

`resdlem_force.extract_fetch(geometry, id_col, angles=range(360), ...)`

Reservoir polygons in, fetch length at each wind direction out. Runs on your computer; no Earth Engine and no `config` needed.

Fetch at an angle is the polygon area divided by its width, where the width is the polygon's east-west extent after rotating it counter-clockwise by that angle (Zhao and Gao, 2019). The angle is the direction the wind blows **from**: 90 = wind from the east. Computed in your CRS if it is projected, otherwise in EPSG:5070.

#### Inputs

| argument | description |
| --- | --- |
| `geometry` | the reservoir polygons: a GeoDataFrame, a `.shp` / `.gpkg` path, or a polars DataFrame with WKB/WKT geometry (then `crs` is required) |
| `id_col` | name of the unique reservoir ID column |
| `angles` | optional: wind-from directions in degrees; default 0, 1, ..., 359 |
| `layer` | optional: layer of a multi-layer GeoPackage |
| `out_csv` | optional: path to also write the table as a CSV, in the layout below (no index, full precision) |
| `work_crs` | optional: projected CRS to compute in, e.g. `'EPSG:5070'`, `'EPSG:32611'`, `26911`. The polygons are reprojected to it whatever CRS the file is in; Area, the angles and `Unit` are in its units. Default: the file's CRS if projected, otherwise EPSG:5070. A geographic CRS is rejected. |

#### Output

A pandas DataFrame (polars DataFrame for polars input), one row per reservoir in input order. It is not a GeoDataFrame: 360 columns do not fit a shapefile, so join it on `id_col` if you need the geometry.

| column | description |
| --- | --- |
| `id_col` | the reservoir ID |
| `Area` | polygon area, holes subtracted, in squared CRS units |
| `Unit` | linear unit of the CRS, e.g. `meter` |
| `angle_0` ... `angle_359` | fetch at that angle, in CRS linear units; NaN if the width is 0 |

#### Example

```python
import resdlem_force

fetch = resdlem_force.extract_fetch('reservoirs.gpkg', id_col='OWEN_ID',
                                    out_csv='reservoir_fetchlengths.csv')
```

---

### Extract URMA-CFS Forecast

`resdlem_force.extract_urma_cfs(table, id_col, config, init_date=None, ...)`

URMA and PRISM cells in, the 42-day CFSv2 forecast out: met variables bias-corrected to URMA (`urma_cfs`), precipitation bias-corrected to PRISM (`prism_cfs`), for each of the 16 ensemble members and, optionally, the ensemble statistics.

#### Inputs

| argument | description |
| --- | --- |
| `table` | same table as `extract_urma`: the ID column, `urma_cells` and `prism_cells` |
| `id_col` | name of the unique reservoir ID column |
| `config` | `resdlem_force.RunConfig(project='your-ee-project')` |
| `init_date` | optional: the CFS run (`'YYYY-MM-DD'`); default the newest run. Older runs only keep some of their days |
| `start`, `end` | optional: only the run's forecast days from `start` to `end` (both included, `'YYYY-MM-DD'`); default all 42. `pr` does not depend on the range |
| `members` | optional: members to extract; default all 16 (`ens01`–`ens16`). Ensemble statistics can be added: `ens_mean`, `ens_median`, `ens_min`, `ens_max`, `ens_p10`, `ens_p25`, `ens_p75`, `ens_p90` |
| `precip` | optional: `False` skips precipitation (no `pr`, no `prism_cells` column needed); default `True` |
| `engine` | optional: `'local'` (default) reads the stored climatologies and CFS anomalies and applies the correction locally; `'ee'` computes it in Earth Engine (versions 1.1–1.2). Same values; `'local'` uses about 30× less Earth Engine compute |
| `allow_partial` | optional: as in `extract_urma` (with `engine='ee'`; the local engine completes or raises) |
| `reservoir_col`, `reservoir_crs`, `fetch_crs` | optional: as in `extract_urma`. Adds `fch`, the fetch at each member's forecast wind direction `wdir` for that day |

#### Output

A pandas DataFrame, one row per reservoir, member and forecast day.

| column | description | units |
| --- | --- | --- |
| ID (id\_col) | your reservoir ID, as text |  |
| `init_date` | the CFS run, `YYYYMMDD` |  |
| `member` | `ens01` … `ens16`, or a statistic such as `ens_p10` |  |
| `lead_day` | 1–42 |  |
| `date` | forecast day, `YYYYMMDD` |  |
| `tmin`, `tmax`, `tavg`, `pres`, `sph`, `ws2m`, `wdir`, `srad`, `vpd`, `etr`, `eto`, `pr`, `fch` | as in `extract_urma` (`fch` only with `reservoir_col`; for a statistic such as `ens_p10`, `tavg` is the average of that statistic's `tmax` and `tmin`) | as in `extract_urma` |
| `pr_source` | `prism_cfs` |  |
| `processed_date` | date the rows were produced, `YYYY-MM-DD` |  |

#### Example

```python
import geopandas as gpd
import resdlem_force

if __name__ == '__main__':
    cfg = resdlem_force.RunConfig(project='your-ee-project')
    res = gpd.read_file('reservoirs.gpkg')

    urma = resdlem_force.select_urma_cells(res, id_col='ID', config=cfg)
    prism = resdlem_force.select_prism_cells(res, id_col='ID', config=cfg)
    table = urma[['ID', 'geometry']].rename_geometry('urma_cells')
    p = prism.set_index('ID').geometry
    table['prism_cells'] = gpd.GeoSeries(
        p.reindex(table['ID']).values, index=table.index, crs=p.crs)

    # newest CFS run, 16 members plus the ensemble mean and 10th / 90th percentiles
    members = [f'ens{i:02d}' for i in range(1, 17)] + ['ens_mean', 'ens_p10', 'ens_p90']
    df = resdlem_force.extract_urma_cfs(table, id_col='ID', config=cfg,
                                        members=members)

    # only the next 30 days, one member
    import datetime as dt
    today = dt.date.today()
    df30 = resdlem_force.extract_urma_cfs(table, id_col='ID', config=cfg,
                                          members=['ens01'], start=today,
                                          end=today + dt.timedelta(days=29))
```

#### How the forecast is built

The CFS anomaly of each member and day (forecast vs the CFS reforecast climatology) is applied to the 1991–2020 climatology of the forecast day's month-day, then averaged over the reservoir's cells like `extract_urma`. The CFS value is taken from the 0.94° cell each URMA / PRISM pixel falls in.

1. `tmax`, `tmin`: URMA climatology + CFS difference.
2. `srad`, `eto`, `etr`, `pres`, `ws2m`: URMA climatology × CFS ratio (wind adjusted from 10 m to 2 m).
3. `wdir`: URMA climatology + CFS direction difference, wrapped to 0–360°.
4. `vpd` and `sph`: calculated from the corrected temperatures, vapor pressure and pressure.
5. `pr`: CFS daily share (`PRATE_G`) × the PRISM 4 km climatology summed over the run's 42 days (`prism_cfs`).

With `engine='local'` (the default) the same calculation is done on your computer: the URMA climatology is read at the centre of every URMA pixel of the reservoir's cells, the PRISM 4 km climatology at every PRISM 800 m pixel, and the CFS anomalies once per 0.94° cell (all members together), with Earth Engine `getRegion`. Each pixel is corrected, then averaged over the reservoir's pixels (wind direction: median), exactly as Earth Engine reduces the corrected image. Nothing is written to disk. A full run of 44,000 reservoirs × 16 members × 28 days measured about 1.7 EECU-h, against about 56 EECU-h computed in Earth Engine. The two engines give the same values, except `wdir` of very large reservoirs (more than ~100 URMA cells): the local engine takes the exact median of the pixels, while Earth Engine's median reducer is approximate for that many values (checked 2026-12-03: 3 of 2,000 reservoirs, all over 100 cells, differed by up to 1.1°).

Ensemble statistics (`ens_p10` etc.) are statistics of the 16 member anomalies, applied like a member. For `tmax`, `tmin`, `srad`, `eto`, `etr`, `pres`, `ws2m` and `pr` that equals the statistic of the corrected members. `vpd` and `sph` of a statistic are calculated from the statistic of their inputs, which come from different members, so they are not exactly the statistic of the members' `vpd` / `sph`.

---

### Extract CFS-gridMET Forecast

`resdlem_force.extract_cfs_gridmet(table, id_col, config, start=None, end=None, ...)`

gridMET cells in, the CFSv2 forecast on the gridMET 4 km grid out, with the RTMA-gridMET monthly bias correction, for each of the 48 ensemble members. The forecast is read ready-made (no anomaly or climatology); only the newest forecast (28 days) is stored.

#### Inputs

| argument | description |
| --- | --- |
| `table` | the ID column and `gridmet_cells` (from `select_gridmet_cells`) |
| `id_col` | name of the unique reservoir ID column |
| `config` | `resdlem_force.RunConfig(project='your-ee-project')` |
| `start`, `end` | optional: forecast dates from `start` to `end` (both included, `'YYYY-MM-DD'`); default every stored date |
| `members` | optional: members to extract; default all 48 (`ens01`–`ens48`) |
| `gridmet_cells_col` | optional: name of the cells column; default `gridmet_cells` |
| `engine` | optional: `'local'` (default) reads the corrected forecast at the centre of every gridMET pixel of the cells with `getRegion` and averages locally; `'ee'` averages with `reduceRegions` in Earth Engine (1.2.0). Same values; `'local'` uses about half the compute |
| `allow_partial` | optional: as in `extract_urma` (with `engine='ee'`; the local engine completes or raises) |

#### Output

A pandas DataFrame, one row per reservoir, member and forecast date.

| column | description | units |
| --- | --- | --- |
| ID (id\_col) | your reservoir ID, as text |  |
| `member` | `ens01` … `ens48` |  |
| `date` | forecast date, `YYYYMMDD` |  |
| `tmin`, `tmax` | minimum / maximum temperature | °C |
| `tavg` | (`tmax` + `tmin`) / 2 | °C |
| `sph` | specific humidity | kg/kg |
| `ws2m` | wind speed at 2 m | m/s |
| `srad` | shortwave radiation | W/m² |
| `vpd` | vapor pressure deficit | kPa |
| `eto` | grass reference ET | mm |
| `pr` | precipitation | mm |
| `processed_date` | date the rows were produced, `YYYY-MM-DD` |  |

There is no `etr`, wind direction (`wdir`, so no `fch`) or pressure forecast. The variable collections are not all updated at the same time, so for part of a day their dates can be a day apart. Variables are matched by date, so on the first or last date some variables can be empty (the run logs which).

#### Example

```python
import datetime as dt
import geopandas as gpd
import resdlem_force

if __name__ == '__main__':
    cfg = resdlem_force.RunConfig(project='your-ee-project')
    res = gpd.read_file('reservoirs.gpkg')

    cells = resdlem_force.select_gridmet_cells(res, id_col='ID', config=cfg)
    table = cells[['ID', 'geometry']].rename_geometry('gridmet_cells')

    today = dt.date.today()
    df = resdlem_force.extract_cfs_gridmet(table, id_col='ID', config=cfg,
                                           members=['ens01'], start=today,
                                           end=today + dt.timedelta(days=13))
```

#### How the forecast is built

For each variable and date, the forecast image of that date is read and the RTMA-gridMET bias of the date's month is applied, then averaged over the reservoir's cells:

1. `tmax`, `tmin`: forecast + bias, Kelvin → °C.
2. `ws2m`, `srad`, `eto`, `sph`: forecast × bias (wind then adjusted from 10 m to 2 m).
3. `vpd`, `pr`: as stored, no bias correction.

---

### plot_cells

`resdlem_force.plot_cells(geometry, id_col, config, ids, out_dir, ...)`

One map per reservoir: the reservoir polygon, its URMA cells and its PRISM 800 m cells (selected with the same rules as above), over Esri World Imagery, with a legend, a km scale bar and a flag saying whether the URMA water mask was used. The figures above were made with it. Needs an internet connection for the imagery.

#### Inputs

| argument | description | default |
| --- | --- | --- |
| `geometry` | the original reservoir polygons: a GeoDataFrame, or a path to a .shp / .gpkg | required |
| `id_col` | name of the unique reservoir ID column | required |
| `config` | `resdlem_force.RunConfig(project='your-ee-project')` | required |
| `ids` | list of reservoir IDs to plot | all rows (keep it small) |
| `out_dir` | folder to save the maps in, as `<id>_cells.<format>` | `None` (not saved) |
| `formats` | file formats, e.g. `('png',)`, `('pdf',)` or `('png', 'pdf')` | `('png',)` |
| `dpi` | resolution of saved images | `300` |
| `basemap` | `'esri'` for satellite imagery, `None` for a white background | `'esri'` |
| `title_col` | column to use as each map's title | the ID |
| `width_in` | figure width, inches | `6.5` |
| `layer` | layer to read from a multi-layer .gpkg | `None` |
| `water_mask_col` | as in `select_urma_cells` | `None` |
| `return_figures` | `True` returns the matplotlib figures instead of closing them | `False` |

#### Output

A dict keyed by reservoir ID: the list of saved file paths, or the matplotlib Figure when `return_figures=True`.

```python
resdlem_force.plot_cells(gdf, id_col='ID', config=cfg,
                         ids=['BORGIS_146', 'BORGIS_64'], out_dir='cell_maps')
```

---

## Data sources

All read from Google Earth Engine.

| data | Earth Engine ID | used for |
| --- | --- | --- |
| URMA daily (2.5 km) | `projects/climate-engine-pro/assets/noaa-urma/daily` | all variables except `pr`; `pr` fallback (`PCP`) |
| PRISM daily 800 m | `projects/sat-io/open-datasets/OREGONSTATE/PRISM_800_DAILY` | `pr` (`ppt`) |
| PRISM daily 4 km | `OREGONSTATE/PRISM/ANd` | `pr` fallback (`ppt`) |
| URMA water mask | `projects/climate-engine-pro/assets/noaa-urma/ancillary/water_mask` | URMA cell selection |
| URMA-grid elevation | `projects/climate-engine-pro/assets/noaa-urma/ancillary/elevation` | URMA cell selection, `ELEV_M` |
| CFSv2 anomalies | `projects/climate-engine-pro/assets/ce-cfsv2-anomaly/ens01` … `ens16` | CFS forecast |
| URMA climatology | `projects/climate-engine-pro/assets/mm-dd-climatologies/urma-climos` | CFS forecast, all variables except `pr` |
| PRISM 4 km climatology | `projects/climate-engine-pro/assets/mm-dd-climatologies/prism4km-climos` | CFS forecast `pr` |
| CFS-gridMET forecast | `projects/climate-engine/cfsv2/forecast/<variable>` (`pr`, `tmmx`, `tmmn`, `vpd`, `vs`, `srad`, `eto`, `sph`) | CFS-gridMET forecast |
| RTMA-gridMET monthly bias | `projects/bor-evap/assets/rtma_gridmet_bias/v1_1/monthly` | CFS-gridMET bias correction; gridMET grid for `select_gridmet_cells` |

## License

Apache 2.0
