"""RTMA-gridMET bias-corrected CFSv2 forecast (gridMET 4 km) for reservoirs.

Unlike extract_urma_cfs there is no anomaly or climatology: the forecast is
read ready-made from one image collection per variable
(config.CFS_GRIDMET_ROOT/<variable>, one image per forecast date, bands
ens01-ens48), and the RTMA-gridMET monthly bias of the forecast date's
month (config.CFS_GRIDMET_BIAS_ID, property 'month') is applied, as in the
earlier DLEM cfs_gridmet pipeline:

  tmax : tmmx + bias tmmx, K -> degC (- 273.15)
  tmin : tmmn + bias tmmn, K -> degC
  vs2m : vs x bias vs, 10 m -> 2 m (FAO-56 Eq. 47, as extract_urma)
  srad : srad x bias srad            (W/m2)
  eto  : eto x bias eto              (mm)
  sph  : sph x bias sph              (kg/kg)
  vpd  : vpd as stored, no bias      (kPa)
  pr   : pr as stored, no bias       (mm)

There is no etr, wind direction or pressure forecast, so those columns of
extract_urma_cfs are not returned.

Variables are matched by DATE (each image's system:time_start, UTC), as in
the earlier pipeline. The collections are not all updated at the same
time, so for a while they can cover different dates (on 2026-12-03 eto was
first a day ahead of the others, later vpd a day behind them); a date can
then have some variables and not others; the missing ones are empty (null)
and logged.

Values are the plain (unweighted) mean of the reservoir's gridMET cells
(select_gridmet_cells), reduced on the gridMET grid.

Only the newest forecast is stored in the collections, so start / end can
only select dates of that forecast.
"""

from __future__ import annotations

import datetime as dt
import logging
import math

import ee
import numpy as np
import polars as pl

from .config import (CFS_GRIDMET_BIAS_ID, CFS_GRIDMET_MEMBERS,
                     CFS_GRIDMET_ROOT, ID_PROP, RunConfig)
from .dates import select_range
from .ee_utils import (Progress, download_csv, get_info, init_ee, run_jobs,
                       solve_split)
from . import grids
from .extract import (_URMA, _fc, _normalize_input, _quota_gate,
                      _to_pandas)
from .geometry import (chunk_by_size, geojson_bytes, ids_as_str,
                       load_geometries, reproject, spatial_order,
                       to_geojson)

log = logging.getLogger('resdlem_force')

_WIND_2M = 4.87 / math.log(67.8 * 10 - 5.42)   # FAO-56 Eq. 47, zw = 10 m
# output column -> (source collection, bias band or None, how)
VARIABLES = {
    'pr': ('pr', None, 'none'),
    'tmax': ('tmmx', 'tmmx', 'add_k'),
    'tmin': ('tmmn', 'tmmn', 'add_k'),
    'vpd': ('vpd', None, 'none'),
    'vs2m': ('vs', 'vs', 'multiply_wind'),
    'srad': ('srad', 'srad', 'multiply'),
    'eto': ('eto', 'eto', 'multiply'),
    'sph': ('sph', 'sph', 'multiply'),
}
GRIDMET_FLOAT_COLS = list(VARIABLES)
GRIDMET_COLS_AFTER_ID = (['member', 'date'] + GRIDMET_FLOAT_COLS
                         + ['processed_date'])
# members stacked into one request (each as bands of one image, next to the
# days of the block). NOT benchmarked; 8 members x 5 days x 8 variables =
# 320 bands per request.
MEMBERS_PER_REQUEST = 8


# ---------------------------------------------------------------------------
# Earth Engine expressions
# ---------------------------------------------------------------------------
def corrected(var_img, bias, out):
    """Forecast image of one variable (bands = members) + the month's bias
    image -> the corrected variable `out` (same bands)."""
    _src, band, how = VARIABLES[out]
    if how == 'none':
        return var_img
    b = bias.select(band)
    if how == 'add_k':
        return var_img.add(b).subtract(273.15)
    if how == 'multiply_wind':
        return var_img.multiply(b).multiply(_WIND_2M)
    return var_img.multiply(b)


def _bias_image(lab):
    return ee.Image(ee.ImageCollection(CFS_GRIDMET_BIAS_ID)
                    .filter(ee.Filter.eq('month', int(lab[4:6]))).first())


def _forecast_image(src, lab):
    d = ee.Date(f'{lab[:4]}-{lab[4:6]}-{lab[6:8]}')
    return ee.Image(ee.ImageCollection(f'{CFS_GRIDMET_ROOT}/{src}')
                    .filterDate(d, d.advance(1, 'day')).first())


def _band(lab, out, member):
    return f'd{lab}_{out}_{member}'


# ---------------------------------------------------------------------------
# Planning (main process)
# ---------------------------------------------------------------------------
def _available_dates(cfg):
    """{output column: set of 'YYYYMMDD'} -- the forecast dates stored for
    each variable (UTC date of system:time_start). One request."""
    starts = get_info(ee.Dictionary({
        out: ee.ImageCollection(f'{CFS_GRIDMET_ROOT}/{src}')
        .aggregate_array('system:time_start')
        for out, (src, _b, _h) in VARIABLES.items()}), cfg)
    return {out: {dt.datetime.fromtimestamp(int(t) / 1000, dt.timezone.utc)
                  .strftime('%Y%m%d') for t in ts}
            for out, ts in starts.items()}


def _cell_geometries(data, *, id_col, cells_col, cells_crs, config):
    """Input table -> ({id: GeoJSON of the gridMET cells}, chunks, excluded)."""
    t, crs, _ = _normalize_input(data, id_col=id_col, urma_col=cells_col,
                                 prism_col=None, urma_crs=cells_crs,
                                 prism_crs=None)
    ids_as_str(t, id_col)
    has = ~t[_URMA].is_null().to_numpy()
    excluded = t.filter(~pl.Series(has))[id_col].to_list()
    if excluded:
        log.warning('%d reservoirs have no gridMET cell geometry and are '
                    'excluded: %s', len(excluded), excluded[:20])
    t = t.filter(pl.Series(has))
    if t.height == 0:
        raise ValueError('no reservoirs to extract (none have gridMET cell '
                         'geometry)')
    init_ee(config.project, config.base_url)
    cells = load_geometries(t, id_col, _URMA, crs, label='gridMET cell',
                            expect_valid=True)
    cells_ll = reproject(cells.geoms, cells.crs, 'EPSG:4326')
    geo = dict(zip(cells.ids, to_geojson(cells_ll)))
    run_ids = spatial_order(cells.ids, cells_ll)
    sizes = {i: (geojson_bytes(geo[i]),) for i in run_ids}
    chunks = chunk_by_size(run_ids, sizes, config.features_per_request,
                           config.max_request_bytes)
    log.info('gridMET cells: %d reservoirs, %d chunks', len(geo),
             len(chunks))
    return geo, chunks, sorted(excluded)


def _prepare(data, *, id_col, cells_col, cells_crs, start, end, members,
             config):
    geo, chunks, excluded = _cell_geometries(
        data, id_col=id_col, cells_col=cells_col, cells_crs=cells_crs,
        config=config)
    avail = _available_dates(config)
    every = sorted(set().union(*avail.values()))
    if not every:
        raise RuntimeError(f'no forecast images in {CFS_GRIDMET_ROOT}')
    labels = select_range(every, start, end)
    if not labels:
        raise ValueError(f'no forecast date within start={start} .. '
                         f'end={end}; stored forecast dates: '
                         f'{every[0]}..{every[-1]}')
    present = {lab: [o for o in VARIABLES if lab in avail[o]]
               for lab in labels}
    for out in VARIABLES:
        gone = [lab for lab in labels if lab not in avail[out]]
        if gone:
            log.warning('%s: no forecast image for %d of the %d dates (%s); '
                        'empty on those dates', out, len(gone), len(labels),
                        gone[:5])
    groups = [list(members[k:k + MEMBERS_PER_REQUEST])
              for k in range(0, len(members), MEMBERS_PER_REQUEST)]
    blocks = [labels[k:k + config.days_per_request]
              for k in range(0, len(labels), config.days_per_request)]
    jobs = []
    for grp in groups:
        for block in blocks:
            for k, chunk in enumerate(chunks):
                jobs.append({'members': grp, 'labels': block,
                             'present': {lab: present[lab] for lab in block},
                             'k': k, 'cells': [(i, geo[i]) for i in chunk],
                             'cfg': config})
    log.info('cfs_gridmet forecast: %s..%s (%d dates), %d members, %d '
             'chunks -> %d jobs, %d reservoirs', labels[0], labels[-1],
             len(labels), len(members), len(chunks), len(jobs), len(geo))
    return jobs, excluded


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------
def _long_frame(df: pl.DataFrame, job) -> pl.DataFrame:
    """Wide download (one column per date x variable x member) -> one row
    per reservoir x member x date; variables missing on a date are null."""
    parts = []
    for lab in job['labels']:
        for m in job['members']:
            cols = []
            for out in VARIABLES:
                src = _band(lab, out, m)
                if out in job['present'][lab]:
                    if src not in df.columns:
                        raise KeyError(f'forecast download missing column '
                                       f'{src}')
                    cols.append(pl.col(src).cast(pl.Float64, strict=False)
                                .alias(out))
                else:
                    cols.append(pl.lit(None, pl.Float64).alias(out))
            parts.append(df.select([pl.col(ID_PROP), pl.lit(m).alias('member'),
                                    pl.lit(lab).alias('date')] + cols))
    return pl.concat(parts)


def _gridmet_chunk(job, ids):
    cfg, members = job['cfg'], job['members']
    geo = dict(job['cells'])
    imgs, bands = [], []
    for lab in job['labels']:
        if not job['present'][lab]:
            continue
        bias = _bias_image(lab)
        for out in job['present'][lab]:
            src = VARIABLES[out][0]
            names = [_band(lab, out, m) for m in members]
            imgs.append(corrected(_forecast_image(src, lab).select(members),
                                  bias, out).rename(names))
            bands += names
    if not bands:
        return pl.DataFrame()
    reducer = ee.Reducer.mean().unweighted()
    if len(bands) == 1:
        reducer = reducer.setOutputs(bands)
    rr = ee.Image.cat(imgs).reduceRegions(
        collection=_fc([(i, geo[i]) for i in ids]), reducer=reducer,
        crs=grids.ee_projection('gridmet'), tileScale=cfg.tile_scale)
    return _long_frame(download_csv(rr, [ID_PROP] + bands, cfg), job)


def _gridmet_job(job):
    """One (member group, block of dates, chunk) -> (status, name, k,
    payload, 0, bad), like the other extractions. Never raises."""
    labels, k, grp = job['labels'], job['k'], job['members']
    name = f"{grp[0]}-{grp[-1]} {labels[0]}-{labels[-1]}"
    try:
        results, bad = solve_split(lambda ids: [_gridmet_chunk(job, ids)],
                                   [i for i, _ in job['cells']])
        if not results:
            return ('fail', name, k, bad[0][1] if bad else 'no result',
                    None, bad)
        return ('ok', name, k, pl.concat(results), 0, bad)
    except Exception as e:
        return ('fail', name, k, f'{type(e).__name__}: {e}', None, [])


# ---------------------------------------------------------------------------
# Public function
# ---------------------------------------------------------------------------
def _finalize(df: pl.DataFrame, id_col: str) -> pl.DataFrame:
    df = df.rename({ID_PROP: id_col}).with_columns(
        [pl.col(c).cast(pl.Float64, strict=False) for c in GRIDMET_FLOAT_COLS]
        + [pl.lit(dt.date.today().isoformat(), pl.Utf8)
           .alias('processed_date')])
    return df.select([id_col] + GRIDMET_COLS_AFTER_ID)


# ---------------------------------------------------------------------------
# Local engine (default since 1.3.0): getRegion at the pixel centres
# ---------------------------------------------------------------------------
def _gm_collection(job):
    """Worker: one corrected image per date, bands '<out>_<member>' (a
    variable without an image on a date -> masked)."""
    imgs = []
    names_of = {out: [f'{out}_{m}' for m in job['members']]
                for out in VARIABLES}
    for lab in job['labels']:
        bias = _bias_image(lab)
        parts = []
        for out, (src, _b, _h) in VARIABLES.items():
            if out in job['present'][lab]:
                parts.append(corrected(_forecast_image(src, lab)
                                       .select(job['members']), bias, out)
                             .rename(names_of[out]).toDouble())
            else:
                from .urma_cfs_local import placeholder
                parts.append(placeholder(names_of[out]))
        d = dt.date(int(lab[:4]), int(lab[4:6]), int(lab[6:8]))
        imgs.append(ee.Image.cat(parts).set(
            'system:time_start', int(dt.datetime(
                d.year, d.month, d.day,
                tzinfo=dt.timezone.utc).timestamp() * 1000)))
    return ee.ImageCollection(imgs), grids.ee_projection('gridmet')


def _extract_local(data, *, id_col, config, start, end, members, cells_col,
                   cells_crs):
    from . import urma_cfs_local as lc
    t, crs, _ = _normalize_input(data, id_col=id_col, urma_col=cells_col,
                                 prism_col=None, urma_crs=cells_crs,
                                 prism_crs=None)
    ids_as_str(t, id_col)
    has = ~t[_URMA].is_null().to_numpy()
    excluded = t.filter(~pl.Series(has))[id_col].to_list()
    if excluded:
        log.warning('%d reservoirs have no gridMET cell geometry and are '
                    'excluded: %s', len(excluded), excluded[:20])
    t = t.filter(pl.Series(has))
    if t.height == 0:
        raise ValueError('no reservoirs to extract (none have gridMET cell '
                         'geometry)')
    init_ee(config.project, config.base_url)
    avail = _available_dates(config)
    every = sorted(set().union(*avail.values()))
    if not every:
        raise RuntimeError(f'no forecast images in {CFS_GRIDMET_ROOT}')
    labels = select_range(every, start, end)
    if not labels:
        raise ValueError(f'no forecast date within start={start} .. '
                         f'end={end}; stored forecast dates: '
                         f'{every[0]}..{every[-1]}')
    present = {lab: [o for o in VARIABLES if lab in avail[o]]
               for lab in labels}
    for out in VARIABLES:
        gone = [lab for lab in labels if lab not in avail[out]]
        if gone:
            log.warning('%s: no forecast image for %d of the %d dates (%s); '
                        'empty on those dates', out, len(gone), len(labels),
                        gone[:5])
    _quota_gate([{'cells': list(range(t.height)), 'labels': labels,
                  'members': members}], config,
                rate=config.eecu_s_per_reservoir_member_day_cfs_gridmet,
                unit='reservoir-member-days')

    pg = lc.PixelGrid(grids.grid_from_ee('gridmet', config))
    ids = t.get_column(id_col).cast(pl.Utf8).to_list()
    gs = load_geometries(t, id_col, _URMA, crs, label='gridMET cell',
                         expect_valid=True)
    keys, res_idx, pix_idx = lc._pixel_map(gs, pg.g.crs, pg)
    log.info('cfs_gridmet forecast (local engine): %s..%s (%d dates), %d '
             'members, %d reservoirs, %d gridMET pixels', labels[0],
             labels[-1], len(labels), len(members), len(ids), len(keys))
    # members in groups of MEMBERS_PER_REQUEST (8 x 8 variables = 64 bands
    # per image): all 48 in one request ran out of Earth Engine memory
    # ("User memory limit exceeded", 384 bands x 7 days, 2026-12-03)
    groups = [list(members[k:k + MEMBERS_PER_REQUEST])
              for k in range(0, len(members), MEMBERS_PER_REQUEST)]
    jobs = []
    for gi, grp in enumerate(groups):
        gb = [f'{out}_{m}' for out in VARIABLES for m in grp]
        jobs += [dict(j, group=gi) for j in lc._jobs(
            'gridmet', pg, keys, len(labels), len(gb), config,
            labels=labels, members=grp, present=present,
            builder=_gm_collection)]
    for i, j in enumerate(jobs):
        j['id'] = i
    rows = {gi: [] for gi in range(len(groups))}
    failed, infos = [], []
    prog = Progress(len(jobs), 'cfs_gridmet pulls')
    for status, jid, payload, info in run_jobs(lc._pull_job, jobs, config):
        prog.tick()
        infos.append(info)
        if status == 'ok':
            rows[jobs[jid]['group']].append(payload)
        else:
            failed.append(payload)
    lc.log_pulls(infos, 'cfs_gridmet')
    if failed:
        raise RuntimeError(f'{len(failed)} of {len(jobs)} getRegion pulls '
                           f'failed; first: {failed[0]}')
    times = [lc._millis(lc._lab_date(lab)) for lab in labels]
    bands, parts = [], []
    for gi, grp in enumerate(groups):
        gb = [f'{out}_{m}' for out in VARIABLES for m in grp]
        parts.append(lc._rows_to_array(rows[gi], pg, keys, times, gb))
        bands += gb
    arr = np.concatenate(parts, axis=2)                    # [px, day, band]
    n_res = len(ids)
    red = {b: lc._reduce(arr[:, :, j], res_idx, pix_idx, n_res)
           for j, b in enumerate(bands)}
    frames = []
    for m in members:
        for di, lab in enumerate(labels):
            frames.append(pl.DataFrame({
                ID_PROP: ids, 'member': [m] * n_res, 'date': [lab] * n_res,
                **{out: red[f'{out}_{m}'][:, di] for out in VARIABLES}}))
    out = _finalize(pl.concat(frames), id_col)
    return _to_pandas(out.sort([id_col, 'member', 'date']))


def extract_cfs_gridmet(data, *, id_col: str, config: RunConfig,
                        start=None, end=None, members=CFS_GRIDMET_MEMBERS,
                        gridmet_cells_col: str = 'gridmet_cells',
                        gridmet_crs=None, allow_partial: bool = False,
                        engine: str = 'local'):
    """RTMA-gridMET bias-corrected CFSv2 forecast (gridMET 4 km) for each
    reservoir, as a pandas DataFrame: one row per reservoir x member x
    forecast date, sorted by id, member, date. Columns: id, member
    ('ens01'-'ens48'), date ('YYYYMMDD'), tmin, tmax (degC), sph (kg/kg),
    ws2m (m/s at 2 m), srad (W/m2), vpd (kPa), eto (mm), pr (mm),
    processed_date. See the module notes for the bias correction.

    data               : one row per reservoir: id_col and the gridMET
                         cells (select_gridmet_cells) in gridmet_cells_col
                         -- a geopandas GeoDataFrame (GeoSeries column, or
                         a WKB / WKT column with gridmet_crs) or a polars
                         DataFrame (WKB / WKT, gridmet_crs required).
    start, end         : forecast dates to return, both INCLUSIVE
                         ('YYYY-MM-DD' / 'YYYYMMDD' / datetime.date). None
                         (default) = from the first / to the last stored
                         date. Only the newest forecast is stored.
    members            : members to extract (default all 48, ens01-ens48).
    allow_partial      : as in extract_urma (engine='ee' only).
    engine             : 'local' (default): read the corrected forecast at
                         the centre of every gridMET pixel of the cells with
                         getRegion and average here (same values, about half
                         the EECU, measured 2026-12-03). 'ee': reduceRegions
                         over the cells in Earth Engine (1.2.0).

    A date on which some variables have no image returns those variables
    empty (logged). The quota check (config.check_quota) counts reservoir x
    member x date at config.eecu_s_per_reservoir_member_day_cfs_gridmet
    EECU-s each (not measured yet; see RunConfig).
    """
    from .outputs import finish
    return finish(_extract_cfs_gridmet(
        data, id_col=id_col, config=config, start=start, end=end,
        members=members, gridmet_cells_col=gridmet_cells_col,
        gridmet_crs=gridmet_crs, allow_partial=allow_partial,
        engine=engine), id_col)


def _extract_cfs_gridmet(data, *, id_col, config, start, end, members,
                         gridmet_cells_col, gridmet_crs, allow_partial,
                         engine):
    """extract_cfs_gridmet with the internal column names."""

    members = list(dict.fromkeys(members))
    unknown = [m for m in members if m not in CFS_GRIDMET_MEMBERS]
    if unknown or not members:
        raise ValueError(f'members must be from ens01-ens48, got '
                         f'{unknown or members}')
    if engine == 'local':
        return _extract_local(data, id_col=id_col, config=config,
                              start=start, end=end, members=members,
                              cells_col=gridmet_cells_col,
                              cells_crs=gridmet_crs)
    if engine != 'ee':
        raise ValueError(f"engine must be 'local' or 'ee', got {engine!r}")
    jobs, _excluded = _prepare(data, id_col=id_col,
                               cells_col=gridmet_cells_col,
                               cells_crs=gridmet_crs, start=start, end=end,
                               members=members, config=config)
    _quota_gate(jobs, config,
                rate=config.eecu_s_per_reservoir_member_day_cfs_gridmet,
                unit='reservoir-member-days')
    frames, failed_jobs, failed = [], [], []
    prog = Progress(len(jobs), 'cfs_gridmet forecast')
    for status, name, k, payload, _, bad in run_jobs(_gridmet_job, jobs,
                                                       config):
        prog.tick()
        if status == 'ok':
            if payload.height:
                frames.append(payload)
        else:
            log.error('job %s chunk %d failed: %s', name, k, payload)
            failed_jobs.append(f'{name} chunk {k}: {payload}')
        if bad and status == 'ok':
            log.error('%s chunk %d: %d reservoirs failed even alone, e.g. '
                      '%s: %s', name, k, len(bad), bad[0][0], bad[0][1])
        failed += [f'{name} chunk {k} {i}: {msg}' for i, msg in bad]
    if (failed_jobs or failed) and not allow_partial:
        first = (failed_jobs or failed)[0]
        raise RuntimeError(f'{len(failed_jobs)} of {len(jobs)} jobs failed, '
                           f'{len(failed)} reservoir failures; first: {first}')
    if not frames:
        raise RuntimeError('no jobs succeeded')
    out = _finalize(pl.concat(frames), id_col)
    return _to_pandas(out.sort([id_col, 'member', 'date']))
