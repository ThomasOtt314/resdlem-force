"""Local engine of extract_urma (engine='local', the default since 1.4.0).

The stored values are read with getRegion at the centre of every pixel of
the reservoirs' cells, and the rest is done here with the package's
formulas (met.prep_image):

  met : URMA daily TMAX TMIN PRES WIND SRAD_TCDC SPFH ETo ETr WDIR (+ PCP for
        the precip fallback) at every URMA pixel of the URMA cells;
        vs2m = WIND x 4.87 / ln(67.8 x 10 - 5.42), ea from SPFH and PRES,
        vpd = max((es(TMAX) + es(TMIN)) / 2 - ea, 0); mean over the
        reservoir's pixels (th = WDIR: median), NaN skipped.
  pr  : per reservoir and day, the first source with a value, exactly as
        the Earth Engine engine:
          prism800 : PRISM 800 m ppt, mean over the PRISM 800 m cells' pixels
          prism4k  : PRISM 4 km ppt of the 4 km pixel each of those 800 m
                     pixels falls in (as Earth Engine resamples 4 km to the
                     800 m grid), mean -- read only for the reservoir-days
                     still missing
          urma     : URMA PCP, mean over the URMA cells' pixels
        All images matched by date label (system:index), never by time.
  urma_status : each URMA image's 'status' property ('unknown' if none).

Dates are processed in blocks of BLOCK_DAYS (memory). Nothing is written to
disk.

Measured 2026-12-03 (2 chunks of 1000 reservoirs, their real cells):
identical values to the Earth Engine engine (except th of reservoirs with
more than ~100 URMA pixels: exact median here, Earth Engine's is
approximate); 30 days: 37 % less EECU and about half the time; 1 day:
22 % more EECU (0.15 vs 0.13 EECU-h for 44,000 reservoirs), same time.
"""

from __future__ import annotations

import logging
import math

import ee
import numpy as np
import polars as pl

from . import grids
from .config import ID_PROP, PRISM_4K_ID, PRISM_800_ID, URMA_ID, RunConfig
from .ee_utils import Progress, get_info, init_ee, run_jobs
from .geometry import ids_as_str, load_geometries
from .urma_cfs_local import (MAX_VALUES, PixelGrid, _pixel_map, _pull_job,
                             _reduce, log_pulls)

log = logging.getLogger('resdlem_force')

RAW = ['TMAX', 'TMIN', 'PRES', 'WIND', 'SRAD_TCDC', 'SPFH', 'ETo', 'ETr',
       'WDIR']
MET_OUT = ['tmax', 'tmin', 'vpd', 'vs2m', 'srad', 'etr', 'eto', 'th', 'sph',
           'pres']
BLOCK_DAYS = 31                 # dates per block of local work (memory)
_WIND_2M = 4.87 / math.log(67.8 * 10 - 5.42)    # FAO-56 Eq. 47, zw = 10 m


# ---------------------------------------------------------------------------
# Pulls (workers)
# ---------------------------------------------------------------------------
def _collection(job):
    """Worker: the job's collection (images of the job's dates, every band
    cast to double so the collection is homogeneous) and projection."""
    kind, labels = job['kind'], job['labels']
    coll_id, bands, src = {
        'urma': (URMA_ID, RAW + (['PCP'] if job.get('pcp') else []), 'urma'),
        'prism800': (PRISM_800_ID, ['ppt'], 'prism800'),
        'prism4k': (PRISM_4K_ID, ['ppt'], 'prism4k'),
    }[kind]
    coll = ee.ImageCollection(coll_id).filter(
        ee.Filter.inList('system:index', labels)).map(
            lambda im: im.select(bands).toDouble())
    return coll, grids.ee_projection(src)


def _jobs(kind, pg, keys, labels, n_bands, cfg, **extra):
    """Batches of pixel centres in Z-order, at most MAX_VALUES values each."""
    from .geometry import _morton
    if not len(keys):
        return []
    lon, lat = pg.centres_ll(keys)
    col, row = pg.split(keys)
    col = col - int(col.min())
    row = row - int(row.min())
    order = sorted(range(len(keys)),
                   key=lambda i: _morton(int(col[i]), int(row[i]), bits=20))
    pts = [(float(lon[i]), float(lat[i])) for i in order]
    size = max(1, MAX_VALUES // (len(labels) * (n_bands + 4)))
    return [{'kind': kind, 'labels': list(labels), 'pts': pts[k:k + size],
             'cfg': cfg, 'builder': _collection, **extra}
            for k in range(0, len(pts), size)]


def _to_array(rows_list, pg, keys, labels, bands):
    """getRegion rows -> [len(keys), len(labels), len(bands)], images
    matched by their id (= system:index = date label)."""
    import pandas as pd
    out = np.full((len(keys), len(labels), len(bands)), np.nan)
    kpos = pd.Index(np.asarray(keys, dtype=np.int64))
    lpos = pd.Index(list(labels))
    wanted = set(int(k) for k in keys)
    for rows in rows_list:
        if len(rows) < 2:
            continue
        head = rows[0]
        data = np.array(rows[1:], dtype=object)
        ix = {h: j for j, h in enumerate(head)}
        kk = pg.keys_of_rows(data[:, ix['longitude']].astype(float),
                             data[:, ix['latitude']].astype(float), wanted)
        pi = kpos.get_indexer(kk)
        ti = lpos.get_indexer([str(v) for v in data[:, ix['id']]])
        ok = (pi >= 0) & (ti >= 0)
        vals = data[:, [ix[b] for b in bands]]
        vals = np.where(vals == None, np.nan, vals).astype(float)  # noqa: E711
        out[pi[ok], ti[ok], :] = vals[ok]
    return out


def _run(jobs, config, what):
    """Run getRegion jobs -> {kind: [rows, ...]}; raises if any failed."""
    for i, j in enumerate(jobs):
        j['id'] = i
    rows, failed, infos = {}, [], []
    prog = Progress(len(jobs), what)
    for status, jid, payload, info in run_jobs(_pull_job, jobs, config):
        prog.tick()
        infos.append(info)
        if status == 'ok':
            rows.setdefault(jobs[jid]['kind'], []).append(payload)
        else:
            failed.append(payload)
    log_pulls(infos, what)
    if failed:
        raise RuntimeError(f'{len(failed)} of {len(jobs)} getRegion pulls '
                           f'failed; first: {failed[0]}')
    return rows


# ---------------------------------------------------------------------------
# Local formulas (met.prep_image)
# ---------------------------------------------------------------------------
def _es(t):
    return 0.6108 * np.exp(17.27 * t / (t + 237.3))


def derived_met(U):
    """U: [..., RAW bands] -> dict of the MET_OUT arrays per pixel."""
    b = {name: U[..., i] for i, name in enumerate(RAW)}
    ea = b['SPFH'] * (b['PRES'] / 1000) / (0.622 + 0.378 * b['SPFH'])
    with np.errstate(invalid='ignore'):
        vpd = np.maximum((_es(b['TMAX']) + _es(b['TMIN'])) * 0.5 - ea, 0)
    vpd = np.where(np.isnan(ea) | np.isnan(b['TMAX']) | np.isnan(b['TMIN']),
                   np.nan, vpd)
    return {'tmax': b['TMAX'], 'tmin': b['TMIN'], 'vpd': vpd,
            'vs2m': b['WIND'] * _WIND_2M, 'srad': b['SRAD_TCDC'],
            'etr': b['ETr'], 'eto': b['ETo'], 'th': b['WDIR'],
            'sph': b['SPFH'], 'pres': b['PRES']}


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------
def _availability(labels, precip, cfg):
    """Which dates each source has, and the URMA status of each date. One
    request."""
    urma = ee.ImageCollection(URMA_ID).filter(
        ee.Filter.inList('system:index', labels)).map(
            lambda im: im.set('_st', ee.Algorithms.If(
                im.get('status'), im.get('status'), 'unknown')))
    d = {'urma': urma.aggregate_array('system:index'),
         'urma_status': urma.aggregate_array('_st')}
    if precip:
        for name, cid in (('prism800', PRISM_800_ID), ('prism4k', PRISM_4K_ID)):
            d[name] = ee.ImageCollection(cid).filter(ee.Filter.inList(
                'system:index', labels)).aggregate_array('system:index')
    info = get_info(ee.Dictionary(d), cfg)
    status = dict(zip(info['urma'], info['urma_status']))
    return {k: set(v) for k, v in info.items() if k != 'urma_status'}, status


def run_local(t, id_col, ucrs, pcrs, *, labels, precip, config: RunConfig,
              allow_partial=False):
    """t: polars [id, _urma_cells, (_prism_cells)] (reservoirs without URMA
    cells removed). Returns (polars frame [ID_PROP, date, MET_OUT..., (pr,
    pr_source), urma_status], dates without a URMA image)."""
    from .extract import _PRISM, _URMA
    init_ee(config.project, config.base_url)
    ids = ids_as_str(t, id_col)
    n_res = len(ids)
    pg_u = PixelGrid(grids.grid_from_ee('urma', config))
    gs_u = load_geometries(t, id_col, _URMA, ucrs, label='URMA cell',
                           expect_valid=True)
    u_keys, u_res, u_pix = _pixel_map(gs_u, pg_u.g.crs, pg_u)
    if precip:
        pg_p = PixelGrid(grids.grid_from_ee('prism800', config))
        pg_4 = PixelGrid(grids.grid_from_ee('prism4k', config))
        gs_p = load_geometries(t, id_col, _PRISM, pcrs, label='PRISM cell',
                               expect_valid=True)
        p_keys, p_res, p_pix = _pixel_map(gs_p, pg_p.g.crs, pg_p)
        p_lon, p_lat = pg_p.centres_ll(p_keys)
        p_4k = pg_4.keys_ll(p_lon, p_lat)              # 4 km px of each 800 m
    log.info('extract (local engine): %d reservoirs, %d URMA pixels%s, %d '
             'dates', n_res, len(u_keys),
             f', {len(p_keys)} PRISM 800 m pixels' if precip else '',
             len(labels))

    have, status = _availability(labels, precip, config)
    missing = [lab for lab in labels if lab not in have['urma']]
    if missing:
        log.warning('no URMA image for %d dates: %s', len(missing),
                    missing[:20])
        if not allow_partial:
            raise RuntimeError(f'no URMA image for {len(missing)} dates, '
                               f'first: {missing[0]} (allow_partial=True '
                               'returns the other dates)')
    days = [lab for lab in labels if lab in have['urma']]
    frames, n_no_pr = [], 0
    for b0 in range(0, len(days), BLOCK_DAYS):
        block = days[b0:b0 + BLOCK_DAYS]
        nb = len(block)
        # --- phase 1: URMA (+ PCP) and PRISM 800 m ------------------------------
        jobs = _jobs('urma', pg_u, u_keys, block,
                     len(RAW) + (1 if precip else 0), config, pcp=precip)
        p8_days = [d for d in block if precip and d in have['prism800']]
        if precip and p8_days:
            jobs += _jobs('prism800', pg_p, p_keys, p8_days, 1, config)
        rows = _run(jobs, config, f'extract {block[0]}-{block[-1]}')
        u_bands = RAW + (['PCP'] if precip else [])
        U = _to_array(rows.get('urma', []), pg_u, u_keys, block, u_bands)
        met = derived_met(U[:, :, :len(RAW)])
        cols = {k: _reduce(v, u_res, u_pix, n_res, median=(k == 'th'))
                for k, v in met.items()}
        if precip:
            pr = np.full((n_res, nb), np.nan)
            src = np.full((n_res, nb), None, dtype=object)
            if p8_days:
                P8 = _to_array(rows.get('prism800', []), pg_p, p_keys,
                               p8_days, ['ppt'])[:, :, 0]
                r8 = _reduce(P8, p_res, p_pix, n_res)
                di = [block.index(d) for d in p8_days]
                pr[:, di] = r8
                src[:, di] = np.where(np.isnan(r8), None, 'prism800')
            # --- phase 2: PRISM 4 km where still missing -------------------------
            need = np.isnan(pr)
            d4 = [d for j, d in enumerate(block)
                  if d in have['prism4k'] and need[:, j].any()]
            if d4:
                res_need = np.flatnonzero(need[:, [block.index(d)
                                                   for d in d4]].any(axis=1))
                use = np.isin(p_res, res_need)
                k4 = np.unique(p_4k[p_pix[use]])
                rows4 = _run(_jobs('prism4k', pg_4, k4, d4, 1, config),
                             config, f'extract {block[0]}-{block[-1]} 4 km')
                A4 = _to_array(rows4.get('prism4k', []), pg_4, k4, d4,
                               ['ppt'])[:, :, 0]
                pos4 = {int(k): i for i, k in enumerate(k4)}
                # value of each 800 m pixel = its 4 km pixel's value
                P4 = np.full((len(p_keys), len(d4)), np.nan)
                for pi in np.unique(p_pix[use]):
                    P4[pi] = A4[pos4[int(p_4k[pi])]]
                r4 = _reduce(P4, p_res, p_pix, n_res)
                for j, d in enumerate(d4):
                    c = block.index(d)
                    fill = need[:, c] & ~np.isnan(r4[:, j])
                    pr[fill, c] = r4[fill, j]
                    src[fill, c] = 'prism4k'
            # --- phase 3: URMA PCP -----------------------------------------------
            pcp = _reduce(U[:, :, len(RAW)], u_res, u_pix, n_res)
            fill = np.isnan(pr) & ~np.isnan(pcp)
            pr[fill] = pcp[fill]
            src[fill] = 'urma'
            n_no_pr += int(np.isnan(pr).sum())
            cols['pr'] = pr
        for j, lab in enumerate(block):
            data = {ID_PROP: ids, 'date': [lab] * n_res,
                    **{k: cols[k][:, j] for k in MET_OUT}}
            if precip:
                data['pr'] = cols['pr'][:, j]
                data['pr_source'] = list(src[:, j])
            data['urma_status'] = [status.get(lab, 'unknown')] * n_res
            frames.append(pl.DataFrame(data, schema_overrides={
                'pr_source': pl.Utf8} if precip else None))
    if n_no_pr:
        log.warning('%d reservoir-days got no precip from any source',
                    n_no_pr)
    if not frames:
        raise RuntimeError('no date with a URMA image')
    return pl.concat(frames), missing
