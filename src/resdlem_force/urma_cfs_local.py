"""Local engine of extract_urma_cfs (default since 1.3.0).

Instead of computing the bias-corrected forecast in Earth Engine, the
STORED components are read with getRegion and the correction is done here,
with the same formulas as urma_cfs.corrected_met / b42_image:

  1. URMA climatology (TMAX TMIN EA PRES WIND SRAD_TCDC ETo ETr WDIR) of the
     forecast days' month-days, at the centre of every URMA pixel of every
     reservoir's URMA cells;
  2. PRISM 4 km climatology ppt of the run's 42 month-days, at the 4 km
     pixel each PRISM 800 m pixel of the reservoirs' PRISM cells falls in
     (B42 = their sum, NaN days skipped like ImageCollection.sum);
  3. the CFS anomalies (TMAX TMIN EA PRES WIND DSWRF ETO ETR DRI PRATE_G) of
     every member and day at the 0.94 deg CFS cells the URMA / PRISM pixel
     centres fall in -- each cell once, all members in one collection.

Each pixel is corrected, then averaged over the reservoir's pixels
(unweighted mean, NaN skipped; th: median), exactly as the Earth Engine
engine reduces corrected_met over the cells. Pixel -> cell lookups use the
package's verified grid definitions (resdlem_force.grids). Nothing is
written to disk; everything is held in memory for the run.

Checked 2026-12-03 against engine='ee' (2000 reservoirs with their real
cells, 16 members, 7 days): identical values (max difference 2e-6, float
rounding) except th of the 3 reservoirs with more than 100 URMA pixels (up
to 1.1 deg): th here is the EXACT median of the pixels, while Earth
Engine's median reducer is exact only for small inputs and derived from a
histogram above that (probe_ee_median.py: exact up to 100 values, off from
144). 23 s vs 188 s; ~33x less EECU (benchmark, 3 chunks of 1000).
"""

from __future__ import annotations

import datetime as dt
import logging
import math

import ee
import numpy as np
import polars as pl
import pyproj
import shapely

from . import grids
from .config import (CFS_ANOM_ROOT, PRISM_CLIMO_ID, URMA_CLIMO_ID,
                     RunConfig)
from .ee_utils import Progress, get_info, init_ee, run_jobs
from .geometry import ids_as_str, load_geometries, reproject

log = logging.getLogger('resdlem_force')

CLIMO_BANDS = ['TMAX', 'TMIN', 'EA', 'PRES', 'WIND', 'SRAD_TCDC', 'ETo',
               'ETr', 'WDIR']
ANOM_BANDS = ['TMAX', 'TMIN', 'EA', 'PRES', 'WIND', 'DSWRF', 'ETO', 'ETR',
              'DRI', 'PRATE_G']
MET = ['tmax', 'tmin', 'vpd', 'vs2m', 'srad', 'etr', 'eto', 'th', 'sph',
       'pres']
_WIND_2M = 4.87 / math.log(67.8 * 10 - 5.42)    # FAO-56 Eq. 47, zw = 10 m
# Values (points x images x (bands + 4)) per getRegion request. Earth
# Engine refused some CFS-gridMET requests of ~1,000,000 values (384 bands
# x 7 days x 368 points, split 8 times, 67 s; 2026-12-03), so requests are
# kept at half that; a request that is still too large is split in half.
MAX_VALUES = 500_000
_CLIMO_YEAR = 2000          # leap year: stamps month-day images (02-29)
# Placeholder for a band with no image (a member without that day, a
# variable without an image on a date). A masked constant cannot be used:
# getRegion needs every image of a collection to have the same band types
# and a fully masked constant has type 'MaskOnly' ("Expected a homogeneous
# image collection", seen 2026-12-03). Read back as NaN.
NODATA = -9999.0


def placeholder(names):
    """A double image with bands `names`, every pixel NODATA. Real bands
    next to it are cast to double too (exact for the float32 assets), so all
    images of a collection have the same band types."""
    return ee.Image.constant([NODATA] * len(names)).toDouble().rename(names)


# ---------------------------------------------------------------------------
# Grids and pixels (main process)
# ---------------------------------------------------------------------------
class PixelGrid:
    """A package grid (grids.grid_from_ee) with lon/lat <-> pixel lookups."""

    def __init__(self, grid):
        self.g = grid
        self.to_grid = pyproj.Transformer.from_crs('EPSG:4326', grid.crs,
                                                   always_xy=True)
        self.to_ll = pyproj.Transformer.from_crs(grid.crs, 'EPSG:4326',
                                                 always_xy=True)

    def colrow_xy(self, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        return (np.floor((x - self.g.c) / self.g.a),
                np.floor((y - self.g.f) / self.g.e))

    def keys_ll(self, lon, lat):
        """lon/lat -> int64 pixel keys of the pixels they fall in."""
        x, y = self.to_grid.transform(np.asarray(lon, float),
                                      np.asarray(lat, float))
        return self.key(*self.colrow_xy(x, y))

    # pixel (col, row) <-> one int64 key; |col|, |row| < 2**20 on every grid
    _OFF, _M = 1 << 20, 1 << 22

    @classmethod
    def key(cls, col, row):
        col, row = np.asarray(col, float), np.asarray(row, float)
        ok = np.isfinite(col) & np.isfinite(row)
        out = np.full(col.shape, -1, dtype=np.int64)
        out[ok] = (col[ok].astype(np.int64) + cls._OFF) * cls._M \
            + row[ok].astype(np.int64) + cls._OFF
        return out

    @classmethod
    def split(cls, keys):
        keys = np.asarray(keys, dtype=np.int64)
        return keys // cls._M - cls._OFF, keys % cls._M - cls._OFF

    def centres_xy(self, keys):
        col, row = self.split(keys)
        return (self.g.c + (col + 0.5) * self.g.a,
                self.g.f + (row + 0.5) * self.g.e)

    def centres_ll(self, keys):
        return self.to_ll.transform(*self.centres_xy(keys))

    def pixels_in(self, geom):
        """Keys of the pixels whose centre is inside geom (grid CRS)."""
        x0, y0, x1, y1 = geom.bounds
        c0, c1 = sorted([math.floor((x0 - self.g.c) / self.g.a),
                         math.floor((x1 - self.g.c) / self.g.a)])
        r0, r1 = sorted([math.floor((y0 - self.g.f) / self.g.e),
                         math.floor((y1 - self.g.f) / self.g.e)])
        cols = np.arange(c0, c1 + 1)
        rows = np.arange(r0, r1 + 1)
        cc, rr = np.meshgrid(cols, rows)
        cc, rr = cc.ravel(), rr.ravel()
        x = self.g.c + (cc + 0.5) * self.g.a
        y = self.g.f + (rr + 0.5) * self.g.e
        inside = shapely.contains_xy(geom, x, y)
        return self.key(cc[inside], rr[inside])

    def keys_of_rows(self, xs, ys, wanted: set):
        """getRegion coordinates -> keys. They are read both as lon/lat and
        as grid coordinates; the reading that matches more wanted keys is
        used (getRegion's coordinate convention is not relied on)."""
        as_ll = self.keys_ll(xs, ys)
        as_grid = self.key(*self.colrow_xy(xs, ys))
        hl = int(np.isin(as_ll, list(wanted)).sum())
        hg = int(np.isin(as_grid, list(wanted)).sum())
        return as_ll if hl >= hg else as_grid


def _pixel_map(gs, grid_crs, pg):
    """GeometrySet -> (unique pixel keys, map arrays res_idx, pix_idx)."""
    geoms = reproject(gs.geoms, gs.crs, grid_crs)
    res_idx, keys = [], []
    for i, g in enumerate(geoms):
        k = pg.pixels_in(g)                 # none -> the reservoir stays NaN,
        keys.append(k)                      # as in Earth Engine
        res_idx.append(np.full(len(k), i))
    keys_all = np.concatenate(keys).astype(np.int64)
    empty = [gs.ids[i] for i, k in enumerate(keys) if not len(k)]
    if empty:
        log.warning('%d reservoirs have no pixel centre inside their cells '
                    '(values empty): %s', len(empty), empty[:10])
    uniq, pix_idx = np.unique(keys_all, return_inverse=True)
    return uniq, np.concatenate(res_idx).astype(int), pix_idx


# ---------------------------------------------------------------------------
# getRegion pulls (workers)
# ---------------------------------------------------------------------------
def _millis(d: dt.date) -> int:
    return int(dt.datetime(d.year, d.month, d.day,
                           tzinfo=dt.timezone.utc).timestamp() * 1000)


def _lab_date(lab):
    return dt.date(int(lab[:4]), int(lab[4:6]), int(lab[6:8]))


def _md_date(md):
    return dt.date(_CLIMO_YEAR, int(md[:2]), int(md[3:5]))


def _collection(job):
    """The image collection of one pull (built in the worker) and its
    projection."""
    kind = job['kind']
    if kind == 'climo':
        coll = ee.ImageCollection([
            ee.Image(f'{URMA_CLIMO_ID}/{md}').select(CLIMO_BANDS)
            .set('system:time_start', _millis(_md_date(md)))
            for md in job['mds']])
        return coll, grids.ee_projection('urma')
    if kind == 'ppt':
        coll = ee.ImageCollection([
            ee.Image(f'{PRISM_CLIMO_ID}/{md}').select('ppt')
            .set('system:time_start', _millis(_md_date(md)))
            for md in job['mds']])
        return coll, grids.ee_projection('prism4k_climo')
    # anomalies: one image per forecast day, bands <band>_<member>
    from .urma_cfs import _anom
    imgs = []
    for lab in job['labels']:
        parts = []
        for m in job['members']:
            names = [f'{b}_{m}' for b in ANOM_BANDS]
            if lab in job['have'][m]:
                parts.append(_anom(m, job['init'], lab).select(ANOM_BANDS,
                                                               names)
                             .toDouble())
            else:                            # day not stored for this member
                parts.append(placeholder(names))
        imgs.append(ee.Image.cat(parts).set('system:time_start',
                                            _millis(_lab_date(lab))))
    return ee.ImageCollection(imgs), grids.ee_projection('cfs')


def _region(job, pts):
    coll, proj = job.get('builder', _collection)(job)
    geom = ee.Geometry.MultiPoint([[float(x), float(y)] for x, y in pts])
    return get_info(coll.getRegion(geom, crs=proj), job['cfg'])


def _pull_job(job):
    """One getRegion pull -> (status, job id, rows or message, info). A
    request that is too large is split in half (down to one point). info:
    seconds, points, splits. Never raises."""
    import time
    splits, reason = [0], []

    def go(pts):
        try:
            return _region(job, pts)
        except Exception as e:
            msg = str(e)
            if len(pts) > 1 and ('Too many' in msg or 'too many' in msg
                                 or 'memory' in msg or 'timed out' in msg):
                splits[0] += 1
                if not reason:
                    reason.append(f'{len(pts)} points: {msg[:300]}')
                mid = len(pts) // 2
                a, b = go(pts[:mid]), go(pts[mid:])
                return a + b[1:]
            raise
    t0 = time.time()
    try:
        rows = go(job['pts'])
        status = 'ok'
    except Exception as e:
        rows, status = f'{type(e).__name__}: {e}', 'fail'
    info = {'kind': job['kind'], 'seconds': time.time() - t0,
            'points': len(job['pts']), 'splits': splits[0],
            'reason': reason[0] if reason else ''}
    return (status, job['id'], rows, info)


def log_pulls(infos, what):
    """One line on the pulls: count, slowest, splits (debug: every pull)."""
    for i in infos:
        log.debug('%s pull %s: %d points, %.1f s, %d splits', what,
                  i['kind'], i['points'], i['seconds'], i['splits'])
    if infos:
        slow = max(infos, key=lambda i: i['seconds'])
        log.info('%s: %d getRegion pulls, slowest %.1f s (%s, %d points), '
                 'median %.1f s, %d split for size', what, len(infos),
                 slow['seconds'], slow['kind'], slow['points'],
                 float(np.median([i['seconds'] for i in infos])),
                 sum(i['splits'] for i in infos))
        why = [i['reason'] for i in infos if i.get('reason')]
        if why:
            log.warning('%s: a getRegion request was split for size; first '
                        'reason: %s', what, why[0])


def _jobs(kind, pg, keys, n_images, n_bands, cfg, **extra):
    lon, lat = pg.centres_ll(keys)
    pts = list(zip(lon.tolist(), lat.tolist()))
    # spatially compact batches: points in Z-order (Morton) of their pixel
    # position, so a request covers one compact area (fewer Earth Engine
    # tiles) instead of a strip across the country
    from .geometry import _morton
    col, row = pg.split(keys)
    col = np.asarray(col) - int(np.min(col)) if len(keys) else col
    row = np.asarray(row) - int(np.min(row)) if len(keys) else row
    order = sorted(range(len(pts)),
                   key=lambda i: _morton(int(col[i]), int(row[i]), bits=20))
    pts = [pts[i] for i in order]
    size = max(1, MAX_VALUES // (n_images * (n_bands + 4)))
    return [{'kind': kind, 'pts': pts[k:k + size], 'cfg': cfg, **extra}
            for k in range(0, len(pts), size)]


def _rows_to_array(rows_list, pg, keys, times, bands):
    """getRegion rows -> array [len(keys), len(times), len(bands)] (NaN where
    missing). times: millis, in the order wanted."""
    out = np.full((len(keys), len(times), len(bands)), np.nan)
    key_pos = pd_index(keys)
    t_pos = pd_index(times)
    wanted = set(int(k) for k in keys)
    for rows in rows_list:
        if len(rows) < 2:
            continue
        head = rows[0]
        data = np.array(rows[1:], dtype=object)
        ix = {h: j for j, h in enumerate(head)}
        xs = data[:, ix['longitude']].astype(float)
        ys = data[:, ix['latitude']].astype(float)
        pi = key_pos.get_indexer(pg.keys_of_rows(xs, ys, wanted))
        ti = t_pos.get_indexer(data[:, ix['time']].astype(np.int64))
        ok = (pi >= 0) & (ti >= 0)
        vals = data[:, [ix[b] for b in bands]]
        vals = np.where(vals == None, np.nan, vals).astype(float)  # noqa: E711
        vals[vals == NODATA] = np.nan
        out[pi[ok], ti[ok], :] = vals[ok]
    return out


def pd_index(values):
    import pandas as pd
    return pd.Index(np.asarray(values, dtype=np.int64))


# ---------------------------------------------------------------------------
# Correction (numpy; same formulas as urma_cfs.corrected_met)
# ---------------------------------------------------------------------------
def _es(t):
    return 0.6108 * np.exp(17.27 * t / (t + 237.3))


def correct_met(C, A):
    """C: climatology [..., 9 CLIMO_BANDS]; A: anomaly [..., 10 ANOM_BANDS]
    (same leading shape) -> dict of the 10 MET arrays."""
    c = {b: C[..., i] for i, b in enumerate(CLIMO_BANDS)}
    a = {b: A[..., i] for i, b in enumerate(ANOM_BANDS)}
    tmax, tmin = c['TMAX'] + a['TMAX'], c['TMIN'] + a['TMIN']
    ea = c['EA'] * a['EA']
    pres = c['PRES'] * a['PRES']
    with np.errstate(invalid='ignore'):
        vpd = np.maximum((_es(tmax) + _es(tmin)) * 0.5 - ea, 0)
        vpd = np.where(np.isnan(tmax) | np.isnan(tmin) | np.isnan(ea),
                       np.nan, vpd)
    p_kpa = pres / 1000
    return {'tmax': tmax, 'tmin': tmin, 'vpd': vpd,
            'vs2m': c['WIND'] * _WIND_2M * a['WIND'],
            'srad': c['SRAD_TCDC'] * a['DSWRF'],
            'etr': c['ETr'] * a['ETR'], 'eto': c['ETo'] * a['ETO'],
            'th': np.mod(np.mod(c['WDIR'] + a['DRI'], 360) + 360, 360),
            'sph': 0.622 * ea / (p_kpa - 0.378 * ea),
            'pres': pres}


def _reduce(values, res_idx, pix_idx, n_res, median=False):
    """values [n_pix, n_days] -> [n_res, n_days]: unweighted mean (or
    median) over each reservoir's pixels, NaN skipped (NaN if none)."""
    v = values[pix_idx]                              # [n_map, n_days]
    if not median:
        ok = ~np.isnan(v)
        s = np.zeros((n_res, v.shape[1]))
        n = np.zeros((n_res, v.shape[1]))
        np.add.at(s, res_idx, np.where(ok, v, 0.0))
        np.add.at(n, res_idx, ok)
        with np.errstate(invalid='ignore', divide='ignore'):
            return np.where(n > 0, s / n, np.nan)
    import pandas as pd
    out = np.full((n_res, v.shape[1]), np.nan)
    counts = np.bincount(res_idx, minlength=n_res)
    single = counts == 1
    first = np.full(n_res, -1)
    first[res_idx[::-1]] = np.arange(len(res_idx))[::-1]
    out[single] = v[first[single]]
    multi = counts[res_idx] > 1                        # map rows of multi
    if multi.any():
        df = pd.DataFrame(v[multi])
        df['_r'] = res_idx[multi]
        med = df.groupby('_r').median()               # NaN skipped
        out[med.index.to_numpy()] = med.to_numpy()
    return out


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------
def run_local(t, id_col, ucrs, pcrs, *, init, days, run_mds, wanted,
              members, precip, config: RunConfig):
    """t: polars frame [id, _urma_cells, (_prism_cells)] from
    extract._normalize_input (reservoirs without URMA cells already
    removed). Returns a polars frame [ID_PROP, date, MET..., (pr),
    member, lead_day, init_date] like the Earth Engine engine."""
    from .extract import _PRISM, _URMA
    from .config import ID_PROP

    init_ee(config.project, config.base_url)
    ids = ids_as_str(t, id_col)
    pg = {s: PixelGrid(grids.grid_from_ee(s, config))
          for s in (['urma', 'cfs'] + (['prism800', 'prism4k_climo']
                                       if precip else []))}

    # --- pixels of every reservoir --------------------------------------------
    gs_u = load_geometries(t, id_col, _URMA, ucrs, label='URMA cell',
                           expect_valid=True)
    u_keys, u_res, u_pix = _pixel_map(gs_u, pg['urma'].g.crs, pg['urma'])
    u_lon, u_lat = pg['urma'].centres_ll(u_keys)
    u_cfs = pg['cfs'].keys_ll(u_lon, u_lat)                 # per URMA pixel
    cfs_keys = set(u_cfs.tolist())
    if precip:
        gs_p = load_geometries(t, id_col, _PRISM, pcrs, label='PRISM cell',
                               expect_valid=True)
        p_keys, p_res, p_pix = _pixel_map(gs_p, pg['prism800'].g.crs,
                                          pg['prism800'])
        p_lon, p_lat = pg['prism800'].centres_ll(p_keys)
        p_cfs = pg['cfs'].keys_ll(p_lon, p_lat)
        px, py = pg['prism800'].centres_xy(p_keys)          # same CRS as 4 km
        p_4k = pg['prism4k_climo'].key(*pg['prism4k_climo'].colrow_xy(px, py))
        cfs_keys |= set(p_cfs.tolist())
        p4_keys = np.unique(p_4k)
    cfs_keys = np.array(sorted(cfs_keys), dtype=np.int64)
    log.info('cfs forecast (local engine): %d reservoirs, %d URMA pixels, '
             '%s%d CFS cells', len(ids), len(u_keys),
             f'{len(p_keys)} PRISM 800 m pixels ({len(p4_keys)} 4 km), '
             if precip else '', len(cfs_keys))

    # --- pulls -------------------------------------------------------------------
    labels = wanted
    mds = sorted({f'{lab[4:6]}-{lab[6:8]}' for lab in labels})
    have = {m: set(days[m]) for m in members}
    jobs = _jobs('climo', pg['urma'], u_keys, len(mds), len(CLIMO_BANDS),
                 config, mds=mds)
    jobs += _jobs('anom', pg['cfs'], cfs_keys, len(labels),
                  len(ANOM_BANDS) * len(members), config, labels=labels,
                  members=members, have=have, init=init)
    if precip:
        jobs += _jobs('ppt', pg['prism4k_climo'], p4_keys, len(run_mds), 1,
                      config, mds=list(run_mds))
    for i, j in enumerate(jobs):
        j['id'] = i
    rows = {'climo': [], 'anom': [], 'ppt': []}
    failed, infos = [], []
    prog = Progress(len(jobs), 'cfs forecast pulls')
    for status, jid, payload, info in run_jobs(_pull_job, jobs, config):
        prog.tick()
        infos.append(info)
        if status == 'ok':
            rows[jobs[jid]['kind']].append(payload)
        else:
            failed.append(payload)
    log_pulls(infos, 'cfs forecast')
    if failed:
        raise RuntimeError(f'{len(failed)} of {len(jobs)} getRegion pulls '
                           f'failed; first: {failed[0]}')

    # --- arrays ----------------------------------------------------------------------
    md_times = [_millis(_md_date(md)) for md in mds]
    C = _rows_to_array(rows['climo'], pg['urma'], u_keys, md_times,
                       CLIMO_BANDS)                         # [px, md, 9]
    lab_times = [_millis(_lab_date(lab)) for lab in labels]
    a_bands = [f'{b}_{m}' for m in members for b in ANOM_BANDS]
    A = _rows_to_array(rows['anom'], pg['cfs'], cfs_keys, lab_times,
                       a_bands).reshape(len(cfs_keys), len(labels),
                                        len(members), len(ANOM_BANDS))
    cfs_pos = {int(k): i for i, k in enumerate(cfs_keys)}
    u_ci = np.array([cfs_pos[int(k)] for k in u_cfs])
    md_of_lab = np.array([mds.index(f'{lab[4:6]}-{lab[6:8]}')
                          for lab in labels])
    Cl = C[:, md_of_lab, :]                                 # [px, day, 9]
    if precip:
        ppt = _rows_to_array(rows['ppt'], pg['prism4k_climo'], p4_keys,
                             [_millis(_md_date(md)) for md in run_mds],
                             ['ppt'])[:, :, 0]
        with np.errstate(invalid='ignore'):
            b42 = np.where(np.isnan(ppt).all(axis=1), np.nan,
                           np.nansum(ppt, axis=1))          # [4k px]
        p4_pos = {int(k): i for i, k in enumerate(p4_keys)}
        p_b42 = b42[np.array([p4_pos[int(k)] for k in p_4k])]
        p_ci = np.array([cfs_pos[int(k)] for k in p_cfs])
        n_inc = int((np.isnan(ppt).any(axis=1)
                     & ~np.isnan(ppt).all(axis=1)).sum())
        if n_inc:
            log.info('B42: %d PRISM 4 km pixels lack some of the 42 '
                     'climatology days; summed over the days present '
                     '(as Earth Engine ImageCollection.sum)', n_inc)

    # --- correct per pixel, reduce per reservoir --------------------------------
    n_res = len(ids)
    frames = []
    for mi, m in enumerate(members):
        A_u = A[u_ci, :, mi, :]                             # [px, day, 10]
        met = correct_met(Cl, A_u)
        cols = {b: _reduce(met[b], u_res, u_pix, n_res, median=(b == 'th'))
                for b in MET}
        if precip:
            pr_px = A[p_ci, :, mi, ANOM_BANDS.index('PRATE_G')] * \
                p_b42[:, None]
            cols['pr'] = _reduce(pr_px, p_res, p_pix, n_res)
        for di, lab in enumerate(labels):
            if lab not in have[m]:
                continue
            frames.append(pl.DataFrame({
                ID_PROP: ids, 'date': [lab] * n_res,
                **{b: cols[b][:, di] for b in cols},
                'member': [m] * n_res,
                'lead_day': [int(days[m][lab])] * n_res,
                'init_date': [init] * n_res}))
    return pl.concat(frames)
