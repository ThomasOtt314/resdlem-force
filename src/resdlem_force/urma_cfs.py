"""URMA/PRISM bias-corrected CFSv2 forecast for reservoirs.

Method (Climate Engine CFS anomaly datacube, see its documentation):
the CFS anomaly of each member and forecast day (forecast vs the CFS
reforecast climatology of the run's month-day) is applied to the base
climatology of the FORECAST day's month-day (1991-2020):

  tmax, tmin : URMA climo + CFS delta (TMAX, TMIN)
  ea         : URMA climo EA (kPa) x CFS ratio (EA)
  pres       : URMA climo PRES (Pa) x CFS ratio (PRES)
  vs2m       : URMA climo WIND (10 m) -> 2 m (FAO-56 Eq. 47) x CFS ratio
               (WIND); the ratio has no units, so the height does not matter
  srad       : URMA climo SRAD_TCDC x CFS ratio (DSWRF)
  eto, etr   : URMA climo ETo / ETr x CFS ratio (ETO / ETR)
  th         : (URMA climo WDIR + CFS circular delta DRI), wrapped to
               [0, 360)
  vpd        : from the corrected tmax, tmin and ea, with the same formula
               as extract_urma: mean of es(tmax), es(tmin) minus ea,
               floored at 0 (the CFS VPD band is not used)
  sph        : from the corrected ea and pres:
               q = 0.622 e / (p - 0.378 e), e and p in kPa
  pr         : PRATE_G x B42, B42 = PRISM 4 km climatology ppt summed over
               the 42 forecast days of the run (init_date + 1 ... + 42)

The CFS anomaly (0.94 deg grid) is read at its native cell: each URMA /
PRISM pixel takes the CFS cell it falls in (nearest neighbour, no
blending), as in the Climate Engine pipeline.

Met is computed on the URMA grid and reduced over each reservoir's URMA
cells (plain mean; th: median), exactly like extract_urma. pr is computed
on the PRISM 800 m grid and reduced over the reservoir's PRISM 800 m cells
(the 4 km climatology is read at the 800 m pixels, like the prism4k
fallback of extract_urma).

The anomaly collections keep the full 42 days only for the newest run;
for older runs only the images still stored are returned.

Ensemble statistics (ens_mean, ens_median, ens_min, ens_max, ens_p10,
ens_p25, ens_p75, ens_p90) are per-pixel statistics of the 16 member
ANOMALIES, applied to the climatology exactly like a member. For the
directly corrected variables this equals the statistic of the corrected
members (the climatology is the same for every member and the corrections
keep the order). It does NOT hold for the variables calculated from several
corrected inputs: vpd and sph of 'ens_p10' come from the p10 of tmax, tmin,
ea and pres, which are not the same member, so they are not the p10 of the
members' vpd / sph. th of a statistic depends on how the anomaly pipeline
took that statistic of a direction.
"""

from __future__ import annotations

import datetime as dt
import logging
import math

import ee
import polars as pl

from .config import (CFS_ANOM_ROOT, CFS_LEAD_DAYS, CFS_MEMBERS, CFS_STATS,
                     ID_PROP,
                     PRISM_CLIMO_ID, URMA_CLIMO_ID, RunConfig)
from .dates import label, select_range, to_date
from .ee_utils import Progress, download_csv, get_info, run_jobs, solve_split
from . import grids
from .extract import (_fc, _geometries, _precip_long, _quota_gate,
                      _to_pandas, _DATA_DOC)
from .met import sat_vapor_pressure_fnc, vpd_fnc

log = logging.getLogger('resdlem_force')

# corrected band -> reducer stat used in the output (th: median, like
# extract_urma's WDIR); output column name = band name.
_MET = {'tmax': 'mean', 'tmin': 'mean', 'vpd': 'mean', 'vs2m': 'mean',
        'srad': 'mean', 'etr': 'mean', 'eto': 'mean', 'th': 'median',
        'sph': 'mean', 'pres': 'mean'}
FORECAST_FLOAT_COLS = ['pr'] + list(_MET)
FORECAST_COLS_AFTER_ID = (['init_date', 'member', 'lead_day', 'date']
                          + FORECAST_FLOAT_COLS
                          + ['pr_source', 'processed_date'])
# pr is PRISM bias-corrected CFS: labelled like extract_urma's pr_source.
PR_SOURCE = 'prism_cfs'
_PRECIP_ONLY = ('pr', 'pr_source')
_WIND_2M = 4.87 / math.log(67.8 * 10 - 5.42)   # FAO-56 Eq. 47, zw = 10 m


# ---------------------------------------------------------------------------
# Earth Engine expressions (also used by tests through their structure)
# ---------------------------------------------------------------------------
def _anom(member, init, lab):
    return ee.Image(ee.ImageCollection(f'{CFS_ANOM_ROOT}/{member}')
                    .filter(ee.Filter.eq('system:index', lab))
                    .filter(ee.Filter.eq('init_date', init)).first())


def month_day(lab: str) -> str:
    """'YYYYMMDD' -> 'MM-DD' (climatology system:index)."""
    return f'{lab[4:6]}-{lab[6:8]}'


def corrected_met(climo, anom):
    """URMA climatology + CFS anomaly -> bias-corrected met bands
    (tmax, tmin, vpd, vs2m, srad, etr, eto, th, sph, pres)."""
    c, a = climo, anom
    tmax = c.select('TMAX').add(a.select('TMAX')).rename('tmax')
    tmin = c.select('TMIN').add(a.select('TMIN')).rename('tmin')
    ea = c.select('EA').multiply(a.select('EA')).rename('ea')          # kPa
    pres = c.select('PRES').multiply(a.select('PRES')).rename('pres')  # Pa
    vs2m = (c.select('WIND').multiply(_WIND_2M)
            .multiply(a.select('WIND')).rename('vs2m'))
    srad = c.select('SRAD_TCDC').multiply(a.select('DSWRF')).rename('srad')
    eto = c.select('ETo').multiply(a.select('ETO')).rename('eto')
    etr = c.select('ETr').multiply(a.select('ETR')).rename('etr')
    # double mod: [0, 360) whatever the sign convention of mod
    th = (c.select('WDIR').add(a.select('DRI'))
          .mod(360).add(360).mod(360).rename('th'))
    es = sat_vapor_pressure_fnc(tmax).add(sat_vapor_pressure_fnc(tmin)) \
        .multiply(0.5)
    vpd = vpd_fnc(es, ea).rename('vpd')
    p_kpa = pres.divide(1000)
    sph = ea.multiply(0.622).divide(
        p_kpa.subtract(ea.multiply(0.378))).rename('sph')
    return ee.Image.cat([tmax, tmin, vpd, vs2m, srad, etr, eto, th, sph,
                         pres])


def b42_image(month_days):
    """PRISM 4 km climatology ppt summed over the given month-days, on the
    climatology's own grid (sum() drops it, so it is set back)."""
    col = ee.ImageCollection(PRISM_CLIMO_ID).filter(
        ee.Filter.inList('system:index', month_days)).select('ppt')
    proj = ee.Image(col.first()).projection()
    return col.sum().setDefaultProjection(proj).rename('b42')


def run_month_days(init: str):
    """The 42 forecast days of a run: (labels 'YYYYMMDD', month-days)."""
    d0 = to_date(init)
    days = [d0 + dt.timedelta(days=k) for k in range(1, CFS_LEAD_DAYS + 1)]
    return [label(d) for d in days], [d.strftime('%m-%d') for d in days]


# ---------------------------------------------------------------------------
# Planning (main process)
# ---------------------------------------------------------------------------
def _run_info(init_date, members, precip, cfg):
    """Which run, which forecast days each member has for it, and (if
    precip) which PRISM climatology month-days exist. Two small requests."""
    if init_date is None:
        inits = get_info(ee.ImageCollection(f'{CFS_ANOM_ROOT}/{members[0]}')
                         .aggregate_array('init_date'), cfg)
        if not inits:
            raise RuntimeError(f'no images in {CFS_ANOM_ROOT}/{members[0]}')
        init = max(str(i) for i in inits)
    else:
        init = label(to_date(init_date))
    d = {}
    for m in members:
        col = ee.ImageCollection(f'{CFS_ANOM_ROOT}/{m}').filter(
            ee.Filter.eq('init_date', init))
        d[m] = {'ids': col.aggregate_array('system:index'),
                'leads': col.aggregate_array('lead_day')}
    if precip:
        d['_prism_climo'] = ee.ImageCollection(PRISM_CLIMO_ID) \
            .aggregate_array('system:index')
    info = get_info(ee.Dictionary(d), cfg)
    days = {m: dict(zip(info[m]['ids'], (int(x) for x in info[m]['leads'])))
            for m in members}
    return init, days, set(info.get('_prism_climo', []))


def _forecast_blocks(labels, n):
    labels = sorted(labels)
    return [labels[k:k + n] for k in range(0, len(labels), n)]


def _plan_days(init_date, members, precip, config, start, end):
    """The run, each member's stored forecast days within start..end
    ({member: {label: lead_day}}), the run's 42 month-days and the wanted
    labels. Raises on a missing PRISM climatology month-day (precip) or
    when nothing is left."""
    init, days, climo_ids = _run_info(init_date, members, precip, config)
    run_labels, run_mds = run_month_days(init)
    if precip:
        missing = [md for md in run_mds if md not in climo_ids]
        if missing:
            raise ValueError(
                f'PRISM climatology {PRISM_CLIMO_ID} is missing '
                f'{len(missing)} of the {CFS_LEAD_DAYS} month-days of run '
                f'{init} ({missing[:10]}{" ..." if len(missing) > 10 else ""}),'
                ' so pr cannot be computed. Use precip=False to extract met '
                'only.')
    wanted = select_range(run_labels, start, end)
    if not wanted:
        raise ValueError(f'no forecast day of run {init} '
                         f'({run_labels[0]}..{run_labels[-1]}) is within '
                         f'start={start} .. end={end}')
    for m in members:
        days[m] = {lab: v for lab, v in days[m].items() if lab in wanted}
        if not days[m]:
            raise RuntimeError(f'{m}: no anomaly images for init_date {init} '
                               f'within {wanted[0]}..{wanted[-1]}')
        absent = [lab for lab in wanted if lab not in days[m]]
        if absent:
            log.warning('%s run %s: %d of %d requested forecast days not '
                        'stored (e.g. %s); only the stored days are returned',
                        m, init, len(absent), len(wanted), absent[:5])
    return init, days, run_mds, wanted


def _prepare_forecast(data, *, id_col, urma_col, prism_col, urma_crs,
                      prism_crs, init_date, members, precip, config,
                      start=None, end=None):
    g = _geometries(data, id_col=id_col, urma_col=urma_col,
                    prism_col=prism_col, urma_crs=urma_crs,
                    prism_crs=prism_crs, config=config, precip=precip)
    init, days, run_mds, _wanted = _plan_days(init_date, members, precip,
                                              config, start, end)
    jobs = []
    for m in members:
        for labels in _forecast_blocks(days[m], config.days_per_request):
            for k, chunk in enumerate(g.chunks):
                jobs.append({
                    'member': m, 'init': init, 'labels': labels,
                    'leads': {lab: days[m][lab] for lab in labels},
                    'b42_mds': run_mds, 'k': k,
                    'cells': [(i, g.met_geo[i]) for i in chunk],
                    'grid': {s: [(i, g.grid_geo[s][i]) for i in chunk]
                             for s in g.grid_geo},
                    'precip': precip, 'cfg': config,
                })
    log.info('cfs forecast: run %s, %d members, %d chunks -> %d jobs, %d '
             'reservoirs%s', init, len(members), len(g.chunks), len(jobs),
             len(g.met_geo), '' if precip else ' (precip OFF)')
    return init, jobs, g.excluded


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------
def _met_frame(df: pl.DataFrame, labels) -> pl.DataFrame:
    parts = []
    for lab in labels:
        cols = []
        for band, stat in _MET.items():
            src = f'd{lab}_{band}_{stat}'
            if src not in df.columns:
                raise KeyError(f'forecast download missing column {src}')
            cols.append(pl.col(src).cast(pl.Float64, strict=False)
                        .alias(band))
        parts.append(df.select([pl.col(ID_PROP), pl.lit(lab).alias('date')]
                               + cols))
    return pl.concat(parts)


def _forecast_chunk(job, ids):
    cfg, m, init, labels = job['cfg'], job['member'], job['init'], \
        job['labels']
    met_geo, grid_geo = dict(job['cells']), {
        s: dict(v) for s, v in job['grid'].items()}

    img = ee.Image.cat([
        corrected_met(ee.Image(f'{URMA_CLIMO_ID}/{month_day(lab)}'),
                      _anom(m, init, lab))
        .select(list(_MET), [f'd{lab}_{b}' for b in _MET])
        for lab in labels])
    rr = img.reduceRegions(
        collection=_fc([(i, met_geo[i]) for i in ids]),
        reducer=ee.Reducer.mean().unweighted().combine(
            ee.Reducer.median().unweighted(), sharedInputs=True),
        crs=grids.ee_projection('urma'), tileScale=cfg.tile_scale)
    sel = [f'd{lab}_{b}_{s}' for lab in labels for b, s in _MET.items()]
    out = _met_frame(download_csv(rr, [ID_PROP] + sel, cfg), labels)

    if job['precip']:
        b42 = b42_image(job['b42_mds'])
        bands = [f'p{lab}' for lab in labels]
        pimg = ee.Image.cat([
            _anom(m, init, lab).select('PRATE_G').multiply(b42).rename(b)
            for lab, b in zip(labels, bands)])
        reducer = ee.Reducer.mean().unweighted()
        if len(bands) == 1:
            reducer = reducer.setOutputs(bands)
        prr = pimg.reduceRegions(
            collection=_fc([(i, grid_geo['prism800'][i]) for i in ids]),
            reducer=reducer, crs=grids.ee_projection('prism800'),
            tileScale=cfg.tile_scale)
        pr = _precip_long(download_csv(prr, [ID_PROP] + bands, cfg), labels)
        out = out.join(pr, on=[ID_PROP, 'date'], how='left')
    return out.with_columns(
        pl.lit(init).alias('init_date'), pl.lit(m).alias('member'),
        pl.col('date').replace_strict(job['leads'], return_dtype=pl.Int64)
        .alias('lead_day'))


def _forecast_job(job):
    """One (member, block of forecast days, chunk) -> (status, name, k,
    payload, 0, bad), like extract_urma's jobs. Never raises."""
    labels, k = job['labels'], job['k']
    name = (f"{job['member']} {labels[0]}" if len(labels) == 1
            else f"{job['member']} {labels[0]}-{labels[-1]}")
    try:
        results, bad = solve_split(lambda ids: [_forecast_chunk(job, ids)],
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
def _finalize_forecast(df: pl.DataFrame, id_col: str, precip: bool):
    df = df.rename({ID_PROP: id_col}).with_columns(
        [pl.col(c).cast(pl.Float64, strict=False)
         for c in FORECAST_FLOAT_COLS if c in df.columns]
        + [pl.lit(dt.date.today().isoformat(), pl.Utf8)
           .alias('processed_date'),
           pl.lit(PR_SOURCE, pl.Utf8).alias('pr_source')])
    cols = [c for c in FORECAST_COLS_AFTER_ID
            if precip or c not in _PRECIP_ONLY]
    return df.select([id_col] + cols)


def extract_urma_cfs(data, *, id_col: str, config: RunConfig,
                         init_date=None, start=None, end=None,
                         members=CFS_MEMBERS,
                         urma_cells_col: str = 'urma_cells',
                         prism_cells_col: str | None = 'prism_cells',
                         urma_crs=None, prism_crs=None, precip: bool = True,
                         allow_partial: bool = False, engine: str = 'local',
                         reservoir_col: str | None = None,
                         reservoir_crs=None, fetch_crs=None):
    """URMA/PRISM bias-corrected CFSv2 forecast for each reservoir, as a
    pandas DataFrame: one row per reservoir x member x forecast day, sorted
    by id, member, date. Columns: id, init_date ('YYYYMMDD', the CFS run),
    member ('ens01'-'ens16', or a statistic), lead_day (1-42), date
    ('YYYYMMDD', the forecast day), tmin, tmax, pres, sph, ws2m, wdir, srad,
    vpd, etr, eto, pr, (fch) (same names and units as extract_urma),
    pr_source ('prism_cfs':
    precipitation is the PRISM bias-corrected CFS; the other variables are
    URMA bias-corrected CFS, 'urma_cfs'), processed_date.
    {data}
    init_date          : the CFS run (cycle date, 'YYYY-MM-DD' / 'YYYYMMDD').
                         None (default) = the newest run. Older runs keep
                         only some forecast days; those that are stored
                         are returned (logged).
    start, end         : keep only the run's forecast days from start to end
                         (both INCLUSIVE; 'YYYY-MM-DD' / 'YYYYMMDD' /
                         datetime.date). None (default) = from the run's
                         first / to its last day. Only the kept days are
                         extracted (and counted by the quota check); pr's
                         B42 is still the sum over the run's full 42 days,
                         so pr does not depend on the range.
    members            : members to extract (default all 16, ens01-ens16).
                         Ensemble statistics can be requested too, alone
                         or with members: 'ens_mean', 'ens_median',
                         'ens_min', 'ens_max', 'ens_p10', 'ens_p25',
                         'ens_p75', 'ens_p90' (see the module notes on vpd,
                         sph and th for statistics).
    precip             : True -> pr (pr_source 'prism_cfs') from
                         PRATE_G x the PRISM 4 km
                         climatology summed over the run's 42 days; raises
                         if that climatology is missing any of those
                         month-days. False -> no pr column, prism_cells_col
                         not needed.
    allow_partial      : as in extract_urma (engine='ee' only; the local
                         engine either completes or raises).
    engine             : 'local' (default): read the stored climatologies
                         and CFS anomalies from Earth Engine and apply the
                         correction here (urma_cfs_local; same values,
                         ~30x less EECU, measured 2026-12-03). 'ee': compute
                         the corrected forecast in Earth Engine (the 1.1-1.2
                         engine).

    The quota check (config.check_quota) counts reservoir x forecast day at
    config.eecu_s_per_reservoir_day_cfs EECU-s each (engine='local'), or
    reservoir x member x day at config.eecu_s_per_reservoir_member_day_cfs
    (engine='ee').

    reservoir_col,
    reservoir_crs,
    fetch_crs          : as in extract_urma: given reservoir_col -> `fch`
                         (m), the reservoir's fetch at each row's forecast
                         wind direction wdir (per member and day).
    """
    from .extract import _add_fetch
    from .outputs import finish
    fetch_tbl = None
    if reservoir_col is not None:
        from .fetch import fetch_by_degree
        fetch_tbl = fetch_by_degree(data, id_col=id_col,
                                    reservoir_col=reservoir_col,
                                    reservoir_crs=reservoir_crs,
                                    work_crs=fetch_crs)
    df = _extract_urma_cfs(data, id_col=id_col, config=config,
                           init_date=init_date, start=start, end=end,
                           members=members, urma_cells_col=urma_cells_col,
                           prism_cells_col=prism_cells_col,
                           urma_crs=urma_crs, prism_crs=prism_crs,
                           precip=precip, allow_partial=allow_partial,
                           engine=engine)
    if fetch_tbl is not None:
        df = _add_fetch(df, id_col, fetch_tbl)
    return finish(df, id_col)


def _extract_urma_cfs(data, *, id_col, config, init_date, start, end,
                      members, urma_cells_col, prism_cells_col, urma_crs,
                      prism_crs, precip, allow_partial, engine):
    """extract_urma_cfs without fetch and with the internal column names."""

    members = list(dict.fromkeys(members))          # drop repeats, keep order
    allowed = CFS_MEMBERS + CFS_STATS
    unknown = [m for m in members if m not in allowed]
    if unknown or not members:
        raise ValueError(f'members must be from {list(allowed)}, got '
                         f'{unknown or members}')
    if engine == 'local':
        return _extract_local(data, id_col=id_col, config=config,
                              init_date=init_date, start=start, end=end,
                              members=members, urma_col=urma_cells_col,
                              prism_col=prism_cells_col, urma_crs=urma_crs,
                              prism_crs=prism_crs, precip=precip)
    if engine != 'ee':
        raise ValueError(f"engine must be 'local' or 'ee', got {engine!r}")
    init, jobs, _excluded = _prepare_forecast(
        data, id_col=id_col, urma_col=urma_cells_col,
        prism_col=prism_cells_col, urma_crs=urma_crs, prism_crs=prism_crs,
        init_date=init_date, members=members, precip=precip, config=config,
        start=start, end=end)
    _quota_gate(jobs, config, rate=config.eecu_s_per_reservoir_member_day_cfs,
                unit='reservoir-member-days')
    frames, failed_jobs, failed = [], [], []
    prog = Progress(len(jobs), 'cfs forecast')
    for status, name, k, payload, _, bad in run_jobs(_forecast_job, jobs,
                                                       config):
        prog.tick()
        if status == 'ok':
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
    out = _finalize_forecast(pl.concat(frames), id_col, precip)
    return _to_pandas(out.sort([id_col, 'member', 'date']))


def _extract_local(data, *, id_col, config, init_date, start, end, members,
                   urma_col, prism_col, urma_crs, prism_crs, precip):
    from .extract import _PRISM, _URMA, _normalize_input
    from .geometry import ids_as_str
    from . import urma_cfs_local
    if precip and not prism_col:
        raise ValueError('precip=True needs prism_cells_col (PRISM 800 m '
                         'cells from select_prism_cells); or precip=False')
    t, ucrs, pcrs = _normalize_input(
        data, id_col=id_col, urma_col=urma_col,
        prism_col=prism_col if precip else None,
        urma_crs=urma_crs, prism_crs=prism_crs)
    ids_as_str(t, id_col)                         # unique, non-null IDs
    has = ~t[_URMA].is_null().to_numpy()
    excluded = t.filter(~pl.Series(has))[id_col].to_list()
    if excluded:
        log.warning('%d reservoirs have no URMA cell geometry and are '
                    'excluded: %s', len(excluded), excluded[:20])
    t = t.filter(pl.Series(has))
    if t.height == 0:
        raise ValueError('no reservoirs to extract (none have URMA cell '
                         'geometry)')
    if precip:
        null = t.filter(pl.col(_PRISM).is_null())[id_col].to_list()
        if null:
            raise ValueError(f'{len(null)} reservoirs have no {prism_col!r} '
                             f'geometry, e.g. {null[:10]}')
    from .ee_utils import init_ee
    init_ee(config.project, config.base_url)
    init, days, run_mds, wanted = _plan_days(init_date, members, precip,
                                             config, start, end)
    _quota_gate([{'cells': list(range(t.height)), 'labels': wanted}], config,
                rate=config.eecu_s_per_reservoir_day_cfs,
                unit='reservoir-days')
    log.info('cfs forecast: run %s, %d members, %d days, %d reservoirs%s',
             init, len(members), len(wanted), t.height,
             '' if precip else ' (precip OFF)')
    out = urma_cfs_local.run_local(
        t, id_col, ucrs, pcrs, init=init, days=days, run_mds=run_mds,
        wanted=wanted, members=members, precip=precip, config=config)
    out = _finalize_forecast(out, id_col, precip)
    return _to_pandas(out.sort([id_col, 'member', 'date']))


# the table description of extract_urma, without its dates / precip lines
extract_urma_cfs.__doc__ = extract_urma_cfs.__doc__.format(
    data=_DATA_DOC.split('    dates')[0].rstrip('\n'))
