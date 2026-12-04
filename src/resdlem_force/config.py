"""Dataset IDs, band/column maps, and the user-facing run configuration."""

from __future__ import annotations

from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Earth Engine assets
# ---------------------------------------------------------------------------
URMA_ID = 'projects/climate-engine-pro/assets/noaa-urma/daily'
PRISM_800_ID = 'projects/sat-io/open-datasets/OREGONSTATE/PRISM_800_DAILY'
PRISM_4K_ID = 'OREGONSTATE/PRISM/ANd'

# Per-cell values for URMA cell selection, read on the URMA grid.
# Elevation: URMA ancillary asset, band 'elevation', m; the same data as
# the earlier rtma_elev asset (same lattice as the URMA grid).
# Water mask: same lattice as the URMA grid, 1 = water (checked 2026-10-21).
ELEV_ID = 'projects/climate-engine-pro/assets/noaa-urma/ancillary/elevation'
WM_ID = 'projects/climate-engine-pro/assets/noaa-urma/ancillary/water_mask'

# CFS forecast (extract_urma_cfs): CFSv2 anomalies from each run's own
# reforecast climatology, one collection per member (ens01-ens16), one image
# per forecast date (system:index YYYYMMDD) with properties init_date
# ('YYYYMMDD' text) and lead_day (1-42). Grid: global 0.94 deg, EPSG:4326.
CFS_ANOM_ROOT = 'projects/climate-engine-pro/assets/ce-cfsv2-anomaly'
CFS_MEMBERS = tuple(f'ens{i:02d}' for i in range(1, 17))
# Per-pixel statistics of the 16 member anomalies, same layout as a member.
CFS_STATS = ('ens_mean', 'ens_median', 'ens_min', 'ens_max', 'ens_p10',
             'ens_p25', 'ens_p75', 'ens_p90')
CFS_LEAD_DAYS = 42
# Base climatologies the anomalies are applied to: one image per month-day
# (system:index 'MM-DD', 02-29 included), 1991-2020.
# URMA: URMA grid; TMAX/TMIN C, EA kPa, PRES Pa, WIND m/s at 10 m,
# SRAD_TCDC W/m2, ETo/ETr mm/day, WDIR deg (checked 2026-12-01).
# PRISM 4 km: PRISM 4 km grid, ppt mm/day.
URMA_CLIMO_ID = 'projects/climate-engine-pro/assets/mm-dd-climatologies/urma-climos'
PRISM_CLIMO_ID = ('projects/climate-engine-pro/assets/mm-dd-climatologies/'
                  'prism4km-climos')

# CFS-gridMET forecast (extract_cfs_gridmet): ready-made daily forecasts on
# the gridMET 4 km grid (EPSG:4326, 1/24 deg), one collection per variable
# (<root>/<variable>), one image per forecast date (system:index
# 'day01'..'day28', property 'day'), bands ens01-ens48. Only the newest
# forecast is stored. Units: tmmx / tmmn K, vs m/s (10 m), srad W/m2,
# eto mm, sph kg/kg, vpd kPa, pr mm (image 'units' property, checked
# 2026-12-03). The collections are not all updated at the same time, so
# for a while their dates can differ by a day (2026-12-03 morning: eto one
# day ahead of the rest; later that day: vpd one day behind the rest);
# variables are matched by date, as in the earlier DLEM pipeline.
CFS_GRIDMET_ROOT = 'projects/climate-engine/cfsv2/forecast'
CFS_GRIDMET_MEMBERS = tuple(f'ens{i:02d}' for i in range(1, 49))
# RTMA-gridMET bias, one image per calendar month (property 'month' 1-12),
# bands vs, sph, srad, etr, eto, tmmx, tmmn; gridMET 4 km grid.
CFS_GRIDMET_BIAS_ID = 'projects/bor-evap/assets/rtma_gridmet_bias/v1_1/monthly'

HIGH_VOLUME_URL = 'https://earthengine-highvolume.googleapis.com'

# The ONLY source of grid information (resdlem_force.grids): the reference
# image of each source as (collection, band, year of the first image by
# system:index, or None = first image of the collection).
GRID_REFERENCE = {
    'urma': (URMA_ID, 'TMAX', 2026),
    'prism800': (PRISM_800_ID, 'ppt', None),
    # gridMET 4 km: the RTMA-gridMET bias collection (static, same grid as
    # the CFS-gridMET forecast images; checked 2026-12-03)
    'gridmet': (CFS_GRIDMET_BIAS_ID, 'tmmx', None),
    # extract_urma_cfs local engine: the CFS anomaly grid (0.94 deg,
    # EPSG:4326) and the PRISM 4 km climatology grid
    'cfs': (f'{CFS_ANOM_ROOT}/ens01', 'TMAX', None),
    'prism4k_climo': (PRISM_CLIMO_ID, 'ppt', None),
    # extract_urma local engine: the PRISM 4 km daily grid (precip fallback)
    'prism4k': (PRISM_4K_ID, 'ppt', None),
}

# Property name used for the reservoir ID inside Earth Engine requests.
# The user's own ID column name is restored on output.
ID_PROP = 'dlem_id'

# ---------------------------------------------------------------------------
# URMA met variables (same bands, reducers and output names as
# urma_download_v2.py)
# ---------------------------------------------------------------------------
MEAN_BANDS = ['PRES', 'TMIN', 'TMAX', 'vs2m', 'SRAD_TCDC', 'vpd', 'SPFH',
              'ETo', 'ETr']
MEDIAN_BANDS = ['WDIR']

# reduceRegions output name -> output column name. Output names follow the
# DLEM variable config (key = output name, band_name = source band):
#   tmax TMAX degC   tmin TMIN degC   vpd vpd kpa (derived)   vs2m m/s
#   (derived from WIND)   srad SRAD_TCDC wm2   etr ETr mm/day   eto ETo
#   mm/day   th WDIR deg (median)   sph SPFH kg/kg   pres PRES pa
# pr (mm) is the precip column: PRISM 800 m ppt, falling back to PRISM 4 km
# ppt, then URMA PCP (pr_source says which).
URMA_OUTPUT = {
    'TMAX_mean': 'tmax',
    'TMIN_mean': 'tmin',
    'vpd_mean': 'vpd',
    'vs2m_mean': 'vs2m',
    'SRAD_TCDC_mean': 'srad',
    'ETr_mean': 'etr',
    'ETo_mean': 'eto',
    'WDIR_median': 'th',
    'SPFH_mean': 'sph',
    'PRES_mean': 'pres',
}

# ---------------------------------------------------------------------------
# Precip fallback chain, in priority order: (name, collection, band).
# All three are matched by date label (system:index == YYYYMMDD), never by
# filterDate: the 4 km collection stamps images at 12:00 UTC on the day
# BEFORE their label. Verified: 4 km vs 800 m corr 0.998 when matched by
# label, ~0.17 when off by a day.
# ---------------------------------------------------------------------------
PRECIP_SOURCES = (
    ('prism800', PRISM_800_ID, 'ppt'),
    ('prism4k', PRISM_4K_ID, 'ppt'),
    ('urma', URMA_ID, 'PCP'),
)

# Output columns, in order. The ID column takes the user's name.
FLOAT_COLS = ['pr'] + list(URMA_OUTPUT.values())
OUTPUT_COLS_AFTER_ID = (['date'] + FLOAT_COLS
                        + ['pr_source', 'urma_status', 'processed_date'])


@dataclass
class RunConfig:
    """Settings for one run.

    project              : Google Cloud project used for Earth Engine.
    n_workers            : parallel worker processes. 1 = run in this
                           process (useful for debugging / Spyder).
    base_url             : Earth Engine endpoint. Default is the high-volume
                           endpoint used by urma_download_v2.py. None = the
                           standard endpoint.
    tile_scale           : reduceRegions tileScale. Raise to 2 or 4 only on
                           an Earth Engine memory error.
    features_per_request : max reservoirs per extraction request.
    days_per_request     : consecutive dates stacked into one request (all
                           days of a block as bands of one image). 5 was
                           benchmarked (stacking 5 days: ~1.35x faster for
                           URMA met, ~2.7x for precip); larger blocks are
                           NOT yet benchmarked.
    max_request_bytes    : max geometry bytes (GeoJSON) per extraction
                           request. Earth Engine rejects requests over
                           10,485,760 bytes ("Request payload size exceeds the
                           limit", seen with 1000 detailed reservoirs); the
                           4 MB default leaves room for request overhead.
    max_retries          : attempts per Earth Engine call / download.
    retry_wait_secs      : base wait for exponential backoff.
    download_timeout_secs: HTTP timeout for CSV downloads.
    check_quota          : before extracting, estimate the run's compute
                           and stop if it exceeds the project's remaining
                           monthly Earth Engine quota (needs
                           google-cloud-monitoring).
    eecu_s_per_reservoir_day : extract_urma cost estimate used by that
                           check, EECU-s per reservoir-day. Default 0.03 =
                           a one-day update measured 0.024 (2026-12-01, URMA
                           met + PRISM 800 m precip, 5 chunks spread over
                           CONUS, location-ordered chunks), rounded up.
                           Multi-day runs cost less per day (0.0102 was
                           measured 2026-10-15 with 5-day blocks), so for
                           long back-fills this overestimates.
    eecu_s_per_reservoir_day_cfs : extract_urma_cfs cost estimate (local
                           engine, the default), EECU-s per reservoir x
                           forecast day (the members add little: the
                           anomalies are read once per CFS cell). Default
                           0.004: the climatology pull measured ~0.0021
                           (2026-12-03, 3 chunks of 1000 reservoirs), plus
                           room for the anomaly and PRISM pulls.
    eecu_s_per_reservoir_member_day_cfs : extract_urma_cfs cost estimate
                           for engine='ee' (the 1.1-1.2 engine), EECU-s per
                           reservoir x member x forecast day.
                           Default 0.012 = measured 0.00985 (2026-12-01,
                           met + PRISM-CFS precip, 5-day blocks, 5 chunks),
                           rounded up. A full run of all 43,276 reservoirs
                           x 16 members x 42 days measured ~80 EECU-h.
    eecu_s_per_reservoir_member_day_cfs_gridmet : extract_cfs_gridmet
                           cost estimate, EECU-s per reservoir x member x
                           forecast day. Default 0.0003: getRegion (the
                           local engine) measured 0.00013 and reduceRegions
                           (engine='ee') 0.00023 (2026-12-03, 3 chunks of
                           1000 reservoirs, 8 members, 10 days).
    quota_fraction       : stop if the estimate exceeds this fraction of the
                           remaining quota (1.0 = all of it).
    """
    project: str
    n_workers: int = 8
    base_url: str | None = HIGH_VOLUME_URL
    tile_scale: float = 1
    features_per_request: int = 1000
    days_per_request: int = 5
    max_request_bytes: int = 4_000_000
    max_retries: int = 5
    retry_wait_secs: float = 10.0
    download_timeout_secs: float = 600.0
    check_quota: bool = True
    eecu_s_per_reservoir_day: float = 0.03
    eecu_s_per_reservoir_day_cfs: float = 0.004
    eecu_s_per_reservoir_member_day_cfs: float = 0.012
    eecu_s_per_reservoir_member_day_cfs_gridmet: float = 0.0003
    quota_fraction: float = 1.0

    def __post_init__(self):
        if not self.project:
            raise ValueError('project is required')
        for name in ('n_workers', 'features_per_request', 'days_per_request',
                     'max_retries',
                     'max_request_bytes'):
            if int(getattr(self, name)) < 1:
                raise ValueError(f'{name} must be >= 1')
        for name in ('eecu_s_per_reservoir_day',
                     'eecu_s_per_reservoir_day_cfs',
                     'eecu_s_per_reservoir_member_day_cfs',
                     'eecu_s_per_reservoir_member_day_cfs_gridmet'):
            if getattr(self, name) <= 0:
                raise ValueError(f'{name} must be > 0')
        if not 0 < self.quota_fraction <= 1:
            raise ValueError('quota_fraction must be in (0, 1]')
