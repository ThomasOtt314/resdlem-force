"""Public output column names and order (2.0.0).

The engines work with their internal names (vs2m, th, fch_m); the public
functions rename and reorder their output with finish() as the last step:

    vs2m -> ws2m    th -> wdir    fch_m -> fch

Order: id, the row-key columns (date / init_date, member, lead_day, date),
then the variables in VAR_ORDER (those the dataset has), then everything
else (pr_source, urma_status, processed_date) in its existing order.

tavg = (tmax + tmin) / 2, from the reservoir's tmax and tmin. The cell mean
is linear, so this equals the mean over the cells of each pixel's
(tmax + tmin) / 2. For an ensemble statistic (e.g. ens_p10) it is the
average of that statistic's tmax and tmin, not the statistic of tavg.
"""

RENAME = {'vs2m': 'ws2m', 'th': 'wdir', 'fch_m': 'fch'}
VAR_ORDER = ['tmin', 'tmax', 'tavg', 'pres', 'sph', 'ws2m', 'wdir', 'srad',
             'vpd', 'etr', 'eto', 'pr', 'fch']
KEY_COLS = ['init_date', 'member', 'lead_day', 'date']


def finish(df, id_col):
    """pandas DataFrame from an extract_* engine -> public names / order."""
    df = df.rename(columns=RENAME)
    if 'tmax' in df.columns and 'tmin' in df.columns:
        df = df.assign(tavg=(df['tmax'] + df['tmin']) / 2)
    keys = [c for c in KEY_COLS if c in df.columns]
    vars_ = [c for c in VAR_ORDER if c in df.columns]
    rest = [c for c in df.columns if c != id_col and c not in keys
            and c not in vars_]
    return df[[id_col] + keys + vars_ + rest]
