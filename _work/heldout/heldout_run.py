"""Held-out replication, step 2 (specification: _review/heldout_replication_spec.md, hashed with this file in
_work/heldout/HELDOUT_FREEZE.txt before the download). Pre-specified replication, declared after the 2021-2024 result was known.

Frame: the accepted 2013-2020 readings (heldout_download.py) are gridded exactly as the 2021-2024 frame (extract_E.dedup,
extract_E2.matrix_rows: >= 87 of 96 valid quarter-hours) and filtered by section_E_plan.supports (all seven candidate hours) and
section_E_plan.windows applied to each 4-summer block separately (2013-2016, 2017-2020; >= 45 days in >= 2 summers).
Grid rule: a station-summer whose raw response has records but a share of :15/:45 timestamps below 0.25 is "not on a 15-minute
grid" (expected about 0.5 on a 15-minute grid, 0 on a 30-minute grid); a station-window containing such a summer is excluded
and counted.
Per site-window (unchanged code): truth T_time at 4.0 mg/l (section_E_plan.truth); four-weekly schedules, every weekday and
phase start (section_E_plan.schedule_days); fixed-hour samples (design_samples); BINOM90 decision (section_E_plan.decide).
Weighting (spec s3): a site's FA = mean P(not listed) over its truly exceeding windows; its FI = mean P(listed) over its other
windows; reserve FA (FI) = mean over the sites that have one; BER = (mean over reserves of FA + mean over reserves of FI) / 2;
95% intervals from B = 10,000 reserve-cluster resamples carrying all sites and windows of a reserve; fixed seed.
Step 0 (s4): evaluable only with >= 10 truly exceeding sites (any window exceeds) in >= 5 reserves and >= 10 non-exceeding sites
(any window does not exceed); else NOT EVALUABLE is written and the run stops.
Primary: dBER = BER(12:00) - BER(07:00); verdict per s4 (replicated / same direction, below materiality / not replicated /
inconclusive). Secondary, descriptive (s5): frame sites only; added sites only; each window separately; FA and FI at each hour;
leave-one-reserve-out; flip rate. Outputs: _work/r2H/."""
import gzip, json, sys
from pathlib import Path
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[2]; W = R / '_work'; sys.path.insert(0, str(W))
from section_E_plan import supports, windows, schedule_days, design_samples, decide, truth  # noqa: E402
from extract_E import dedup  # noqa: E402
from extract_E2 import matrix_rows  # noqa: E402
OUT = W / 'r2H'; OUT.mkdir(exist_ok=True)
RAW = R / '_repro/data/validation_nerrs/heldout'
BLOCKS = {'2013-2016': range(2013, 2017), '2017-2020': range(2017, 2021)}
HOURS = ['6', '7', '8', '10', '12', '14', '16']
L = 4.0; B = 10000; SEED = 20261125; GRID_MIN = 0.25


def grid_share(code, year):
    p = RAW / f'{code}.{year}.json.gz'
    if not p.exists():
        return np.nan
    rows = json.loads(gzip.decompress(p.read_bytes())).get('data') or []
    t = pd.to_datetime(pd.Series([r.get('d') for r in rows]), format='%B, %d %Y %H:%M:%S', errors='coerce').dropna()
    return float(t.dt.minute.isin([15, 45]).mean()) if len(t) else np.nan


def build():
    A = pd.read_csv(R / '_repro/data/validation_nerrs/heldout_accepted.csv.gz', parse_dates=['time'])
    names = pd.read_csv(R / '_repro/data/validation_nerrs/station_locations.csv').set_index('station_code').network
    A['network'] = A.station.map(names)          # reserve names exactly as in the 2021-2024 frame (extract_E2.reserves)
    assert A.network.notna().all()
    vals, meta = [], []
    for net, g in A.groupby('network'):
        v, m = matrix_rows(dedup(g), net)
        vals += v; meta += m
    V = np.concatenate(vals); M = pd.concat(meta, ignore_index=True)
    return V, M


def site_windows(V, M, S):
    _, full = supports(V)
    off = {(r.station, r.year) for r in pd.read_csv(W / 'heldout/heldout_manifest.csv').itertuples()
           if r.status == 'downloaded' and (gs := grid_share(r.station, r.year)) == gs and gs < GRID_MIN}
    parts, lost = [], []
    for name, yrs in BLOCKS.items():
        w = windows(M, full, yrs)
        for st, g in w.groupby('station'):
            if any((st, y) in off for y in yrs):
                lost.append(dict(station=st, window=name)); continue
            parts.append(g.assign(window=name))
    w = pd.concat(parts)
    w['added'] = ~w.station.map(S.set_index('station_code').in_2021_24_frame)
    return w, pd.DataFrame(lost, columns=['station', 'window']), off


def listing(V, w):
    rng = np.random.default_rng(SEED); rows = []
    for (net, st, win), g in w.groupby(['network', 'station', 'window']):
        idx = g.index.to_numpy(); t_time, _ = truth(V, idx, L)
        scheds = [schedule_days(g, 4, wd, ph) for wd in range(5) for ph in range(4)]
        rec = dict(network=net, station=st, window=win, added=bool(g.added.iloc[0]), T_time=t_time, days=len(idx), summers=g.year.nunique())
        dec = {}
        for h in HOURS:
            a = np.concatenate([decide(design_samples(V, s, h, rng), L)[0]['BINOM90'] for s in scheds])
            rec[f'Plist_{h}'] = np.mean(a == 1); rec[f'Pnot_{h}'] = np.mean(a == 0); rec[f'Pins_{h}'] = np.mean(np.isnan(a))
            dec[h] = a
        rec['flip_12_07'] = float((rec['Plist_12'] >= .5) != (rec['Plist_7'] >= .5))   # oxygen definition (section_E_contrasts.paired)
        rows.append(rec)
    return pd.DataFrame(rows)


def reserve_tables(T, h):
    exc = T.T_time > .10
    fa = T.loc[exc].groupby(['network', 'station'])[f'Pnot_{h}'].mean().groupby(level=0).mean()
    fi = T.loc[~exc].groupby(['network', 'station'])[f'Plist_{h}'].mean().groupby(level=0).mean()
    return fa, fi


def ber(T, h, keys, idx=None):
    fa, fi = reserve_tables(T, h)
    fa, fi = fa.reindex(keys).to_numpy(), fi.reindex(keys).to_numpy()
    if idx is None:
        return (np.nanmean(fa) + np.nanmean(fi)) / 2, np.nanmean(fa), np.nanmean(fi)
    FA, FI = np.nanmean(fa[idx], 1), np.nanmean(fi[idx], 1)
    return (FA + FI) / 2, FA, FI


def ci(x):
    x = x[np.isfinite(x)]
    return [float(v) for v in np.quantile(x, [.025, .975])] if len(x) else [np.nan, np.nan]


def verdict(d, lo, hi):
    if d >= .05 and lo > 0:
        return 'REPLICATED'
    if d > 0 and lo > 0:
        return 'SAME DIRECTION, BELOW MATERIALITY'
    if (lo <= 0 <= hi and abs(d) < .025) or (d <= -.05 and hi < 0):
        return 'NOT REPLICATED'
    return 'INCONCLUSIVE'


def contrast(T, label):
    keys = sorted(T.network.unique()); idx = np.random.default_rng(SEED).integers(0, len(keys), size=(B, len(keys)))
    b12, fa12, fi12 = ber(T, '12', keys); b07, fa07, fi07 = ber(T, '7', keys)
    D = ber(T, '12', keys, idx)[0] - ber(T, '7', keys, idx)[0]
    lo, hi = ci(D); d = b12 - b07
    fl = T.groupby(['network', 'station']).flip_12_07.mean().groupby(level=0).mean().reindex(keys).to_numpy()
    sites = T.groupby('station').agg(net=('network', 'first'), exc=('T_time', lambda x: bool((x > .10).any())),
                                     non=('T_time', lambda x: bool((x <= .10).any())), added=('added', 'first'))
    return dict(analysis=label, dBER=d, dBER_lo=lo, dBER_hi=hi, verdict=verdict(d, lo, hi), BER_12=b12, BER_07=b07,
                FA_12=fa12, FA_07=fa07, FI_12=fi12, FI_07=fi07, flip=float(np.nanmean(fl)), flip_lo=ci(np.nanmean(fl[idx], 1))[0],
                flip_hi=ci(np.nanmean(fl[idx], 1))[1], sites=len(sites), reserves=len(keys), site_windows=len(T),
                exceeding_sites=int(sites.exc.sum()), exceeding_reserves=int(sites.loc[sites.exc, 'net'].nunique()),
                non_exceeding_sites=int(sites.non.sum()), added_sites=int(sites.added.sum()),
                added_reserves=int(sites.loc[sites.added, 'net'].nunique()))


if __name__ == '__main__':
    S = pd.read_csv(W / 'heldout/heldout_station_set.csv')
    V, M = build()
    w, lost, off = site_windows(V, M, S)
    lost.to_csv(OUT / 'H_grid_exclusions.csv', index=False)
    T = listing(V, w); T.to_csv(OUT / 'H_site_windows.csv', index=False)
    support = dict(stations_in_set=len(S), stations_with_accepted_data=int(M.station.nunique()), site_windows=len(T),
                   sites=int(T.station.nunique()), reserves=int(T.network.nunique()),
                   added_sites=int(T.loc[T.added, 'station'].nunique()), added_reserves=int(T.loc[T.added, 'network'].nunique()),
                   windows_by_block=T.window.value_counts().to_dict(), station_summers_off_grid=len(off),
                   station_windows_excluded_off_grid=len(lost))
    # ---- step 0: evaluability (s4), reported whatever it shows
    P = contrast(T, 'primary: all sites, both windows')
    ev = dict(exceeding_sites=P['exceeding_sites'], exceeding_reserves=P['exceeding_reserves'], non_exceeding_sites=P['non_exceeding_sites'])
    ev['evaluable'] = ev['exceeding_sites'] >= 10 and ev['exceeding_reserves'] >= 5 and ev['non_exceeding_sites'] >= 10
    json.dump(dict(support=support, evaluability=ev), open(OUT / 'H_support_evaluability.json', 'w'), indent=1, default=int)
    print('SUPPORT', support); print('EVALUABILITY', ev, flush=True)
    if not ev['evaluable']:
        print('NOT EVALUABLE: the specification\'s floor is not met; no contrast is reported.')
        sys.exit(0)
    json.dump(P, open(OUT / 'H_primary.json', 'w'), indent=1, default=float)
    print('PRIMARY', json.dumps(P, default=float, indent=1))
    # ---- secondary, descriptive (s5)
    sec = [contrast(T[~T.added], 'frame sites only'), contrast(T[T.added], 'added sites only')]
    for name in BLOCKS:
        sec.append(contrast(T[T.window == name], f'window {name} only'))
    for k in sorted(T.network.unique()):
        sec.append(contrast(T[T.network != k], f'leave out {k}'))
    pd.DataFrame(sec).to_csv(OUT / 'H_secondary.csv', index=False)
    keys = sorted(T.network.unique())
    hrs = [dict(hour=h, BER=ber(T, h, keys)[0], FA=ber(T, h, keys)[1], FI=ber(T, h, keys)[2]) for h in HOURS]
    pd.DataFrame(hrs).to_csv(OUT / 'H_fa_fi_by_hour.csv', index=False)
    print('secondary written', len(sec))
