"""Salinity-gradient secondary (specification s6a; frozen in RIVERS_FREEZE.txt), step 2. Descriptive; no claim about rivers.
Screen as for oxygen: authenticated (q == 'A'), flag 0, exact quarter-hour, conflicting duplicates removed; plausible range 0-45.
Site salinity: median of all valid quarter-hour salinity readings on the site's eligible oxygen days, per frame (2021-2024 frame:
section_E_plan.windows; 2013-2020: heldout_run.build/site_windows, both windows pooled). No valid salinity: 'unclassified'.
Venice classes: < 0.5, 0.5-<5, 5-<18, 18-<30, >= 30; contrast groups: freshwater end (< 5), mesohaline (5-<18), >= 18.
Per group and frame: dBER = BER(12:00) - BER(07:00), BINOM90, four-weekly, 4.0 mg/l, T_time, basis (i), from the existing listing
tables (r2E/E_listing_probabilities.csv.gz; r2H/H_site_windows.csv, windows averaged within site), reserve-weighted within the
group; 95% percentile interval from resampling the reserves with sites in the group (B = 10,000, seed 20261202). Floor per group:
>= 5 truly exceeding sites in >= 3 reserves and >= 5 non-exceeding sites; otherwise counts only. No interaction test.
Outputs: _work/r2R/SAL_*.csv / .json."""
import gzip, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[2]; W = R / '_work'; sys.path.insert(0, str(W)); sys.path.insert(0, str(W / 'heldout'))
from section_E_plan import load, supports, windows, classify  # noqa: E402
RAW = R / '_repro/data/validation_nerrs/sal'; OUT = W / 'r2R'; OUT.mkdir(exist_ok=True)
B = 10000; SEED = 20261202
BINS = [(-np.inf, .5, 'tidal fresh'), (.5, 5, 'oligohaline'), (5, 18, 'mesohaline'), (18, 30, 'polyhaline'), (30, np.inf, 'euhaline')]
GROUP = {'tidal fresh': 'freshwater end (<5)', 'oligohaline': 'freshwater end (<5)', 'mesohaline': 'mesohaline (5-<18)',
         'polyhaline': 'polyhaline/euhaline (>=18)', 'euhaline': 'polyhaline/euhaline (>=18)'}


def flag_of(f):
    m = re.match(r'\s*<?\s*(-?\d+)', str(f))
    return int(m.group(1)) if m else None


def sal_series(code, years):
    parts = []
    for y in years:
        p = RAW / f'{code}.Sal.{y}.json.gz'
        if not p.exists():
            continue
        rows = json.loads(gzip.decompress(p.read_bytes())).get('data') or []
        if not rows:
            continue
        d = pd.DataFrame(rows)
        t = pd.to_datetime(d['d'], format='%B, %d %Y %H:%M:%S', errors='coerce'); v = pd.to_numeric(d['v'], errors='coerce')
        ok = d['q'].eq('A') & d['f'].map(flag_of).eq(0) & v.between(0, 45) & t.notna() & t.dt.minute.mod(15).eq(0) & t.dt.second.eq(0)
        s = pd.Series(v[ok].to_numpy(), index=t[ok]).groupby(level=0).agg(['min', 'max'])
        parts.append(s.loc[s['min'].eq(s['max']), 'min'])
    return pd.concat(parts) if parts else pd.Series(dtype=float)


def site_median(code, days):
    s = sal_series(code, sorted({d.year for d in days}))
    if s.empty:
        return np.nan
    keep = s[s.index.normalize().isin(pd.DatetimeIndex(days))]
    return float(keep.median()) if len(keep) else np.nan


def venice(x):
    if not np.isfinite(x):
        return 'unclassified'
    return next(n for lo, hi, n in BINS if lo <= x < hi)


def group_contrast(T, label):
    """T: one row per site with network, T_time, Pnot_7, Pnot_12, Plist_7, Plist_12 (site means over windows)."""
    exc = T.T_time > .10
    out = dict(group=label, sites=len(T), reserves=int(T.network.nunique()), exceeding_sites=int(exc.sum()),
               exceeding_reserves=int(T[exc].network.nunique()), non_exceeding_sites=int((~exc).sum()))
    out['passes_floor'] = out['exceeding_sites'] >= 5 and out['exceeding_reserves'] >= 3 and out['non_exceeding_sites'] >= 5
    if not out['passes_floor']:
        return out
    keys = sorted(T.network.unique()); idx = np.random.default_rng(SEED).integers(0, len(keys), size=(B, len(keys)))
    def parts(h, ix=None):                       # deviation #1: FA and FI kept separately (BER computed exactly as before)
        fa = T[exc].groupby('network')[f'Pnot_{h}'].mean().reindex(keys).to_numpy()
        fi = T[~exc].groupby('network')[f'Plist_{h}'].mean().reindex(keys).to_numpy()
        return (np.nanmean(fa), np.nanmean(fi)) if ix is None else (np.nanmean(fa[ix], 1), np.nanmean(fi[ix], 1))

    def ber(h, ix=None):
        fa, fi = parts(h, ix)
        return (fa + fi) / 2
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        d = ber('12') - ber('7'); D = ber('12', idx) - ber('7', idx)
        (fa12, fi12), (fa07, fi07) = parts('12'), parts('7')
        (FA12, FI12), (FA07, FI07) = parts('12', idx), parts('7', idx)
    D = D[np.isfinite(D)]; lo, hi = np.quantile(D, [.025, .975])
    out.update(dBER=float(d), lo=float(lo), hi=float(hi), cls=classify(d, lo, hi), undefined_draws=int(B - len(D)))
    # deviation #1 (reporting addition, before any salinity value was read): dFA, dFI with intervals from the same replicates
    from rivers_run import error_class
    for name, dd, rep in (('dFA', fa12 - fa07, FA12 - FA07), ('dFI', fi12 - fi07, FI12 - FI07)):
        rep = rep[np.isfinite(rep)]
        l_, h_ = (np.quantile(rep, [.025, .975]).tolist() if len(rep) else [np.nan, np.nan])
        out.update({name: float(dd), f'{name}_lo': l_, f'{name}_hi': h_, f'{name}_class': error_class(dd, l_, h_)})
    return out


if __name__ == '__main__':
    V, meta = load('swmp'); _, full = supports(V); w = windows(meta, full, range(2021, 2025))
    E = pd.read_csv(W / 'r2E/E_listing_probabilities.csv.gz'); E['design'] = E.design.astype(str)
    E = E[(E.cohort == 'SWMP reserves') & (E.threshold == 4.0) & (E.cadence == 4)]
    e12 = E[E.design == '12'].set_index('station'); e07 = E[E.design == '7'].set_index('station')
    rows = []
    for st, g in w.groupby('station'):
        rows.append(dict(frame='2021-2024', network=g.network.iloc[0], station=st, salinity=site_median(st, list(g.day)),
                         T_time=e12.loc[st, 'T_time'], Pnot_12=e12.loc[st, 'Pnot_BINOM90'], Plist_12=e12.loc[st, 'Plist_BINOM90'],
                         Pnot_7=e07.loc[st, 'Pnot_BINOM90'], Plist_7=e07.loc[st, 'Plist_BINOM90']))
    from heldout_run import build, site_windows  # noqa: E402
    Sset = pd.read_csv(W / 'heldout/heldout_station_set.csv'); Vh, Mh = build(); wh, _, _ = site_windows(Vh, Mh, Sset)
    Hs = pd.read_csv(W / 'r2H/H_site_windows.csv')
    for st, g in wh.groupby('station'):
        hs = Hs[Hs.station == st]
        exc_w = hs.T_time > .10
        rows.append(dict(frame='2013-2020', network=g.network.iloc[0], station=st, salinity=site_median(st, list(g.day)),
                         T_time=float(hs.T_time.max()) if exc_w.any() else float(hs.T_time.max()),
                         Pnot_12=hs.loc[exc_w, 'Pnot_12'].mean() if exc_w.any() else np.nan, Plist_12=hs.loc[~exc_w, 'Plist_12'].mean() if (~exc_w).any() else np.nan,
                         Pnot_7=hs.loc[exc_w, 'Pnot_7'].mean() if exc_w.any() else np.nan, Plist_7=hs.loc[~exc_w, 'Plist_7'].mean() if (~exc_w).any() else np.nan,
                         exceeding_any_window=bool(exc_w.any()), non_exceeding_any_window=bool((~exc_w).any())))
    S = pd.DataFrame(rows); S['venice'] = S.salinity.map(venice); S['group'] = S.venice.map(GROUP).fillna('unclassified')
    S.to_csv(OUT / 'SAL_sites.csv', index=False)
    print(S.groupby(['frame', 'venice']).size().to_string(), flush=True)
    res = []
    for fr, f in S.groupby('frame'):
        for gname, g in f[f.group != 'unclassified'].groupby('group'):
            if fr == '2013-2020':
                # held-out: a site exceeding in one window contributes FA there and FI in the other (spec s3 of the held-out
                # replication); expand to one row per role so that group_contrast's site split applies
                a = g[g.exceeding_any_window].assign(T_time=1.0); b = g[g.non_exceeding_any_window].assign(T_time=0.0)
                g = pd.concat([a, b])
            res.append(dict(frame=fr, **group_contrast(g, gname)))
    pd.DataFrame(res).to_csv(OUT / 'SAL_groups.csv', index=False)
    print(pd.DataFrame(res).to_string(index=False))
