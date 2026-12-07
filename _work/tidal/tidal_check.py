"""Tidal-stage check, step 2: analysis exactly as _review/tidal_check_spec.md (exploratory, post hoc). Hashed with the
specification in _work/tidal/TIDAL_FREEZE.txt before any stage series beyond the five-station probe was analysed.

Frame: the listing frame (77 sites; common-support days with valid 07:00 and 12:00 oxygen), from section_E_plan.
Stage series: per site the highest-precedence parameter (cDepth, cLevel, Depth, Level) with admissible values in any of its
summers (authenticated; flag 0, or flag 3 = "Calculated data: non-vented depth/level sensor correction for changes in barometric
pressure", CDMO QAQC page, quoted before the hash); quarter-hour grid, local standard time (same export as the oxygen series).
Stage of each 07:00 and 12:00 reading: window +-6.25 h (51 quarter-hours), >= 46 valid values, range >= RANGE m; position
p = (d_t - min)/(max - min); direction = sign(d(t+30 min) - d(t-30 min)); four stages RL, RU, FU, FL (rising/falling x
lower/upper at p = 0.5); a zero or undefined difference leaves the stage undefined; a day is kept only if both readings have a
stage. Sites with median window range < RANGE are excluded.
Per site and threshold L: D_unstrat = p07 - p12 on kept days; D_strat = sum_s w_s (p07,s - p12,s), w_s = pooled share of
readings in stage s at both hours; a stage needs >= 5 readings at each hour (others dropped, weights renormalised); a site needs
>= 2 stages. Aggregation: sites -> reserve mean -> mean over reserves. Reserve-cluster bootstrap (sites intact), B = 10,000,
seed 20261125; D_strat, D_unstrat and R = D_strat / D_unstrat on the same resamples; 95% percentile intervals.
Verdict at 4.0 mg/L per the specification. Sensitivities: RANGE 0.05 and 0.20 m; two-stage definitions; flag 3 excluded.
Secondary: total-variation distance between 07:00 and 12:00 stage distributions per schedule (four-weekly, two-weekly, weekly),
13 random dates (1,000 draws) and all eligible days; and each hour's visit readings against that site's all-days distribution at
that hour; reserve-weighted median and IQR.
Outputs: _work/r2T/."""
import gzip, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[2]; W = R / '_work'; T = R / '_repro/data/validation_nerrs/tide'; OUT = W / 'r2T'; OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(W))
from section_E_plan import load, supports, windows, schedule_days  # noqa: E402
PARAMS = ['cDepth', 'cLevel', 'Depth', 'Level']
THR = [4.0, 2.0, 3.2, 5.0]
B = 10000; SEED = 20261125
STAGES4 = ['RL', 'RU', 'FU', 'FL']


def flag_of(f):
    m = re.match(r'\s*<?\s*(-?\d+)', str(f))
    return int(m.group(1)) if m else None


def series(code, years, flags):
    """quarter-hour stage series (LST) for one site, its chosen parameter, or (None, None)."""
    man = pd.read_csv(W / 'tidal/tide_manifest.csv')
    m = man[(man.station == code) & (man.admissible > 0)]
    if m.empty:
        return None, None
    param = min(m.parameter, key=PARAMS.index)
    parts = []
    for y in years:
        f = T / f'{code}.{param}.{y}.json.gz'
        if not f.exists():
            continue
        rows = json.loads(gzip.decompress(f.read_bytes())).get('data') or []
        if not rows:
            continue
        d = pd.DataFrame(rows)
        t = pd.to_datetime(d['d'], format='%B, %d %Y %H:%M:%S', errors='coerce')
        v = pd.to_numeric(d['v'], errors='coerce')
        ok = d['q'].eq('A') & d['f'].map(flag_of).isin(flags) & v.notna() & t.notna() & t.dt.minute.mod(15).eq(0) & t.dt.second.eq(0)
        s = pd.Series(v[ok].to_numpy(), index=t[ok]).groupby(level=0).agg(['min', 'max'])
        s = s.loc[s['min'].eq(s['max']), 'min']          # conflicting duplicates removed, as for oxygen
        parts.append(s)
    if not parts:
        return None, param
    s = pd.concat(parts).sort_index()
    if s.empty:                                          # DEVIATION 1 (crash guard; no estimate changes)
        return None, param
    idx = pd.date_range(s.index.min().floor('D'), s.index.max().ceil('D'), freq='15min')
    return s.reindex(idx), param


def stage_at(s, t, rng_min):
    """stage label of the reading at time t, or None; also the window range."""
    i = s.index.get_indexer([t])[0]
    if i < 25 or i + 25 >= len(s):
        return None, np.nan
    win = s.iloc[i - 25:i + 26].to_numpy()
    ok = np.isfinite(win)
    if ok.sum() < 46:
        return None, np.nan
    lo, hi = np.nanmin(win), np.nanmax(win); rg = hi - lo
    dt, a, b = s.iloc[i], s.iloc[i + 2], s.iloc[i - 2]
    if rg < rng_min or not (np.isfinite(dt) and np.isfinite(a) and np.isfinite(b)) or a == b:
        return None, rg
    p = (dt - lo) / rg
    rising = a > b
    return ('R' if rising else 'F') + ('U' if p >= .5 else 'L'), rg


def collapse(stage, mode):
    if stage is None or mode == 'four':
        return stage
    return stage[0] if mode == 'risefall' else stage[1]


def site_effects(days, L, mode):
    """days: DataFrame with s07, s12, o07, o12 (kept days only). Returns D_unstrat, D_strat or None."""
    low07, low12 = (days.o07 < L).to_numpy(float), (days.o12 < L).to_numpy(float)
    d_un = low07.mean() - low12.mean()
    s07 = days.s07.map(lambda x: collapse(x, mode)); s12 = days.s12.map(lambda x: collapse(x, mode))
    labs = sorted(set(s07) | set(s12))
    keep, wts, diffs = [], [], []
    for lab in labs:
        m7, m12 = (s07 == lab).to_numpy(), (s12 == lab).to_numpy()
        if m7.sum() >= 5 and m12.sum() >= 5:
            keep.append(lab); wts.append(m7.sum() + m12.sum()); diffs.append(low07[m7].mean() - low12[m12].mean())
    if len(keep) < 2:
        return d_un, None, dict(zip(labs, [np.nan] * len(labs)))
    wts = np.array(wts, float) / np.sum(wts)
    return d_un, float(np.dot(wts, diffs)), dict(zip(keep, diffs))


def reserve_boot(df, rng):
    """df: per-site rows with network, d_un, d_st. Reserve-weighted estimates and cluster bootstrap."""
    per = df.groupby('network')[['d_un', 'd_st']].mean()
    est_un, est_st = per.d_un.mean(), per.d_st.mean()
    nets = per.index.to_numpy(); P = per.to_numpy()
    pick = rng.integers(0, len(nets), (B, len(nets)))
    sims = P[pick].mean(1)                     # (B, 2) sites intact within reserve: reserve means resampled
    r = sims[:, 1] / sims[:, 0]
    q = lambda x: tuple(np.quantile(x, [.025, .975]))
    return dict(reserves=len(nets), sites=len(df), D_unstrat=est_un, D_unstrat_lo=q(sims[:, 0])[0], D_unstrat_hi=q(sims[:, 0])[1],
                D_strat=est_st, D_strat_lo=q(sims[:, 1])[0], D_strat_hi=q(sims[:, 1])[1],
                R=est_st / est_un if est_un != 0 else np.nan, R_lo=q(r)[0], R_hi=q(r)[1])


def verdict(r, n_sites_frame=77, n_res_frame=20):
    evaluable = (r['D_unstrat_lo'] > 0 or r['D_unstrat_hi'] < 0) and r['reserves'] >= 5
    if not evaluable:
        v = 'NOT EVALUABLE'
    elif (r['D_strat_lo'] > 0 or r['D_strat_hi'] < 0) and r['R'] >= .5:
        v = 'PERSISTS'
    elif (r['D_strat_lo'] <= 0 <= r['D_strat_hi']) and r['R'] < .25:
        v = 'DOES NOT PERSIST'
    else:
        v = 'UNRESOLVED'
    limited = r['sites'] < 39 or r['reserves'] < 10
    return v, limited


def tv(a, b, labs):
    pa = np.array([np.mean(np.array(a) == l) for l in labs]); pb = np.array([np.mean(np.array(b) == l) for l in labs])
    return .5 * np.abs(pa - pb).sum()


def run(rng_min=.10, flags=(0, 3), tag='primary'):
    V, meta = load('swmp'); _, full = supports(V); w = windows(meta, full, range(2021, 2025))
    w = w.assign(o07=V[w.index.to_numpy(), 28], o12=V[w.index.to_numpy(), 48])
    sites, cover, balance = [], [], []
    rng = np.random.default_rng(SEED)
    for (net, st), g in w.groupby(['network', 'station']):
        s, param = series(st, sorted(g.year.unique()), flags)
        rec = dict(network=net, station=st, parameter=param, days=len(g))
        if s is None:
            cover.append(dict(rec, status='no stage series')); continue
        st07, st12, rg = [], [], []
        for day in g.day:
            a, r1 = stage_at(s, day + pd.Timedelta(hours=7), rng_min)
            b, r2 = stage_at(s, day + pd.Timedelta(hours=12), rng_min)
            st07.append(a); st12.append(b); rg += [r1, r2]
        g = g.assign(s07=st07, s12=st12)
        med_rg = np.nanmedian(rg) if np.isfinite(rg).any() else np.nan
        undefined = float(np.mean([x is None for x in st07 + st12]))
        if not np.isfinite(med_rg) or med_rg < rng_min:
            cover.append(dict(rec, status=f'median window range < {rng_min} m', median_range=med_rg, undefined_share=undefined)); continue
        kept = g[g.s07.notna() & g.s12.notna()]
        yrs_with = sorted(pd.DatetimeIndex(s.dropna().index).year.unique())   # DEVIATION 3 (reporting): summers lost to precedence
        lost = [int(y) for y in sorted(g.year.unique()) if y not in yrs_with]
        n_stages = site_effects(kept, 4.0, 'four')[1] is not None if len(kept) else False   # DEVIATION 4 (reporting)
        cover.append(dict(rec, status='used' if n_stages else 'fewer than 2 stages (4.0 mg/L)', median_range=med_rg,
                          undefined_share=undefined, kept_days=len(kept), summers_lost=';'.join(map(str, lost))))
        for mode in ('four', 'risefall', 'upperlower'):
            for L in THR:
                d_un, d_st, per_stage = site_effects(kept, L, mode)
                sites.append(dict(network=net, station=st, mode=mode, threshold=L, d_un=d_un, d_st=d_st, kept_days=len(kept),
                                  **{f'diff_{k}': v for k, v in per_stage.items()}))
        if tag == 'primary':   # secondary: stage balance
            labs = STAGES4
            allday07, allday12 = list(g.s07.dropna()), list(g.s12.dropna())
            for cad in (4, 2, 1):
                for wd in range(5):
                    for ph in range(4):
                        sd = schedule_days(g, cad, wd, ph); k = sd[sd.s07.notna() & sd.s12.notna()]
                        if len(k) >= 5:
                            balance.append(dict(network=net, station=st, design=f'{cad}wk', tv_07_12=tv(k.s07, k.s12, labs),
                                                tv_07_all=tv(k.s07, allday07, labs), tv_12_all=tv(k.s12, allday12, labs)))
            kk = g[g.s07.notna() & g.s12.notna()]
            for _ in range(1000):
                if len(kk) < 13:
                    break
                k = kk.iloc[rng.choice(len(kk), 13, replace=False)]
                balance.append(dict(network=net, station=st, design='random13', tv_07_12=tv(k.s07, k.s12, labs),
                                    tv_07_all=tv(k.s07, allday07, labs), tv_12_all=tv(k.s12, allday12, labs)))
            balance.append(dict(network=net, station=st, design='all days', tv_07_12=tv(kk.s07, kk.s12, labs), tv_07_all=0.0, tv_12_all=0.0))
    S = pd.DataFrame(sites); C = pd.DataFrame(cover)
    C.to_csv(OUT / f'T_coverage_{tag}.csv', index=False); S.to_csv(OUT / f'T_site_effects_{tag}.csv', index=False)
    if S.empty:                                          # DEVIATION 2 (crash guard; no estimate changes)
        Rz = pd.DataFrame([dict(tag=tag, mode='four', threshold=4.0, verdict='(no usable sites)', sites=0, reserves=0)])
        Rz.to_csv(OUT / f'T_results_{tag}.csv', index=False)
        return Rz, C
    res = []
    for mode in ('four', 'risefall', 'upperlower'):
        for L in THR:
            d = S[(S['mode'] == mode) & (S.threshold == L) & S.d_st.notna()]
            if d.empty:
                continue
            r = reserve_boot(d, np.random.default_rng(SEED))
            v, lim = verdict(r) if (mode == 'four' and L == 4.0 and tag == 'primary') else ('(no verdict)', r['sites'] < 39 or r['reserves'] < 10)
            res.append(dict(tag=tag, mode=mode, threshold=L, verdict=v, limited_coverage=lim, **r))
    Rz = pd.DataFrame(res); Rz.to_csv(OUT / f'T_results_{tag}.csv', index=False)
    if tag == 'primary' and balance:
        Bz = pd.DataFrame(balance)
        per = Bz.groupby(['design', 'network'])[['tv_07_12', 'tv_07_all', 'tv_12_all']].median()
        summ = per.groupby(level=0).agg(['median', lambda x: x.quantile(.25), lambda x: x.quantile(.75)])
        summ.columns = [f'{a}_{b}' for a, b in summ.columns]
        summ.to_csv(OUT / 'T_balance_summary.csv')
        # per-stage differences, reserve-weighted, four stages, all thresholds
        d4 = S[S['mode'] == 'four']
        st_cols = [c for c in d4.columns if c.startswith('diff_')]
        d4.groupby(['threshold', 'network'])[st_cols].mean().groupby(level=0).mean().to_csv(OUT / 'T_per_stage_differences.csv')
    return Rz, C


if __name__ == '__main__':
    out = [run()[0], run(rng_min=.05, tag='range0.05')[0], run(rng_min=.20, tag='range0.20')[0], run(flags=(0,), tag='flag0only')[0]]
    A = pd.concat(out, ignore_index=True); A.to_csv(OUT / 'T_results_all.csv', index=False)
    pd.set_option('display.width', 250)
    print(A.round(4).to_string(index=False))
    C = pd.read_csv(OUT / 'T_coverage_primary.csv'); print(C.status.value_counts().to_string()); print(C.groupby('status').network.unique().to_string())
