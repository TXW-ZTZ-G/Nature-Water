"""River replication, step 2 (specification _review/freshwater_replication_spec.md, frozen in RIVERS_FREEZE.txt).
Screen (s2): approval_status 'Approved' only; any value with any qualifier excluded; 0-30 mg/l; time parsed as RFC 3339 to UTC and
shifted by the site's standard UTC offset (local standard time, daylight saving removed); exact quarter-hours; June-September;
conflicting duplicates removed (extract_E.dedup). Gridding and eligibility exactly as the frozen listing frame (extract_E2.matrix_rows:
>= 87 of 96; section_E_plan.supports: all seven hours; windows 2021-2024: >= 45 days in >= 2 summers). Clusters: states.
Per site (one window) and threshold: truth T_time (section_E_plan.truth); four-weekly (and two-weekly, weekly) schedules, every
weekday and phase start; fixed-hour samples; BINOM90 decisions (section_E_plan.decide); basis (i): insufficient starts stay in the
denominator and count in neither share. Site FA = P(not listed) if truly exceeding; site FI = P(listed) otherwise; state means; equal
state weights; BER = (mean FA + mean FI) / 2.
Step 0: evaluable only with >= 10 truly exceeding sites in >= 5 states and >= 10 non-exceeding sites (4.0 mg/l, T_time); else NOT
EVALUABLE is written and the run stops. Primary: dBER = BER(12:00) - BER(07:00), four-weekly, 4.0 mg/l; 95% state-cluster percentile
interval, B = 10,000, seed 20261201; classes: replicated / same direction, below materiality / null / reversed / inconclusive (s3).
Secondary (descriptive, s4): 3.0 and 5.0 mg/l; FA and FI at every hour; weekly and two-weekly; leave-one-state-out; censoring
sensitivity (sites with any suppression threshold removed). Losses at each step are reported. Outputs: _work/r2R/."""
import gzip, json, sys
from pathlib import Path
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[2]; W = R / '_work'; HERE = Path(__file__).parent
sys.path.insert(0, str(W))
from section_E_plan import supports, windows, schedule_days, design_samples, decide, truth  # noqa: E402
from extract_E import dedup  # noqa: E402
from extract_E2 import matrix_rows  # noqa: E402
RAW = R / '_repro/data/usgs_rivers/raw'; OUT = W / 'r2R'; OUT.mkdir(exist_ok=True)
HOURS = ['6', '7', '8', '10', '12', '14', '16']; THR = (4.0, 3.0, 5.0); CADS = (4, 2, 1)
B = 10000; SEED = 20261201


def load_site(row, man, steps):
    parts = []
    for y in str(row.summers).split(';'):
        m = man[(man.series == row.series) & (man.year == int(y)) & (man.status == 'ok')]
        if m.empty:
            steps['missing_responses'] += 1; continue
        feats = json.loads(gzip.decompress((RAW / m.file.iloc[0]).read_bytes()))['features']
        if not feats:
            continue
        d = pd.DataFrame([f['properties'] for f in feats])
        steps['values'] += len(d)
        d = d[d.approval_status == 'Approved']; steps['approved'] += len(d)
        q = d.qualifier
        d = d[q.isna() | q.astype(str).isin(['', 'None', '[]', 'nan'])]; steps['no_qualifier'] += len(d)
        d = d.assign(oxygen=pd.to_numeric(d.value, errors='coerce'))
        d = d[d.oxygen.between(0, 30)]; steps['in_range'] += len(d)
        t = pd.to_datetime(d.time, utc=True, errors='coerce') + pd.Timedelta(hours=float(row.std_offset_h))
        d = d.assign(time=t.dt.tz_localize(None)).dropna(subset=['time'])
        d = d[d.time.dt.month.between(6, 9) & (d.time.dt.year == int(y))]
        d = d[d.time.dt.minute.mod(15).eq(0) & d.time.dt.second.eq(0)]; steps['quarter_hour_in_season'] += len(d)
        parts.append(d[['time', 'oxygen']])
    if not parts:
        return None
    return pd.concat(parts).assign(station=row.site)


def build(S, man):
    steps = dict(values=0, approved=0, no_qualifier=0, in_range=0, quarter_hour_in_season=0, missing_responses=0)
    vals, meta = [], []
    for st, g in S.groupby('state'):
        frames = [f for f in (load_site(r, man, steps) for r in g.itertuples()) if f is not None]
        if not frames:
            continue
        v, m = matrix_rows(dedup(pd.concat(frames)), st)
        vals += v; meta += m
    V = np.concatenate(vals); M = pd.concat(meta, ignore_index=True)
    return V, M, steps


def listing(V, w):
    rng = np.random.default_rng(SEED); rows = []
    for (net, st), g in w.groupby(['network', 'station']):
        idx = g.index.to_numpy()
        for L in THR:
            t_time = truth(V, idx, L)[0]
            for cad in CADS:
                scheds = [schedule_days(g, cad, wd, ph) for wd in range(5) for ph in range(4)]
                rec = dict(state=net, site=st, threshold=L, cadence=cad, T_time=t_time, days=len(idx))
                for h in HOURS:
                    a = np.concatenate([decide(design_samples(V, s, h, rng), L)[0]['BINOM90'] for s in scheds])
                    rec[f'Plist_{h}'] = np.mean(a == 1); rec[f'Pnot_{h}'] = np.mean(a == 0); rec[f'Pins_{h}'] = np.mean(np.isnan(a))
                rows.append(rec)
    return pd.DataFrame(rows)


def ber(T, h, keys, idx=None):
    exc = T.T_time > .10
    fa = T[exc].groupby('state')[f'Pnot_{h}'].mean().reindex(keys).to_numpy()
    fi = T[~exc].groupby('state')[f'Plist_{h}'].mean().reindex(keys).to_numpy()
    if idx is None:
        return (np.nanmean(fa) + np.nanmean(fi)) / 2, np.nanmean(fa), np.nanmean(fi)
    FA, FI = np.nanmean(fa[idx], 1), np.nanmean(fi[idx], 1)        # deviation #1: replicate FA, FI returned (BER unchanged)
    return (FA + FI) / 2, FA, FI


def error_class(d, lo, hi):
    """Deviation #1: frozen plan s7 applied to one error (fall / rise material if |d| >= 5 pp with an interval excluding 0)."""
    if not (np.isfinite(d) and np.isfinite(lo)):
        return 'UNDEFINED'
    if d <= -.05 and hi < 0:
        return 'MATERIAL FALL'
    if d >= .05 and lo > 0:
        return 'MATERIAL RISE'
    if lo <= 0 <= hi and abs(d) < .025:
        return 'NULL'
    return 'INCONCLUSIVE'


def delta_errors(fa12, fa07, fi12, fi07, b12, b07):
    """Deviation #1 (reporting addition, 2026-11-30, before any river value was read): dFA = FA_12 - FA_07 and dFI = FI_12 - FI_07
    with 95% percentile intervals from the SAME bootstrap replicates as dBER (b12, b07: (BER, FA, FI) replicate tuples)."""
    out = {}
    for name, d, rep in (('dFA', fa12 - fa07, b12[1] - b07[1]), ('dFI', fi12 - fi07, b12[2] - b07[2])):
        rep = rep[np.isfinite(rep)]
        lo, hi = (np.quantile(rep, [.025, .975]).tolist() if len(rep) else [np.nan, np.nan])
        out.update({name: d, f'{name}_lo': lo, f'{name}_hi': hi, f'{name}_class': error_class(d, lo, hi)})
    return out


def verdict(d, lo, hi):
    if d >= .05 and lo > 0:
        return 'REPLICATED'
    if d > 0 and lo > 0:
        return 'SAME DIRECTION, BELOW MATERIALITY'
    if lo <= 0 <= hi and abs(d) < .025:
        return 'NULL'
    if d <= -.05 and hi < 0:
        return 'REVERSED'
    return 'INCONCLUSIVE'


def contrast(T, label):
    keys = sorted(T.state.unique())
    if not keys:
        return dict(analysis=label, sites=0)
    idx = np.random.default_rng(SEED).integers(0, len(keys), size=(B, len(keys)))
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        b12, fa12, fi12 = ber(T, '12', keys); b07, fa07, fi07 = ber(T, '7', keys)
        r12, r07 = ber(T, '12', keys, idx), ber(T, '7', keys, idx)
        D = r12[0] - r07[0]
        dE = delta_errors(fa12, fa07, fi12, fi07, r12, r07)
    D = D[np.isfinite(D)]
    lo, hi = (np.quantile(D, [.025, .975]).tolist() if len(D) else [np.nan, np.nan])
    exc = T.T_time > .10
    return dict(analysis=label, dBER=b12 - b07, lo=lo, hi=hi, verdict=verdict(b12 - b07, lo, hi), BER_12=b12, BER_07=b07, FA_12=fa12,
                FA_07=fa07, FI_12=fi12, FI_07=fi07, sites=int(T.site.nunique()), states=len(keys), exceeding_sites=int(exc.sum()),
                exceeding_states=int(T[exc].state.nunique()), non_exceeding_sites=int((~exc).sum()), undefined_draws=int(B - len(D)),
                **dE)


if __name__ == '__main__':
    S = pd.read_csv(HERE / 'river_sites.csv'); man = pd.read_csv(HERE / 'river_manifest.csv')
    V, M, steps = build(S, man)
    _, full = supports(V)
    w = windows(M, full, range(2021, 2025))
    support = dict(steps, sites_selected=len(S), states_selected=int(S.state.nunique()), sites_with_days=int(M.station.nunique()),
                   site_days_87=int(len(M)), site_days_seven_hours=int(full.sum()), sites_eligible=int(w.station.nunique()),
                   states_eligible=int(w.network.nunique()), responses=man.status.value_counts().to_dict())
    T = listing(V, w); T.to_csv(OUT / 'R_site_listing.csv.gz', index=False)
    P = T[(T.threshold == 4.0) & (T.cadence == 4)]
    exc = P.T_time > .10
    ev = dict(exceeding_sites=int(exc.sum()), exceeding_states=int(P[exc].state.nunique()), non_exceeding_sites=int((~exc).sum()))
    ev['evaluable'] = ev['exceeding_sites'] >= 10 and ev['exceeding_states'] >= 5 and ev['non_exceeding_sites'] >= 10
    json.dump(dict(support=support, evaluability=ev), open(OUT / 'R_support_evaluability.json', 'w'), indent=1, default=int)
    print('SUPPORT', support); print('EVALUABILITY', ev, flush=True)
    if not ev['evaluable']:
        print('NOT EVALUABLE: the specification\'s floor is not met; no contrast is reported.'); sys.exit(0)
    prim = contrast(P, 'primary: 4.0 mg/l, four-weekly'); json.dump(prim, open(OUT / 'R_primary.json', 'w'), indent=1, default=float)
    print('PRIMARY', json.dumps(prim, default=float, indent=1), flush=True)
    sec = []
    for L in (3.0, 5.0):
        sec.append(contrast(T[(T.threshold == L) & (T.cadence == 4)], f'{L} mg/l, four-weekly'))
    for cad in (2, 1):
        sec.append(contrast(T[(T.threshold == 4.0) & (T.cadence == cad)], f'4.0 mg/l, cadence {cad} weeks'))
    for st in sorted(P.state.unique()):
        sec.append(contrast(P[P.state != st], f'leave out {st}'))
    nos = set(S.loc[~S.suppression_any.astype(bool), 'site'])
    sec.append(contrast(P[P.site.isin(nos)], 'censoring sensitivity: no suppression threshold'))
    pd.DataFrame(sec).to_csv(OUT / 'R_secondary.csv', index=False)
    keys = sorted(P.state.unique())
    pd.DataFrame([dict(hour=h, BER=ber(P, h, keys)[0], FA=ber(P, h, keys)[1], FI=ber(P, h, keys)[2]) for h in HOURS]).to_csv(OUT / 'R_fa_fi_by_hour.csv', index=False)
    print('secondary written', len(sec))
