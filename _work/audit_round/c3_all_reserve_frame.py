"""C3 (audit round, 2026-12-03; post hoc sensitivity). The primary listing analysis re-run on all 25 reserves outside the
set-asides ('independent coastal' scope) instead of the 20-reserve frame, 2021-2024.

Same pipeline as the primary run, by import, unchanged:
  days      extract_E2.matrix_rows and extract_E.dedup on the accepted records of _repro/data/validation_nerrs/accepted/
            (primary, retained-location stations; 0-30 mg/l; on the quarter-hour; days with >= 87 of 96 valid quarter-hours);
  sites     section_E_plan.supports (readings at 06, 07, 08, 10, 12, 14, 16 h) and .windows (>= 45 such days in >= 2 summers);
  truth     section_E_plan.truth (share of valid quarter-hours below 4.0 mg/l on the window's eligible days > 0.10);
  schedules section_E_plan.schedule_days (Monday-Friday x 4 start weeks, four-weekly), design_samples ('7', '12'), decide (BINOM90);
  contrast  section_E_contrasts.paired (reserve-cluster bootstrap, B = 10,000, fresh default_rng(20261129), first draw).
Check: the same code on the 20-reserve frame must reproduce r2E/E_primary_contrasts.json (asserted).
No download; reads only local files. Output: _work/r2AUD/C3_all_reserve_frame.json and C3_sites.csv."""
import json, sys, importlib
from pathlib import Path
import numpy as np, pandas as pd

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
W = Path(__file__).resolve().parents[2] / '_work'; REPRO = W.parent / '_repro'
sys.path.insert(0, str(W))
import extract_E2 as X2                         # noqa: E402
from extract_E import dedup                      # noqa: E402
import section_E_plan as P                       # noqa: E402

cov = pd.read_csv(REPRO / 'results/validation_nerrs_coverage.csv')
indep = sorted(cov.loc[cov.scope.eq('independent coastal'), 'reserve'].unique())
frame20 = sorted(cov.loc[cov.scope.eq('independent coastal') & cov.stations.ge(3), 'reserve'].unique())
assert len(indep) == 25 and len(frame20) == 20
loc = pd.read_csv(REPRO / 'data/validation_nerrs/station_locations.csv')


def days_for(codes):
    keep = loc.loc[loc.isswmp.eq('p') & loc.retained_location & loc.nerr_site_id.isin(codes)]
    names = keep.set_index('station_code').network
    vals, meta, missing = [], [], []
    for code in codes:
        f_ = REPRO / f'data/validation_nerrs/accepted/{code}.csv.gz'
        if not f_.exists():
            missing.append(code); continue
        f = pd.read_csv(f_, parse_dates=['time'])
        f = f.loc[f.station.isin(names.index) & f.oxygen.between(0, 30) & f.time.dt.minute.mod(15).eq(0)]
        if len(f):
            v, m = X2.matrix_rows(dedup(f), names.loc[f.station.iat[0]])
            vals += v; meta += m
    V = np.concatenate(vals); M = pd.concat(meta, ignore_index=True)
    M['day'] = pd.to_datetime(M.day)
    return V, M, missing


def listing(V, M, L=4.0, cad=4):
    orig, full = P.supports(V)
    wins = P.windows(M, full, range(2021, 2025))
    rows = []
    for (net, st), w in wins.groupby(['network', 'station']):
        idx = w.index.to_numpy()
        t_time = P.truth(V, idx, L)[0]
        scheds = [P.schedule_days(w, cad, wd, ph) for wd in range(5) for ph in range(4)]
        for design in ('7', '12'):
            acc, ns = [], []
            for s in scheds:
                X = P.design_samples(V, s, design, None)
                d, _ = P.decide(X, L)
                acc.append(d['BINOM90']); ns.append(X.shape[1])
            a = np.concatenate(acc)
            rows.append(dict(cohort='SWMP reserves', network=net, station=st, threshold=L, cadence=cad, design=design, T_time=t_time,
                             days=len(idx), summers=w.year.nunique(), mean_n=np.mean(ns),
                             Plist_BINOM90=np.mean(a == 1), Pnot_BINOM90=np.mean(a == 0), Pins_BINOM90=np.mean(np.isnan(a))))
    return pd.DataFrame(rows)


def contrast(T):
    import section_E_contrasts as EC
    EC = importlib.reload(EC)                    # fresh default_rng(20261129): the primary contrast is its first draw
    r = EC.paired(T[T.design == '12'], T[T.design == '7'], 'BINOM90', 'BINOM90')
    imp = T[(T.design == '7') & (T.T_time > .10)]
    share = lambda d, col: float(d.groupby('network')[col].mean().mean())          # reserve-weighted (sites within reserve, then reserves)
    i7, i12 = imp, T[(T.design == '12') & (T.T_time > .10)]
    r.update(listed_impaired_07=share(i7, 'Plist_BINOM90'), listed_impaired_12=share(i12, 'Plist_BINOM90'),
             not_assessable_impaired_07=share(i7, 'Pins_BINOM90'), not_assessable_impaired_12=share(i12, 'Pins_BINOM90'),
             sites=int(T.station.nunique()), reserves=int(T.network.nunique()), impaired_sites=int(imp.station.nunique()),
             impaired_reserves=int(imp.network.nunique()), median_mean_n_4wk_12=float(T[T.design == '12'].mean_n.median()))
    return r


# 1. check: the same code on the 20-reserve frame reproduces the primary run
V20, M20, _ = days_for(frame20)
T20 = listing(V20, M20)
c20 = contrast(T20)
E = json.load(open(W / 'r2E/E_primary_contrasts.json'))['SWMP reserves']['contrast1_hour_BINOM90_12_vs_07']
for k in ('dBER', 'dBER_lo', 'dBER_hi', 'FA_a', 'FA_b', 'FI_a', 'FI_b'):
    assert abs(c20[k] - float(E[k])) < 1e-12, (k, c20[k], E[k])
assert c20['sites'] == 77 and c20['reserves'] == 20
print('20-reserve frame reproduces r2E/E_primary_contrasts.json:', round(c20['dBER'], 6), round(c20['dBER_lo'], 6), round(c20['dBER_hi'], 6))

# 2. all 25 reserves
V25, M25, missing = days_for(indep)
T25 = listing(V25, M25)
c25 = contrast(T25)
added = T25[(T25.design == '7') & ~T25.network.isin(T20.network.unique())]
by_res = added.groupby('network').agg(sites=('station', 'nunique'), impaired=('T_time', lambda x: int((x > .10).sum())))
eligible_res = sorted(T25.network.unique())
no_site = [c for c in indep if c not in missing and loc.loc[loc.nerr_site_id.eq(c), 'network'].iat[0] not in eligible_res]
out = dict(status='post hoc (audit round, 2026-12-03)',
           description='primary listing analysis (4.0 mg/l, four-weekly, binomial 90%, Monday-Friday x 4 start weeks, 07:00 vs 12:00) on all 25 '
                       'reserves outside the set-asides, 2021-2024; reserve-cluster bootstrap B = 10,000, seed 20261129 (first draw)',
           reserves_in_scope=indep, reserves_without_accepted_file=missing, reserves_without_eligible_site=no_site,
           added_reserves=by_res.reset_index().to_dict('records'),
           **{k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in c25.items()})
out['FA07'], out['FA12'], out['FI07'], out['FI12'] = out['FA_b'], out['FA_a'], out['FI_b'], out['FI_a']
json.dump(out, open(W / 'r2AUD/C3_all_reserve_frame.json', 'w', encoding='utf8'), indent=1, default=str)
T25.to_csv(W / 'r2AUD/C3_sites.csv', index=False)
for k in ('sites', 'reserves', 'impaired_sites', 'impaired_reserves', 'FA07', 'FA12', 'FI07', 'FI12', 'listed_impaired_07', 'listed_impaired_12',
          'not_assessable_impaired_07', 'not_assessable_impaired_12', 'dBER', 'dBER_lo', 'dBER_hi', 'clusters', 'median_mean_n_4wk_12'):
    print(k, out[k])
print('added', out['added_reserves'], '| no accepted file', missing, '| no eligible site', no_site)
