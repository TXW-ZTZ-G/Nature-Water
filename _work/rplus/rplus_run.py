"""Specification R+ (_review/river_deepening_spec.md; hashed with this file in RPLUS_FREEZE.txt before any outcome).

Usage:  python rplus_run.py a | b
(a) Mechanism. Pre-window diel range R per gauge from June-September 2019-2020 (rplus_download.py raw_pre), built with the frozen river
    frame code unchanged (rivers_run.load_site / build: Approved, unqualified, 0-30 mg/l, local standard time, quarter-hours,
    June-September; extract_E2.matrix_rows >= 87 of 96; section_E_plan.supports: all seven hours). Day range = max - min of the
    day's valid quarter-hours; R = median over eligible days; >= 30 eligible days required, else "no pre-window record" (counted).
    Secondary measure: drainage area (rplus/drainage_area.csv); missing counted.
    Units: truly exceeding gauges of the frozen primary (r2R/R_site_listing.csv.gz, 4.0 mg/l, four-weekly; T_time > 0.10) with the
    measure. Terciles among units, by sorted value: tercile 1 if value <= v[ceil(n/3)], 2 if <= v[ceil(2n/3)], else 3 (ties to the
    lower tercile). Per tercile dFA = mean over states of the state mean over its units of (Pnot_12 - Pnot_7) (basis i, as frozen).
    Contrast = dFA(tercile 3) - dFA(tercile 1); state-cluster bootstrap B = 10,000, seed 20261211 (states with units resampled).
    Floor: >= 8 units in >= 4 states per tercile. Classes signed in the predicted direction (R: +; drainage area: -): monotone,
    material / material, not monotone / null / reversed / inconclusive (spec (a)). Descriptive: Spearman rho(R, site dFA) among units;
    the same tercile table for FI(07) - FI(12) = Plist_7 - Plist_12 among non-exceeding gauges with the measure.
(b) Consequence, missing part. Gauges in jurisdictions without a usable clock (r2Q/Q_replay_skipped_rivers.csv) are replayed with B's
    national equal-weight mixture (row mean of r2Q/Q_clock_distributions.csv, 38 states after B deviation 1) by clock_run.replay_site
    unchanged (200 draws per start, nearest valid quarter-hour within +-30 min, BINOM90, basis i), on the same frame as B's river
    replay (rivers_run.build, supports, windows 2021-2024). Replay generator seeded 20261212; bootstrap generator seeded 20261212
    (separate), B = 2,000. Reported: FA under the state clock (r2Q/Q_replay_sites_rivers.csv, B frozen), FA under the national
    mixture for the remaining gauges, the combined FA (site then state weighted) with its interval, FA at 07:00 and 12:00 on the same
    gauges, and counts. Descriptive; no class.
Outputs: _work/r2U/."""
import hashlib, json, math, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

R = Path(__file__).resolve().parents[2]; W = R / '_work'; HERE = Path(__file__).parent
for p in (W, W / 'rivers', W / 'clock'):
    sys.path.insert(0, str(p))
OUT = W / 'r2U'; L = 4.0
FROZEN = ('_review/river_deepening_spec.md', '_work/rplus/rplus_run.py', '_work/rplus/rplus_download.py')


def check_freeze():
    """Hash check against the pre-specification record; not applied in this public copy (see README)."""


def listing():
    T = pd.read_csv(W / 'r2R/R_site_listing.csv.gz')
    return T[(T.threshold == 4.0) & (T.cadence == 4)].set_index('site')


# ------------------------------------------------------------------ (a)
def diel_ranges():
    import rivers_run as RR
    from section_E_plan import supports
    man = pd.read_csv(HERE / 'rplus_manifest.csv')
    man = man[man.status == 'ok'][['series', 'year', 'status', 'file']].copy(); man['year'] = man.year.astype(int)
    S = pd.read_csv(W / 'rivers/river_sites.csv'); S = S[S.site.isin(listing().index)].copy(); S['summers'] = '2019;2020'
    RR.RAW = R / '_repro/data/usgs_rivers/raw_pre'                          # same loader, pre-window raw folder
    V, M, steps = RR.build(S, man); _, full = supports(V)
    assert M.day.dt.year.isin([2019, 2020]).all(), 'pre-window frame holds a day outside 2019-2020'
    rng_ = np.nanmax(V, 1) - np.nanmin(V, 1)
    D = pd.DataFrame(dict(site=M.station, day=M.day, r=rng_))[full]
    g = D.groupby('site').r.agg(['median', 'size']).rename(columns={'median': 'R', 'size': 'eligible_days'})
    out = pd.DataFrame(index=listing().index).join(g)
    out['eligible_days'] = out.eligible_days.fillna(0).astype(int)
    out.loc[out.eligible_days < 30, 'R'] = np.nan
    return out, steps


def terciles(v):
    s = np.sort(v); n = len(s)
    q1, q2 = s[math.ceil(n / 3) - 1], s[math.ceil(2 * n / 3) - 1]
    return np.where(v <= q1, 1, np.where(v <= q2, 2, 3))


def tercile_table(U, val_col, err, sign, seed):
    """U: units with state, val_col, err (site-level difference). Returns dict."""
    U = U.dropna(subset=[val_col]).copy(); U['t'] = terciles(U[val_col].to_numpy())
    keys = sorted(U.state.unique()); idx = np.random.default_rng(seed).integers(0, len(keys), size=(10000, len(keys)))
    per, reps = {}, {}
    for t in (1, 2, 3):
        Ut = U[U.t == t]; sv = Ut.groupby('state')[err].mean().reindex(keys).to_numpy(float)
        with np.errstate(all='ignore'):
            reps[t] = np.nanmean(sv[idx], 1)
        rt = reps[t][np.isfinite(reps[t])]                                   # deviation 1 (reporting addition): per-tercile 95% interval
        per[t] = dict(units=len(Ut), states=int(Ut.state.nunique()), value_range=[float(Ut[val_col].min()), float(Ut[val_col].max())],
                      d=float(np.nanmean(sv)), lo=float(np.quantile(rt, .025)), hi=float(np.quantile(rt, .975)), undefined=int(10000 - len(rt)))
    floor = all(per[t]['units'] >= 8 and per[t]['states'] >= 4 for t in (1, 2, 3))
    c = per[3]['d'] - per[1]['d']; r = reps[3] - reps[1]; r = r[np.isfinite(r)]
    lo, hi = np.quantile(r, [.025, .975]).tolist()
    sc, slo, shi = sign * c, *sorted([sign * lo, sign * hi])
    ordered = (sign * per[1]['d'] <= sign * per[2]['d'] <= sign * per[3]['d'])
    if not floor:
        cls = 'NOT EVALUABLE'
    elif sc >= .05 and slo > 0:
        cls = 'MONOTONE, MATERIAL' if ordered else 'MATERIAL, NOT MONOTONE'
    elif slo <= 0 <= shi and abs(sc) < .025:
        cls = 'NULL'
    elif sc <= -.05 and shi < 0:
        cls = 'REVERSED'
    else:
        cls = 'INCONCLUSIVE'
    rho = stats.spearmanr(U[val_col], U[err])
    return dict(units=len(U), states=len(keys), terciles=per, contrast=c, lo=lo, hi=hi, undefined=int(10000 - len(r)), floor=floor,
                cls=cls, spearman_rho_descriptive=float(rho.statistic))   # deviation 1: no p-value is reported


def run_a():
    T = listing(); Rr, steps = diel_ranges()
    da = pd.read_csv(HERE / 'drainage_area.csv').set_index('site').drainage_area
    T = T.join(Rr).join(da)
    T['R'] = T['R'].astype(float).round(2)   # deviation 1 (compliance): float32 noise made equal ranges compare unequal; 0.01 mg/l restores the tie rule
    T['dFA_site'] = T.Pnot_12 - T.Pnot_7; T['dFI_site'] = T.Plist_7 - T.Plist_12
    exc = T.T_time > .10; U = T[exc].reset_index(); N = T[~exc].reset_index()
    res = dict(pre_window_build=steps, gauges=len(T), exceeding=int(exc.sum()),
               no_pre_window_record=dict(exceeding=int(U.R.isna().sum()), non_exceeding=int(N.R.isna().sum())),
               no_drainage_area=dict(exceeding=int(U.drainage_area.isna().sum()), non_exceeding=int(N.drainage_area.isna().sum())))
    res['R_primary'] = tercile_table(U, 'R', 'dFA_site', +1, 20261211)
    res['drainage_secondary'] = tercile_table(U, 'drainage_area', 'dFA_site', -1, 20261211)
    res['R_FI_non_exceeding_descriptive'] = tercile_table(N, 'R', 'dFI_site', +1, 20261211)
    T.reset_index()[['site', 'state', 'T_time', 'R', 'eligible_days', 'drainage_area', 'dFA_site', 'dFI_site']].to_csv(OUT / 'U_a_sites.csv', index=False)
    return res


# ------------------------------------------------------------------ (b)
def run_b():
    import clock_run as Q
    import rivers_run as RR
    from section_E_plan import supports, windows, truth
    skipped = pd.read_csv(W / 'r2Q/Q_replay_skipped_rivers.csv'); B_sites = pd.read_csv(W / 'r2Q/Q_replay_sites_rivers.csv')
    dist = pd.read_csv(W / 'r2Q/Q_clock_distributions.csv', index_col=0)
    nat = dist.mean(1).to_numpy(); nat = nat / nat.sum()
    S = pd.read_csv(W / 'rivers/river_sites.csv'); man = pd.read_csv(W / 'rivers/river_manifest.csv')
    V, M, _ = RR.build(S, man); _, full = supports(V); w = windows(M, full, range(2021, 2025))
    w = w.rename(columns={'network': 'cluster', 'station': 'site'})
    Rl = listing(); rng = np.random.default_rng(20261212); rows = []
    for st in sorted(skipped.site):
        g = w[w.site == st].assign(year=lambda d: d.day.dt.year)
        pl, pn, pi = Q.replay_site(V, g, nat, rng)
        rows.append(dict(cluster=g.cluster.iloc[0], site=st, T_time=truth(V, g.index.to_numpy(), L)[0], Plist_agency=pl, Pnot_agency=pn,
                         Pins_agency=pi, Plist_7=Rl.loc[st, 'Plist_7'], Pnot_7=Rl.loc[st, 'Pnot_7'], Plist_12=Rl.loc[st, 'Plist_12'],
                         Pnot_12=Rl.loc[st, 'Pnot_12'], clock='national'))
    Nt = pd.DataFrame(rows)
    Bt = B_sites.assign(clock='state')[['cluster', 'site', 'T_time', 'Plist_agency', 'Pnot_agency', 'Pins_agency', 'Plist_7', 'Pnot_7',
                                        'Plist_12', 'Pnot_12', 'clock']]
    C = pd.concat([Bt, Nt], ignore_index=True); exc = C.T_time > .10
    keys = sorted(C.cluster.unique()); idx = np.random.default_rng(20261212).integers(0, len(keys), size=(2000, len(keys)))

    def fa(col, m):
        sv = C[m & exc].groupby('cluster')[col].mean().reindex(keys).to_numpy(float)
        with np.errstate(all='ignore'):
            r = np.nanmean(sv[idx], 1)
        r = r[np.isfinite(r)]
        return dict(FA=float(np.nanmean(sv)), lo=float(np.quantile(r, .025)), hi=float(np.quantile(r, .975)),
                    gauges=int((m & exc).sum()), states=int(C[m & exc].cluster.nunique()))
    allm = pd.Series(True, index=C.index)
    res = dict(state_clock=fa('Pnot_agency', C.clock == 'state'), national_clock=fa('Pnot_agency', C.clock == 'national'),
               combined=fa('Pnot_agency', allm), combined_at_07=fa('Pnot_7', allm), combined_at_12=fa('Pnot_12', allm),
               gauges=dict(state_clock=int((C.clock == 'state').sum()), national_clock=int((C.clock == 'national').sum()),
                           states_state_clock=int(C[C.clock == 'state'].cluster.nunique()),
                           states_national_clock=int(C[C.clock == 'national'].cluster.nunique())))
    C.to_csv(OUT / 'U_b_sites.csv', index=False)
    return res


if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else ''
    if which not in ('a', 'b'):
        sys.exit(__doc__)
    check_freeze(); OUT.mkdir(exist_ok=True)
    res = run_a() if which == 'a' else run_b()
    json.dump(res, open(OUT / f'U_{which}.json', 'w'), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))
