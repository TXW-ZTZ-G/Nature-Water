"""Solution protocol (_review/solution_protocol.md, SHA 31c6c3b8...), candidates (b1) and (b2): the estimator form fixed
and logged, with the applicable guards, before computing.

Usage:  python candidate_b.py development | reverse

Estimator: each grab reading x_i at hour h becomes p_i, an estimate of the share of THAT DAY below L = 4.0; a schedule start's
estimate is the mean of p_i over its n grabs.
- (b1) network curve: p_i = g_h(x_i), g_h = isotonic regression (non-increasing in x) of the day's share of valid quarter-hours
  below L on the day's reading at hour h, fitted on the full-support calibration days (other period) of all reserves except the
  test reserve (cross-fitted per test reserve; development: 2017-2020 days; reverse: 2021-2024 days).
- (b2) site shape: from each of the site's 20 deployment draws of D = 14 days (specification A's draws, other period),
  s(t) = mean over the draw's days of (V_d(t) - mean_t V_d); p_i = share over t (finite s) of [x_i - s(h) + s(t) < L].
  Site P(list) = mean over the 20 draws and the 20 starts. No admissible deployment -> (b1) for that site (fallback, counted).
Rules: plain = list if mean p > 0.10 (n = 0: not listed); controlled = list if n >= 10 and the one-sided 90% t lower limit of the
mean (mean - t_{0.90, n-1} sd / sqrt(n)) exceeds 0.10; n < 10 insufficient = not listed (basis iii).
Settings (8): {b1, b2} x {plain, controlled} x {12:00, 07:00}; four-weekly; 4.0 mg/l; the same 20 weekday x phase starts per site
as the comparators. Comparison, site set, accounting check and section 3 exactly as candidate (a) (candidate_a_dev.section3;
B = 10,000; seed from CANDIDATE_B_FREEZE.txt). Selection on 2021-2024: among passing settings, fewest sonde-days (b1 = 0 before
b2 = 14), ties lower BER on 2021-2024; the chosen setting is the check on 2013-2020; every setting is reported on both frames.
Leakage guards (asserted): g_h never uses the test reserve or the judged period; s(t) never uses a grab-window or truth day.
Outputs: r2W/Wb_{frame}.csv, Wb_{frame}.json, Wb_selection.json."""
import hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.isotonic import IsotonicRegression

R = Path(__file__).resolve().parents[2]; W = R / '_work'; HERE = Path(__file__).parent
for p in (HERE, W / 'twostage'):
    sys.path.insert(0, str(p))
import twostage_run as TS  # noqa: E402
import candidate_a_dev as CA  # noqa: E402
A = TS.A
from section_E_plan import schedule_days, truth, kmin  # noqa: E402
OUT = W / 'r2W'; L = 4.0; DB2 = 14; B = CA.B
FROZEN = ('_review/solution_protocol.md', '_work/solution/candidate_b.py', '_work/solution/candidate_a_dev.py',
          '_work/twostage/twostage_run.py', '_work/deploy/deploy_run.py')
GRID = np.round(np.arange(0.5, 12.0001, 0.1), 2)
SETTINGS = [(c, r, h) for c in ('b1', 'b2') for r in ('plain', 'controlled') for h in (12, 7)]


def freeze():
    """Seed fixed in the pre-specification record (not shipped; see README)."""
    return 20261210


def day_share(v):
    fin = np.isfinite(v)
    return ((v < L) & fin).sum(1) / fin.sum(1)


def fit_curves(Vc, cal, keys, judged_years):
    """Per test cluster k and hour h: isotonic g_h fitted on the other clusters' calibration days (assertions 1-2)."""
    rows = cal.index.to_numpy(); share = day_share(Vc[rows]); clus = cal.cluster.to_numpy(); yrs = cal.day.dt.year.to_numpy()
    curves, log = {}, []
    for k in keys:
        m = clus != k
        assert (clus[m] != k).all(), f'leakage: test reserve {k} in its own training fold'
        assert not np.isin(yrs[m], list(judged_years)).any(), f'leakage: judged-period day in the training fold of {k}'
        for h in (12, 7):
            x = Vc[rows[m], h * 4].astype(float); ok = np.isfinite(x)
            ir = IsotonicRegression(increasing=False, out_of_bounds='clip', y_min=0.0, y_max=1.0).fit(x[ok], share[m][ok])
            assert ir.out_of_bounds == 'clip'                               # beyond the training range: boundary value
            curves[(k, h)] = ir
            log.append(dict(fold=k, hour=h, training_site_days=int(ok.sum()), x_min=float(x[ok].min()), x_max=float(x[ok].max())))
    return curves, pd.DataFrame(log)


def shape(Vc, rows):
    v = Vc[rows].astype(float)
    with np.errstate(invalid='ignore'):
        an = v - np.nanmean(v, 1, keepdims=True)
    return np.nanmean(an, 0)                                               # (96,)


def p_shape(x, h, s):
    ok = np.isfinite(s)
    ser = x[:, None] - s[h * 4] + s[None, ok]
    return (ser < L).mean(1)


def decide(p, rule):
    n = len(p)
    if rule == 'plain':
        return float(n > 0 and p.mean() > .10)
    if n < 10:
        return 0.0
    sd = p.std(ddof=1); lower = p.mean() - (stats.t.ppf(.90, n - 1) * sd / np.sqrt(n) if sd > 0 else 0.0)
    return float(lower > .10)


def site_table(V, wg, Vc, cal):
    keys = sorted(wg.cluster.unique())
    curves, flog = fit_curves(Vc, cal, keys, set(wg.day.dt.year))
    rngx = {(r.fold, r.hour): (r.x_min, r.x_max) for r in flog.itertuples()}; outside = {}
    rng = np.random.default_rng(A.SEED)                                    # A's deployment draws, A's order
    recs, fall = [], 0
    for st in sorted(set(wg.site) & set(cal.site)):
        g = wg[wg.site == st].assign(year=lambda d: d.day.dt.year); c = cal[cal.site == st]; k = g.cluster.iloc[0]
        deps = {D: A.deploy(c, D, rng) for D in A.DS}; A.deploy(c, 'whole', rng)
        starts = [schedule_days(g, 4, wd, ph) for wd in range(5) for ph in range(4)]
        grab_days = set(g.day)
        rec = dict(cluster=k, site=st, T_time=truth(V, g.index.to_numpy(), L)[0], fallback_b2=deps[DB2] is None)
        fall += int(deps[DB2] is None)
        shapes = []
        if deps[DB2] is not None:
            for rows, _ in deps[DB2]:
                assert set(cal.loc[rows, 'day']).isdisjoint(grab_days), f'leakage: deployment day in the grab/truth window of {st}'
                shapes.append(shape(Vc, rows))
        for h in (12, 7):
            xs = [V[s.index.to_numpy(), h * 4].astype(float) for s in starts]
            n_ok = [len(x) for x in xs]
            rec[f'single_{h}'] = float(np.mean([float(n >= 10 and kmin('BINOM90', n) is not None and (x < L).sum() >= kmin('BINOM90', n))
                                                for x, n in zip(xs, n_ok)]))
            lo_, hi_ = rngx[(k, h)]; allx = np.concatenate(xs) if xs else np.array([])
            o = outside.setdefault((k, h), [0, 0]); o[0] += int(((allx < lo_) | (allx > hi_)).sum()); o[1] += len(allx)
            p1 = [curves[(k, h)].predict(x) if len(x) else np.array([]) for x in xs]
            for rule in ('plain', 'controlled'):
                rec[f'b1_{rule}_{h}'] = float(np.mean([decide(p, rule) for p in p1]))
                if shapes:
                    rec[f'b2_{rule}_{h}'] = float(np.mean([decide(p_shape(x, h, s) if len(x) else np.array([]), rule)
                                                           for s in shapes for x in xs]))
                else:
                    rec[f'b2_{rule}_{h}'] = rec[f'b1_{rule}_{h}']
        rec['sonde_days'] = 0.0 if deps[DB2] is None else float(DB2)
        recs.append(rec)
    flog['grab_readings_outside_range'] = [outside.get((r.fold, r.hour), [0, 0])[0] for r in flog.itertuples()]
    flog['grab_readings'] = [outside.get((r.fold, r.hour), [0, 0])[1] for r in flog.itertuples()]
    return pd.DataFrame(recs), curves, fall, flog


def fold_spread(curves, keys):
    out = {}
    for h in (12, 7):
        G = np.vstack([curves[(k, h)].predict(GRID) for k in keys])
        rng_ = G.max(0) - G.min(0)
        out[str(h)] = dict(max_abs_diff=float(rng_.max()), median_abs_diff=float(np.median(rng_)),
                           at_x_of_max=float(GRID[int(rng_.argmax())]), folds=len(keys))
    return out


if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else ''
    if which not in CA.KS:
        sys.exit(__doc__)
    seed = freeze()
    V, wg, Vc, cal, _ = TS.frames(which)
    gy, cy = set(wg.day.dt.year), set(cal.day.dt.year)
    assert not (gy & cy), f'leakage: calibration years {sorted(cy)} overlap grab/truth years {sorted(gy)}'
    T, curves, fall, flog = site_table(V, wg, Vc, cal)
    flog.to_csv(OUT / f'Wb_folds_{which}.csv', index=False)
    K = pd.read_csv(W / f'r2K/K_sites_{CA.KS[which]}.csv.gz').set_index('site').reindex(T.site)
    assert K.index.notna().all(), 'site set mismatch with A'
    match = {}
    for h, d in ((12, '12+BINOM90'), (7, '07+BINOM90')):
        ok = np.isclose(T[f'single_{h}'].to_numpy(), K[d].to_numpy(), rtol=0, atol=1e-12)
        match[d] = dict(sites=len(T), matching=int(ok.sum()))
        if not ok.all():
            sys.exit(f'accounting check failed for {d}: {int((~ok).sum())} sites differ -- stop and report')
    tok = np.isclose(K.T_time.to_numpy(), T.T_time.to_numpy()); match['truth'] = dict(sites=len(T), matching=int(tok.sum()))
    if not tok.all():
        sys.exit('accounting check failed for truth')
    print('ACCOUNTING CHECK', match, flush=True)
    K = K[[c for c in K.columns if '+' in c]]
    keys = sorted(T.cluster.unique()); idx = np.random.default_rng(seed).integers(0, len(keys), size=(B, len(keys)))
    rows, full = [], {}
    for c, r, h in SETTINGS:
        col = f'{c}_{r}_{h}'; s3 = CA.section3(T, T[col].to_numpy(), K, idx)
        sd = 0.0 if c == 'b1' else float(CA.nm(TS.cluster_means(T, T.sonde_days.to_numpy())))
        fa, fi = CA.cl(T, T[col].to_numpy())
        ber_lo_hi = np.quantile((CA.nm(fa[idx]) + CA.nm(fi[idx])) / 2, [.025, .975]).tolist()
        fa_ci = np.quantile(CA.nm(fa[idx]), [.025, .975]).tolist(); fi_ci = np.quantile(CA.nm(fi[idx]), [.025, .975]).tolist()
        full[col] = dict(section3=s3, sonde_days_per_site=sd)
        rows.append(dict(frame=which, setting=col, candidate=c, rule=r, hour=h, FA=s3['a']['FA'], FA_lo=fa_ci[0], FA_hi=fa_ci[1],
                         FI=s3['a']['FI'], FI_lo=fi_ci[0], FI_hi=fi_ci[1], BER=(s3['a']['FA'] + s3['a']['FI']) / 2,
                         BER_lo=ber_lo_hi[0], BER_hi=ber_lo_hi[1], dominated_by=';'.join(s3['dominated_by']),
                         nearest=s3['nearest_FI_frontier_design'],
                         **{k: s3[k] for k in ('dFA', 'dFA_lo', 'dFA_hi', 'dFI', 'dFI_lo', 'dFI_hi', 'dFA_material_fall',
                                               'dFI_material_fall', 'beyond_frontier')}, sonde_days_per_site=sd))
    D = pd.DataFrame(rows)
    res = dict(frame=which, sites=len(T), clusters=len(keys), B=B, seed=seed, accounting_check=match, b2_fallback_sites=fall,
               training_site_days_per_fold=dict(min=int(flog.training_site_days.min()), max=int(flog.training_site_days.max())),
               grab_readings_outside_fold_range=int(flog.grab_readings_outside_range.sum()), grab_readings_total=int(flog.grab_readings.sum()),
               fold_curve_spread=fold_spread(curves, keys), settings=full)
    if which == 'development':
        p = D[D.beyond_frontier].sort_values(['sonde_days_per_site', 'BER'])
        sel = dict(rule='fewest sonde-days, ties lower BER on 2021-2024', passing=p.setting.tolist(),
                   chosen=(p.setting.iloc[0] if len(p) else None),
                   note=None if len(p) else 'no (b) setting passes on 2021-2024: candidates (b1) and (b2) fail development')
        json.dump(sel, open(OUT / 'Wb_selection.json', 'w'), indent=1); res['selection'] = sel
    else:
        sel = json.load(open(OUT / 'Wb_selection.json')); res['selection'] = sel
        res['check'] = None if sel['chosen'] is None else dict(setting=sel['chosen'],
                                                               beyond_frontier=bool(full[sel['chosen']]['section3']['beyond_frontier']))
    T.to_csv(OUT / f'Wb_sites_{which}.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
    D.to_csv(OUT / f'Wb_{which}.csv', index=False)
    json.dump(res, open(OUT / f'Wb_{which}.json', 'w'), indent=1, default=float)
    with pd.option_context('display.width', 300, 'display.max_columns', 40):
        print(D.drop(columns=['frame']).to_string(index=False))
    print('fallback', fall, '| spread', json.dumps(res['fold_curve_spread'])); print(json.dumps(res.get('selection'))); print(json.dumps(res.get('check')))
