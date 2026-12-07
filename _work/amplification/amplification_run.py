"""Amplification addendum (specification _review/amplification_addendum.md, hashed with this file in AMPLIFICATION_FREEZE.txt
before any sample-size curve or straddle quantity was computed on the 2013-2020 or river data).

Usage:  python amplification_run.py posthoc2124 | heldout | rivers
  posthoc2124  2021-2024 reserves, POST HOC (addendum s1): A_FI, A_FA from the existing random-date curves (r2E/E_ncurves.csv.gz,
               1,000 draws per n, computed under the frozen listing plan); same-window straddle quantities (descriptive).
  heldout      2013-2020 held-out frame (pre-specified): A_FI, A_FA from new random-date curves per site-window; same-window
               straddle (descriptive); FORWARD straddle test, primary frame (class 2017-2020 -> errors 2021-2024) and reverse
               frame (class 2021-2024 -> errors 2017-2020).
  rivers       river frame (pre-specified; run only after the frozen river primary has written r2R/R_site_listing.csv.gz):
               A_FI, A_FA; same-window straddle (descriptive); forward straddle (class from each site's earliest eligible summer,
               errors from its later summers if they meet the window rule).

Fixed settings (addendum s2, s5): BINOM90 (section_E_plan.kmin), 4.0 mg/l, truth T_time (> 10% of valid quarter-hours below L).
Random-date curves: for each site-window, 1,000 random orderings of its eligible days (draws without replacement, as
section_E_plan.ncurves); the first n days of each ordering form the n-sample (n = 10..80); hour-h readings = quarter-hour h:00.
P(list | n) = share of the 1,000 draws with k >= kmin(BINOM90, n). There is no insufficient-data category (n >= 10).
Site FI(n) = P(list at 07:00 | n) if the site-window is not truly exceeding; site FA(n) = 1 - P(list at 12:00 | n) if it is.
Held-out weighting (held-out spec s3): a site's FI curve = mean over its non-exceeding windows, its FA curve = mean over its
exceeding windows; cluster curve = mean over its sites; dataset curve = mean over clusters (equal weights).
A_FI = mean FI(07:00) over n = 70..80 minus mean over n = 10..20 (11 values each); A_FA likewise for FA(12:00).
Because A is linear in the curve, it is computed per cluster and averaged over clusters; the cluster bootstrap (B = 10,000,
seed 20261203) resamples clusters with replacement and averages their values, i.e. recomputes the curves from the per-site
curves in each replicate. The random orderings use their own generator, also seeded 20261203.
Evaluability (s3): A_FI needs >= 10 non-exceeding sites in >= 5 clusters; A_FA needs >= 10 exceeding sites in >= 5 clusters.
Classes (s3) in the predicted direction: A_FI positive; A_FA is predicted negative and is classed on -A_FA (reported signed).

Straddle (s5): a unit (site-window) straddles at hour h when s_h <= 0.10 < s_all or s_h > 0.10 >= s_all, with s_h = share of
its hour-h readings below L and s_all = T_time over the same days.
D_FA12 = FA(12:00) at straddling minus non-straddling truly exceeding sites; D_FI07 = FI(07:00) at straddling minus
non-straddling non-exceeding sites; FA, FI = four-weekly, all 20 weekday x phase starts, BINOM90, basis (i) (Pnot / Plist from
the listing tables). Weighting: unit values averaged to site within each straddle group, then to cluster within the group, then
equally over the clusters that have sites in that group; D = straddling mean - non-straddling mean. Cluster bootstrap
B = 10,000, seed 20261204 (clusters resampled; a replicate in which a group is empty is undefined and counted).
Evaluability per quantity: >= 5 straddling and >= 5 non-straddling sites, each group in >= 3 clusters. Classes as s3, positive.
Descriptive: share of the summed false attainments at 12:00 (false impairments at 07:00) carried by straddling units;
share of units that straddle (unit = site, or site-window in the held-out frame).
Forward version (pre-specified test): class from the earlier window only, errors and truth from the later window only.
Outputs: _work/r2N/ (N: sample-size amplification)."""
import hashlib, json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[2]; W = R / '_work'; HERE = Path(__file__).parent
for p in (W, W / 'heldout', W / 'rivers'):
    sys.path.insert(0, str(p))
from section_E_plan import load, supports, windows, schedule_days, design_samples, decide, truth, kmin  # noqa: E402
OUT = W / 'r2N'
L = 4.0; DRAWS = 1000; NS = np.arange(10, 81); LO = (NS >= 10) & (NS <= 20); HI = (NS >= 70) & (NS <= 80)
B = 10000; SEED_A = 20261203; SEED_S = 20261204
FROZEN = ('_review/amplification_addendum.md', '_work/amplification/amplification_run.py')


def check_freeze():
    """Hash check against the pre-specification record; not applied in this public copy (see README)."""


# ------------------------------------------------------------------ classes
def cls(d, lo, hi):
    """Addendum s3 (as frozen plan s7), predicted direction positive."""
    if not np.isfinite(d) or not np.isfinite(lo):
        return 'UNDEFINED'
    if d >= .05 and lo > 0:
        return 'REPLICATED'
    if d > 0 and lo > 0:
        return 'SAME DIRECTION, BELOW MATERIALITY'
    if lo <= 0 <= hi and abs(d) < .025:
        return 'NULL'
    if d <= -.05 and hi < 0:
        return 'REVERSED'
    return 'INCONCLUSIVE'


def ci(x):
    x = x[np.isfinite(x)]
    return (float(np.quantile(x, .025)), float(np.quantile(x, .975))) if len(x) else (np.nan, np.nan)


# ------------------------------------------------------------------ random-date curves
KMIN = np.array([kmin('BINOM90', int(n)) for n in NS], dtype=float)


def site_curves(V, idx, rng):
    """P(list | n) at 07:00 and 12:00, n = 10..80; 1,000 random orderings of the window's days."""
    N = len(idx)
    if N < NS.max():
        raise ValueError(f'window of {N} days is shorter than n = {NS.max()}')
    perm = np.argsort(rng.random((DRAWS, N)), axis=1)
    out = {}
    for h in (7, 12):
        x = V[idx, h * 4].astype(float)[perm]
        low = np.cumsum(x < L, axis=1)[:, NS - 1]                       # (DRAWS, len(NS))
        out[h] = (low >= KMIN[None, :]).mean(0)
    return out


def curves_for(V, w, unit_cols, rng):
    rows = []
    for key, g in w.groupby(unit_cols):
        idx = g.index.to_numpy(); c = site_curves(V, idx, rng)
        rows.append(dict(zip(unit_cols, key), T_time=truth(V, idx, L)[0], P07=c[7], P12=c[12]))
    return pd.DataFrame(rows)


def amplification(U, cluster, site, label, posthoc):
    """U: one row per unit with cluster, site, T_time, P07 (array), P12 (array)."""
    exc = U.T_time > .10
    fi = U[~exc].assign(c=lambda d: d.P07)                               # FI(n) = P(list at 07:00)
    fa = U[exc].assign(c=lambda d: d.P12.map(lambda a: 1 - a))           # FA(n) = 1 - P(list at 12:00)
    res, curves = [], []
    for q, D, need_col in (('A_FI', fi, 'non_exceeding'), ('A_FA', fa, 'exceeding')):
        site_c = D.groupby([cluster, site]).c.apply(lambda s: np.mean(np.vstack(s.to_list()), 0))
        clus_c = site_c.groupby(level=0).apply(lambda s: np.mean(np.vstack(s.to_list()), 0))
        keys_all = sorted(U[cluster].unique())
        M = np.vstack([clus_c[k] if k in clus_c.index else np.full(len(NS), np.nan) for k in keys_all])   # cluster x n
        a = M[:, HI].mean(1) - M[:, LO].mean(1)
        n_sites, n_cl = int(site_c.index.get_level_values(1).nunique()), int(clus_c.index.nunique())
        ev = n_sites >= 10 and n_cl >= 5
        rec = dict(dataset=label, analysis='post hoc' if posthoc else 'pre-specified', quantity=q, sites=n_sites,
                   clusters=n_cl, clusters_total=len(keys_all), floor=f'>= 10 {need_col} sites in >= 5 clusters', evaluable=ev)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            agg = np.nanmean(M, 0)
            curves += [dict(dataset=label, quantity=q, n=int(n), value=float(v)) for n, v in zip(NS, agg)]
            if ev or posthoc:
                idx = np.random.default_rng(SEED_A).integers(0, len(keys_all), size=(B, len(keys_all)))
                d = float(np.nanmean(a)); boot = np.nanmean(a[idx], 1); lo, hi = ci(boot)
                sgn = 1 if q == 'A_FI' else -1                            # A_FA predicted negative
                c = cls(sgn * d, *(sorted([sgn * lo, sgn * hi]))) if ev else 'NOT EVALUABLE'     # deviation 2 (label only)
                rec.update(value=d, lo=lo, hi=hi, cls=c, mean_lo_n10_20=float(np.nanmean(M[:, LO].mean(1))),
                           mean_hi_n70_80=float(np.nanmean(M[:, HI].mean(1))), undefined_draws=int((~np.isfinite(boot)).sum()))
        res.append(rec)
    return res, curves


# ------------------------------------------------------------------ straddle
def straddles(s_h, s_all):
    return ((s_h <= .10) & (s_all > .10)) | ((s_h > .10) & (s_all <= .10))


def hour_shares(V, w, unit_cols):
    rows = []
    for key, g in w.groupby(unit_cols):
        idx = g.index.to_numpy()
        rows.append(dict(zip(unit_cols, key), s_all=truth(V, idx, L)[0], s07=float(np.mean(V[idx, 28] < L)),
                         s12=float(np.mean(V[idx, 48] < L))))
    return pd.DataFrame(rows)


def mean_n4(w, unit_cols):
    """Mean sample size over the 20 four-weekly weekday x phase starts of each unit's window (fixed-hour designs: n = days)."""
    rows = []
    for key, g in w.groupby(unit_cols):
        g = g.assign(year=g.day.dt.year)
        rows.append(dict(zip(unit_cols, key), n4=float(np.mean([len(schedule_days(g, 4, wd, ph)) for wd in range(5) for ph in range(4)]))))
    return pd.DataFrame(rows)


def straddle_contrast(E, cluster, site, label, version, posthoc):
    """E: one row per unit with cluster, site, T_time (truth of the ERROR window), strad12, strad07 (class), Pnot_12, Plist_7,
    n4 (mean four-weekly n of the ERROR window). Implementation deviation 1 (before the hash): units with n4 < 10 cannot meet
    BINOM90's minimum n and contribute zero by construction under basis (i); they are excluded and counted."""
    out = []
    low = E.n4 < 10
    n_low = dict(exc=int((low & (E.T_time > .10)).sum()), non=int((low & (E.T_time <= .10)).sum()))
    E = E[~low]
    exc = E.T_time > .10
    for q, D, flag, err in (('D_FA12', E[exc], 'strad12', 'Pnot_12'), ('D_FI07', E[~exc], 'strad07', 'Plist_7')):
        S = D.groupby([cluster, site, flag])[err].mean().reset_index()            # site within group
        C = S.groupby([cluster, flag])[err].mean().unstack(flag)                   # cluster x {False, True}
        C = C.reindex(columns=[False, True])
        keys = sorted(E[cluster].unique()); C = C.reindex(keys)
        st, ns = S[S[flag]], S[~S[flag]]
        rec = dict(dataset=label, version=version, analysis='post hoc' if posthoc else ('pre-specified test' if version == 'forward' else 'descriptive'),
                   quantity=q, units_excluded_n4_below_10=n_low['exc' if q == 'D_FA12' else 'non'],
                   sites=int(S[site].nunique()), straddling_sites=int(st[site].nunique()),
                   straddling_clusters=int(st[cluster].nunique()), non_straddling_sites=int(ns[site].nunique()),
                   non_straddling_clusters=int(ns[cluster].nunique()))
        rec['evaluable'] = (rec['straddling_sites'] >= 5 and rec['straddling_clusters'] >= 3 and
                            rec['non_straddling_sites'] >= 5 and rec['non_straddling_clusters'] >= 3)
        tot = D[err].sum()                                  # descriptive shares at the unit (site-window) level
        rec['share_of_errors_at_straddling'] = float(D.loc[D[flag], err].sum() / tot) if tot > 0 else np.nan
        rec['share_of_units_straddling'] = float(D[flag].mean()) if len(D) else np.nan
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            m_t, m_n = C[True].to_numpy(dtype=float), C[False].to_numpy(dtype=float)
            rec['mean_straddling'] = float(np.nanmean(m_t)); rec['mean_non_straddling'] = float(np.nanmean(m_n))
            d = rec['mean_straddling'] - rec['mean_non_straddling']
            idx = np.random.default_rng(SEED_S).integers(0, len(keys), size=(B, len(keys)))
            boot = np.nanmean(m_t[idx], 1) - np.nanmean(m_n[idx], 1); lo, hi = ci(boot)
        rec.update(value=d, lo=lo, hi=hi, undefined_draws=int((~np.isfinite(boot)).sum()))
        rec['cls'] = cls(d, lo, hi) if rec['evaluable'] else 'NOT EVALUABLE'       # deviation 2 (label only; value and interval unchanged)
        out.append(rec)
    return out


def classify_units(H):
    return H.assign(strad12=straddles(H.s12, H.s_all), strad07=straddles(H.s07, H.s_all))


# ------------------------------------------------------------------ frames
def frame_2124():
    V, meta = load('swmp'); _, full = supports(V)
    w = windows(meta, full, range(2021, 2025))
    E = pd.read_csv(W / 'r2E/E_listing_probabilities.csv.gz'); E['design'] = E.design.astype(str)
    E = E[(E.cohort == 'SWMP reserves') & (E.threshold == 4.0) & (E.cadence == 4)]
    e12 = E[E.design == '12'].set_index('station'); e07 = E[E.design == '7'].set_index('station')
    err = pd.DataFrame(dict(T_time=e12.T_time, Pnot_12=e12.Pnot_BINOM90, Plist_7=e07.Plist_BINOM90)).reset_index()
    err = err.merge(mean_n4(w, ['station']), on='station', how='left')       # n4 of the 2021-2024 error window
    return V, w, err


def frame_heldout():
    from heldout_run import build, site_windows
    S = pd.read_csv(W / 'heldout/heldout_station_set.csv'); Vh, Mh = build(); wh, _, _ = site_windows(Vh, Mh, S)
    Hs = pd.read_csv(W / 'r2H/H_site_windows.csv')
    return Vh, wh, Hs


def run_posthoc2124():
    V, w, err = frame_2124()
    C = pd.read_csv(W / 'r2E/E_ncurves.csv.gz'); C = C[(C.cohort == 'SWMP reserves') & C.n.isin(NS)]
    U = []
    for (net, st), g in C.groupby(['network', 'station']):
        g = g.set_index(['hour', 'n']).Plist_BINOM90
        U.append(dict(network=net, station=st, P07=g.loc[7].reindex(NS).to_numpy(), P12=g.loc[12].reindex(NS).to_numpy()))
    U = pd.DataFrame(U).merge(err[['station', 'T_time']], on='station', how='inner')
    amp, curves = amplification(U, 'network', 'station', '2021-2024 reserves', posthoc=True)
    H = classify_units(hour_shares(V, w, ['network', 'station']))
    Ed = H.merge(err, on='station', how='inner')
    assert np.allclose(Ed.s_all, Ed.T_time), 'truth mismatch between frame and listing table'
    st = straddle_contrast(Ed, 'network', 'station', '2021-2024 reserves', 'same-window', posthoc=True)
    return amp, curves, st, H.assign(dataset='2021-2024 reserves')


def run_heldout():
    Vh, wh, Hs = frame_heldout()
    rng = np.random.default_rng(SEED_A)
    U = curves_for(Vh, wh, ['network', 'station', 'window'], rng)
    chk = U.merge(Hs[['station', 'window', 'T_time']], on=['station', 'window'], suffixes=('', '_h'))
    assert len(chk) == len(U) and np.allclose(chk.T_time, chk.T_time_h), 'held-out truth mismatch'
    amp, curves = amplification(U, 'network', 'station', '2013-2020 held-out', posthoc=False)
    Hh = classify_units(hour_shares(Vh, wh, ['network', 'station', 'window']))
    n4h = mean_n4(wh, ['station', 'window'])
    Ed = Hh.merge(Hs[['station', 'window', 'T_time', 'Pnot_12', 'Plist_7']], on=['station', 'window'], how='inner')
    Ed = Ed.merge(n4h, on=['station', 'window'], how='left')
    st = straddle_contrast(Ed, 'network', 'station', '2013-2020 held-out', 'same-window', posthoc=False)
    # forward, primary frame: class from 2017-2020, errors from 2021-2024
    V, w, err = frame_2124()
    early = Hh[Hh.window == '2017-2020'][['network', 'station', 'strad12', 'strad07', 's_all', 's07', 's12']]
    F1 = early.merge(err, on='station', how='inner')
    st += straddle_contrast(F1, 'network', 'station', 'primary frame: class 2017-2020 -> errors 2021-2024', 'forward', posthoc=False)
    # forward, reverse frame: class from 2021-2024, errors from 2017-2020
    H24 = classify_units(hour_shares(V, w, ['network', 'station']))[['network', 'station', 'strad12', 'strad07']]
    late = Hs[Hs.window == '2017-2020'][['station', 'window', 'T_time', 'Pnot_12', 'Plist_7']].merge(n4h, on=['station', 'window'])
    F2 = H24.merge(late, on='station', how='inner')
    st += straddle_contrast(F2, 'network', 'station', 'reverse frame: class 2021-2024 -> errors 2017-2020', 'forward', posthoc=False)
    classes = pd.concat([Hh.assign(dataset='2013-2020 held-out'),
                         classify_units(hour_shares(V, w, ['network', 'station'])).assign(dataset='2021-2024 reserves (reverse-frame class)')])
    return amp, curves, st, classes


def run_rivers():
    import rivers_run as RR
    S = pd.read_csv(W / 'rivers/river_sites.csv'); man = pd.read_csv(W / 'rivers/river_manifest.csv')
    Rl = pd.read_csv(W / 'r2R/R_site_listing.csv.gz'); Rl = Rl[(Rl.threshold == 4.0) & (Rl.cadence == 4)]
    V, M, _ = RR.build(S, man); _, full = supports(V)
    w = windows(M, full, range(2021, 2025))
    rng = np.random.default_rng(SEED_A)
    U = curves_for(V, w, ['network', 'station'], rng)
    chk = U.merge(Rl[['site', 'T_time']], left_on='station', right_on='site', suffixes=('', '_r'))
    assert len(chk) == len(U) and np.allclose(chk.T_time, chk.T_time_r), 'river truth mismatch'
    amp, curves = amplification(U, 'network', 'station', 'rivers', posthoc=False)
    H = classify_units(hour_shares(V, w, ['network', 'station']))
    err = Rl.rename(columns={'site': 'station'})[['station', 'T_time', 'Pnot_12', 'Plist_7']].merge(mean_n4(w, ['station']), on='station')
    st = straddle_contrast(H.merge(err, on='station'), 'network', 'station', 'rivers', 'same-window', posthoc=False)
    F, cls_rows = river_forward(V, M, full, rng)
    st += (straddle_contrast(F, 'network', 'station', 'rivers: class earliest summer -> errors later summers', 'forward', posthoc=False)
           if len(F) else [dict(dataset='rivers forward', version='forward', cls='NOT EVALUABLE', sites=0)])
    classes = pd.concat([H.assign(dataset='rivers'), cls_rows.assign(dataset='rivers forward (earliest summer)')])
    return amp, curves, st, classes


def river_forward(V, M, full, rng):
    """Class from each site's earliest eligible summer (>= 45 eligible days); errors and truth from its later summers, which must
    meet the window rule (section_E_plan.windows: >= 45 days in >= 2 summers); otherwise the site is not used and counted."""
    m = M.loc[full].copy(); m['year'] = m.day.dt.year
    rows, cls_rows = [], []
    for (state, site), g in m.groupby(['network', 'station']):
        per = g.groupby('year').size(); elig = per[per >= 45].index
        if len(elig) == 0:
            continue
        y0 = int(min(elig))
        sel = M.station.eq(site).to_numpy()
        later = windows(M[sel], full[sel], range(y0 + 1, 2025))
        if later.empty:
            cls_rows.append(dict(network=state, station=site, y0=y0, later_ok=False)); continue
        i0 = g[g.year == y0].index.to_numpy(); s_all = truth(V, i0, L)[0]
        s07, s12 = float(np.mean(V[i0, 28] < L)), float(np.mean(V[i0, 48] < L))
        il = later.index.to_numpy(); later = later.assign(year=later.day.dt.year)
        scheds = [schedule_days(later, 4, wd, ph) for wd in range(5) for ph in range(4)]
        a12 = np.concatenate([decide(design_samples(V, s, '12', rng), L)[0]['BINOM90'] for s in scheds])
        a07 = np.concatenate([decide(design_samples(V, s, '7', rng), L)[0]['BINOM90'] for s in scheds])
        rows.append(dict(network=state, station=site, T_time=truth(V, il, L)[0], Pnot_12=float(np.mean(a12 == 0)),
                         Plist_7=float(np.mean(a07 == 1)), n4=float(np.mean([len(s) for s in scheds])), strad12=bool(straddles(s12, s_all)), strad07=bool(straddles(s07, s_all))))
        cls_rows.append(dict(network=state, station=site, y0=y0, later_ok=True, s_all=s_all, s07=s07, s12=s12,
                             later_summers=int(later.year.nunique())))
    return pd.DataFrame(rows), pd.DataFrame(cls_rows)


if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else ''
    if which not in ('posthoc2124', 'heldout', 'rivers'):
        sys.exit(__doc__)
    check_freeze(); OUT.mkdir(exist_ok=True)
    amp, curves, st, classes = {'posthoc2124': run_posthoc2124, 'heldout': run_heldout, 'rivers': run_rivers}[which]()
    pd.DataFrame(amp).to_csv(OUT / f'A_amplification_{which}.csv', index=False)
    pd.DataFrame(curves).to_csv(OUT / f'A_curves_{which}.csv', index=False)
    pd.DataFrame(st).to_csv(OUT / f'A_straddle_{which}.csv', index=False)
    classes.to_csv(OUT / f'A_straddle_classes_{which}.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
    with pd.option_context('display.width', 250, 'display.max_columns', 30):
        print(pd.DataFrame(amp).to_string(index=False)); print(pd.DataFrame(st).to_string(index=False))
