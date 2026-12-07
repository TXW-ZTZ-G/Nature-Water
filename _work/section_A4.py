"""Round 2, Section A: factorial lever comparison (cadence x hour x scoring) on off-visit-day exposure.

Inputs : _work/tables/scores_{md,ri,swmp}.csv.gz  (built from raw by build_tables.py)
Outputs: _work/r2A4/*.csv

Definitions
  schedule  = (network, threshold, year, weekday, phase); site panel = four-week panel, fixed across designs.
  evaluable = oracle shortlist has positive off-visit-day exposure at its cutoff (cutoff_positive), i.e. oracle > 0.
  scoring rules (higher score = higher priority; remaining ties -> uniform expected inclusion weights):
     count     : fraction of visits below threshold
     count+min : count, ties broken by lower minimum sampled concentration
     min       : lower minimum sampled concentration
     mean      : lower mean sampled concentration
  covered  = sum_i w_i * offvisit_low_hours_i ; share = covered / total off-visit low hours of the panel
  oracle   = covered by the best same-size list on off-visit days ; regret = (oracle - covered) / oracle
Aggregation: schedules -> mean within (network, summer) -> mean within network -> mean across networks (reserves).
Bootstrap  : reserves resampled with replacement (SWMP); summers resampled (Maryland, Narragansett; few summers).
"""
from pathlib import Path
import numpy as np, pandas as pd

T = Path(__file__).resolve().parents[1] / '_work/tables'
OUT = Path(__file__).resolve().parents[1] / '_work/r2A4'; OUT.mkdir(exist_ok=True)
HOURS = [8, 10, 12, 14, 16]
RULES = ['count', 'count+min', 'min', 'mean']
KEYS = ['network', 'threshold', 'year', 'weekday', 'phase']
B = 10000
TOL = 1e-9


def top_weights(scores, k):
    cutoff = np.sort(scores)[-k]
    high = scores > cutoff; tied = scores == cutoff
    return high.astype(float) + tied * ((k - high.sum()) / tied.sum())


def rule_scores(g, rule):
    frac = g.low_count.to_numpy() / g.visits.to_numpy()
    mn, me = g.min_oxygen.to_numpy(), g.mean_oxygen.to_numpy()
    if rule == 'count':
        return frac
    if rule == 'count+min':
        _, r = np.unique(np.column_stack([frac, -mn]), axis=0, return_inverse=True)
        return r.ravel().astype(float)
    if rule == 'min':
        return -mn
    return -me


def evaluate(scores, capacity_mode='rule20'):
    s = scores.copy()
    if capacity_mode == 'k2_four_site':
        s = s.loc[s.stations.eq(4)].copy(); s['capacity'] = 2
    rows, mech = [], []
    for key, g in s.groupby(KEYS + ['cadence', 'hour'], sort=False):
        held = g.offvisit_low_hours.to_numpy(); k = int(g.capacity.iat[0])
        if np.sort(held)[-k] <= 0:      # oracle cutoff must have positive exposure (evaluable)
            continue
        oracle = top_weights(held, k) @ held; total = held.sum()
        det = g.detected_sustained_days.sum(); visits = g.visits.sum()
        for rule in RULES:
            sc = rule_scores(g, rule); w = top_weights(sc, k)
            cov = w @ held
            rows.append((*key, rule, k, len(held), visits, det, g.sustained_visit_days.sum(), cov, total, oracle,
                         cov / total, (oracle - cov) / oracle))
            if rule in ('count', 'min'):
                frac_w = w[(w > TOL) & (w < 1 - TOL)]
                mech.append((*key, rule, k, bool(len(frac_w)), bool(np.all(sc == sc.max())) if rule == 'count' and sc.max() == 0 else False,
                             frac_w.sum() / k, bool(np.all(sc == 0)) if rule == 'count' else False))
    cols = KEYS + ['cadence', 'hour', 'rule', 'capacity', 'stations', 'visits', 'detections', 'scheduled_sustained_days',
                   'covered_hours', 'total_hours', 'oracle_hours', 'covered_share', 'regret']
    res = pd.DataFrame(rows, columns=cols)
    m = pd.DataFrame(mech, columns=KEYS + ['cadence', 'hour', 'rule', 'capacity', 'boundary_tie', '_unused',
                                           'tie_weight_share', 'all_zero'])
    return res, m.drop(columns='_unused')


def hier_mean(df, value, swmp):
    """schedules -> summer -> network -> across networks (SWMP); schedules -> summer -> mean (single network)."""
    ys = df.groupby(['network', 'year'])[value].mean()
    if swmp:
        return ys.groupby(level=0).mean().mean()
    return ys.mean()


def boot(df, value, swmp, rng):
    """Percentile CI of the hierarchical mean, resampling reserves (swmp) or summers."""
    ys = df.groupby(['network', 'year'])[value].mean()
    if swmp:
        per = ys.groupby(level=0).mean().to_numpy()
    else:
        per = ys.to_numpy()
    if len(per) < 2:
        return np.nan, np.nan
    idx = rng.integers(0, len(per), size=(B, len(per)))
    sims = per[idx].mean(1)
    return tuple(np.quantile(sims, [.025, .975]))


COHORTS = {'Maryland 2020-24': 'md', 'Narragansett 2008-11': 'ri', 'SWMP reserves': 'swmp'}

if __name__ == '__main__':
    rng = np.random.default_rng(20261125)
    allres, allmech = {}, {}
    for label, code in COHORTS.items():
        sc = pd.concat([pd.read_csv(T / f'scores_{code}.csv.gz'), pd.read_csv(T / f'scores_{code}_A4.csv.gz')], ignore_index=True)
        if code == 'md':
            sc = sc.loc[sc.year.le(2024)]
        sc = sc.loc[sc.cutoff_positive]
        for mode in ('rule20', 'k2_four_site'):
            r, m = evaluate(sc, mode)
            r['cohort'] = label; m['cohort'] = label; r['capacity_mode'] = mode; m['capacity_mode'] = mode
            allres[(label, mode)] = r; allmech[(label, mode)] = m
            print(label, mode, 'design rows', len(r), 'schedules', r.groupby(KEYS).ngroups, flush=True)
    res = pd.concat(allres.values(), ignore_index=True); mech = pd.concat(allmech.values(), ignore_index=True)
    res.to_csv(OUT / 'A_cells_by_schedule.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})

    # ---------- 1. design table
    design = []
    for (label, mode, thr, cad, hour, rule), d in res.groupby(['cohort', 'capacity_mode', 'threshold', 'cadence', 'hour', 'rule']):
        sw = label == 'SWMP reserves'
        design.append(dict(cohort=label, capacity_mode=mode, threshold=thr, cadence_weeks=cad, hour=hour, rule=rule,
                           schedules=d.groupby(KEYS).ngroups, units=d.network.nunique() if sw else d.year.nunique(),
                           mean_regret=hier_mean(d, 'regret', sw), mean_covered_share=hier_mean(d, 'covered_share', sw),
                           mean_detections=hier_mean(d, 'detections', sw),
                           mean_visits=hier_mean(d, 'visits', sw)))
    D = pd.DataFrame(design); D.to_csv(OUT / 'A1_design_table.csv', index=False)

    # per-network design table for reserves
    pn = res.loc[res.cohort.eq('SWMP reserves') & res.capacity_mode.eq('rule20')]
    pn.groupby(['network', 'threshold', 'cadence', 'hour', 'rule']).apply(
        lambda d: pd.Series(dict(schedules=len(d), mean_regret=d.groupby('year').regret.mean().mean(),
                                 mean_covered_share=d.groupby('year').covered_share.mean().mean())),
        include_groups=False).reset_index().to_csv(OUT / 'A1_design_table_by_reserve.csv', index=False)

    # ---------- 2 & 4. paired contrasts
    def contrast_rows(base_mode='rule20'):
        out, per_unit = [], []
        specs = []
        for cad in (4, 2, 1):
            for hour in (8, 12):
                specs.append((f'scoring min vs count | {cad}wk {hour:02d}:00', dict(cadence=cad, hour=hour, rule='min'),
                              dict(cadence=cad, hour=hour, rule='count')))
                specs.append((f'scoring count+min vs count | {cad}wk {hour:02d}:00', dict(cadence=cad, hour=hour, rule='count+min'),
                              dict(cadence=cad, hour=hour, rule='count')))
                specs.append((f'scoring mean vs count | {cad}wk {hour:02d}:00', dict(cadence=cad, hour=hour, rule='mean'),
                              dict(cadence=cad, hour=hour, rule='count')))
            for rule in RULES:
                specs.append((f'hour 08 vs 12 | {cad}wk {rule}', dict(cadence=cad, hour=8, rule=rule),
                              dict(cadence=cad, hour=12, rule=rule)))
        for hour in (8, 12):
            for rule in RULES:
                for c in (2, 1):
                    specs.append((f'cadence {"14" if c == 2 else "7"}d vs 28d | {hour:02d}:00 {rule}',
                                  dict(cadence=c, hour=hour, rule=rule), dict(cadence=4, hour=hour, rule=rule)))
        for label in COHORTS:
            sw = label == 'SWMP reserves'
            for thr in (2.0, 3.2, 4.0, 5.0):
                base = res.loc[res.cohort.eq(label) & res.capacity_mode.eq(base_mode) & res.threshold.eq(thr)]
                idx = base.set_index(KEYS + ['cadence', 'hour', 'rule'])
                for name, a, b in specs:
                    A = base.loc[(base.cadence == a['cadence']) & (base.hour == a['hour']) & (base.rule == a['rule'])].set_index(KEYS)
                    Bb = base.loc[(base.cadence == b['cadence']) & (base.hour == b['hour']) & (base.rule == b['rule'])].set_index(KEYS)
                    j = A[['regret', 'covered_share', 'covered_hours']].join(
                        Bb[['regret', 'covered_share', 'covered_hours']], lsuffix='_a', rsuffix='_b', how='inner')
                    if j.empty:
                        continue
                    j = j.reset_index()
                    j['d_regret'] = j.regret_a - j.regret_b          # negative = A better
                    j['d_share_pp'] = 100 * (j.covered_share_a - j.covered_share_b)
                    j['d_hours'] = j.covered_hours_a - j.covered_hours_b
                    est = hier_mean(j, 'd_regret', sw); lo, hi = boot(j, 'd_regret', sw, rng)
                    es = hier_mean(j, 'd_share_pp', sw); slo, shi = boot(j, 'd_share_pp', sw, rng)
                    units = j.groupby(['network', 'year']).d_regret.mean()
                    per = units.groupby(level=0).mean() if sw else units
                    loro = [per.drop(u).mean() for u in per.index] if len(per) > 1 else [np.nan]
                    out.append(dict(cohort=label, threshold=thr, contrast=name, schedules=len(j),
                                    units=len(per), d_regret=est, d_regret_lo=lo, d_regret_hi=hi,
                                    d_share_pp=es, d_share_lo=slo, d_share_hi=shi,
                                    improved=int((j.d_regret < -TOL).sum()), unchanged=int((j.d_regret.abs() <= TOL).sum()),
                                    worsened=int((j.d_regret > TOL).sum()),
                                    loo_min=np.nanmin(loro), loo_max=np.nanmax(loro),
                                    median_d_hours=j.d_hours.median()))
                    for u, v in per.items():
                        n_u = int((j.network == u).sum()) if sw else int((j.year == u[1]).sum())
                        per_unit.append(dict(cohort=label, threshold=thr, contrast=name,
                                             unit=u if sw else str(u[1]), d_regret=v, schedules=n_u))
        return pd.DataFrame(out), pd.DataFrame(per_unit)
    C, PU = contrast_rows()
    C.to_csv(OUT / 'A2_contrasts.csv', index=False); PU.to_csv(OUT / 'A4_per_unit_effects.csv', index=False)
    Ck2, _ = contrast_rows('k2_four_site'); Ck2.to_csv(OUT / 'A2_contrasts_k2_four_site.csv', index=False)

    # ---------- 3. visit equivalence (count-ranked midday as the comparator)
    eq = []
    base = res.loc[res.capacity_mode.eq('rule20')]
    for (label, thr), d in base.groupby(['cohort', 'threshold']):
        piv = d.set_index(KEYS + ['cadence', 'hour', 'rule'])
        for target_name, tc, th, tr in [('4wk count 08:00', 4, 8, 'count'), ('4wk min 12:00', 4, 12, 'min'),
                                        ('4wk min 08:00', 4, 8, 'min')]:
            T_ = d.loc[(d.cadence == tc) & (d.hour == th) & (d.rule == tr)].set_index(KEYS)
            comp = {c: d.loc[(d.cadence == c) & (d.hour == 12) & (d.rule == 'count')].set_index(KEYS) for c in (4, 2, 1)}
            for sk, t in T_.iterrows():
                match, visits = 'not matched within grid (censored)', np.nan
                for c, lab in ((4, 'four weeks'), (2, 'two weeks'), (1, 'weekly')):
                    if sk in comp[c].index and comp[c].loc[sk, 'covered_hours'] >= t.covered_hours - TOL:
                        match, visits = lab, comp[c].loc[sk, 'visits']; break
                eq.append(dict(cohort=label, threshold=thr, target=target_name, network=sk[0], year=sk[2],
                               match=match, target_visits=t.visits, matched_visits=visits))
    E = pd.DataFrame(eq); E.to_csv(OUT / 'A3_visit_equivalence_by_schedule.csv', index=False)
    Es = E.groupby(['cohort', 'threshold', 'target', 'match']).agg(
        schedules=('match', 'size'), median_matched_visits=('matched_visits', 'median'),
        median_target_visits=('target_visits', 'median')).reset_index()
    Es.to_csv(OUT / 'A3_visit_equivalence_summary.csv', index=False)

    # ---------- 5. tie mechanics
    M = mech.loc[mech.capacity_mode.eq('rule20')]
    mm = []
    for (label, thr, cad, rule), d in M.groupby(['cohort', 'threshold', 'cadence', 'rule']):
        sw = label == 'SWMP reserves'
        mm.append(dict(cohort=label, threshold=thr, cadence_weeks=cad, rule=rule, cells=len(d),
                       boundary_tie=hier_mean(d.assign(x=d.boundary_tie.astype(float)), 'x', sw),
                       all_sites_zero=hier_mean(d.assign(x=d.all_zero.astype(float)), 'x', sw),
                       tie_weight_share=hier_mean(d, 'tie_weight_share', sw)))
    pd.DataFrame(mm).to_csv(OUT / 'A5_tie_mechanics.csv', index=False)

    # ---------- 6. detections as a yardstick
    b = base.copy()
    inv = b.groupby(KEYS + ['cohort', 'cadence', 'hour']).detections.nunique().max()
    print('max distinct detection values across rules within a cadence x hour cell:', inv)
    rho = []
    for (label, *sk), d in b.groupby(['cohort'] + KEYS):
        if d.detections.nunique() > 1 and d.covered_hours.nunique() > 1:
            rho.append(dict(cohort=label, network=sk[0], threshold=sk[1], year=sk[2],
                            spearman=d[['detections', 'covered_hours']].corr(method='spearman').iloc[0, 1]))
        else:
            rho.append(dict(cohort=label, network=sk[0], threshold=sk[1], year=sk[2], spearman=np.nan))
    R = pd.DataFrame(rho); R.to_csv(OUT / 'A6_spearman_by_schedule.csv', index=False)
    plot = []
    for (label, thr, cad, hour, rule), d in b.groupby(['cohort', 'threshold', 'cadence', 'hour', 'rule']):
        sw = label == 'SWMP reserves'
        plot.append(dict(cohort=label, threshold=thr, cadence_weeks=cad, hour=hour, rule=rule,
                         detections_per_visit=hier_mean(d.assign(x=d.detections / d.visits), 'x', sw),
                         mean_regret=hier_mean(d, 'regret', sw)))
    pd.DataFrame(plot).to_csv(OUT / 'A6_plot_detections_vs_regret.csv', index=False)
    rs = R.groupby(['cohort', 'threshold']).spearman.agg(['count', 'median', 'mean',
                                                         lambda x: (x > 0).mean()]).rename(columns={'<lambda_0>': 'share_positive'})
    rs.to_csv(OUT / 'A6_spearman_summary.csv')
    print(rs)
    print('done')
