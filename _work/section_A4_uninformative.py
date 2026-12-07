"""Section A addendum: share of uninformative count-rule cells (all sites zero) by cadence x hour, and
regret of count vs min within informative / uninformative strata, with cluster-bootstrap 95% intervals.

Hierarchy: schedules -> (network, summer) -> network -> across networks (reserves); schedules -> summer -> mean.
Bootstrap: 10,000 draws over reserves (SWMP) or summers (Maryland, Narragansett). Seed 20261126.
"""
import numpy as np, pandas as pd
K = ['network', 'threshold', 'year', 'weekday', 'phase']
B = 10000
rng = np.random.default_rng(20261126)
c = pd.read_csv('r2A4/A_cells_by_schedule.csv.gz'); c = c[c.capacity_mode == 'rule20']

def hier(df, col, sw):
    ys = df.groupby(['network', 'year'])[col].mean()
    return (ys.groupby(level=0).mean() if sw else ys)

def est_ci(df, col, sw):
    per = hier(df, col, sw).dropna().to_numpy()
    if len(per) == 0:
        return np.nan, np.nan, np.nan, 0
    if len(per) < 2:
        return per.mean(), np.nan, np.nan, 1
    sims = per[rng.integers(0, len(per), size=(B, len(per)))].mean(1)
    lo, hi = np.quantile(sims, [.025, .975])
    return per.mean(), lo, hi, len(per)

rows = []
for code, lab in [('swmp', 'SWMP reserves'), ('md', 'Maryland 2020-24'), ('ri', 'Narragansett 2008-11')]:
    sw = code == 'swmp'
    s = pd.concat([pd.read_csv(f'tables/scores_{code}.csv.gz'), pd.read_csv(f'tables/scores_{code}_A4.csv.gz')]); s = s[s.cutoff_positive]
    z = s.groupby(K + ['cadence', 'hour']).low_count.max().eq(0).rename('uninformative').reset_index()
    for thr in (2.0, 3.2, 4.0, 5.0):
        for cad in (4, 2, 1):
            for h in (8, 12):
                x = c[(c.cohort == lab) & (c.threshold == thr) & (c.cadence == cad) & (c.hour == h)]
                p = x.pivot_table(index=K, columns='rule', values='regret').reset_index().merge(
                    z[(z.cadence == cad) & (z.hour == h)], on=K)
                p['d'] = p['min'] - p['count']; p['u'] = p.uninformative.astype(float)
                share, slo, shi, n_units = est_ci(p, 'u', sw)
                r = dict(cohort=lab, threshold=thr, cadence_weeks=cad, hour=h, schedules=len(p), units=n_units,
                         share_uninformative=share, share_lo=slo, share_hi=shi,
                         n_uninformative=int(p.uninformative.sum()), n_informative=int((~p.uninformative).sum()))
                for flag, name in ((False, 'informative'), (True, 'uninformative')):
                    q = p[p.uninformative == flag]
                    for col, tag in (('count', 'regret_count'), ('min', 'regret_min'), ('d', 'd_min_minus_count')):
                        e, lo, hi, nu = est_ci(q, col, sw)
                        r[f'{name}_{tag}'] = e; r[f'{name}_{tag}_lo'] = lo; r[f'{name}_{tag}_hi'] = hi
                    r[f'{name}_units'] = nu
                rows.append(r)
out = pd.DataFrame(rows)
out.to_csv('r2A4/A5c_uninformative_by_hour_cadence.csv', index=False)
pd.set_option('display.width', 250)
show = out[['cohort', 'threshold', 'cadence_weeks', 'hour', 'schedules', 'share_uninformative', 'share_lo', 'share_hi',
            'informative_d_min_minus_count', 'informative_d_min_minus_count_lo', 'informative_d_min_minus_count_hi',
            'uninformative_d_min_minus_count', 'uninformative_d_min_minus_count_lo', 'uninformative_d_min_minus_count_hi']]
print(show.round(3).to_string(index=False))
