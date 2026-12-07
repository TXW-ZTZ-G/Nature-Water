"""A4 reporting layer (pre-declared in r2A4/PREDECLARE.txt): P1-P3 verdicts overall and within strata S / S2,
and paired comparisons Q1-Q3 at all four thresholds. Same hierarchical mean and cluster bootstrap as section_A.py.
"""
from pathlib import Path
import numpy as np, pandas as pd

W = Path(__file__).resolve().parents[1] / '_work'
OUT = W / 'r2A4'
K = ['network', 'threshold', 'year', 'weekday', 'phase']
B = 10000
rng = np.random.default_rng(20261202)
cells = pd.read_csv(OUT / 'A_cells_by_schedule.csv.gz'); cells = cells[cells.capacity_mode == 'rule20']
COH = {'SWMP reserves': 'swmp', 'Maryland 2020-24': 'md', 'Narragansett 2008-11': 'ri'}

lowmax = {}
for lab, code in COH.items():
    s = pd.concat([pd.read_csv(W / f'tables/scores_{code}.csv.gz'), pd.read_csv(W / f'tables/scores_{code}_A4.csv.gz')])
    s = s[s.cutoff_positive]
    lowmax[lab] = s.groupby(K + ['cadence', 'hour']).low_count.max()


def arm(lab, thr, cad, hour, rule):
    d = cells[(cells.cohort == lab) & (cells.threshold == thr) & (cells.cadence == cad) & (cells.hour == hour) & (cells.rule == rule)]
    return d.set_index(K).regret


def has_low(lab, thr, cad, hour):
    lm = lowmax[lab]
    x = lm.xs((cad, hour), level=['cadence', 'hour'])
    return x[x.index.get_level_values('threshold') == thr] > 0


def hier_boot(j, sw):
    ys = j.groupby(['network', 'year']).d.mean()
    per = (ys.groupby(level=0).mean() if sw else ys).to_numpy()
    est = per.mean()
    if len(per) < 2:
        return est, np.nan, np.nan, len(per)
    sims = per[rng.integers(0, len(per), (B, len(per)))].mean(1)
    return est, *np.quantile(sims, [.025, .975]), len(per)


def verdict(d, lo, hi):
    if abs(d) >= .05 and (lo > 0 or hi < 0):
        return 'MATERIAL'
    if lo <= 0 <= hi and abs(d) < .025:
        return 'NULL'
    return 'INCONCLUSIVE'


SPECS = {'P1 decision: min vs count | 4wk 12:00': ((4, 12, 'min'), (4, 12, 'count')),
         'P2 hour: 08 vs 12 | 4wk count': ((4, 8, 'count'), (4, 12, 'count')),
         'P3 cadence: weekly vs 4wk | 12:00 count': ((1, 12, 'count'), (4, 12, 'count')),
         'Q1 4wk count 08 vs weekly count 12': ((4, 8, 'count'), (1, 12, 'count')),
         'Q2 4wk min 12 vs weekly count 12': ((4, 12, 'min'), (1, 12, 'count')),
         'Q3 4wk min 08 vs weekly count 12': ((4, 8, 'min'), (1, 12, 'count'))}

rows = []
for lab in COH:
    sw = lab == 'SWMP reserves'
    for thr in (2.0, 3.2, 4.0, 5.0):
        S_ref = has_low(lab, thr, 4, 12)
        for name, (a, b) in SPECS.items():
            j = pd.DataFrame(dict(ra=arm(lab, thr, *a), rb=arm(lab, thr, *b))).dropna()
            j['d'] = j.ra - j.rb
            s_a = has_low(lab, thr, a[0], a[1]).reindex(j.index).fillna(False)
            s_b = has_low(lab, thr, b[0], b[1]).reindex(j.index).fillna(False)
            j['S'] = S_ref.reindex(j.index).fillna(False).to_numpy()
            j['S2'] = (s_a & s_b).to_numpy()
            j = j.reset_index()
            for stratum, q in (('overall', j), ('S: 4wk 12:00 sample has >=1 low reading', j[j.S]),
                               ('S2: both arms have >=1 low reading', j[j.S2])):
                if q.empty:
                    continue
                e, lo, hi, nu = hier_boot(q, sw)
                rows.append(dict(cohort=lab, threshold=thr, contrast=name, stratum=stratum, schedules=len(q), units=nu,
                                 regret_a=q.groupby(['network', 'year']).ra.mean().groupby(level=0).mean().mean() if sw else q.groupby('year').ra.mean().mean(),
                                 regret_b=q.groupby(['network', 'year']).rb.mean().groupby(level=0).mean().mean() if sw else q.groupby('year').rb.mean().mean(),
                                 d_regret=e, lo=lo, hi=hi,
                                 verdict=verdict(e, lo, hi) if name.startswith('P') else '',
                                 improved=int((q.d < -1e-9).sum()), unchanged=int((q.d.abs() <= 1e-9).sum()),
                                 worsened=int((q.d > 1e-9).sum())))
R = pd.DataFrame(rows); R.to_csv(OUT / 'A4_primary_and_paired.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 300); pd.set_option('display.max_colwidth', 45)
show = R[(R.cohort == 'SWMP reserves')]
print(show[['threshold', 'contrast', 'stratum', 'schedules', 'regret_a', 'regret_b', 'd_regret', 'lo', 'hi', 'verdict']].round(3).to_string(index=False))
