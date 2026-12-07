"""Section B addendum (EXPLORATORY): hour contrasts in the stratum of
schedules whose sample held >= 1 low reading in BOTH arms (count not all-zero at either hour), the analogue of the
pre-declared secondary stratum S2 in r2A4. Reads r2B/B_cells.csv.gz unchanged; same estimator as section_B.py
(schedules -> network-summer -> network -> across networks; reserve-cluster bootstrap, B = 10,000; new seed).
Output: r2B/B_contrasts_S2.csv
"""
from pathlib import Path
import numpy as np, pandas as pd

W = Path(__file__).resolve().parents[1] / '_work'; OUT = W / 'r2B'; B = 10000
rng = np.random.default_rng(20261208)
K = ['cohort', 'network', 'year', 'threshold', 'weekday', 'phase']


def est(df, col, sw):
    ys = df.groupby(['network', 'year'])[col].mean()
    per = (ys.groupby(level=0).mean() if sw else ys).dropna().to_numpy()
    if len(per) < 2:
        return (per.mean() if len(per) else np.nan), np.nan, np.nan, len(per)
    sims = per[rng.integers(0, len(per), (B, len(per)))].mean(1)
    return per.mean(), *np.quantile(sims, [.025, .975]), len(per)


R = pd.read_csv(OUT / 'B_cells.csv.gz')
out = []
for (coh, L), d in R.groupby(['cohort', 'threshold']):
    sw = coh == 'SWMP reserves'
    piv = d.pivot_table(index=K, columns=['hour', 'rule'], values='regret')
    z = d[d.rule == 'count'].pivot_table(index=K, columns='hour', values='count_all_zero').astype(bool)
    base = piv.reset_index()[K]
    for name, a, b in (('07 vs 12 | count', (7, 'count'), (12, 'count')), ('07 vs 12 | min', (7, 'min'), (12, 'min')),
                       ('08 vs 12 | count', (8, 'count'), (12, 'count'))):
        both = (~z[a[0]] & ~z[b[0]]).to_numpy()
        j = base.assign(d=(piv[a] - piv[b]).to_numpy())
        for stratum, q in (('all', j), ('both arms informative', j[both])):
            if q.empty:
                continue
            e, lo, hi, nu = est(q, 'd', sw)
            out.append(dict(cohort=coh, threshold=L, contrast=name, stratum=stratum, schedules=len(q), units=nu,
                            network_summers=q.groupby(['network', 'year']).ngroups, d_regret=e, lo=lo, hi=hi))
O = pd.DataFrame(out); O.to_csv(OUT / 'B_contrasts_S2.csv', index=False)
pd.set_option('display.width', 200)
print(O[O.cohort == 'SWMP reserves'].round(3).to_string(index=False))
