"""EXPLORATORY: does the early-hour over-statement grow as the criterion approaches typical
daytime oxygen?  For each reserve site-window and threshold L (2.0, 3.2, 4.0, 5.0):
  T_time   = share of all quarter-hours below L
  p_day    = share of daytime (06:00-17:45) quarter-hours below L  -> the criterion's percentile in daytime readings
  f07, f12 = share of days with the 07:00 / 12:00 reading below L
  over07   = f07 - T_time  (early over-statement, absolute);  under12 = T_time - f12
  fi_prone = not truly exceeding (T_time <= 0.10) but f07 > 0.10  (would be falsely listed in the large-sample limit)
Summaries by p_day bins and by threshold; Spearman correlations with reserve-cluster bootstrap (10,000).
Output: r2E/followup/F8_diel_position_by_window.csv, F8_diel_position_summary.csv
"""
import numpy as np, pandas as pd
from scipy import stats
from section_E_plan import load, supports, windows, OUT

rng = np.random.default_rng(20261203)
V, meta = load('swmp'); _, full = supports(V); w = windows(meta, full, range(2021, 2025))
rows = []
for (net, st), g in w.groupby(['network', 'station']):
    v = V[g.index.to_numpy()].astype(float)
    day = v[:, 24:72]
    for L in (2.0, 3.2, 4.0, 5.0):
        T_time = np.sum(v < L) / np.isfinite(v).sum()
        rows.append(dict(network=net, station=st, threshold=L, T_time=T_time,
                         p_day=np.sum(day < L) / np.isfinite(day).sum(),
                         f07=np.mean(v[:, 28] < L), f12=np.mean(v[:, 48] < L)))
D = pd.DataFrame(rows)
D['over07'] = D.f07 - D.T_time; D['under12'] = D.T_time - D.f12
D['fi_prone'] = (D.T_time <= .10) & (D.f07 > .10)
D.to_csv(OUT / 'followup/F8_diel_position_by_window.csv', index=False)


def boot_rho(x, y, cl):
    keys = np.unique(cl); idx = {k: np.flatnonzero(cl == k) for k in keys}
    sims = []
    for _ in range(10000):
        pick = np.concatenate([idx[k] for k in rng.choice(keys, len(keys))])
        sims.append(stats.spearmanr(x[pick], y[pick]).statistic)
    return np.nanquantile(sims, [.025, .975])


summ = []
for L, d in D.groupby('threshold'):
    nonex = d[d.T_time <= .10]
    summ.append(dict(group=f'threshold {L:g}', site_windows=len(d), median_p_day=d.p_day.median(),
                     median_over07=d.over07.median(), median_under12=d.under12.median(),
                     non_exceeding=len(nonex), fi_prone=int(nonex.fi_prone.sum()),
                     fi_prone_share=nonex.fi_prone.mean() if len(nonex) else np.nan))
bins = [0, .01, .05, .10, .25, 1.0001]
for b, d in D.groupby(pd.cut(D.p_day, bins, right=False), observed=True):
    nonex = d[d.T_time <= .10]
    summ.append(dict(group=f'p_day {b}', site_windows=len(d), median_p_day=d.p_day.median(),
                     median_over07=d.over07.median(), median_under12=d.under12.median(),
                     non_exceeding=len(nonex), fi_prone=int(nonex.fi_prone.sum()),
                     fi_prone_share=nonex.fi_prone.mean() if len(nonex) else np.nan))
x, cl = D.p_day.to_numpy(), D.network.to_numpy()
for name, y in (('over07', D.over07.to_numpy()), ('under12', D.under12.to_numpy())):
    rho = stats.spearmanr(x, y).statistic; lo, hi = boot_rho(x, y, cl)
    summ.append(dict(group=f'Spearman p_day vs {name} (all thresholds pooled)', site_windows=len(D),
                     median_p_day=np.nan, median_over07=rho, median_under12=np.nan, non_exceeding=lo, fi_prone=hi,
                     fi_prone_share=np.nan))
S = pd.DataFrame(summ); S.to_csv(OUT / 'followup/F8_diel_position_summary.csv', index=False)
pd.set_option('display.width', 220)
print(S.round(4).to_string(index=False))
