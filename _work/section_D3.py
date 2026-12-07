"""Round 2, Section D3 (SI; exploratory, descriptive): per-reserve descriptors vs per-reserve lever effects.

Frame: the 20 SWMP reserves, A-frame station-days (readings_swmp*, identical station-days at every threshold),
quarter-hour values from E2_days_swmp.
Descriptors (per reserve):
  diel_range      mean over station-days of (daily max - daily min) of quarter-hour DO (mg/L)
  share_below_L   mean over panel stations of the station's share of valid quarter-hours below L
  median_minus_L  median of all quarter-hour DO readings of the reserve minus L (mg/L)
  sites           number of stations on the reserve's schedule panels (scores_swmp)
Outcomes (per reserve):
  scoring_effect  r2A4/A4_per_unit_effects.csv, 'scoring min vs count | 4wk 12:00' (negative = minimum ranking better)
  conflict_excess r2C/C1_relabelling_null_by_unit.csv (coverage definition): (sum observed - sum null mean) / schedules
Spearman rank correlation per threshold (2.0, 3.2, 4.0, 5.0; 4 descriptors x 2 outcomes x 4 thresholds = 32 tests,
not adjusted; descriptive). Outputs: r2D/D3_reserve_descriptors.csv, r2D/D3_spearman.csv
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

W = Path(__file__).resolve().parents[1] / '_work'; T = W / 'tables'; OUT = W / 'r2D'
sys.path.insert(0, str(W))
from section_D import e2_flags  # noqa: E402

r = pd.read_csv(T / 'readings_swmp_A4.csv.gz', parse_dates=['day'])
r = r[r.threshold == 4.0].reset_index(drop=True)
_, _, v = e2_flags('swmp', r, 4)
r['range'] = np.nanmax(v, 1) - np.nanmin(v, 1)
s = pd.concat([pd.read_csv(T / 'scores_swmp.csv.gz', usecols=['network', 'station']),
               pd.read_csv(T / 'scores_swmp_A4.csv.gz', usecols=['network', 'station'])]).drop_duplicates()
sites = s.groupby('network').station.nunique()
eff = pd.read_csv(W / 'r2A4/A4_per_unit_effects.csv')
eff = eff[(eff.cohort == 'SWMP reserves') & (eff.contrast == 'scoring min vs count | 4wk 12:00')]
cu = pd.read_csv(W / 'r2C/C1_relabelling_null_by_unit.csv'); cu = cu[cu.cohort == 'SWMP reserves']
ce = cu.groupby(['network', 'threshold']).apply(lambda d: (d.observed.sum() - d.null_mean.sum()) / d.schedules.sum(),
                                                include_groups=False).rename('conflict_excess')

rows = []
for thr in (2.0, 3.2, 4.0, 5.0):
    low = v < thr; fin = np.isfinite(v)
    st = pd.DataFrame(dict(network=r.network, station=r.station, low=low.sum(1), valid=fin.sum(1)))
    share = st.groupby(['network', 'station'])[['low', 'valid']].sum().eval('low / valid').groupby(level=0).mean()
    med = pd.Series({n: np.nanmedian(v[(r.network == n).to_numpy()]) - thr for n in r.network.unique()})
    for n in sorted(r.network.unique()):
        e = eff[eff.unit.eq(n) & eff.threshold.eq(thr)]
        rows.append(dict(network=n, threshold=thr, diel_range=r.range[r.network == n].mean(), share_below_L=share[n],
                         median_minus_L=med[n], sites=int(sites.get(n, 0)),
                         scoring_effect=e.d_regret.iat[0] if len(e) else np.nan,
                         scoring_schedules=int(e.schedules.iat[0]) if len(e) else 0,
                         conflict_excess=ce.get((n, thr), np.nan)))
D = pd.DataFrame(rows); D.to_csv(OUT / 'D3_reserve_descriptors.csv', index=False)
sp = []
for thr, d in D.groupby('threshold'):
    for x in ('diel_range', 'share_below_L', 'median_minus_L', 'sites'):
        for y in ('scoring_effect', 'conflict_excess'):
            q = d[[x, y]].dropna()
            rho, p = spearmanr(q[x], q[y])
            sp.append(dict(threshold=thr, descriptor=x, outcome=y, reserves=len(q), spearman=rho, p_two_sided=p))
SP = pd.DataFrame(sp); SP.to_csv(OUT / 'D3_spearman.csv', index=False)
pd.set_option('display.width', 200)
print(D.round(3).to_string(index=False)); print(SP.round(3).to_string(index=False))
