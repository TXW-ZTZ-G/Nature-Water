"""Severity of the sites that four-weekly midday sampling would leave unlisted (exploratory; computation fixed in
_review/small_items_wording.md s2 before this script was written).
Population: reserve sites truly exceeding 4.0 mg/l (T_time > 10%) with P(not listed) >= 0.5 under BINOM90 at 12:00, four-weekly
(r2E/E_listing_probabilities.csv.gz; the same 0.5 decision rule as the flip rate).
Quantity: per site, the share of its window's days (listing frame, 2021-2024) whose daily minimum was below 2.0 mg/l.
Aggregation: mean over sites within a reserve, then over reserves; 95% percentile interval from 10,000 reserve-cluster resamples.
Output: _work/r2S/S_severity.json."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

W = Path(__file__).resolve().parents[1] / '_work'; sys.path.insert(0, str(W))
from section_E_plan import load, supports, windows  # noqa: E402
OUT = W / 'r2S'; OUT.mkdir(exist_ok=True)
B = 10000; SEED = 20261127

V, meta = load('swmp'); _, full = supports(V); w = windows(meta, full, range(2021, 2025))
P = pd.read_csv(W / 'r2E/E_listing_probabilities.csv.gz')
P = P[(P.cohort == 'SWMP reserves') & (P.threshold == 4.0) & (P.cadence == 4) & (P.design.astype(str) == '12')].set_index('station')
pop = P[(P.T_time > .10) & (P.Pnot_BINOM90 >= .5)].index
rows = []
for st, g in w[w.station.isin(pop)].groupby('station'):
    v = V[g.index.to_numpy()]
    rows.append(dict(network=g.network.iloc[0], station=st, days=len(g), share_daymin_below2=float(np.mean(np.nanmin(v, 1) < 2.0))))
S = pd.DataFrame(rows)
r = S.groupby('network').share_daymin_below2.mean()
keys = sorted(r.index); vals = r.reindex(keys).to_numpy()
idx = np.random.default_rng(SEED).integers(0, len(keys), size=(B, len(keys)))
boot = vals[idx].mean(1)
res = dict(mean=float(vals.mean()), lo=float(np.quantile(boot, .025)), hi=float(np.quantile(boot, .975)), sites=len(S),
           reserves=len(keys), status='exploratory')
S.to_csv(OUT / 'S_severity_sites.csv', index=False)
json.dump(res, open(OUT / 'S_severity.json', 'w'), indent=1)
print(res)
