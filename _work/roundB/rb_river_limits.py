"""River limits with unlimited samples.
Descriptive, computed after the river results were known; no interval.

p_h = share of a site's eligible 2021-24 window days whose h:00 reading is below 4.0 mg/l (V[rows, 4h] < 4.0 over the window rows;
every window day has a valid reading at the candidate hours by the supports rule, asserted). False-attainment limit at h = share of
truly exceeding sites (T_time > 0.10, section_E_plan.truth) with p_h <= 0.10; false-impairment limit = share of the other sites with
p_h > 0.10. Cluster-weighted (site means within cluster, then equal cluster weights), plus pooled counts.
Check first: the same code on the reserve frame (SWMP 2021-24, cluster = reserve) must give FA(12) 0.1131 and FI(07) 0.3385, as
r2E/followup/F3_asymptotes_4.0.csv (all four hours there are compared exactly). Writes r2Y/Y_river_limits.json."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

W = Path(__file__).resolve().parents[2] / '_work'
for p in (W, W / 'rivers'):
    sys.path.insert(0, str(p))
from section_E_plan import load, supports, windows, truth  # noqa: E402
import rivers_run as RR  # noqa: E402

L = 4.0


def limits(V, w, hours):
    recs = []
    for (net, st), g in w.groupby(['network', 'station']):
        idx = g.index.to_numpy(); r = dict(cluster=net, site=st, T_time=truth(V, idx, L)[0])
        for h in hours:
            x = V[idx, 4 * h].astype(float)
            assert np.isfinite(x).all(), (st, h)
            r[f'p_{h}'] = float(np.mean(x < L))
        recs.append(r)
    S = pd.DataFrame(recs); exc = S.T_time > .10; out = {}
    for h in hours:
        fa = (S[exc].assign(v=S[exc][f'p_{h}'] <= .10).groupby('cluster').v.mean())
        fi = (S[~exc].assign(v=S[~exc][f'p_{h}'] > .10).groupby('cluster').v.mean())
        out[h] = dict(FA=float(fa.mean()), FI=float(fi.mean()), FA_count=int((S[exc][f'p_{h}'] <= .10).sum()), exceeding=int(exc.sum()),
                      FI_count=int((S[~exc][f'p_{h}'] > .10).sum()), others=int((~exc).sum()),
                      clusters_FA=int(fa.size), clusters_FI=int(fi.size))
    return out, S


V, meta = load('swmp'); _, full = supports(V); we = windows(meta, full, range(2021, 2025))
ref = pd.read_csv(W / 'r2E/followup/F3_asymptotes_4.0.csv', float_precision='round_trip')
chk, _ = limits(V, we, [int(h) for h in ref.hour])
for _, r in ref.iterrows():
    h = int(r.hour)
    assert abs(chk[h]['FA'] - r.FA_asymptote) <= 1e-12 and abs(chk[h]['FI'] - r.FI_asymptote) <= 1e-12, ('reserve check failed', h, chk[h], dict(r))
print('reserve check OK: FA12', round(chk[12]['FA'], 4), 'FI07', round(chk[7]['FI'], 4))
S_ = pd.read_csv(W / 'rivers/river_sites.csv'); man = pd.read_csv(W / 'rivers/river_manifest.csv')
Vr, M, _ = RR.build(S_, man); _, fullr = supports(Vr); wr = windows(M, fullr, range(2021, 2025))
res, Sr = limits(Vr, wr, [7, 12])
assert res[7]['exceeding'] == 50 and res[7]['others'] == 467
out = dict(label='descriptive, computed after the river results were known', criterion=L, tolerance=.10, reserve_check={str(h): v for h, v in chk.items()},
           rivers={str(h): v for h, v in res.items()}, weighting='site indicator, mean within jurisdiction, then equal jurisdiction weights')
json.dump(out, open(W / 'r2Y/Y_river_limits.json', 'w'), indent=1)
Sr.to_csv(W / 'r2Y/Y_river_limits_sites.csv', index=False)
print(json.dumps(out['rivers'], indent=1))
