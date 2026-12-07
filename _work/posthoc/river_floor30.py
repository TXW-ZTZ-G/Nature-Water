"""POST HOC (added after all results were known): the river hour contrast at 3.0 mg/l without the gauges whose
USGS below-threshold suppression floor reaches 3.0 mg/l in 2021-2024 June-September (frame gauges with floors 3.0-3.7 mg/l). Same listing
table (r2R/R_site_listing.csv.gz), same state weighting and the frozen bootstrap (rivers_run.ber; B = 10,000, seed 20261201). The all-gauge
value reproduces RIV_sec_3_0_mg_l_four_weekly_dBER exactly (asserted). Writes r2P/P_river_floor30.json."""
import gzip, json, sys
from pathlib import Path
import numpy as np, pandas as pd
W = Path(__file__).resolve().parents[2] / '_work'; sys.path.insert(0, str(W / 'rivers'))
import rivers_run as RR  # noqa: E402

S = pd.read_csv(W / 'rivers/river_sites.csv', dtype=str)
J = json.loads(gzip.decompress((W / 'rivers/river_series_metadata.json.gz').read_bytes()))
feats = J['features']
meta = {f['properties']['id']: f['properties'] for f in feats}
T = pd.read_csv(W / 'r2R/R_site_listing.csv.gz')
frame = set(T.site)


def floor(series):
    p = meta.get(series, {}); out = []
    for th in p.get('thresholds') or []:
        if th.get('Type') != 'ThresholdBelow':
            continue
        for per in th.get('Periods', []):
            if not per.get('SuppressData'):
                continue
            st, en = per['StartTime'][:10], per['EndTime'][:10]
            # overlaps any 2021-2024 June-September
            if any(st <= f'{y}-09-30' and en >= f'{y}-06-01' for y in range(2021, 2025)):
                out.append(float(per['ReferenceValue']))
    return max(out) if out else None


S['floor'] = S.series.map(floor)
S = S[S.site.isin(frame)]
hi = S[S.floor >= 3.0]
print('frame gauges', len(S), '| floor >= 3.0:', len(hi), '| floors', sorted(hi.floor.unique()))
print('states of the', len(hi), ':', hi.state.value_counts().to_dict())
P = T[(T.threshold == 3.0) & (T.cadence == 4)]
out = dict(floor_ge_3_gauges=int(len(hi)), floors=sorted(float(x) for x in hi.floor.unique()), floor_sites=sorted(hi.site))
for lab, sub in (('all', P), ('excluding floor >= 3.0', P[~P.site.isin(hi.site)])):
    keys = sorted(sub.state.unique())
    b12, fa12, fi12 = RR.ber(sub, '12', keys); b07, fa07, fi07 = RR.ber(sub, '7', keys)
    idx = np.random.default_rng(20261201).integers(0, len(keys), (10000, len(keys)))
    r12 = RR.ber(sub, '12', keys, idx)[0]; r07 = RR.ber(sub, '7', keys, idx)[0]
    d = r12 - r07; lo, hi_ = np.nanpercentile(d, [2.5, 97.5])
    exc = (sub.T_time > .10)
    out[lab] = dict(gauges=int(len(sub)), exceeding=int(exc.sum()), exceeding_states=int(sub[exc].state.nunique()), dBER=float(b12 - b07), lo=float(lo), hi=float(hi_))
    print(f'{lab}: gauges {len(sub)}, exceeding {int(exc.sum())} in {sub[exc].state.nunique()} states; dBER 12-07 = {100*(b12-b07):.2f} ({100*lo:.2f} to {100*hi_:.2f})')

assert abs(out['all']['dBER'] - 0.1547605360368492) < 1e-9, out['all']
json.dump(out, open(W / 'r2P/P_river_floor30.json', 'w'), indent=1)
print('written r2P/P_river_floor30.json')
