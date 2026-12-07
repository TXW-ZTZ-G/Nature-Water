"""POST HOC (written after all design-search results were known).
The design search's selected design (alternating 07:00/12:00 visits, 10% rule; selected in every split) against midday visits under the
binomial rule, re-scored with starts too small for a rule counted in NEITHER error share (the accounting of the other analyses),
instead of as not listed (the design search's accounting). The selection is kept as executed; nothing is re-selected.
Data: r2E/E_listing_probabilities.csv.gz (frozen listing probabilities per site; SWMP reserves 2021-2024, 4.0 mg/l, four-weekly;
designs 'cb_half_early_07_12' = the design search's 'alt' pattern, and '12'). Truth: share of quarter-hours below 4.0 > 0.10.
Aggregation: site -> reserve mean -> equal-weight reserves (as the frozen code). Balanced error = (FA + FI) / 2 (= the loss at w = 0.5).
Check before computing: under the design search's accounting (too few samples = not listed) these tables must reproduce the design
search's test-data rates printed in r2F/F_primary.json (12+BINOM90 and alt+RAW, FA and FI) to 1e-12, else the script stops.
Interval: reserve-cluster bootstrap, B = 10,000, default_rng(20261129) (the listing audit's generator and draw), paired.
Output: r2P/P_design_primary_accounting.json."""
import json
from pathlib import Path
import numpy as np, pandas as pd

W = Path(__file__).resolve().parents[2] / '_work'
E = pd.read_csv(W / 'r2E/E_listing_probabilities.csv.gz', float_precision='round_trip'); E['design'] = E.design.astype(str)
E = E[(E.cohort == 'SWMP reserves') & (E.threshold == 4.0) & (E.cadence == 4)]
F = json.load(open(W / 'r2F/F_primary.json', encoding='utf8'))
D = {'sel': ('cb_half_early_07_12', 'RAW'), 'mid': ('12', 'BINOM90')}
T = {k: E[E.design == d].set_index('station') for k, (d, _) in D.items()}
st = T['mid'].index; assert T['sel'].index.equals(st) or set(T['sel'].index) == set(st)
exc = T['mid'].T_time > .10
net = T['mid'].network
keys = sorted(net.unique())


def rates(k, basis, idx=None):
    d, r = D[k]; t = T[k].reindex(st)
    fa_site = t[f'Pnot_{r}'] + (t[f'Pins_{r}'] if basis == 'iii' else 0)          # declared attaining (+ too few samples, basis iii)
    fi_site = t[f'Plist_{r}']
    fa = fa_site[exc].groupby(net[exc]).mean().reindex(keys).to_numpy(); fi = fi_site[~exc].groupby(net[~exc]).mean().reindex(keys).to_numpy()
    if idx is None:
        return np.nanmean(fa), np.nanmean(fi)
    return np.nanmean(fa[idx], 1), np.nanmean(fi[idx], 1)


# reproduction check against the design search (its accounting)
chk = {}
for k, name in (('mid', '12+BINOM90'), ('sel', 'alt+RAW')):
    fa, fi = rates(k, 'iii'); chk[name] = (fa, fi)
print('reproduction (design-search accounting):', {k: (round(100 * v[0], 3), round(100 * v[1], 3)) for k, v in chk.items()})
ref = {k: (F['test_by_design'][k]['FA'], F['test_by_design'][k]['FI']) for k in ('12+BINOM90', 'alt+RAW')}
for k, v in ref.items():
    assert abs(chk[k][0] - v[0]) < 1e-12 and abs(chk[k][1] - v[1]) < 1e-12, (k, chk[k], v)
print('checked against F_primary.json:', sorted(ref) if ref else 'NO FA/FI keys found in F_primary.json -- compare by hand')
import warnings
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    idx = np.random.default_rng(20261129).integers(0, len(keys), size=(10000, len(keys)))
    out = {}
    for basis in ('i', 'iii'):
        (fs, ifs), (fm, ifm) = rates('sel', basis), rates('mid', basis)
        (FS, IS), (FM, IM) = rates('sel', basis, idx), rates('mid', basis, idx)
        d = (fs + ifs) / 2 - (fm + ifm) / 2; rep = (FS + IS) / 2 - (FM + IM) / 2; rep = rep[np.isfinite(rep)]
        lo, hi = np.quantile(rep, [.025, .975])
        out[basis] = dict(sel_FA=fs, sel_FI=ifs, mid_FA=fm, mid_FI=ifm, dBER=d, lo=float(lo), hi=float(hi), undefined=int(10000 - len(rep)))
res = dict(label='POST HOC', definition=__doc__.split('\n')[1].strip(), sites=int(len(st)), reserves=len(keys), exceeding_sites=int(exc.sum()),
           neither_share=out['i'], not_listed=out['iii'])
json.dump(res, open(W / 'r2P/P_design_primary_accounting.json', 'w'), indent=1, default=float)
for b, o in out.items():
    print(b, {k: round(100 * v, 2) if isinstance(v, float) else v for k, v in o.items()})
