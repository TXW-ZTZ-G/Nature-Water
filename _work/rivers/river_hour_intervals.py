"""Rivers deviation #2 (reporting addition): 95% intervals for FA, FI and BER at each visit hour, from the SAME
state-cluster bootstrap as the frozen primary (rivers_run.contrast: keys = sorted states of the 4.0 mg/l four-weekly listing table,
idx = default_rng(20261201).integers(0, len(keys), (10,000, len(keys))), rivers_run.ber unchanged). Assertions (stop otherwise):
the point FA/FI/BER at every hour equal r2R/R_fa_fi_by_hour.csv exactly, and the dFA and dFI intervals rebuilt from these replicates
equal r2R/R_primary.json exactly. Output: r2R/R_fa_fi_by_hour_intervals.csv."""
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd

W = Path(__file__).resolve().parents[2] / '_work'; sys.path.insert(0, str(W / 'rivers'))
import rivers_run as RR  # noqa: E402

P = pd.read_csv(W / 'r2R/R_site_listing.csv.gz'); P = P[(P.threshold == 4.0) & (P.cadence == 4)]
keys = sorted(P.state.unique()); idx = np.random.default_rng(RR.SEED).integers(0, len(keys), size=(RR.B, len(keys)))
ref = pd.read_csv(W / 'r2R/R_fa_fi_by_hour.csv', float_precision='round_trip').set_index('hour'); prim = json.load(open(W / 'r2R/R_primary.json'))
rows, reps = [], {}
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    for h in RR.HOURS:
        b, fa, fi = RR.ber(P, h, keys); rb = RR.ber(P, h, keys, idx); reps[h] = rb
        assert (b, fa, fi) == (ref.loc[int(h), 'BER'], ref.loc[int(h), 'FA'], ref.loc[int(h), 'FI']), f'point mismatch at {h}'
        q = lambda x: np.quantile(x[np.isfinite(x)], [.025, .975]).tolist()
        rows.append(dict(hour=int(h), BER=b, BER_lo=q(rb[0])[0], BER_hi=q(rb[0])[1], FA=fa, FA_lo=q(rb[1])[0], FA_hi=q(rb[1])[1],
                         FI=fi, FI_lo=q(rb[2])[0], FI_hi=q(rb[2])[1], sites=int(P.site.nunique()), jurisdictions=len(keys)))
    for e, k in (('dFA', 1), ('dFI', 2)):
        d = reps['12'][k] - reps['7'][k]; lo, hi = np.quantile(d[np.isfinite(d)], [.025, .975]).tolist()
        assert (lo, hi) == (prim[f'{e}_lo'], prim[f'{e}_hi']), f'{e} interval not reproduced: {(lo, hi)} vs {(prim[e + "_lo"], prim[e + "_hi"])}'
pd.DataFrame(rows).to_csv(W / 'r2R/R_fa_fi_by_hour_intervals.csv', index=False)
print('assertions passed: points at 7 hours and the primary dFA/dFI intervals reproduced exactly')
print(pd.DataFrame(rows).round(4).to_string(index=False))
