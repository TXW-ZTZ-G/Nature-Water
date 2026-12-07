"""C6 and C7 (audit round, 2026-12-03; post hoc, descriptive).
C6: the forward straddle tests that were not evaluable: straddling sites and clusters per test, from the frozen outputs
    r2N/A_straddle_heldout.csv and A_straddle_rivers.csv, and the evaluability floor coded in amplification/amplification_run.py:190-191
    (>= 5 straddling and >= 5 non-straddling sites, each group in >= 3 clusters).
C7: river straddle shares on one base, all 467 unimpaired gauges (T_time <= 0.10 at 4.0 mg/l): gauges that straddle the tolerance
    at 07:00 (same-window class, r2N/A_straddle_classes_rivers.csv.gz) and their share of the summed four-weekly 07:00 listing
    probability (r2R/R_site_listing.csv.gz, Plist_7). Pooled and jurisdiction-weighted shares.
Output: _work/r2AUD/C6_C7_straddle.json."""
import json, sys
from pathlib import Path
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
W = Path(__file__).resolve().parents[2] / '_work'
out = dict(status='post hoc (audit round, 2026-12-03)')
rows = []
for f in ('A_straddle_heldout.csv', 'A_straddle_rivers.csv'):
    d = pd.read_csv(W / 'r2N' / f)
    d = d[d.version == 'forward']
    for r in d.itertuples():
        rows.append(dict(file=f, analysis=r.dataset, quantity=r.quantity, straddling_sites=int(r.straddling_sites), straddling_clusters=int(r.straddling_clusters),
                         non_straddling_sites=int(r.non_straddling_sites), non_straddling_clusters=int(r.non_straddling_clusters), evaluable=bool(r.evaluable)))
out['C6_forward_tests'] = rows
out['C6_floor'] = 'at least 5 straddling and 5 non-straddling sites, each group in at least 3 clusters (amplification_run.py:190-191; spec _review/amplification_addendum.md s3)'
out['C6_not_evaluable'] = [r for r in rows if not r['evaluable']]

R = pd.read_csv(W / 'r2R/R_site_listing.csv.gz'); R = R[(R.threshold == 4.0) & (R.cadence == 4)]
C = pd.read_csv(W / 'r2N/A_straddle_classes_rivers.csv.gz')
C = C[C.y0.isna()].drop_duplicates('station')                     # same-window classes (one row per gauge)
assert len(C) == 517 and set(C.station) == set(R.site)
U = R[R.T_time <= .10].merge(C[['station', 'strad07', 's07', 's_all']], left_on='site', right_on='station')
assert len(U) == 467
U['strad07'] = U.strad07.astype(str).eq('True')
s = U[U.strad07]
out['C7'] = dict(unimpaired_gauges=len(U), jurisdictions=int(U.state.nunique()), straddling_07=int(len(s)), straddling_jurisdictions=int(s.state.nunique()),
                 share_pooled=len(s) / len(U), share_jurisdiction_weighted=float(U.groupby('state').strad07.mean().mean()),
                 share_of_summed_Plist07_at_straddling=float(s.Plist_7.sum() / U.Plist_7.sum()),
                 summed_Plist07=float(U.Plist_7.sum()), summed_Plist07_straddling=float(s.Plist_7.sum()),
                 note='base: all 467 unimpaired gauges, including those whose four-weekly schedules average fewer than ten samples; the registry row '
                      'STR_rivers_same_D_FI07_share_errors_at_straddling (0.9268) used the 391 gauges with at least ten')
json.dump(out, open(W / 'r2AUD/C6_C7_straddle.json', 'w', encoding='utf8'), indent=1)
print(json.dumps(out, indent=1))
