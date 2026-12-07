"""C12 (audit round, 2026-12-03; post hoc, descriptive). Arithmetic of the primary frame of the site-specific translation:
77 listing sites -> sites with an eligible 2017-2020 calibration day (K_sites_primary) -> minus sites whose four-weekly schedules
average fewer than ten samples -> minus sites without an admissible 14-day deployment. Sources: r2K/K_result_primary.json,
r2K/K_sites_primary.csv.gz, r2E/E_listing_probabilities.csv.gz. Output: _work/r2AUD/C12_translation_frame.json."""
import json, sys
from pathlib import Path
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
W = Path(__file__).resolve().parents[2] / '_work'
K = json.load(open(W / 'r2K/K_result_primary.json'))
S = pd.read_csv(W / 'r2K/K_sites_primary.csv.gz')
E = pd.read_csv(W / 'r2E/E_listing_probabilities.csv.gz')
E = E[(E.cohort == 'SWMP reserves') & (E.threshold == 4.0) & (E.cadence == 4) & (E.design.astype(str) == '12')]
site_col = 'site' if 'site' in S.columns else 'station'
in_K = set(S[site_col]); in_E = set(E.station)
missing = sorted(in_E - in_K)
low = S[S.n4_mean < 10] if 'n4_mean' in S.columns else None
out = dict(status='post hoc (audit round, 2026-12-03)', listing_sites=len(in_E), with_2017_2020_calibration=len(in_K),
           without_2017_2020_calibration=missing, excluded_mean_n_below_10=K['excluded_n4_below_10']['sites'],
           after_exclusion=K['sites_total'], without_admissible_14_day_deployment=K['no_deployment_by_D']['14'],
           primary_sites=K['primary']['sites'], primary_reserves=K['primary']['clusters'])
assert len(in_K - in_E) == 0
assert out['with_2017_2020_calibration'] - out['excluded_mean_n_below_10'] == out['after_exclusion']
assert out['after_exclusion'] - out['without_admissible_14_day_deployment'] == out['primary_sites']
json.dump(out, open(W / 'r2AUD/C12_translation_frame.json', 'w', encoding='utf8'), indent=1)
print(json.dumps(out, indent=1))
