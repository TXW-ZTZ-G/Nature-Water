"""Section E follow-up F7: paired reserve-cluster contrast BINOM90 12:00 vs 07:00 at each
cadence and threshold (same paired() as the primary contrasts; descriptive secondary for cadences other than 28 days).
Output: r2E/followup/F7_hour_contrast_by_cadence.csv
"""
import pandas as pd
import section_E_contrasts as ec

rows = []
T = ec.T
for L in (2.0, 3.2, 4.0, 5.0):
    P = T[(T.cohort == 'SWMP reserves') & (T.threshold == L)]
    for cad in (4, 2, 1):
        Q = P[P.cadence == cad]
        r = ec.paired(Q[Q.design == '12'], Q[Q.design == '7'], 'BINOM90', 'BINOM90', cl='network')
        rows.append(dict(threshold=L, cadence_weeks=cad, **{k: r[k] for k in (
            'BER_a', 'BER_b', 'dBER', 'dBER_lo', 'dBER_hi', 'FA_a', 'FA_b', 'FI_a', 'FI_b', 'flip', 'flip_lo', 'flip_hi',
            'site_windows', 'impaired', 'clusters')}))
out = pd.DataFrame(rows)
out.to_csv(ec.OUT / 'followup/F7_hour_contrast_by_cadence.csv', index=False)
print(out.round(4).to_string(index=False))
