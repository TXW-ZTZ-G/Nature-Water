"""Section E follow-ups F6, F7b, F8b, F9. These tables were first produced by inline commands; this script
reproduces them from the same inputs with the same code so that they can be regenerated.
F6   r2E/followup/F6_extended_data_table.csv, F6_RAW_reversal_by_threshold.csv  (pivots of r2E/E_S1_all_cells.csv)
F7b  r2E/followup/F7b_RAW_hour_contrast_4wk.csv  (raw rule, 12:00 vs 07:00, four-weekly, paired, reserve-cluster bootstrap)
F8b  r2E/followup/F8b_fiprone_reserve_weighted.csv  (share of non-exceeding sites that unlimited 07:00 sampling would list)
F9   r2E/followup/F9_cb_zone3_workload.csv  (Chesapeake isolated-waters design: expected sites listed, FA, FI by window)
Usage: python section_E_followup2.py [output_dir]   (default: r2E/followup)"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

W = Path(__file__).resolve().parents[1] / '_work'; E = W / 'r2E'
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else E / 'followup'; OUT.mkdir(parents=True, exist_ok=True)

# ---- F6
s = pd.read_csv(E / 'E_S1_all_cells.csv'); s = s[(s.truth == 'T_time')]
rules = ['RAW', 'BINOM80', 'BINOM90', 'CA_LIST', 'VAR_SMITH_A90', 'VAR_SMITH_A80', 'VAR_LOGNORMAL']
w = s[s.rule.isin(rules)].pivot_table(index=['cohort', 'threshold', 'cadence_weeks', 'design'], columns='rule', values=['BER', 'FA', 'FI']).round(4)
w.columns = [f'{a}_{b}' for a, b in w.columns]; w.reset_index().to_csv(OUT / 'F6_extended_data_table.csv', index=False)
r = s[(s.cohort == 'SWMP reserves') & (s.rule == 'RAW') & s.design.isin(['7', '12'])].pivot_table(index=['threshold', 'cadence_weeks'], columns='design', values=['BER', 'FA', 'FI'])
r.columns = [f'{a}_{b}' for a, b in r.columns]; r['dBER_12_minus_07'] = r['BER_12'] - r['BER_7']; r = r.round(3)
r.to_csv(OUT / 'F6_RAW_reversal_by_threshold.csv')

# ---- F7b (fresh import of section_E_contrasts: its bootstrap stream starts as in the original run)
sys.path.insert(0, str(W))
import section_E_contrasts as ec  # noqa: E402
T = ec.T; rows = []
for L in (2.0, 3.2, 4.0, 5.0):
    Q = T[(T.cohort == 'SWMP reserves') & (T.threshold == L) & (T.cadence == 4)]
    rr = ec.paired(Q[Q.design == '12'], Q[Q.design == '7'], 'RAW', 'RAW', cl='network')
    rows.append(dict(threshold=L, cadence_weeks=4, rule='RAW', **{k: rr[k] for k in ('BER_a', 'BER_b', 'dBER', 'dBER_lo', 'dBER_hi', 'FA_a', 'FA_b', 'FI_a', 'FI_b', 'flip')}))
pd.DataFrame(rows).to_csv(OUT / 'F7b_RAW_hour_contrast_4wk.csv', index=False)

# ---- F8b
D = pd.read_csv(E / 'followup/F8_diel_position_by_window.csv')
rows = []
for L, d in D.groupby('threshold'):
    ne = d[d.T_time <= .10]
    rows.append(dict(threshold=L, non_exceeding=len(ne), reserves_with_nonexceeding=ne.network.nunique(), fi_prone_n=int(ne.fi_prone.sum()),
                     unweighted=ne.fi_prone.mean(), reserve_weighted=ne.groupby('network').fi_prone.mean().mean()))
pd.DataFrame(rows).to_csv(OUT / 'F8b_fiprone_reserve_weighted.csv', index=False)

# ---- F9
cb = pd.read_csv(E / 'E_cb_zone3_probabilities.csv')
rows = []
for (coh, win, L), d in cb.groupby(['cohort', 'window', 'threshold']):
    imp = d.T_time > .1
    for des in ('all_midday_12', 'cb_half_early_07_12'):
        p = d[f'Plist_CB_ZONE3_{des}']
        rows.append(dict(cohort=coh, window=win, threshold=L, design=des, sites=len(d), exceeding=int(imp.sum()), expected_listed=p.sum(),
                         share_listed=p.mean(), FA=(1 - p[imp]).mean() if imp.any() else np.nan, FI=p[~imp].mean() if (~imp).any() else np.nan))
pd.DataFrame(rows).to_csv(OUT / 'F9_cb_zone3_workload.csv', index=False)
print('F6, F7b, F8b, F9 written to', OUT)
