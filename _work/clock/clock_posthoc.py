"""POST HOC sensitivities of statement (i) (added after the estuarine B results were read), and the
frozen-vs-amended comparison for deviation 1. Reads only r2Q outputs; changes no rule. Writes r2Q/Q_posthoc_*.csv."""
import json
import numpy as np, pandas as pd
from pathlib import Path

Q = Path(__file__).resolve().parents[2] / '_work/r2Q'; F = Q / 'frozen_version_before_dev1'


def national(D):
    """Equal-weight mixture of the state clocks in D (rows = quarter-hours 05:00..20:45; columns = usable states), as clock_run.clocks."""
    nat = D.mean(1).to_numpy(); cum = np.cumsum(nat); i = int(np.searchsorted(cum, .5))
    qh = [int(h) * 4 + int(m) // 15 for h, m in (s.split(':') for s in D.index)]
    return float(nat[np.array(qh) < 36].sum()), D.index[i]


if __name__ == '__main__':
    D = pd.read_csv(Q / 'Q_clock_distributions.csv', index_col=0)
    share, med = national(D); rows = [dict(sensitivity='all usable states (amended, deviation 1)', states=D.shape[1], share_before_0900=share, median_lst=med)]
    for s in D.columns:
        sh, m = national(D.drop(columns=s))
        rows.append(dict(sensitivity=f'leave out {s}', states=D.shape[1] - 1, share_before_0900=sh, median_lst=m))
    T = pd.DataFrame(rows); T.to_csv(Q / 'Q_posthoc_national_leave_one_state_out.csv', index=False)
    loo = T.iloc[1:]
    print('national (amended):', round(share, 4), med, '| states', D.shape[1])
    print('leave-one-state-out: share before 09:00 range', round(loo.share_before_0900.min(), 4), '-', round(loo.share_before_0900.max(), 4),
          '| medians', sorted(loo.median_lst.unique()))
    print('  extremes:', loo.loc[loo.share_before_0900.idxmin(), 'sensitivity'], '/', loo.loc[loo.share_before_0900.idxmax(), 'sensitivity'])
    print('without Arkansas:', T[T.sensitivity == 'leave out Arkansas'][['share_before_0900', 'median_lst']].to_dict('records'))
    # frozen vs amended
    a, b = json.load(open(F / 'Q_clocks.json')), json.load(open(Q / 'Q_clocks.json'))
    print('national frozen :', a['national']); print('national amended:', b['national'])
    print('usable states added:', sorted(set(b['usable_states']) - set(a['usable_states'])), 'removed:', sorted(set(a['usable_states']) - set(b['usable_states'])))
    print('orgs passing frozen/amended:', a['organisations_passing'], b['organisations_passing'])
    print('losses frozen :', a['screening_losses']); print('losses amended:', b['screening_losses'])
    Sa, Sb = pd.read_csv(F / 'Q_organisation_screening.csv'), pd.read_csv(Q / 'Q_organisation_screening.csv')
    m = Sa.merge(Sb, on='organisation', suffixes=('_f', '_a')); print('orgs whose pass changed:', m[m.passes_f != m.passes_a].organisation.tolist())
    Ba, Bb = pd.read_csv(F / 'Q_clock_by_state.csv'), pd.read_csv(Q / 'Q_clock_by_state.csv')
    mb = Ba.merge(Bb, on='state', how='outer', suffixes=('_f', '_a'), indicator=True)
    chg = mb[(mb._merge != 'both') | (mb.activities_f != mb.activities_a) | (mb.median_lst_f != mb.median_lst_a)]
    print('state rows changed:\n', chg.to_string(index=False))
    Ra, Rb = pd.read_csv(F / 'Q_replay_estuaries.csv'), pd.read_csv(Q / 'Q_replay_estuaries.csv')
    C = Ra[['design', 'FA', 'FI', 'BER', 'sites', 'clusters', 'exceeding_sites']].merge(Rb[['design', 'FA', 'FI', 'BER', 'FA_ci', 'FI_ci', 'BER_ci', 'sites', 'clusters', 'exceeding_sites']], on='design', suffixes=('_frozen', '_amended'))
    C.to_csv(Q / 'Q_posthoc_frozen_vs_amended_estuaries.csv', index=False)
    with pd.option_context('display.width', 300, 'display.max_columns', 30, 'display.max_colwidth', 50):
        print(C.to_string(index=False))
    sa, sb = pd.read_csv(F / 'Q_replay_sites_estuaries.csv'), pd.read_csv(Q / 'Q_replay_sites_estuaries.csv')
    j = sa.merge(sb, on='site', suffixes=('_f', '_a'))
    cols = [c for c in sa.columns if c not in ('cluster', 'site', 'state')]
    print('sites frozen/amended:', len(sa), len(sb), '| new sites:', sorted(set(sb.site) - set(sa.site)), '| lost:', sorted(set(sa.site) - set(sb.site)))
    print('common sites, all per-site values identical:', all(np.allclose(j[c + '_f'], j[c + '_a'], equal_nan=True) for c in cols))
    print('skipped amended:', pd.read_csv(Q / 'Q_replay_skipped_estuaries.csv').state.value_counts().to_dict())
