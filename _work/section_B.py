"""Round 2, Section B (EXPLORATORY): prospective shortlist test.

Design, per network x summer:
  candidate sites: >= 35 eligible early days (1 Jun - 31 Jul) with readings at 07:00, 08:00 and 12:00, and >= 35 eligible
  late days (1 Aug - 30 Sep; >= 87/96 valid quarter-hours); a panel needs >= 3 sites (reserves; Maryland/Narragansett
  as regional replications).
  schedules: fortnightly visits on one weekday (Mon-Fri) and start phase (0, 1), June-July; a site needs >= 3 visits.
  shortlist: top round(0.2 n) sites (minimum 1) by the count rule (fraction of visits below L) or the minimum rule
  (lowest visit reading); remaining ties resolved uniformly (expected inclusion weights); frozen at 31 July.
  outcome: August-September low-oxygen hours at each site (quarter-hours below L x 0.25 on eligible late days).
  regret = (oracle - covered) / oracle, oracle = best same-size list on late hours; evaluable if the oracle cutoff > 0.
Thresholds 2.0, 3.2, 4.0 (primary), 5.0 mg l-1; visit hours 07:00, 12:00 (08:00 sensitivity).
Aggregation: schedules -> network-summer -> network -> across networks; reserve-cluster bootstrap (B = 10,000);
Maryland and Narragansett: summers resampled (few summers). Outputs: r2B/.
"""
from pathlib import Path
import numpy as np, pandas as pd
from section_E_plan import load

W = Path(__file__).resolve().parents[1] / '_work'; OUT = W / 'r2B'; OUT.mkdir(exist_ok=True)
THRESHOLDS = (2.0, 3.2, 4.0, 5.0); HOURS = (7, 8, 12); B = 10000
rng = np.random.default_rng(20261204)


def top_weights(scores, k):
    cutoff = np.sort(scores)[-k]
    high = scores > cutoff; tied = scores == cutoff
    return high.astype(float) + tied * ((k - high.sum()) / tied.sum())


def panels(code, years):
    V, meta = load(code)
    meta = meta.assign(year=meta.day.dt.year, month=meta.day.dt.month)
    meta = meta[meta.year.isin(years)]
    vis_ok = np.isfinite(V[:, [28, 32, 48]]).all(1)
    for (net, yr), m in meta.groupby(['network', 'year']):
        early = m[m.month.isin([6, 7]) & vis_ok[m.index]]
        late = m[m.month.isin([8, 9])]
        ne = early.groupby('station').size(); nl = late.groupby('station').size()
        sites = sorted(set(ne.index[ne >= 35]) & set(nl.index[nl >= 35]))
        if len(sites) >= 3:
            yield net, yr, V, early[early.station.isin(sites)], late[late.station.isin(sites)], sites


def run(code, label, years):
    rows = []
    for net, yr, V, early, late, sites in panels(code, years):
        lv = V[late.index.to_numpy()].astype(float)
        k = max(1, round(.2 * len(sites)))
        wk = (early.day - pd.Timestamp(f'{yr}-06-01')).dt.days // 7
        for L in THRESHOLDS:
            lh = pd.Series((lv < L).sum(1) * .25, index=late.index).groupby(late.station).sum().reindex(sites).to_numpy()
            if np.sort(lh)[-k] <= 0:
                continue
            oracle = top_weights(lh, k) @ lh
            for wd in range(5):
                for ph in (0, 1):
                    s = early[(early.day.dt.dayofweek == wd) & (wk % 2 == ph)]
                    nv = s.groupby('station').size().reindex(sites).fillna(0)
                    if (nv < 3).any():
                        continue
                    for h in HOURS:
                        x = pd.Series(V[s.index.to_numpy(), h * 4].astype(float), index=s.index)
                        g = x.groupby(s.station)
                        frac = (x < L).groupby(s.station).mean().reindex(sites).to_numpy()
                        mn = g.min().reindex(sites).to_numpy()
                        for rule, sc in (('count', frac), ('min', -mn)):
                            w = top_weights(sc, k); cov = w @ lh
                            rows.append(dict(cohort=label, network=net, year=yr, threshold=L, weekday=wd, phase=ph, hour=h,
                                             rule=rule, sites=len(sites), capacity=k, covered_hours=cov, oracle_hours=oracle,
                                             late_total_hours=lh.sum(), regret=(oracle - cov) / oracle,
                                             count_all_zero=bool(frac.max() == 0), visits=int(nv.sum())))
    return pd.DataFrame(rows)


def hier(df, col, sw):
    ys = df.groupby(['network', 'year'])[col].mean()
    return (ys.groupby(level=0).mean() if sw else ys).dropna().to_numpy()


def est(df, col, sw):
    per = hier(df, col, sw)
    if len(per) < 2:
        return (per.mean() if len(per) else np.nan), np.nan, np.nan, len(per)
    sims = per[rng.integers(0, len(per), (B, len(per)))].mean(1)
    return per.mean(), *np.quantile(sims, [.025, .975]), len(per)


if __name__ == '__main__':
    R = pd.concat([run('swmp', 'SWMP reserves', range(2021, 2025)), run('md', 'Maryland 2020-24', range(2020, 2025)),
                   run('ri', 'Narragansett 2008-11', range(2008, 2012))], ignore_index=True)
    R.to_csv(OUT / 'B_cells.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
    K = ['cohort', 'network', 'year', 'threshold', 'weekday', 'phase']
    out = []
    for (coh, L), d in R.groupby(['cohort', 'threshold']):
        sw = coh == 'SWMP reserves'
        piv = d.pivot_table(index=K, columns=['hour', 'rule'], values='regret')
        z = d[d.rule == 'count'].pivot_table(index=K, columns='hour', values='count_all_zero')
        base = piv.reset_index()[K]
        for name, a, b in ((f'min vs count | 12:00', (12, 'min'), (12, 'count')), (f'min vs count | 07:00', (7, 'min'), (7, 'count')),
                           (f'07 vs 12 | count', (7, 'count'), (12, 'count')), (f'07 vs 12 | min', (7, 'min'), (12, 'min')),
                           (f'08 vs 12 | count', (8, 'count'), (12, 'count'))):
            j = base.assign(d=(piv[a] - piv[b]).to_numpy(), ra=piv[a].to_numpy(), rb=piv[b].to_numpy(),
                            zero12=z[12].to_numpy().astype(bool))
            for stratum, q in (('all', j), ('12:00 count informative', j[~j.zero12])):
                if q.empty:
                    continue
                e, lo, hi, nu = est(q, 'd', sw)
                out.append(dict(cohort=coh, threshold=L, contrast=name, stratum=stratum, schedules=len(q), units=nu,
                                regret_a=est(q, 'ra', sw)[0], regret_b=est(q, 'rb', sw)[0], d_regret=e, lo=lo, hi=hi,
                                share_count_all_zero_12=j.zero12.mean() if stratum == 'all' else np.nan,
                                network_summers=q.groupby(['network', 'year']).ngroups))
    O = pd.DataFrame(out); O.to_csv(OUT / 'B_contrasts.csv', index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200)
    print(O[O.stratum == 'all'].round(3).to_string(index=False))
    print(O[(O.stratum != 'all') & (O.cohort == 'SWMP reserves')].round(3).to_string(index=False))
