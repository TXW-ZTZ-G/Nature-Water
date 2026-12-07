"""Section E secondary: Chesapeake Zone-3 three-summer design (plan s1; CB_ZONE3 in listing_rules.csv).

Windows: rolling 3-summer windows 2021-23 and 2022-24 (SWMP), 2020-22/2021-23/2022-24 (Maryland), 2008-10/2009-11
(Narragansett). Each summer (1 Jun - 30 Sep, 122 days) is split into 10 consecutive near-equal date strata
(numpy.array_split of the 122 dates). A site-window enters if every stratum of every summer has >= 1 eligible weekday
(common support, Mon-Fri). Calendars: 1,000 random paired calendars per window; per stratum one eligible weekday drawn
uniformly (shared by both designs); per year 5 of the 10 strata drawn as 'early' and shared by all sites of a cluster
(reserve) in that year, as in the manuscript's S20 replay. Designs: all-midday 12:00 vs CB-half-early (07:00 in the
early strata, 12:00 otherwise; i.e. 50% before 09:00 local daylight time). Rules: CB_ZONE3 (n = 30, list if k >= 4)
primary for this design; BINOM90 and VAR_SMITH_A90 at n = 30 as descriptive. Truth: T_time over the window.
"""
import numpy as np, pandas as pd
from section_E_plan import load, supports, decide, OUT, THRESHOLDS

RNG = np.random.default_rng(20261130)
CAL = 1000
COH = {'swmp': ('SWMP reserves', [(2021, 2022, 2023), (2022, 2023, 2024)]),
       'md': ('Maryland 2020-24', [(2020, 2021, 2022), (2021, 2022, 2023), (2022, 2023, 2024)]),
       'ri': ('Narragansett 2008-11', [(2008, 2009, 2010), (2009, 2010, 2011)])}


def strata(year):
    days = pd.date_range(f'{year}-06-01', f'{year}-09-30')
    return [set(s) for s in np.array_split(days, 10)]


rows = []
for code, (label, wins) in COH.items():
    V, meta = load(code); _, full = supports(V)
    m = meta.loc[full].copy(); m['year'] = m.day.dt.year
    m = m.loc[m.day.dt.dayofweek.lt(5)]
    for years in wins:
        for net, g in m.loc[m.year.isin(years)].groupby('network'):
            # early-strata allocation per year, shared by the cluster's sites: (CAL, 3, 10) booleans
            early = np.zeros((CAL, 3, 10), bool)
            for c in range(CAL):
                for y in range(3):
                    early[c, y, RNG.choice(10, 5, replace=False)] = True
            for st, s in g.groupby('station'):
                cand = []
                ok = True
                for y, yr in enumerate(years):
                    days = s.loc[s.year.eq(yr)]
                    for j, stra in enumerate(strata(yr)):
                        rid = days.index[days.day.isin(stra)].to_numpy()
                        if not len(rid):
                            ok = False; break
                        cand.append(rid)
                    if not ok:
                        break
                if not ok:
                    continue
                pick = np.stack([RNG.choice(r, CAL) for r in cand], axis=1)     # (CAL, 30) row ids
                mid = V[pick, 48].astype(float)
                ea = np.where(early.reshape(CAL, 30), V[pick, 28], V[pick, 48]).astype(float)
                idx = s.index.to_numpy()
                for L in THRESHOLDS:
                    v = V[idx]; t_time = np.sum(v < L) / np.isfinite(v).sum()
                    rec = dict(cohort=label, network=net, station=st, window='-'.join(map(str, years)), threshold=L,
                               T_time=t_time, T_daymin=np.mean(np.nanmin(v, 1) < L))
                    for dname, X in (('all_midday_12', mid), ('cb_half_early_07_12', ea)):
                        d, k = decide(X, L)
                        rec[f'Plist_CB_ZONE3_{dname}'] = np.mean(k >= 4)
                        rec[f'Plist_BINOM90_{dname}'] = np.mean(d['BINOM90'] == 1)
                        rec[f'Plist_VAR_SMITH_A90_{dname}'] = np.mean(d['VAR_SMITH_A90'] == 1)
                        rec[f'share_k0_{dname}'] = np.mean(k == 0)
                    rows.append(rec)
    print(label, 'site-windows', sum(r['cohort'] == label for r in rows) // len(THRESHOLDS), flush=True)
pd.DataFrame(rows).to_csv(OUT / 'E_cb_zone3_probabilities.csv', index=False)
print('written')
