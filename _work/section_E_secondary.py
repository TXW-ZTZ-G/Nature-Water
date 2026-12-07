"""Section E secondary tables (descriptive, no significance testing; plan s5).

S1 all cells: FA / FI / BER / P(insufficient) per cohort x threshold x cadence x design x rule, T_time and T_daymin truth,
   reserve-cluster (SWMP) or site-cluster (regional) 95% intervals, B = 2,000 for the grid.
S2 zero-count among truly impaired site-windows (T_time): share of schedule starts with k = 0, k distribution, sampled
   minimum and margin (min - L) when k = 0.
S3 flips vs 12:00 for every design and rule.
S4 Chesapeake 3-summer design: FA/FI/BER for CB_ZONE3, BINOM90, VAR_SMITH_A90 under all-midday vs CB-half-early.
S5 assumption checks summary (Shapiro-Wilk, skew).
S6 visibility: hour-specific fraction below L vs all-day fraction, share of sub-threshold quarter-hours in 06-18 h.
S7 listing-probability curve data vs T_time (pooled windows).
"""
import numpy as np, pandas as pd
from section_E_plan import OUT, RULES, DESIGNS, load, supports, windows, THRESHOLDS

rng = np.random.default_rng(20261131 % 2**32)
BG = 2000
T = pd.read_csv(OUT / 'E_listing_probabilities.csv.gz'); T['design'] = T.design.astype(str)
CL = {'SWMP reserves': 'network', 'Maryland 2020-24': 'station', 'Narragansett 2008-11': 'station'}


def faFI(df, rule, truth, cl, idx=None, keys=None):
    imp = df[truth] > .10
    fa = df[imp].groupby(cl)[f'Pnot_{rule}'].mean().reindex(keys).to_numpy()
    fi = df[~imp].groupby(cl)[f'Plist_{rule}'].mean().reindex(keys).to_numpy()
    if idx is None:
        return np.nanmean(fa) if np.isfinite(fa).any() else np.nan, np.nanmean(fi) if np.isfinite(fi).any() else np.nan
    with np.errstate(all='ignore'):
        return np.nanmean(fa[idx], 1), np.nanmean(fi[idx], 1)


rows = []
for (coh, L, cad, des), d in T.groupby(['cohort', 'threshold', 'cadence', 'design']):
    cl = CL[coh]; keys = sorted(d[cl].unique()); idx = rng.integers(0, len(keys), (BG, len(keys)))
    for truth in ('T_time', 'T_daymin'):
        n_imp = int((d[truth] > .10).sum())
        for r in RULES:
            fa, fi = faFI(d, r, truth, cl, keys=keys); FA, FI = faFI(d, r, truth, cl, idx, keys)
            q = lambda x: np.nanquantile(x, [.025, .975]) if np.isfinite(x).any() else (np.nan, np.nan)
            rows.append(dict(cohort=coh, threshold=L, cadence_weeks=cad, design=des, rule=r, truth=truth,
                             site_windows=len(d), impaired=n_imp, FA_estimable=n_imp >= 10,
                             FA=fa, FA_lo=q(FA)[0], FA_hi=q(FA)[1], FI=fi, FI_lo=q(FI)[0], FI_hi=q(FI)[1],
                             BER=(fa + fi) / 2, BER_lo=q((FA + FI) / 2)[0], BER_hi=q((FA + FI) / 2)[1],
                             P_insufficient=d[f'Pins_{r}'].mean(), mean_n=d.mean_n.mean()))
pd.DataFrame(rows).to_csv(OUT / 'E_S1_all_cells.csv', index=False)

# S2 zero counts
Z = pd.read_csv(OUT / 'E_zero_count_starts.csv.gz', dtype={'design': str})
z = []
for (coh, L, cad, des), d in Z.groupby(['cohort', 'threshold', 'cadence', 'design']):
    cl = CL[coh]
    per = d.assign(z=(d.k == 0).astype(float)).groupby(cl).z.mean()
    zz = d[d.k == 0]; kc = d.k.clip(upper=5).value_counts(normalize=True).reindex(range(6), fill_value=0)
    z.append(dict(cohort=coh, threshold=L, cadence_weeks=cad, design=des,
                  impaired_site_windows=d.station.nunique(), starts=len(d), share_k0_cluster_mean=per.mean(),
                  share_k0_pooled=(d.k == 0).mean(), **{f'share_k_{i}{"+" if i == 5 else ""}': kc[i] for i in range(6)},
                  median_n=d.n.median(), k0_min_median=zz.sample_min.median(), k0_min_q25=zz.sample_min.quantile(.25),
                  k0_min_q75=zz.sample_min.quantile(.75), k0_margin_median=(zz.sample_min - L).median(),
                  k0_margin_q25=(zz.sample_min - L).quantile(.25), k0_margin_q75=(zz.sample_min - L).quantile(.75),
                  k0_share_margin_le_0_5=((zz.sample_min - L) <= .5).mean() if len(zz) else np.nan))
pd.DataFrame(z).to_csv(OUT / 'E_S2_zero_counts.csv', index=False)

# S3 flips vs 12:00
f = []
for (coh, L, cad), d in T.groupby(['cohort', 'threshold', 'cadence']):
    cl = CL[coh]; b = d[d.design == '12'].set_index('station')
    for des in DESIGNS:
        if des == '12':
            continue
        a = d[d.design == des].set_index('station')
        for r in RULES:
            fl = ((a[f'Plist_{r}'] >= .5) != (b[f'Plist_{r}'] >= .5)).astype(float)
            per = fl.groupby(a[cl] if cl != 'station' else fl.index).mean()
            f.append(dict(cohort=coh, threshold=L, cadence_weeks=cad, design=des, rule=r, site_windows=len(fl),
                          flip_cluster_mean=per.mean(), n_flip=int(fl.sum())))
pd.DataFrame(f).to_csv(OUT / 'E_S3_flips_vs_noon.csv', index=False)

# S4 Chesapeake design
cb = pd.read_csv(OUT / 'E_cb_zone3_probabilities.csv'); s4 = []
for (coh, L), d in cb.groupby(['cohort', 'threshold']):
    cl = CL[coh]; keys = sorted(d[cl].unique()); idx = rng.integers(0, len(keys), (BG, len(keys)))
    imp = d.T_time > .10
    for r in ('CB_ZONE3', 'BINOM90', 'VAR_SMITH_A90'):
        out = {}
        for des in ('all_midday_12', 'cb_half_early_07_12'):
            p = f'Plist_{r}_{des}'
            fa = (1 - d[imp][p]).groupby(d[imp][cl]).mean().reindex(keys).to_numpy()
            fi = d[~imp][p].groupby(d[~imp][cl]).mean().reindex(keys).to_numpy()
            with np.errstate(all='ignore'):
                out[des] = (np.nanmean(fa), np.nanmean(fi), np.nanmean(fa[idx], 1), np.nanmean(fi[idx], 1))
        dB = (out['all_midday_12'][2] + out['all_midday_12'][3]) / 2 - (out['cb_half_early_07_12'][2] + out['cb_half_early_07_12'][3]) / 2
        fl = ((d[f'Plist_{r}_all_midday_12'] >= .5) != (d[f'Plist_{r}_cb_half_early_07_12'] >= .5)).mean()
        s4.append(dict(cohort=coh, threshold=L, rule=r, site_windows=len(d), impaired=int(imp.sum()),
                       FA_midday=out['all_midday_12'][0], FA_half_early=out['cb_half_early_07_12'][0],
                       FI_midday=out['all_midday_12'][1], FI_half_early=out['cb_half_early_07_12'][1],
                       dBER_midday_minus_half_early=(out['all_midday_12'][0] + out['all_midday_12'][1]) / 2 -
                       (out['cb_half_early_07_12'][0] + out['cb_half_early_07_12'][1]) / 2,
                       dBER_lo=np.nanquantile(dB, .025), dBER_hi=np.nanquantile(dB, .975), flip_pooled=fl,
                       share_k0_midday_impaired=d[imp].share_k0_all_midday_12.mean(),
                       share_k0_half_early_impaired=d[imp].share_k0_cb_half_early_07_12.mean()))
pd.DataFrame(s4).to_csv(OUT / 'E_S4_chesapeake_design.csv', index=False)

# S5 assumption checks
K = pd.read_csv(OUT / 'E_assumption_checks.csv')
K.groupby(['cohort', 'hour']).agg(windows=('station', 'size'), share_shapiro_p_lt_0_05=('shapiro_p', lambda x: (x < .05).mean()),
                                  median_skew=('skew', 'median')).reset_index().to_csv(OUT / 'E_S5_assumptions.csv', index=False)

# S6 visibility and S7 curves
vis = []
for code, coh, years in (('swmp', 'SWMP reserves', range(2021, 2025)), ('md', 'Maryland 2020-24', range(2020, 2025)),
                         ('ri', 'Narragansett 2008-11', range(2008, 2012))):
    V, meta = load(code); _, full = supports(V); wins = windows(meta, full, years)
    for (net, st), w in wins.groupby(['network', 'station']):
        v = V[w.index.to_numpy()]
        for L in THRESHOLDS:
            low = v < L; allf = low.sum() / np.isfinite(v).sum()
            r = dict(cohort=coh, network=net, station=st, threshold=L, T_time=allf,
                     share_low_in_06_18=low[:, 24:72].sum() / low.sum() if low.sum() else np.nan)
            for h in (6, 7, 8, 10, 12, 14, 16):
                r[f'frac_at_{h:02d}'] = np.mean(v[:, h * 4] < L)
            vis.append(r)
pd.DataFrame(vis).to_csv(OUT / 'E_S6_visibility.csv', index=False)
bins = [0, .02, .05, .08, .10, .12, .15, .20, .30, .50, 1.0001]
cur = []
for (coh, L, cad, des), d in T.groupby(['cohort', 'threshold', 'cadence', 'design']):
    for b, g in d.groupby(pd.cut(d.T_time, bins, right=False), observed=True):
        for r in ('BINOM90', 'VAR_SMITH_A90', 'RAW', 'BINOM80'):
            cur.append(dict(cohort=coh, threshold=L, cadence_weeks=cad, design=des, rule=r, bin=str(b),
                            T_time_median=g.T_time.median(), site_windows=len(g), P_list=g[f'Plist_{r}'].mean(),
                            P_insufficient=g[f'Pins_{r}'].mean()))
pd.DataFrame(cur).to_csv(OUT / 'E_S7_listing_curves.csv', index=False)
print('secondary written')
