"""Section E stage 4-5: pre-specified primary contrasts (computed once) and secondary tables.

Primary frame: SWMP reserves, L = 4.0 mg/L, T_time truth, 28-day cadence. Reserve-cluster bootstrap B = 10,000.
Materiality: plan s7, implemented in section_E_plan.classify (coded before this script ran).
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from section_E_plan import classify, OUT

B = 10000
rng = np.random.default_rng(20261129)
T = pd.read_csv(OUT / 'E_listing_probabilities.csv.gz')
C = pd.read_csv(OUT / 'E_ncurves.csv.gz')
Z = pd.read_csv(OUT / 'E_zero_count_starts.csv.gz', dtype={'design': str})
T['design'] = T.design.astype(str)


def clusters_of(df, cohort):
    return 'network' if cohort == 'SWMP reserves' else 'station'


def fa_fi(df, rule, truth='T_time', cl='network'):
    imp = df[truth] > .10
    fa = df.loc[imp].groupby(cl)[f'Pnot_{rule}'].mean()
    fi = df.loc[~imp].groupby(cl)[f'Plist_{rule}'].mean()
    ins = df.groupby(cl)[f'Pins_{rule}'].mean()
    return fa, fi, ins


def cell(df, rule, truth='T_time', cl='network', idx=None, keys=None):
    fa, fi, ins = fa_fi(df, rule, truth, cl)
    keys = keys if keys is not None else sorted(df[cl].unique())
    fa, fi = fa.reindex(keys).to_numpy(), fi.reindex(keys).to_numpy()
    if idx is None:
        return np.nanmean(fa), np.nanmean(fi)
    return np.nanmean(fa[idx], 1), np.nanmean(fi[idx], 1)


def boot_idx(n):
    return rng.integers(0, n, size=(B, n))


def ci(x):
    x = x[np.isfinite(x)]
    return tuple(np.quantile(x, [.025, .975])) if len(x) else (np.nan, np.nan)


def paired(dfa, dfb, ra, rb, truth='T_time', cl='network'):
    keys = sorted(set(dfa[cl]) | set(dfb[cl]))
    idx = boot_idx(len(keys))
    fa_a, fi_a = cell(dfa, ra, truth, cl); fa_b, fi_b = cell(dfb, rb, truth, cl)
    FA_a, FI_a = cell(dfa, ra, truth, cl, idx, keys); FA_b, FI_b = cell(dfb, rb, truth, cl, idx, keys)
    ber_a, ber_b = (fa_a + fi_a) / 2, (fa_b + fi_b) / 2
    d = ber_a - ber_b; D = (FA_a + FI_a) / 2 - (FA_b + FI_b) / 2
    # flip rate on identical dates: decision P(list) >= 0.5
    m = dfa.set_index(['network', 'station'])[[f'Plist_{ra}']].join(
        dfb.set_index(['network', 'station'])[[f'Plist_{rb}']].rename(columns={f'Plist_{rb}': 'b'}), how='inner')
    m['flip'] = ((m[f'Plist_{ra}'] >= .5) != (m.b >= .5)).astype(float)
    fr = m.reset_index().groupby(cl).flip.mean().reindex(keys).to_numpy()
    flip, FL = np.nanmean(fr), np.nanmean(fr[idx], 1)
    # leave-one-cluster-out
    loo = {}
    for i, k in enumerate(keys):
        keep = [j for j in range(len(keys)) if j != i]
        a = np.nanmean(cell(dfa, ra, truth, cl, np.array([keep]), keys)[0]) + np.nanmean(cell(dfa, ra, truth, cl, np.array([keep]), keys)[1])
        b = np.nanmean(cell(dfb, rb, truth, cl, np.array([keep]), keys)[0]) + np.nanmean(cell(dfb, rb, truth, cl, np.array([keep]), keys)[1])
        loo[k] = (a - b) / 2
    infl = [k for k, v in loo.items() if abs(v - d) > abs(d) / 2]
    imp = int((dfa[truth] > .10).sum())
    return dict(BER_a=ber_a, BER_b=ber_b, dBER=d, dBER_lo=ci(D)[0], dBER_hi=ci(D)[1],
                FA_a=fa_a, FA_b=fa_b, dFA=fa_a - fa_b, dFA_lo=ci(FA_a - FA_b)[0], dFA_hi=ci(FA_a - FA_b)[1],
                FI_a=fi_a, FI_b=fi_b, dFI=fi_a - fi_b, dFI_lo=ci(FI_a - FI_b)[0], dFI_hi=ci(FI_a - FI_b)[1],
                flip=flip, flip_lo=ci(FL)[0], flip_hi=ci(FL)[1], loo_min=min(loo.values()), loo_max=max(loo.values()),
                influential=';'.join(map(str, infl)), site_windows=len(dfa), impaired=imp, clusters=len(keys),
                Pins_a=dfa[f'Pins_{ra}'].mean(), Pins_b=dfb[f'Pins_{rb}'].mean())


def ncurve_equivalents(cohort, n0):
    c = C[C.cohort == cohort]
    tt = T[(T.cohort == cohort) & (T.threshold == 4.0)].drop_duplicates('station')[['network', 'station', 'T_time']]
    c = c.merge(tt, on=['network', 'station'])
    cl = clusters_of(c, cohort)
    keys = sorted(c[cl].unique())
    ns = sorted(c.n.unique())

    def curve(hour, col, idx=None):
        sub = c[c.hour == hour]; imp = sub.T_time > .10
        fa = sub[imp].assign(p=1 - sub[imp][col]).pivot_table(index=cl, columns='n', values='p').reindex(index=keys, columns=ns)
        fi = sub[~imp].pivot_table(index=cl, columns='n', values=col).reindex(index=keys, columns=ns)
        FA, FI = fa.to_numpy(), fi.to_numpy()
        if idx is None:
            return (np.nanmean(FA, 0) + np.nanmean(FI, 0)) / 2
        return (np.nanmean(FA[idx], 1) + np.nanmean(FI[idx], 1)) / 2     # (B, n)

    def nstar(base, target):
        ok = np.flatnonzero(base <= target + 1e-12)
        return ns[ok[0]] if len(ok) else np.inf
    i0 = ns.index(n0)
    base = curve(12, 'Plist_BINOM90')
    res = {}
    for name, hour, col in (('hour: 07 BINOM90', 7, 'Plist_BINOM90'), ('decision: 12 VAR_SMITH_A90', 12, 'Plist_VAR_SMITH_A90')):
        alt = curve(hour, col); target = alt[i0]; ns_ = nstar(base, target)
        idx = boot_idx(len(keys)); bb = curve(12, 'Plist_BINOM90', idx); aa = curve(hour, col, idx)
        eqs = np.array([nstar(bb[j], aa[j, i0]) for j in range(B)]) / n0
        res[name] = dict(n0=n0, target_BER=target, base_BER_at_n0=base[i0], n_star=ns_, equivalent=ns_ / n0,
                         eq_lo=np.quantile(eqs, .025, method='inverted_cdf'), eq_hi=np.quantile(eqs, .975, method='inverted_cdf'),
                         share_boot_censored=float(np.isinf(eqs).mean()))
    curves = pd.DataFrame(dict(n=ns, BER_12_BINOM90=base, BER_07_BINOM90=curve(7, 'Plist_BINOM90'),
                               BER_12_VAR90=curve(12, 'Plist_VAR_SMITH_A90'), BER_07_VAR90=curve(7, 'Plist_VAR_SMITH_A90')))
    return res, curves


if __name__ == '__main__':
    report = {}
    for cohort in ('SWMP reserves', 'Maryland 2020-24', 'Narragansett 2008-11'):
        cl = clusters_of(T, cohort)
        P = T[(T.cohort == cohort) & (T.threshold == 4.0) & (T.cadence == 4)]
        r1 = paired(P[P.design == '12'], P[P.design == '7'], 'BINOM90', 'BINOM90', cl=cl)
        r2 = paired(P[P.design == '12'], P[P.design == '12'], 'VAR_SMITH_A90', 'BINOM90', cl=cl)
        n0 = int(round(P[(P.design == '12')].mean_n.median()))
        eq, curves = ncurve_equivalents(cohort, n0)
        curves.to_csv(OUT / f'E3_ncurve_BER_{cohort.split()[0]}.csv', index=False)
        e1, e2 = eq['hour: 07 BINOM90'], eq['decision: 12 VAR_SMITH_A90']
        r1['verdict'] = classify(r1['dBER'], r1['dBER_lo'], r1['dBER_hi'], r1['flip'], r1['flip_lo'], r1['flip_hi'],
                                 e1['equivalent'], e1['eq_lo'], e1['eq_hi'])
        r2['verdict'] = classify(r2['dBER'], r2['dBER_lo'], r2['dBER_hi'], r2['flip'], r2['flip_lo'], r2['flip_hi'],
                                 e2['equivalent'], e2['eq_lo'], e2['eq_hi'])
        report[cohort] = {'contrast1_hour_BINOM90_12_vs_07': r1, 'contrast2_decision_VAR90_vs_BINOM90_at_12': r2,
                          'contrast3_cadence_equivalents': eq}
        print(cohort, json.dumps({k: (v if not isinstance(v, dict) else {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()}) for k, v in report[cohort].items() if k != 'contrast3_cadence_equivalents'}, default=str, indent=0)[:3000])
        print(cohort, 'equivalents', json.dumps(eq, default=str))
    json.dump(report, open(OUT / 'E_primary_contrasts.json', 'w'), indent=1, default=str)
