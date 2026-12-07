"""Section E follow-ups (added after the primary run). Outputs in r2E/followup/.

F1 (POST-HOC sensitivity) insufficient-data accounting for primary contrasts 1 and 2 at all thresholds, 28-day:
    (i) as executed; (ii) matched starts with n >= 10 (BINOM90 sufficient; same starts for both arms);
    (iii) insufficient counted as 'not listed'. Plus the listed / declared-attaining / insufficient split of
    truly exceeding site-window starts at 07:00 and 12:00.
F2 (POST-HOC relabel) 'sample-size equivalent' (n-curves of uniform random dates), reported with lower limit and
    censored share; produced by section_E_contrasts.py, relabelled in the report only.
F3 mechanism data: n-curves (1,000 uniform date draws per n, n = 8..80) of FA and FI at 07, 10, 12, 16 h for
    BINOM90, RAW, VAR_SMITH_A90, all four thresholds; per-site-window hour-specific and all-day fractions.
F4 contrasts 1 and 2 under the T_daymin truth, reserve-cluster intervals.
F6 Extended Data layout of E_S1 (threshold x cadence x hour x rule), RAW reversal by threshold, Chesapeake design.
"""
import numpy as np, pandas as pd
from section_E_plan import (load, supports, windows, schedule_days, design_samples, decide, kmin, kA, OUT,
                            THRESHOLDS, SEED)
import section_E_contrasts as ec

FO = OUT / 'followup'; FO.mkdir(exist_ok=True)
B = 10000
rng = np.random.default_rng(SEED + 7)
COH = {'swmp': ('SWMP reserves', range(2021, 2025), 'network'), 'md': ('Maryland 2020-24', range(2020, 2025), 'station'),
       'ri': ('Narragansett 2008-11', range(2008, 2012), 'station')}


def start_level():
    rows = []
    for code, (label, years, cl) in COH.items():
        V, meta = load(code); _, full = supports(V); wins = windows(meta, full, years)
        for (net, st), w in wins.groupby(['network', 'station']):
            v = V[w.index.to_numpy()]
            tt = {L: (np.sum(v < L) / np.isfinite(v).sum(), np.mean(np.nanmin(v, 1) < L)) for L in THRESHOLDS}
            for wd in range(5):
                for ph in range(4):
                    s = schedule_days(w, 4, wd, ph)
                    for des in ('7', '12'):
                        X = design_samples(V, s, des, None)
                        for L in THRESHOLDS:
                            d, k = decide(X, L)
                            rows.append((label, net, st, wd, ph, des, L, X.shape[1], int(k[0]), tt[L][0], tt[L][1],
                                         d['BINOM90'][0], d['VAR_SMITH_A90'][0], d['RAW'][0]))
    return pd.DataFrame(rows, columns=['cohort', 'network', 'station', 'weekday', 'phase', 'design', 'threshold', 'n',
                                       'k', 'T_time', 'T_daymin', 'BINOM90', 'VAR_SMITH_A90', 'RAW'])


def rates(df, rule, cl, accounting, truth='T_time'):
    """Per-cluster FA, FI under an accounting of insufficient (NaN) decisions."""
    x = df[rule]
    if accounting == 'insufficient_as_not_listed':
        x = x.fillna(0.0)
    d = df.assign(lst=(x == 1).astype(float), nl=(x == 0).astype(float), keep=x.notna())
    if accounting == 'matched_n_ge_10':
        d = d[d.n >= 10]
    sw = d.groupby(['network', 'station']).agg(lst=('lst', 'mean'), nl=('nl', 'mean'), tr=(truth, 'first')).reset_index()
    imp = sw.tr > .10
    fa = sw[imp].groupby(cl).nl.mean(); fi = sw[~imp].groupby(cl).lst.mean()
    return fa, fi, sorted(sw[cl].unique())


def contrast(dfa, ra, dfb, rb, cl, accounting, truth='T_time'):
    fa_a, fi_a, ka = rates(dfa, ra, cl, accounting, truth); fa_b, fi_b, kb = rates(dfb, rb, cl, accounting, truth)
    keys = sorted(set(ka) | set(kb)); idx = rng.integers(0, len(keys), (B, len(keys)))
    A = [s.reindex(keys).to_numpy() for s in (fa_a, fi_a, fa_b, fi_b)]
    with np.errstate(all='ignore'):
        pt = [np.nanmean(a) for a in A]; bs = [np.nanmean(a[idx], 1) for a in A]
    ber_a, ber_b = (pt[0] + pt[1]) / 2, (pt[2] + pt[3]) / 2
    dB = (bs[0] + bs[1]) / 2 - (bs[2] + bs[3]) / 2; dFA = bs[0] - bs[2]; dFI = bs[1] - bs[3]
    q = lambda z: np.nanquantile(z, [.025, .975])
    return dict(accounting=accounting, truth=truth, BER_a=ber_a, BER_b=ber_b, dBER=ber_a - ber_b, dBER_lo=q(dB)[0],
                dBER_hi=q(dB)[1], FA_a=pt[0], FA_b=pt[2], dFA_lo=q(dFA)[0], dFA_hi=q(dFA)[1], FI_a=pt[1], FI_b=pt[3],
                dFI_lo=q(dFI)[0], dFI_hi=q(dFI)[1], clusters=len(keys))


def ncurves_full():
    out, frac = [], []
    for code, (label, years, cl) in COH.items():
        V, meta = load(code); _, full = supports(V); wins = windows(meta, full, years)
        for (net, st), w in wins.groupby(['network', 'station']):
            idx = w.index.to_numpy(); N = len(idx); v = V[idx]
            perm = np.argsort(rng.random((1000, N)), axis=1)
            for L in THRESHOLDS:
                fr = dict(cohort=label, network=net, station=st, threshold=L, T_time=np.sum(v < L) / np.isfinite(v).sum(),
                          T_daymin=np.mean(np.nanmin(v, 1) < L), days=N)
                for h in (6, 7, 8, 10, 12, 14, 16):
                    fr[f'frac_at_{h:02d}'] = np.mean(v[:, h * 4] < L)
                frac.append(fr)
            for h in (7, 10, 12, 16):
                x = v[:, h * 4].astype(float)[perm]
                s1 = np.cumsum(x, 1); s2 = np.cumsum(x * x, 1)
                for L in THRESHOLDS:
                    low = np.cumsum(x < L, 1)
                    for n in range(8, min(80, N) + 1):
                        k = low[:, n - 1]; mu = s1[:, n - 1] / n
                        sd = np.sqrt(np.maximum((s2[:, n - 1] - n * mu * mu) / (n - 1), 0))
                        m90 = kmin('BINOM90', n)
                        with np.errstate(all='ignore'):
                            var = np.where(sd > 1e-12, (mu - L) / sd < kA(n, .90), mu < L)
                        out.append((label, net, st, h, L, n, np.nan if m90 is None else (k >= m90).mean(),
                                    (k >= kmin('RAW', n)).mean(), var.mean()))
    return (pd.DataFrame(out, columns=['cohort', 'network', 'station', 'hour', 'threshold', 'n', 'Plist_BINOM90',
                                       'Plist_RAW', 'Plist_VAR_SMITH_A90']), pd.DataFrame(frac))


if __name__ == '__main__':
    S = start_level(); S.to_csv(FO / 'F1_start_level_28d.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
    res, split = [], []
    for label, years, cl in COH.values():
        for L in THRESHOLDS:
            d = S[(S.cohort == label) & (S.threshold == L)]
            d12, d07 = d[d.design == '12'], d[d.design == '7']
            for acc in ('as_executed', 'matched_n_ge_10', 'insufficient_as_not_listed'):
                for truth in ('T_time', 'T_daymin'):
                    r1 = contrast(d12, 'BINOM90', d07, 'BINOM90', cl, acc, truth)
                    r2 = contrast(d12, 'VAR_SMITH_A90', d12, 'BINOM90', cl, acc, truth)
                    res.append(dict(cohort=label, threshold=L, contrast='1 hour BINOM90 12 vs 07', **r1))
                    res.append(dict(cohort=label, threshold=L, contrast='2 decision VAR90 vs BINOM90 at 12', **r2))
            for des, dd in (('12', d12), ('7', d07)):
                imp = dd[dd.T_time > .10]
                x = imp.BINOM90
                per = imp.assign(lst=(x == 1), att=(x == 0), ins=x.isna()).groupby(['network', 'station'])[['lst', 'att', 'ins']].mean()
                rw = per.groupby(level=0).mean().mean() if cl == 'network' else per.mean()
                split.append(dict(cohort=label, threshold=L, design=des, impaired_site_windows=len(per),
                                  impaired_clusters=per.index.get_level_values(0).nunique(),
                                  listed=rw.lst, declared_attaining=rw.att, insufficient=rw.ins,
                                  pooled_listed=(x == 1).mean(), pooled_attaining=(x == 0).mean(),
                                  pooled_insufficient=x.isna().mean()))
    pd.DataFrame(res).to_csv(FO / 'F1_F4_accountings_and_daymin.csv', index=False)
    pd.DataFrame(split).to_csv(FO / 'F1_impaired_split_listed_attaining_insufficient.csv', index=False)
    print('F1/F4 written', flush=True)
    NC, FR = ncurves_full()
    NC.to_csv(FO / 'F3_ncurves_by_window.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
    FR.to_csv(FO / 'F3_hour_and_allday_fractions.csv', index=False)
    agg = []
    for (label, h, L, n), d in NC.merge(FR[['cohort', 'station', 'threshold', 'T_time']],
                                        on=['cohort', 'station', 'threshold']).groupby(['cohort', 'hour', 'threshold', 'n']):
        cl = 'network' if label == 'SWMP reserves' else 'station'
        imp = d.T_time > .10
        for r in ('BINOM90', 'RAW', 'VAR_SMITH_A90'):
            fa = (1 - d[imp][f'Plist_{r}']).groupby(d[imp][cl]).mean().mean()
            fi = d[~imp][f'Plist_{r}'].groupby(d[~imp][cl]).mean().mean()
            agg.append(dict(cohort=label, hour=h, threshold=L, n=n, rule=r, FA=fa, FI=fi, BER=(fa + fi) / 2,
                            impaired=int(imp.sum()), windows=len(d)))
    pd.DataFrame(agg).to_csv(FO / 'F3_ncurves_FA_FI_BER.csv', index=False)
    print('F3 written', flush=True)
