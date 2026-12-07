"""POST HOC items for the SI (2021-2024 SWMP reserves, 4.0 mg/l, four-weekly, BINOM90). Every number here is labelled post hoc. Outputs: _work/r2P/.

T2  sample-size equivalent: first crossing (as specified, contrast 3) and the sustained crossing (smallest n from which the 12:00
    BINOM90 balanced-error curve stays at or below the 07:00 target up to n = 80), from r2E/E3_ncurve_BER_SWMP.csv; extra visits
    per site (n - n0) and the scenario conversion at programme-average unit costs (r2S/S_cost.json: US$0.7-2.4 thousand/visit).
T3  paired-schedule flip rate: among the four-weekly schedule starts assessable at both hours (n >= 10, identical dates), the
    share whose 12:00 and 07:00 decisions differ; pooled over starts and reserve-weighted (site mean, reserve mean, equal
    reserves); denominator stated. Decisions recomputed with the frozen code (section_E_plan.schedule_days, design_samples, decide).
T4  truth tolerance: truly exceeding = T_time > tol for tol = 0.05, 0.10 (check: equals the primary), 0.15, 0.20; dBER, dFA, dFI
    (12:00 - 07:00) with 95% reserve-cluster percentile intervals (B = 10,000, generator seeded 20261129, as the primary), the
    frozen s7 class for dBER (without the flip and equivalence arms) and the per-error classes; numbers of truly exceeding sites.
DNL detected-not-listed: at truly exceeding sites, 12:00 four-weekly starts with n >= 10 that were not listed (k < kmin(n));
    share with k >= 1; distribution of k against kmin(n) (shortfall kmin - k); pooled over starts and reserve-weighted; starts
    with n < 10 (insufficient data) reported separately with their share k >= 1. From r2E/E_zero_count_starts.csv.gz.
HOV held-out replication (2013-2020): dFA and dFI with intervals from the same replicates as its dBER (heldout_run.contrast:
    reserves resampled with seed 20261125, B = 10,000); post hoc because the frozen run reported points only."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[2]; W = R / '_work'; sys.path.insert(0, str(W)); sys.path.insert(0, str(W / 'heldout'))
from section_E_plan import load, supports, windows, schedule_days, design_samples, decide, kmin, classify  # noqa: E402
OUT = W / 'r2P'; OUT.mkdir(exist_ok=True)
L = 4.0; B = 10000


def err_class(d, lo, hi):
    if d <= -.05 and hi < 0:
        return 'MATERIAL FALL'
    if d >= .05 and lo > 0:
        return 'MATERIAL RISE'
    if lo <= 0 <= hi and abs(d) < .025:
        return 'NULL'
    return 'INCONCLUSIVE'


def q(x):
    x = x[np.isfinite(x)]
    return [float(v) for v in np.quantile(x, [.025, .975])]


def t2():
    c = pd.read_csv(W / 'r2E/E3_ncurve_BER_SWMP.csv').dropna(subset=['BER_12_BINOM90'])
    e = json.load(open(W / 'r2E/E_primary_contrasts.json'))['SWMP reserves']['contrast3_cadence_equivalents']['hour: 07 BINOM90']
    cost = json.load(open(W / 'r2S/S_cost.json'))
    n0, target = int(e['n0']), float(e['target_BER'])
    ok = (c.BER_12_BINOM90 <= target + 1e-12).to_numpy(); ns = c.n.to_numpy()
    first = int(ns[np.argmax(ok)])
    sustained = next(int(ns[i]) for i in range(len(ns)) if ok[i:].all())
    above_after_first = [int(n) for n, o in zip(ns, ok) if n > first and not o]
    out = dict(n0=n0, target_BER=target, first_crossing_n=first, first_equivalent=first / n0, sustained_crossing_n=sustained,
               sustained_equivalent=sustained / n0, n_above_target_after_first_crossing=above_after_first,
               per_visit_k=[cost['per_visit_k_low'], cost['per_visit_k_high']])
    for name, n in (('first', first), ('sustained', sustained)):
        extra = n - n0
        out[f'{name}_extra_visits_per_site'] = extra
        out[f'{name}_cost_k'] = [extra * cost['per_visit_k_low'], extra * cost['per_visit_k_high']]
    assert first == int(e['n_star']), 'first crossing does not reproduce the frozen n*'
    return out


def frame():
    V, meta = load('swmp'); _, full = supports(V)
    return V, windows(meta, full, range(2021, 2025))


def t3(V, w):
    rng = np.random.default_rng(0)                         # unused by fixed-hour designs
    rows = []
    for (net, st), g in w.groupby(['network', 'station']):
        for wd in range(5):
            for ph in range(4):
                s = schedule_days(g, 4, wd, ph)
                d12 = decide(design_samples(V, s, '12', rng), L)[0]['BINOM90'][0]
                d07 = decide(design_samples(V, s, '7', rng), L)[0]['BINOM90'][0]
                rows.append(dict(network=net, station=st, n=len(s), d12=d12, d07=d07))
    S = pd.DataFrame(rows); both = S.d12.notna() & S.d07.notna()
    A = S[both].assign(diff=lambda d: (d.d12 != d.d07).astype(float))
    site = A.groupby(['network', 'station'])['diff'].mean(); res_w = float(site.groupby(level=0).mean().mean())
    S.to_csv(OUT / 'P_T3_schedule_decisions.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
    return dict(definition='share of four-weekly schedule starts assessable at both hours (n >= 10, identical dates) whose 12:00 and '
                           '07:00 BINOM90 decisions differ', schedules_total=len(S), schedules_assessable_both=int(both.sum()),
                schedules_differing=int(A['diff'].sum()), pooled_rate=float(A['diff'].mean()), reserve_weighted_rate=res_w,
                sites=int(S.station.nunique()), sites_with_assessable_schedules=int(site.size), reserves=int(S.network.nunique()),
                listed_12_not_07=int(((A.d12 == 1) & (A.d07 == 0)).sum()), listed_07_not_12=int(((A.d07 == 1) & (A.d12 == 0)).sum()))


def t4():
    E = pd.read_csv(W / 'r2E/E_listing_probabilities.csv.gz'); E['design'] = E.design.astype(str)
    P = E[(E.cohort == 'SWMP reserves') & (E.threshold == 4.0) & (E.cadence == 4)]
    a, b = P[P.design == '12'].set_index('station'), P[P.design == '7'].set_index('station')
    keys = sorted(P.network.unique())
    idx = np.random.default_rng(20261129).integers(0, len(keys), size=(B, len(keys)))
    out = []
    for tol in (.05, .10, .15, .20):
        exc = a.T_time > tol

        def parts(df, ix=None):
            fa = df.loc[exc, 'Pnot_BINOM90'].groupby(df.loc[exc, 'network']).mean().reindex(keys).to_numpy()
            fi = df.loc[~exc, 'Plist_BINOM90'].groupby(df.loc[~exc, 'network']).mean().reindex(keys).to_numpy()
            return (np.nanmean(fa), np.nanmean(fi)) if ix is None else (np.nanmean(fa[ix], 1), np.nanmean(fi[ix], 1))
        (fa12, fi12), (fa07, fi07) = parts(a), parts(b)
        (FA12, FI12), (FA07, FI07) = parts(a, idx), parts(b, idx)
        rec = dict(tolerance=tol, exceeding_sites=int(exc.sum()), exceeding_reserves=int(a[exc].network.nunique()),
                   non_exceeding_sites=int((~exc).sum()), FA_12=fa12, FA_07=fa07, FI_12=fi12, FI_07=fi07)
        for name, d, rep in (('dBER', (fa12 + fi12 - fa07 - fi07) / 2, (FA12 + FI12 - FA07 - FI07) / 2), ('dFA', fa12 - fa07, FA12 - FA07),
                             ('dFI', fi12 - fi07, FI12 - FI07)):
            lo, hi = q(rep)
            rec.update({name: float(d), f'{name}_lo': lo, f'{name}_hi': hi,
                        f'{name}_class': classify(d, lo, hi) if name == 'dBER' else err_class(d, lo, hi)})
        out.append(rec)
    prim = json.load(open(W / 'r2E/E_primary_contrasts.json'))['SWMP reserves']['contrast1_hour_BINOM90_12_vs_07']
    chk = next(r for r in out if r['tolerance'] == .10)
    assert abs(chk['dBER'] - float(prim['dBER'])) < 1e-12, 'tolerance 0.10 does not reproduce the primary dBER'
    return out


def dnl():
    Z = pd.read_csv(W / 'r2E/E_zero_count_starts.csv.gz', dtype={'design': str})
    Z = Z[(Z.cohort == 'SWMP reserves') & (Z.threshold == 4.0) & (Z.cadence == 4) & (Z.design == '12')].copy()
    Z['kmin'] = [kmin('BINOM90', int(n)) if n >= 10 else np.nan for n in Z.n]
    ass = Z[Z.n >= 10]; miss = ass[ass.k < ass.kmin].assign(k1=lambda d: (d.k >= 1).astype(float), shortfall=lambda d: d.kmin - d.k)
    ins = Z[Z.n < 10].assign(k1=lambda d: (d.k >= 1).astype(float))
    rw = lambda d, c: float(d.groupby(['network', 'station'])[c].mean().groupby(level=0).mean().mean()) if len(d) else np.nan
    tab = miss.groupby(['kmin', 'k']).size().rename('starts').reset_index()
    tab.to_csv(OUT / 'P_DNL_k_vs_kmin.csv', index=False)
    return dict(definition='12:00 four-weekly starts at truly exceeding sites with n >= 10 that were not listed (k < kmin(n))',
                exceeding_sites=int(Z.station.nunique()), starts=len(Z), assessable_starts=len(ass), missed_starts=len(miss),
                missed_share_k_ge_1_pooled=float(miss.k1.mean()), missed_share_k_ge_1_reserve_weighted=rw(miss, 'k1'),
                shortfall_distribution=miss.shortfall.value_counts().sort_index().astype(int).to_dict(),
                kmin_distribution=miss.kmin.value_counts().sort_index().astype(int).to_dict(),
                insufficient_starts=len(ins), insufficient_share_k_ge_1=float(ins.k1.mean()) if len(ins) else None)


def hov():
    import heldout_run as H
    T = pd.read_csv(W / 'r2H/H_site_windows.csv')
    keys = sorted(T.network.unique()); idx = np.random.default_rng(H.SEED).integers(0, len(keys), size=(H.B, len(keys)))
    b12, fa12, fi12 = H.ber(T, '12', keys); b07, fa07, fi07 = H.ber(T, '7', keys)
    r12, r07 = H.ber(T, '12', keys, idx), H.ber(T, '7', keys, idx)
    out = dict(dBER=b12 - b07, dBER_interval_reproduced=q(r12[0] - r07[0]))
    prim = json.load(open(W / 'r2H/H_primary.json'))
    assert abs(out['dBER_interval_reproduced'][0] - prim['dBER_lo']) < 1e-12, 'held-out interval not reproduced'
    for name, d, rep in (('dFA', fa12 - fa07, r12[1] - r07[1]), ('dFI', fi12 - fi07, r12[2] - r07[2])):
        lo, hi = q(rep); out.update({name: float(d), f'{name}_lo': lo, f'{name}_hi': hi, f'{name}_class': err_class(d, lo, hi)})
    return out


if __name__ == '__main__':
    res = dict(label='POST HOC (requested 2026-11-30 after the external technical note)')
    res['T2_sample_size_equivalent'] = t2(); print('T2', res['T2_sample_size_equivalent'], flush=True)
    res['T4_truth_tolerance'] = t4(); print('T4', pd.DataFrame(res['T4_truth_tolerance']).to_string(), flush=True)
    res['DNL_detected_not_listed'] = dnl(); print('DNL', res['DNL_detected_not_listed'], flush=True)
    res['HOV_heldout_dFA_dFI'] = hov(); print('HOV', res['HOV_heldout_dFA_dFI'], flush=True)
    V, w = frame(); res['T3_paired_flip'] = t3(V, w); print('T3', res['T3_paired_flip'], flush=True)
    json.dump(res, open(OUT / 'P_posthoc_items.json', 'w'), indent=1, default=float)
