"""Round 2, Section D (SI sensitivities; exploratory, not pre-declared).

D0  regression: per-visit aggregates rebuilt from readings_* reproduce scores_* (visits, low_count, min_oxygen,
    detected_sustained_days, sustained_visit_days); the 45-min sustained flag and low_bins rebuilt from the quarter-hour
    day matrices (E2_days_*) reproduce readings_*; count-rule regret rebuilt here reproduces r2A4/A_cells_by_schedule.
D1  sensor accuracy for the COUNT rule: a visit reading with |DO - L| <= 0.2 mg/L is uncertain.
      drop : uncertain readings removed (score = remaining low / remaining visits; 0 if no visit remains)
      flip : each uncertain reading is low with probability 0.5 (20 draws; per-schedule regret averaged over draws)
    Concentration (min) scores and the off-visit truth are unchanged.
      noise (symmetric extension, not in the Section D spec): every visit reading at 08:00/12:00 gets an independent
             error U(-0.2, 0.2) mg/L; BOTH the count and the minimum scores are computed from the noisy readings
             (20 draws; per-schedule regret averaged over draws). Truth unchanged.
    Contrasts P1-P3 (as r2A4/PREDECLARE) overall and in
    strata S / S2 defined on the ORIGINAL readings, same hierarchical mean and reserve-cluster bootstrap (10,000).
D3  per-reserve descriptors (SWMP, A frame station-days): mean diel DO range, mean station share of quarter-hours below L,
    median (DO - L), number of panel sites; Spearman correlation (20 reserves) with the per-reserve scoring effect
    (r2A4/A4_per_unit_effects 'scoring min vs count | 4wk 12:00') and with the per-reserve best-of-five excess over the
    relabelling null (r2C/C1_relabelling_null_by_unit, coverage definition, summed over reserve-summers).
Outputs: _work/r2D/
"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

W = Path(__file__).resolve().parents[1] / '_work'; T = W / 'tables'; OUT = W / 'r2D'; OUT.mkdir(exist_ok=True)
HOURS = [8, 10, 12, 14, 16]; CADS = [1, 2, 4]; TOL = 1e-9; B = 10000; FLIPS = 20; BAND = 0.2
KS = ['network', 'threshold', 'year', 'weekday', 'phase']
COH = {'SWMP reserves': 'swmp', 'Maryland 2020-24': 'md', 'Narragansett 2008-11': 'ri'}
rng = np.random.default_rng(20261207)


def load(code):
    r = pd.concat([pd.read_csv(T / f'readings_{code}.csv.gz', parse_dates=['day']),
                   pd.read_csv(T / f'readings_{code}_A4.csv.gz', parse_dates=['day'])], ignore_index=True)
    s = pd.concat([pd.read_csv(T / f'scores_{code}.csv.gz'), pd.read_csv(T / f'scores_{code}_A4.csv.gz')], ignore_index=True)
    if code == 'md':
        r, s = r[r.year <= 2024].reset_index(drop=True), s[s.year <= 2024].reset_index(drop=True)
    return r, s


def e2_flags(code, r, run):
    """sustained flag (run consecutive low quarter-hours) and low_bins for every readings row, from E2 day matrices."""
    z = np.load(T / f'E2_days_{code}.npz')
    e = pd.DataFrame(dict(network=z['network'], station=z['station'], day=pd.to_datetime(z['day'])))
    assert not e.duplicated(['network', 'station', 'day']).any()
    e['row'] = np.arange(len(e))
    idx = r[['network', 'station', 'day']].merge(e, how='left', on=['network', 'station', 'day']).row
    assert idx.notna().all(), 'readings row without a quarter-hour matrix'
    v = z['values'][idx.to_numpy(int)].astype(float)
    thr = r.threshold.to_numpy()[:, None]
    low = v < thr                                                     # NaN -> False, as in analyze.py
    sus = np.lib.stride_tricks.sliding_window_view(low, run, axis=1).all(axis=2).any(axis=1)
    return sus, low.sum(1), v


def aggregates(r, sus_cols, hours=HOURS):
    """Per (network, threshold, year, station, weekday, cadence, phase-class, hour): visit aggregates."""
    r = r.copy()
    r['weekday'] = r.day.dt.dayofweek
    r['week'] = (r.day - pd.to_datetime(r.year.astype(str) + '-06-01')).dt.days // 7
    out = []
    for h in hours:
        ox = r[f'oxygen_{h}'].to_numpy(); low = r[f'low_{h}'].to_numpy(bool); thr = r.threshold.to_numpy()
        unc = np.abs(ox - thr) <= BAND + 1e-6
        base = pd.DataFrame(dict(network=r.network, threshold=r.threshold, year=r.year, station=r.station,
                                 weekday=r.weekday, week=r.week, hour=h, n=1, low=low.astype(int), ox=ox,
                                 unc=unc.astype(int), unc_low=(unc & low).astype(int)))
        for c in sus_cols:
            base[f'det_{c}'] = (low & r[c].to_numpy(bool)).astype(int); base[f'sus_{c}'] = r[c].to_numpy(bool).astype(int)
        for cad in CADS:
            b = base.assign(cadence=cad, pc=base.week % cad)
            agg = {'n': 'sum', 'low': 'sum', 'ox': 'min', 'unc': 'sum', 'unc_low': 'sum',
                   **{f'det_{c}': 'sum' for c in sus_cols}, **{f'sus_{c}': 'sum' for c in sus_cols}}
            out.append(b.groupby(['network', 'threshold', 'year', 'station', 'weekday', 'cadence', 'pc', 'hour']).agg(agg).reset_index())
    return pd.concat(out, ignore_index=True)


def attach(s, a):
    s = s.assign(pc=s.phase % s.cadence)
    m = s.merge(a, how='left', on=['network', 'threshold', 'year', 'station', 'weekday', 'cadence', 'pc', 'hour'])
    assert len(m) == len(s)
    return m


def batch_regret(df, score_col):
    """df rows = stations of (schedule, cadence, hour) groups; returns regret per group (uniform-tie top-k)."""
    g = df.groupby(KS + ['cadence', 'hour'], sort=False).ngroup().to_numpy()
    pos = df.groupby(g).cumcount().to_numpy()
    G, m = g.max() + 1, pos.max() + 1
    S = np.full((G, m), -np.inf); H = np.full((G, m), -np.inf)
    S[g, pos] = df[score_col].to_numpy(); H[g, pos] = df.offvisit_low_hours.to_numpy()
    k = df.groupby(g).capacity.first().to_numpy()

    def tw(v):
        srt = np.sort(v, 1); cut = srt[np.arange(G), m - k][:, None]
        high = v > cut; tied = (v == cut) & np.isfinite(v)
        return high + tied * ((k - high.sum(1))[:, None] / np.maximum(tied.sum(1), 1)[:, None])
    H0 = np.where(np.isfinite(H), H, 0)
    oracle = (tw(H) * H0).sum(1); cov = (tw(S) * H0).sum(1)
    keys = df.groupby(g)[KS + ['cadence', 'hour']].first()
    return keys.assign(regret=(oracle - cov) / oracle)


def hier_boot(j, sw):
    ys = j.groupby(['network', 'year']).d.mean()
    per = (ys.groupby(level=0).mean() if sw else ys).to_numpy()
    if len(per) < 2:
        return per.mean(), np.nan, np.nan, len(per)
    sims = per[rng.integers(0, len(per), (B, len(per)))].mean(1)
    return per.mean(), *np.quantile(sims, [.025, .975]), len(per)


SPECS = {'P1 decision: min vs count | 4wk 12:00': ((4, 12, 'min'), (4, 12, 'count')),
         'P2 hour: 08 vs 12 | 4wk count': ((4, 8, 'count'), (4, 12, 'count')),
         'P3 cadence: weekly vs 4wk | 12:00 count': ((1, 12, 'count'), (4, 12, 'count'))}

if __name__ == '__main__':
    cells = pd.read_csv(W / 'r2A4/A_cells_by_schedule.csv.gz'); cells = cells[cells.capacity_mode == 'rule20']
    reg, rows, unc_rows, zero_rows = [], [], [], []
    for lab, code in COH.items():
        sw = lab == 'SWMP reserves'
        r, s = load(code)
        sus45, lowbins, _ = e2_flags(code, r, 4)
        reg.append(dict(cohort=lab, check='E2 sustained(45 min) == readings.sustained', mismatches=int((sus45 != r.sustained.to_numpy(bool)).sum()), rows=len(r)))
        reg.append(dict(cohort=lab, check='E2 low_bins == readings.low_bins', mismatches=int((lowbins != r.low_bins.to_numpy()).sum()), rows=len(r)))
        for h in HOURS:
            reg.append(dict(cohort=lab, check=f'low_{h} == (oxygen_{h} < L)', rows=len(r),
                            mismatches=int(((r[f'oxygen_{h}'] < r.threshold) != r[f'low_{h}']).sum())))
        a = aggregates(r, ['sustained'])
        m = attach(s, a)
        for col, ref in (('n', 'visits'), ('low', 'low_count'), ('det_sustained', 'detected_sustained_days'),
                         ('sus_sustained', 'sustained_visit_days')):
            reg.append(dict(cohort=lab, check=f'rebuilt {col} == scores.{ref}', rows=len(m), mismatches=int((m[col] != m[ref]).sum())))
        reg.append(dict(cohort=lab, check='rebuilt min == scores.min_oxygen', rows=len(m),
                        mismatches=int((~np.isclose(m.ox, m.min_oxygen)).sum())))
        # ---- D1 scores (count rule), evaluable schedules only, hours 8 and 12
        q = m[m.cutoff_positive & m.hour.isin([8, 12])].copy()
        q['sc_base'] = q.low / q.visits
        nd = q.visits - q.unc
        q['sc_drop'] = np.where(nd > 0, (q.low - q.unc_low) / nd.where(nd > 0, 1), 0.0)
        R0 = batch_regret(q, 'sc_base').rename(columns={'regret': 'base'})
        Rd = batch_regret(q, 'sc_drop').rename(columns={'regret': 'drop'})
        fl = []
        for f in range(FLIPS):
            q['sc_f'] = (q.low - q.unc_low + rng.binomial(q.unc.to_numpy(), .5)) / q.visits
            fl.append(batch_regret(q, 'sc_f').regret.to_numpy())
        R0['drop'] = Rd['drop'].to_numpy(); R0['flip'] = np.mean(fl, 0)
        # symmetric noise: both rules from noisy readings
        nz_c, nz_m = [], []
        for f in range(FLIPS):
            rn = r.copy()
            for h in (8, 12):
                rn[f'oxygen_{h}'] = rn[f'oxygen_{h}'] + rng.uniform(-BAND, BAND, len(rn))
                rn[f'low_{h}'] = rn[f'oxygen_{h}'] < rn.threshold
            qn = attach(s, aggregates(rn, [], hours=[8, 12]))
            qn = qn[qn.cutoff_positive & qn.hour.isin([8, 12])].copy()
            assert (qn[KS + ['cadence', 'hour', 'station']].to_numpy() == q[KS + ['cadence', 'hour', 'station']].to_numpy()).all()
            qn['sc_c'] = qn.low / qn.visits; qn['sc_m'] = -qn.ox
            nz_c.append(batch_regret(qn, 'sc_c').regret.to_numpy()); nz_m.append(batch_regret(qn, 'sc_m').regret.to_numpy())
        R0['noise'] = np.mean(nz_c, 0); R0['noise_min'] = np.mean(nz_m, 0)
        R0 = R0.reset_index(drop=True)
        # regression for the min path: exact min scores reproduce archived min regret
        q['sc_min0'] = -q.ox
        Rm = batch_regret(q, 'sc_min0').set_index(KS + ['cadence', 'hour']).regret
        am = cells[(cells.cohort == lab) & (cells.rule == 'min') & cells.hour.isin([8, 12])].set_index(KS + ['cadence', 'hour']).regret
        reg.append(dict(cohort=lab, check='rebuilt min regret == A_cells_by_schedule (hours 8, 12)', rows=len(am),
                        mismatches=int((~np.isclose(Rm.reindex(am.index), am, atol=1e-9)).sum())))
        arch = cells[(cells.cohort == lab) & (cells.rule == 'count') & cells.hour.isin([8, 12])].set_index(KS + ['cadence', 'hour']).regret
        chk = R0.set_index(KS + ['cadence', 'hour']).base.reindex(arch.index)
        reg.append(dict(cohort=lab, check='rebuilt count regret == A_cells_by_schedule (hours 8, 12)', rows=len(arch),
                        mismatches=int((~np.isclose(chk, arch, atol=1e-9)).sum())))
        # descriptive: share of visit readings that are uncertain; all-zero schedules at 4wk 12:00 under drop
        for (thr, cad, h), d in q.groupby(['threshold', 'cadence', 'hour']):
            unc_rows.append(dict(cohort=lab, threshold=thr, cadence_weeks=cad, hour=h, visit_readings=int(d.visits.sum()),
                                 uncertain=int(d.unc.sum()), uncertain_low=int(d.unc_low.sum()), low=int(d.low.sum()),
                                 share_uncertain=d.unc.sum() / d.visits.sum(),
                                 share_low_readings_uncertain=d.unc_low.sum() / max(d.low.sum(), 1),
                                 sites_with_no_visit_left_after_drop=int((d.visits == d.unc).sum())))
        zz = q[(q.cadence == 4) & (q.hour == 12)].assign(ld=lambda x: x.low - x.unc_low).groupby(KS).agg(base=('low', 'max'), drop=('ld', 'max')).reset_index()
        for thr, d in zz.groupby('threshold'):
            for col in ('base', 'drop'):
                x = d.assign(v=(d[col] == 0).astype(float))
                ys = x.groupby(['network', 'year']).v.mean()
                zero_rows.append(dict(cohort=lab, threshold=thr, scoring=col, schedules=len(d), all_zero=int((d[col] == 0).sum()),
                                      share_weighted=(ys.groupby(level=0).mean().mean() if sw else ys.mean())))
        # ---- contrasts
        mn = cells[(cells.cohort == lab) & (cells.rule == 'min')].set_index(KS + ['cadence', 'hour']).regret
        low_ref = q.groupby(KS + ['cadence', 'hour']).low.max()
        for thr in (2.0, 3.2, 4.0, 5.0):
            for variant in ('base', 'drop', 'flip', 'noise'):
                cnt = R0[R0.threshold == thr].set_index(KS + ['cadence', 'hour'])[variant]
                mnv = R0[R0.threshold == thr].set_index(KS + ['cadence', 'hour'])['noise_min'] if variant == 'noise' else mn

                def arm(cad, h, rule):
                    x = (mnv if rule == 'min' else cnt).xs((cad, h), level=['cadence', 'hour'])
                    return x[x.index.get_level_values('threshold') == thr]

                def has_low(cad, h):
                    x = low_ref.xs((cad, h), level=['cadence', 'hour'])
                    return x[x.index.get_level_values('threshold') == thr] > 0
                for name, (A, Bb) in SPECS.items():
                    j = pd.DataFrame(dict(ra=arm(*A), rb=arm(*Bb))).dropna()
                    j['d'] = j.ra - j.rb
                    j['S'] = has_low(4, 12).reindex(j.index).fillna(False).to_numpy()
                    j['S2'] = (has_low(A[0], A[1]).reindex(j.index).fillna(False) & has_low(Bb[0], Bb[1]).reindex(j.index).fillna(False)).to_numpy()
                    j = j.reset_index()
                    for st, qq in (('overall', j), ('S', j[j.S]), ('S2', j[j.S2])):
                        if qq.empty or (st == 'S2' and not name.startswith('P2')):
                            continue
                        e, lo, hi, nu = hier_boot(qq, sw)
                        rows.append(dict(cohort=lab, threshold=thr, contrast=name, stratum=st, count_scoring=variant,
                                         schedules=len(qq), units=nu, d_regret=e, lo=lo, hi=hi))
        print(lab, 'done', flush=True)
    REG = pd.DataFrame(reg); REG.to_csv(OUT / 'D0_regression_checks.csv', index=False)
    C = pd.DataFrame(rows); C.to_csv(OUT / 'D1_sensor_accuracy_contrasts.csv', index=False)
    U = pd.DataFrame(unc_rows); U.to_csv(OUT / 'D1_uncertain_readings.csv', index=False)
    Z = pd.DataFrame(zero_rows); Z.to_csv(OUT / 'D1_all_zero_4wk_1200.csv', index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 400)
    print(REG.to_string(index=False))
    sw = C[C.cohort == 'SWMP reserves'].pivot_table(index=['threshold', 'contrast', 'stratum'], columns='count_scoring',
                                                     values=['d_regret', 'lo', 'hi'])
    print(sw.round(3).to_string())
    print(U[(U.cohort == 'SWMP reserves') & (U.cadence_weeks == 4)].round(3).to_string(index=False))
    print(Z.round(3).to_string(index=False))
