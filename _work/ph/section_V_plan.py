"""pH listing audit (specification: _review/listing_audit_plan_multivar.md; hashed with this file in _work/ph/PH_FREEZE.txt
before the first outcome run). Secondary to the oxygen audit; declared after the oxygen results were known.

Construction: the oxygen listing audit's code, imported unchanged (section_E_plan: frame, schedules, designs, kmin, classify;
section_E_contrasts: reserve-weighted FA/FI and BER), with one generalisation -- a criterion object C and exceed(x, C) in place of
the hard-coded "x < L":
    C = dict(kind='min'|'max'|'range', L=..., U=..., inclusive=bool)
    exceed: min x < L | max x > U | range x < L or x > U   (inclusive: <= and >=)
pH primary: range 6.5-8.5, low and high failures counted together as one k. Rules: BINOM90 (primary) and RAW 10%; no variables
test for pH. Truth: T_time = share of window quarter-hours (day and night) with exceed(x) > 10% (primary); daily extreme: share of
days with daily minimum < L or daily maximum > U > 10% (secondary).
Frame: pH values exist only on the oxygen listing frame's common-support days (built by _work/vars2/vars_screen.py); a day enters
if pH passes the day rule (>= 87 of 96) and has readings at all seven hours; the oxygen window rule (>= 45 such days in >= 2
summers) is then applied. Because pH is held only on oxygen frame days, this pH frame is also the joint frame of contrast 2
(temperature is not analysed).
Step 0 (evaluability, plan s6): >= 10 truly exceeding sites in >= 5 reserves and >= 10 non-exceeding sites, on the primary truth
and criterion. If not met, the run writes NOT EVALUABLE and stops before any contrast.
Contrast 1 (primary): dBER = BER(12:00) - BER(07:00), BINOM90, four-weekly, pH 6.5-8.5; predicted negative.
Contrast 2 (cross-variable, joint frame): dBER for oxygen (4.0 mg/l, BINOM90, four-weekly, recomputed on the joint frame -- a
different quantity from the pre-specified oxygen primary) and for pH, on the same reserve resamples; conflict if oxygen's dBER is
MATERIAL and positive and pH's is MATERIAL and negative; the difference dBER_O2 - dBER_pH with its interval is reported.
Exploratory (after the confirmatory contrasts): other hours and cadences, RAW, the daily-extreme truth, 7.0-8.5, inclusive bounds,
side-specific counts, state-faithful per-reserve bounds (plan s1 table). The freshwater-exclusion sensitivity needs salinity and is
run by a separate script after the hash. Temperature is dropped (plan s1, final): no temperature branch or mirrored test exists
here, and the joint frame is oxygen and pH only.
Outputs: _work/r2V/."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

W = Path(__file__).resolve().parents[2] / '_work'; sys.path.insert(0, str(W))
from section_E_plan import load, supports, windows, schedule_days, design_samples, kmin, classify  # noqa: E402
OUT = W / 'r2V'; OUT.mkdir(exist_ok=True)
SLOTS7 = [h * 4 for h in (6, 7, 8, 10, 12, 14, 16)]
DESIGNS = ['6', '7', '8', '10', '12', '14', '16', 'cb_half_early_07_12', 'working_hours_random']
CADENCES = (4, 2, 1)
RULES = ('BINOM90', 'RAW')
B = 10000; SEED = 20261126
PH = dict(kind='range', L=6.5, U=8.5, inclusive=False)
PH_SENS = {'pH_7.0-8.5': dict(kind='range', L=7.0, U=8.5, inclusive=False),
           'pH_6.5-8.5_inclusive': dict(kind='range', L=6.5, U=8.5, inclusive=True),
           'pH_low_side_only': dict(kind='min', L=6.5, U=None, inclusive=False),
           'pH_high_side_only': dict(kind='max', L=None, U=8.5, inclusive=False)}
O2 = dict(kind='min', L=4.0, U=None, inclusive=False)
# State-faithful per-reserve pH bounds (exploratory sensitivity), from the plan's s1 verified entry table, keyed by reserve code
# (the first three letters of the station code). Relative clauses are ignored, as the plan states.
STATE_PH = {'apa': (6.5, 8.5), 'gtm': (6.5, 8.5), 'rkb': (6.5, 8.5), 'ace': (6.5, 8.5), 'niw': (6.5, 8.5), 'sos': (6.5, 8.5),
            'sfb': (6.5, 8.5), 'kac': (6.5, 8.5), 'wkb': (6.5, 8.5), 'hud': (6.5, 8.5), 'jac': (6.5, 8.5), 'del': (6.5, 8.5),
            'wqb': (6.5, 8.5), 'pdb': (7.0, 8.5), 'elk': (7.0, 8.5), 'wel': (7.0, 8.5), 'tjr': (7.0, 9.0), 'hee': (7.0, 8.6),
            'gnd': (6.0, 9.0), 'grb': (6.5, 8.0)}
assert len(STATE_PH) == 20 and sum(v == (6.5, 8.5) for v in STATE_PH.values()) == 13


def state_ph(station):
    lo, hi = STATE_PH[station[:3]]
    return dict(kind='range', L=lo, U=hi, inclusive=False)


def exceed(x, C):
    x = np.asarray(x, float)
    with np.errstate(invalid='ignore'):
        lo = (((x <= C['L']) if C['inclusive'] else (x < C['L'])) if C['kind'] in ('min', 'range') else np.zeros(x.shape, bool))
        hi = (((x >= C['U']) if C['inclusive'] else (x > C['U'])) if C['kind'] in ('max', 'range') else np.zeros(x.shape, bool))
    return lo | hi


def truth(V, idx, C):
    v = V[idx]; fin = np.isfinite(v)
    t_time = np.sum(exceed(v, C) & fin) / fin.sum()
    dmin, dmax = np.nanmin(v, 1), np.nanmax(v, 1)
    if C['kind'] == 'min':
        day = exceed(dmin, C)
    elif C['kind'] == 'max':
        day = exceed(dmax, C)
    else:
        day = exceed(dmin, dict(C, kind='min')) | exceed(dmax, dict(C, kind='max'))
    return t_time, float(np.mean(day))


def decide(X, C):
    r, n = X.shape
    k = exceed(X, C).sum(1)
    out = {}
    for rule in RULES:
        m = kmin(rule, n) if n else None
        out[rule] = np.full(r, np.nan) if m is None or n == 0 else (k >= m).astype(float)
    return out


def listing(V, w, C, label, designs=DESIGNS, cadences=CADENCES, seed=SEED):
    rng = np.random.default_rng(seed); rows = []
    C_of = C if callable(C) else (lambda st, C=C: C)     # a single criterion, or a per-site lookup (state-faithful sensitivity)
    for (net, st), g in w.groupby(['network', 'station']):
        C = C_of(st)
        idx = g.index.to_numpy(); t_time, t_day = truth(V, idx, C)
        for cad in cadences:
            scheds = [schedule_days(g, cad, wd, ph) for wd in range(5) for ph in range(4)]
            for design in designs:
                acc = {r: [] for r in RULES}; ns = []
                for s in scheds:
                    X = design_samples(V, s, design, rng)
                    d = decide(X, C)
                    for r in RULES:
                        acc[r].append(d[r])
                    ns.append(X.shape[1])
                rec = dict(criterion=label, network=net, station=st, cadence=cad, design=design, T_time=t_time, T_daymin=t_day,
                           days=len(idx), summers=g.year.nunique(), mean_n=np.mean(ns), min_n=np.min(ns))
                for r in RULES:
                    a = np.concatenate(acc[r])
                    rec[f'Plist_{r}'] = np.mean(a == 1); rec[f'Pnot_{r}'] = np.mean(a == 0); rec[f'Pins_{r}'] = np.mean(np.isnan(a))
                rows.append(rec)
    return pd.DataFrame(rows)


def fa_fi(df, rule, truth_col='T_time'):
    imp = df[truth_col] > .10
    return df.loc[imp].groupby('network')[f'Pnot_{rule}'].mean(), df.loc[~imp].groupby('network')[f'Plist_{rule}'].mean()


def ber(df, rule, keys, idx=None, truth_col='T_time'):
    fa, fi = fa_fi(df, rule, truth_col)
    fa, fi = fa.reindex(keys).to_numpy(), fi.reindex(keys).to_numpy()
    if idx is None:
        return np.nanmean(fa), np.nanmean(fi)
    return np.nanmean(fa[idx], 1), np.nanmean(fi[idx], 1)


def ci(x):
    x = x[np.isfinite(x)]
    return tuple(np.quantile(x, [.025, .975])) if len(x) else (np.nan, np.nan)


def contrast(dfa, dfb, rule, keys, idx, truth_col='T_time'):
    """BER(a) - BER(b) on the given reserve resamples (identical for every contrast that shares idx)."""
    fa_a, fi_a = ber(dfa, rule, keys, None, truth_col); fa_b, fi_b = ber(dfb, rule, keys, None, truth_col)
    FA_a, FI_a = ber(dfa, rule, keys, idx, truth_col); FA_b, FI_b = ber(dfb, rule, keys, idx, truth_col)
    d = (fa_a + fi_a) / 2 - (fa_b + fi_b) / 2; D = (FA_a + FI_a) / 2 - (FA_b + FI_b) / 2
    m = dfa.set_index('station')[[f'Plist_{rule}', 'network']].join(dfb.set_index('station')[[f'Plist_{rule}']].rename(
        columns={f'Plist_{rule}': 'b'}), how='inner')
    m['flip'] = ((m[f'Plist_{rule}'] >= .5) != (m.b >= .5)).astype(float)
    fr = m.groupby('network').flip.mean().reindex(keys).to_numpy()
    flip, FL = np.nanmean(fr), np.nanmean(fr[idx], 1)
    r = dict(BER_a=(fa_a + fi_a) / 2, BER_b=(fa_b + fi_b) / 2, dBER=d, dBER_lo=ci(D)[0], dBER_hi=ci(D)[1],
             FA_a=fa_a, FA_b=fa_b, dFA=fa_a - fa_b, dFA_lo=ci(FA_a - FA_b)[0], dFA_hi=ci(FA_a - FA_b)[1],
             FI_a=fi_a, FI_b=fi_b, dFI=fi_a - fi_b, dFI_lo=ci(FI_a - FI_b)[0], dFI_hi=ci(FI_a - FI_b)[1],
             flip=flip, flip_lo=ci(FL)[0], flip_hi=ci(FL)[1], Pins_a=dfa[f'Pins_{rule}'].mean(), Pins_b=dfb[f'Pins_{rule}'].mean())
    r['verdict'] = classify(r['dBER'], r['dBER_lo'], r['dBER_hi'], r['flip'], r['flip_lo'], r['flip_hi'])
    return r, D


def frame():
    V, meta = load('swmp'); _, full = supports(V); w0 = windows(meta, full, range(2021, 2025)).sort_index()
    z = np.load(W / 'tables_vars/E2_days_swmp_pH_onframe.npz')
    assert (z['station'] == w0.station.to_numpy(str)).all() and (z['day'] == w0.day.dt.strftime('%Y-%m-%d').to_numpy(str)).all()
    VP = np.full(V.shape, np.nan, np.float32); VP[w0.index.to_numpy()] = z['values']
    ok = (np.isfinite(VP[w0.index.to_numpy()]).sum(1) >= 87) & np.isfinite(VP[w0.index.to_numpy()][:, SLOTS7]).all(1)
    wj = w0.loc[ok]
    per = wj.groupby(['station', 'year']).size(); keep = per[per >= 45].groupby(level=0).size(); keep = keep.index[keep >= 2]
    return V, VP, wj.loc[wj.station.isin(keep)]


if __name__ == '__main__':
    V, VP, w = frame()
    print('pH frame (= joint frame):', w.station.nunique(), 'sites,', w.network.nunique(), 'reserves,', len(w), 'site-days', flush=True)
    # ---- step 0: evaluability (plan s6), primary truth and criterion
    tt = {st: truth(VP, g.index.to_numpy(), PH)[0] for st, g in w.groupby('station')}
    net = w.groupby('station').network.first()
    exc = [s for s, t in tt.items() if t > .10]
    ev = dict(exceeding_sites=len(exc), exceeding_reserves=int(net.loc[exc].nunique()), non_exceeding_sites=len(tt) - len(exc),
              sites=len(tt), reserves=int(net.nunique()))
    ev['evaluable'] = ev['exceeding_sites'] >= 10 and ev['exceeding_reserves'] >= 5 and ev['non_exceeding_sites'] >= 10
    json.dump(ev, open(OUT / 'V_evaluability.json', 'w'), indent=1)
    print('EVALUABILITY', ev, flush=True)
    if not ev['evaluable']:
        print('NOT EVALUABLE: the plan\'s floor is not met; no contrast is computed.')
        sys.exit(0)
    # ---- confirmatory contrasts
    P = listing(VP, w, PH, 'pH_6.5-8.5'); P.to_csv(OUT / 'V_listing_probabilities_pH.csv.gz', index=False)
    O = listing(V, w, O2, 'O2_4.0_jointframe', designs=['7', '12'], cadences=(4,)); O.to_csv(OUT / 'V_listing_probabilities_O2_jointframe.csv.gz', index=False)
    keys = sorted(w.network.unique()); idx = np.random.default_rng(SEED).integers(0, len(keys), size=(B, len(keys)))
    P4 = P[P.cadence == 4]; O4 = O[O.cadence == 4]
    c1, D_ph = contrast(P4[P4.design == '12'], P4[P4.design == '7'], 'BINOM90', keys, idx)
    c1['predicted_sign'] = 'negative'; c1['contrary_to_prediction'] = bool(c1['verdict'] == 'MATERIAL' and c1['dBER'] > 0)
    co2, D_o2 = contrast(O4[O4.design == '12'], O4[O4.design == '7'], 'BINOM90', keys, idx)
    diff = co2['dBER'] - c1['dBER']; DD = D_o2 - D_ph
    c2 = dict(O2_jointframe=co2, pH=c1, conflict=bool(co2['verdict'] == 'MATERIAL' and co2['dBER'] > 0 and c1['verdict'] == 'MATERIAL' and c1['dBER'] < 0),
              trade=diff, trade_lo=ci(DD)[0], trade_hi=ci(DD)[1])
    json.dump(dict(evaluability=ev, contrast1_pH_12_vs_07_BINOM90_4wk=c1, contrast2_cross_variable=c2), open(OUT / 'V_primary_contrasts.json', 'w'),
              indent=1, default=float)
    print(json.dumps(dict(contrast1=c1, contrast2={k: v for k, v in c2.items() if k != 'pH'}), indent=1, default=float))
    # ---- exploratory (after the confirmatory contrasts)
    ex = []
    for label, C in PH_SENS.items():
        S = listing(VP, w, C, label, designs=['7', '12'], cadences=(4,))
        r, _ = contrast(S[S.design == '12'], S[S.design == '7'], 'BINOM90', keys, idx); ex.append(dict(analysis=label, **r))
    S = listing(VP, w, state_ph, 'pH_state_faithful', designs=['7', '12'], cadences=(4,))
    r, _ = contrast(S[S.design == '12'], S[S.design == '7'], 'BINOM90', keys, idx); ex.append(dict(analysis='pH_state_faithful_bounds', **r))
    for rule in ('RAW',):
        r, _ = contrast(P4[P4.design == '12'], P4[P4.design == '7'], rule, keys, idx); ex.append(dict(analysis=f'pH_6.5-8.5_{rule}', **r))
    r, _ = contrast(P4[P4.design == '12'], P4[P4.design == '7'], 'BINOM90', keys, idx, truth_col='T_daymin'); ex.append(dict(analysis='pH_6.5-8.5_daily_extreme_truth', **r))
    for cad in (2, 1):
        Pc = P[P.cadence == cad]
        r, _ = contrast(Pc[Pc.design == '12'], Pc[Pc.design == '7'], 'BINOM90', keys, idx); ex.append(dict(analysis=f'pH_6.5-8.5_cadence{cad}', **r))
    pd.DataFrame(ex).to_csv(OUT / 'V_exploratory.csv', index=False)
    print('exploratory written', len(ex))
