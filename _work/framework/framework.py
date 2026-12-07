"""Decision-aware listing design, validated out of sample (specification: _review/design_framework_spec.md; hashed with this file
in _work/framework/FRAMEWORK_FREEZE.txt before the first outcome run). Replaces the unhashed skeleton framework_v0_superseded.py.

Design space (spec s3): 3 hour mixes x 4 rules at each cadence, in the tie order of s5:
    mixes '12' (all 12:00), 'alt' (07:00 and 12:00 alternating within each summer, both offsets averaged -- the frozen
    cb_half_early_07_12 pattern), '07' (all 07:00); rules RAW, BINOM80, BINOM90 (frozen kmin), TR90.
TR90: each reading taken at hour h is compared with a translated criterion L_h; the BINOM90 table (frozen kmin) is applied unchanged
to the count of readings below their own L_h. L_h is network-wide, estimated on training data only: the value on a 0.05 mg/l grid
(L +/- 3.0) at which the reserve-weighted mean over training sites of the share of hour-h readings below L_h is closest to the
reserve-weighted mean of the share of all quarter-hours below L (L = 4.0); ties to the grid value nearer L.
Insufficient data (n below a rule's minimum) counts as NOT LISTED (spec s3).
Loss L_w = w FA + (1 - w) FI, reserve-weighted (frozen aggregation); w = 0.5 primary; four-weekly primary.
Primary split (s5): for each 2021-2024 frame reserve r, train on the 2013-2020 windows of all other reserves (129-station set),
estimate L_h, select by training L_0.5 (ties: lower training FI, then design order), score on reserve r's 2021-2024 sites.
Bootstrap (s7): B resamples of the 25 reserves; the whole procedure re-run in each replicate (training excludes every copy of the
test reserve); training sets failing evaluability (>= 10 truly exceeding sites in >= 5 reserves) drop the replicate.
Each site counts once: windows averaged within site, then sites within reserve, then reserves.
Reused unchanged from the frozen listing code: schedule_days, kmin, truth, supports, windows, load (section_E_plan); the held-out
frame builder (heldout/heldout_run.build, site_windows).

Precomputation makes re-selection exact: fixed-rule P(list) per site-window, design and cadence; TR90 P(list) on the full grid
(1-D in L_07 or L_12 for single-hour mixes, 2-D for 'alt'); per site-window hour shares below every grid value."""
import sys
from pathlib import Path
import numpy as np, pandas as pd

W = Path(__file__).resolve().parents[2] / '_work'; sys.path.insert(0, str(W)); sys.path.insert(0, str(W / 'heldout'))
from section_E_plan import schedule_days, kmin, truth  # noqa: E402

L0 = 4.0
GRID = np.round(np.arange(L0 - 3.0, L0 + 3.0 + 1e-9, 0.05), 2)            # 121 values, 1.00 ... 7.00
G = len(GRID); I0 = int(np.argmin(abs(GRID - L0)))
MIXES = ('12', 'alt', '07'); RULES = ('RAW', 'BINOM80', 'BINOM90', 'TR90')
DESIGNS = [(m, r) for m in MIXES for r in RULES]                            # tie order of spec s5
CADENCES = (4, 2, 1)
COMPARATORS = {'12+BINOM90': ('12', 'BINOM90'), '12+RAW': ('12', 'RAW'), 'alt+RAW': ('alt', 'RAW'), '07+BINOM90': ('07', 'BINOM90')}
B = 10000; SEED = 20261130; MIN_EXC_SITES = 10; MIN_EXC_RES = 5; MAX_DROPPED = 0.05


# ------------------------------------------------------------------ samples
def samples(V, s, mix):
    """List of (x, h) for every offset of a schedule s (rows into V, sorted by day, with 'year'). 'alt' replicates the frozen
    cb_half_early_07_12 alternation exactly (per summer, offsets 0 and 1, 07:00 when (i + off) is even)."""
    s = s.sort_values('day')
    if mix in ('12', '07'):
        h = int(mix); rows = s.index.to_numpy()
        return [(V[rows, h * 4].astype(float), np.full(len(rows), h))]
    out = []
    for off in (0, 1):
        xs, hs = [], []
        for _, g in s.groupby('year'):
            rr = g.index.to_numpy(); i = np.arange(len(rr)); early = (i + off) % 2 == 0
            xs.append(np.where(early, V[rr, 28], V[rr, 48])); hs.append(np.where(early, 7, 12))
        out.append((np.concatenate(xs).astype(float) if xs else np.array([]), np.concatenate(hs) if hs else np.array([], int)))
    return out


def decide_fixed(x, L, rule):
    """1 = listed, 0 = not listed (insufficient data counts as not listed)."""
    n = len(x); m = kmin(rule, n) if n else None
    return 0.0 if m is None else float((x < L).sum() >= m)


def tr90_grid(x, h, mix):
    """TR90 decision over the grid: 1-D (G,) for single-hour mixes, 2-D (G07, G12) for 'alt'."""
    n = len(x); m = kmin('BINOM90', n) if n else None
    if m is None:
        return np.zeros((G, G)) if mix == 'alt' else np.zeros(G)
    k07 = (x[h == 7][:, None] < GRID[None, :]).sum(0); k12 = (x[h == 12][:, None] < GRID[None, :]).sum(0)
    if mix == '07':
        return (k07 >= m).astype(float)
    if mix == '12':
        return (k12 >= m).astype(float)
    return ((k07[:, None] + k12[None, :]) >= m).astype(float)


# ------------------------------------------------------------------ precomputation per site-window
def precompute(V, w, cadences=CADENCES):
    """w: site-window rows (index into V) with network, station, window, day, year. Returns
    P   : DataFrame, one row per site-window x cadence x fixed design (mix, rule in RAW/BINOM80/BINOM90): Plist
    PT  : dict (station, window, cadence, mix) -> TR90 P(list) array on the grid
    SH  : DataFrame per site-window: network, station, window, T_time, T_daymin, a (all-day share below L0), s07, s12 (arrays over grid)."""
    rows, PT, sh = [], {}, []
    for (net, st, win), g in w.groupby(['network', 'station', 'window']):
        idx = g.index.to_numpy(); v = V[idx]
        t_time, t_day = truth(V, idx, L0)
        fin = np.isfinite(v)
        a = np.sum((v < L0) & fin) / fin.sum()
        s07 = (v[:, 28][:, None] < GRID[None, :]).mean(0); s12 = (v[:, 48][:, None] < GRID[None, :]).mean(0)
        sh.append(dict(network=net, station=st, window=win, T_time=t_time, T_daymin=t_day, a=a, s07=s07, s12=s12))
        for cad in cadences:
            scheds = [schedule_days(g, cad, wd, ph) for wd in range(5) for ph in range(4)]
            for mix in MIXES:
                smp = [xh for s in scheds for xh in samples(V, s, mix)]
                n_mean = float(np.mean([len(x) for x, _ in smp]))
                for rule in ('RAW', 'BINOM80', 'BINOM90'):
                    rows.append(dict(network=net, station=st, window=win, cadence=cad, mix=mix, rule=rule, n_mean=n_mean,
                                     Plist=float(np.mean([decide_fixed(x, L0, rule) for x, _ in smp]))))
                PT[(st, win, cad, mix)] = np.mean([tr90_grid(x, h, mix) for x, h in smp], axis=0)
    return pd.DataFrame(rows), PT, pd.DataFrame(sh)


# ------------------------------------------------------------------ reserve-level tables (sites counted once)
def reserve_tables(P, PT, SH, cadence, truth_col='T_time'):
    """Per reserve: fixed-design FA, FI (dict design -> value) and TR90 FA, FI grids per mix; hour-share curves S07, S12 and the
    all-day share A (reserve means of site means over windows); exceeding-site lists for evaluability."""
    exc = SH.set_index(['station', 'window'])[truth_col] > .10
    out = {}
    for net, sh in SH.groupby('network'):
        site = sh.groupby('station')
        R = dict(A=site.a.mean().mean(),
                 S07=np.mean([np.mean(np.vstack(g.s07), 0) for _, g in site], 0),
                 S12=np.mean([np.mean(np.vstack(g.s12), 0) for _, g in site], 0),
                 exc_sites=sorted({st for (st, wi) in exc.index if exc[(st, wi)] and st in set(sh.station)}))
        p = P[(P.network == net) & (P.cadence == cadence)]
        for mix, rule in DESIGNS:
            if rule == 'TR90':
                fa_s, fi_s = [], []
                for st, g in sh.groupby('station'):
                    ex = [PT[(st, wi, cadence, mix)] for wi in g.window if exc[(st, wi)]]
                    ne = [PT[(st, wi, cadence, mix)] for wi in g.window if not exc[(st, wi)]]
                    if ex:
                        fa_s.append(1 - np.mean(ex, 0))
                    if ne:
                        fi_s.append(np.mean(ne, 0))
                R[(mix, rule)] = (np.mean(fa_s, 0) if fa_s else None, np.mean(fi_s, 0) if fi_s else None)
            else:
                q = p[(p.mix == mix) & (p.rule == rule)].set_index(['station', 'window']).Plist
                fa = [1 - q[[(st, wi) for wi in g.window if exc[(st, wi)]]].mean() for st, g in sh.groupby('station')
                      if any(exc[(st, wi)] for wi in g.window)]
                fi = [q[[(st, wi) for wi in g.window if not exc[(st, wi)]]].mean() for st, g in sh.groupby('station')
                      if any(not exc[(st, wi)] for wi in g.window)]
                R[(mix, rule)] = (np.mean(fa) if fa else None, np.mean(fi) if fi else None)
        out[net] = R
    return out


# ------------------------------------------------------------------ vectorised form (used by cross_fit_vec and bootstrap_vec)
FIXED = [d for d in DESIGNS if d[1] != 'TR90']


def to_arrays(tables, keys):
    """Stack reserve tables over a fixed reserve universe `keys` (absent reserves are all-NaN / zero)."""
    R = len(keys); nanv = lambda shape: np.full(shape, np.nan)
    A = nanv(R); S07 = nanv((R, G)); S12 = nanv((R, G)); FA = nanv((R, len(FIXED))); FI = nanv((R, len(FIXED)))
    TFA = {'07': nanv((R, G)), '12': nanv((R, G)), 'alt': nanv((R, G, G))}; TFI = {m: v.copy() for m, v in TFA.items()}
    nexc = np.zeros(R, int); present = np.zeros(R, bool)
    for i, k in enumerate(keys):
        if k not in tables:
            continue
        t = tables[k]; present[i] = True; A[i] = t['A']; S07[i] = t['S07']; S12[i] = t['S12']; nexc[i] = len(t['exc_sites'])
        for j, d in enumerate(FIXED):
            fa, fi = t[d]; FA[i, j] = np.nan if fa is None else fa; FI[i, j] = np.nan if fi is None else fi
        for mix in MIXES:
            fa, fi = t[(mix, 'TR90')]
            if fa is not None:
                TFA[mix][i] = fa
            if fi is not None:
                TFI[mix][i] = fi
    return dict(keys=keys, A=A, S07=S07, S12=S12, FA=FA, FI=FI, TFA=TFA, TFI=TFI, nexc=nexc, present=present)


def _wmean(c, v):
    """Weighted nan-mean along axis 0 (c: weights over reserves)."""
    ok = np.isfinite(v); cc = c.reshape((-1,) + (1,) * (v.ndim - 1)) * ok
    s = cc.sum(0)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(s > 0, np.nansum(np.where(ok, v, 0) * cc, 0) / s, np.nan)


def estimate_L_vec(T, c):
    m = (c > 0) & T['present']; cc = c[m]
    A = np.sum(cc * T['A'][m]) / cc.sum()
    out = []
    for h in ('S07', 'S12'):
        S = np.sum(cc[:, None] * T[h][m], 0) / cc.sum()
        d = np.abs(S - A); best = np.flatnonzero(np.isclose(d, d.min(), rtol=0, atol=1e-12))
        out.append(int(best[np.argmin(np.abs(best - I0))]))
    return tuple(out)


def design_matrix(T, Lidx):
    """FA, FI per reserve for all 12 designs (R x 12, in DESIGNS order) at the translation Lidx."""
    i07, i12 = Lidx
    tr = {'07': (T['TFA']['07'][:, i07], T['TFI']['07'][:, i07]), '12': (T['TFA']['12'][:, i12], T['TFI']['12'][:, i12]),
          'alt': (T['TFA']['alt'][:, i07, i12], T['TFI']['alt'][:, i07, i12])}
    FA = np.empty((len(T['keys']), len(DESIGNS))); FI = np.empty_like(FA)
    for j, d in enumerate(DESIGNS):
        if d[1] == 'TR90':
            FA[:, j], FI[:, j] = tr[d[0]]
        else:
            jj = FIXED.index(d); FA[:, j] = T['FA'][:, jj]; FI[:, j] = T['FI'][:, jj]
    return FA, FI


def select_vec(T, c, wt):
    Lidx = estimate_L_vec(T, c)
    FA, FI = design_matrix(T, Lidx)
    fa, fi = _wmean(c, FA), _wmean(c, FI)
    loss = np.round(wt * fa + (1 - wt) * fi, 12); fi = np.round(fi, 12)      # exact ties up to floating-point noise
    key = np.lexsort((np.arange(len(DESIGNS)), np.where(np.isfinite(fi), fi, np.inf), np.where(np.isfinite(loss), loss, np.inf)))
    return int(key[0]), Lidx


def evaluable_vec(T, c):
    drawn = (c > 0) & T['present']
    return T['nexc'][drawn].sum() >= MIN_EXC_SITES and np.count_nonzero(T['nexc'][drawn] > 0) >= MIN_EXC_RES


def cross_fit_vec(Ttr, Tte, ctr, cte, wt, comparators=COMPARATORS):
    """Ttr, Tte: arrays over the same reserve universe; ctr, cte: multiplicities over the universe (test multiplicities only
    for test reserves). Returns dict with selected/comparator FA, FI, loss and the per-fold selections, or None if any training set
    fails evaluability."""
    rs = np.flatnonzero((cte > 0) & Tte['present'])
    sel_FA, sel_FI, folds = np.full(len(rs), np.nan), np.full(len(rs), np.nan), {}
    for n_, r in enumerate(rs):
        c = ctr.copy(); c[r] = 0
        if not evaluable_vec(Ttr, c):
            return None
        j, Lidx = select_vec(Ttr, c, wt)
        FA, FI = design_matrix(Tte, Lidx)
        sel_FA[n_], sel_FI[n_] = FA[r, j], FI[r, j]
        folds[Ttr['keys'][r]] = (DESIGNS[j], Lidx)
    w_ = cte[rs].astype(float)
    m = lambda v: float(_wmean(w_, v))
    out = {'selected': dict(FA=m(sel_FA), FI=m(sel_FI))}
    for name, d in comparators.items():
        j = DESIGNS.index(d)
        out[name] = dict(FA=m(Tte['FA'][rs, FIXED.index(d)]), FI=m(Tte['FI'][rs, FIXED.index(d)]))
    for v in out.values():
        v['loss'] = wt * v['FA'] + (1 - wt) * v['FI']
    out['folds'] = folds
    return out


def bootstrap_vec(Ttr, Tte, wt, B_=B, seed=SEED):
    """Nested bootstrap over the reserve universe (Ttr['keys']); the whole cross-fitted procedure is re-run in each replicate."""
    rng = np.random.default_rng(seed); R = len(Ttr['keys'])
    d = {name: [] for name in COMPARATORS}; dropped = 0; sel_counts = {}; Ls = []; edge = 0
    for _ in range(B_):
        c = np.bincount(rng.integers(0, R, R), minlength=R)
        res = cross_fit_vec(Ttr, Tte, c, c, wt)
        # spec s6: a failed training set or an undefined test aggregate drops the replicate (counted toward the 5% rule)
        if res is None or not all(np.isfinite(res[k]['loss']) for k in ['selected'] + list(COMPARATORS)):
            dropped += 1; continue
        for name in COMPARATORS:
            d[name].append(res['selected']['loss'] - res[name]['loss'])
        for r, (des, Lidx) in res['folds'].items():
            sel_counts[des] = sel_counts.get(des, 0) + 1; Ls.append(Lidx)
            edge += any(i in (0, G - 1) for i in Lidx)
    return {k: np.array(v) for k, v in d.items()}, dropped, sel_counts, dict(L=np.array(Ls), edge_folds=edge)


# ------------------------------------------------------------------ L_h estimation, selection, scoring (reference, loop form)
def estimate_L(train, counts):
    """train: reserve tables; counts: dict reserve -> multiplicity (>= 1). Returns (i07, i12) grid indices."""
    keys = [k for k in counts if k in train]; c = np.array([counts[k] for k in keys], float)
    A = np.sum(c * np.array([train[k]['A'] for k in keys])) / c.sum()
    idx = []
    for h in ('S07', 'S12'):
        S = np.sum(c[:, None] * np.vstack([train[k][h] for k in keys]), 0) / c.sum()
        d = np.abs(S - A); best = np.flatnonzero(np.isclose(d, d.min(), rtol=0, atol=1e-12))
        idx.append(int(best[np.argmin(np.abs(best - I0))]))               # ties to the grid value nearer L0
    return tuple(idx)


def design_value(R, design, Lidx, which):
    fa, fi = R[design]
    v = fa if which == 'FA' else fi
    if v is None:
        return np.nan
    if design[1] != 'TR90':
        return v
    mix = design[0]
    return v[Lidx[0]] if mix == '07' else v[Lidx[1]] if mix == '12' else v[Lidx[0], Lidx[1]]


def aggregate(tables, counts, design, Lidx):
    """Reserve-weighted FA and FI (nan-mean over reserves that have them), with multiplicities."""
    out = []
    for which in ('FA', 'FI'):
        vals = np.array([design_value(tables[k], design, Lidx, which) for k in counts if k in tables])
        cs = np.array([counts[k] for k in counts if k in tables], float)
        ok = np.isfinite(vals)
        out.append(float(np.sum(cs[ok] * vals[ok]) / cs[ok].sum()) if ok.any() else np.nan)
    return tuple(out)


def evaluable(train, counts):
    sites = {s for k in counts if k in train for s in train[k]['exc_sites']}
    res = {k for k in counts if k in train and train[k]['exc_sites']}
    return len(sites) >= MIN_EXC_SITES and len(res) >= MIN_EXC_RES


def select(train, counts, wt):
    Lidx = estimate_L(train, counts)
    best = None
    for j, d in enumerate(DESIGNS):
        fa, fi = aggregate(train, counts, d, Lidx)
        loss = round(wt * fa + (1 - wt) * fi, 12) if np.isfinite(fa) and np.isfinite(fi) else np.nan
        key = (np.inf if not np.isfinite(loss) else loss, np.inf if not np.isfinite(fi) else round(fi, 12), j)
        if best is None or key < best[0]:
            best = (key, d)
    return best[1], Lidx


def cross_fit(train, test, train_counts, test_counts, wt, comparators=COMPARATORS):
    """Leave-one-reserve-out across time. train_counts / test_counts: reserve -> multiplicity (point estimate: all 1).
    Returns per-test-reserve selections and the aggregated test losses of the selection and the comparators, or None if any
    training set fails evaluability."""
    folds = {}
    for r in test_counts:
        if r not in test:
            continue
        tc = {k: v for k, v in train_counts.items() if k != r}
        if not evaluable(train, tc):
            return None
        d, Lidx = select(train, tc, wt)
        folds[r] = (d, Lidx)
    # test aggregation, reserve-weighted with multiplicity, each test reserve scored under its own fold's selection
    def agg(fn):
        fa = [(test_counts[r], fn(r, 'FA')) for r in folds]; fi = [(test_counts[r], fn(r, 'FI')) for r in folds]
        m = lambda z: (lambda c, v: float(np.sum(c[np.isfinite(v)] * v[np.isfinite(v)]) / c[np.isfinite(v)].sum()))(
            np.array([a for a, _ in z], float), np.array([b for _, b in z], float))
        FA, FI = m(fa), m(fi)
        return dict(FA=FA, FI=FI, loss=wt * FA + (1 - wt) * FI)
    res = {'selected': agg(lambda r, which: design_value(test[r], folds[r][0], folds[r][1], which))}
    for name, d in comparators.items():
        res[name] = agg(lambda r, which, d=d: design_value(test[r], d, folds[r][1], which))
    res['folds'] = folds
    return res


def bootstrap(train, test, wt, reserves, B_=B, seed=SEED):
    """Nested bootstrap over the reserve universe (25 reserves). Returns arrays of dL vs each comparator and the dropped count."""
    rng = np.random.default_rng(seed)
    d = {name: [] for name in COMPARATORS}; dropped = 0; sel_counts = {}
    for _ in range(B_):
        draw = rng.choice(reserves, size=len(reserves), replace=True)
        counts = pd.Series(draw).value_counts().to_dict()
        res = cross_fit(train, test, counts, {k: v for k, v in counts.items() if k in test}, wt)
        if res is None:
            dropped += 1; continue
        for name in COMPARATORS:
            d[name].append(res['selected']['loss'] - res[name]['loss'])
        for r, (des, _) in res['folds'].items():
            sel_counts[des] = sel_counts.get(des, 0) + 1
    return {k: np.array(v) for k, v in d.items()}, dropped, sel_counts


def classify(delta, lo, hi):
    if abs(delta) >= .05 and (lo > 0 or hi < 0):
        return 'MATERIAL'
    if lo <= 0 <= hi and abs(delta) < .025:
        return 'NULL'
    return 'INCONCLUSIVE'


def verdict(primary, primary_cls, secondary, secondary_cls, dropped_share):
    if dropped_share > MAX_DROPPED:
        return 'INCONCLUSIVE (more than 5% of replicates dropped)'
    if not (primary_cls == 'MATERIAL' and primary < 0):
        return 'F'
    if secondary_cls == 'MATERIAL' and secondary < 0:
        return 'S1'
    if secondary_cls == 'MATERIAL' and secondary > 0:
        return 'P'
    return 'S2'
