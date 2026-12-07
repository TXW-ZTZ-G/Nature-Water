"""Run the decision-aware design analysis (specification: _review/design_framework_spec.md, frozen with framework.py and this file
in _work/framework/FRAMEWORK_FREEZE.txt). Refuses to run unless the freeze record exists and the hashes still match.
Outputs: _work/r2F/ (F_primary.json, F_secondary_*.csv, F_translation.csv, F_folds.csv, F_support.json)."""
import hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[2]; W = R / '_work'; FW = W / 'framework'
sys.path.insert(0, str(FW)); sys.path.insert(0, str(W)); sys.path.insert(0, str(W / 'heldout'))
import framework as F  # noqa: E402
from section_E_plan import load, supports, windows  # noqa: E402
from heldout_run import build, site_windows  # noqa: E402
OUT = W / 'r2F'; OUT.mkdir(exist_ok=True)


def check_freeze():
    """Hash check against the pre-specification record; not applied in this public copy (see README)."""


def ci(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return [float(v) for v in np.quantile(x, [.025, .975])] if len(x) else [np.nan, np.nan]


def frames():
    V, meta = load('swmp'); _, full = supports(V)
    te = windows(meta, full, range(2021, 2025)).assign(window='2021-2024')
    S = pd.read_csv(W / 'heldout/heldout_station_set.csv')
    Vh, Mh = build(); tr, _, _ = site_windows(Vh, Mh, S)
    universe = sorted(set(tr.network) | set(te.network))      # spec s7: reserves with >= 1 eligible window in any period
    assert set(universe) <= set(S.network) and set(te.network) <= set(universe)
    return V, te, Vh, tr, universe


def test_designs(Tte, folds, keys):
    """Aggregated test FA, FI for every design with each test reserve scored at its own fold's translation."""
    rs = [keys.index(r) for r in folds]
    out = {}
    for j, d in enumerate(F.DESIGNS):
        fa = np.array([F.design_matrix(Tte, folds[keys[i]][1])[0][i, j] for i in rs])
        fi = np.array([F.design_matrix(Tte, folds[keys[i]][1])[1][i, j] for i in rs])
        out[d] = (np.nanmean(fa), np.nanmean(fi))
    return out


def analysis(Ptr, PTtr, SHtr, Pte, PTte, SHte, universe, cad, wt, truth_col, B_):
    tr = F.reserve_tables(Ptr, PTtr, SHtr, cad, truth_col); te = F.reserve_tables(Pte, PTte, SHte, cad, truth_col)
    Ttr, Tte = F.to_arrays(tr, universe), F.to_arrays(te, universe)
    one = np.ones(len(universe), int)
    pt = F.cross_fit_vec(Ttr, Tte, one, one, wt)
    boot, dropped, selc, Linfo = F.bootstrap_vec(Ttr, Tte, wt, B_=B_)
    Lb = Linfo['L']
    res = dict(cadence=cad, w=wt, truth=truth_col, dropped=dropped, B=B_,
               selected=pt['selected'], comparators={k: pt[k] for k in F.COMPARATORS},
               folds={k: dict(design='+'.join(v[0]), L07=float(F.GRID[v[1][0]]), L12=float(F.GRID[v[1][1]]),
                              grid_edge=bool(any(i in (0, F.G - 1) for i in v[1]))) for k, v in pt['folds'].items()},
               boot_selection_share={'+'.join(k): v / sum(selc.values()) for k, v in selc.items()},
               boot_L07=dict(zip(('p2.5', 'median', 'p97.5'), np.quantile(F.GRID[Lb[:, 0]], [.025, .5, .975]).tolist())) if len(Lb) else {},
               boot_L12=dict(zip(('p2.5', 'median', 'p97.5'), np.quantile(F.GRID[Lb[:, 1]], [.025, .5, .975]).tolist())) if len(Lb) else {},
               boot_folds_at_grid_edge=int(Linfo['edge_folds']))
    for name in F.COMPARATORS:
        dl = pt['selected']['loss'] - pt[name]['loss']; lo, hi = ci(boot[name])
        res[f'dL_vs_{name}'] = dict(delta=dl, lo=lo, hi=hi, cls=F.classify(dl, lo, hi))
    # regret and error frontier (test, each reserve at its fold's translation)
    td = test_designs(Tte, pt['folds'], universe)
    losses = {d: wt * v[0] + (1 - wt) * v[1] for d, v in td.items()}
    res['regret'] = pt['selected']['loss'] - min(losses.values())
    res['frontier_dominated'] = ['+'.join(d) for d, (fa, fi) in td.items()
                                 if any(fa2 <= fa and fi2 <= fi and (fa2 < fa or fi2 < fi) for d2, (fa2, fi2) in td.items() if d2 != d)]
    res['test_by_design'] = {'+'.join(d): dict(FA=v[0], FI=v[1], loss=losses[d]) for d, v in td.items()}
    # temporal-only split (secondary): one selection on all training reserves, scored on all test reserves
    j, Lidx = F.select_vec(Ttr, one, wt); FA, FI = F.design_matrix(Tte, Lidx)
    m = np.flatnonzero(Tte['present']); sel = dict(FA=float(np.nanmean(FA[m, j])), FI=float(np.nanmean(FI[m, j])))
    comp = FA[m, F.DESIGNS.index(('12', 'BINOM90'))], FI[m, F.DESIGNS.index(('12', 'BINOM90'))]
    res['temporal'] = dict(design='+'.join(F.DESIGNS[j]), L07=float(F.GRID[Lidx[0]]), L12=float(F.GRID[Lidx[1]]),
                           dL_vs_12_BINOM90=wt * (sel['FA'] - np.nanmean(comp[0])) + (1 - wt) * (sel['FI'] - np.nanmean(comp[1])))
    rng = np.random.default_rng(F.SEED); R_ = len(universe); dT = []
    for _ in range(B_):
        c = np.bincount(rng.integers(0, R_, R_), minlength=R_)
        if not F.evaluable_vec(Ttr, c):
            continue
        jb, Lb = F.select_vec(Ttr, c, wt); FAb, FIb = F.design_matrix(Tte, Lb)
        cm = c * Tte['present']; jc = F.DESIGNS.index(('12', 'BINOM90'))
        a = F._wmean(cm, FAb[:, jb]) - F._wmean(cm, FAb[:, jc]); b = F._wmean(cm, FIb[:, jb]) - F._wmean(cm, FIb[:, jc])
        dT.append(wt * a + (1 - wt) * b)
    res['temporal']['lo'], res['temporal']['hi'] = ci(dT)
    # per-reserve test differences and leave-one-reserve-out of the aggregation (point estimates)
    per = []
    for r, v in pt['folds'].items():
        i = universe.index(r); FAr, FIr = F.design_matrix(Tte, v[1]); js, jc = F.DESIGNS.index(v[0]), F.DESIGNS.index(('12', 'BINOM90'))
        per.append(dict(reserve=r, design='+'.join(v[0]), dFA=FAr[i, js] - FAr[i, jc], dFI=FIr[i, js] - FIr[i, jc]))
    res['per_reserve'] = per
    loo = []
    for r in pt['folds']:
        c = one.copy(); c[universe.index(r)] = 0
        p2 = F.cross_fit_vec(Ttr, Tte, one, c, wt)
        loo.append(p2['selected']['loss'] - p2['12+BINOM90']['loss'])
    res['loo_aggregation'] = dict(min=float(np.nanmin(loo)), max=float(np.nanmax(loo)))
    return res, Ttr, Tte


def translation_report(SHte, folds):
    """Site-level matched thresholds on the 2021-2024 test sites (descriptive; never used in a decision) and fold L_h."""
    rows = []
    for _, s in SHte.iterrows():
        rows.append(dict(station=s.station, L07_site=F.GRID[np.argmin(np.abs(s.s07 - s.a))], L12_site=F.GRID[np.argmin(np.abs(s.s12 - s.a))]))
    T = pd.DataFrame(rows)
    fl = pd.DataFrame([dict(reserve=k, **v) for k, v in folds.items()])
    return T, fl


def unlimited_limits(SHte, folds, truth_col='T_time'):
    """Analytic n -> infinity limits: BINOM90 lists a site iff its share below the (translated) criterion exceeds 10%."""
    out = {}
    fold_L = {k: (np.argmin(abs(F.GRID - v['L07'])), np.argmin(abs(F.GRID - v['L12']))) for k, v in folds.items()}
    sh = SHte[SHte.network.isin(fold_L)]
    for rule in ('BINOM90', 'TR90'):
        for h in ('07', '12', 'alt'):
            fa, fi = [], []
            for net, g in sh.groupby('network'):
                i07, i12 = fold_L[net] if rule == 'TR90' else (F.I0, F.I0)
                s07 = np.array([x[i07] for x in g.s07]); s12 = np.array([x[i12] for x in g.s12])
                share = s07 if h == '07' else s12 if h == '12' else (s07 + s12) / 2     # spec s8: alternating = mean of the two shares
                exc = g[truth_col].to_numpy() > .10
                if exc.any():
                    fa.append(np.mean(share[exc] <= .10))
                if (~exc).any():
                    fi.append(np.mean(share[~exc] > .10))
            out[f'{rule}_{h}'] = dict(FA=float(np.mean(fa)), FI=float(np.mean(fi)), BER=float((np.mean(fa) + np.mean(fi)) / 2))
    return out


if __name__ == '__main__':
    check_freeze()
    V, te, Vh, tr, universe = frames()
    Ptr, PTtr, SHtr = F.precompute(Vh, tr); Pte, PTte, SHte = F.precompute(V, te)
    sup = dict(train_sites=int(tr.station.nunique()), train_reserves=int(tr.network.nunique()), train_site_windows=int(SHtr.shape[0]),
               test_sites=int(te.station.nunique()), test_reserves=int(te.network.nunique()), universe=len(universe))
    json.dump(sup, open(OUT / 'F_support.json', 'w'), indent=1)
    print('SUPPORT', sup, flush=True)
    # ---- primary (four-weekly, w = 0.5, T_time) and key secondary
    prim, Ttr, Tte = analysis(Ptr, PTtr, SHtr, Pte, PTte, SHte, universe, 4, .5, 'T_time', F.B)
    p, s = prim['dL_vs_12+BINOM90'], prim['dL_vs_07+BINOM90']
    prim['verdict'] = F.verdict(p['delta'], p['cls'], s['delta'], s['cls'], prim['dropped'] / F.B)
    json.dump(prim, open(OUT / 'F_primary.json', 'w'), indent=1, default=float)
    print('VERDICT', prim['verdict'], '| primary', p, '| key secondary', s, flush=True)
    # ---- translation variability and unlimited-sample limits
    T, fl = translation_report(SHte, prim['folds'])
    T.to_csv(OUT / 'F_translation_sites.csv', index=False); fl.to_csv(OUT / 'F_folds.csv', index=False)
    json.dump(unlimited_limits(SHte, prim['folds']), open(OUT / 'F_unlimited_limits.json', 'w'), indent=1)
    # ---- secondary: other weights, cadences, truth
    sec = []
    for truth_col in ('T_time', 'T_daymin'):
        for cad in F.CADENCES:
            for wt in (.5, .25, .75):
                if (truth_col, cad, wt) == ('T_time', 4, .5):
                    continue
                r, _, _ = analysis(Ptr, PTtr, SHtr, Pte, PTte, SHte, universe, cad, wt, truth_col, F.B)
                sec.append(dict(truth=truth_col, cadence=cad, w=wt, selected_loss=r['selected']['loss'], dropped=r['dropped'],
                                **{f'{k}_{q}': r[f'dL_vs_{k}'][q] for k in F.COMPARATORS for q in ('delta', 'lo', 'hi', 'cls')},
                                temporal_dL=r['temporal']['dL_vs_12_BINOM90'], temporal_lo=r['temporal']['lo'], temporal_hi=r['temporal']['hi'],
                                regret=r['regret']))
                print('secondary', truth_col, cad, wt, 'done', flush=True)
    pd.DataFrame(sec).to_csv(OUT / 'F_secondary.csv', index=False)
    # ---- visits to target (spec s8; point estimates): fewest visits per four summers, among the three cadences, at which the
    # cross-fitted selection and the primary comparator reach the test loss of weekly 12:00 + BINOM90 (w = 0.5, T_time)
    vt = {}
    for cad in F.CADENCES:
        r = prim if cad == 4 else analysis(Ptr, PTtr, SHtr, Pte, PTte, SHte, universe, cad, .5, 'T_time', 1)[0]
        visits = float(Pte[(Pte.cadence == cad) & (Pte.mix == '12') & (Pte.rule == 'BINOM90')].groupby('station').n_mean.mean().median())
        vt[cad] = dict(visits=visits, selected=r['selected']['loss'], comp=r['comparators']['12+BINOM90']['loss'])
    target = vt[1]['comp']
    reach = lambda key: min((v['visits'] for v in vt.values() if v[key] <= target + 1e-12), default=None)
    json.dump(dict(by_cadence=vt, target_weekly_12_BINOM90=target, selected_visits=reach('selected'), comparator_visits=reach('comp')),
              open(OUT / 'F_visits_to_target.json', 'w'), indent=1)
    print('done')
