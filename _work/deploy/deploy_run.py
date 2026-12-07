"""Pre-specification A: site-specific translation from a short continuous deployment (_review/deployment_translation_spec.md,
hashed with this file in DEPLOY_FREEZE.txt before any outcome of this analysis was computed).

Usage:  python deploy_run.py primary | reverse | rivers
  primary  grabs and truth: 2021-2024 listing frame (section_E_plan.windows); calibration: the same station's eligible days of
           2017-2020 (held-out frame, full support, off-grid station-summers excluded; no window rule).
  reverse  grabs and truth: the 2017-2020 held-out site-windows (heldout_run.site_windows); calibration: the station's eligible
           days of 2021-2024 (full support; no window rule).
  rivers   calibration: each site's earliest eligible summer (>= 45 full-support days); grabs and truth: its later summers, which
           must meet the window rule (section_E_plan.windows: >= 45 days in >= 2 summers). Run only after the river primary.

Construction (spec s1):
- Deployment of D days (D = 3, 7, 14, 28; primary 14): a start day drawn uniformly among the eligible calibration days whose run
  of D calendar days ends by 30 September of the same summer; the run's valid days = eligible days inside it; a run with fewer
  than 0.8 D valid days is redrawn, up to 50 times; if a draw still fails the site is "no deployment" for that D (counted).
  20 draws per site and D; draws use their own generator (seed 20261205), sites in sorted order, D in the order above.
- Diagnostic arm: the whole calibration period (all eligible calibration days), one "draw".
- Site translation per draw: s_all = share of the run's valid quarter-hours below L = 4.0; hour band = the run's readings at the
  9 quarter-hours h-60 ... h+60 min; L_h = s_all-quantile of the band (linear interpolation), clipped to [1.0, 7.0]; fallback
  L_h = 4.0 if s_all = 0 or s_all >= 0.95 (counted).
- site-TR90: BINOM90 (frozen kmin) applied to the count of grabs below their own draw's L_h; P(list) = mean over the 20
  four-weekly weekday x phase starts and the 20 draws.
- Basis (iii) everywhere: starts with n below the rule's minimum count as NOT LISTED (framework.decide_fixed convention).
- Comparators on the SAME sites (s1a): the twelve design-search designs (mixes 12, alt, 07 x RAW, BINOM80, BINOM90, TR90), with
  the network-wide TR90 L_h of the site's cluster: primary frame, the design-search fold values (r2F/F_folds.csv); reverse
  frame and rivers, the design-search estimator (framework.estimate_L: 0.05 grid 1.00-7.00, closest-to, cluster-weighted)
  applied leave-one-cluster-out to the other clusters' CALIBRATION-period data only.
- Truth: T_time > 10% at 4.0 mg/l on the grab window. Site FA = 1 - P(list) if truly exceeding, FI = P(list) otherwise; cluster
  means over sites; equal cluster weights; BER = (FA + FI) / 2.
- Site set: for each D, the sites holding a deployment of that D (all designs recomputed on that set); the primary, key
  secondaries, frontier, stability and diagnostic arm use the D = 14 set.
Contrasts (spec s2), cluster bootstrap B = 10,000, seed 20261205 (deployment draws fixed inside the bootstrap):
- primary dBER = BER(12 + site-TR90, D = 14) - BER(12 + BINOM90), with dFA, dFI; frozen plan s7 class for dBER; per-error classes.
- key (a): 12 + site-TR90 against 12 + RAW: dBER, dFA, dFI with classes; non-inferiority = upper 95% limit < +2.5 pp.
- key (b): frontier = candidates (the twelve designs) not dominated on point (FA, FI); "beyond" when site-TR90 is dominated by
  no candidate and, against the frontier design with the nearest FI, has a material fall in FA with FI upper limit < +2.5 pp,
  or a material fall in FI with FA upper limit < +2.5 pp.
- stability: per site, drift = |s_h,later(L_h,earlier) - s_all,later(L)| (mean over draws), untranslated drift
  = |s_h,later(L) - s_all,later(L)|; medians over the D = 14 sites, for D = 14 and the whole window; reading table of s2.
- persistence: primary contrast by lag group (1-2, 3-4 years), lag = years from the draw's deployment summer to the nearest
  grab summer of the site; site P(list) averaged over the draws in the group; descriptive.
- secondaries: 07 + site-TR90 vs 07 + BINOM90; site-TR90 vs network TR90 at 12 and 07; D = 3, 7, 28; fallback shares; L_h spread.
Minimum sample size (s1a, amendment 6): a site enters only if its grab window's four-weekly starts average n >= 10; excluded
sites are counted. Evaluability (s3): >= 10 truly exceeding sites in >= 5 clusters and >= 10 non-exceeding sites in >= 5 clusters, holding a
D = 14 deployment; checked first and reported whatever it shows.
Verdicts (s3): A1a, A1b, A2 (two wording variants by the dBER against 12 + RAW), A3; diagnostic reading; stability reading.
Outputs: _work/r2K/."""
import hashlib, json, math, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[2]; W = R / '_work'; HERE = Path(__file__).parent
for p in (W, W / 'heldout', W / 'rivers', W / 'framework'):
    sys.path.insert(0, str(p))
from section_E_plan import load, supports, windows, schedule_days, truth, kmin  # noqa: E402
import framework as F  # noqa: E402
OUT = W / 'r2K'
L = 4.0; DS = (3, 7, 14, 28); D0 = 14; NDRAW = 20; MAXTRY = 50; B = 10000; SEED = 20261205
FROZEN = ('_review/deployment_translation_spec.md', '_work/deploy/deploy_run.py')
DESIGNS = [f'{m}+{r}' for m, r in F.DESIGNS]                               # the twelve, in design-search order
REF = '12+RAW'; BASE = '12+BINOM90'


def check_freeze():
    """Hash check against the pre-specification record; not applied in this public copy (see README)."""


# ------------------------------------------------------------------ deployment and translation
def deploy(cal, D, rng):
    """cal: the site's eligible calibration days (index = rows into Vc; column day). Returns a list of (rows, summer) or None."""
    cal = cal.sort_values('day')
    if D == 'whole':
        return [(cal.index.to_numpy(), None)]
    end_ok = (cal.day + pd.Timedelta(days=D - 1)) <= pd.to_datetime(cal.day.dt.year.astype(str) + '-09-30')
    adm = cal.day[end_ok].to_numpy()
    if len(adm) == 0:
        return None
    need = math.ceil(0.8 * D - 1e-9); days = cal.day.to_numpy(); rows = cal.index.to_numpy()
    out = []
    for _ in range(NDRAW):
        for _try in range(1 + MAXTRY):
            s = adm[rng.integers(len(adm))]
            sel = (days >= s) & (days <= s + np.timedelta64(D - 1, 'D'))
            if sel.sum() >= need:
                out.append((rows[sel], int(pd.Timestamp(s).year))); break
        else:
            return None
    return out


def translate(v):
    """v: (days, 96) calibration readings. Returns ({7: L07, 12: L12}, fallback)."""
    fin = np.isfinite(v); s_all = ((v < L) & fin).sum() / fin.sum()
    if s_all == 0 or s_all >= .95:
        return {7: L, 12: L}, True
    out = {}
    for h in (7, 12):
        band = v[:, 4 * h - 4: 4 * h + 5]; b = band[np.isfinite(band)]
        out[h] = float(np.clip(np.quantile(b, s_all), L - 3, L + 3))
    return out, False


# ------------------------------------------------------------------ grabs and decisions (basis iii)
def grabs(V, g):
    g = g.assign(year=g.day.dt.year)
    scheds = [schedule_days(g, 4, wd, ph) for wd in range(5) for ph in range(4)]
    return {mix: [xh for s in scheds for xh in F.samples(V, s, mix)] for mix in F.MIXES}


def p_tr(smp, L07, L12):
    """P(list) of BINOM90 on counts below hour-specific criteria; L07, L12 arrays over draws -> (draws,) P per draw."""
    L07, L12 = np.atleast_1d(L07), np.atleast_1d(L12); acc = np.zeros(len(L07))
    for x, h in smp:
        n = len(x); m = kmin('BINOM90', n) if n else None
        if m is None:
            continue                                                        # insufficient: not listed
        k = (x[h == 7][:, None] < L07[None, :]).sum(0) + (x[h == 12][:, None] < L12[None, :]).sum(0)
        acc += k >= m
    return acc / len(smp)


def site_record(V, g, Lnet, deps, Vc):
    """Per-site P(list) for every design and every D, plus stability inputs."""
    idx = g.index.to_numpy(); T_time = truth(V, idx, L)[0]
    G_ = grabs(V, g)
    rec = dict(T_time=T_time, n4_mean=float(np.mean([len(x) for x, _ in G_['12']])))
    for m, r in F.DESIGNS:
        rec[f'{m}+{r}'] = (float(p_tr(G_[m], Lnet[7], Lnet[12])[0]) if r == 'TR90'
                           else float(np.mean([F.decide_fixed(x, L, r) for x, _ in G_[m]])))
    later07 = V[idx, 28].astype(float); later12 = V[idx, 48].astype(float)
    rec['udrift12'] = abs(np.mean(later12 < L) - T_time); rec['udrift07'] = abs(np.mean(later07 < L) - T_time)
    years = np.array(sorted(g.day.dt.year.unique()))
    per_draw = {}
    for D, dl in deps.items():
        if dl is None:
            rec[f'has_{D}'] = False; continue
        rec[f'has_{D}'] = True
        tr = [translate(Vc[rows]) for rows, _ in dl]
        L07 = np.array([t[0][7] for t in tr]); L12 = np.array([t[0][12] for t in tr])
        rec[f'fallback_{D}'] = float(np.mean([t[1] for t in tr]))
        rec[f'L07_{D}'] = float(L07.mean()); rec[f'L12_{D}'] = float(L12.mean())
        p12 = p_tr(G_['12'], np.full(len(L12), -np.inf), L12)          # 12:00-only mix: it holds no 07:00 readings
        p07 = p_tr(G_['07'], L07, np.full(len(L07), -np.inf))
        rec[f'site12_{D}'] = float(p12.mean()); rec[f'site07_{D}'] = float(p07.mean())
        rec[f'drift12_{D}'] = float(np.mean([abs(np.mean(later12 < l) - T_time) for l in L12]))
        rec[f'drift07_{D}'] = float(np.mean([abs(np.mean(later07 < l) - T_time) for l in L07]))
        if D == D0:
            lags = [int(np.min(np.abs(years - y))) for _, y in dl]
            per_draw = dict(p12=p12, lag=np.array(lags))
    return rec, per_draw


# ------------------------------------------------------------------ aggregation and bootstrap
def cl_errors(T, col, keys):
    exc = T.T_time > .10
    fa = (1 - T.loc[exc, col]).groupby(T.loc[exc, 'cluster']).mean().reindex(keys).to_numpy(dtype=float)
    fi = T.loc[~exc, col].groupby(T.loc[~exc, 'cluster']).mean().reindex(keys).to_numpy(dtype=float)
    return fa, fi


def point(T, col, keys):
    fa, fi = cl_errors(T, col, keys)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        FA, FI = np.nanmean(fa), np.nanmean(fi)
    return dict(FA=float(FA), FI=float(FI), BER=float((FA + FI) / 2))


def ber_class(d, lo, hi):
    """Frozen plan s7 for dBER (no flip / equivalence arms)."""
    if not (np.isfinite(d) and np.isfinite(lo)):
        return 'UNDEFINED'
    if abs(d) >= .05 and (lo > 0 or hi < 0):
        return 'MATERIAL ' + ('FALL' if d < 0 else 'RISE')
    if lo <= 0 <= hi and abs(d) < .025:
        return 'NULL'
    return 'INCONCLUSIVE'


def err_class(d, lo, hi):
    """Spec s2 per-error thresholds."""
    if not (np.isfinite(d) and np.isfinite(lo)):
        return 'UNDEFINED'
    if d <= -.05 and hi < 0:
        return 'MATERIAL FALL'
    if d >= .05 and lo > 0:
        return 'MATERIAL RISE'
    if lo <= 0 <= hi and abs(d) < .025:
        return 'NULL'
    return 'INCONCLUSIVE'


def contrast(T, a, b, keys, idx, label):
    fa_a, fi_a = cl_errors(T, a, keys); fa_b, fi_b = cl_errors(T, b, keys)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        FA_a, FI_a, FA_b, FI_b = (np.nanmean(v) for v in (fa_a, fi_a, fa_b, fi_b))
        rFA = np.nanmean(fa_a[idx], 1) - np.nanmean(fa_b[idx], 1); rFI = np.nanmean(fi_a[idx], 1) - np.nanmean(fi_b[idx], 1)
    rB = (rFA + rFI) / 2
    out = dict(contrast=label, a=a, b=b, sites=int(T.site.nunique()), clusters=int(T.cluster.nunique()))
    for name, d, rep, fn in (('dBER', (FA_a + FI_a) / 2 - (FA_b + FI_b) / 2, rB, ber_class), ('dFA', FA_a - FA_b, rFA, err_class),
                             ('dFI', FI_a - FI_b, rFI, err_class)):
        r = rep[np.isfinite(rep)]
        lo, hi = (np.quantile(r, [.025, .975]).tolist() if len(r) else [np.nan, np.nan])
        out.update({name: float(d), f'{name}_lo': lo, f'{name}_hi': hi, f'{name}_class': fn(d, lo, hi),
                    f'{name}_undefined_draws': int(len(rep) - len(r))})
    return out


def evaluable(T):
    exc = T.T_time > .10
    ev = dict(exceeding_sites=int(exc.sum()), exceeding_clusters=int(T[exc].cluster.nunique()),
              non_exceeding_sites=int((~exc).sum()), non_exceeding_clusters=int(T[~exc].cluster.nunique()))
    ev['evaluable'] = (ev['exceeding_sites'] >= 10 and ev['exceeding_clusters'] >= 5 and ev['non_exceeding_sites'] >= 10
                       and ev['non_exceeding_clusters'] >= 5)
    return ev


def frontier(T, keys, site_col):
    pts = {d: point(T, d, keys) for d in DESIGNS}
    dom = lambda p, q: q['FA'] <= p['FA'] and q['FI'] <= p['FI'] and (q['FA'] < p['FA'] or q['FI'] < p['FI'])
    front = [d for d in DESIGNS if not any(dom(pts[d], pts[e]) for e in DESIGNS if e != d)]
    s = point(T, site_col, keys)
    dominated_by = [d for d in DESIGNS if dom(s, pts[d])]
    nearest = min(front, key=lambda d: (abs(pts[d]['FI'] - s['FI']), DESIGNS.index(d)))
    return pts, front, dominated_by, nearest


def stability_reading(improved, drift, udrift):
    if .025 < drift < .05:
        return 'partly stable (no causal reading)'
    if not improved:
        if drift <= .025 and drift < udrift:
            return 'the calibration held and made readings representative; the failure is the count requirement at about 13 samples'
        if drift >= .05:
            return 'the hour-to-day relation changed between periods'
        return 'the translation did not make readings more representative than the untranslated criterion'
    return 'it works because the relation is stable' if drift <= .025 else 'reported as found'


def diagnostic_reading(short_works, whole_works):
    if not short_works and whole_works:
        return 'short deployments carry too little information'
    if not short_works and not whole_works:
        return 'the hour-to-day relation was not stable between periods'
    if short_works and whole_works:
        return 'a short deployment suffices'
    return 'reported as found, no interpretation (short works, whole fails)'


def analyse(T, PD, frame):
    """T: one row per site (cluster, site, T_time, design columns, site12_D, ...); PD: per-draw arrays (D = 14) per site."""
    res = dict(frame=frame)
    low = T.n4_mean < 10                                                    # amendment 6: minimum sample size
    res['excluded_n4_below_10'] = dict(sites=int(low.sum()), exceeding=int((low & (T.T_time > .10)).sum()),
                                         non_exceeding=int((low & (T.T_time <= .10)).sum()))
    T = T[~low]
    S = T[T[f'has_{D0}']].copy(); keys = sorted(S.cluster.unique())
    res['sites_total'] = int(T.site.nunique()); res['no_deployment_by_D'] = {str(D): int((~T[f'has_{D}']).sum()) for D in list(DS) + ['whole']}
    res['sites_by_D'] = {str(D): int(T[f'has_{D}'].sum()) for D in list(DS) + ['whole']}       # QA5: lengths use different site sets
    res['evaluability'] = ev = evaluable(S)
    if not ev['evaluable']:
        res['verdict'] = 'NOT EVALUABLE'; return res, []
    idx = np.random.default_rng(SEED).integers(0, len(keys), size=(B, len(keys)))
    C = []
    prim = contrast(S, f'site12_{D0}', BASE, keys, idx, 'primary: 12 + site-TR90 (D = 14) vs 12 + BINOM90'); C.append(prim)
    ka = contrast(S, f'site12_{D0}', REF, keys, idx, 'key (a): 12 + site-TR90 (D = 14) vs 12 + RAW'); C.append(ka)
    pts, front, dom_by, nearest = frontier(S, keys, f'site12_{D0}')
    kb = contrast(S, f'site12_{D0}', nearest, keys, idx, f'key (b): vs nearest-FI frontier design {nearest}'); C.append(kb)
    beyond = (not dom_by) and ((kb['dFA_class'] == 'MATERIAL FALL' and kb['dFI_hi'] < .025) or
                               (kb['dFI_class'] == 'MATERIAL FALL' and kb['dFA_hi'] < .025))
    whole = contrast(S[S.has_whole], 'site12_whole', BASE, keys, idx, 'diagnostic: 12 + site-TR90 (whole calibration period) vs 12 + BINOM90')
    C.append(whole)
    C.append(contrast(S, f'site07_{D0}', '07+BINOM90', keys, idx, 'secondary: 07 + site-TR90 (D = 14) vs 07 + BINOM90'))
    C.append(contrast(S, f'site12_{D0}', '12+TR90', keys, idx, 'secondary: 12 + site-TR90 (D = 14) vs 12 + network TR90'))
    C.append(contrast(S, f'site07_{D0}', '07+TR90', keys, idx, 'secondary: 07 + site-TR90 (D = 14) vs 07 + network TR90'))
    for D in DS:
        if D == D0:
            continue
        SD = T[T[f'has_{D}']]; kD = sorted(SD.cluster.unique())
        iD = np.random.default_rng(SEED).integers(0, len(kD), size=(B, len(kD)))
        C.append(contrast(SD, f'site12_{D}', BASE, kD, iD, f'secondary: length D = {D} (own site set), 12 + site-TR90 vs 12 + BINOM90'))
    # persistence (descriptive)
    for grp, (lo_, hi_) in (('1-2', (1, 2)), ('3-4', (3, 4))):
        rows = []
        for st, pdw in PD.items():
            m = (pdw['lag'] >= lo_) & (pdw['lag'] <= hi_)
            if st in set(S.site) and m.any():
                rows.append(dict(site=st, p=float(pdw['p12'][m].mean())))
        if rows:
            Sg = S.merge(pd.DataFrame(rows), on='site').rename(columns={'p': f'site12_lag{grp}'})
            kg = sorted(Sg.cluster.unique()); ig = np.random.default_rng(SEED).integers(0, len(kg), size=(B, len(kg)))
            C.append(contrast(Sg, f'site12_lag{grp}', BASE, kg, ig, f'persistence (descriptive): lag {grp} years'))
        else:
            C.append(dict(contrast=f'persistence (descriptive): lag {grp} years', sites=0))
    primary_neg = prim['dBER_class'] == 'MATERIAL FALL'
    whole_neg = whole['dBER_class'] == 'MATERIAL FALL'
    both = ka['dFA_class'] == 'MATERIAL FALL' and ka['dFI_class'] == 'MATERIAL FALL'
    if primary_neg and both:
        v = 'A1a'
    elif primary_neg and beyond:
        v = 'A1b'
    elif primary_neg:
        v = 'A2 (beat 12 + RAW, same frontier)' if ka['dBER_class'] == 'MATERIAL FALL' else 'A2 (did not improve on 12 + RAW)'
    else:
        v = 'A3'
    one_wo_other = ((ka['dFA_class'] == 'MATERIAL FALL' and ka['dFI_hi'] < .025) or (ka['dFI_class'] == 'MATERIAL FALL' and ka['dFA_hi'] < .025))
    drift14 = float(S[f'drift12_{D0}'].median()); driftW = float(S.loc[S.has_whole, 'drift12_whole'].median())
    udrift = float(S.udrift12.median())
    res.update(verdict=v, primary=prim, key_a=dict(reduced_both=both, reduced_one_without_raising_other=one_wo_other, **ka),
               key_b=dict(beyond_frontier=beyond, frontier=front, dominated_by=dom_by, nearest_FI_frontier_design=nearest,
                          points={k: v_ for k, v_ in pts.items()}, site_point=point(S, f'site12_{D0}', keys), **kb),
               diagnostic=dict(short_works=primary_neg, whole_works=whole_neg, reading=diagnostic_reading(primary_neg, whole_neg), **whole),
               stability=dict(median_drift_12_D14=drift14, median_drift_12_whole=driftW, median_untranslated_drift_12=udrift,
                              median_drift_07_D14=float(S[f'drift07_{D0}'].median()), median_untranslated_drift_07=float(S.udrift07.median()),
                              held=('held' if drift14 <= .025 else 'drifted' if drift14 >= .05 else 'partly held'),
                              reading=stability_reading(primary_neg, drift14, udrift)),
               fallback_share={str(D): float(T.loc[T[f'has_{D}'], f'fallback_{D}'].mean()) for D in list(DS) + ['whole']},
               L_spread={f'L{h}_{D}': (dict(zip(('p25', 'median', 'p75'), np.nanquantile(T.loc[T[f'has_{D}'], f'L{h}_{D}'], [.25, .5, .75]).tolist()))
                                       if T[f'has_{D}'].any() else None)
                         for h in ('07', '12') for D in list(DS) + ['whole']})
    return res, C


# ------------------------------------------------------------------ frames
def network_L(cal_tables, keys):
    """Leave-one-cluster-out network L_h by the design-search estimator; cal_tables: cluster -> dict(A, S07, S12)."""
    out = {}
    for k in keys:
        idx = F.estimate_L(cal_tables, {c: 1 for c in cal_tables if c != k})
        out[k] = {7: float(F.GRID[idx[0]]), 12: float(F.GRID[idx[1]])}
    return out


def cal_shares(Vc, cal):
    """Per cluster: A = mean over sites of the all-day share below L; S07, S12 = mean over sites of hour-share curves on the grid."""
    rows = []
    for (cl, st), g in cal.groupby(['cluster', 'site']):
        v = Vc[g.index.to_numpy()]; fin = np.isfinite(v)
        rows.append(dict(cluster=cl, a=((v < L) & fin).sum() / fin.sum(), s07=(v[:, 28][:, None] < F.GRID[None, :]).mean(0),
                         s12=(v[:, 48][:, None] < F.GRID[None, :]).mean(0)))
    D = pd.DataFrame(rows)
    return {cl: dict(A=g.a.mean(), S07=np.mean(np.vstack(g.s07), 0), S12=np.mean(np.vstack(g.s12), 0)) for cl, g in D.groupby('cluster')}


def run_frame(V, wgrab, Vc, cal, Lnet, frame):
    """wgrab: grab-window rows (index into V) with cluster, site, day; cal: calibration rows (index into Vc) with cluster, site, day."""
    rng = np.random.default_rng(SEED); recs, PD = [], {}
    sites = sorted(set(wgrab.site) & set(cal.site))
    for st in sites:
        g = wgrab[wgrab.site == st]; c = cal[cal.site == st]; cl = g.cluster.iloc[0]
        deps = {D: deploy(c, D, rng) for D in DS}; deps['whole'] = deploy(c, 'whole', rng)
        rec, pdw = site_record(V, g, Lnet[cl], deps, Vc)
        recs.append(dict(cluster=cl, site=st, **rec))
        if pdw:
            PD[st] = pdw
    T = pd.DataFrame(recs)
    res, C = analyse(T, PD, frame)
    res['sites_in_grab_frame'] = int(wgrab.site.nunique()); res['sites_with_calibration_days'] = len(sites)
    return T, res, C


def frame_primary():
    from heldout_run import build, site_windows
    V, meta = load('swmp'); _, full = supports(V)
    w = windows(meta, full, range(2021, 2025)).rename(columns={'network': 'cluster', 'station': 'site'})
    Sset = pd.read_csv(W / 'heldout/heldout_station_set.csv'); Vh, Mh = build(); _, _, off = site_windows(Vh, Mh, Sset)
    _, fh = supports(Vh)
    cal = Mh.loc[fh].copy(); cal = cal[cal.day.dt.year.between(2017, 2020)]
    cal = cal[[(s, y) not in off for s, y in zip(cal.station, cal.day.dt.year)]].rename(columns={'network': 'cluster', 'station': 'site'})
    folds = pd.read_csv(W / 'r2F/F_folds.csv').set_index('reserve')
    Lnet = {k: {7: float(r.L07), 12: float(r.L12)} for k, r in folds.iterrows()}
    return V, w, Vh, cal, Lnet


def frame_reverse():
    from heldout_run import build, site_windows
    Sset = pd.read_csv(W / 'heldout/heldout_station_set.csv'); Vh, Mh = build(); wh, _, _ = site_windows(Vh, Mh, Sset)
    wg = wh[wh.window == '2017-2020'].rename(columns={'network': 'cluster', 'station': 'site'})
    Vc, meta = load('swmp'); _, full = supports(Vc)
    cal = meta.loc[full].copy(); cal = cal[cal.day.dt.year.between(2021, 2024)].rename(columns={'network': 'cluster', 'station': 'site'})
    cal = cal[cal.site.isin(set(wg.site))]
    Lnet = network_L(cal_shares(Vc, cal), sorted(wg.cluster.unique()))
    return Vh, wg, Vc, cal, Lnet


def frame_rivers():
    import rivers_run as RR
    S = pd.read_csv(W / 'rivers/river_sites.csv'); man = pd.read_csv(W / 'rivers/river_manifest.csv')
    V, M, _ = RR.build(S, man); _, full = supports(V)
    m = M.loc[full].copy(); m['year'] = m.day.dt.year
    grab_parts, cal_parts = [], []
    for (state, site), g in m.groupby(['network', 'station']):
        per = g.groupby('year').size(); elig = per[per >= 45].index
        if len(elig) == 0:
            continue
        y0 = int(min(elig)); sel = M.station.eq(site).to_numpy()
        later = windows(M[sel], full[sel], range(y0 + 1, 2025))
        if later.empty:
            continue
        cal_parts.append(g[g.year == y0]); grab_parts.append(later)
    ren = {'network': 'cluster', 'station': 'site'}
    cal = pd.concat(cal_parts).rename(columns=ren); wg = pd.concat(grab_parts).rename(columns=ren)
    Lnet = network_L(cal_shares(V, cal), sorted(wg.cluster.unique()))
    return V, wg, V, cal, Lnet


if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else ''
    if which not in ('primary', 'reverse', 'rivers'):
        sys.exit(__doc__)
    check_freeze(); OUT.mkdir(exist_ok=True)
    V, wg, Vc, cal, Lnet = {'primary': frame_primary, 'reverse': frame_reverse, 'rivers': frame_rivers}[which]()
    T, res, C = run_frame(V, wg, Vc, cal, Lnet, which)
    res['network_L'] = {k: v for k, v in Lnet.items() if k in set(T.cluster)}
    T.to_csv(OUT / f'K_sites_{which}.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
    pd.DataFrame(C).to_csv(OUT / f'K_contrasts_{which}.csv', index=False)
    json.dump(res, open(OUT / f'K_result_{which}.json', 'w'), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    print(json.dumps({k: res[k] for k in ('frame', 'sites_total', 'evaluability', 'verdict') if k in res}, indent=1, default=str))
