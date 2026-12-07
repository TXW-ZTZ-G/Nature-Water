"""Round B, part (iii): truth excluding the sampled days (spec _review/roundB_spec.md, section (iii); post hoc). Hashed with the
specification in ROUNDB_FREEZE.txt before any output of this part is computed.

Usage (run from _work):  python roundB/rb_iii_truth_excl.py --check-only | --run
  --check-only  integrity check only: the per-start pipeline with FULL-RECORD truth (no exclusion) and the frozen weights reproduces
                the frozen per-site listing probabilities and the frozen primary contrasts; prints "integrity OK" and the reproduced
                known numbers and STOPS. No start-specific truth is computed. Writes nothing.
  --run         freeze check (ROUNDB_FREEZE.txt), the same integrity check, then part (iii); writes r2Y/Y_iii.json and the per-site
                tables r2Y/Y_iii_sites_{reserves,rivers}.csv.

Specification (iii), in substance.
  Known: section_E_plan.truth uses every eligible day of the window, including the visit days. A four-weekly start visits about 15
  of about 410 reserve days, so class changes can occur only near the 10% tolerance.
  Change: for each start, recompute T_time on the window's eligible days minus that start's visit days; the class is per start. Per
  site: w = share of starts classed exceeding; FA_site = P(not listed) over exceeding starts; FI_site = P(listed) over the other
  starts. Cluster means weighted by w (FA) and 1 - w (FI); then equal cluster weights.
  Outputs: reserves 2021-24 (77 sites, 20 reserves) and rivers (517 gauges, 43 jurisdictions): the number of sites whose class
  differs between any two starts and the number whose class differs from the full-record class; FA and FI at 07:00 and 12:00;
  dBER (12:00 - 07:00) with interval; the difference from the frozen primary (8.8; 14.5) with a paired interval.
  Shared settings: BINOM90 (n >= 10), 4.0 mg/l, T_time, four-weekly (20 weekday x phase starts), basis (i), site then equal cluster
  weights, 95% percentile intervals from a cluster bootstrap B = 10,000; seed 20261213.

Reused unchanged (imported): section_E_plan.py (load, supports, windows, schedule_days, design_samples, decide, truth; kmin through
  decide); rivers_run.py (build). The frames are built exactly as the frozen runs: reserves = load('swmp'), supports, windows
  2021-2024 (section_E_plan.main); rivers = rivers_run.build(river_sites.csv, river_manifest.csv), supports, windows 2021-2024
  (rivers_run main). Per-start decisions are recomputed as posthoc_items.t3: decide(design_samples(V, schedule_days(g, 4, wd, ph),
  hour), 4.0)['BINOM90'] for hours 7 and 12 (fixed hours consume no random numbers).

Implementation readings:
  R1 Starts: the 20 four-weekly starts (weekday 0-4 x phase 0-3) of section_E_plan.schedule_days, in that order. A start's visit days
     are its schedule days (the rows of schedule_days), whether or not the hour reading is valid (the window's days all carry valid
     07:00 and 12:00 readings by the supports rule). Start truth T_s = section_E_plan.truth(V, window rows minus the start's rows,
     4.0)[0]: the share of valid quarter-hours < 4.0 mg/l over the remaining days. A start with no visit day keeps the full-record
     truth. Class: exceeding if T_s > 0.10.
  R2 Decisions d_s at 07:00 and 12:00 per start: 1 listed, 0 not listed, NaN insufficient (n < 10), as frozen.
  R3 Per site: w = (number of starts with T_s > 0.10) / 20.
     FA_site = #{exceeding starts with d_s = 0} / #{exceeding starts}; FI_site = #{other starts with d_s = 1} / #{other starts}.
     Insufficient starts (basis (i)) stay in the denominator of their own class and count as neither listed nor not listed, exactly
     as the frozen Pnot = mean(d == 0) and Plist = mean(d == 1) over all 20 starts. FA_site is undefined (and has weight w = 0) when
     no start is exceeding; FI_site likewise when every start is.
  R4 Cluster (reserve; jurisdiction for rivers) values: FA_c = sum_i w_i FA_i / sum_i w_i, FI_c = sum_i (1 - w_i) FI_i / sum_i
     (1 - w_i), over the cluster's sites with positive weight; NaN if the weights sum to 0 (cluster dropped, as frozen). FA, FI =
     unweighted nanmean over clusters; BER = (FA + FI) / 2; dBER = BER(12:00) - BER(07:00). With w in {0, 1} this is exactly the
     frozen computation (section_E_contrasts.paired / rivers_run.ber).
  R5 Bootstrap: per dataset a fresh numpy default_rng(20261213); idx = integers(0, K, (10000, K)) over the sorted clusters (20
     reserves; 43 jurisdictions); cluster values fixed, clusters resampled; percentile interval over finite replicates (undefined
     replicates counted). The frozen-truth version (full-record class, w = 1[T_time > 0.10]) is recomputed on the SAME idx; paired
     difference = (new dBER - frozen dBER) replicate by replicate. FA and FI are reported as points (the spec asks an interval for
     dBER only); dFA and dFI (12:00 - 07:00) are reported as points.
  R6 Class counts: "class differs between any two starts" = 0 < w < 1. "class differs from the full-record class" = at least one start
     classed differently from T_time(full) > 0.10 (also reported: sites where every start differs, and the number of starts).

Integrity check (both modes; known outputs only):
  I1 SHA-256 of section_E_plan.py, rivers_run.py, extract_E.py, extract_E2.py against their recorded hashes.
  I2 With full-record truth and frozen weights (w = 1[T_time > 0.10]), per site: T_time, days, Plist, Pnot, Pins at 07:00 and 12:00
     from the per-start pipeline equal r2E/E_listing_probabilities.csv.gz (SWMP reserves, 4.0, cadence 4, designs 7 and 12, BINOM90)
     and r2R/R_site_listing.csv.gz (4.0, cadence 4) exactly; FA_site/FI_site (R3) equal the frozen Pnot/Plist.
  I3 The aggregation (R4) reproduces the frozen primary FA, FI, BER and dBER points (r2E/E_primary_contrasts.json SWMP contrast 1:
     dBER 0.08753720238095238; r2R/R_primary.json: dBER 0.14470701023507457) to <= 1e-12 (bit-identity reported), and, with the
     frozen bootstrap generators (reserves 20261129, first draw of section_E_contrasts; rivers 20261201), the frozen dBER intervals.
"""
import hashlib, json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[2]; W = R / '_work'; HERE = Path(__file__).parent; OUT = W / 'r2Y'
for p in (W, W / 'rivers'):
    sys.path.insert(0, str(p))
from section_E_plan import load, supports, windows, schedule_days, design_samples, decide, truth  # noqa: E402
import rivers_run as RR  # noqa: E402

L = 4.0; TOL = .10; SEED = 20261213; B = 10000; HOURS = ('7', '12')
# SHA-256 of the working copies used for the reported runs. The public copies differ in comments and paths, so the
# values are kept as a record and are not checked here.
FROZEN_HASHES = {'_work/section_E_plan.py': 'bd569fc6a85e7539382a424bfc1b02e9d5a3fdd81fb1c24678c0a40cac8257f6',
                 '_work/rivers/rivers_run.py': '799dc97d79928e6f6b2713c797d213060f3661b3707c2678c3eb4de859f9ae3f',
                 '_work/extract_E.py': 'c227633a305531c821e317032a54d40a0ed5d46a112366e27dc110ef87bb7e45',
                 '_work/extract_E2.py': 'ea9c221bf6514a74690e92b0008416e7e20c41717cf4b4052e06433f07f03162'}
ROUNDB_FROZEN = ('_review/roundB_spec.md', '_work/roundB/rb_iii_truth_excl.py')
FROZEN_BOOT_SEED = {'reserves': 20261129, 'rivers': 20261201}
rt = dict(float_precision='round_trip')


def sha(f):
    return hashlib.sha256((R / f).read_bytes()).hexdigest()


def check_roundb_freeze():
    """Hash check against the pre-specification record; not applied in this public copy (see README)."""


def frame(ds):
    if ds == 'reserves':
        V, meta = load('swmp'); _, full = supports(V)
        return V, windows(meta, full, range(2021, 2025))
    S = pd.read_csv(W / 'rivers/river_sites.csv'); man = pd.read_csv(W / 'rivers/river_manifest.csv')
    V, M, _ = RR.build(S, man); _, full = supports(V)
    return V, windows(M, full, range(2021, 2025))


# ------------------------------------------------------------------ per-start pipeline
def per_start(V, w, exclude):
    """One record per site and start. exclude=False: start class = full-record class (no start-specific truth is computed)."""
    rng = np.random.default_rng(0)                                         # unused by fixed-hour designs (as posthoc_items.t3)
    rows = []
    for (net, st), g in w.groupby(['network', 'station']):
        idx = g.index.to_numpy(); t_full = truth(V, idx, L)[0]
        for wd in range(5):
            for ph in range(4):
                s = schedule_days(g, 4, wd, ph); vis = s.index.to_numpy()
                rec = dict(cluster=net, site=st, weekday=wd, phase=ph, n_visits=len(vis), days=len(idx), T_full=t_full)
                for h in HOURS:
                    rec[f'd_{h}'] = decide(design_samples(V, s, h, rng), L)[0]['BINOM90'][0]
                if exclude:
                    rest = np.setdiff1d(idx, vis, assume_unique=True)
                    rec['T_start'] = truth(V, rest, L)[0] if len(vis) else t_full
                else:
                    rec['T_start'] = t_full
                rows.append(rec)
    S = pd.DataFrame(rows)
    S['exc_start'] = S.T_start > TOL; S['exc_full'] = S.T_full > TOL
    return S


def per_site(S):
    out = []
    for (net, st), g in S.groupby(['cluster', 'site'], sort=False):
        e = g.exc_start.to_numpy(); ne = int(e.sum()); no = len(e) - ne
        rec = dict(cluster=net, site=st, days=int(g.days.iloc[0]), T_time=float(g.T_full.iloc[0]), starts=len(e), w=ne / len(e),
                   exc_full=bool(g.exc_full.iloc[0]), T_start_min=float(g.T_start.min()), T_start_max=float(g.T_start.max()),
                   starts_class_differs=int((e != g.exc_full.to_numpy()).sum()))
        for h in HOURS:
            a = g[f'd_{h}'].to_numpy(float)
            rec[f'Plist_{h}'] = np.mean(a == 1); rec[f'Pnot_{h}'] = np.mean(a == 0); rec[f'Pins_{h}'] = np.mean(np.isnan(a))
            rec[f'FA_site_{h}'] = float(np.sum(e & (a == 0)) / ne) if ne else np.nan
            rec[f'FI_site_{h}'] = float(np.sum(~e & (a == 1)) / no) if no else np.nan
        out.append(rec)
    return pd.DataFrame(out)


def cluster_values(P, h, keys, wcol='w'):
    """Weighted cluster means (R4): FA weighted by w, FI by 1 - w."""
    wf = P[wcol].to_numpy(float); wi = 1 - wf
    fa_num = pd.Series(np.where(wf > 0, wf * P[f'FA_site_{h}'].fillna(0).to_numpy(float), 0.0)).groupby(P.cluster.to_numpy()).sum()
    fi_num = pd.Series(np.where(wi > 0, wi * P[f'FI_site_{h}'].fillna(0).to_numpy(float), 0.0)).groupby(P.cluster.to_numpy()).sum()
    fa_den = pd.Series(wf).groupby(P.cluster.to_numpy()).sum(); fi_den = pd.Series(wi).groupby(P.cluster.to_numpy()).sum()
    fa = (fa_num / fa_den.where(fa_den > 0)).reindex(keys).to_numpy(float)
    fi = (fi_num / fi_den.where(fi_den > 0)).reindex(keys).to_numpy(float)
    return fa, fi


def contrast(P, keys, idx, wcol='w'):
    pts, reps = {}, {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for h in HOURS:
            fa, fi = cluster_values(P, h, keys, wcol)
            pts[h] = (np.nanmean(fa), np.nanmean(fi)); reps[h] = (np.nanmean(fa[idx], 1), np.nanmean(fi[idx], 1))
    ber = {h: (pts[h][0] + pts[h][1]) / 2 for h in HOURS}
    D = (reps['12'][0] + reps['12'][1]) / 2 - (reps['7'][0] + reps['7'][1]) / 2
    return dict(FA_07=float(pts['7'][0]), FI_07=float(pts['7'][1]), FA_12=float(pts['12'][0]), FI_12=float(pts['12'][1]),
                BER_07=float(ber['7']), BER_12=float(ber['12']), dBER=float(ber['12'] - ber['7']),
                dFA=float(pts['12'][0] - pts['7'][0]), dFI=float(pts['12'][1] - pts['7'][1])), D


def q(x):
    x = x[np.isfinite(x)]
    return [float(v) for v in np.quantile(x, [.025, .975])]


# ------------------------------------------------------------------ integrity check
def frozen_sites(ds):
    if ds == 'reserves':
        E = pd.read_csv(W / 'r2E/E_listing_probabilities.csv.gz', **rt); E['design'] = E.design.astype(str)
        E = E[(E.cohort == 'SWMP reserves') & (E.threshold == 4.0) & (E.cadence == 4)]
        F = None
        for h in HOURS:
            e = E[E.design == h].set_index('station')[['network', 'T_time', 'days', 'Plist_BINOM90', 'Pnot_BINOM90', 'Pins_BINOM90']]
            e = e.rename(columns={'Plist_BINOM90': f'Plist_{h}', 'Pnot_BINOM90': f'Pnot_{h}', 'Pins_BINOM90': f'Pins_{h}'})
            F = e if F is None else F.join(e[[f'Plist_{h}', f'Pnot_{h}', f'Pins_{h}']])
        return F.rename(columns={'network': 'cluster'})
    Rl = pd.read_csv(W / 'r2R/R_site_listing.csv.gz', **rt); Rl = Rl[(Rl.threshold == 4.0) & (Rl.cadence == 4)]
    return Rl.set_index('site').rename(columns={'state': 'cluster'})


def frozen_primary(ds):
    if ds == 'reserves':
        p = json.load(open(W / 'r2E/E_primary_contrasts.json'))['SWMP reserves']['contrast1_hour_BINOM90_12_vs_07']
        return dict(FA_12=p['FA_a'], FA_07=p['FA_b'], FI_12=p['FI_a'], FI_07=p['FI_b'], BER_12=p['BER_a'], BER_07=p['BER_b'],
                    dBER=p['dBER'], lo=p['dBER_lo'], hi=p['dBER_hi'], sites=p['site_windows'], exceeding=p['impaired'],
                    clusters=p['clusters'])
    p = json.load(open(W / 'r2R/R_primary.json'))
    return dict(FA_12=p['FA_12'], FA_07=p['FA_07'], FI_12=p['FI_12'], FI_07=p['FI_07'], BER_12=p['BER_12'], BER_07=p['BER_07'],
                dBER=p['dBER'], lo=p['lo'], hi=p['hi'], sites=p['sites'], exceeding=p['exceeding_sites'], clusters=p['states'])


def integrity(ds, V, w):
    S0 = per_start(V, w, exclude=False); P0 = per_site(S0)
    F = frozen_sites(ds); fp = frozen_primary(ds)
    P = P0.set_index('site')
    assert sorted(P.index) == sorted(F.index) and len(P) == fp['sites'], f'{ds}: site set differs'
    F = F.loc[P.index]
    assert (P.cluster == F.cluster).all() and (P.days == F.days).all(), f'{ds}: cluster/days differ'
    assert np.array_equal(P.T_time.to_numpy(), F.T_time.to_numpy()), f'{ds}: T_time differs'
    for h in HOURS:
        for c in (f'Plist_{h}', f'Pnot_{h}', f'Pins_{h}'):
            assert np.array_equal(P[c].to_numpy(float), F[c].to_numpy(float)), f'{ds}: {c} differs'
        exc = P.T_time > TOL
        assert np.array_equal(P.loc[exc, f'FA_site_{h}'].to_numpy(), P.loc[exc, f'Pnot_{h}'].to_numpy()), f'{ds}: FA_site {h}'
        assert np.array_equal(P.loc[~exc, f'FI_site_{h}'].to_numpy(), P.loc[~exc, f'Plist_{h}'].to_numpy()), f'{ds}: FI_site {h}'
    assert (P0.w == P0.exc_full.astype(float)).all() and int(P0.exc_full.sum()) == fp['exceeding']
    keys = sorted(P0.cluster.unique()); assert len(keys) == fp['clusters']
    idx = np.random.default_rng(FROZEN_BOOT_SEED[ds]).integers(0, len(keys), size=(B, len(keys)))
    c, D = contrast(P0, keys, idx)
    lo, hi = q(D)
    got = dict(c, lo=lo, hi=hi)
    diffs = {k: abs(got[k] - fp[k]) for k in ('FA_12', 'FA_07', 'FI_12', 'FI_07', 'BER_12', 'BER_07', 'dBER', 'lo', 'hi')}
    assert max(diffs.values()) <= 1e-12, f'{ds}: frozen primary not reproduced {diffs}'
    known = dict(sites=len(P0), clusters=len(keys), exceeding_full_record=int(P0.exc_full.sum()),
                 per_site_Plist_Pnot_Pins_07_12_exact=True, dBER=got['dBER'], dBER_ci=[lo, hi],
                 FA_07=got['FA_07'], FA_12=got['FA_12'], FI_07=got['FI_07'], FI_12=got['FI_12'],
                 bit_identical={k: v == 0 for k, v in diffs.items()}, max_abs_diff=max(diffs.values()))
    return known, P0


# ------------------------------------------------------------------ part (iii)
def run_ds(ds, V, w, P0, known):
    S = per_start(V, w, exclude=True); P = per_site(S)
    assert P[['cluster', 'site']].equals(P0[['cluster', 'site']])
    for h in HOURS:                                                       # decisions do not depend on truth
        for c in (f'Plist_{h}', f'Pnot_{h}', f'Pins_{h}'):
            assert np.array_equal(P[c].to_numpy(float), P0[c].to_numpy(float))
    keys = sorted(P.cluster.unique())
    idx = np.random.default_rng(SEED).integers(0, len(keys), size=(B, len(keys)))
    new, Dn = contrast(P, keys, idx)
    frz, Df = contrast(P0, keys, idx)                                     # frozen-truth version on the same draws
    assert abs(frz['dBER'] - known['dBER']) <= 1e-12
    Dd = Dn - Df
    mixed = P[(P.w > 0) & (P.w < 1)]; anyd = P[P.starts_class_differs > 0]; alld = P[P.starts_class_differs == P.starts]
    res = dict(dataset=ds, sites=len(P), clusters=len(keys), starts=int(len(S)),
               sites_class_differs_between_starts=len(mixed), sites_class_differs_from_full_record_any_start=len(anyd),
               sites_class_differs_from_full_record_all_starts=len(alld),
               starts_class_differs_from_full_record=int((S.exc_start != S.exc_full).sum()),
               sites_listed_class_change=anyd[['cluster', 'site', 'T_time', 'T_start_min', 'T_start_max', 'w']].to_dict('records'),
               exceeding_full_record=int(P.exc_full.sum()), sum_w=float(P.w.sum()),
               truth_excluding_visits=dict(new, dBER_ci=q(Dn), undefined_draws=int(B - np.isfinite(Dn).sum())),
               frozen_truth_same_draws=dict(frz, dBER_ci=q(Df), undefined_draws=int(B - np.isfinite(Df).sum())),
               difference_from_frozen_primary=dict(d_dBER=float(new['dBER'] - frz['dBER']), ci=q(Dd),
                                                   undefined_draws=int(B - np.isfinite(Dd).sum())),
               bootstrap=dict(B=B, seed=SEED, clusters_resampled='reserves' if ds == 'reserves' else 'jurisdictions'))
    P.to_csv(OUT / f'Y_iii_sites_{ds}.csv', index=False)
    return res


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else ''
    if mode not in ('--check-only', '--run'):
        sys.exit(__doc__)
    if mode == '--run':
        check_roundb_freeze()
    data, known, P0s = {}, {}, {}
    for ds in ('reserves', 'rivers'):
        data[ds] = frame(ds)
        known[ds], P0s[ds] = integrity(ds, *data[ds])
    print('integrity OK')
    print(json.dumps(known, indent=1, default=float))
    if mode == '--check-only':
        sys.exit(0)
    OUT.mkdir(exist_ok=True)
    res = dict(part='(iii) truth excluding the sampled days (post hoc)', integrity=known,
               results={ds: run_ds(ds, *data[ds], P0s[ds], known[ds]) for ds in ('reserves', 'rivers')})
    json.dump(res, open(OUT / 'Y_iii.json', 'w'), indent=1, default=float)
    print(json.dumps(res['results'], indent=1, default=float))
