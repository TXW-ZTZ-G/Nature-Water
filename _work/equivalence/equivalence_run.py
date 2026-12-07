"""Pre-specification E (_review/equivalence_spec.md; hashed with this file in EQUIVALENCE_FREEZE.txt before any outcome):
does midday with many samples still miss more than early with few?

Usage:  python equivalence_run.py rivers | heldout | posthoc2124
Code path: the addendum's frozen random-date curves (amplification_run.py, 2ae2075c...), imported unchanged and called exactly as its
stages do (same frame builders, same generator seeded 20261203 as first consumer, same units):
  rivers       rivers_run.build + windows 2021-2024; curves_for(V, w, [network, station], rng)
  heldout      heldout_run frame; curves_for(Vh, wh, [network, station, window], rng)
  posthoc2124  the existing curves r2E/E_ncurves.csv.gz (as run_posthoc2124), P(list | n) at 07:00 and 12:00
The only addition: the 07:00 not-listed probability at truly exceeding units, FA07(n) = 1 - P07(n), is kept beside
FA12(n) = 1 - P12(n). Aggregation as the addendum: units -> site mean -> cluster mean; clusters equally weighted.
INTEGRITY: the aggregated FA12 curve must equal the frozen r2N/A_curves_{dataset}.csv quantity A_FA at every n (asserted; stop otherwise).
G = FA12(mean over n = 70-80) - FA07(mean over n = 10-20). n* = smallest n with FA12(n) <= FA07(10-20), else 'not reached by 80'.
Cluster bootstrap B = 10,000, seed 20261213 (clusters with truly exceeding units resampled; curves recomputed from the cluster curves
in each replicate); share of replicates where n* is not reached. Floor: >= 10 truly exceeding sites in >= 5 clusters.
Classes (spec s2; predicted sign positive). Outputs: _work/r2X/."""
import hashlib, json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[2]; W = R / '_work'; HERE = Path(__file__).parent
sys.path.insert(0, str(W / 'amplification'))
import amplification_run as AR  # noqa: E402
OUT = W / 'r2X'; B = 10000; SEED = 20261213
FROZEN = ('_review/equivalence_spec.md', '_work/equivalence/equivalence_run.py', '_work/amplification/amplification_run.py')
LABEL = {'rivers': 'rivers', 'heldout': '2013-2020 held-out', 'posthoc2124': '2021-2024 reserves'}
STATUS = {'rivers': 'pre-specified after related aggregates were known', 'heldout': 'pre-specified after related aggregates were known',
          'posthoc2124': 'post hoc'}


def check_freeze():
    """Hash check against the pre-specification record; not applied in this public copy (see README)."""


def units(which):
    if which == 'rivers':
        import rivers_run as RR
        S = pd.read_csv(W / 'rivers/river_sites.csv'); man = pd.read_csv(W / 'rivers/river_manifest.csv')
        Rl = pd.read_csv(W / 'r2R/R_site_listing.csv.gz'); Rl = Rl[(Rl.threshold == 4.0) & (Rl.cadence == 4)]
        V, M, _ = RR.build(S, man); _, full = AR.supports(V); w = AR.windows(M, full, range(2021, 2025))
        U = AR.curves_for(V, w, ['network', 'station'], np.random.default_rng(AR.SEED_A))
        chk = U.merge(Rl[['site', 'T_time']], left_on='station', right_on='site', suffixes=('', '_r'))
        assert len(chk) == len(U) and np.allclose(chk.T_time, chk.T_time_r)
        return U
    if which == 'heldout':
        Vh, wh, Hs = AR.frame_heldout()
        return AR.curves_for(Vh, wh, ['network', 'station', 'window'], np.random.default_rng(AR.SEED_A))
    _, _, err = AR.frame_2124()
    C = pd.read_csv(W / 'r2E/E_ncurves.csv.gz'); C = C[(C.cohort == 'SWMP reserves') & C.n.isin(AR.NS)]
    U = []
    for (net, st), g in C.groupby(['network', 'station']):
        g = g.set_index(['hour', 'n']).Plist_BINOM90
        U.append(dict(network=net, station=st, P07=g.loc[7].reindex(AR.NS).to_numpy(), P12=g.loc[12].reindex(AR.NS).to_numpy()))
    return pd.DataFrame(U).merge(err[['station', 'T_time']], on='station', how='inner')


def cluster_curves(U):
    """Exceeding units only: per cluster, curves of FA12 and FA07 (site mean, then cluster mean); keys = all clusters of U."""
    keys = sorted(U.network.unique()); E = U[U.T_time > .10]
    out = {}
    for q, col in (('FA12', 'P12'), ('FA07', 'P07')):
        site = E.groupby(['network', 'station'])[col].apply(lambda s: np.mean(1 - np.vstack(s.to_list()), 0))
        clus = site.groupby(level=0).apply(lambda s: np.mean(np.vstack(s.to_list()), 0))
        out[q] = np.vstack([clus[k] if k in clus.index else np.full(len(AR.NS), np.nan) for k in keys])
    return keys, out, E


def nstar(curve12, target):
    hit = np.where(curve12 <= target)[0]
    return int(AR.NS[hit[0]]) if len(hit) else None


def classify(g, lo, hi):
    if not np.isfinite(g):
        return 'UNDEFINED'
    if g >= .05 and lo > 0:
        return 'MATERIAL'
    if g > 0 and lo > 0:
        return 'SAME DIRECTION, BELOW MATERIALITY'
    if lo <= 0 <= hi and abs(g) < .025:
        return 'NULL'
    if g <= -.05 and hi < 0:
        return 'REVERSED'
    return 'INCONCLUSIVE'


if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else ''
    if which not in LABEL:
        sys.exit(__doc__)
    check_freeze(); OUT.mkdir(exist_ok=True)
    U = units(which)
    keys, Cc, E = cluster_curves(U)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        fa12 = np.nanmean(Cc['FA12'], 0); fa07 = np.nanmean(Cc['FA07'], 0)
    frozen = pd.read_csv(W / f'r2N/A_curves_{which}.csv'); frozen = frozen[frozen.quantity == 'A_FA'].set_index('n').value.reindex(AR.NS).to_numpy()
    ok = np.allclose(fa12, frozen, rtol=0, atol=1e-12)
    integrity = dict(n_values=len(AR.NS), max_abs_diff=float(np.nanmax(np.abs(fa12 - frozen))), reproduced=bool(ok))
    print('INTEGRITY (12:00 reproduction of frozen A_curves A_FA):', integrity, flush=True)
    if not ok:
        json.dump(dict(dataset=which, integrity=integrity), open(OUT / f'X_{which}.json', 'w'), indent=1)
        sys.exit('12:00 curve does not reproduce the frozen A_curves file -- stopped')
    n_sites, n_cl = int(E.station.nunique()), int(E.network.nunique())
    floor = n_sites >= 10 and n_cl >= 5
    res = dict(dataset=LABEL[which], status=STATUS[which], integrity=integrity, exceeding_sites=n_sites, clusters=n_cl,
               clusters_total=len(keys), floor=floor)
    target = float(np.nanmean(fa07[AR.LO])); x = float(np.nanmean(fa12[AR.HI]))
    res.update(FA12_n70_80=x, FA07_n10_20=target, n_star=nstar(fa12, target),
               curve_FA12=dict(zip(map(int, AR.NS), map(float, fa12))), curve_FA07=dict(zip(map(int, AR.NS), map(float, fa07))))
    if floor:
        g_c = Cc['FA12'][:, AR.HI].mean(1) - Cc['FA07'][:, AR.LO].mean(1)
        idx = np.random.default_rng(SEED).integers(0, len(keys), size=(B, len(keys)))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            G = float(np.nanmean(g_c)); r = np.nanmean(g_c[idx], 1)
            c12 = np.nanmean(Cc['FA12'][idx], 1)                                          # (B, len(NS))
            t07 = np.nanmean(Cc['FA07'][:, AR.LO].mean(1)[idx], 1)
        rr = r[np.isfinite(r)]; lo, hi = np.quantile(rr, [.025, .975]).tolist()
        reached = np.array([(c12[b] <= t07[b]).any() if np.isfinite(t07[b]) else False for b in range(B)])
        res.update(G=G, G_lo=lo, G_hi=hi, G_undefined=int(B - len(rr)), cls=classify(G, lo, hi),
                   n_star_not_reached_share=float(1 - reached.mean()))
    else:
        res.update(cls='NOT EVALUABLE')
    json.dump(res, open(OUT / f'X_{which}.json', 'w'), indent=1, default=float)
    print(json.dumps({k: v for k, v in res.items() if not k.startswith('curve')}, indent=1, default=float))
