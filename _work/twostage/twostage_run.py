"""Pre-specification D: two-stage assessment (_review/two_stage_spec.md; hashed with this file in TWOSTAGE_FREEZE.txt before any
outcome of this analysis was computed). DESCRIPTIVE: no class, no verdict.

Usage:  python twostage_run.py development | reverse | rivers
  development  A's primary frame: grabs and truth 2021-2024, deployments 2017-2020 (deploy_run.frame_primary).
  reverse      A's reverse frame: grabs and truth 2017-2020 held-out windows, deployments 2021-2024 (deploy_run.frame_reverse).
  rivers       A's river frame. HELD: the rivers are reserved for the Act-3 confirmation protocol; this
               stage refuses to run unless _work/twostage/RIVERS_RELEASED.txt exists.

Implementation (frames, schedules and deployments are imported unchanged from specification A, deploy_run.py):
- Site set: sorted(grab-frame sites & calibration sites), as A; no n-exclusion.
- Stage 1 per four-weekly weekday x phase start s (20 starts; schedule_days is calendar-based, so start s is the same calendar
  schedule at every site of a cluster), hour 12 (primary) or 07 (secondary): n = samples, k = samples below 4.0.
  Listed outright if n >= 10 and k >= kmin('BINOM90', n); attaining outright if n >= 10 and k = 0; otherwise undecided.
- Stage 2 per site and D in (3, 7, 14, 28): the site's 20 deployment draws exactly as A (deploy_run.deploy; generator seeded
  20261205; sites in sorted order; D in A's order; the whole-window arm is drawn too, so the draws are identical to A's). Draw j
  lists if its share of valid quarter-hours below 4.0 exceeds 0.10. Site stage-2 P(list) = mean over the 20 draws. A site with no
  admissible deployment for D: stage-2 P(list) = 0 (not listed) and counted.
- Two-stage site P(list) = mean over starts of [1 if listed outright; 0 if attaining outright; stage-2 P(list) if undecided].
- Single stage (comparator): mean over starts of [n >= 10 and k >= kmin] (basis iii; insufficient = not listed).
- Random placement (comparator): per cluster, start and D, m = number of the cluster's sites undecided at that start; in each
  of 20 draws, m sites drawn uniformly without replacement among the cluster's sites are decided by their stage-2 P(list)
  (replacing their single-stage decision); the others keep the single-stage decision; averaged over the 20 draws. Own generator
  seeded 20261208, clusters sorted, starts in order, D in order.
- Errors: site FA = 1 - P(list) if T_time > 0.10, FI = P(list) otherwise; mean over sites within cluster; equal cluster weights.
- Load: undecided share = mean over starts; site -> cluster -> mean, overall and by true class; sonde-days per site per schedule
  = undecided share x D.
- Stage-2 agreement: per site, mean over draws of [stage-2 decision = truth], weighted by the site's undecided starts (one
  deployment per undecided start), pooled within cluster, equal cluster weights; by D and by true class; sites without an
  admissible deployment are excluded from agreement (they have no deployment) and counted.
- Intervals: 95% percentile, cluster bootstrap B = 2,000, generator seeded 20261208 (separate from the placement generator).
- Floor: >= 10 truly exceeding and >= 10 non-exceeding sites, in >= 5 clusters each; otherwise counts only.
Outputs: _work/r2W/."""
import hashlib, json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[2]; W = R / '_work'; HERE = Path(__file__).parent
for p in (W, W / 'deploy', W / 'heldout', W / 'rivers', W / 'framework'):
    sys.path.insert(0, str(p))
import deploy_run as A  # noqa: E402
from section_E_plan import schedule_days, truth, kmin  # noqa: E402
OUT = W / 'r2W'
L = 4.0; DS = (3, 7, 14, 28); D0 = 14; NPLACE = 20; B = 2000; SEED = 20261208
FROZEN = ('_review/two_stage_spec.md', '_work/twostage/twostage_run.py')


def check_freeze():
    """Hash check against the pre-specification record; not applied in this public copy (see README)."""


# ------------------------------------------------------------------ per site
def stage1(V, g, hour):
    """Per start (20): (listed, attaining, undecided, single) as 0/1 arrays."""
    g = g.assign(year=g.day.dt.year)
    out = []
    for wd in range(5):
        for ph in range(4):
            x = V[schedule_days(g, 4, wd, ph).index.to_numpy(), hour * 4].astype(float)
            n = len(x); k = int((x < L).sum()); m = kmin('BINOM90', n) if n else None
            listed = m is not None and n >= 10 and k >= m
            attain = n >= 10 and k == 0
            out.append((float(listed), float(attain), float(not listed and not attain), float(listed)))
    return np.array(out)                                                   # (20, 4)


def stage2(Vc, dl):
    """Per draw: 1 if the deployment's share of valid quarter-hours below L exceeds 0.10."""
    if dl is None:
        return None
    dec = []
    for rows, _ in dl:
        v = Vc[rows]; fin = np.isfinite(v)
        dec.append(float(((v < L) & fin).sum() / fin.sum() > .10))
    return np.array(dec)


def site_table(V, wg, Vc, cal):
    rng = np.random.default_rng(A.SEED)                                    # A's deployment generator, A's order
    rows = []
    for st in sorted(set(wg.site) & set(cal.site)):
        g = wg[wg.site == st]; c = cal[cal.site == st]; cl = g.cluster.iloc[0]
        deps = {D: A.deploy(c, D, rng) for D in A.DS}; A.deploy(c, 'whole', rng)
        rec = dict(cluster=cl, site=st, T_time=truth(V, g.index.to_numpy(), L)[0])
        for hour in (12, 7):
            S1 = stage1(V, g, hour)
            rec[f's1_{hour}'] = S1
        for D in DS:
            s2 = stage2(Vc, deps[D])
            rec[f'has_{D}'] = s2 is not None
            rec[f'p2_{D}'] = 0.0 if s2 is None else float(s2.mean())
            exc = rec['T_time'] > .10
            rec[f'agree_{D}'] = np.nan if s2 is None else float(np.mean(s2 == float(exc)))
        rows.append(rec)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ site-by-start decisions
def decisions(T, hour, D, prng):
    """Returns per-site arrays over starts: two-stage, single, random-placement P(list) (site x start), undecided (site x start)."""
    S1 = np.stack(T[f's1_{hour}'].to_numpy())                              # (sites, 20, 4)
    listed, undec, single = S1[:, :, 0], S1[:, :, 2], S1[:, :, 3]
    p2 = T[f'p2_{D}'].to_numpy()[:, None]
    two = listed + undec * p2
    rand = np.zeros_like(single)
    cl = T.cluster.to_numpy()
    for c in sorted(set(cl)):
        ii = np.where(cl == c)[0]
        for s in range(single.shape[1]):
            m = int(undec[ii, s].sum()); acc = np.zeros(len(ii))
            for _ in range(NPLACE):
                chosen = np.zeros(len(ii), bool)
                if m:
                    chosen[prng.choice(len(ii), size=m, replace=False)] = True
                acc += np.where(chosen, p2[ii, 0], single[ii, s])
            rand[ii, s] = acc / NPLACE
    return two, single, rand, undec


def cluster_means(T, site_val, mask=None):
    keys = sorted(T.cluster.unique()); d = pd.DataFrame(dict(cluster=T.cluster, v=site_val))
    if mask is not None:
        d = d[mask]
    return d.groupby('cluster').v.mean().reindex(keys).to_numpy(dtype=float)


def errors_by_cluster(T, P):
    exc = (T.T_time > .10).to_numpy()
    return cluster_means(T, 1 - P, exc), cluster_means(T, P, ~exc)


def boot(vals, idx):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        point = float(np.nanmean(vals)); r = np.nanmean(vals[idx], 1); r = r[np.isfinite(r)]
    lo, hi = (np.quantile(r, [.025, .975]).tolist() if len(r) else [np.nan, np.nan])
    return dict(value=point, lo=lo, hi=hi, undefined_draws=int(len(idx) - len(r)))


def analyse(T, frame):
    exc = (T.T_time > .10).to_numpy()
    ev = dict(sites=len(T), clusters=int(T.cluster.nunique()), exceeding_sites=int(exc.sum()),
              exceeding_clusters=int(T[exc].cluster.nunique()), non_exceeding_sites=int((~exc).sum()),
              non_exceeding_clusters=int(T[~exc].cluster.nunique()),
              no_admissible_deployment={str(D): int((~T[f'has_{D}']).sum()) for D in DS})
    ev['above_floor'] = (ev['exceeding_sites'] >= 10 and ev['exceeding_clusters'] >= 5 and ev['non_exceeding_sites'] >= 10
                         and ev['non_exceeding_clusters'] >= 5)
    res = dict(frame=frame, counts=ev)
    if not ev['above_floor']:
        res['note'] = 'below the floor: counts only'; return res, []
    keys = sorted(T.cluster.unique())
    idx = np.random.default_rng(SEED).integers(0, len(keys), size=(B, len(keys)))
    prng = np.random.default_rng(SEED)
    rows = []
    for hour in (12, 7):
        for D in DS:
            two, single, rand, undec = decisions(T, hour, D, prng)
            P2, P1, PR, U = two.mean(1), single.mean(1), rand.mean(1), undec.mean(1)
            fa2, fi2 = errors_by_cluster(T, P2); fa1, fi1 = errors_by_cluster(T, P1); far, fir = errors_by_cluster(T, PR)
            rec = dict(frame=frame, hour=hour, D=D, sites=len(T), clusters=len(keys))
            for name, v in (('FA_two', fa2), ('FI_two', fi2), ('FA_single', fa1), ('FI_single', fi1), ('FA_random', far),
                            ('FI_random', fir), ('dFA_vs_single', fa2 - fa1), ('dFI_vs_single', fi2 - fi1),
                            ('dFA_vs_random', fa2 - far), ('dFI_vs_random', fi2 - fir),
                            ('undecided', cluster_means(T, U)), ('undecided_exceeding', cluster_means(T, U, exc)),
                            ('undecided_non_exceeding', cluster_means(T, U, ~exc)), ('sonde_days_per_site', cluster_means(T, U * D))):
                b = boot(v, idx)
                rec.update({name: b['value'], f'{name}_lo': b['lo'], f'{name}_hi': b['hi']})
            # stage-2 agreement, weighted by undecided starts (deployments), sites with a deployment only
            has = T[f'has_{D}'].to_numpy(); ag = T[f'agree_{D}'].to_numpy(); wts = undec.sum(1)
            for lab, m in (('all', has), ('exceeding', has & exc), ('non_exceeding', has & ~exc)):
                d = pd.DataFrame(dict(cluster=T.cluster, a=ag * wts, w=wts))[m & (wts > 0)].groupby('cluster').sum()
                v = (d.a / d.w).reindex(keys).to_numpy(dtype=float)
                b = boot(v, idx)
                rec.update({f'agreement_{lab}': b['value'], f'agreement_{lab}_lo': b['lo'], f'agreement_{lab}_hi': b['hi']})
            rec['deployments_per_site_mean'] = float(wts.mean())
            rows.append(rec)
    res['primary_D14_12'] = [r for r in rows if r['hour'] == 12 and r['D'] == D0][0]
    return res, rows


def frames(which):
    if which == 'rivers' and not (HERE / 'RIVERS_RELEASED.txt').exists():
        sys.exit('HELD: the river stage of specification D is reserved for the Act-3 confirmation protocol')
    return {'development': A.frame_primary, 'reverse': A.frame_reverse, 'rivers': A.frame_rivers}[which]()


if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else ''
    if which not in ('development', 'reverse', 'rivers'):
        sys.exit(__doc__)
    check_freeze(); OUT.mkdir(exist_ok=True)
    V, wg, Vc, cal, _ = frames(which)
    T = site_table(V, wg, Vc, cal)
    res, rows = analyse(T, which)
    T.drop(columns=['s1_12', 's1_7']).to_csv(OUT / f'W_sites_{which}.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
    pd.DataFrame(rows).to_csv(OUT / f'W_results_{which}.csv', index=False)
    json.dump(res, open(OUT / f'W_result_{which}.json', 'w'), indent=1, default=float)
    print(json.dumps(res['counts'], indent=1))
