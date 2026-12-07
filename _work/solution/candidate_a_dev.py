"""Solution protocol (_review/solution_protocol.md, SHA 31c6c3b8...), candidate (a) = specification D: development comparison, sections 3-4.

Usage:  python candidate_a_dev.py development | reverse
  development  A's primary frame (2021-2024 grabs and truth; 2017-2020 deployments). Section 3 for every D; the setting is then chosen
               by the rule fixed beforehand and written to r2W/Wa_selection.json.
  reverse      A's reverse frame (2013-2020 held-out grabs and truth; 2021-2024 deployments). Section 3 for the chosen D (the check),
               with the other lengths reported descriptively.

Inputs, unchanged:
- (a)'s per-site P(list) at 12:00: twostage_run.site_table + twostage_run.decisions, replayed in the frozen order (hour 12 then
  07, D in (3, 7, 14, 28), placement generator seeded 20261208), so that the values equal r2W/W_results_* (asserted).
- Comparators: the twelve design-search designs per site, from specification A's site tables (r2K/K_sites_{primary,reverse}.csv.gz;
  basis iii; the three TR90 designs use A's network L_h). Common site set = D's frame = A's sites before its n4 exclusion (asserted).
Section 3: points are site -> cluster -> equal-cluster means of FA and FI. Frontier = designs not dominated on point (FA, FI).
(a) is "beyond the frontier" if no design dominates it AND, against the frontier design with the nearest FI (ties: lower FA),
one error has a material fall (delta <= -0.05 with upper limit < 0) while the other's upper limit < +0.025.
Intervals: cluster bootstrap, B = 10,000, generator seeded as fixed beforehand; the same replicates
for every D and design. Cost beside it: undecided share (sites deployed per schedule) and sonde-days per site per schedule.
Outputs: r2W/Wa_{frame}.csv, r2W/Wa_{frame}.json, r2W/Wa_selection.json."""
import hashlib, json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[2]; W = R / '_work'; HERE = Path(__file__).parent
sys.path.insert(0, str(W / 'twostage'))
import twostage_run as TS  # noqa: E402
OUT = W / 'r2W'; B = 10000
FROZEN = ('_review/solution_protocol.md', '_work/solution/candidate_a_dev.py', '_work/twostage/twostage_run.py')
KS = {'development': 'primary', 'reverse': 'reverse'}


def freeze():
    """Seed fixed in the pre-specification record (not shipped; see README)."""
    return 20261210


def cl(T, P):
    exc = (T.T_time > .10).to_numpy()
    return TS.errors_by_cluster(T, P)                                     # (fa per cluster, fi per cluster)


def nm(x):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return np.nanmean(x, -1)


def section3(T, Pa, K, idx):
    fa_a, fi_a = cl(T, Pa); pa = dict(FA=float(nm(fa_a)), FI=float(nm(fi_a)))
    des = {d: cl(T, K[d].to_numpy()) for d in K.columns}
    pts = {d: dict(FA=float(nm(v[0])), FI=float(nm(v[1]))) for d, v in des.items()}
    dom = lambda p, q: q['FA'] <= p['FA'] and q['FI'] <= p['FI'] and (q['FA'] < p['FA'] or q['FI'] < p['FI'])
    front = [d for d in pts if not any(dom(pts[d], pts[e]) for e in pts if e != d)]
    dominated_by = [d for d in pts if dom(pa, pts[d])]
    nearest = sorted(front, key=lambda d: (abs(pts[d]['FI'] - pa['FI']), pts[d]['FA']))[0]
    out = dict(a=pa, points=pts, frontier=front, dominated_by=dominated_by, nearest_FI_frontier_design=nearest)
    for e, (xa, xd) in (('FA', (fa_a, des[nearest][0])), ('FI', (fi_a, des[nearest][1]))):
        d = float(nm(xa) - nm(xd)); r = nm(xa[idx]) - nm(xd[idx]); r = r[np.isfinite(r)]
        lo, hi = np.quantile(r, [.025, .975]).tolist()
        out[f'd{e}'] = d; out[f'd{e}_lo'] = lo; out[f'd{e}_hi'] = hi; out[f'd{e}_undefined'] = int(B - len(r))
        out[f'd{e}_material_fall'] = bool(d <= -.05 and hi < 0)
    out['beyond_frontier'] = bool(not dominated_by and ((out['dFA_material_fall'] and out['dFI_hi'] < .025) or
                                                        (out['dFI_material_fall'] and out['dFA_hi'] < .025)))
    return out


if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else ''
    if which not in KS:
        sys.exit(__doc__)
    seed = freeze()
    V, wg, Vc, cal, _ = TS.frames(which)
    T = TS.site_table(V, wg, Vc, cal)
    K = pd.read_csv(W / f'r2K/K_sites_{KS[which]}.csv.gz').set_index('site').reindex(T.site)
    assert K.index.notna().all() and np.allclose(K.T_time.to_numpy(), T.T_time.to_numpy()), 'site set or truth mismatch with A'
    K = K[[c for c in K.columns if '+' in c]]
    # condition 1: same schedule starts, truth and basis (iii) -- D's stage-1 single-stage P(list) per site must equal A's
    # 12+BINOM90 and 07+BINOM90 per site (both = mean over the 20 weekday x phase starts of [n >= 10 and k >= kmin])
    match = {}
    for hour, d in ((12, '12+BINOM90'), (7, '07+BINOM90')):
        single = np.array([s[:, 3].mean() for s in T[f's1_{hour}']])
        ok = np.isclose(single, K[d].to_numpy(), rtol=0, atol=1e-12)
        match[d] = dict(sites=len(T), matching=int(ok.sum()))
        if not ok.all():
            sys.exit(f'accounting check failed for {d}: {int((~ok).sum())} sites differ -- stop and report')
    match['truth'] = dict(sites=len(T), matching=int(np.isclose(K.index.map(dict(zip(T.site, T.T_time))).to_numpy(dtype=float),
                                                                T.T_time.to_numpy()).sum()))
    print('ACCOUNTING CHECK', match, flush=True)
    prng = np.random.default_rng(TS.SEED); P = {}
    for hour in (12, 7):                                                   # frozen order of twostage_run.analyse
        for D in TS.DS:
            two, single, rand, undec = TS.decisions(T, hour, D, prng)
            P[(hour, D)] = (two.mean(1), rand.mean(1), undec.mean(1))
    ref = pd.read_csv(OUT / f'W_results_{which}.csv')
    for D in TS.DS:                                                        # reproduces the frozen D outputs exactly
        fa, fi = cl(T, P[(12, D)][0]); r = ref[(ref.hour == 12) & (ref.D == D)].iloc[0]
        assert np.isclose(nm(fa), r.FA_two) and np.isclose(nm(fi), r.FI_two), f'D = {D}: not reproduced'
        fr, ir = cl(T, P[(12, D)][1]); assert np.isclose(nm(fr), r.FA_random) and np.isclose(nm(ir), r.FI_random)
    keys = sorted(T.cluster.unique()); idx = np.random.default_rng(seed).integers(0, len(keys), size=(B, len(keys)))
    rows, full = [], {}
    for D in TS.DS:
        two, rand, und = P[(12, D)]
        s3 = section3(T, two, K, idx)
        fr, ir = cl(T, rand)
        cost = dict(undecided=float(nm(TS.cluster_means(T, und))), sonde_days_per_site=float(nm(TS.cluster_means(T, und * D))))
        full[D] = dict(section3=s3, random_placement=dict(FA=float(nm(fr)), FI=float(nm(ir))), cost=cost)
        rows.append(dict(frame=which, D=D, FA_a=s3['a']['FA'], FI_a=s3['a']['FI'], dominated_by=';'.join(s3['dominated_by']),
                         nearest=s3['nearest_FI_frontier_design'], **{k: s3[k] for k in ('dFA', 'dFA_lo', 'dFA_hi', 'dFI', 'dFI_lo',
                                                                                         'dFI_hi', 'dFA_material_fall', 'dFI_material_fall', 'beyond_frontier')},
                         FA_random=float(nm(fr)), FI_random=float(nm(ir)), **cost))
    res = dict(frame=which, sites=len(T), clusters=len(keys), B=B, seed=seed, accounting_check=match, settings_counted='4 of 12 (D = 3, 7, 14, 28 at 12:00); 07:00 not computed here, descriptive only, never selected', by_D={str(k): v for k, v in full.items()})
    if which == 'development':
        passing = [D for D in TS.DS if full[D]['section3']['beyond_frontier']]
        sel = dict(rule='shortest D for which section 3 holds on 2021-2024', passing_D=passing,
                   chosen_D=(min(passing) if passing else None),
                   note=None if passing else 'no D passes on 2021-2024: candidate (a) fails development')
        json.dump(sel, open(OUT / 'Wa_selection.json', 'w'), indent=1); res['selection'] = sel
    else:
        sel = json.load(open(OUT / 'Wa_selection.json')); res['selection'] = sel
        res['check'] = (None if sel['chosen_D'] is None else
                        dict(D=sel['chosen_D'], beyond_frontier=full[sel['chosen_D']]['section3']['beyond_frontier'],
                             passes_development=bool(full[sel['chosen_D']]['section3']['beyond_frontier'])))
    pd.DataFrame(rows).to_csv(OUT / f'Wa_{which}.csv', index=False)
    json.dump(res, open(OUT / f'Wa_{which}.json', 'w'), indent=1, default=float)
    print(pd.DataFrame(rows).to_string(index=False)); print(json.dumps(res.get('selection'))); print(json.dumps(res.get('check')))
