"""POST HOC (deviation 1 of the design search): bootstrap intervals for the four
dominance pairs found on point estimates in the four-weekly error frontier (run_framework.py, F_primary.json 'frontier_dominated').
For each pair (dominated design D, dominating design E): paired differences FA(E) - FA(D) and FI(E) - FI(D) on the 2021-2024 test
reserves, each test reserve scored at its own fold's translation L_h (as in the primary), aggregated reserve-weighted.
Same reserve-cluster bootstrap as the primary (framework.bootstrap_vec): B = 10,000, seed 20261130, universe of 24 reserves, the
translation re-estimated in every fold of every replicate; replicates are dropped by the same rules (training evaluability;
undefined test aggregate). A dominance is "resolved" if both intervals exclude 0 on the dominating side (or one is resolved and the
other's point estimate is also in favour); otherwise it "holds on point estimates only".
Output: _work/r2F/F_dominance_posthoc.json. Imports framework.py and run_framework.py unchanged."""
import json, sys
from pathlib import Path
import numpy as np

FW = Path(__file__).parent; sys.path.insert(0, str(FW))
import framework as F  # noqa: E402
import run_framework as RF  # noqa: E402

PAIRS = [(('12', 'BINOM90'), ('07', 'TR90')), (('12', 'TR90'), ('alt', 'TR90')),
         (('07', 'BINOM80'), ('12', 'RAW')), (('07', 'BINOM90'), ('12', 'RAW'))]


def paired(Ttr, Tte, ctr, cte):
    rs = np.flatnonzero((cte > 0) & Tte['present'])
    vals = {p: ([], []) for p in PAIRS}; wts = []
    for r in rs:
        c = ctr.copy(); c[r] = 0
        if not F.evaluable_vec(Ttr, c):
            return None
        Lidx = F.estimate_L_vec(Ttr, c); FA, FI = F.design_matrix(Tte, Lidx)
        wts.append(cte[r])
        for D, E in PAIRS:
            jd, je = F.DESIGNS.index(D), F.DESIGNS.index(E)
            vals[(D, E)][0].append(FA[r, je] - FA[r, jd]); vals[(D, E)][1].append(FI[r, je] - FI[r, jd])
    w = np.array(wts, float); out = {}
    for p, (a, b) in vals.items():
        out[p] = (float(F._wmean(w, np.array(a))), float(F._wmean(w, np.array(b))))
    if not all(np.isfinite(v).all() for v in out.values()):
        return None
    return out


if __name__ == '__main__':
    RF.check_freeze()
    V, te, Vh, tr, universe = RF.frames()
    Ptr, PTtr, SHtr = F.precompute(Vh, tr, cadences=(4,)); Pte, PTte, SHte = F.precompute(V, te, cadences=(4,))
    Ttr = F.to_arrays(F.reserve_tables(Ptr, PTtr, SHtr, 4), universe); Tte = F.to_arrays(F.reserve_tables(Pte, PTte, SHte, 4), universe)
    one = np.ones(len(universe), int)
    pt = paired(Ttr, Tte, one, one)
    rng = np.random.default_rng(F.SEED); R = len(universe); boot = {p: ([], []) for p in PAIRS}; dropped = 0
    for _ in range(F.B):
        c = np.bincount(rng.integers(0, R, R), minlength=R)
        res = paired(Ttr, Tte, c, c)
        if res is None:
            dropped += 1; continue
        for p, (a, b) in res.items():
            boot[p][0].append(a); boot[p][1].append(b)
    out = {'dropped': dropped, 'B': F.B, 'pairs': []}
    for D, E in PAIRS:
        a, b = np.array(boot[(D, E)][0]), np.array(boot[(D, E)][1])
        rec = dict(dominated='+'.join(D), dominating='+'.join(E), dFA=pt[(D, E)][0], dFA_lo=float(np.quantile(a, .025)),
                   dFA_hi=float(np.quantile(a, .975)), dFI=pt[(D, E)][1], dFI_lo=float(np.quantile(b, .025)), dFI_hi=float(np.quantile(b, .975)))
        res_fa, res_fi = rec['dFA_hi'] < 0, rec['dFI_hi'] < 0
        rec['status'] = ('resolved on both errors' if res_fa and res_fi else
                         'resolved on one error; the other on point estimates only' if (res_fa or res_fi) else 'point estimates only')
        out['pairs'].append(rec)
    json.dump(out, open(FW.parent / 'r2F/F_dominance_posthoc.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))
