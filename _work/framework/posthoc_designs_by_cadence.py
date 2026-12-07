"""REPORTING (deviation #2 in _work/framework/DEVIATIONS_FRAMEWORK.md): the specification's s8 asks for the error frontier at each
cadence, and the Supplementary Table lists all twelve designs at each cadence and weight. run_framework.py saved the per-design test
FA and FI only for the primary cadence. This script recomputes them for every cadence with the frozen functions unchanged
(framework.cross_fit_vec at the point estimate, each test reserve at its own fold's translation; run_framework.test_designs), and
the frontier per cadence. Point estimates only: no new interval, test or selection rule. Loss at w is w*FA + (1-w)*FI.
Output: _work/r2F/F_designs_by_cadence.csv."""
import sys
from pathlib import Path
import numpy as np, pandas as pd

FW = Path(__file__).parent; sys.path.insert(0, str(FW))
import framework as F  # noqa: E402
import run_framework as RF  # noqa: E402

if __name__ == '__main__':
    RF.check_freeze()
    V, te, Vh, tr, universe = RF.frames()
    Ptr, PTtr, SHtr = F.precompute(Vh, tr); Pte, PTte, SHte = F.precompute(V, te)
    rows = []
    for truth_col in ('T_time', 'T_daymin'):
        for cad in F.CADENCES:
            Ttr = F.to_arrays(F.reserve_tables(Ptr, PTtr, SHtr, cad, truth_col), universe)
            Tte = F.to_arrays(F.reserve_tables(Pte, PTte, SHte, cad, truth_col), universe)
            one = np.ones(len(universe), int)
            for wt in (.5, .25, .75):
                pt = F.cross_fit_vec(Ttr, Tte, one, one, wt)
                td = RF.test_designs(Tte, pt['folds'], universe)
                sel = {v[0] for v in pt['folds'].values()}
                for d, (fa, fi) in td.items():
                    dom = [e for e, (fa2, fi2) in td.items() if e != d and fa2 <= fa and fi2 <= fi and (fa2 < fa or fi2 < fi)]
                    rows.append(dict(truth=truth_col, cadence=cad, w=wt, design='+'.join(d), FA=fa, FI=fi, loss=wt * fa + (1 - wt) * fi,
                                     selected_in_some_fold=d in sel, dominated_by=';'.join('+'.join(e) for e in dom)))
    pd.DataFrame(rows).to_csv(FW.parent / 'r2F/F_designs_by_cadence.csv', index=False)
    print('rows', len(rows))
