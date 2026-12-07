"""Descriptive (requested before the river run): share of eligible river sites whose four-weekly starts
average n < 10 in the 2021-2024 primary window (the same frame as rivers_run: build, supports, windows; mean over the 20 weekday x
phase starts, fixed-hour designs: n = schedule days). Overall and by truth class at 4.0 mg/l. Output: r2R/R_n4_share.json."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

W = Path(__file__).resolve().parents[2] / '_work'; sys.path.insert(0, str(W)); sys.path.insert(0, str(W / 'rivers'))
import rivers_run as RR  # noqa: E402
from section_E_plan import supports, windows, schedule_days  # noqa: E402

if __name__ == '__main__':
    S = pd.read_csv(W / 'rivers/river_sites.csv'); man = pd.read_csv(W / 'rivers/river_manifest.csv')
    V, M, _ = RR.build(S, man); _, full = supports(V); w = windows(M, full, range(2021, 2025))
    rows = []
    for (state, st), g in w.groupby(['network', 'station']):
        g = g.assign(year=g.day.dt.year)
        rows.append(dict(state=state, site=st, n4=float(np.mean([len(schedule_days(g, 4, wd, ph)) for wd in range(5) for ph in range(4)]))))
    N = pd.DataFrame(rows)
    T = pd.read_csv(W / 'r2R/R_site_listing.csv.gz'); T = T[(T.threshold == 4.0) & (T.cadence == 4)][['site', 'T_time']]
    N = N.merge(T, on='site', how='left'); exc = N.T_time > .10
    out = dict(sites=len(N), states=int(N.state.nunique()), share_n4_below_10=float((N.n4 < 10).mean()),
               sites_n4_below_10=int((N.n4 < 10).sum()), exceeding=dict(sites=int(exc.sum()), below_10=int((exc & (N.n4 < 10)).sum())),
               non_exceeding=dict(sites=int((~exc).sum()), below_10=int((~exc & (N.n4 < 10)).sum())),
               n4_quartiles=np.quantile(N.n4, [.25, .5, .75]).tolist())
    json.dump(out, open(W / 'r2R/R_n4_share.json', 'w'), indent=1)
    print(json.dumps(out))
