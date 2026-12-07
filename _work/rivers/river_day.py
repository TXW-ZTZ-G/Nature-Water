"""Paired river sensor-day for Fig. 1b: mechanical application of _review/river_day_rule.md (hash recorded in
RIVER_DAY_RULE_HASH.txt before any river oxygen value was read). Runs only after the frozen river primary (r2R/R_primary.json or
r2R/R_support_evaluability.json must exist). Candidate days are never printed or written: the output is the chosen day (site, date,
daily minimum, its 96 quarter-hour readings for the figure) and the count of qualifying days, or 'no qualifying day' (rule item 4).

Rule, as implemented:
1. Gauges: eligible river sites (frozen screens and windows, rivers_run.build + section_E_plan.windows 2021-2024) that truly exceed
   at 4.0 mg/l under T_time in that window (r2R/R_site_listing.csv.gz, threshold 4.0, cadence 4: T_time > 0.10).
2. Days: the site's window days (June-September, 2021-2024) with all 96 quarter-hour readings present (the build keeps only
   Approved, unqualified values, in local standard time), with V[07:00] < 4.0 and V[12:00] >= 4.0.
3. Choice: m = the median of those days' daily minima (even count: the lower of the two middle values); among days whose daily
   minimum equals m, the lowest USGS site number, then the earliest date.
Output: _work/r2R/R_river_day.json."""
import hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[2]; W = R / '_work'; HERE = Path(__file__).parent
sys.path.insert(0, str(W)); sys.path.insert(0, str(HERE))
RULE_SHA = '54d826e5bbd4e5bf53afbbe1b1969ca24599069c782bf7dc24d11bf56a315991'
L = 4.0; Q07, Q12 = 28, 48


def site_number(s):
    d = ''.join(ch for ch in str(s).split('-')[-1] if ch.isdigit())
    return int(d) if d else np.inf


def choose(V, w, exceeding):
    """V: (days, 96); w: window rows (index into V; columns station, day); exceeding: set of stations. Returns (record or None, n)."""
    g = w[w.station.isin(exceeding)]
    X = V[g.index.to_numpy()]
    ok = np.isfinite(X).all(1) & (X[:, Q07] < L) & (X[:, Q12] >= L)
    c = g.loc[ok].assign(dmin=X[ok].min(1), sitenum=[site_number(s) for s in g.loc[ok, 'station']])
    n = len(c)
    if n == 0:
        return None, 0
    m = np.sort(c.dmin.to_numpy())[(n - 1) // 2]                       # odd: middle; even: lower of the two middle values
    pick = c[c.dmin == m].sort_values(['sitenum', 'day']).iloc[0]
    return dict(station=str(pick.station), date=str(pd.Timestamp(pick.day).date()), daily_min=float(pick.dmin),
                readings_lst=[float(x) for x in V[pick.name]]), n


if __name__ == '__main__':
    if not (W / 'r2R/R_support_evaluability.json').exists():
        sys.exit('the frozen river primary has not run yet')
    import rivers_run as RR
    from section_E_plan import supports, windows
    S = pd.read_csv(HERE / 'river_sites.csv'); man = pd.read_csv(HERE / 'river_manifest.csv')
    V, M, _ = RR.build(S, man); _, full = supports(V); w = windows(M, full, range(2021, 2025))
    T = pd.read_csv(W / 'r2R/R_site_listing.csv.gz'); T = T[(T.threshold == 4.0) & (T.cadence == 4)]
    exceeding = set(T.loc[T.T_time > .10, 'site'])
    matched = int(w.loc[w.station.isin(exceeding), 'station'].nunique())
    if exceeding and w.station.isin(exceeding).sum() == 0:         # guard: a join failure must not read as rule item 4
        sys.exit(f'join failure: {len(exceeding)} exceeding gauges in R_site_listing, none matched in the window frame')
    rec, n = choose(V, w, exceeding)
    out = dict(rule_sha256=RULE_SHA, qualifying_days=n, exceeding_gauges=len(exceeding), exceeding_gauges_matched=matched,
               chosen=rec, note=None if rec else 'no qualifying river day: Fig. 1b shows the Delaware day alone (rule item 4)')
    json.dump(out, open(W / 'r2R/R_river_day.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != 'chosen'}), '| chosen:',
          {k: v for k, v in rec.items() if k != 'readings_lst'} if rec else None)
