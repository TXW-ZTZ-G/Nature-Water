"""Descriptive check (no outcome): at the 517 eligible gauges, (1) how many series carry a ThresholdBelow
suppression period (SuppressData true) overlapping June-September 2021-2024, and the highest such reference value per gauge; (2) whether
any approved, unqualified quarter-hour value served by the API lies below the gauge's suppression value in a period where it applies.
If (2) finds none, suppressed quarter-hours reach the replay as absent or qualified (both excluded by the frozen loader), so they count
as missing, not low. Uses the frozen loader rivers_run.load_site unchanged. Output: r2R/R_suppression_check.json (counts only)."""
import gzip, json, sys
from pathlib import Path
import numpy as np, pandas as pd

W = Path(__file__).resolve().parents[2] / '_work'; sys.path.insert(0, str(W)); sys.path.insert(0, str(W / 'rivers'))
import rivers_run as RR  # noqa: E402

S = pd.read_csv(W / 'rivers/river_sites.csv'); man = pd.read_csv(W / 'rivers/river_manifest.csv')
L = pd.read_csv(W / 'r2R/R_site_listing.csv.gz'); elig = set(L.site)
S = S[S.site.isin(elig)]
meta = json.loads(gzip.decompress((W / 'rivers/river_series_metadata.json.gz').read_bytes()))
props = {f['properties']['id']: f['properties'] for f in meta['features']}


def periods(series):
    out = []
    for t in (props.get(series, {}).get('thresholds') or []):
        if t.get('Type') != 'ThresholdBelow':
            continue
        for per in t.get('Periods') or []:
            if per.get('SuppressData'):
                b = pd.to_datetime(per.get('StartTime'), utc=True, errors='coerce'); e = pd.to_datetime(per.get('EndTime'), utc=True, errors='coerce')
                out.append((b if pd.notna(b) else pd.Timestamp('1900-01-01', tz='UTC'), e if pd.notna(e) else pd.Timestamp('2100-01-01', tz='UTC'),
                            float(per.get('ReferenceValue', np.nan))))
    return out


def in_window(b, e):
    return any(b <= pd.Timestamp(f'{y}-09-30 23:59', tz='UTC') and e >= pd.Timestamp(f'{y}-06-01', tz='UTC') for y in range(2021, 2025))


rows = []
for r in S.itertuples():
    P = [p for p in periods(r.series) if in_window(p[0], p[1])]
    rec = dict(site=r.site, has_threshold=bool(P), max_ref=max((p[2] for p in P), default=np.nan), below_served=0, values=0)
    if P:
        steps = dict(values=0, approved=0, no_qualifier=0, in_range=0, quarter_hour_in_season=0, missing_responses=0)
        d = RR.load_site(r, man, steps)
        if d is not None and len(d):
            t_utc = (d.time - pd.Timedelta(hours=float(r.std_offset_h))).dt.tz_localize('UTC')
            below = np.zeros(len(d), bool)
            for b, e, v in P:
                below |= ((t_utc >= b) & (t_utc <= e) & (d.oxygen < v)).to_numpy()
            rec.update(below_served=int(below.sum()), values=int(len(d)))
    rows.append(rec)
R = pd.DataFrame(rows)
thr = R[R.has_threshold]
out = dict(gauges=len(R), with_suppression_threshold=int(len(thr)), threshold_le_1=int((thr.max_ref <= 1.0).sum()),
           threshold_values=thr.max_ref.value_counts().sort_index().to_dict(), served_values_checked=int(thr['values'].sum()),
           served_below_threshold=int(thr.below_served.sum()), gauges_with_served_below=int((thr.below_served > 0).sum()))
json.dump(out, open(W / 'r2R/R_suppression_check.json', 'w'), indent=1, default=float)
print(out)
