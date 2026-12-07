"""River replication, step 0 (specification _review/freshwater_replication_spec.md, s2): draw the site set from METADATA ONLY
(no observation value is requested) and fix the download queue. Run before the freeze; its outputs are hashed in RIVERS_FREEZE.txt.
1. time-series-metadata: parameter 00300, instantaneous ('Points') series, national (one request; limit 50,000).
2. monitoring-locations for the series' sites, by id in chunks of 100: site_type_code, state, time zone.
3. Rules (s2): site types ST, ST-CA, ST-DCH; series covering part of June-September in >= 2 of 2021-2024 by begin/end; one series per
   site (metadata primary == 'Primary' where present, else the most days); censoring: a series is excluded if a ThresholdBelow period
   with SuppressData true and ReferenceValue >= 4.0 overlaps any 2021-2024 June-September; series with any such suppression period
   (lower ReferenceValue) are flagged for the sensitivity analysis.
4. Queue: states in alphabetical order of state name; within a state, sites by id; years 2021-2024 where the series overlaps
   June-September. An interrupted download therefore yields complete state clusters.
Outputs: _work/rivers/river_series_metadata.json.gz (raw), river_locations.json.gz (raw), river_sites.csv, river_queue.csv,
river_site_selection_log.csv. Polite: one request at a time, 4 s pause, 3 retries."""
import gzip, json, time
from pathlib import Path
import pandas as pd, requests

OUT = Path(__file__).parent; BASE = 'https://api.waterdata.usgs.gov/ogcapi/v1/collections'
UA = {'User-Agent': 'research-replication/1.0'}
YEARS = range(2021, 2025); TYPES = {'ST', 'ST-CA', 'ST-DCH'}; SUPPRESS_AT = 4.0
STD_OFFSET = {'EST': -5, 'CST': -6, 'MST': -7, 'PST': -8, 'AKST': -9, 'HST': -10, 'AST': -4, 'SST': -11, 'ChST': 10,
              'EDT': -5, 'CDT': -6, 'MDT': -7, 'PDT': -8, 'AKDT': -9}      # standard offsets (DST abbreviations map to standard)


import sys
sys.path.insert(0, str(Path(__file__).parent))
from usgs_http import get  # noqa: E402


def summer_overlap(b, e, y):
    return b <= pd.Timestamp(f'{y}-09-30T23:59:59Z') and e >= pd.Timestamp(f'{y}-06-01T00:00:00Z')


if __name__ == '__main__':
    mp = OUT / 'river_series_metadata.json.gz'
    if not mp.exists():                                   # reuse the saved response on reruns (one request only)
        r = get(f'{BASE}/time-series-metadata/items', dict(f='json', parameter_code='00300', computation_period_identifier='Points',
                                                           limit=50000, skipGeometry='true'))
        mp.write_bytes(gzip.compress(r.content, mtime=0))
    J = json.loads(gzip.decompress(mp.read_bytes()))
    feats = J['features']
    assert not any(l.get('rel') == 'next' for l in J.get('links', [])), 'more than 50,000 series: paging needed'
    T = pd.DataFrame([f['properties'] for f in feats])
    T = T[T.computation_identifier == 'Instantaneous'].copy()
    T['b'] = pd.to_datetime(T['begin'], utc=True, errors='coerce'); T['e'] = pd.to_datetime(T['end'], utc=True, errors='coerce')   # v1: UTC with offset
    T['summers'] = [[y for y in YEARS if summer_overlap(b, e, y)] for b, e in zip(T.b, T.e)]
    T = T[T.summers.map(len) >= 2]
    ids = sorted(T.monitoring_location_id.unique()); locs = []
    for i in range(0, len(ids), 100):
        rr = get(f'{BASE}/monitoring-locations/items', dict(f='json', id=','.join(ids[i:i + 100]), limit=1000, skipGeometry='true',
                                                            properties='id,site_type_code,state_name,state_code,time_zone_abbreviation,uses_daylight_savings'))
        locs += [dict(f['properties'], id=f.get('id', f['properties'].get('id'))) for f in rr.json()['features']]
    (OUT / 'river_locations.json.gz').write_bytes(gzip.compress(json.dumps(locs).encode(), mtime=0))
    Lc = pd.DataFrame(locs).set_index('id')
    log = []
    rows = []
    for site, g in T.groupby('monitoring_location_id'):
        if site not in Lc.index:
            log.append(dict(site=site, reason='no location metadata')); continue
        loc = Lc.loc[site]
        if loc.site_type_code not in TYPES:
            log.append(dict(site=site, reason=f'site type {loc.site_type_code}')); continue
        if loc.time_zone_abbreviation not in STD_OFFSET:
            log.append(dict(site=site, reason=f'unknown time zone {loc.time_zone_abbreviation}')); continue
        prim = g[g.primary == 'Primary']
        s = (prim if len(prim) else g).assign(days=lambda d: (d.e - d.b).dt.days).sort_values(['days', 'id'], ascending=[False, True]).iloc[0]
        supp_ge4 = supp_any = False
        for t in (s.thresholds or []):
            if t.get('Type') != 'ThresholdBelow':
                continue
            for per in t.get('Periods') or []:
                if not per.get('SuppressData'):
                    continue
                pb = pd.to_datetime(per.get('StartTime'), utc=True, errors='coerce'); pe = pd.to_datetime(per.get('EndTime'), utc=True, errors='coerce')
                pb = pb if pd.notna(pb) else pd.Timestamp('1900-01-01', tz='UTC'); pe = pe if pd.notna(pe) else pd.Timestamp('2100-01-01', tz='UTC')
                if any(summer_overlap(pb, pe, y) for y in YEARS):
                    supp_any = True
                    if float(per.get('ReferenceValue', -1e9)) >= SUPPRESS_AT:
                        supp_ge4 = True
        if supp_ge4:
            log.append(dict(site=site, reason='suppression threshold >= 4.0 mg/l')); continue
        rows.append(dict(site=site, series=s.id, state=loc.state_name, site_type=loc.site_type_code, tz=loc.time_zone_abbreviation,
                         std_offset_h=STD_OFFSET[loc.time_zone_abbreviation], summers=';'.join(map(str, s.summers)),
                         suppression_any=supp_any, primary=s.primary))
    S = pd.DataFrame(rows).sort_values(['state', 'site'])
    S.to_csv(OUT / 'river_sites.csv', index=False); pd.DataFrame(log).to_csv(OUT / 'river_site_selection_log.csv', index=False)
    states = sorted(S.state.unique())
    Q = pd.DataFrame([dict(order=i, state=st, site=r.site, series=r.series, year=int(y)) for i, st in enumerate(states)
                      for r in S[S.state == st].itertuples() for y in r.summers.split(';')])
    Q.to_csv(OUT / 'river_queue.csv', index=False)
    print('series with >= 2 summers', len(T), '| sites selected', len(S), 'in', len(states), 'states | requests queued', len(Q))
    print(pd.DataFrame(log).reason.value_counts().head(10).to_string() if log else 'no exclusions')
