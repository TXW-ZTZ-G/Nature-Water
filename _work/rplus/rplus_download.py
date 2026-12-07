"""Specification R+ (_review/river_deepening_spec.md), outcome-blind fetch: (1) drainage area from USGS monitoring-location metadata;
(2) June-September 2019 and 2020 continuous dissolved oxygen for the eligible gauges of the frozen river primary. Download logs only:
nothing here computes a diel range, an error or a listing. HTTP through rivers/usgs_http.py.
(1) one request per (state code, site type) present among the gauges: monitoring-locations, properties id and drainage_area; kept
    for the gauges only. Output: _work/rplus/drainage_area.csv (site, drainage_area; missing left blank).
(2) the same request form as rivers_download.py (time 31 May 00:00Z - 1 October 12:00Z, properties time, value, approval_status,
    qualifier; limit 50,000; 'next' followed), per gauge series and year 2019, 2020. A (series, year) is skipped, and logged
    'no series in year', when the series metadata begin/end show no overlap with 1 June - 30 September of that year.
    Queue order: truly exceeding gauges of the primary first (so part (a) does not wait for the rest), then the others; site order
    within each. Resumable (file + SHA-256 in the manifest); stops cleanly at the first 429/403.
Raw: _repro/data/usgs_rivers/raw_pre/; manifest: _work/rplus/rplus_manifest.csv."""
import gzip, hashlib, json, sys
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

W = Path(__file__).resolve().parents[2] / '_work'; HERE = Path(__file__).parent; sys.path.insert(0, str(W / 'rivers'))
import usgs_http as U  # noqa: E402
RAW = W.parent / '_repro/data/usgs_rivers/raw_pre'; RAW.mkdir(parents=True, exist_ok=True)
URL = 'https://api.waterdata.usgs.gov/ogcapi/v1/collections/continuous/items'
LOC = 'https://api.waterdata.usgs.gov/ogcapi/v1/collections/monitoring-locations/items'
MAN = HERE / 'rplus_manifest.csv'; YEARS = (2019, 2020)


def now():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def gauges():
    T = pd.read_csv(W / 'r2R/R_site_listing.csv.gz'); T = T[(T.threshold == 4.0) & (T.cadence == 4)][['site', 'T_time']]
    S = pd.read_csv(W / 'rivers/river_sites.csv')[['site', 'series', 'state', 'site_type']]
    G = T.merge(S, on='site', how='left')
    G['first'] = (G.T_time <= .10).astype(int)                      # 0 = truly exceeding first
    return G.sort_values(['first', 'site']).reset_index(drop=True)


def drainage(G):
    out = HERE / 'drainage_area.csv'
    if out.exists():
        return
    loc = {d['id']: d for d in json.loads(gzip.decompress((W / 'rivers/river_locations.json.gz').read_bytes()))}
    G = G.assign(state_code=[loc.get(s, {}).get('state_code') for s in G.site])
    found, log = {}, []
    for (sc, st), g in G.dropna(subset=['state_code']).groupby(['state_code', 'site_type']):
        p = dict(f='json', skipGeometry='true', state_code=sc, site_type_code=st, properties='id,drainage_area', limit=50000)
        r = U.get(LOC, p); J = r.json()
        assert not any(l.get('rel') == 'next' for l in J.get('links', [])), 'paged metadata response'
        got = {f['properties']['id']: f['properties'].get('drainage_area') for f in J.get('features', [])}
        for s in g.site:
            found[s] = got.get(s)
        log.append(dict(state_code=sc, site_type=st, params=json.dumps(p), features=len(got), retrieved_utc=now()))
    pd.DataFrame([dict(site=s, drainage_area=found.get(s)) for s in G.site]).to_csv(out, index=False)
    pd.DataFrame(log).to_csv(HERE / 'drainage_requests.csv', index=False)
    print('drainage area: gauges', len(G), '| with value', sum(v is not None for v in found.values()), flush=True)


def covers(meta, series, y):
    m = meta.get(series)
    if m is None:
        return True                                                         # unknown: request it
    b, e = str(m.get('begin') or ''), str(m.get('end') or '')
    return not ((b and b[:10] > f'{y}-09-30') or (e and e[:10] < f'{y}-06-01'))


if __name__ == '__main__':
    G = gauges(); print('access:', U.mode(), '| gauges', len(G), '| exceeding first', int((G['first'] == 0).sum()), flush=True)
    drainage(G)
    md = json.loads(gzip.decompress((W / 'rivers/river_series_metadata.json.gz').read_bytes()))
    feats = md['features'] if isinstance(md, dict) and 'features' in md else md
    meta = {f['properties']['id']: f['properties'] for f in feats}
    M = pd.read_csv(MAN) if MAN.exists() else pd.DataFrame()
    done = {(r.series, int(r.year)): r for r in M.itertuples()} if len(M) else {}
    rows = M.to_dict('records') if len(M) else []; n = 0
    for g in G.itertuples():
        for y in YEARS:
            path = RAW / f'{g.series}.{y}.json.gz'; prev = done.get((g.series, y))
            if prev is not None and (prev.status == 'no series in year' or (prev.status == 'ok' and path.exists() and
                                     hashlib.sha256(path.read_bytes()).hexdigest() == prev.file_sha256)):
                continue
            rec = dict(site=g.site, state=g.state, series=g.series, year=y, url=URL, retrieved_utc=now())
            if not covers(meta, g.series, y):
                rec.update(status='no series in year'); rows.append(rec); continue
            params = dict(f='json', time_series_id=g.series, time=f'{y}-05-31T00:00:00Z/{y}-10-01T12:00:00Z', limit=50000,
                          properties='time,value,approval_status,qualifier', skipGeometry='true')
            rec['params'] = json.dumps(params)
            try:
                feats_, url, p = [], URL, params
                while url:
                    r = U.get(url, p); J = r.json(); feats_ += J.get('features', [])
                    nxt = [l['href'] for l in J.get('links', []) if l.get('rel') == 'next']
                    url, p = (nxt[0], None) if nxt else (None, None)
                blob = gzip.compress(json.dumps(dict(features=feats_)).encode('utf8'), mtime=0); path.write_bytes(blob)
                rec.update(status='ok', features=len(feats_), file=path.name, file_sha256=hashlib.sha256(blob).hexdigest())
            except U.Refused as e:
                rec.update(status='refused', detail=str(e)[:300]); rows.append(rec); pd.DataFrame(rows).to_csv(MAN, index=False)
                print('REFUSED; stopping', flush=True); sys.exit(0)
            except RuntimeError as e:
                rec.update(status='failed', detail=str(e)[:300])
            rows = [x for x in rows if (x['series'], int(x['year'])) != (g.series, y)] + [rec]; n += 1
            if n % 25 == 0:
                pd.DataFrame(rows).to_csv(MAN, index=False); print(n, 'responses; at', g.state, flush=True)
    pd.DataFrame(rows).to_csv(MAN, index=False)
    print('done', pd.DataFrame(rows).status.value_counts().to_dict(), flush=True)
