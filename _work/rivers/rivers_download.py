"""River replication, step 1 (specification _review/freshwater_replication_spec.md, frozen with this file in RIVERS_FREEZE.txt):
download USGS continuous dissolved oxygen (OGC API v1 'continuous') for the queue fixed in river_queue.csv, in its order (states
alphabetical, all sites of a state before the next). One request per series and summer: time interval 31 May 00:00Z to
1 October 12:00Z (wide enough for every US standard offset; trimmed to June-September local standard time in the analysis),
properties time, value, approval_status, qualifier; limit 50,000; 'next' links followed if a response is paged.
Resumable: a job whose raw file exists and whose SHA-256 matches the manifest is skipped. Stops cleanly at the first 429/403
(usgs_http.Refused) and records how far it got. Failed requests after retries are logged and counted as missing (spec s2).
Raw: _repro/data/usgs_rivers/raw/{series}.{year}.json.gz; manifest: _work/rivers/river_manifest.csv (request without any key)."""
import gzip, hashlib, json, sys
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

HERE = Path(__file__).parent; sys.path.insert(0, str(HERE))
import usgs_http as U  # noqa: E402
R = Path(__file__).resolve().parents[2]; RAW = R / '_repro/data/usgs_rivers/raw'; RAW.mkdir(parents=True, exist_ok=True)
URL = 'https://api.waterdata.usgs.gov/ogcapi/v1/collections/continuous/items'
MAN = HERE / 'river_manifest.csv'

if __name__ == '__main__':
    Q = pd.read_csv(HERE / 'river_queue.csv').sort_values(['order', 'site', 'year'])
    M = pd.read_csv(MAN) if MAN.exists() else pd.DataFrame()
    done = {(r.series, int(r.year)): r for r in M.itertuples()} if len(M) else {}
    rows = M.to_dict('records') if len(M) else []
    print('access:', U.mode(), '| jobs', len(Q), flush=True)
    n_new = 0
    for q in Q.itertuples():
        path = RAW / f'{q.series}.{q.year}.json.gz'
        prev = done.get((q.series, q.year))
        if prev is not None and prev.status == 'ok' and path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == prev.file_sha256:
            continue
        params = dict(f='json', time_series_id=q.series, time=f'{q.year}-05-31T00:00:00Z/{q.year}-10-01T12:00:00Z', limit=50000,
                      properties='time,value,approval_status,qualifier', skipGeometry='true')
        rec = dict(order=q.order, state=q.state, site=q.site, series=q.series, year=q.year, url=URL, params=json.dumps(params),
                   retrieved_utc=datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'))
        try:
            feats, pages, raw_parts, url, p = [], 0, [], URL, params
            while url:
                r = U.get(url, p); pages += 1; raw_parts.append(r.content); J = r.json()
                feats += J.get('features', [])
                nxt = [l['href'] for l in J.get('links', []) if l.get('rel') == 'next']
                url, p = (nxt[0], None) if nxt else (None, None)
            blob = json.dumps({'features': feats, 'pages': pages}).encode()
            path.write_bytes(gzip.compress(blob, mtime=0))
            rec.update(status='ok', pages=pages, records=len(feats), response_bytes=sum(len(x) for x in raw_parts),
                       response_sha256=hashlib.sha256(b''.join(raw_parts)).hexdigest(), file=path.name,
                       file_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            n_new += 1
            if n_new == 1:
                print('first response rate-limit headers:', U.LAST_LIMITS, flush=True)
        except U.Refused as e:
            rec.update(status='refused', detail=str(e)[:500]); rows = [x for x in rows if (x['series'], int(x['year'])) != (q.series, q.year)] + [rec]
            pd.DataFrame(rows).to_csv(MAN, index=False)
            print(f'STOPPED at state order {q.order} ({q.state}), site {q.site}, {q.year}: {e}', flush=True)
            sys.exit(2)
        except Exception as e:                                  # noqa: BLE001  (logged and counted as missing, spec s2)
            rec.update(status='failed', detail=str(e)[:500])
        rows = [x for x in rows if (x['series'], int(x['year'])) != (q.series, q.year)] + [rec]
        if n_new % 25 == 0:
            pd.DataFrame(rows).to_csv(MAN, index=False)
            print(n_new, 'new responses; at', q.state, flush=True)
    pd.DataFrame(rows).to_csv(MAN, index=False)
    m = pd.DataFrame(rows)
    print('done:', m.status.value_counts().to_dict(), '| states complete', m[m.status == 'ok'].state.nunique(), flush=True)
