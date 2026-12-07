"""Texas AU 2311_03 case (specification _review/texas_2311_spec.md v2, SHA-256 6a0fccb0...; post hoc case study).
Download USGS continuous dissolved oxygen (OGC API 'continuous', parameter 00300, instantaneous; the primary series named in
the frozen site list _work/rivers/river_sites.csv) for USGS 08437710 (primary) and 08446500 (secondary), all seasons,
calendar years 2016-2024 (window 31 Dec of the previous year 00:00Z to 2 Jan of the next 12:00Z; trimmed in the analysis to
2016-09-21..2024-11-30 local standard time). Same request form as rivers/rivers_download.py (through usgs_http). No value is parsed
here. Raw: _repro/data/usgs_texas/raw/{series}.{year}.json.gz; manifest: _work/texas/tx_manifest.csv (SHA-256 per response)."""
import gzip, hashlib, json, sys
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

HERE = Path(__file__).parent; W = HERE.parent; sys.path.insert(0, str(W / 'rivers'))
import usgs_http as U  # noqa: E402
R = W.parent; RAW = R / '_repro/data/usgs_texas/raw'; RAW.mkdir(parents=True, exist_ok=True)
URL = 'https://api.waterdata.usgs.gov/ogcapi/v1/collections/continuous/items'
MAN = HERE / 'tx_manifest.csv'
SITES = ('USGS-08437710', 'USGS-08446500')
YEARS = range(2016, 2025)

if __name__ == '__main__':
    S = pd.read_csv(W / 'rivers/river_sites.csv', dtype=str).set_index('site')
    M = pd.read_csv(MAN) if MAN.exists() else pd.DataFrame()
    rows = M.to_dict('records') if len(M) else []
    done = {(r['series'], int(r['year'])) for r in rows if r.get('status') == 'ok'}
    print('access:', U.mode(), flush=True)
    for site in SITES:
        series = S.loc[site, 'series']
        for y in YEARS:
            path = RAW / f'{series}.{y}.json.gz'
            if (series, y) in done and path.exists():
                continue
            params = dict(f='json', time_series_id=series, time=f'{y - 1}-12-31T00:00:00Z/{y + 1}-01-02T12:00:00Z', limit=50000,
                          properties='time,value,approval_status,qualifier', skipGeometry='true')
            rec = dict(site=site, series=series, year=y, url=URL, params=json.dumps(params),
                       retrieved_utc=datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'))
            try:
                feats, pages, raw_parts, url, p = [], 0, [], URL, params
                while url:
                    r = U.get(url, p); pages += 1; raw_parts.append(r.content); J = r.json()
                    feats += J.get('features', [])
                    nxt = [l['href'] for l in J.get('links', []) if l.get('rel') == 'next']
                    url, p = (nxt[0], None) if nxt else (None, None)
                path.write_bytes(gzip.compress(json.dumps({'features': feats, 'pages': pages}).encode(), mtime=0))
                rec.update(status='ok', pages=pages, records=len(feats), response_bytes=sum(len(x) for x in raw_parts),
                           response_sha256=hashlib.sha256(b''.join(raw_parts)).hexdigest(), file=path.name,
                           file_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            except U.Refused as e:
                rec.update(status='refused', detail=str(e)[:500]); rows.append(rec)
                pd.DataFrame(rows).to_csv(MAN, index=False); print('STOPPED:', e, flush=True); sys.exit(2)
            except Exception as e:                                  # noqa: BLE001
                rec.update(status='failed', detail=str(e)[:500])
            rows = [x for x in rows if (x['series'], int(x['year'])) != (series, y)] + [rec]
            pd.DataFrame(rows).to_csv(MAN, index=False)
            print(site, y, rec['status'], rec.get('records'), flush=True)
    m = pd.DataFrame(rows); print('done:', m.status.value_counts().to_dict(), flush=True)
