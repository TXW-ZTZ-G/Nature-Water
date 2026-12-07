"""Specification B (sampling clocks), step 1: outcome-blind download from the Water Quality Portal (legacy WQX 2 services).
Results: characteristicName 'Dissolved oxygen (DO)', sampleMedia Water, one request per state and summer (1 June - 30 September,
2019-2024; statecode US:<FIPS>), CSV zipped, all columns of the default Result profile. Organisation metadata: one request per
state (Organization service; carries OrganizationType). No filtering here; every screen is applied in clock_run.py.
Sequential, 2 s pause after each request, 3 attempts with back-off; resumable (a job whose file exists and matches the
manifest SHA-256 is skipped). Raw: _repro/data/wqp/raw/; manifest: _work/clock/wqp_manifest.csv."""
import hashlib, json, sys, time
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd, requests

HERE = Path(__file__).parent; sys.path.insert(0, str(HERE.parent / 'probes2'))
from wqp_probe import FIPS, ABBR  # noqa: E402
R = Path(__file__).resolve().parents[2]; RAW = R / '_repro/data/wqp/raw'; RAW.mkdir(parents=True, exist_ok=True)
MAN = HERE / 'wqp_manifest.csv'; UA = {'User-Agent': 'research-replication/1.0'}; PAUSE = 2.0
RES = 'https://www.waterqualitydata.us/data/Result/search'; ORG = 'https://www.waterqualitydata.us/data/Organization/search'
YEARS = range(2019, 2025)


def states():
    rivers = set(pd.read_csv(R / '_work/rivers/river_sites.csv').state) - {'British Columbia'}
    reserves = {ABBR[s] for s in pd.read_csv(R / '_repro/data/validation_nerrs/station_locations.csv').state.dropna().str.lower().unique()
                if s in ABBR}
    return sorted(rivers | reserves)


def fetch(url, params):
    last = None
    for a in range(3):
        try:
            r = requests.get(url, params=params, headers=UA, timeout=900)
            time.sleep(PAUSE)
            if r.status_code == 200:
                return r
            last = f'HTTP {r.status_code}'
            if r.status_code in (429, 403):
                raise SystemExit(f'refused: {last}; stopping')
        except requests.RequestException as e:
            last = str(e)
        time.sleep(PAUSE * 4 ** a)
    raise RuntimeError(f'failed after retries: {last}')


if __name__ == '__main__':
    M = pd.read_csv(MAN) if MAN.exists() else pd.DataFrame(columns=['kind', 'state', 'year', 'file', 'file_sha256'])
    done = {(r.kind, r.state, str(r.year)): r for r in M.itertuples()}
    rows = M.to_dict('records'); jobs = []
    for s in states():
        jobs.append(('organizations', s, '', ORG, dict(statecode=f'US:{FIPS[s]}', mimeType='csv', zip='yes'), f'org_{FIPS[s]}.zip'))
        for y in YEARS:
            jobs.append(('results', s, str(y), RES, dict(statecode=f'US:{FIPS[s]}', characteristicName='Dissolved oxygen (DO)',
                                                         sampleMedia='Water', startDateLo=f'06-01-{y}', startDateHi=f'09-30-{y}',
                                                         mimeType='csv', zip='yes'), f'do_{FIPS[s]}_{y}.zip'))
    print(len(jobs), 'jobs', flush=True)
    for i, (kind, s, y, url, p, name) in enumerate(jobs):
        f = RAW / name; prev = done.get((kind, s, y))
        if prev is not None and f.exists() and hashlib.sha256(f.read_bytes()).hexdigest() == prev.file_sha256:
            continue
        rec = dict(kind=kind, state=s, year=y, url=url, params=json.dumps(p), retrieved_utc=datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'))
        try:
            r = fetch(url, p); f.write_bytes(r.content)
            rec.update(status='ok', file=name, bytes=len(r.content), file_sha256=hashlib.sha256(r.content).hexdigest(),
                       **{k: v for k, v in r.headers.items() if k.startswith('Total-')})
        except RuntimeError as e:
            rec.update(status='failed', detail=str(e)[:300])
        rows = [x for x in rows if (x['kind'], x['state'], str(x['year'])) != (kind, s, y)] + [rec]
        if i % 10 == 0:
            pd.DataFrame(rows).to_csv(MAN, index=False); print(i, kind, s, y, flush=True)
    pd.DataFrame(rows).to_csv(MAN, index=False)
    print('done', pd.DataFrame(rows).status.value_counts().to_dict(), flush=True)
