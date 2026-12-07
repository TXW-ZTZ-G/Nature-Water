"""Salinity-gradient secondary (specification _review/freshwater_replication_spec.md s6a; frozen with this file in RIVERS_FREEZE.txt),
step 1: download SWMP salinity (parameter 'Sal') for the station-summers of the 2021-2024 listing frame and of the eligible 2013-2020
held-out site-windows. Same endpoint and date span as the oxygen downloads (1 June - 30 September). Download only.
Polite: 2 workers, 1 s pause after each fresh request, 3 retries; existing files reused.
Raw: _repro/data/validation_nerrs/sal/{station}.Sal.{year}.json.gz; manifest: _work/rivers/sal_manifest.csv."""
import gzip, hashlib, json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd, requests

R = Path(__file__).resolve().parents[2]; W = R / '_work'; OUT = R / '_repro/data/validation_nerrs/sal'; OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(W))
from section_E_plan import load, supports, windows  # noqa: E402
URL = 'https://nerrsdata.org/dges/desScripts/getData.cfc'


def fetch(job):
    code, year = job
    path = OUT / f'{code}.Sal.{year}.json.gz'
    p = dict(method='graphData', parameter='Sal', stationCode=code, fromDate=f'06/01/{year}', toDate=f'09/30/{year}')
    url = requests.Request('GET', URL, params=p).prepare().url
    if not path.exists():
        for attempt in range(3):
            try:
                r = requests.get(URL, params=p, timeout=90); r.raise_for_status(); json.loads(r.content)
                tmp = path.with_suffix('.partial'); tmp.write_bytes(gzip.compress(r.content, mtime=0)); tmp.replace(path)
                time.sleep(1.0); break
            except (requests.RequestException, ValueError) as e:
                if attempt == 2:
                    return dict(station=code, year=year, url=url, status='failed', detail=str(e)[:200])
                time.sleep(2 ** (attempt + 1))
    raw = gzip.decompress(path.read_bytes())
    return dict(station=code, year=year, url=url, status='ok', records=len(json.loads(raw).get('data') or []), response_bytes=len(raw),
                response_sha256=hashlib.sha256(raw).hexdigest(), file=path.name, file_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == '__main__':
    V, meta = load('swmp'); _, full = supports(V); w = windows(meta, full, range(2021, 2025))
    jobs = set(zip(w.station, w.day.dt.year.astype(int)))
    H = pd.read_csv(W / 'r2H/H_site_windows.csv', usecols=['station', 'window'])
    for st, win in zip(H.station, H.window):
        a, b = map(int, win.split('-'))
        jobs |= {(st, y) for y in range(a, b + 1)}
    jobs = sorted(jobs)
    print(len(jobs), 'station-summers', flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(fetch, jobs))
    M = pd.DataFrame(rows); M.to_csv(W / 'rivers/sal_manifest.csv', index=False)
    print(M.status.value_counts().to_string())
