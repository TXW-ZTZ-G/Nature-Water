"""Second variables, step 1: download SWMP water temperature (Temp) and pH for every listing-frame
station-summer (77 sites, 2021-2024; the same station-summers as the oxygen listing frame), from the same endpoint and date span
as the oxygen download (1 June - 30 September). Download only: no screening or outcome is computed here.
Polite: 2 workers, a 1 s pause after each request, 3 retries with back-off; existing files are reused, so a rerun resumes.
Raw responses: _repro/data/validation_nerrs/vars/{station}.{param}.{year}.json.gz (gzip of the exact response bytes, mtime 0).
Manifest: _work/vars2/vars_manifest.csv (request URL, records, response bytes, SHA-256 of the response and of the stored file)."""
import gzip, hashlib, json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd, requests

R = Path(__file__).resolve().parents[2]; OUT = R / '_repro/data/validation_nerrs/vars'; OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(R / '_work'))
from section_E_plan import load, supports, windows  # noqa: E402
URL = 'https://nerrsdata.org/dges/desScripts/getData.cfc'
PARAMS = ['Temp', 'pH']


def fetch(job):
    code, param, year = job
    path = OUT / f'{code}.{param}.{year}.json.gz'
    p = dict(method='graphData', parameter=param, stationCode=code, fromDate=f'06/01/{year}', toDate=f'09/30/{year}')
    url = requests.Request('GET', URL, params=p).prepare().url
    fetched = False
    if path.exists():
        raw = gzip.decompress(path.read_bytes())
    else:
        for attempt in range(3):
            try:
                r = requests.get(URL, params=p, timeout=90); r.raise_for_status(); json.loads(r.content)
                raw = r.content
                tmp = path.with_suffix('.partial'); tmp.write_bytes(gzip.compress(raw, mtime=0)); tmp.replace(path)
                fetched = True; time.sleep(1.0)
                break
            except (requests.RequestException, ValueError) as e:
                if attempt == 2:
                    return dict(station=code, param=param, year=year, url=url, status='failed', detail=str(e)[:200])
                time.sleep(2 ** (attempt + 1))
    rows = json.loads(raw).get('data') or []
    return dict(station=code, param=param, year=year, url=url, status='ok', fetched_now=fetched, records=len(rows),
                response_bytes=len(raw), response_sha256=hashlib.sha256(raw).hexdigest(), file=path.name,
                file_bytes=path.stat().st_size, file_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == '__main__':
    V, meta = load('swmp'); _, full = supports(V); w = windows(meta, full, range(2021, 2025))
    ss = sorted(set(zip(w.station, w.day.dt.year.astype(int))))
    jobs = [(c, p, y) for c, y in ss for p in PARAMS]
    print(len(ss), 'station-summers;', w.station.nunique(), 'sites;', len(jobs), 'requests', flush=True)
    rows, t0 = [], time.time()
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i, res in enumerate(pool.map(fetch, jobs), 1):
            rows.append(res)
            if i % 50 == 0:
                print(i, 'done', round(time.time() - t0), 's', flush=True)
    M = pd.DataFrame(rows); M.to_csv(R / '_work/vars2/vars_manifest.csv', index=False)
    print(M.status.value_counts().to_string()); print('fetched now', int(M.get('fetched_now', pd.Series(dtype=bool)).fillna(False).sum()),
          'stored MB', round(M.file_bytes.sum() / 1e6, 1), 'minutes', round((time.time() - t0) / 60, 1))
