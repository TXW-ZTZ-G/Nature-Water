"""Tidal-stage check, step 1: download stage series (exploratory; specification _review/tidal_check_spec.md, hashed in
_work/tidal/TIDAL_FREEZE.txt before this script runs). For every listing-frame station-summer (77 sites, 2021-2024), request the
SWMP water-quality stage parameters in the specification's order of precedence -- cDepth, cLevel, Depth, Level -- and stop at the
first that returns at least one admissible value (authenticated, flag 0 or 3). Same endpoint and date span as the oxygen download
(1 June - 30 September). Polite: 2 workers, 3 retries with back-off, a pause between requests; existing files reused.
Raw responses: _repro/data/validation_nerrs/tide/{station}.{param}.{year}.json.gz; manifest with SHA-256: tide_manifest.csv."""
import gzip, hashlib, json, re, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd, requests

R = Path(__file__).resolve().parents[2]; OUT = R / '_repro/data/validation_nerrs/tide'; OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(R / '_work'))
from section_E_plan import load, supports, windows  # noqa: E402
URL = 'https://nerrsdata.org/dges/desScripts/getData.cfc'
PARAMS = ['cDepth', 'cLevel', 'Depth', 'Level']


def get(code, param, year):
    path = OUT / f'{code}.{param}.{year}.json.gz'
    if path.exists():
        return gzip.decompress(path.read_bytes()), path, False
    p = dict(method='graphData', parameter=param, stationCode=code, fromDate=f'06/01/{year}', toDate=f'09/30/{year}')
    for attempt in range(3):
        try:
            r = requests.get(URL, params=p, timeout=60); r.raise_for_status(); json.loads(r.content)
            path.write_bytes(gzip.compress(r.content, mtime=0)); time.sleep(1.0)
            return r.content, path, True
        except (requests.RequestException, ValueError):
            if attempt == 2:
                raise
            time.sleep(2 ** (attempt + 1))


def flag_of(f):
    m = re.match(r'\s*<?\s*(-?\d+)', str(f))
    return int(m.group(1)) if m else None


def admissible(raw):
    rows = json.loads(raw).get('data') or []
    n = 0
    for x in rows:
        if x.get('q') == 'A' and flag_of(x.get('f')) in (0, 3) and x.get('v') not in (None, ''):
            n += 1
    return len(rows), n


def station_year(job):
    code, year = job
    out = []
    for param in PARAMS:
        raw, path, fetched = get(code, param, year)
        n_all, n_ok = admissible(raw)
        out.append(dict(station=code, year=year, parameter=param, records=n_all, admissible=n_ok, fetched=fetched,
                        file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        if n_ok > 0:
            break
    return out


if __name__ == '__main__':
    V, meta = load('swmp'); _, full = supports(V); w = windows(meta, full, range(2021, 2025))
    jobs = sorted(set(zip(w.station, w.day.dt.year)))
    print(len(jobs), 'station-summers;', w.station.nunique(), 'sites', flush=True)
    rows = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for res in pool.map(station_year, jobs):
            rows += res
    M = pd.DataFrame(rows); M.to_csv(R / '_work/tidal/tide_manifest.csv', index=False)
    print('requests', len(M), 'fetched now', int(M.fetched.sum()), 'bytes', sum((OUT / f).stat().st_size for f in M.file))
    print(M[M.admissible > 0].groupby('parameter').station.nunique().to_string())
