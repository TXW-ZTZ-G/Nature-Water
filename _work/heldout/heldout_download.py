"""Held-out replication, step 1 (specification: _review/heldout_replication_spec.md; hashed with this file and heldout_run.py in
_work/heldout/HELDOUT_FREEZE.txt before this script runs). Downloads authenticated SWMP oxygen (DO_mgl), June-September 2013-2020,
for the station set drawn from the inventory under the specification's rule (_work/heldout/heldout_station_set.csv).
The request and screen are the frozen oxygen downloader's own function, imported unchanged: _repro/validation_nerrs.py station_year
(authenticated, flag 0, 0-30 mg/l, exact quarter-hour timestamps, conflicting duplicates removed), with its raw folder pointed at
_repro/data/validation_nerrs/heldout/ so the 2021-2024 files are untouched. Station-years requested: those whose inventory active
dates overlap June-September of the year, by the frozen rule of process_year (start before 1 October, end on or after 1 June;
missing dates count as overlapping). Polite: 2 workers, 1 s pause after each fresh request, 3 retries inside request_json.
Outputs: raw responses (gzip, mtime 0); _work/heldout/heldout_manifest.csv (request, counts, bytes, SHA-256);
_repro/data/validation_nerrs/heldout_accepted.csv.gz (accepted quarter-hour readings)."""
import sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd

R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R / '_repro'))
import validation_nerrs as vn  # noqa: E402
vn.RAW = R / '_repro/data/validation_nerrs/heldout'; vn.RAW.mkdir(parents=True, exist_ok=True)
YEARS = range(2013, 2021)


def job(spec):
    existed = (vn.RAW / f'{spec[0]}.{spec[-1]}.json.gz').exists()
    source, frame = vn.station_year(spec)
    if not existed:
        time.sleep(1.0)
    return source, frame


if __name__ == '__main__':
    S = pd.read_csv(R / '_work/heldout/heldout_station_set.csv')
    inv = pd.read_csv(R / '_repro/data/validation_nerrs/station_locations.csv').set_index('station_code')
    start = pd.to_datetime(S.active_dates_from, errors='coerce'); end = pd.to_datetime(S.active_dates_to, errors='coerce')
    specs = []
    for (_, s), a, b in zip(S.iterrows(), start, end):
        r = inv.loc[s.station_code]
        for y in YEARS:
            if (pd.isna(a) or a < pd.Timestamp(f'{y}-10-01')) and (pd.isna(b) or b >= pd.Timestamp(f'{y}-06-01')):
                specs.append((s.station_code, r.nerr_site_id, r.reserve_name, r.isswmp, r.gmt_offset, y))
    print(len(specs), 'station-year requests for', len({s[0] for s in specs}), 'stations', flush=True)
    sources, frames, t0 = [], [], time.time()
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i, (source, frame) in enumerate(pool.map(job, specs), 1):
            sources.append(source)
            if frame is not None:
                frames.append(frame.assign(year=source['year']))
            if i % 50 == 0:
                print(i, 'done', round(time.time() - t0), 's', flush=True)
    M = pd.DataFrame(sources); M.to_csv(R / '_work/heldout/heldout_manifest.csv', index=False)
    A = pd.concat(frames, ignore_index=True).sort_values(['station', 'time'])
    A.to_csv(R / '_repro/data/validation_nerrs/heldout_accepted.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
    print(M.status.value_counts().to_string(), '| accepted readings', len(A), '| minutes', round((time.time() - t0) / 60, 1))
