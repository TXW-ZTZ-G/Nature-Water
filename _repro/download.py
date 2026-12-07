"""Download the Maryland DNR continuous monitoring data and log provenance."""

import argparse
import concurrent.futures
import csv
import datetime as dt
import hashlib
import html
import re
import time
from pathlib import Path
from urllib.parse import urlencode

import requests


ROOT = Path(__file__).resolve().parent
RAW = ROOT / 'data' / 'raw'
MD = 'https://www.eyesonthebay.dnr.maryland.gov/contmon/'
DEFAULT_YEARS = [2024, 2023, 2022, 2021, 2020, 2025]


def get(url):
    for attempt in range(3):
        try:
            response = requests.get(url, timeout=45)
            response.raise_for_status()
            return response.content
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def download(station, year):
    code, label, first, last = station
    path = RAW / f'{code}.{year}.csv'
    url = MD + 'JustDownload.cfm?' + urlencode(dict(
        station=code, parameter='DO', StartDate=f'{year}-06-01',
        EndDate=f'{year}-09-30', outputtype=2,
    ))
    data = path.read_bytes() if path.exists() else get(url)
    if not data.lstrip(b'\xef\xbb\xbf').startswith(b'Sample_date,Sample_Time,DateTime,Station,Layer,DO_mg/L'):
        raise ValueError(f'{code}: unexpected response header: {data[:100]!r}')
    if not path.exists():
        path.write_bytes(data)
    return dict(code=code, year=year, label=label, first_listed=first.isoformat(),
                last_listed=last.isoformat(), rows=data.count(b'\n') - 1,
                bytes=len(data), sha256=hashlib.sha256(data).hexdigest(), url=url)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--years', type=int, nargs='+', default=DEFAULT_YEARS)
    options = parser.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    catalog_path = RAW / 'station_catalog.html'
    if not catalog_path.exists():
        catalog_path.write_bytes(get(MD + 'ContMon.cfm'))
    catalog = catalog_path.read_text(encoding='utf-8')
    stations = []
    for code, raw_label in re.findall(r'<option[^>]*value="([A-Z0-9]{3,9})"[^>]*>([^<]+)', catalog):
        label = html.unescape(raw_label).strip()
        dates = re.findall(r'\d{1,2}/\d{1,2}/\d{2}(?!\d)', label)
        if len(dates) == 2:
            first, last = [dt.datetime.strptime(date, '%m/%d/%y').date() for date in dates]
            if any(first.year <= year <= last.year for year in options.years):
                stations.append((code, label.split(' [', 1)[0], first, last))
    if not stations or len({row[0] for row in stations}) != len(stations):
        raise ValueError('Unexpected station catalog')
    jobs = [(station, year) for year in options.years for station in stations
            if station[2] <= dt.date(year, 9, 30) and station[3] >= dt.date(year, 6, 1)]
    print(f'{len(jobs)} station-season requests from {len(stations)} station catalog entries', flush=True)
    records, failures = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(download, station, year): (station[0], year) for station, year in jobs}
        for future in concurrent.futures.as_completed(futures):
            code, year = futures[future]
            try:
                record = future.result()
                records.append(record)
                print(code, year, record['rows'], flush=True)
            except (OSError, ValueError) as error:
                failures.append((code, year, str(error)))
                print(code, year, error, flush=True)
    if records:
        with (ROOT / 'data' / 'manifest.csv').open('w', newline='') as file:
            writer = csv.DictWriter(file, list(records[0]))
            writer.writeheader()
            writer.writerows(sorted(records, key=lambda row: (row['code'], row['year'])))
    with (ROOT / 'data' / 'download_failures.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['code', 'year', 'error'])
        writer.writerows(sorted(failures))


if __name__ == '__main__':
    main()
