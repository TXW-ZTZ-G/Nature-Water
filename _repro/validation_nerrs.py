"""Download the public NOAA NERRS DGES station inventory and authenticated oxygen."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from gzip import compress, decompress
from hashlib import sha256
import json
from time import sleep

import pandas as pd
import requests

from analyze import ROOT


DATA = ROOT / 'data' / 'validation_nerrs'
RAW = DATA / 'raw'
ACCEPTED = DATA / 'accepted'
STATION_URL = 'https://nerrsdata.org/dges/stationsJSON.json'
GRAPH_URL = 'https://nerrsdata.org/dges/desScripts/getData.cfc'
QA_URL = 'https://nerrsdata.org/data/qaqc.cfm'
YEARS = (2021, 2022, 2023, 2024)


def request_json(url, params=None):
    for attempt in range(3):
        try:
            response = requests.get(url, params=params, timeout=45)
            response.raise_for_status()
            response.json()
            return response.content
        except (requests.RequestException, ValueError):
            if attempt == 2:
                raise
            sleep(2 ** attempt)


def build_inventory(years):
    path = DATA / 'stationsJSON.json'
    if not path.exists():
        path.write_bytes(request_json(STATION_URL))
    document = json.loads(path.read_bytes())
    inventory = pd.DataFrame(document.values())
    inventory = inventory.loc[inventory.station_type.astype(str).eq('1')].copy()
    if inventory.station_code.duplicated().any():
        raise ValueError('The provider returned duplicate water-quality station codes')
    start = pd.to_datetime(inventory.active_dates_from, errors='coerce')
    end = pd.to_datetime(inventory.active_dates_to, errors='coerce')
    for year in years:
        inventory[f'overlaps_{year}'] = ((start.isna() | start.lt(f'{year}-10-01')) &
                                         (end.isna() | end.ge(f'{year}-06-01')))
    inventory.to_csv(DATA / 'station_inventory.csv', index=False)
    return inventory


def station_year(specification):
    code, reserve, network, class_code, claimed_offset, year = specification
    path = RAW / f'{code}.{year}.json.gz'
    parameters = dict(method='graphData', parameter='DO_mgl', stationCode=code,
                      fromDate=f'06/01/{year}', toDate=f'09/30/{year}')
    url = requests.Request('GET', GRAPH_URL, params=parameters).prepare().url
    source = dict(station=code, reserve=reserve, network=network, swmp_class=class_code,
                  gmt_offset=claimed_offset, year=year, source_url=url, file=path.name)
    try:
        if not path.exists():
            raw = request_json(GRAPH_URL, parameters)
            out = path.with_suffix('.partial')
            out.write_bytes(compress(raw, mtime=0))
            out.replace(path)
        else:
            raw = decompress(path.read_bytes())
        rows = json.loads(raw).get('data') or []
        source.update(status='downloaded', raw_records=len(rows), bytes=len(raw),
                      raw_sha256=sha256(raw).hexdigest(), sha256=sha256(path.read_bytes()).hexdigest())
        if not rows:
            return source, None
        frame = pd.DataFrame(rows).rename(columns={'d': 'time', 'v': 'oxygen', 'q': 'stage', 'f': 'flag'})
        frame['time'] = pd.to_datetime(frame.time, format='%B, %d %Y %H:%M:%S', errors='coerce')
        frame['oxygen'] = pd.to_numeric(frame.oxygen, errors='coerce')
        frame['flag'] = pd.to_numeric(frame.flag.astype(str).str.extract(r'^(-?\d+)\b', expand=False),
                                      errors='coerce')
        within = frame.time.ge(f'{year}-06-01') & frame.time.lt(f'{year}-10-01')
        authentic = frame.stage.eq('A')
        valid = authentic & frame.flag.eq(0) & frame.oxygen.between(0, 30) & within
        selected = frame.loc[valid & frame.time.eq(frame.time.dt.floor('15min')), ['time', 'oxygen']]
        unique = selected.groupby('time').oxygen.agg(['min', 'max']).reset_index()
        good = unique.loc[unique['min'].eq(unique['max'])].rename(columns={'min': 'oxygen'})
        source.update(in_season=int(within.sum()), authenticated=int((within & authentic).sum()),
                      provisional_plus=int((within & frame.stage.eq('PP')).sum()),
                      provisional=int((within & frame.stage.eq('P')).sum()),
                      authenticated_pass=int(valid.sum()), on_grid_pass=len(selected),
                      conflicting_timestamps=int(unique['min'].ne(unique['max']).sum()), accepted=len(good))
        if good.empty:
            return source, None
        return source, good[['time', 'oxygen']].assign(station=code, network=network)
    except (requests.RequestException, ValueError, KeyError, AttributeError, TypeError) as error:
        return dict(source, status='failed', detail=str(error)), None


def process_year(inventory, year, workers):
    subset = inventory.loc[inventory[f'overlaps_{year}']]
    stations = list(subset[['station_code', 'nerr_site_id', 'reserve_name', 'isswmp', 'gmt_offset']]
                    .assign(year=year).itertuples(index=False, name=None))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        grouped = {}
        sources = []
        for source, frame in pool.map(station_year, stations):
            sources.append(source)
            if frame is not None:
                grouped.setdefault(source['reserve'], []).append(frame)
    frame = pd.DataFrame(sources)
    frame.to_csv(DATA / f'manifest_{year}.csv', index=False)
    for reserve, parts in grouped.items():
        write_observations(ACCEPTED / f'{reserve}.{year}.csv.gz', parts)
    print(f'{year}: {len(stations)} station requests, {len(grouped)} reserves with authenticated records, '
          f'{frame.get("accepted", pd.Series(dtype=int)).sum():,.0f} accepted observations, '
          f'{frame.status.eq("failed").sum()} request failures', flush=True)


def combine_years():
    pieces = {}
    for path in sorted(ACCEPTED.glob('*.????.csv.gz')):
        reserve = path.name.split('.')[0]
        pieces.setdefault(reserve, []).append(pd.read_csv(path))
    for reserve, parts in pieces.items():
        write_observations(ACCEPTED / f'{reserve}.csv.gz', parts)


def write_observations(path, parts):
    out = path.with_suffix('.partial')
    pd.concat(parts, ignore_index=True).sort_values(['station', 'time']).to_csv(
        out, index=False, compression={'method': 'gzip', 'mtime': 0})
    out.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--years', nargs='+', type=int, default=list(YEARS))
    parser.add_argument('--download-workers', type=int, default=6)
    args = parser.parse_args()
    for folder in (RAW, ACCEPTED):
        folder.mkdir(parents=True, exist_ok=True)
    years = sorted(set(args.years))
    inventory = build_inventory(years)
    print(f'Provider inventory: {len(inventory)} water-quality station codes, '
          f'{inventory.nerr_site_id.nunique()} reserves', flush=True)
    for year in reversed(years):
        process_year(inventory, year, args.download_workers)
        combine_years()


if __name__ == '__main__':
    main()
