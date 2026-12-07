"""Feasibility probe for specification B (outcome-blind; counts and field population only).
Reports: query mechanics; per-state record counts for June-September 2023 (HEAD requests, headers only); for two sample states
(one summer each), field population: share of results/activities with a missing ActivityStartTime or time-zone code, share at
exactly 00:00:00 (a screening rule), time-zone codes, activity types, organisation counts. It computes NO hour-of-day
distribution and NO 12:00 share (the outcome of B). Also lists the files of the Fernandez et al. 2026 HydroShare release and
reads column headers only. Downloads go to _repro/data/wqp_probe/ (untrusted data; read as text only)."""
import io, json, sys, time, zipfile
from pathlib import Path
import pandas as pd, requests

R = Path(__file__).resolve().parents[2]; RAW = R / '_repro/data/wqp_probe'; RAW.mkdir(parents=True, exist_ok=True)
OUT = R / '_work/probes2/wqp_probe_result.json'
UA = {'User-Agent': 'research-replication/1.0'}; PAUSE = 2.0
URL = 'https://www.waterqualitydata.us/data/Result/search'
FIPS = {'Alabama': '01', 'Alaska': '02', 'Arizona': '04', 'Arkansas': '05', 'California': '06', 'Colorado': '08', 'Connecticut': '09',
        'Delaware': '10', 'District of Columbia': '11', 'Florida': '12', 'Georgia': '13', 'Hawaii': '15', 'Idaho': '16', 'Illinois': '17',
        'Indiana': '18', 'Iowa': '19', 'Kansas': '20', 'Kentucky': '21', 'Louisiana': '22', 'Maine': '23', 'Maryland': '24',
        'Massachusetts': '25', 'Michigan': '26', 'Minnesota': '27', 'Mississippi': '28', 'Missouri': '29', 'Montana': '30',
        'Nebraska': '31', 'Nevada': '32', 'New Hampshire': '33', 'New Jersey': '34', 'New Mexico': '35', 'New York': '36',
        'North Carolina': '37', 'North Dakota': '38', 'Ohio': '39', 'Oklahoma': '40', 'Oregon': '41', 'Pennsylvania': '42',
        'Rhode Island': '44', 'South Carolina': '45', 'South Dakota': '46', 'Tennessee': '47', 'Texas': '48', 'Utah': '49',
        'Vermont': '50', 'Virginia': '51', 'Washington': '53', 'West Virginia': '54', 'Wisconsin': '55', 'Wyoming': '56', 'Puerto Rico': '72'}
ABBR = {'al': 'Alabama', 'ak': 'Alaska', 'ca': 'California', 'ct': 'Connecticut', 'de': 'Delaware', 'fl': 'Florida', 'ga': 'Georgia',
        'la': 'Louisiana', 'me': 'Maine', 'md': 'Maryland', 'ma': 'Massachusetts', 'mi': 'Michigan', 'ms': 'Mississippi', 'nh': 'New Hampshire',
        'nj': 'New Jersey', 'ny': 'New York', 'nc': 'North Carolina', 'oh': 'Ohio', 'or': 'Oregon', 'pr': 'Puerto Rico', 'ri': 'Rhode Island',
        'sc': 'South Carolina', 'tx': 'Texas', 'va': 'Virginia', 'wa': 'Washington', 'wi': 'Wisconsin', 'mn': 'Minnesota', 'hi': 'Hawaii'}
BASE = dict(characteristicName='Dissolved oxygen (DO)', sampleMedia='Water')


def get(method, url, params, **kw):
    r = requests.request(method, url, params=params, headers=UA, timeout=600, **kw); time.sleep(PAUSE); return r


if __name__ == '__main__':
    res = {}
    rivers = set(pd.read_csv(R / '_work/rivers/river_sites.csv').state) - {'British Columbia'}
    reserves = {ABBR[s] for s in pd.read_csv(R / '_repro/data/validation_nerrs/station_locations.csv').state.dropna().str.lower().unique() if s in ABBR}
    states = sorted(rivers | reserves); res['states'] = states
    res['states_not_mapped'] = sorted(s for s in states if s not in FIPS)
    # 1. counts per state, June-September 2023 (headers only)
    counts = {}
    for s in states:
        if s not in FIPS:
            continue
        r = get('HEAD', URL, dict(BASE, statecode=f'US:{FIPS[s]}', startDateLo='06-01-2023', startDateHi='09-30-2023', mimeType='csv'))
        counts[s] = {k: int(v) for k, v in r.headers.items() if k.startswith('Total-')} if r.status_code == 200 else {'status': r.status_code}
        print(s, counts[s], flush=True)
    res['counts_jun_sep_2023'] = counts
    # 2. field population in two sample states, one summer (2023)
    pop = {}
    for s in ('Maryland', 'South Carolina'):
        f = RAW / f'wqp_DO_{FIPS[s]}_2023JJAS.zip'
        if not f.exists():
            r = get('GET', URL, dict(BASE, statecode=f'US:{FIPS[s]}', startDateLo='06-01-2023', startDateHi='09-30-2023', mimeType='csv', zip='yes'))
            r.raise_for_status(); f.write_bytes(r.content)
        with zipfile.ZipFile(f) as z:
            name = z.namelist()[0]; d = pd.read_csv(io.BytesIO(z.read(name)), dtype=str, low_memory=False)
        cols = {c: c for c in d.columns}
        tcol, zcol = 'ActivityStartTime/Time', 'ActivityStartTime/TimeZoneCode'
        act = d.drop_duplicates('ActivityIdentifier')
        q = lambda x, c: float(x[c].isna().mean()) if c in x else None
        pop[s] = dict(file=f.name, bytes=f.stat().st_size, results=len(d), activities=len(act), columns_present={c: c in cols for c in
                      (tcol, zcol, 'ActivityTypeCode', 'ActivityIdentifier', 'OrganizationIdentifier', 'ResultSampleFractionText',
                       'ResultMeasure/MeasureUnitCode', 'ActivityMediaName')},
                      share_missing_time_results=q(d, tcol), share_missing_tz_results=q(d, zcol),
                      share_missing_time_activities=q(act, tcol), share_missing_tz_activities=q(act, zcol),
                      share_midnight_activities=float((act[tcol] == '00:00:00').mean()) if tcol in act else None,
                      timezone_codes=act[zcol].fillna('<missing>').value_counts().to_dict() if zcol in act else None,
                      activity_types=act['ActivityTypeCode'].value_counts().head(12).to_dict(),
                      organisations=int(d['OrganizationIdentifier'].nunique()),
                      units=d['ResultMeasure/MeasureUnitCode'].fillna('<missing>').value_counts().head(6).to_dict(),
                      fractions=d['ResultSampleFractionText'].fillna('<missing>').value_counts().head(6).to_dict())
        print(s, json.dumps(pop[s], indent=1), flush=True)
    res['field_population_2023'] = pop
    # 3. organisation metadata endpoint: does it carry an organisation type?
    r = get('GET', 'https://www.waterqualitydata.us/data/Organization/search', dict(statecode='US:24', mimeType='csv'))
    res['organization_endpoint'] = dict(status=r.status_code, columns=(r.text.splitlines()[0].split(',') if r.status_code == 200 and r.text else None))
    print('organization endpoint', res['organization_endpoint'], flush=True)
    # 4. Fernandez et al. 2026 data release (HydroShare): file list
    r = get('GET', 'https://www.hydroshare.org/hsapi/resource/7ce85b47dbf74588a36f46b1b226c5a2/files/', None)
    res['hydroshare'] = dict(status=r.status_code, files=[(x.get('file_name') or x.get('url'), x.get('size'), x.get('content_type'))
                                                            for x in (r.json().get('results', []) if r.status_code == 200 else [])])
    print('hydroshare', json.dumps(res['hydroshare'], indent=1), flush=True)
    json.dump(res, open(OUT, 'w'), indent=1)
