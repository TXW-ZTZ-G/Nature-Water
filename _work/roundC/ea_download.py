"""Download of Environment Agency Hydrology API dissolved-oxygen readings for the English replication.
Same discipline as the US river download (rivers/rivers_download.py): every request is recorded in a manifest
with URL, parameters, UTC time, HTTP status, record count (lines minus header), response bytes and SHA-256 of the stored file;
raw files go outside the project tree (_repro/data/ea_hydrology/); no oxygen value is parsed, screened, summarised or looked at
until the specification is hashed with its code. Generic client name, no project details, polite rate (1 s between
requests). Stops (exit 2) on HTTP 401/403/429 or any response asking for registration; the stop is written to the manifest.

Selection (frozen here, from metadata only): the DO station list (stations.json?observedProperty=dissolved-oxygen) is fetched
again and stored with its SHA-256; stations whose open span (dateOpened to dateClosed, or 2026-12-01 if open) covers at least two
full June-September seasons are selected (165 on 2026-12-01). For each, every DO measure in mg/L or % (15-minute instantaneous)
is requested for every June-September season from 2015 that overlaps the open span (partial seasons included; screening is the
specification's job), window 31 May 00:00 to 2 October 00:00 UTC. Timestamps served are UTC, which is local standard time (GMT)
in England; recorded in the manifest header note.
Usage: python roundC/ea_download.py [--dry-run]   (dry run: build the request list and print counts only)."""
import csv, datetime as dt, gzip, hashlib, io, json, sys, time, urllib.parse, urllib.request
from pathlib import Path

R = Path(__file__).resolve().parents[2]; RAW = R / '_repro/data/ea_hydrology'; (RAW / 'raw').mkdir(parents=True, exist_ok=True)
MAN = Path(__file__).parent / 'ea_manifest.csv'
BASE = 'https://environment.data.gov.uk/hydrology'
UA = {'User-Agent': 'generic-metadata-client/1.0'}
TODAY = dt.date(2026, 12, 1); LIMIT = 30000; SLEEP = 1.0


def get(url):
    req = urllib.request.Request(url, headers=UA)
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read() if hasattr(e, 'read') else b''


def d(v):
    v = v[0] if isinstance(v, list) else v
    return dt.date.fromisoformat(str(v)[:10]) if v else None


def metadata():
    out = {}
    for name, url in (('stations', f'{BASE}/id/stations.json?observedProperty=dissolved-oxygen&_limit=5000'),
                      ('measures', f'{BASE}/id/measures.json?observedProperty=dissolved-oxygen&_limit=10000')):
        st, body = get(url)
        assert st == 200, (name, st)
        f = RAW / f'metadata_{name}.json.gz'
        f.write_bytes(gzip.compress(body, mtime=0))
        out[name] = (json.loads(body)['items'], url, hashlib.sha256(body).hexdigest(), len(body))
        time.sleep(SLEEP)
    return out


def plan(meta):
    S, M = meta['stations'][0], meta['measures'][0]
    sel = []
    for s in S:
        o, c = d(s.get('dateOpened')), d(s.get('dateClosed')) or TODAY
        if not o:
            continue
        full = [y for y in range(o.year, c.year + 1) if o <= dt.date(y, 6, 1) and c >= dt.date(y, 9, 30)]
        if len(full) >= 2:
            seasons = [y for y in range(max(2015, o.year), min(2026, c.year) + 1) if o <= dt.date(y, 9, 30) and c >= dt.date(y, 6, 1)]
            sel.append((s['@id'], s.get('notation'), s.get('label'), o, c, seasons))
    sid = {x[0] for x in sel}
    meas = {}
    for m in M:
        st = m['station']['@id'] if isinstance(m['station'], dict) else m['station']
        if st in sid and m.get('unitName') in ('mg/L', '%') and m.get('period') == 900:
            meas.setdefault(st, []).append((m['notation'], m['unitName']))
    reqs = []
    for st, notation, label, o, c, seasons in sel:
        for mn, unit in sorted(meas.get(st, [])):
            for y in seasons:
                reqs.append(dict(station=notation, label=label, measure=mn, unit=unit, year=y, opened=str(o), closed=str(c)))
    return sel, reqs


def stored_metadata():
    """Resume: the plan is rebuilt from the stored metadata responses, whose SHA-256 must equal the manifest header's."""
    head = MAN.read_text(encoding='utf8').splitlines()[0]
    out = {}
    for name in ('stations', 'measures'):
        body = gzip.decompress((RAW / f'metadata_{name}.json.gz').read_bytes())
        h = hashlib.sha256(body).hexdigest()
        assert f'{name} ' in head and f'sha256 {h}' in head, f'stored {name} metadata does not match the manifest header'
        url = head.split(f'{name} ')[1].split(' sha256')[0]
        out[name] = (json.loads(body)['items'], url, h, len(body))
    return out


def resume():
    meta = stored_metadata()
    sel, reqs = plan(meta)
    lines = MAN.read_text(encoding='utf8').splitlines()
    done = list(csv.DictReader(lines[1:]))
    for r in done:                                                     # earlier rows: status 200 and file intact
        assert r['status'] == '200', r['order']
        q = reqs[int(r['order'])]
        assert (r['measure'], int(r['year'])) == (q['measure'], q['year']), r['order']
        assert hashlib.sha256((RAW / 'raw' / r['file']).read_bytes()).hexdigest() == r['file_sha256'], r['file']
    start = len(done)
    assert [int(r['order']) for r in done] == list(range(start))
    print('resume: verified', start, 'earlier rows and files; continuing from request', start, 'of', len(reqs))
    return meta, reqs, start


def main(dry, resuming=False):
    if resuming:
        meta, reqs, start = resume()
    else:
        meta = metadata()
        sel, reqs = plan(meta)
        start = 0
        print('stations selected', len(sel), '| with a mg/L or % series', len({r['station'] for r in reqs}), '| requests', len(reqs),
              '| seasons from 2015', sum(len(s[5]) for s in sel))
    return run(meta, reqs, start, dry)


def run(meta, reqs, start, dry):
    if dry:
        return 0
    cols = ['order', 'station', 'label', 'measure', 'unit', 'year', 'url', 'retrieved_utc', 'status', 'records', 'truncated',
            'response_bytes', 'response_sha256', 'file', 'file_sha256']
    with open(MAN, 'a' if start else 'w', newline='', encoding='utf8') as fh:   # resume appends after the verified rows
        w = csv.DictWriter(fh, fieldnames=cols)
        if not start:
            fh.write('# EA Hydrology API DO readings; timestamps served in UTC = GMT, local standard time in England. Metadata: '
                     + '; '.join(f"{k} {v[1]} sha256 {v[2]} bytes {v[3]}" for k, v in meta.items()) + '\n')
            w.writeheader()
        for i, q in enumerate(reqs):
            if i < start:
                continue
            params = {'mineq-date': f"{q['year']}-05-31", 'max-date': f"{q['year']}-10-02", '_limit': LIMIT}
            url = f"{BASE}/id/measures/{urllib.parse.quote(q['measure'])}/readings.csv?" + urllib.parse.urlencode(params)
            t = dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
            st, body = get(url)
            row = dict(order=i, station=q['station'], label=q['label'], measure=q['measure'], unit=q['unit'], year=q['year'], url=url,
                       retrieved_utc=t, status=st, records='', truncated='', response_bytes=len(body), response_sha256=hashlib.sha256(body).hexdigest(),
                       file='', file_sha256='')
            if st in (401, 403, 429) or b'register' in body[:2000].lower():
                row['status'] = f'{st} STOP'; w.writerow(row); fh.flush()
                print('STOPPED at request', i, 'status', st); return 2
            if st == 200:
                n = max(body.count(b'\n') - 1, 0)                    # lines minus header; no value is parsed
                f = RAW / 'raw' / f"{q['measure']}.{q['year']}.csv.gz"
                gz = gzip.compress(body, mtime=0); f.write_bytes(gz)
                row.update(records=n, truncated=int(n >= LIMIT), file=f.name, file_sha256=hashlib.sha256(gz).hexdigest())
            w.writerow(row); fh.flush()
            if i % 100 == 0:
                print('request', i, 'of', len(reqs), 'status', st)
            time.sleep(SLEEP)
    print('done; manifest', MAN)
    return 0


if __name__ == '__main__':
    sys.exit(main('--dry-run' in sys.argv, '--resume' in sys.argv))
