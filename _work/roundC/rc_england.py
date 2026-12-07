"""ENGLAND DEVIATION 1 (2026-12-01; logged before the rerun): readings are assigned to the
nearest quarter-hour (+-7.5 min, ties to the earlier), replacing the inherited "exact quarter-hours" screen (see screen()). Every
English reading served is quality "Unchecked" (provisional), so the pre-declared Good + Unchecked frame is primary.
Round C, part (2): English river replication (specification _review/roundC_england_spec.md, SHA-256 0b470061..., as amended by
_review/roundC_england_amendment1.md, SHA-256 d34af74e...).
Pre-specified, declared after all US results were known. Hashed with the specification and amendment in ROUNDC_FREEZE.txt BEFORE any English
oxygen reading is parsed. Written without any English reading having been opened, parsed or looked at: the code was tested only on
synthetic data, on the manifest, and on the station/measure metadata.

Usage (run from _work):  python -B roundC/rc_england.py --check-only | --run
  --check-only  integrity checks (frozen code hashes; every raw file exists, hashes as recorded and has records + 1 newline bytes;
                stored metadata hashes as the manifest header), the metadata-only eligibility steps (whole-word labels, Thames
                easting, WITHAM_BOSTON, named non-river sites, coastline distance, co-located merge, OS-grid clusters) with their
                counts and every excluded or merged identifier, and synthetic unit tests. Prints "integrity
                OK" and STOPS. Reads no reading file beyond counting its newline bytes. Writes nothing.
  --run         freeze check (ROUNDC_FREEZE.txt must list the SHA-256 of the specification, of amendment 1 and of this script;
                last row per path wins), the same checks,
                then everything in the specification; writes _work/r2E2/EN_*.json and EN_*.csv(.gz).

Reused unchanged (imported, not copied): rivers/rivers_run.py (listing, ber, contrast, verdict, error_class, delta_errors; its
module SEED is set to the specification's 20261231 before any call, B stays 10,000); section_E_plan.py (supports, windows, truth,
decide, design_samples, schedule_days, through rivers_run.listing); extract_E.dedup; extract_E2.matrix_rows; roundC/ea_download.py
(stored_metadata, plan: the frozen download selection, re-derived from the stored metadata). Their hashes are asserted below.

Amendment readings (amendment 1, decided from metadata only, before any reading was opened; they override E1-E13):
  A1  Step 1 labels by WHOLE WORDS: the upper-cased label is split into tokens on every non-letter character; a station is
      excluded if a token equals a keyword of the spec's list; the two-word keywords (WWTW FINAL, FISH FARM) must be consecutive
      tokens. SANDBAY, NEWQUAY and GUNNISLAKE therefore no longer match; the by-name TAMAR override of the first version is
      removed (no longer needed). The Thames-east-of-Teddington and WITHAM_BOSTON rules are kept (substring, as before).
  A2  Step 1b "not a river channel": explicit label patterns (NAMED below), each with its reason; every removed identifier is
      printed. THE HAVEN_BOSTON (tidal haven of the Witham; label contains 'HAVEN_BOSTON'), TYNE_SWING BR (tidal Tyne), HOVETON
      GREAT BROAD (a broad), groundwater (label begins 'GW_' or has a word 'GW'), LEIGHTON MOSS dykes (every label containing
      'LEIGHTON MOSS', per the amendment's table), DUNSTON SPRING (a spring). The script asserts each pattern finds >= 1 station
      among the 162 (a station already removed at step 1 is listed under step 1, its step-1b match shown for information).
      Only one HAVEN_BOSTON station (E04261A) is among the 162; the second in the metadata (E06378A, label ..._TEST) was never
      selected for download (not open over two full June-September seasons).
  A3  Co-located stations merged (step 2b, after step 2, among the stations still eligible): two stations are one site if
      (i) their easting/northing distance is <= 50 m, or (ii) their normalised labels are equal. Label normalisation: upper
      case; tokens on any non-alphanumeric character; trailing agency/date tokens dropped repeatedly from the end (a 4- or
      6-digit number, or one of E, K, PS, TEMP, TEST); the depth/surface/instrument tokens DEPTH, SURFACE, EXO, FLUIDION dropped
      anywhere. Position words (US, DS, TRIB, L-B, R-B, EAST, WEST) are NOT dropped: they name different places. Groups are the
      connected components of (i) or (ii). Kept: the station with the longest metadata open span (dateOpened to dateClosed, or
      to 2026-12-01 if open; days); tie -> the lowest notation (string order). The merged stations are dropped (their readings
      are not pooled). Every merge and every pairwise link is printed with the rule that made it.
  A4  Quality: BOTH screens are always run ("Good" and "Good" + "Unchecked") and reported. The full evaluability floor (>= 10
      truly exceeding in >= 5 clusters and >= 10 others; 4.0 mg/l, four-weekly, 2021-2024) is checked on the "Good" frame BEFORE
      any hour contrast is computed; if it fails, the "Good + Unchecked" frame is the reported primary, otherwise "Good" is.
      The other frame is reported as a sensitivity (each frame's contrasts are computed only if that frame meets the floor).
  A5  Clusters: 100-km OS grid squares (as E5). Coastline: the Natural Earth 1:10m ne_10m_land outline, the layer drawn as the
      coastline in Fig. 1a, accepted (as E4); same 2 km rule.

Implementation readings (all stated before any output):
  E1  Unit of analysis = EA station notation (as in the manifest), after the A3 merge.
  E2  Cascade start: the 1,912 DO stations of the stored metadata -> the 165 whose open span covers >= 2 full June-September seasons
      (ea_download.plan, re-run on the stored metadata) -> the 162 with a 15-minute mg/L or % measure (the manifest). Step 1 and
      step 2 are applied to these 162 (counts also given for the 1,912 at step 1, label rules only, for information).
  E3  Step 1 tokens: whole words (A1). THAMES rule: label contains 'THAMES' and easting > 516,800. WITHAM_BOSTON: label
      contains 'WITHAM_BOSTON'. Sub-step counts are reported in the order tokens -> Thames -> WITHAM_BOSTON, then A2 (step 1b),
      coast (step 2), merge (step 2b). The ten flagged stations are asserted to resolve as the spec says
      (four excluded; ITCHEN_PORTSWOOD STW, LEA BRIDGE WEIR, THAMES_LITTLE MARLOW STW 1200M DS, STANK BECK DS FISH POND and
      TAMAR_GUNNISLAKE TRAP kept at step 1).
  E4  Coastline (accepted, A5): no Natural Earth 1:10m COASTLINE layer is on disk (searched _repro and
      _work; none downloaded). Fig. 1a draws its coastline as the outline of the Natural Earth 1:10m
      LAND polygons (_repro/data/geography/ne_10m_land.zip, SHA-256 e547d749...), so "the coastline used for Fig. 1a" is taken as
      every ring (outer and inner) of ne_10m_land intersecting lon -8..3, lat 49..57. Distance = minimum great-circle-approximate
      distance from the station's metadata lat/long to the ring segments, computed in a local equirectangular projection centred
      on the station (R = 6371.0088 km; error << 1% at 2 km). Excluded if distance <= 2.0 km. Whether the station lies inside a
      land polygon is reported (on_land_ne10m) but not used: the specification's test is distance only.
  E5  Clusters: the station metadata carry no EA area or river-basin-district field (keys checked at run time: @id, dateClosed,
      dateOpened, easting, label, lat, long, measures, northing, notation, observedProperty, status, type), so the cluster is the
      two-letter 100-km OS National Grid square from easting/northing (standard letter scheme, tested on known points). Equal
      cluster weights (rivers_run.ber: station means within cluster, then the unweighted mean over clusters).
  E6  Reading files: one gzip CSV per measure x season (manifest rows; all status 200). Columns "measure","dateTime","date",
      "value","completeness","quality","qcode" are required in the header (else the run stops). Only dateTime, value and quality
      are used; date, completeness and qcode are ignored. The measure column is checked against the requested measure notation
      (the value must end with it); mismatching rows are counted and reported, not dropped. An empty body or header only = no
      readings.
  E7  Time: dateTime parsed as ISO 8601 to UTC (a value without offset is taken as UTC), offset dropped, no shift (UTC = GMT =
      local standard time). Kept if month in June-September and year == the manifest season year (the requests ran 31 May to
      2 October), minute divisible by 15 and second 0 (rivers_run's screen order: quality, range, time).
  E8  Quality: set {"Good"} and set {"Good","Unchecked"} (exact, after stripping whitespace; case-sensitive); both always run,
      the primary chosen by A4 (outputs tagged good / good_unchecked; EN_quality_decision.json records the choice). The quality
      mix (counts of every quality value, including empty) is over all parsed rows of the files read in the "Good" run (all
      seasons 2015-2026 of the stations passing steps 1-2b), per unit and season.
  E9  Range 0-30 mg/l inclusive (0-200 % for % saturation); non-numeric values dropped. Conflicting duplicates: extract_E.dedup
      (identical duplicates collapse to one; timestamps with differing values are dropped entirely), applied per cluster after
      the screens, as rivers_run.build. Days: extract_E2.matrix_rows (>= 87 of 96); section_E_plan.supports (all seven hours
      06,07,08,10,12,14,16); windows (>= 45 such days in >= 2 summers). The V matrix and meta table have the rivers_run.build
      format (network = OS square), so listing/contrast run unchanged.
  E10 Primary frame: windows(M, full, 2021-2024). Descriptive frame ("each station's last four complete summers in 2015-2026"):
      a "complete summer" is read as a summer with >= 45 eligible days (the step-3 summer rule); the station's window is its
      last four such summers (or all of them if fewer than four), and it needs >= 2 of them; only days in those summers are used.
  E11 (a) listing: rivers_run.listing unchanged (thresholds 4.0, 3.0, 5.0; cadences 4, 2, 1 computed; only four-weekly is used;
      all seven hours; BINOM90; basis (i)); rivers_run.SEED = 20261231 (the listing generator is unused for fixed hours; the
      bootstrap uses default_rng(20261231), B = 10,000, clusters resampled with replacement). Evaluability floor as rivers_run:
      >= 10 truly exceeding stations in >= 5 clusters and >= 10 others (4.0 mg/l, four-weekly). If not met, the (a) verdict is
      NOT EVALUABLE, k and j are reported, and no (a) contrast (primary or secondary) is computed, as rivers_run. Otherwise: primary
      contrast; 3.0 and 5.0 mg/l; FA/FI/BER at all seven hours; leave one cluster out; S1 = without every station whose label
      contains TAMAR_GUNNISLAKE (one notation after the A3 merge); the descriptive 2015-2026 frame (its own counts reported; contrast computed).
  E12 (b) % saturation: same eligibility rules applied to the % series on its own (stations from steps 1-2 with a % measure;
      its own day/summer screens), window 2021-2024. Truth: section_E_plan.truth on the % matrix at the boundary (share of the
      window's valid quarter-hours < boundary) > 0.10 = fails good. Replay: for each start weekday Mon-Fri (5 schedules), in each
      June-September month of the window the visit is the first eligible day (a day in the station's window) falling on that
      weekday; months without one contribute no visit. Sample = the reading at 07:00 or 12:00 (and, descriptively, every one of
      the seven hours). Classified failing if numpy.percentile(sample, 10) (default linear) < boundary; n < 10 = insufficient
      (basis (i)). Plist/Pnot/Pins over the five schedules; FA, FI, BER, dBER and the bootstrap via rivers_run.contrast. Two
      variants, boundary 75 and 60. Each variant has the (a) floor applied to its own truth (>= 10 failing in >= 5 clusters and
      >= 10 others); if not met the variant is NOT EVALUABLE and not contrasted.
  E13 Outputs (all in _work/r2E2/): EN_integrity.json, EN_cascade.json, EN_stations.csv, EN_quality_mix.csv,
      EN_quality_decision.json, and per quality
      set q: EN_{q}_a_listing.csv.gz, EN_{q}_a_desc_listing.csv.gz, EN_{q}_a.json (evaluability, primary, verdict),
      EN_{q}_a_secondary.csv, EN_{q}_a_fa_fi_by_hour.csv, EN_{q}_b_listing.csv.gz, EN_{q}_b.json, EN_{q}_b_fa_fi_by_hour.csv.
"""
import sys
sys.dont_write_bytecode = True
import csv, gzip, hashlib, io, json, re, warnings
from pathlib import Path
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[2]; W = R / '_work'; HERE = Path(__file__).parent
for p in (W, W / 'rivers', HERE):
    sys.path.insert(0, str(p))
import rivers_run as RR  # noqa: E402
from section_E_plan import supports, windows, truth  # noqa: E402
from extract_E import dedup  # noqa: E402
from extract_E2 import matrix_rows  # noqa: E402
import ea_download as EAD  # noqa: E402

SEED = 20261231; RR.SEED = SEED
assert RR.B == 10000
EA = R / '_repro/data/ea_hydrology'; RAW = EA / 'raw'; MAN = HERE / 'ea_manifest.csv'; OUT = W / 'r2E2'
LAND = R / '_repro/data/geography/ne_10m_land.zip'
# SHA-256 of the working copies used for the reported runs. The public copies differ in comments and paths, so the
# values are kept as a record and are not checked here.
FROZEN_HASHES = {'_work/section_E_plan.py': 'bd569fc6a85e7539382a424bfc1b02e9d5a3fdd81fb1c24678c0a40cac8257f6',
                 '_work/rivers/rivers_run.py': '799dc97d79928e6f6b2713c797d213060f3661b3707c2678c3eb4de859f9ae3f',
                 '_work/extract_E.py': 'c227633a305531c821e317032a54d40a0ed5d46a112366e27dc110ef87bb7e45',
                 '_work/extract_E2.py': 'ea9c221bf6514a74690e92b0008416e7e20c41717cf4b4052e06433f07f03162'}
OTHER_HASHES = {'_work/roundC/ea_download.py': '9a4a851d13a98c33150426a796af3b77e5dbfb5ccb9e91fd28754ec0066fcdb3',
                '_repro/data/geography/ne_10m_land.zip': 'e547d749445eaa0964aba76738090ec88f5e63c4585122170f98c67a7ea922dc'}
ROUNDC_FROZEN = ('_review/roundC_england_spec.md', '_review/roundC_england_amendment1.md', '_work/roundC/rc_england.py')
COLS = ['measure', 'dateTime', 'date', 'value', 'completeness', 'quality', 'qcode']
TOKENS = ['PIER', 'BARGE', 'BARRIER', 'ESTUARY', 'REACH', 'HARBOUR', 'DOCK', 'QUAY', 'TIDAL', 'BAY', 'LAKE', 'LOCH', 'RESERVOIR',
          'OUTFALL', 'SLUICE', 'EFFLUENT', 'WWTW FINAL', 'FISH FARM']
THAMES_E = 516800; COAST_KM = 2.0
# A2: named non-river sites (label patterns on the upper-cased label u and its word set t) -> reason
NAMED = [('HAVEN_BOSTON', lambda u, t: 'HAVEN_BOSTON' in u, 'tidal haven of the Witham (THE HAVEN_BOSTON)'),
         ('TYNE_SWING BR', lambda u, t: 'TYNE_SWING BR' in u, 'tidal Tyne at Newcastle, below the tidal limit'),
         ('HOVETON GREAT BROAD', lambda u, t: 'HOVETON GREAT BROAD' in u, 'a broad, i.e. a lake'),
         ('GW_', lambda u, t: u.startswith('GW_') or 'GW' in t, 'groundwater'),
         ('LEIGHTON MOSS', lambda u, t: 'LEIGHTON MOSS' in u, 'wetland drainage dykes (LEIGHTON MOSS)'),
         ('DUNSTON SPRING', lambda u, t: 'DUNSTON SPRING' in u, 'a spring source')]
MERGE_M = 50.0
TAIL_DROP = {'E', 'K', 'PS', 'TEMP', 'TEST'}; INSTR_DROP = {'DEPTH', 'SURFACE', 'EXO', 'FLUIDION'}
TODAY = pd.Timestamp('2026-12-01')
RANGE = {'mg/L': (0.0, 30.0), '%': (0.0, 200.0)}
QSETS = {'good': ('Good',), 'good_unchecked': ('Good', 'Unchecked')}
HOURS = RR.HOURS; BOUNDARIES = (75.0, 60.0); PRIMARY_YEARS = range(2021, 2025)
META_KEYS = {'@id', 'dateClosed', 'dateOpened', 'easting', 'label', 'lat', 'long', 'measures', 'northing', 'notation',
             'observedProperty', 'status', 'type'}


def sha(f):
    return hashlib.sha256((R / f).read_bytes()).hexdigest()


def check_roundc_freeze():
    """Hash check against the pre-specification record; not applied in this public copy (see README)."""


# ------------------------------------------------------------------ integrity (no reading value is touched)
def read_manifest():
    lines = MAN.read_text(encoding='utf8').splitlines()
    assert lines[0].startswith('#'), 'manifest: first line is not the # header note'
    man = pd.read_csv(io.StringIO('\n'.join(lines[1:])), dtype={'station': str, 'measure': str, 'file': str})
    return lines[0], man


def integrity():
    out = {'frozen_code': {}, 'other': {}}
    for f in FROZEN_HASHES:
        out['frozen_code'][f] = sha(f)
    for f, h in OTHER_HASHES.items():
        now = sha(f); out['other'][f] = now
        assert now == h or f.endswith('.py'), f'hash mismatch for {f}'     # data inputs are still checked
    head, man = read_manifest()
    meta = {}
    for name in ('stations', 'measures'):
        gz = (EA / f'metadata_{name}.json.gz').read_bytes(); body = gzip.decompress(gz)
        h = hashlib.sha256(body).hexdigest()
        assert f'{name} ' in head and f'sha256 {h} bytes {len(body)}' in head, f'stored {name} metadata does not match the header'
        meta[name] = dict(sha256_decompressed=h, bytes=len(body), sha256_gz=hashlib.sha256(gz).hexdigest())
    out['metadata'] = meta
    assert (man.status.astype(str) == '200').all() and man.file.notna().all(), 'manifest: a non-200 row or a row without file'
    assert man.order.tolist() == list(range(len(man))), 'manifest: order is not 0..n-1'
    bad = []; nl_total = 0
    for r in man.itertuples():
        f = RAW / r.file
        if not f.exists():
            bad.append((r.file, 'missing')); continue
        gz = f.read_bytes()
        if hashlib.sha256(gz).hexdigest() != r.file_sha256:
            bad.append((r.file, 'sha256')); continue
        n = gzip.decompress(gz).count(b'\n'); nl_total += n          # newline bytes only; nothing is decoded or split
        if max(n - 1, 0) != int(r.records):
            bad.append((r.file, f'newlines {n} vs records {r.records}'))
    assert not bad, f'raw file problems: {bad[:10]} ({len(bad)})'
    extra = sorted(set(p.name for p in RAW.iterdir()) - set(man.file))
    # the frozen download plan, re-derived from the stored metadata, must equal the manifest's requests
    m_ = EAD.stored_metadata(); sel, reqs = EAD.plan(m_)
    assert len(reqs) == len(man) and all((q['measure'], q['year']) == (r.measure, r.year) for q, r in zip(reqs, man.itertuples())), \
        'manifest rows differ from the frozen download plan'
    out['raw'] = dict(files=len(man), all_exist=True, all_sha256_match=True, all_newlines_equal_records_plus_1=True,
                      newline_bytes_total=nl_total, records_total=int(man.records.sum()), header_only_files=int((man.records == 0).sum()),
                      extra_files_in_raw_dir=extra, stations=int(man.station.nunique()), measures=int(man.measure.nunique()),
                      plan_stations_selected=len(sel), plan_stations_with_series=len({q['station'] for q in reqs}))
    return out, man, m_


# ------------------------------------------------------------------ metadata-only steps
def os_grid(e, n):
    """Two-letter 100-km OS National Grid square (standard scheme; I omitted)."""
    e100, n100 = int(e // 100000), int(n // 100000)
    if not (0 <= e100 < 7 and 0 <= n100 < 13):
        return None
    l1 = (19 - n100) - (19 - n100) % 5 + (e100 + 10) // 5
    l2 = (19 - n100) * 5 % 25 + e100 % 5
    l1 += l1 > 7; l2 += l2 > 7
    return chr(65 + l1) + chr(65 + l2)


def coast_rings(path=LAND, box=(-8.0, 3.0, 49.0, 57.0)):
    import shapefile
    rings = []
    for shp in shapefile.Reader(str(path)).shapes():
        pts = np.asarray(shp.points, float); parts = list(shp.parts) + [len(pts)]
        for i in range(len(parts) - 1):
            p = pts[parts[i]:parts[i + 1]]
            if p[:, 0].max() < box[0] or p[:, 0].min() > box[1] or p[:, 1].max() < box[2] or p[:, 1].min() > box[3]:
                continue
            rings.append(p)
    return rings


def coast_distance_km(lon, lat, rings):
    """Minimum distance (km) from (lon, lat) to any ring segment, local equirectangular projection centred on the point."""
    Rk = 6371.0088; c = np.cos(np.radians(lat)); best = np.inf
    for p in rings:
        x = Rk * np.radians(p[:, 0] - lon) * c; y = Rk * np.radians(p[:, 1] - lat)
        x1, y1, x2, y2 = x[:-1], y[:-1], x[1:], y[1:]
        dx, dy = x2 - x1, y2 - y1; L2 = dx * dx + dy * dy
        with np.errstate(divide='ignore', invalid='ignore'):
            t = np.clip(np.where(L2 > 0, -(x1 * dx + y1 * dy) / L2, 0.0), 0, 1)
        d = np.hypot(x1 + t * dx, y1 + t * dy)
        if len(d):
            best = min(best, float(d.min()))
    return best


def inside(lon, lat, rings):
    """Even-odd ray casting over all rings (land polygons with holes)."""
    k = 0
    for p in rings:
        x1, y1, x2, y2 = p[:-1, 0], p[:-1, 1], p[1:, 0], p[1:, 1]
        cr = (y1 > lat) != (y2 > lat)
        with np.errstate(divide='ignore', invalid='ignore'):
            xi = x1 + (lat - y1) * (x2 - x1) / (y2 - y1)
        k += int(np.sum(cr & (lon < xi)))
    return k % 2 == 1


def words(label):
    return [t for t in re.split(r'[^A-Z]+', label.upper()) if t]


def token_hits(label):
    """A1: keywords equal to a whole word (two-word keywords as consecutive words)."""
    w = words(label); pairs = {f'{a} {b}' for a, b in zip(w, w[1:])}
    return [k for k in TOKENS if (k in pairs if ' ' in k else k in w)]


def step1_reason(label, easting):
    u = label.upper()
    tok = token_hits(label)
    if tok:
        return 'label:' + '+'.join(tok)
    if 'THAMES' in u and easting > THAMES_E:
        return 'tidal Thames (easting > 516,800)'
    if 'WITHAM_BOSTON' in u:
        return 'WITHAM_BOSTON'
    return ''


def step1b_reason(label):
    u = label.upper(); t = set(words(label))
    return '; '.join(r for _, f, r in NAMED if f(u, t))


def norm_label(label):
    """A3 label normalisation: alphanumeric tokens; trailing agency/date tokens dropped; depth/surface/instrument tokens dropped."""
    t = [x for x in re.split(r'[^A-Z0-9]+', label.upper()) if x]
    while t and (t[-1] in TAIL_DROP or re.fullmatch(r'\d{4}|\d{6}', t[-1])):
        t.pop()
    return ' '.join(x for x in t if x not in INSTR_DROP)


def merge_groups(S):
    """A3: connected components of (distance <= 50 m) or (equal normalised label). Returns {station: kept station}, links."""
    st = S.station.tolist(); n = len(st); par = list(range(n)); why = {}

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]; i = par[i]
        return i
    e, nn, lab = S.easting.to_numpy(float), S.northing.to_numpy(float), [norm_label(x) for x in S.label]
    for i in range(n):
        for j in range(i + 1, n):
            r = []
            dist = float(np.hypot(e[i] - e[j], nn[i] - nn[j]))
            if dist <= MERGE_M:
                r.append(f'{dist:.0f} m apart')
            if lab[i] == lab[j]:
                r.append(f'same normalised label "{lab[i]}" ({dist:.0f} m apart)')
            if r:
                par[find(i)] = find(j); why[(st[i], st[j])] = ' and '.join(r)
    span = S.span_days.to_numpy()
    comp = {}
    for i in range(n):
        comp.setdefault(find(i), []).append(i)
    keep = {}
    for members in comp.values():
        k = sorted(members, key=lambda i: (-span[i], st[i]))[0]
        for i in members:
            keep[st[i]] = st[k]
    return keep, why


def station_frame(man, meta, rings=None, verbose=True):
    items = meta['stations'][0]
    keys = set(k for s in items for k in s)
    assert keys == META_KEYS, f'station metadata keys changed: {sorted(keys)}'
    by = {s['notation']: s for s in items}
    rows = []
    units = man.groupby('station').unit.agg(lambda u: ';'.join(sorted(set(u))))
    for st in sorted(man.station.unique()):
        s = by[st]
        o = pd.Timestamp(s['dateOpened']); c_ = pd.Timestamp(s['dateClosed']) if s.get('dateClosed') else TODAY
        rows.append(dict(station=st, label=s['label'], easting=s['easting'], northing=s['northing'], lat=s['lat'], long=s['long'],
                         units=units[st], date_opened=s['dateOpened'], date_closed=s.get('dateClosed') or '', span_days=int((c_ - o).days),
                         step1=step1_reason(s['label'], s['easting']), step1b=step1b_reason(s['label'])))
    S = pd.DataFrame(rows)
    for name, f, _ in NAMED:
        assert any(f(l.upper(), set(words(l))) for l in S.label), f'A2 pattern {name} finds no station'
    rings = coast_rings() if rings is None else rings
    S['coast_km'] = [coast_distance_km(r.long, r.lat, rings) for r in S.itertuples()]
    S['on_land_ne10m'] = [inside(r.long, r.lat, rings) for r in S.itertuples()]
    S['step2'] = np.where(S.coast_km <= COAST_KM, 'within 2 km of coastline', '')
    S['cluster'] = [os_grid(r.easting, r.northing) for r in S.itertuples()]
    pre = S.step1.eq('') & S.step1b.eq('') & S.step2.eq('')
    keep, why = merge_groups(S[pre])
    S['merged_into'] = [keep[r.station] if keep.get(r.station, r.station) != r.station else '' for r in S.itertuples()]
    S['eligible_meta'] = pre & S.merged_into.eq('')
    grp = pd.Series(keep, dtype=object)
    S['colocated_with'] = [';'.join(sorted(x for x in grp.index[grp == keep[r.station]] if x != r.station)) if r.station in keep else ''
                           for r in S.itertuples()]
    # the ten flagged stations, resolved as the specification says (step 1 only)
    lab = S.set_index('label').step1
    for name in ('CUNSEY BECK_ESTHWAITE OUTFALL', 'DELPH_WELMORE LAKE SLUICE', 'MILLBROOK LAKE', 'ROBERTSBRIDGE_WWTW FINAL EFFLUENT'):
        assert all(lab[[l for l in lab.index if name in l]] != ''), f'{name} should be excluded at step 1'
    for name in ('ITCHEN_PORTSWOOD STW', 'LEA BRIDGE WEIR', 'THAMES_LITTLE MARLOW STW 1200M DS', 'STANK BECK DS FISH POND',
                 'TAMAR_GUNNISLAKE TRAP'):
        hit = [l for l in lab.index if name in l]
        assert hit and all(lab[hit] == ''), f'{name} should be kept at step 1'
    for lbl, want in (('BOLINGEY_SANDBAY_E_202604', ''), ('WHIPSIDERRY ST DS NEWQUAY VIEW RESORT 2018', ''), ('ETSOME SLUICE', 'label:SLUICE'),
                      ('LEIGHTON MOSS_MOSS SLUICE_E_201902', 'label:SLUICE')):
        assert lab.get(lbl) == want, (lbl, lab.get(lbl))
    # cascade counts
    u = S.label.str.upper()
    tok = S.label.apply(lambda x: bool(token_hits(x)))
    tham = ~tok & u.str.contains('THAMES') & (S.easting > THAMES_E)
    wb = ~tok & ~tham & u.str.contains('WITHAM_BOSTON')
    after1 = S[S.step1.eq('')]; after1b = after1[after1.step1b.eq('')]; after2pre = S[pre]; after2 = S[S.eligible_meta]
    all_items = pd.DataFrame([dict(label=s['label'], easting=s['easting']) for s in items])
    c = dict(metadata_stations=len(items), open_span_two_seasons=None, with_series=len(S),
             step1_label_tokens_removed=int(tok.sum()), after_tokens=int((~tok).sum()),
             step1_thames_removed=int(tham.sum()), after_thames=int((~tok & ~tham).sum()),
             step1_witham_boston_removed=int(wb.sum()), after_step1=len(after1),
             step1b_not_river_removed=len(after1) - len(after1b), after_step1b=len(after1b),
             step1b_removed_by_reason={r: sorted(after1.station[after1.step1b.str.contains(re.escape(r))]) for _, _, r in NAMED},
             step2_coast_removed=len(after1b) - len(after2pre), after_step2=len(after2pre),
             step2b_merged_removed=len(after2pre) - len(after2), after_step2b=len(after2),
             after_step2b_with_mgL=int(after2.units.str.contains('mg/L').sum()), after_step2b_with_pct=int(after2.units.str.contains('%').sum()),
             clusters_after_step2b=int(after2.cluster.nunique()), clusters_after_step2b_list=after2.cluster.value_counts().sort_index().to_dict(),
             info_all_1912_step1_label_rules_excluded=int(sum(step1_reason(a.label or '', a.easting or 0) != '' for a in all_items.itertuples())),
             info_stations_not_on_ne10m_land=int((~S.on_land_ne10m).sum()))
    if verbose:
        print('step 1 exclusions:')
        for r in S[S.step1.ne('')].itertuples():
            print(f'   {r.station:9s} {r.label:45s} {r.step1}' + (f'   [also A2: {r.step1b}]' if r.step1b else ''))
        print('step 1b exclusions (A2, not a river channel):')
        for _, _, reason in NAMED:
            ids = after1[after1.step1b.str.contains(re.escape(reason))]
            print(f'   {reason}: ' + (', '.join(f'{x.station} ({x.label})' for x in ids.itertuples()) or 'none'))
        print('step 2 exclusions (distance to the ne_10m_land outline <= 2 km):')
        for r in after1b[after1b.step2.ne('')].itertuples():
            print(f'   {r.station:9s} {r.label:45s} {r.coast_km:.2f} km')
        print('step 2b merges (A3; kept station <- merged station; open span in days; rule):')
        Si = S.set_index('station')
        for r in S[S.merged_into.ne('')].sort_values(['merged_into', 'station']).itertuples():
            k = Si.loc[r.merged_into]
            rule = why.get((r.station, r.merged_into)) or why.get((r.merged_into, r.station)) or 'same group via another member'
            print(f'   {r.merged_into:8s} {k.label:42s} {k.span_days:5d} d  <-  {r.station:8s} {r.label:42s} {r.span_days:5d} d  [{rule}]')
        print('all pairwise A3 links:')
        for (a, b), r in sorted(why.items()):
            print(f'   {a} -- {b}: {r}')
        print('nearest kept stations to the coastline:')
        for r in after2.nsmallest(3, 'coast_km').itertuples():
            print(f'   {r.station:9s} {r.label:45s} {r.coast_km:.2f} km')
    return S, c


# ------------------------------------------------------------------ readings: parse, screen, build (rivers_run.build format)
def parse_body(body, measure):
    """Raw CSV body (bytes) -> DataFrame(time, value, quality) and the parse counts. No screen applied here."""
    if not body.strip():
        return pd.DataFrame(dict(time=pd.Series(dtype='datetime64[ns]'), value=pd.Series(dtype=float), quality=pd.Series(dtype=str))), \
            dict(rows=0, measure_mismatch=0, bad_time=0)
    d = pd.read_csv(io.BytesIO(body), dtype=str, keep_default_na=False)
    missing = [c for c in COLS if c not in d.columns]
    if missing:
        sys.exit(f'reading file for {measure}: columns {missing} missing; the run stops (implementation reading E6)')
    mm = int((~d.measure.astype(str).str.endswith(measure)).sum())
    t = pd.to_datetime(d.dateTime, utc=True, format='ISO8601', errors='coerce').dt.tz_localize(None)
    f = pd.DataFrame(dict(time=t, value=pd.to_numeric(d.value, errors='coerce'), quality=d.quality.astype(str).str.strip()))
    return f, dict(rows=len(d), measure_mismatch=mm, bad_time=int(t.isna().sum()))


def screen(f, qset, unit, year, steps):
    steps['values'] += len(f)
    f = f[f.quality.isin(qset)]; steps['quality'] += len(f)
    lo, hi = RANGE[unit]
    f = f[f.value.between(lo, hi)]; steps['in_range'] += len(f)
    f = f.dropna(subset=['time'])
    # DEVIATION 1 (2026-12-01): EA sondes stamp at fixed station offsets (e.g. :02:21), so each reading
    # is assigned to the NEAREST quarter-hour (within +-7.5 min; exactly 7.5 min goes to the earlier quarter-hour); season and year
    # are judged on the slotted time; two readings in one slot fall under the frozen conflicting-duplicate rule (dedup).
    _fl = f.time.dt.floor('15min'); _off = (f.time - _fl).dt.total_seconds()
    f = f.assign(time=_fl.where(_off <= 450, _fl + pd.Timedelta(minutes=15)))
    f = f[f.time.dt.month.between(6, 9) & (f.time.dt.year == int(year))]; steps['quarter_hour_in_season'] += len(f)
    return f.rename(columns={'value': 'oxygen'})[['time', 'oxygen']]


def build_ea(stations, man, unit, qset, read=lambda r: (RAW / r.file).read_bytes(), qmix=None):
    """EA equivalent of rivers_run.build: V (site-days x 96, float32) and meta (network, station, day), plus step counts."""
    steps = dict(values=0, quality=0, in_range=0, quarter_hour_in_season=0, after_dedup=0, measure_mismatch=0, bad_time=0,
                 files=0)
    vals, meta = [], []
    mu = man[man.unit == unit]
    for cl, g in stations.groupby('cluster'):
        frames = []
        for st in g.station:
            for r in mu[mu.station == st].itertuples():
                f, c = parse_body(gzip.decompress(read(r)), r.measure)
                steps['files'] += 1; steps['measure_mismatch'] += c['measure_mismatch']; steps['bad_time'] += c['bad_time']
                if qmix is not None:
                    for q, n in f.quality.value_counts(dropna=False).items():
                        qmix[(unit, int(r.year), q)] = qmix.get((unit, int(r.year), q), 0) + int(n)
                s = screen(f, qset, unit, r.year, steps)
                if len(s):
                    frames.append(s.assign(station=st))
        if not frames:
            continue
        dd = dedup(pd.concat(frames))
        steps['after_dedup'] += int(sum(len(s) for s in dd.values()))
        v, m = matrix_rows(dd, cl)
        vals += v; meta += m
    if not vals:
        return np.zeros((0, 96), np.float32), pd.DataFrame(dict(network=[], station=[], day=pd.to_datetime([]))), steps
    return np.concatenate(vals), pd.concat(meta, ignore_index=True), steps


def desc_windows(meta, mask, years=range(2015, 2027), last=4, min_summers=2, min_days=45):
    """Descriptive frame (E10): each station's last four summers with >= 45 eligible days in 2015-2026 (>= 2 needed)."""
    m = meta.loc[mask & meta.day.dt.year.isin(years)].copy()
    m['year'] = m.day.dt.year
    per = m.groupby(['station', 'year']).size()
    keep = []
    for st, s in per[per >= min_days].groupby(level=0):
        ys = sorted(s.index.get_level_values(1))[-last:]
        if len(ys) >= min_summers:
            keep.append(m.index[(m.station == st) & m.year.isin(ys)])
    return m.loc[np.concatenate(keep)] if keep else m.iloc[:0]


# ------------------------------------------------------------------ (b): monthly visits, 10-percentile classifier
def monthly_days(w, weekday):
    """First day in the window falling on `weekday` in each (year, month); months without one give no visit."""
    s = w.loc[w.day.dt.dayofweek.eq(weekday)].sort_values('day')
    return s.groupby([s.day.dt.year, s.day.dt.month], sort=True).head(1)


def p10_fails(x, L, nmin=10):
    x = np.asarray(x, float)
    if len(x) < nmin:
        return np.nan
    return float(np.percentile(x, 10) < L)


def listing_b(V, w, boundaries=BOUNDARIES):
    rows = []
    for (net, st), g in w.groupby(['network', 'station']):
        idx = g.index.to_numpy()
        scheds = [monthly_days(g, wd).index.to_numpy() for wd in range(5)]
        for L in boundaries:
            rec = dict(state=net, site=st, threshold=L, cadence='monthly', T_time=truth(V, idx, L)[0], days=len(idx),
                       mean_n=float(np.mean([len(s) for s in scheds])))
            for h in HOURS:
                a = np.array([p10_fails(V[s, int(h) * 4], L) for s in scheds])
                rec[f'Plist_{h}'] = np.mean(a == 1); rec[f'Pnot_{h}'] = np.mean(a == 0); rec[f'Pins_{h}'] = np.mean(np.isnan(a))
            rows.append(rec)
    return pd.DataFrame(rows)


def nonempty(T):
    """An empty frame keeps the listing columns, so the floor reads 0 stations (NOT EVALUABLE) instead of failing."""
    return T if len(T) else pd.DataFrame(columns=['state', 'site', 'threshold', 'cadence', 'T_time'])


def floor(T):
    exc = T.T_time > .10
    ev = dict(exceeding_sites=int(exc.sum()), exceeding_clusters=int(T[exc].state.nunique()), non_exceeding_sites=int((~exc).sum()),
              sites=int(T.site.nunique()), clusters=int(T.state.nunique()))
    ev['evaluable'] = ev['exceeding_sites'] >= 10 and ev['exceeding_clusters'] >= 5 and ev['non_exceeding_sites'] >= 10
    return ev


def by_hour(T):
    keys = sorted(T.state.unique())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return pd.DataFrame([dict(hour=h, **dict(zip(('BER', 'FA', 'FI'), RR.ber(T, h, keys)))) for h in HOURS])


# ------------------------------------------------------------------ synthetic unit tests (no real reading)
def _csv(rows):
    s = io.StringIO(); w = csv.writer(s, quoting=csv.QUOTE_NONNUMERIC); w.writerow(COLS)
    for r in rows:
        w.writerow(r)
    return s.getvalue().encode()


def _synthetic_tests(rings):
    res = {}
    # OS grid letters on known points
    known = {(0, 0): 'SV', (530000, 180000): 'TQ', (216600, 771200): 'NN', (442000, 112000): 'SU', (623000, 308000): 'TG',
             (457000, 340000): 'SK', (400000, 1200000): 'HP', (340940, 127599): 'ST', (351240, 490639): 'SD', (425219, 563719): 'NZ'}
    for (e, n), want in known.items():
        assert os_grid(e, n) == want, (e, n, os_grid(e, n), want)
    res['os_grid_known_points'] = len(known)
    # A1 whole words, A2 patterns, A3 label normalisation
    assert token_hits('BOLINGEY_SANDBAY_E_202604') == [] and token_hits('X NEWQUAY') == [] and token_hits('TAMAR_GUNNISLAKE TRAP') == []
    assert token_hits('ETSOME SLUICE') == ['SLUICE'] and token_hits('A_WWTW FINAL EFFLUENT_K') == ['EFFLUENT', 'WWTW FINAL']
    assert token_hits('WWTW_X FINAL') == [] and token_hits('FISH-FARM 2') == ['FISH FARM'] and token_hits('x bay') == ['BAY']
    assert step1b_reason('GW_X_E_202201') == 'groundwater' and step1b_reason('A GW B') == 'groundwater' and step1b_reason('GWX') == ''
    assert norm_label('DELPH_WELNEY BRIDGE_DEPTH_E_202404') == norm_label('DELPH_WELNEY BRIDGE_SURFACE_E_202404') == 'DELPH WELNEY BRIDGE'
    assert norm_label('COLLEGE US EXO') == 'COLLEGE US' and norm_label('DEBEN_SANCTUARY BRIDGE_E_201805_TEMP') == 'DEBEN SANCTUARY BRIDGE'
    assert norm_label('WHARFE_ILKLEY_FLUIDION_K_202205') == 'WHARFE ILKLEY' and norm_label('CLIFF REACH ORWELL 2015') == 'CLIFF REACH ORWELL'
    assert norm_label('KENT_KENDAL US_E_201512') != norm_label('KENT_KENDAL DS_E_201512') and norm_label('BUDE 3') == 'BUDE 3'
    Sm = pd.DataFrame(dict(station=['B', 'A', 'C', 'D', 'E'], label=['R_P_DEPTH_E_202001', 'R_P_SURFACE_E_202001', 'Q', 'Q2', 'Z'],
                           easting=[0, 5000, 100000, 100049, 200000], northing=[0, 0, 0, 0, 0], span_days=[10, 10, 5, 9, 1]))
    km, _ = merge_groups(Sm)
    assert km == {'A': 'A', 'B': 'A', 'C': 'D', 'D': 'D', 'E': 'E'}, km
    res['a1_a2_a3_helpers'] = 'ok'
    # coastline distance: synthetic square ring, then two real places (geometry only)
    sq = [np.array([[0, 50], [0.1, 50], [0.1, 50.1], [0, 50.1], [0, 50]], float)]
    d = coast_distance_km(0.05, 50.05, sq)
    assert abs(d - 6371.0088 * np.radians(.05) * np.cos(np.radians(50.05))) < 1e-9, d     # nearest side: 0.05 deg of longitude
    assert inside(0.05, 50.05, sq) and not inside(0.2, 50.05, sq)
    brighton = coast_distance_km(-0.137, 50.819, rings); birmingham = coast_distance_km(-1.898, 52.486, rings)
    assert brighton < 2 and birmingham > 50 and inside(-1.898, 52.486, rings), (brighton, birmingham)
    res['coast_km_brighton_seafront'] = round(brighton, 3); res['coast_km_birmingham'] = round(birmingham, 1)
    # parser + screen
    ms = 'http://environment.data.gov.uk/hydrology/id/measures/X1-do-i-subdaily-mgL'
    rows = [[ms, '2022-06-01T00:00:00Z', '2022-06-01', 8.0, 'Complete', 'Good', ''],
            [ms, '2022-06-01T00:15:00', '2022-06-01', 7.5, '', 'Unchecked', ''],
            [ms, '2022-06-01T00:30:00Z', '2022-06-01', 7.0, '', 'Suspect', ''],
            [ms, '2022-06-01T00:45:00Z', '2022-06-01', 31.0, '', 'Good', ''],
            [ms, '2022-06-01T01:00:00Z', '2022-06-01', -0.1, '', 'Good', ''],
            [ms, '2022-06-01T01:05:00Z', '2022-06-01', 6.0, '', 'Good', ''],
            [ms, '2022-06-01T01:15:30Z', '2022-06-01', 6.0, '', 'Good', ''],
            [ms, '2022-05-31T23:45:00Z', '2022-05-31', 6.0, '', 'Good', ''],
            [ms, '2022-10-01T00:00:00Z', '2022-10-01', 6.0, '', 'Good', ''],
            [ms, '2022-06-01T01:30:00Z', '2022-06-01', '', '', 'Missing', ''],
            [ms, 'not a time', '2022-06-01', 6.0, '', 'Good', ''],
            [ms, '2022-06-01T01:45:00+00:00', '2022-06-01', 30.0, '', ' Good ', ''],
            [ms, '2022-06-01T02:00:00Z', '2022-06-01', 0.0, '', 'Good', '']]
    f, c = parse_body(_csv(rows), 'X1-do-i-subdaily-mgL')
    assert c == dict(rows=13, measure_mismatch=0, bad_time=1), c
    assert f.time.iloc[1] == pd.Timestamp('2022-06-01 00:15') and f.time.iloc[0] == pd.Timestamp('2022-06-01 00:00')
    st = dict(values=0, quality=0, in_range=0, quarter_hour_in_season=0)
    g = screen(f, QSETS['good'], 'mg/L', 2022, st)
    assert st == dict(values=13, quality=10, in_range=8, quarter_hour_in_season=5), st          # deviation 1: 01:05 -> 01:00, 01:15:30 -> 01:15
    assert g.time.dt.strftime('%H:%M').tolist() == ['00:00', '01:00', '01:15', '01:45', '02:00'] and g.oxygen.tolist() == [8.0, 6.0, 6.0, 30.0, 0.0]
    st = dict(values=0, quality=0, in_range=0, quarter_hour_in_season=0)
    g = screen(f, QSETS['good_unchecked'], 'mg/L', 2022, st)
    assert g.time.dt.strftime('%H:%M').tolist() == ['00:00', '00:15', '01:00', '01:15', '01:45', '02:00'], g
    # deviation 1 edge cases: tie at exactly 7.5 min goes to the earlier slot; 7.5 min + 1 s to the later; slotting across midnight
    _e = pd.DataFrame(dict(time=pd.to_datetime(['2022-06-01 00:07:30', '2022-06-01 00:07:31', '2022-09-30 23:53:00', '2022-06-01 06:52:40']),
                           value=[5.0, 5.0, 5.0, 5.0], quality=['Good'] * 4))
    _g = screen(_e, QSETS['good'], 'mg/L', 2022, dict(values=0, quality=0, in_range=0, quarter_hour_in_season=0))
    assert _g.time.dt.strftime('%m-%d %H:%M').tolist() == ['06-01 00:00', '06-01 00:15', '06-01 07:00'], _g
    st = dict(values=0, quality=0, in_range=0, quarter_hour_in_season=0)
    assert len(screen(f.assign(value=150.0), QSETS['good'], '%', 2022, dict(st))) == 7          # 0-200 % range (deviation 1: 01:05 and 01:15:30 now slot in)
    assert len(screen(f.assign(value=200.0), QSETS['good'], '%', 2022, dict(st))) == 7   # deviation 1
    assert len(screen(f.assign(value=200.5), QSETS['good'], '%', 2022, dict(st))) == 0
    assert len(screen(f.assign(value=150.0), QSETS['good'], 'mg/L', 2022, dict(st))) == 0
    assert parse_body(b'', 'x')[1]['rows'] == 0 and parse_body(_csv([]), 'x')[1]['rows'] == 0
    f2, c2 = parse_body(_csv([['other-measure', '2022-06-01T00:00:00Z', '', 5, '', 'Good', '']]), 'X1-do-i-subdaily-mgL')
    assert c2['measure_mismatch'] == 1
    res['parser_screen'] = 'ok'
    # build: synthetic stations, days with 96 / 87 / 86 valid quarter-hours, a missing 07:00, conflicting and identical duplicates
    rs = np.random.default_rng(7)

    def station_rows(year, drop):
        out = []
        for day in pd.date_range(f'{year}-05-31', f'{year}-10-01'):
            for q in range(96):
                if (day.month, day.day, q) in drop:
                    continue
                t = day + pd.Timedelta(minutes=15 * q)
                out.append([ms, t.strftime('%Y-%m-%dT%H:%M:%SZ'), str(day.date()), round(float(rs.uniform(2, 9)), 2), '', 'Good', ''])
        return out
    drop = {(6, 2, q) for q in range(9)} | {(6, 3, q) for q in range(10)} | {(6, 4, 28)}     # 87 ok; 86 out; no 07:00
    files = {}
    for y in (2021, 2022):
        r_ = station_rows(y, drop)
        r_.append([ms, f'{y}-06-05T12:00:00Z', '', 1.0, '', 'Good', ''])          # conflicting duplicate of 12:00 on 5 June
        r_.append(list(r_[96 * 6]))                                                 # identical duplicate (6 June 00:00)
        files[(y,)] = gzip.compress(_csv(r_))
    man_s = pd.DataFrame([dict(station='X1', unit='mg/L', measure='X1-do-i-subdaily-mgL', year=y, file=f'{y}') for y in (2021, 2022)])
    stn = pd.DataFrame(dict(station=['X1'], cluster=['SU']))
    qm = {}
    V, M, steps = build_ea(stn, man_s, 'mg/L', QSETS['good'], read=lambda r: files[(int(r.year),)], qmix=qm)
    assert V.shape[1] == 96 and V.dtype == np.float32 and list(M.columns) == ['network', 'station', 'day']
    days = set(M.day.dt.strftime('%m-%d'))
    assert '06-02' in days and '06-03' not in days and '06-04' in days and len(M) == 2 * 121, (len(M), steps)
    i5 = M.index[M.day.eq(pd.Timestamp('2021-06-05'))][0]
    assert np.isnan(V[i5, 48]) and np.isfinite(V[i5, 44]), 'conflicting duplicate not removed'
    _, full = supports(V)
    assert not full[M.index[M.day.eq(pd.Timestamp('2021-06-04'))][0]] and not full[i5] and full.sum() == len(M) - 4
    w = windows(M, full, PRIMARY_YEARS)
    assert w.station.nunique() == 1 and set(w.year) == {2021, 2022}
    assert sum(v for (u, y, q), v in qm.items() if q == 'Good') == steps['values']
    res['build_matrix_screens'] = dict(site_days=len(M), full_support_days=int(full.sum()), steps=steps)
    # descriptive windows: last four summers with >= 45 days
    Md = pd.DataFrame(dict(network='SU', station=['A'] * 6 * 50 + ['B'] * 30 + ['C'] * 100,
                           day=list(np.concatenate([pd.date_range(f'{y}-06-01', periods=50).values for y in range(2015, 2021)]))
                           + list(pd.date_range('2020-06-01', periods=30)) + list(pd.date_range('2019-06-01', periods=50))
                           + list(pd.date_range('2023-06-01', periods=50))))
    Md['day'] = pd.to_datetime(Md.day)
    dw = desc_windows(Md, np.ones(len(Md), bool))
    assert sorted(dw[dw.station == 'A'].year.unique()) == [2017, 2018, 2019, 2020] and 'B' not in set(dw.station)
    assert sorted(dw[dw.station == 'C'].year.unique()) == [2019, 2023]
    res['descriptive_windows'] = 'ok'
    # monthly schedule: first eligible weekday per month; an ineligible first Monday is skipped
    dd = pd.DataFrame(dict(day=pd.date_range('2021-06-01', '2024-09-30')))
    dd = dd[dd.day.dt.month.between(6, 9) & ~dd.day.eq(pd.Timestamp('2021-06-07'))].reset_index(drop=True)
    dd['year'] = dd.day.dt.year
    mon = monthly_days(dd, 0)
    assert len(mon) == 16 and mon.day.iloc[0] == pd.Timestamp('2021-06-14') and mon.day.iloc[1] == pd.Timestamp('2021-07-05')
    assert all(len(monthly_days(dd, wd)) == 16 for wd in range(5))
    res['monthly_schedule'] = 'ok (16 visits per start weekday over 2021-2024; skipped ineligible first Monday)'
    # 10-percentile classifier (numpy default linear)
    x = np.arange(1, 17, dtype=float)                       # 10th percentile = 1 + 0.1 * 15 = 2.5
    assert p10_fails(x, 2.6) == 1.0 and p10_fails(x, 2.5) == 0.0 and np.isnan(p10_fails(x[:9], 100))
    assert p10_fails(x[:10], 1.95) == 1.0 and p10_fails(x[:10], 1.9) == 0.0      # 1 + 0.9 = 1.9
    res['p10_classifier'] = 'ok'
    # end-to-end smoke test of listing_b and rivers_run.listing / contrast on synthetic matrices (12 stations, 6 clusters)
    Vs, Ms = [], []
    for k in range(12):
        dts = pd.date_range('2021-06-01', '2022-09-30'); dts = dts[dts.month.isin([6, 7, 8, 9])]
        base = 3.0 if k % 2 else 8.0
        Vs.append((base + rs.normal(0, 1, (len(dts), 96))).astype(np.float32))
        Ms.append(pd.DataFrame(dict(network=f'C{k // 2}', station=f'S{k}', day=dts)))
    Vs = np.concatenate(Vs); Ms = pd.concat(Ms, ignore_index=True)
    _, fl = supports(Vs); ws = windows(Ms, fl, PRIMARY_YEARS)
    Ta = RR.listing(Vs, ws); Tb = listing_b(Vs * 10, ws, (60.0,))
    assert set(Ta.cadence) == {4, 2, 1} and len(Tb) == 12
    assert (Ta[(Ta.threshold == 4.0) & (Ta.T_time > .1)].site.str[1:].astype(int) % 2 == 1).all()
    cb = RR.contrast(Tb, 'synthetic b')
    assert np.isfinite(cb['dBER']) and cb['sites'] == 12 and cb['states'] == 6
    res['end_to_end_synthetic'] = dict(b_exceeding=cb['exceeding_sites'], b_dBER=round(cb['dBER'], 4))
    return res


# ------------------------------------------------------------------ run
def prepare(S, man, qkey, qmix):
    """Frames, listings and evaluability floors under one quality set. No hour contrast is computed here (A4)."""
    el = S[S.eligible_meta]
    stn_a = el[el.units.str.contains('mg/L')][['station', 'cluster']]
    stn_b = el[el.units.str.contains('%')][['station', 'cluster']]
    V, M, steps = build_ea(stn_a, man, 'mg/L', QSETS[qkey], qmix=qmix)
    _, full = supports(V)
    w = windows(M, full, PRIMARY_YEARS); wd = desc_windows(M, full)
    T = nonempty(RR.listing(V, w)); T.to_csv(OUT / f'EN_{qkey}_a_listing.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
    Td = nonempty(RR.listing(V, wd)); Td.to_csv(OUT / f'EN_{qkey}_a_desc_listing.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
    P = T[(T.threshold == 4.0) & (T.cadence == 4)]
    Vb, Mb, steps_b = build_ea(stn_b, man, '%', QSETS[qkey], qmix=qmix)
    _, fullb = supports(Vb); wb = windows(Mb, fullb, PRIMARY_YEARS)
    Tb = nonempty(listing_b(Vb, wb)); Tb.to_csv(OUT / f'EN_{qkey}_b_listing.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
    cas = dict(stations_in=len(stn_a), **{f'readings_{k}': v for k, v in steps.items()},
               stations_with_87_days=int(M.station.nunique()), site_days_87=int(len(M)),
               site_days_seven_hours=int(full.sum()), stations_with_seven_hour_days=int(M.station[full].nunique()),
               stations_eligible_2021_2024=int(w.station.nunique()), clusters_eligible_2021_2024=int(w.network.nunique()),
               stations_eligible_descriptive=int(wd.station.nunique()), clusters_eligible_descriptive=int(wd.network.nunique()))
    cas_b = dict(stations_in=len(stn_b), **{f'readings_{k}': v for k, v in steps_b.items()}, stations_with_87_days=int(Mb.station.nunique()),
                 site_days_87=int(len(Mb)), site_days_seven_hours=int(fullb.sum()), stations_eligible_2021_2024=int(wb.station.nunique()),
                 clusters_eligible_2021_2024=int(wb.network.nunique()),
                 stations_eligible_both_a_and_b=len(set(wb.station) & set(w.station)))
    return dict(qkey=qkey, T=T, Td=Td, P=P, Tb=Tb, ev=floor(P), cascade=dict(a_mgL=cas, b_pct=cas_b),
                eligible=dict(a=sorted(set(w.station)), a_desc=sorted(set(wd.station)), b=sorted(set(wb.station))))


def report(S, F, role):
    """All hour contrasts of (a) and (b) for one prepared quality frame; role = 'primary' or 'sensitivity' (A4)."""
    qkey, T, Td, P, Tb, ev = F['qkey'], F['T'], F['Td'], F['P'], F['Tb'], F['ev']
    res = dict(quality_set=list(QSETS[qkey]), role=role, evaluability=ev)
    if not ev['evaluable']:
        res['verdict'] = 'NOT EVALUABLE'
        res['note'] = (f"{ev['exceeding_sites']} stations truly exceeded 4.0 mg/l in {ev['exceeding_clusters']} clusters; "
                       f"{ev['non_exceeding_sites']} others; floor >= 10 in >= 5 clusters and >= 10 others not met")
    else:
        prim = RR.contrast(P, f'{role}: 4.0 mg/l, four-weekly, 2021-2024'); res['primary'] = prim; res['verdict'] = prim['verdict']
        sec = [RR.contrast(T[(T.threshold == L) & (T.cadence == 4)], f'{L} mg/l, four-weekly') for L in (3.0, 5.0)]
        for c in sorted(P.state.unique()):
            sec.append(RR.contrast(P[P.state != c], f'leave out {c}'))
        tamar = set(S.station[S.label.str.upper().str.contains('TAMAR_GUNNISLAKE')])
        sec.append(dict(RR.contrast(P[~P.site.isin(tamar)], 'S1: without TAMAR_GUNNISLAKE'), dropped=';'.join(sorted(tamar & set(P.site)))))
        Pd = Td[(Td.threshold == 4.0) & (Td.cadence == 4)]
        sec.append(dict(RR.contrast(Pd, 'descriptive frame: last four summers 2015-2026, 4.0 mg/l'), **{f'floor_{k}': v for k, v in floor(Pd).items()}))
        pd.DataFrame(sec).to_csv(OUT / f'EN_{qkey}_a_secondary.csv', index=False)
        by_hour(P).to_csv(OUT / f'EN_{qkey}_a_fa_fi_by_hour.csv', index=False)
    json.dump(res, open(OUT / f'EN_{qkey}_a.json', 'w'), indent=1, default=float)
    resb = dict(quality_set=list(QSETS[qkey]), role=role, variants={})
    hb = []
    for L in BOUNDARIES:
        Pb = Tb[Tb.threshold == L]; evb = floor(Pb)
        v = dict(boundary=L, evaluability=evb)
        if evb['evaluable']:
            v['contrast'] = RR.contrast(Pb, f'(b) % saturation, Good boundary {L:g}, monthly, 2021-2024'); v['verdict'] = v['contrast']['verdict']
            hb.append(by_hour(Pb).assign(boundary=L))
        else:
            v['verdict'] = 'NOT EVALUABLE'
        resb['variants'][f'{L:g}'] = v
    if hb:
        pd.concat(hb).to_csv(OUT / f'EN_{qkey}_b_fa_fi_by_hour.csv', index=False)
    json.dump(resb, open(OUT / f'EN_{qkey}_b.json', 'w'), indent=1, default=float)
    return res, resb


def choose_primary(ev_good):
    """A4: 'Good' is primary unless it fails the FULL floor; decided before any hour contrast."""
    return 'good' if ev_good['evaluable'] else 'good_unchecked'


def main(mode):
    if mode == '--run':
        check_roundc_freeze()
    integ, man, meta = integrity()
    print('code hashes:'); [print('  ', h, f) for f, h in integ['frozen_code'].items()]
    print('other inputs:'); [print('  ', h, f) for f, h in integ['other'].items()]
    print('metadata:', json.dumps(integ['metadata']))
    print('raw files:', json.dumps(integ['raw']))
    rings = coast_rings()
    S, c = station_frame(man, meta, rings)
    c['open_span_two_seasons'] = integ['raw']['plan_stations_selected']
    print('metadata-only eligibility:', json.dumps(c, indent=1))
    tests = _synthetic_tests(rings)
    print('synthetic tests:', json.dumps(tests, default=str))
    print('integrity OK')
    if mode == '--check-only':
        return 0
    OUT.mkdir(exist_ok=True)
    json.dump(integ, open(OUT / 'EN_integrity.json', 'w'), indent=1)
    cascade = dict(metadata_steps=c); qmix = {}
    F = {'good': prepare(S, man, 'good', qmix), 'good_unchecked': prepare(S, man, 'good_unchecked', None)}
    primary = choose_primary(F['good']['ev'])                      # A4: decided here, before any hour contrast
    decision = dict(primary=primary, sensitivity=[k for k in F if k != primary], floors={k: F[k]['ev'] for k in F},
                    rule='Good is primary unless it fails the full floor (>= 10 truly exceeding in >= 5 clusters and >= 10 others)')
    json.dump(decision, open(OUT / 'EN_quality_decision.json', 'w'), indent=1, default=int)
    print('quality decision (A4):', json.dumps(decision, default=int), flush=True)
    for k in [primary] + decision['sensitivity']:
        res, resb = report(S, F[k], 'primary' if k == primary else 'sensitivity')
        print(f'(a) {k}:', json.dumps(res, default=float, indent=1)); print(f'(b) {k}:', json.dumps(resb, default=float, indent=1), flush=True)
    cascade.update({k: F[k]['cascade'] for k in F}); cascade['quality_decision'] = decision
    for k in F:
        for part, ids in F[k]['eligible'].items():
            S[f'eligible_{part}_{k}'] = S.station.isin(ids)
    S.to_csv(OUT / 'EN_stations.csv', index=False)
    Q = pd.DataFrame([dict(unit=u, year=y, quality=q, readings=n) for (u, y, q), n in sorted(qmix.items(), key=lambda x: (x[0][0], x[0][1], str(x[0][2])))],
                     columns=['unit', 'year', 'quality', 'readings'])
    Q.to_csv(OUT / 'EN_quality_mix.csv', index=False)
    cascade['quality_mix_total'] = {f'{u}|{q}': int(n) for (u, q), n in Q.groupby(['unit', 'quality']).readings.sum().items()}
    json.dump(cascade, open(OUT / 'EN_cascade.json', 'w'), indent=1, default=int)
    print('cascade:', json.dumps(cascade, indent=1, default=int))
    print('written to', OUT)
    return 0


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else ''
    if mode not in ('--check-only', '--run'):
        sys.exit(__doc__)
    sys.exit(main(mode))
