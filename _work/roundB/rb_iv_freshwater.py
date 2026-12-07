"""Round B, part (iv): the two freshwater reserves, sites only (planned; run after the main results were known).

Specification: _review/roundB_spec.md (SHA-256 0e6c6e9d...), section (iv) and section 5 (iv). Records: SWMP water-quality
stations of Old Woman Creek (NERR code 'owc') and Lake Superior ('lks'), 2021-2024, screened exactly as the estuarine frame.
Eligibility by the river rule: >= 87 of 96 quarter-hours (extract_E2.matrix_rows), all seven design hours
(section_E_plan.supports, 'full'), >= 45 such days in >= 2 summers of 2021-2024 (section_E_plan.windows). Per site (no contrast,
no interval, no pooling with the estuarine frame): days and summers; T_time at 4.0 and 5.0 mg/l and whether the site truly exceeds
(T_time > 0.10 at 4.0); at 07:00 and 12:00, P(listed), P(declared attaining) and P(not assessable) under the binomial rule (90%),
four-weekly, 4.0 mg/l, computed by rivers_run.listing. Screening counts: stations, then sites after each screen.

Reused unchanged, by import: rivers_run.listing (with its SEED; the fixed-hour designs do not draw from its generator),
section_E_plan.supports / windows, extract_E.dedup, extract_E2.matrix_rows. No data are downloaded.

Data on disk (checked before writing this script): the estuarine frame (extract_E2.reserves) reads
_repro/data/validation_nerrs/accepted/{reserve}.csv.gz, which _repro/validation_nerrs.py built from the raw DGES responses
(raw/{station}.{year}.json.gz) with the SWMP screen: authenticated stage 'A', flag 0, 0-30 mg/l, June-September, exact
quarter-hours, conflicting duplicates removed. accepted/owc.csv.gz and accepted/lks.csv.gz exist (with per-year files 2021-2023;
no 2024 file). The 2024 manifests list owc/lks responses with 0 authenticated records, so the frozen screen leaves no 2024 values.

Implementation readings (each one):
 R1. "Screened exactly as the estuarine frame" = the body of extract_E2.reserves for one reserve, copied line for line
     (reserve_rows below): read accepted/{code}.csv.gz; keep stations in the station filter; 0-30 mg/l; minute % 15 == 0;
     extract_E.dedup; extract_E2.matrix_rows with the network name of the first station. The station filter is the frame's
     (station_locations.csv: isswmp == 'p' and retained_location) with nerr_site_id in {owc, lks} in place of the frame's list of
     20 independent coastal reserves (scope and the >= 3-site panel define the estuarine frame, not a screen).
 R2. The accepted files are the frozen SWMP screen; they are not rebuilt from raw. As an integrity assertion, the per
     station-year row counts of accepted/{code}.csv.gz must equal the 'accepted' column of manifest_{year}.csv.
 R3. "Summers" is reported twice: summers with any eligible window day (w.year.nunique(), as section_E_plan.listing_table
     reports it) and summers with >= 45 such days.
 R4. "Declared attaining" = Pnot (not listed, i.e. decision 0); "not assessable" = Pins (fewer than 10 samples: BINOM90
     undefined). Shares are over the 20 four-weekly starts (5 weekdays x 4 phases), basis (i).
 R5. Section 5 helpers (reported, not a choice): n = eligible sites; k = truly exceeding at 4.0; F12 and F07 = sum over truly
     exceeding sites of P(declared attaining) at 12:00 and 07:00 (expected number declared attaining); I07 and I12 = mean
     P(listed) over eligible sites that do not truly exceed, in percent.
 R6. Screening order: inventory water-quality stations of the two reserves (station_inventory.csv, station_type 1) ->
     requested for at least one of 2021-2024 (a manifest row) -> primary SWMP station (isswmp 'p') -> retained location ->
     with accepted values 2021-2024 -> with >= 1 day of >= 87 quarter-hours -> with >= 1 such day with all seven hours ->
     eligible window. Station-years per year (requested, with authenticated records, with accepted values) are also reported.

Integrity check (--check-only): the same functions (reserve_rows, supports, windows, rivers_run.listing) are run on the
estuarine reserve 'elk' (Elkhorn Slough) with the estuarine frame's station filter. Its day matrix must equal the frozen
_work/tables/E2_days_swmp.npz rows for those stations exactly, and for every elk station the frozen
r2E/E_listing_probabilities.csv.gz values (SWMP reserves, 4.0 mg/l, four-weekly, designs 7 and 12, BINOM90: Plist, Pnot, Pins;
also T_time and days) must be reproduced with ==. The full-mode summary function (summarize) is also run on 'elk' alone, its
result discarded after asserting that its per-site P values equal the reproduced ones (this exercises the full-mode code path
without computing any freshwater quantity). No owc or lks file is read in --check-only mode; the run then stops.
Full mode runs the same check first, then summarize(('owc', 'lks')).
Output (full mode only): r2Y/Y_iv.json and r2Y/Y_iv_sites.csv.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[2]; W = R / '_work'; REPRO = R / '_repro'
sys.path.insert(0, str(W)); sys.path.insert(0, str(W / 'rivers'))
import rivers_run as RR  # noqa: E402
from section_E_plan import supports, windows  # noqa: E402
from extract_E import dedup  # noqa: E402
from extract_E2 import matrix_rows  # noqa: E402

NERRS = REPRO / 'data/validation_nerrs'; OUT = W / 'r2Y'
FW = ('owc', 'lks'); YEARS = range(2021, 2025); CHECK_RESERVE = 'elk'


def station_filter(reserves):
    """extract_E2.reserves' station filter, with the reserve list given."""
    loc = pd.read_csv(REPRO / 'data/validation_nerrs/station_locations.csv')
    keep = loc.loc[loc.isswmp.eq('p') & loc.retained_location & loc.nerr_site_id.isin(reserves)]
    return keep.set_index('station_code').network


def estuarine_frame():
    cov = pd.read_csv(REPRO / 'results/validation_nerrs_coverage.csv')
    frame = sorted(cov.loc[cov.scope.eq('independent coastal') & cov.stations.ge(3), 'reserve'].unique())
    assert len(frame) == 20, frame
    return frame


def reserve_rows(code, names):
    """Loop body of extract_E2.reserves for one reserve (lines copied unchanged). Returns (vals, meta) or None."""
    f = pd.read_csv(REPRO / f'data/validation_nerrs/accepted/{code}.csv.gz', parse_dates=['time'])
    f = f.loc[f.station.isin(names.index) & f.oxygen.between(0, 30) & f.time.dt.minute.mod(15).eq(0)]
    if len(f):
        return matrix_rows(dedup(f), names.loc[f.station.iat[0]])
    return None


def build(codes, names):
    vals, meta = [], []
    for code in codes:
        r = reserve_rows(code, names)
        if r is not None:
            vals += r[0]; meta += r[1]
    if not vals:
        return None, None
    return np.concatenate(vals), pd.concat(meta, ignore_index=True)


def accepted_vs_manifest(code, names):
    """R2: per station-year rows of the accepted file equal the manifest's 'accepted' count."""
    f = pd.read_csv(NERRS / f'accepted/{code}.csv.gz', parse_dates=['time'])
    got = f.groupby([f.station, f.time.dt.year]).size()
    man = pd.concat([pd.read_csv(NERRS / f'manifest_{y}.csv') for y in YEARS], ignore_index=True)
    man = man[man.reserve.eq(code) & man.accepted.fillna(0).gt(0)]
    exp = {(s, int(y)): int(a) for s, y, a in zip(man.station, man.year, man.accepted)}
    got = {(s, int(y)): int(a) for (s, y), a in got.items()}
    assert got == exp, (code, got, exp)
    return man


def run_sites(V, M):
    _, full = supports(V)
    w = windows(M, full, YEARS)
    T = RR.listing(V, w) if len(w) else pd.DataFrame()
    return full, w, T


def check_only():
    frame = estuarine_frame()
    names = station_filter(frame)
    V, M = build([CHECK_RESERVE], names)
    # (a) day matrix equals the frozen E2 table rows for these stations
    z = np.load(W / 'tables/E2_days_swmp.npz')
    sel = np.isin(z['station'], M.station.unique())
    assert sel.sum() == len(M), (sel.sum(), len(M))
    assert np.array_equal(z['values'][sel], V, equal_nan=True)
    assert (z['station'][sel] == M.station.to_numpy(str)).all()
    assert (z['network'][sel] == M.network.to_numpy(str)).all()
    assert (z['day'][sel] == M.day.dt.strftime('%Y-%m-%d').to_numpy(str)).all()
    # (b) listing probabilities equal the frozen estuarine table
    full, w, T = run_sites(V, M)
    E = pd.read_csv(W / 'r2E/E_listing_probabilities.csv.gz', float_precision='round_trip')
    E = E[E.cohort.eq('SWMP reserves') & E.threshold.eq(4.0) & E.cadence.eq(4) & E.station.isin(M.station.unique())]
    P = T[(T.threshold == 4.0) & (T.cadence == 4)].set_index('site')
    assert set(P.index) == set(E.station), (sorted(P.index), sorted(E.station.unique()))
    rep = []
    for _, e in E[E.design.astype(str).isin(['7', '12'])].sort_values(['station', 'design']).iterrows():
        p = P.loc[e.station]; h = str(e.design)
        for a, b in (('Plist_BINOM90', f'Plist_{h}'), ('Pnot_BINOM90', f'Pnot_{h}'), ('Pins_BINOM90', f'Pins_{h}'),
                     ('T_time', 'T_time'), ('days', 'days')):
            assert e[a] == p[b], (e.station, h, a, e[a], p[b])
        assert e.network == p.state
        rep.append(dict(station=e.station, hour=h, T_time=float(e.T_time), days=int(e.days), Plist=float(e.Plist_BINOM90),
                        Pnot=float(e.Pnot_BINOM90), Pins=float(e.Pins_BINOM90)))
    # exercise the full-mode code path on the check reserve (no freshwater quantity is computed; nothing is printed or written)
    accepted_vs_manifest(CHECK_RESERVE, names)
    chk = pd.DataFrame(summarize((CHECK_RESERVE,))['sites']).set_index('site')
    for r in rep:
        assert chk.loc[r['station'], f"P_listed_{r['hour']}"] == r['Plist'], r
        assert chk.loc[r['station'], f"P_declared_attaining_{r['hour']}"] == r['Pnot'], r
        assert chk.loc[r['station'], f"P_not_assessable_{r['hour']}"] == r['Pins'], r
        assert chk.loc[r['station'], 'T_time_4'] == r['T_time'] and chk.loc[r['station'], 'days'] == r['days'], r
    print('integrity OK')
    print(f'reproduced (estuarine reserve {CHECK_RESERVE}, frozen r2E/E_listing_probabilities.csv.gz, 4.0 mg/l, four-weekly, BINOM90):')
    for r in rep:
        print(' ', r)
    print(f'  day matrix: {len(M)} site-days equal to tables/E2_days_swmp.npz rows')


def summarize(codes):
    """Screening counts and per-site table for the reserves in `codes` (full mode: FW; check-only: exercised on 'elk')."""
    inv = pd.read_csv(NERRS / 'station_inventory.csv')
    loc = pd.read_csv(NERRS / 'station_locations.csv')
    man = pd.concat([pd.read_csv(NERRS / f'manifest_{y}.csv') for y in YEARS], ignore_index=True)
    names = station_filter(codes)
    for code in codes:
        accepted_vs_manifest(code, names)
    inv = inv[inv.nerr_site_id.isin(codes) & inv.station_type.astype(str).eq('1')]
    m = man[man.reserve.isin(codes)]
    req = set(m.station)
    lc = loc.drop_duplicates('station_code').set_index('station_code')
    s_inv = set(inv.station_code)
    s_req = s_inv & req
    s_prim = {s for s in s_req if s in lc.index and lc.loc[s, 'isswmp'] == 'p'}
    s_ret = {s for s in s_prim if bool(lc.loc[s, 'retained_location'])}
    # deviation 1 (2026-12-01): the frame filter has no year step, so it also names stations never requested in 2021-24
    # (owcsuwq, inactive since 2007); compare within the requested set
    assert s_ret == set(names.index) & req, (s_ret, set(names.index) & req)
    acc = []
    for code in codes:
        f = pd.read_csv(REPRO / f'data/validation_nerrs/accepted/{code}.csv.gz', parse_dates=['time'])
        f = f.loc[f.station.isin(names.index) & f.oxygen.between(0, 30) & f.time.dt.minute.mod(15).eq(0)]
        acc.append(f)
    acc = pd.concat(acc, ignore_index=True)
    acc = acc[acc.time.dt.year.isin(YEARS)]
    s_acc = set(acc.station)
    V, M = build(codes, names)
    screens = dict(inventory_stations=len(s_inv), requested_2021_2024=len(s_req), primary_swmp=len(s_prim),
                   retained_location=len(s_ret), with_accepted_values=len(s_acc))
    by_year = []
    for y in YEARS:
        my = m[m.year.eq(y)]
        by_year.append(dict(year=y, station_years_requested=int(my.station.nunique()),
                            with_authenticated_records=int(my.loc[my.authenticated.fillna(0).gt(0), 'station'].nunique()),
                            primary_retained_with_accepted_values=int(acc.loc[acc.time.dt.year.eq(y), 'station'].nunique())))
    if M is None:
        screens.update(with_day_ge87=0, with_day_all_seven_hours=0, eligible=0)
        sites = pd.DataFrame(); w = pd.DataFrame(); T = pd.DataFrame()
    else:
        full, w, T = run_sites(V, M)
        screens.update(with_day_ge87=int(M.station.nunique()), with_day_all_seven_hours=int(M.loc[full, 'station'].nunique()),
                       eligible=int(w.station.nunique()) if len(w) else 0)
        rows = []
        for (net, st), g in (w.groupby(['network', 'station']) if len(w) else []):
            t4 = T[(T.site == st) & (T.threshold == 4.0) & (T.cadence == 4)].iloc[0]
            t5 = T[(T.site == st) & (T.threshold == 5.0) & (T.cadence == 4)].iloc[0]
            per = g.groupby('year').size()
            rows.append(dict(reserve=net, site=st, days=len(g), summers=int(g.year.nunique()), summers_ge45=int((per >= 45).sum()),
                             years=';'.join(map(str, per.index)), T_time_4=float(t4.T_time), T_time_5=float(t5.T_time),
                             truly_exceeding_4=bool(t4.T_time > .10),
                             **{f'{k}_{h}': float(t4[f'{c}_{h}']) for h in ('7', '12')
                                for k, c in (('P_listed', 'Plist'), ('P_declared_attaining', 'Pnot'), ('P_not_assessable', 'Pins'))}))
        sites = pd.DataFrame(rows)
    # site-days at each screen (descriptive)
    days = dict(site_days_ge87=0 if M is None else int(len(M)),
                site_days_all_seven_hours=0 if M is None else int(full.sum()),
                window_site_days=int(len(w)))
    n = len(sites); exc = sites[sites.truly_exceeding_4] if n else sites
    oth = sites[~sites.truly_exceeding_4] if n else sites
    helpers = dict(n=n, k=int(len(exc)),
                   F12=float(exc.P_declared_attaining_12.sum()) if len(exc) else None,
                   F07=float(exc.P_declared_attaining_7.sum()) if len(exc) else None,
                   I07_pct=float(100 * oth.P_listed_7.mean()) if len(oth) else None,
                   I12_pct=float(100 * oth.P_listed_12.mean()) if len(oth) else None,
                   variant=('n>=1, k>=1' if n and len(exc) else 'n>=1, k=0' if n else 'n=0'))
    return dict(part='iv', label='planned, run after the main results were known', spec='_review/roundB_spec.md',
               reserves={c: str(names[names.index.str.startswith(c)].iloc[0]) for c in codes}, years=list(YEARS),
               screening_stations=screens, station_years_by_year=by_year, site_days=days,
               sites=sites.to_dict('records'), section5_helpers=helpers,
               rule='BINOM90 (n >= 10), 4.0 mg/l, four-weekly (20 weekday x phase starts), truth T_time > 0.10; rivers_run.listing')


def main():
    OUT.mkdir(exist_ok=True)
    out = summarize(FW)
    pd.DataFrame(out['sites']).to_csv(OUT / 'Y_iv_sites.csv', index=False)
    json.dump(out, open(OUT / 'Y_iv.json', 'w'), indent=1, default=float)
    print('written', OUT / 'Y_iv.json')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--check-only', action='store_true')
    a = ap.parse_args()
    if a.check_only:
        check_only()
        sys.exit(0)
    check_only()
    main()
