"""Round B, part (i): loss accounting and a suppression bound at the river gauges (post hoc).

Specification: _review/roundB_spec.md (SHA-256 0e6c6e9d...), section (i) and section 5 (i).
 Descriptive outputs, for the 517 eligible gauges and the 43 selected-but-ineligible gauges separately (each split by truth
 class, by threshold class and by hour of day 0-23 LST):
  1. expected in-season quarter-hours that are absent, not approved, qualified or out of range, as shares of
     96 x (days in the gauge's summers with at least one served value);
  2. site-days lost to the 87-of-96 screen, and further days lost to the seven-hour screen;
  3. for each of the seven candidate hours, the share of >= 87-quarter-hour days that lack that hour;
  4. "possibly suppressed" quarter-hours (number, and share of all absent quarter-hours).
 Bound: fill every possibly suppressed quarter-hour with theta/2, rerun the rivers_run pipeline, report eligible and truly
 exceeding gauges, FA and FI at 07:00 and 12:00, dBER (12:00 - 07:00) with its jurisdiction interval; margin 0.5 mg/l
 (primary bound) and 1.0 mg/l (sensitivity). The "as run" end of the bound is r2R/R_primary.json (14.5, 8.2 to 21.6).

Reused unchanged, by import: rivers_run (RAW, SEED, B, listing, contrast; load_site is called for a spot check),
section_E_plan (supports, windows; listing uses schedule_days, design_samples, decide, truth), extract_E.dedup,
extract_E2.matrix_rows. rivers_run.load_site's body is copied line for line into load_site_variant (marked "verbatim") so
each response is read once; equality with rivers_run.load_site is asserted on spot-check gauges, and the whole pipeline
must reproduce the frozen outputs (integrity check below). periods() and in_window() are copied unchanged from
rivers/river_suppression_check.py (that file runs on import, so it cannot be imported).
listing: rivers_run.listing is used unchanged (all thresholds and cadences), and only the 4.0 mg/l four-weekly rows are used,
exactly as rivers_run.__main__ does; listing is therefore not restricted and no generator argument is needed.
Seeds: the contrast keeps rivers_run.SEED (and B = 10,000) as the specification says ("exactly as rivers_run"). The part (i)
seed 20261211 is declared (SEED_I) but no random step of part (i) uses it: nothing else is random.

Implementation readings (each one):
 R1  Served value = a row of the API response whose 'value' field is not null and whose time parses, at any timestamp
     (on or off the quarter-hour, in or out of June-September), whatever its approval status, qualifier or range.
     Rows with a null value are not served (counted separately as null_value_rows).
 R2  Expected quarter-hours: 96 per LST calendar day in June-September of response year y (the frozen loader's season and
     year filter) on which the gauge's response for y has at least one served value. Summers = river_sites.csv 'summers'.
 R3  Classes of an expected quarter-hour (slot = LST hour*4 + minute//15 of rows on exact :00/:15/:30/:45 with second 0, as
     load_site and matrix_rows define them). Each row gets the furthest frozen screen it passes, in load_site's order:
     not approved < qualified < out of range (value not in 0-30 or not numeric) < kept-stage. A slot takes its best row.
     A kept-stage slot whose rows disagree (min != max) is removed by extract_E.dedup: class 'conflicting' (reported as a
     fifth loss class, not named in the specification). No served row at the slot: 'absent'.
     'removed' = expected - kept (all five loss classes); the four classes of the specification are reported separately.
 R4  Shares are pooled: sum of counts over the gauges in a cell / sum of expected quarter-hours (or days) in that cell.
 R5  Threshold theta: ThresholdBelow periods with SuppressData true that overlap June-September 2021-2024 (as in
     river_suppression_check.py). Gauge threshold class uses the gauge's highest such ReferenceValue (max_ref, as in
     R_suppression_check.json): 'none_or_le0' (no period, or max_ref <= 0), '0_to_1' (0 < max_ref <= 1.0), 'gt1'
     (max_ref > 1.0). For a quarter-hour, theta(t) = highest ReferenceValue among those periods that cover t (UTC = LST -
     standard offset; period bounds inclusive, as in the check); theta(t) undefined (-inf) if none covers t.
 R6  Possibly suppressed (margin m): an absent expected quarter-hour t with theta(t) > 0 whose nearest served values before
     and after t in the same response (the run of consecutive absent quarter-hours containing t is exactly the set of absent
     slots between those two served values) are both <= theta(t) + m. If several served rows share the nearest timestamp,
     the largest numeric value is used; a non-numeric value, or no served value on one side, fails the condition.
 R7  Fill: value theta(t)/2 at the absent slot's exact LST timestamp, added to the gauge's kept frame; then exactly the
     rivers_run pipeline: dedup and matrix_rows per state (state order and site order as rivers_run.build), supports,
     windows(2021-2024), rivers_run.listing, 4.0 mg/l four-weekly rows, Step-0 evaluability as rivers_run, rivers_run.contrast.
     Whole days with no served value are outside the expected universe (R2) and are not filled; their number is reported
     (days_in_summers_without_served_value).
 R8  Groups: 'eligible' = gauges in the frozen 517 (r2R/R_site_listing.csv.gz); 'ineligible' = gauges with >= 1 day of
     >= 87 quarter-hours that are not eligible (asserted = 43 = 560 - 517); 'no_day_87' = the other selected gauges (100;
     reported as an extra group, not required by the specification). Truth class (eligible only): 'exceeding' if T_time > 0.10
     at 4.0 mg/l (frozen listing), else 'other'; ineligible gauges: 'none'.
 R9  Output 2 has no hour split (it counts days). Output 3's hour split is the seven candidate hours (slot hour*4).
     For section 5, X07 and X12 are given both as hour-of-day 7 and 12 (four slots each) and as the 07:00 and 12:00 slots.
 R10 Section 5 variant is evaluated mechanically on the eligible gauges with margin 0.5 (share of absent quarter-hours that are
     possibly suppressed; bounded dBER and interval); the choice between them is not made here.

Integrity check (--check-only, also run first in full mode): with no fill, the pipeline must reproduce the frozen support counts
(26,026,506 values; 25,773,768 approved; 25,655,617 unqualified; 25,655,242 in range; 22,591,527 in-season quarter-hours;
0 missing responses; 215,915 site-days >= 87; 211,181 with all seven hours; 560 gauges with days; 517 eligible in 43 states),
r2R/R_site_listing.csv.gz exactly (read with float_precision='round_trip', compared with check_exact), and r2R/R_primary.json's
dBER, lo, hi, FA_12, FA_07, FI_12, FI_07 with ==; the eligible gauges' threshold summary must equal R_suppression_check.json
(488 with a threshold, 400 at or below 1.0, the value distribution). A synthetic self-test checks the classification, the
bracketing rule and the aggregation on a constructed response with hand-computed answers. In --check-only mode the
classification of real responses is not computed; the script prints "integrity OK" and the reproduced known numbers and stops.
Output (full mode only): r2Y/Y_i.json, r2Y/Y_i_site_hour.csv.gz, r2Y/Y_i_sites.csv, r2Y/Y_i_table_L.csv.
"""
import argparse, gzip, json, sys
from pathlib import Path
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[2]; W = R / '_work'
sys.path.insert(0, str(W)); sys.path.insert(0, str(W / 'rivers'))
import rivers_run as RR  # noqa: E402
from section_E_plan import supports, windows  # noqa: E402
from extract_E import dedup  # noqa: E402
from extract_E2 import matrix_rows  # noqa: E402

OUT = W / 'r2Y'
SEED_I = 20261211                      # declared by the specification; no random step of part (i) uses it
MARGINS = (0.5, 1.0)
CAND = [6, 7, 8, 10, 12, 14, 16]
CATS = ['absent', 'not_approved', 'qualified', 'out_of_range', 'conflicting', 'kept']
KNOWN_SUPPORT = dict(values=26026506, approved=25773768, no_qualifier=25655617, in_range=25655242,
                     quarter_hour_in_season=22591527, missing_responses=0)
KNOWN = dict(site_days_87=215915, site_days_seven_hours=211181, sites_with_days=560, sites_eligible=517, states_eligible=43,
             ineligible=43, exceeding=50)
PRIMARY_KEYS = ['dBER', 'lo', 'hi', 'FA_12', 'FA_07', 'FI_12', 'FI_07']
QH = np.int64(15 * 60 * 10**9)


# ------------------------------------------------------------------ thresholds (copied unchanged from river_suppression_check.py)
def load_props():
    meta = json.loads(gzip.decompress((W / 'rivers/river_series_metadata.json.gz').read_bytes()))
    return {f['properties']['id']: f['properties'] for f in meta['features']}


def periods(props, series):
    out = []
    for t in (props.get(series, {}).get('thresholds') or []):
        if t.get('Type') != 'ThresholdBelow':
            continue
        for per in t.get('Periods') or []:
            if per.get('SuppressData'):
                b = pd.to_datetime(per.get('StartTime'), utc=True, errors='coerce'); e = pd.to_datetime(per.get('EndTime'), utc=True, errors='coerce')
                out.append((b if pd.notna(b) else pd.Timestamp('1900-01-01', tz='UTC'), e if pd.notna(e) else pd.Timestamp('2100-01-01', tz='UTC'),
                            float(per.get('ReferenceValue', np.nan))))
    return out


def in_window(b, e):
    return any(b <= pd.Timestamp(f'{y}-09-30 23:59', tz='UTC') and e >= pd.Timestamp(f'{y}-06-01', tz='UTC') for y in range(2021, 2025))


def gauge_periods(props, series):
    P = [p for p in periods(props, series) if in_window(p[0], p[1])]
    max_ref = max((p[2] for p in P), default=np.nan)
    return P, max_ref


def thr_class(P, max_ref):
    if not P or not (max_ref > 0):
        return 'none_or_le0'
    return '0_to_1' if max_ref <= 1.0 else 'gt1'


# ------------------------------------------------------------------ classification of one response
def classify_response(raw, y, off, P, margins):
    """raw: the response DataFrame (time, value, approval_status, qualifier). Returns counts by class x hour, possibly
    suppressed counts by margin x hour, fill frames by margin, and the kept-stage rows (for the cross-check)."""
    tl = (pd.to_datetime(raw.time, utc=True, errors='coerce') + off).dt.tz_localize(None)
    num = pd.to_numeric(raw.value, errors='coerce').to_numpy(float)
    served = raw.value.notna().to_numpy() & tl.notna().to_numpy()
    appr = (raw.approval_status == 'Approved').to_numpy()
    q = raw.qualifier
    unq = (q.isna() | q.astype(str).isin(['', 'None', '[]', 'nan'])).to_numpy()
    inr = pd.Series(num).between(0, 30).to_numpy()
    stage = np.select([~appr, ~unq, ~inr], [1, 2, 3], 4)
    season = (tl.dt.month.between(6, 9) & (tl.dt.year == int(y))).to_numpy()
    onqh = (tl.dt.minute.mod(15).eq(0) & tl.dt.second.eq(0)).to_numpy()
    tli = tl.to_numpy('datetime64[ns]').astype('int64')
    day = tl.dt.normalize().to_numpy('datetime64[ns]').astype('int64')
    days = np.unique(day[served & season])
    nd = len(days)
    res = dict(served_days=nd, null_value_rows=int(raw.value.isna().sum()),
               counts=np.zeros((len(CATS), 96), np.int64), poss={m: np.zeros(96, np.int64) for m in margins},
               fills={m: None for m in margins})
    ok = served & season & onqh
    kept_rows = ok & (stage == 4)
    res['kept_time'] = tli[kept_rows]; res['kept_val'] = num[kept_rows]
    if nd == 0:
        return res
    di = np.searchsorted(days, day[ok])
    slot = (tl.dt.hour.to_numpy()[ok] * 4 + tl.dt.minute.to_numpy()[ok] // 15).astype(np.int64)
    key = di * 96 + slot
    best = np.zeros(nd * 96, np.int64)
    np.maximum.at(best, key, stage[ok])
    # dedup conflicts among kept-stage rows (same exact time, different values)
    kt = pd.DataFrame(dict(t=tli[kept_rows], v=num[kept_rows], k=key[stage[ok] == 4]))
    g = kt.groupby('t').v.agg(['min', 'max'])
    good_t = g.index[g['min'].eq(g['max'])]
    keys_kept = np.unique(kt.k[kt.t.isin(good_t)].to_numpy())
    cat = np.where(best == 0, 0, np.where(best < 4, best, 4))    # 0 absent, 1-3 screens, 4 conflicting (provisional)
    cat[keys_kept] = 5
    sl = np.arange(nd * 96) % 96
    res['counts'] = np.bincount(cat * 96 + sl, minlength=len(CATS) * 96).reshape(len(CATS), 96).astype(np.int64)
    # possibly suppressed
    ab = np.flatnonzero(cat == 0)
    if len(ab) == 0 or not P:
        return res
    ts = days[ab // 96] + (ab % 96) * QH
    sv = pd.Series(num[served]).groupby(tli[served]).max()
    ut = sv.index.to_numpy(np.int64); uv = sv.to_numpy(float)
    i = np.searchsorted(ut, ts, 'left')
    has_prev = i > 0; has_next = i < len(ut)
    assert not np.any(has_next & (ut[np.minimum(i, len(ut) - 1)] == ts))
    vprev = np.where(has_prev, uv[np.maximum(i - 1, 0)], np.nan)
    vnext = np.where(has_next, uv[np.minimum(i, len(ut) - 1)], np.nan)
    tu = ts - np.int64(off.value)
    theta = np.full(len(ts), -np.inf)
    for b, e, v in P:
        msk = (tu >= b.value) & (tu <= e.value)
        theta[msk] = np.maximum(theta[msk], v)
    for m in margins:
        with np.errstate(invalid='ignore'):
            ps = (theta > 0) & has_prev & has_next & (vprev <= theta + m) & (vnext <= theta + m)
        res['poss'][m] = np.bincount(sl[ab[ps]], minlength=96).astype(np.int64)
        if ps.any():
            res['fills'][m] = pd.DataFrame(dict(time=ts[ps].astype('datetime64[ns]'), oxygen=theta[ps] / 2))
    return res


# ------------------------------------------------------------------ loader variant
def load_site_variant(row, man, steps, P, classify):
    """rivers_run.load_site with the response kept for classification. Lines marked verbatim are rivers_run.load_site's."""
    parts = []
    acc = dict(served_days=0, null_value_rows=0, counts=np.zeros((len(CATS), 96), np.int64),
               poss={m: np.zeros(96, np.int64) for m in MARGINS}, fills={m: [] for m in MARGINS})
    off = pd.Timedelta(hours=float(row.std_offset_h))
    for y in str(row.summers).split(';'):
        m = man[(man.series == row.series) & (man.year == int(y)) & (man.status == 'ok')]          # verbatim
        if m.empty:                                                                                 # verbatim
            steps['missing_responses'] += 1; continue                                               # verbatim
        feats = json.loads(gzip.decompress((RR.RAW / m.file.iloc[0]).read_bytes()))['features']     # verbatim (RAW from rivers_run)
        if not feats:                                                                               # verbatim
            continue                                                                                # verbatim
        d = pd.DataFrame([f['properties'] for f in feats])                                          # verbatim
        raw = d
        steps['values'] += len(d)                                                                   # verbatim
        d = d[d.approval_status == 'Approved']; steps['approved'] += len(d)                         # verbatim
        q = d.qualifier                                                                             # verbatim
        d = d[q.isna() | q.astype(str).isin(['', 'None', '[]', 'nan'])]; steps['no_qualifier'] += len(d)   # verbatim
        d = d.assign(oxygen=pd.to_numeric(d.value, errors='coerce'))                                # verbatim
        d = d[d.oxygen.between(0, 30)]; steps['in_range'] += len(d)                                 # verbatim
        t = pd.to_datetime(d.time, utc=True, errors='coerce') + pd.Timedelta(hours=float(row.std_offset_h))   # verbatim
        d = d.assign(time=t.dt.tz_localize(None)).dropna(subset=['time'])                           # verbatim
        d = d[d.time.dt.month.between(6, 9) & (d.time.dt.year == int(y))]                           # verbatim
        d = d[d.time.dt.minute.mod(15).eq(0) & d.time.dt.second.eq(0)]; steps['quarter_hour_in_season'] += len(d)   # verbatim
        parts.append(d[['time', 'oxygen']])                                                         # verbatim
        # parse-consistency check (both modes): time parsing over all rows gives the frozen loader's kept timestamps
        tl = (pd.to_datetime(raw.time, utc=True, errors='coerce') + off).dt.tz_localize(None)
        assert tl.loc[d.index].equals(d.time), (row.site, y)
        if classify:
            r = classify_response(raw, y, off, P, MARGINS)
            assert np.array_equal(r['kept_time'], d.time.to_numpy('datetime64[ns]').astype('int64')), (row.site, y)
            assert np.array_equal(r['kept_val'], d.oxygen.to_numpy(float)), (row.site, y)
            acc['served_days'] += r['served_days']; acc['null_value_rows'] += r['null_value_rows']; acc['counts'] += r['counts']
            for mm in MARGINS:
                acc['poss'][mm] += r['poss'][mm]
                if r['fills'][mm] is not None:
                    acc['fills'][mm].append(r['fills'][mm])
    kept = pd.concat(parts).assign(station=row.site) if parts else None                             # as load_site's return
    return kept, acc


# ------------------------------------------------------------------ pipeline
def run_all(S, man, props, classify):
    steps = dict(values=0, approved=0, no_qualifier=0, in_range=0, quarter_hour_in_season=0, missing_responses=0)
    variants = ['none'] + ([m for m in MARGINS] if classify else [])
    VS = {v: ([], []) for v in variants}
    site_info = []
    for st, g in S.groupby('state'):
        frames = {v: [] for v in variants}
        for r in g.itertuples():
            P, max_ref = gauge_periods(props, r.series)
            kept, acc = load_site_variant(r, man, steps, P, classify)
            site_info.append(dict(site=r.site, state=st, n_summers=len(str(r.summers).split(';')), max_ref=max_ref,
                                  has_threshold=bool(P), thr_class=thr_class(P, max_ref), **({'acc': acc} if classify else {})))
            if kept is not None:
                frames['none'].append(kept)
            for mm in variants[1:]:
                f = [kept] if kept is not None else []
                f += [x.assign(station=r.site) for x in acc['fills'][mm]]
                if f:
                    frames[mm].append(pd.concat(f) if len(f) > 1 else f[0])
            if classify:
                acc['fills'] = None
        for v in variants:
            if not frames[v]:
                continue
            vv, mm_ = matrix_rows(dedup(pd.concat(frames[v])), st)
            VS[v][0].extend(vv); VS[v][1].extend(mm_)
    out = {}
    for v in variants:
        out[v] = (np.concatenate(VS[v][0]), pd.concat(VS[v][1], ignore_index=True))
    return steps, out, site_info


def evaluate(V, M, label):
    """rivers_run.__main__ from 'supports' to the primary contrast, unchanged in logic."""
    _, full = supports(V)
    w = windows(M, full, range(2021, 2025))
    T = RR.listing(V, w)
    P = T[(T.threshold == 4.0) & (T.cadence == 4)]
    exc = P.T_time > .10
    ev = dict(exceeding_sites=int(exc.sum()), exceeding_states=int(P[exc].state.nunique()), non_exceeding_sites=int((~exc).sum()))
    ev['evaluable'] = ev['exceeding_sites'] >= 10 and ev['exceeding_states'] >= 5 and ev['non_exceeding_sites'] >= 10
    support = dict(sites_with_days=int(M.station.nunique()), site_days_87=int(len(M)), site_days_seven_hours=int(full.sum()),
                   sites_eligible=int(w.station.nunique()), states_eligible=int(w.network.nunique()))
    prim = RR.contrast(P, label) if ev['evaluable'] else dict(analysis=label, result='NOT EVALUABLE')
    return dict(full=full, w=w, T=T, P=P, ev=ev, support=support, prim=prim)


# ------------------------------------------------------------------ descriptive tables
def site_tables(site_info, M, full, V, elig, truth_exc):
    """Per-site table (outputs 2, 3) and per-site x hour table (outputs 1, 4)."""
    with_days = set(M.station)
    D = M[['station']].assign(full=full)
    for h in CAND:
        D[f'lack_{h:02d}'] = np.isnan(V[:, h * 4])
    per = D.groupby('station').agg(days87=('full', 'size'), days7=('full', 'sum'),
                                   **{f'lack_{h:02d}': (f'lack_{h:02d}', 'sum') for h in CAND})
    srows, hrows = [], []
    for s in site_info:
        site = s['site']; a = s['acc']
        grp = 'eligible' if site in elig else ('ineligible' if site in with_days else 'no_day_87')
        tc = ('exceeding' if truth_exc[site] else 'other') if grp == 'eligible' else 'none'
        rec = dict(site=site, state=s['state'], group=grp, truth_class=tc, thr_class=s['thr_class'], max_ref=s['max_ref'],
                   served_days=a['served_days'], days_in_summers=122 * s['n_summers'], null_value_rows=a['null_value_rows'])
        if site in per.index:
            p = per.loc[site]
            rec.update(days87=int(p.days87), days7=int(p.days7), **{f'lack_{h:02d}': int(p[f'lack_{h:02d}']) for h in CAND})
        else:
            rec.update(days87=0, days7=0, **{f'lack_{h:02d}': 0 for h in CAND})
        assert rec['days87'] <= rec['served_days'] <= rec['days_in_summers'], rec
        srows.append(rec)
        for sl in range(96):
            hrec = dict(site=site, group=grp, truth_class=tc, thr_class=s['thr_class'], slot=sl, hour=sl // 4,
                        expected=a['served_days'])
            hrec.update({c: int(a['counts'][j, sl]) for j, c in enumerate(CATS)})
            hrec.update({f'poss_{m}': int(a['poss'][m][sl]) for m in MARGINS})
            assert sum(hrec[c] for c in CATS) == hrec['expected'], hrec
            hrows.append(hrec)
    return pd.DataFrame(srows), pd.DataFrame(hrows)


def agg_qh(H):
    g = H[['expected', *CATS, *[f'poss_{m}' for m in MARGINS]]].sum()
    out = {c: int(g[c]) for c in g.index}
    e = g['expected']
    for c in CATS[:-1]:
        out[f'share_{c}'] = g[c] / e if e else np.nan
    out['share_removed'] = (e - g['kept']) / e if e else np.nan
    for m in MARGINS:
        out[f'share_poss_{m}_of_absent'] = g[f'poss_{m}'] / g['absent'] if g['absent'] else np.nan
        out[f'share_poss_{m}_of_expected'] = g[f'poss_{m}'] / e if e else np.nan
    return out


def agg_days(Sx):
    out = dict(gauges=int(len(Sx)), served_days=int(Sx.served_days.sum()), days87=int(Sx.days87.sum()), days7=int(Sx.days7.sum()),
               days_in_summers=int(Sx.days_in_summers.sum()))
    out['lost_87'] = out['served_days'] - out['days87']; out['lost_seven_hours'] = out['days87'] - out['days7']
    sd = out['served_days']
    out['share_lost_87'] = out['lost_87'] / sd if sd else np.nan
    out['share_lost_seven_hours'] = out['lost_seven_hours'] / sd if sd else np.nan
    out['share_lost_both'] = (out['lost_87'] + out['lost_seven_hours']) / sd if sd else np.nan
    out['share_lost_seven_hours_of_days87'] = out['lost_seven_hours'] / out['days87'] if out['days87'] else np.nan
    out['days_in_summers_without_served_value'] = out['days_in_summers'] - sd
    for h in CAND:
        k = int(Sx[f'lack_{h:02d}'].sum())
        out[f'lack_{h:02d}'] = k
        out[f'share_lack_{h:02d}'] = k / out['days87'] if out['days87'] else np.nan
    return out


def table_L(Sdf, Hdf):
    rows = []
    groups = [('eligible', ['eligible']), ('ineligible', ['ineligible']), ('all_with_days', ['eligible', 'ineligible']),
              ('no_day_87', ['no_day_87'])]
    for gname, gs in groups:
        Sx = Sdf[Sdf.group.isin(gs)]; Hx = Hdf[Hdf.group.isin(gs)]
        cuts = [('total', None), ('truth_class', 'truth_class'), ('thr_class', 'thr_class')]
        for split, col in cuts:
            levels = [None] if col is None else sorted(Sx[col].unique())
            for lv in levels:
                sx = Sx if col is None else Sx[Sx[col] == lv]
                hx = Hx if col is None else Hx[Hx[col] == lv]
                rows.append(dict(group=gname, split=split, level='all' if lv is None else lv, hour='all',
                                 **agg_qh(hx), **agg_days(sx)))
        for hr in range(24):
            rows.append(dict(group=gname, split='hour', level=str(hr), hour=hr, **agg_qh(Hx[Hx.hour == hr])))
        for h in CAND:
            rows.append(dict(group=gname, split='slot', level=f'{h:02d}:00', hour=h, **agg_qh(Hx[Hx.slot == h * 4])))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ self-test on a constructed response
def selftest():
    off = pd.Timedelta(hours=-5)
    def utc(lst):                       # LST string -> UTC ISO string
        return (pd.Timestamp(lst) - off).strftime('%Y-%m-%dT%H:%M:%S+00:00')
    rows = [('2021-05-31 23:00', '0.5', 'Approved', None),
            ('2021-06-01 00:00', '5.0', 'Approved', None),
            ('2021-06-01 00:45', '1.2', 'Approved', None),
            ('2021-06-01 01:30', '1.4', 'Provisional', None),
            ('2021-06-01 02:00', '1.8', 'Approved', ['Eqp']),
            ('2021-06-01 02:15', '45.0', 'Approved', None),
            ('2021-06-01 02:30', '6.0', 'Approved', None),
            ('2021-06-01 02:30', '6.1', 'Approved', None),
            ('2021-06-01 02:40', '1.0', 'Approved', None),
            ('2021-06-01 03:00', '1.3', 'Approved', None),
            ('2021-06-01 03:15', '7.0', 'Approved', None),
            ('2021-06-01 03:15', '7.0', 'Approved', None),
            ('2021-06-01 04:00', None, 'Approved', None),
            ('2021-10-01 00:00', '0.2', 'Approved', None)]
    raw = pd.DataFrame([dict(time=utc(t), value=v, approval_status=a, qualifier=q) for t, v, a, q in rows])
    allp = [(pd.Timestamp('1900-01-01', tz='UTC'), pd.Timestamp('2100-01-01', tz='UTC'), 1.0)]
    r = classify_response(raw, 2021, off, allp, MARGINS)
    c = dict(zip(CATS, r['counts'].sum(1)))
    assert r['served_days'] == 1 and r['null_value_rows'] == 1
    assert c == dict(absent=88, not_approved=1, qualified=1, out_of_range=1, conflicting=1, kept=4), c
    assert list(np.flatnonzero(r['counts'][5])) == [0, 3, 12, 13] and list(np.flatnonzero(r['counts'][1])) == [6]
    assert list(np.flatnonzero(r['counts'][2])) == [8] and list(np.flatnonzero(r['counts'][3])) == [9]
    assert list(np.flatnonzero(r['counts'][4])) == [10] and r['counts'][0].sum() == 88 and r['counts'].sum() == 96
    assert list(np.flatnonzero(r['poss'][0.5])) == [4, 5, 11] and list(np.flatnonzero(r['poss'][1.0])) == [4, 5, 7, 11]
    f = r['fills'][0.5]
    assert list(f.time.dt.strftime('%H:%M')) == ['01:00', '01:15', '02:45'] and (f.oxygen == 0.5).all()
    assert list(r['fills'][1.0].time.dt.strftime('%H:%M')) == ['01:00', '01:15', '01:45', '02:45']
    assert len(r['kept_time']) == 7
    # theta = 0, a period not covering the day, and no period: nothing possibly suppressed
    for P in ([(allp[0][0], allp[0][1], 0.0)],
              [(pd.Timestamp('2022-01-01', tz='UTC'), pd.Timestamp('2100-01-01', tz='UTC'), 1.0)], []):
        r2 = classify_response(raw, 2021, off, P, MARGINS)
        assert all(r2['poss'][m].sum() == 0 for m in MARGINS) and all(r2['fills'][m] is None for m in MARGINS)
    # theta varying in time: period with 2.0 covering only 01:45 LST -> 01:45 possibly suppressed at 0.5 (1.4, 1.8 <= 2.5)
    p2 = allp + [(pd.Timestamp('2021-06-01 06:45', tz='UTC'), pd.Timestamp('2021-06-01 06:45', tz='UTC'), 2.0)]
    r3 = classify_response(raw, 2021, off, p2, MARGINS)
    assert r3['poss'][0.5].sum() == 4 and float(r3['fills'][0.5].set_index(r3['fills'][0.5].time.dt.strftime('%H:%M')).oxygen['01:45']) == 1.0
    # filled frame passes through dedup and matrix_rows
    kept = pd.DataFrame(dict(time=r['kept_time'].astype('datetime64[ns]'), oxygen=r['kept_val'])).assign(station='X')
    vv, mm = matrix_rows(dedup(pd.concat([kept, r['fills'][0.5].assign(station='X')])), 'S')
    assert vv == [] or all(len(x) == 0 for x in vv)
    # aggregation
    H = pd.DataFrame([dict(site='a', group='eligible', truth_class='other', thr_class='0_to_1', slot=0, hour=0, expected=8, absent=4,
                           not_approved=1, qualified=0, out_of_range=0, conflicting=0, kept=3, **{'poss_0.5': 1, 'poss_1.0': 2}),
                      dict(site='b', group='eligible', truth_class='exceeding', thr_class='gt1', slot=28, hour=7, expected=4, absent=0,
                           not_approved=0, qualified=0, out_of_range=0, conflicting=0, kept=4, **{'poss_0.5': 0, 'poss_1.0': 0})])
    Sx = pd.DataFrame([dict(site='a', group='eligible', truth_class='other', thr_class='0_to_1', served_days=10, days87=6, days7=5,
                            days_in_summers=122, **{f'lack_{h:02d}': (1 if h == 7 else 0) for h in CAND}),
                       dict(site='b', group='eligible', truth_class='exceeding', thr_class='gt1', served_days=10, days87=10, days7=10,
                            days_in_summers=122, **{f'lack_{h:02d}': 0 for h in CAND})])
    a = agg_qh(H)
    assert a['share_absent'] == 4 / 12 and a['share_removed'] == 5 / 12 and a['share_poss_0.5_of_absent'] == .25
    d = agg_days(Sx)
    assert d['lost_87'] == 4 and d['lost_seven_hours'] == 1 and d['share_lost_both'] == 5 / 20 and d['share_lack_07'] == 1 / 16
    L = table_L(Sx.assign(state='s', max_ref=1.0, null_value_rows=0), H)
    t = L[(L.group == 'eligible') & (L.split == 'total')].iloc[0]
    assert t.share_removed == 5 / 12 and t.share_lost_both == 5 / 20
    assert L[(L.group == 'eligible') & (L.split == 'slot') & (L.level == '07:00')].iloc[0].expected == 4
    assert L[(L.group == 'eligible') & (L.split == 'hour') & (L.level == '0')].iloc[0].absent == 4
    assert L[(L.group == 'eligible') & (L.split == 'truth_class') & (L.level == 'other')].iloc[0].share_lost_87 == .4
    return True


# ------------------------------------------------------------------ main
def integrity(steps, ev0, site_info, props):
    assert steps == KNOWN_SUPPORT, steps
    s = ev0['support']
    for k in ('site_days_87', 'site_days_seven_hours', 'sites_with_days', 'sites_eligible', 'states_eligible'):
        assert s[k] == KNOWN[k], (k, s[k])
    L = pd.read_csv(W / 'r2R/R_site_listing.csv.gz', float_precision='round_trip')
    pd.testing.assert_frame_equal(ev0['T'].reset_index(drop=True), L, check_exact=True, check_dtype=False)
    prim = json.load(open(W / 'r2R/R_primary.json'))
    for k in PRIMARY_KEYS:
        assert ev0['prim'][k] == prim[k], (k, ev0['prim'][k], prim[k])
    elig = set(ev0['P'].site)
    assert len(elig) == 517 and len(set(ev0['w'].station)) == 517
    inel = s['sites_with_days'] - s['sites_eligible']
    assert inel == KNOWN['ineligible']
    assert int((ev0['P'].T_time > .10).sum()) == KNOWN['exceeding']
    sc = json.load(open(W / 'r2R/R_suppression_check.json'))
    E = [x for x in site_info if x['site'] in elig]
    thr = [x for x in E if x['has_threshold']]
    assert len(E) == sc['gauges'] and len(thr) == sc['with_suppression_threshold']
    assert sum(x['max_ref'] <= 1.0 for x in thr) == sc['threshold_le_1']
    vc = pd.Series([x['max_ref'] for x in thr]).value_counts().sort_index()
    assert {float(k): int(v) for k, v in vc.items()} == {float(k): int(v) for k, v in sc['threshold_values'].items()}
    cls = pd.Series([x['thr_class'] for x in E]).value_counts().to_dict()
    assert cls.get('0_to_1') == 202 and cls.get('gt1') == 88 and cls.get('none_or_le0') == 517 - 290, cls
    return prim, s


def spot_check(S, man, site_info):
    """rivers_run.load_site (frozen) equals the variant's kept frame on spot-check gauges."""
    picks = list(S.groupby('state').head(1).site.iloc[:3]) + [x['site'] for x in site_info if x['thr_class'] == 'gt1'][:2]
    for site in picks:
        r = next(S[S.site == site].itertuples())
        st1 = dict(values=0, approved=0, no_qualifier=0, in_range=0, quarter_hour_in_season=0, missing_responses=0)
        st2 = dict(st1)
        a = RR.load_site(r, man, st1)
        b, _ = load_site_variant(r, man, st2, [], False)
        assert st1 == st2
        if a is None:
            assert b is None
        else:
            pd.testing.assert_frame_equal(a, b, check_exact=True)
    return picks


def main(check_only):
    assert selftest()
    S = pd.read_csv(W / 'rivers/river_sites.csv'); man = pd.read_csv(W / 'rivers/river_manifest.csv')
    props = load_props()
    steps, VM, site_info = run_all(S, man, props, classify=not check_only)
    V0, M0 = VM['none']
    ev0 = evaluate(V0, M0, 'primary: 4.0 mg/l, four-weekly')
    prim, sup = integrity(steps, ev0, site_info, props)
    picks = spot_check(S, man, site_info)
    print('integrity OK')
    print('reproduced support:', steps)
    print('reproduced support (days, gauges):', sup, '| selected but ineligible:', sup['sites_with_days'] - sup['sites_eligible'])
    print('reproduced r2R/R_site_listing.csv.gz exactly; R_primary.json:', {k: ev0['prim'][k] for k in PRIMARY_KEYS})
    print('reproduced R_suppression_check.json threshold summary (488 with threshold; 202 in (0, 1.0]; 88 above 1.0)')
    print('rivers_run.load_site spot check equal on', picks)
    if check_only:
        return
    # ---------------- new quantities (full mode only)
    OUT.mkdir(exist_ok=True)
    elig = set(ev0['P'].site)
    truth_exc = dict(zip(ev0['P'].site, ev0['P'].T_time > .10))
    Sdf, Hdf = site_tables(site_info, M0, ev0['full'], V0, elig, truth_exc)
    assert (Sdf.group == 'ineligible').sum() == 43 and (Sdf.group == 'eligible').sum() == 517
    L = table_L(Sdf, Hdf)
    bound = {}
    for m in MARGINS:
        Vm, Mm = VM[m]
        e = evaluate(Vm, Mm, f'bound: possibly suppressed filled with theta/2, margin {m} mg/l')
        pr = e['prim']
        bound[str(m)] = dict(support=e['support'], evaluability=e['ev'], primary=pr,
                             eligible_gauges=e['support']['sites_eligible'], truly_exceeding_gauges=e['ev']['exceeding_sites'],
                             FA_07=pr.get('FA_07'), FA_12=pr.get('FA_12'), FI_07=pr.get('FI_07'), FI_12=pr.get('FI_12'),
                             dBER=pr.get('dBER'), lo=pr.get('lo'), hi=pr.get('hi'))
    el = L[(L.group == 'eligible')]
    tot = el[el.split.eq('total')].iloc[0]
    def lv(split, level):
        x = el[el.split.eq(split) & el.level.astype(str).eq(level)]
        return x.iloc[0] if len(x) else None
    sent = dict(X=tot.share_removed, X1=lv('truth_class', 'exceeding').share_removed, X2=lv('truth_class', 'other').share_removed,
                X07_hour=lv('hour', '7').share_removed, X12_hour=lv('hour', '12').share_removed,
                X07_slot=lv('slot', '07:00').share_removed, X12_slot=lv('slot', '12:00').share_removed,
                D=tot.share_lost_both, components=dict(absent=tot.share_absent, not_approved=tot.share_not_approved,
                                                       qualified=tot.share_qualified, out_of_range=tot.share_out_of_range,
                                                       conflicting=tot.share_conflicting))
    b5 = bound['0.5']; sh = tot['share_poss_0.5_of_absent']
    if sh < .01:
        variant = 'fewer than 1% possibly suppressed: no Results sentence; Methods sentence'
    elif b5['lo'] is None or b5['dBER'] is None or not np.isfinite(b5['lo']):
        variant = 'undefined'
    elif b5['lo'] <= 0 <= b5['hi']:
        variant = 'interval includes 0'
    elif b5['dBER'] >= .05:
        variant = '>= 5 points, interval excludes 0'
    elif b5['dBER'] > 0:
        variant = 'above 0 and below 5, interval excludes 0'
    else:
        variant = 'none of the fixed variants (dBER <= 0 with interval excluding 0)'
    out = dict(part='i', label='post hoc', spec='_review/roundB_spec.md', seed_part_i=SEED_I, contrast_seed=RR.SEED, B=RR.B,
               integrity=dict(support=steps, support_days=sup, R_primary={k: prim[k] for k in PRIMARY_KEYS}),
               groups=Sdf.group.value_counts().to_dict(),
               thr_class_by_group=Sdf.groupby(['group', 'thr_class']).size().unstack(fill_value=0).to_dict('index'),
               table_L=L.to_dict('records'),
               possibly_suppressed=dict(margin_0_5=dict(eligible=int(tot['poss_0.5']), share_of_absent_eligible=tot['share_poss_0.5_of_absent']),
                                        margin_1_0=dict(eligible=int(tot['poss_1.0']), share_of_absent_eligible=tot['share_poss_1.0_of_absent'])),
               bound=bound, as_run={k: prim[k] for k in PRIMARY_KEYS},
               section5_methods_values=sent, section5_results_variant_mechanical=variant)
    Hdf.to_csv(OUT / 'Y_i_site_hour.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
    Sdf.to_csv(OUT / 'Y_i_sites.csv', index=False)
    L.to_csv(OUT / 'Y_i_table_L.csv', index=False)
    json.dump(out, open(OUT / 'Y_i.json', 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    print('written', OUT / 'Y_i.json')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--check-only', action='store_true')
    main(ap.parse_args().check_only)
