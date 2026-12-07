"""Texas AU 2311_03 case: gate and replay (specification _review/texas_2311_spec.md v2, Amendment 1, SHA-256 6a0fccb0...;
POST HOC case study). Hashed with the specification in TEXAS_FREEZE.txt before the gate is run and before any per-site output.

Usage (from _work):  python texas/tx_replay.py --gate | --run
  --gate  s0: eligible-day counts only (days with >= 87 of 96 valid quarter-hours after the frame's screening) in 2016-09-21..2024-11-30
          and 2017-12-01..2024-11-30, calendar years covered, and whether one ten-day reference set (s3) can be drawn. Prints counts;
          computes no oxygen summary. Writes r2TX/TX_gate.json.
  --run   freeze check; s2 grab replay (H1 07:00, H2 12:00, H3 uniform over 24 h; n = 36 eligible days without replacement in
          2017-12-01..2024-11-30; 2,000 draws per gauge and hour, seed 20261201), s3 24-hour reference (10 eligible days in
          2016-09-21..2024-11-30 under Texas's data-set rule, rejection sampling; 2,000 draws per gauge, seed 20261202), s4 outputs.
          Writes r2TX/TX_results.json and r2TX/TX_table.csv.

Screening (the river frame's, all seasons): approval_status 'Approved'; no qualifier; 0-30 mg/l; UTC shifted by the site's standard
offset (local standard time); exact quarter-hours; conflicting duplicates removed; a day is eligible with >= 87 of 96 valid quarter-hours.
Grab reading: the nearest valid quarter-hour within +-30 min (+-2 slots; ties to the earlier); a missing reading drops the visit and the
rule is applied at the realised n. Exceedance: a reading below the criterion. Thresholds (GUID Appendix A): listing k(n) = smallest k
with P(X >= k | n, 0.10) <= 0.20 and k >= 3; concern c(n) = smallest c with P(X >= c | n, 0.08) <= 0.20; 24-hour methods list at
>= k(10) of 10. Criteria: grab minimum 3.0, grab screening 5.0, 24-h minimum 3.0, 24-h average 5.0; secondary row 1.0 for the grab
minimum and 24-h minimum (state-adopted, under EPA review). No truth class and no error label are computed."""
import gzip, hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import binom

HERE = Path(__file__).parent; W = HERE.parent; R = W.parent
RAW = R / '_repro/data/usgs_texas/raw'; MAN = HERE / 'tx_manifest.csv'; OUT = W / 'r2TX'
SPEC = '_review/texas_2311_spec.md'; FROZEN = (SPEC, '_work/texas/tx_replay.py', '_work/texas/tx_download.py')
SITES = (('USGS-08437710', 'primary (co-located with TCEQ 13260)'), ('USGS-08446500', 'secondary (TCEQ 13257 by metadata; 6.6 km; US 67 boundary)'))
W24 = (pd.Timestamp('2016-09-21'), pd.Timestamp('2024-11-30')); WGR = (pd.Timestamp('2017-12-01'), pd.Timestamp('2024-11-30'))
N_GRAB = 36; DRAWS = 2000; SEED_GRAB = 20261201; SEED_24 = 20261202; MAX_TRIES = 200000
HOURS = (('07:00', 28), ('12:00', 48), ('uniform', None))
SUPPRESSION = {'USGS-08437710': (pd.Timestamp('2016-06-29'), pd.Timestamp('2022-06-17'))}   # readings < 0.2 mg/l withheld (series metadata)


def k_list(n):
    if n < 1:
        return None
    for k in range(3, n + 1):
        if binom.sf(k - 1, n, 0.10) <= 0.20:
            return k
    return None


def c_concern(n):
    if n < 1:
        return None
    for c in range(0, n + 1):
        if binom.sf(c - 1, n, 0.08) <= 0.20:
            return c
    return None


def check_freeze():
    """Hash check against the pre-specification record; not applied in this public copy (see README)."""


def day_matrix(site, series, std_offset_h):
    man = pd.read_csv(MAN)
    parts, steps = [], dict(values=0, approved=0, no_qualifier=0, in_range=0, quarter_hour=0)
    for m in man[(man.series == series) & (man.status == 'ok')].itertuples():
        b = (RAW / m.file).read_bytes()
        assert hashlib.sha256(b).hexdigest() == m.file_sha256, m.file
        feats = json.loads(gzip.decompress(b))['features']
        if not feats:
            continue
        d = pd.DataFrame([f['properties'] for f in feats]); steps['values'] += len(d)
        d = d[d.approval_status == 'Approved']; steps['approved'] += len(d)
        q = d.qualifier
        d = d[q.isna() | q.astype(str).isin(['', 'None', '[]', 'nan'])]; steps['no_qualifier'] += len(d)
        d = d.assign(oxygen=pd.to_numeric(d.value, errors='coerce'))
        d = d[d.oxygen.between(0, 30)]; steps['in_range'] += len(d)
        t = pd.to_datetime(d.time, utc=True, errors='coerce') + pd.Timedelta(hours=float(std_offset_h))
        d = d.assign(time=t.dt.tz_localize(None)).dropna(subset=['time'])
        d = d[d.time.dt.minute.mod(15).eq(0) & d.time.dt.second.eq(0)]; steps['quarter_hour'] += len(d)
        parts.append(d[['time', 'oxygen']])
    f = pd.concat(parts)
    g = f.groupby('time').oxygen.agg(['min', 'max']); s = g.loc[g['min'].eq(g['max']), 'min']      # conflicting duplicates removed
    d = pd.DataFrame(dict(day=s.index.normalize(), slot=s.index.hour * 4 + s.index.minute // 15, ox=s.to_numpy()))
    mtx = d.pivot(index='day', columns='slot', values='ox').reindex(columns=range(96))
    mtx = mtx[(mtx.index >= W24[0]) & (mtx.index <= W24[1])]
    cnt = mtx.notna().sum(1); ok = cnt.ge(87)
    return mtx.loc[ok], steps, cnt


def valid_set(days):
    d = pd.DatetimeIndex(days)
    md = d.month * 100 + d.day
    idx = ((md >= 315) & (md <= 1015)).sum(); crit = ((md >= 701) & (md <= 930)).sum()
    gaps = np.diff(np.sort(d.values)).astype('timedelta64[D]').astype(int)
    return 5 <= idx <= 7 and crit >= 2 and (gaps.min() >= 28 if len(gaps) else True) and d.year.nunique() >= 2


def draw_ref(days, rng):
    for _ in range(MAX_TRIES):
        pick = rng.choice(len(days), 10, replace=False)
        if valid_set(days[pick]):
            return np.sort(pick)
    return None


def reading(row, slot):
    for off in (0, -1, 1, -2, 2):                         # nearest valid quarter-hour within +-30 min, ties to the earlier
        s = slot + off
        if 0 <= s < 96 and not np.isnan(row[s]):
            return row[s]
    return np.nan


def gate():
    OUT.mkdir(exist_ok=True)
    S = pd.read_csv(W / 'rivers/river_sites.csv', dtype=str).set_index('site')
    res = {}
    rng = np.random.default_rng(SEED_24)
    for site, role in SITES:
        mtx, steps, cnt = day_matrix(site, S.loc[site, 'series'], S.loc[site, 'std_offset_h'])
        days = mtx.index
        # deviation 1 (reporting addition, before the gate): failing days that are near-complete (48-86 valid
        # quarter-hours), inside and outside the USGS below-threshold suppression period; counts of slots only, no value read
        sup = SUPPRESSION.get(site); near = cnt[(cnt >= 48) & (cnt < 87)]
        ins = near[(near.index >= sup[0]) & (near.index <= sup[1])] if sup else near.iloc[:0]
        span_in = int(((cnt.index >= sup[0]) & (cnt.index <= sup[1])).sum()) if sup else 0
        gr = days[(days >= WGR[0]) & (days <= WGR[1])]
        ref = draw_ref(days.values, rng)
        res[site] = dict(role=role, screening_steps=steps, eligible_days_2016_09_21_to_2024_11_30=int(len(days)),
                         eligible_days_2017_12_01_to_2024_11_30=int(len(gr)), calendar_years_grab_window=sorted(set(int(y) for y in gr.year)),
                         eligible_days_by_year_grab_window={str(y): int(n) for y, n in pd.Series(gr.year).value_counts().sort_index().items()},
                         reference_set_drawable=ref is not None,
                         near_complete_failing_days=int(len(near)), near_complete_failing_days_in_suppression_period=int(len(ins)),
                         days_with_any_reading_in_suppression_period=span_in, suppression_period=[str(s.date()) for s in sup] if sup else None,
                         passes=bool(len(gr) >= 36 and len(set(gr.year)) >= 2 and ref is not None))
    json.dump(res, open(OUT / 'TX_gate.json', 'w'), indent=1)
    print(json.dumps(res, indent=1))


def run():
    check_freeze()
    gj = json.load(open(OUT / 'TX_gate.json'))
    S = pd.read_csv(W / 'rivers/river_sites.csv', dtype=str).set_index('site')
    rg = np.random.default_rng(SEED_GRAB); r24 = np.random.default_rng(SEED_24)
    out, rows = {}, []
    for site, role in SITES:
        if not gj[site]['passes']:
            out[site] = dict(role=role, replayed=False); continue
        mtx, _, _ = day_matrix(site, S.loc[site, 'series'], S.loc[site, 'std_offset_h'])
        V = mtx.to_numpy(float); days = mtx.index
        gi = np.flatnonzero((days >= WGR[0]) & (days <= WGR[1]))
        res = dict(role=role, replayed=True, eligible_days_grab=int(len(gi)), eligible_days_24h=int(len(days)), hours={})
        for lab, slot in HOURS:
            lists3 = np.zeros(DRAWS, bool); lists1 = np.zeros(DRAWS, bool); concern = np.zeros(DRAWS, bool)
            b3 = np.zeros(DRAWS); b5 = np.zeros(DRAWS); b1 = np.zeros(DRAWS); nreal = np.zeros(DRAWS)
            for i in range(DRAWS):
                pick = rg.choice(gi, N_GRAB, replace=False)
                slots = rg.integers(0, 96, N_GRAB) if slot is None else np.full(N_GRAB, slot)
                x = np.array([reading(V[p], s) for p, s in zip(pick, slots)]); x = x[~np.isnan(x)]
                n = len(x); nreal[i] = n
                e3, e5, e1 = int((x < 3.0).sum()), int((x < 5.0).sum()), int((x < 1.0).sum())
                b3[i], b5[i], b1[i] = e3, e5, e1
                k, c = k_list(n), c_concern(n)
                lists3[i] = k is not None and e3 >= k; lists1[i] = k is not None and e1 >= k; concern[i] = c is not None and e5 >= c
            se = lambda p: float(np.sqrt(p * (1 - p) / DRAWS))
            res['hours'][lab] = dict(P_grab_min_lists_3=float(lists3.mean()), se_grab_min_lists_3=se(lists3.mean()),
                                     P_grab_screening_concern_5=float(concern.mean()), se_grab_screening_concern_5=se(concern.mean()),
                                     P_grab_min_lists_1=float(lists1.mean()), se_grab_min_lists_1=se(lists1.mean()),
                                     mean_below_3=float(b3.mean()), mean_below_5=float(b5.mean()), mean_below_1=float(b1.mean()),
                                     mean_realised_n=float(nreal.mean()), k36=k_list(N_GRAB), c36=c_concern(N_GRAB),
                                     # deviation 2 (reporting addition): Monte Carlo SEs of the means; no draw changes
                                     se_mean_below_3=float(b3.std(ddof=1) / np.sqrt(DRAWS)), se_mean_below_5=float(b5.std(ddof=1) / np.sqrt(DRAWS)),
                                     se_mean_realised_n=float(nreal.std(ddof=1) / np.sqrt(DRAWS)))
        mins, means = np.nanmin(V, 1), np.nanmean(V, 1)
        l3 = np.zeros(DRAWS, bool); l1 = np.zeros(DRAWS, bool); la = np.zeros(DRAWS, bool); fails = 0
        for i in range(DRAWS):
            pick = draw_ref(days.values, r24)
            if pick is None:
                fails += 1; continue
            l3[i] = (mins[pick] < 3.0).sum() >= k_list(10); l1[i] = (mins[pick] < 1.0).sum() >= k_list(10)
            la[i] = (means[pick] < 5.0).sum() >= k_list(10)
        m = DRAWS - fails
        se = lambda p: float(np.sqrt(p * (1 - p) / max(m, 1)))
        res['24h'] = dict(draws=m, P_24h_min_lists_3=float(l3.sum() / m), se_24h_min_3=se(l3.sum() / m), P_24h_min_lists_1=float(l1.sum() / m),
                          se_24h_min_1=se(l1.sum() / m), P_24h_avg_lists_5=float(la.sum() / m), se_24h_avg_5=se(la.sum() / m), k10=k_list(10))
        out[site] = res
        for lab, h in res['hours'].items():
            rows.append(dict(site=site, role=role, hour=lab, **h))
    json.dump(out, open(OUT / 'TX_results.json', 'w'), indent=1)
    pd.DataFrame(rows).to_csv(OUT / 'TX_table.csv', index=False)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else ''
    if mode == '--gate':
        check_freeze(); gate()
    elif mode == '--run':
        run()
    else:
        sys.exit(__doc__)
