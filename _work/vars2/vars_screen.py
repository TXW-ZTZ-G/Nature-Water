"""Second variables, step 2: screen and grid water temperature and pH exactly as the oxygen records were
(_repro/validation_nerrs.py station_year; _work/extract_E2.py matrix_rows), and align them to the SAME common-support days as
the oxygen listing frame (section_E_plan: load, supports, windows; 77 sites, 2021-2024).
Screen per response: within 1 June - 30 September; authenticated (q == 'A'); flag 0; a physical plausibility range fixed before
any value was looked at (Temp -2 to 45 degC; pH 0 to 14 -- the analogue of oxygen's 0-30 mg/l, far from any criterion);
timestamp exactly on the quarter-hour; conflicting duplicate timestamps removed. Day rule: >= 87 of 96 valid quarter-hours.
OUTCOME-BLIND BY DESIGN: this script reports support only (counts of records, days, sites and eligibility). It computes no
summary of values, no share of readings above or below any threshold, no exceedance fraction and no listing outcome; a
pre-specification is to be hashed before any of those is computed.
Outputs: _work/tables_vars/E2_days_swmp_{Temp,pH}_onframe.npz (values float32 [frame days x 96], NaN where the variable's day
fails the day rule; rows in the order of the oxygen frame table), _work/vars2/vars_screen_counts.csv (per station-summer),
_work/vars2/vars_support.csv (per variable and site)."""
import gzip, json, sys
from pathlib import Path
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[2]; W = R / '_work'; RAW = R / '_repro/data/validation_nerrs/vars'
OUT = W / 'tables_vars'; OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(W))
from section_E_plan import load, supports, windows  # noqa: E402
RANGE = {'Temp': (-2.0, 45.0), 'pH': (0.0, 14.0)}
HOURS = [6, 7, 8, 10, 12, 14, 16]; SLOTS = [h * 4 for h in HOURS]


def screen(code, param, year):
    rows = json.loads(gzip.decompress((RAW / f'{code}.{param}.{year}.json.gz').read_bytes())).get('data') or []
    c = dict(station=code, param=param, year=year, records=len(rows))
    if not rows:
        return c, None
    f = pd.DataFrame(rows).rename(columns={'d': 'time', 'v': 'value', 'q': 'stage', 'f': 'flag'})
    f['time'] = pd.to_datetime(f.time, format='%B, %d %Y %H:%M:%S', errors='coerce')
    f['value'] = pd.to_numeric(f.value, errors='coerce')
    f['flag'] = pd.to_numeric(f.flag.astype(str).str.extract(r'^(-?\d+)\b', expand=False), errors='coerce')
    within = f.time.ge(f'{year}-06-01') & f.time.lt(f'{year}-10-01')
    auth = f.stage.eq('A'); flag0 = f.flag.eq(0)
    lo, hi = RANGE[param]
    inrange = f.value.between(lo, hi)
    valid = within & auth & flag0 & inrange
    sel = f.loc[valid & f.time.eq(f.time.dt.floor('15min')), ['time', 'value']]
    u = sel.groupby('time').value.agg(['min', 'max'])
    good = u.loc[u['min'].eq(u['max']), 'min']
    c.update(in_season=int(within.sum()), authenticated=int((within & auth).sum()), flag0=int((within & auth & flag0).sum()),
             out_of_plausible_range=int((within & auth & flag0 & f.value.notna() & ~inrange).sum()),
             on_grid=len(sel), conflicting=int(u['min'].ne(u['max']).sum()), accepted=len(good))
    return c, good


if __name__ == '__main__':
    V, meta = load('swmp'); _, full = supports(V); w = windows(meta, full, range(2021, 2025))
    w = w.sort_index()
    counts, support = [], []
    for param in RANGE:
        A = np.full((len(w), 96), np.nan, np.float32)
        pos = {k: i for i, k in enumerate(zip(w.station, w.day))}
        for (code, year), _ in w.groupby(['station', 'year']):
            c, good = screen(code, param, int(year))
            counts.append(c)
            if good is None or good.empty:
                continue
            d = pd.DataFrame(dict(day=good.index.normalize(), slot=good.index.hour * 4 + good.index.minute // 15, v=good.to_numpy()))
            m = d.pivot(index='day', columns='slot', values='v').reindex(columns=range(96))
            m = m.loc[m.notna().sum(1).ge(87)]
            for day, row in m.iterrows():
                i = pos.get((code, day))
                if i is not None:
                    A[i] = row.to_numpy(np.float32)
        day_ok = np.isfinite(A).sum(1) >= 87
        hours_ok = day_ok & np.isfinite(A[:, SLOTS]).all(1)
        w[f'{param}_day_ok'] = day_ok; w[f'{param}_hours_ok'] = hours_ok
        np.savez_compressed(OUT / f'E2_days_swmp_{param}_onframe.npz', values=A, network=w.network.to_numpy(str),
                            station=w.station.to_numpy(str), day=w.day.dt.strftime('%Y-%m-%d').to_numpy(str))
    w['all3_hours_ok'] = w.Temp_hours_ok & w.pH_hours_ok
    C = pd.DataFrame(counts); C.to_csv(W / 'vars2/vars_screen_counts.csv', index=False)

    def eligible(mask):   # the listing-frame window rule, applied to the oxygen frame days that also pass for the variable(s)
        m = w.loc[mask]
        per = m.groupby(['station', 'year']).size()
        ok = per[per >= 45].groupby(level=0).size()
        return set(ok.index[ok >= 2])

    sites0 = set(w.station)
    for key, mask in (('Temp', w.Temp_hours_ok), ('pH', w.pH_hours_ok), ('Temp+pH', w.all3_hours_ok)):
        el = eligible(mask)
        g = w.assign(ok=mask).groupby(['network', 'station']).ok.agg(['size', 'sum']).reset_index()
        for _, r in g.iterrows():
            support.append(dict(variable=key, network=r.network, station=r.station, frame_days=int(r['size']),
                                days_with_variable=int(r['sum']), eligible=r.station in el))
        print(f'{key:8s}: frame site-days with the variable at all 7 hours and >=87/96 valid: {int(mask.sum())} of {len(w)} '
              f'({mask.mean():.3f}); eligible sites {len(el)} of {len(sites0)} in {w.loc[w.station.isin(el)].network.nunique()} reserves; '
              f'losing eligibility {len(sites0 - el)}')
    S = pd.DataFrame(support); S.to_csv(W / 'vars2/vars_support.csv', index=False)
    tot = C.groupby('param')[['records', 'in_season', 'authenticated', 'flag0', 'out_of_plausible_range', 'on_grid', 'conflicting', 'accepted']].sum()
    tot['accepted_share_of_in_season'] = (tot.accepted / tot.in_season).round(3)
    print(tot.to_string())
    print('station-summers with no records:', C[C.records.eq(0)].groupby('param').size().to_dict())
