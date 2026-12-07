"""Reporting supplement to the tidal-stage check (post hoc; no estimate changes): the number of kept readings per schedule in
the stage-balance comparison of tidal_check.py, so that the total-variation distances (which grow as readings fall) can be read
against the 13 random dates. Imports the frozen functions unchanged and repeats the primary-configuration balance loop exactly
(same frame, same stage assignment, same schedule definition and >= 5-reading minimum), recording len(k) instead of distances.
Aggregation as T_balance_summary.csv: median per design and reserve, then median and IQR across reserves.
Output: _work/r2T/T_balance_nreadings.csv."""
import sys
from pathlib import Path
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[2]; W = R / '_work'; OUT = W / 'r2T'
sys.path.insert(0, str(W)); sys.path.insert(0, str(W / 'tidal'))
from tidal_check import series, stage_at  # noqa: E402
from section_E_plan import load, supports, windows, schedule_days  # noqa: E402


def main(rng_min=.10, flags=(0, 3)):
    V, meta = load('swmp'); _, full = supports(V); w = windows(meta, full, range(2021, 2025))
    rows = []
    for (net, st), g in w.groupby(['network', 'station']):
        s, _ = series(st, sorted(g.year.unique()), flags)
        if s is None:
            continue
        st07, st12, rg = [], [], []
        for day in g.day:
            a, r1 = stage_at(s, day + pd.Timedelta(hours=7), rng_min)
            b, r2 = stage_at(s, day + pd.Timedelta(hours=12), rng_min)
            st07.append(a); st12.append(b); rg += [r1, r2]
        g = g.assign(s07=st07, s12=st12)
        med_rg = np.nanmedian(rg) if np.isfinite(rg).any() else np.nan
        if not np.isfinite(med_rg) or med_rg < rng_min:
            continue
        for cad in (4, 2, 1):
            for wd in range(5):
                for ph in range(4):
                    sd = schedule_days(g, cad, wd, ph); k = sd[sd.s07.notna() & sd.s12.notna()]
                    if len(k) >= 5:
                        rows.append(dict(network=net, station=st, design=f'{cad}wk', n_readings=len(k)))
        kk = g[g.s07.notna() & g.s12.notna()]
        if len(kk) >= 13:
            rows.append(dict(network=net, station=st, design='random13', n_readings=13))
        rows.append(dict(network=net, station=st, design='all days', n_readings=len(kk)))
    D = pd.DataFrame(rows)
    per = D.groupby(['design', 'network']).n_readings.median()
    summ = per.groupby(level=0).agg(median='median', q25=lambda x: x.quantile(.25), q75=lambda x: x.quantile(.75))
    summ['schedules'] = D.groupby('design').size(); summ['sites'] = D.groupby('design').station.nunique()
    summ['reserves'] = D.groupby('design').network.nunique()
    summ.to_csv(OUT / 'T_balance_nreadings.csv')
    print(summ.to_string())


if __name__ == '__main__':
    main()
