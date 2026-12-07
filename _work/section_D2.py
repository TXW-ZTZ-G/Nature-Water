"""Round 2, Section D2 (SI sensitivity; exploratory): sustained-event definition >= 3 h instead of 45 min.

A sustained day = >= 13 consecutive quarter-hour readings below L (a 3-h span; the primary rule, analyze.py, uses 4
readings = 45 min). Rebuilt from the quarter-hour day matrices (E2_days_*), whose 45-min flags reproduce readings_*
exactly (r2D/D0_regression_checks.csv). Only `sustained` (readings) and `detected_sustained_days`,
`sustained_visit_days` (scores) change; everything else is copied.
Then, with the code unchanged except input/output paths:
  section_C.py   -> r2D/D2_C/C1_*       (relabelling null, 1,000 draws)
  section_C23.py -> r2D/D2_C/C2_*, C3_* (date placebo, ex-ante hour choice)
  A6 block of section_A4.py (detections vs coverage across the 60 design cells) -> r2D/D2_A6_*.csv
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

W = Path(__file__).resolve().parents[1] / '_work'; T = W / 'tables'; T2 = W / 'tables_D2'; T2.mkdir(exist_ok=True)
OUT = W / 'r2D'; (OUT / 'D2_C').mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(W))
from section_D import e2_flags, aggregates, attach   # noqa: E402
RUN = 13


def build(code):
    rep = []
    for suf in ('', '_A4'):
        r = pd.read_csv(T / f'readings_{code}{suf}.csv.gz', parse_dates=['day'])
        s = pd.read_csv(T / f'scores_{code}{suf}.csv.gz')
        sus3, _, _ = e2_flags(code, r, RUN)
        rep.append(dict(cohort=code, table=suf or 'base', sustained_45min_days=int(r.sustained.sum()), sustained_3h_days=int(sus3.sum()),
                        site_days=len(r)))
        r2 = r.copy(); r2['sustained'] = sus3
        m = attach(s, aggregates(r2, ['sustained']))
        s2 = s.copy()
        s2['detected_sustained_days'] = m.det_sustained.to_numpy(); s2['sustained_visit_days'] = m.sus_sustained.to_numpy()
        assert (s2.visits == m.n).all() and (s2.low_count == m.low).all()
        r2['day'] = r2.day.dt.strftime('%Y-%m-%d')
        r2.to_csv(T2 / f'readings_{code}{suf}.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
        s2.to_csv(T2 / f'scores_{code}{suf}.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
    return rep


def run_script(name, subs):
    src = (W / name).read_text(encoding='utf8')
    for a, b in subs:
        assert src.count(a) == 1, (name, a)
        src = src.replace(a, b)
    exec(compile(src, f'{name} [D2 paths]', 'exec'), {'__name__': '__main__', '__file__': str(W / name)})


if __name__ == '__main__':
    step = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if step in ('all', 'tables'):
        rows = sum((build(c) for c in ('swmp', 'md', 'ri')), [])
        pd.DataFrame(rows).to_csv(OUT / 'D2_sustained_days.csv', index=False); print(pd.DataFrame(rows), flush=True)
    if step in ('all', 'A6'):
        import section_A4 as A
        KEYS = A.KEYS
        rho, plot, inv = [], [], []
        for label, code in A.COHORTS.items():
            sc = pd.concat([pd.read_csv(T2 / f'scores_{code}.csv.gz'), pd.read_csv(T2 / f'scores_{code}_A4.csv.gz')], ignore_index=True)
            if code == 'md':
                sc = sc.loc[sc.year.le(2024)]
            sc = sc.loc[sc.cutoff_positive]
            b, _ = A.evaluate(sc, 'rule20'); b['cohort'] = label
            inv.append(b.groupby(KEYS + ['cadence', 'hour']).detections.nunique().max())
            for key, d in b.groupby(KEYS):
                ok = d.detections.nunique() > 1 and d.covered_hours.nunique() > 1
                rho.append(dict(cohort=label, network=key[0], threshold=key[1], year=key[2], weekday=key[3], phase=key[4],
                                any_detection=bool(d.detections.max() > 0),
                                spearman=d[['detections', 'covered_hours']].corr(method='spearman').iloc[0, 1] if ok else np.nan))
            for (thr, cad, hour, rule), d in b.groupby(['threshold', 'cadence', 'hour', 'rule']):
                sw = label == 'SWMP reserves'
                plot.append(dict(cohort=label, threshold=thr, cadence_weeks=cad, hour=hour, rule=rule,
                                 mean_detections=A.hier_mean(d, 'detections', sw),
                                 detections_per_visit=A.hier_mean(d.assign(x=d.detections / d.visits), 'x', sw),
                                 mean_regret=A.hier_mean(d, 'regret', sw)))
            print(label, 'A6 done', flush=True)
        print('max distinct detection values across rules within a cadence x hour cell:', max(inv))
        R = pd.DataFrame(rho); R.to_csv(OUT / 'D2_A6_spearman_by_schedule.csv', index=False)
        pd.DataFrame(plot).to_csv(OUT / 'D2_A6_plot_detections_vs_regret.csv', index=False)
        S = R.groupby(['cohort', 'threshold']).agg(schedules=('spearman', 'size'), defined=('spearman', 'count'),
                                                   no_detection=('any_detection', lambda x: int((~x).sum())),
                                                   median=('spearman', 'median'),
                                                   positive_among_defined=('spearman', lambda x: (x.dropna() > 0).mean()),
                                                   positive_all_as_archived=('spearman', lambda x: (x > 0).mean())).reset_index()
        S.to_csv(OUT / 'D2_A6_spearman_summary.csv', index=False); print(S.round(3).to_string(index=False), flush=True)
    if step in ('all', 'C'):
        run_script('section_C23.py', [("T = W / 'tables'; OUT = W / 'r2C'", "T = W / 'tables_D2'; OUT = W / 'r2D' / 'D2_C'")])
        run_script('section_C.py', [("T = W / 'tables'; OUT = W / 'r2C'", "T = W / 'tables_D2'; OUT = W / 'r2D' / 'D2_C'")])
