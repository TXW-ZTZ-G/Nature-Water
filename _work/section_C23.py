"""Section C2 (date placebo, clean full-season frame) and C3 (ex-ante hour choice), from the rebuilt score tables.

C2: unit = (network, threshold, summer, start phase) with the same station set on all five weekdays.
    real   : per (unit, weekday), best-of-five over HOURS;   placebo: per (unit, hour), best-of-five over WEEKDAYS.
    coverage = uniform-tie shortlist weights (low fraction) . FULL-SEASON low hours (identical across weekdays).
    detections = sum of detected sustained station-days; placebo also with the detected share of scheduled sustained days.
C3: per network x threshold x test summer with >= 2 earlier summers that had scheduled sustained station-days:
    hour chosen by the mean (over earlier summers, each summer equal) of the off-visit coverage share vs of detections;
    ties -> earliest hour. Gain = test-summer coverage share (coverage-chosen) - (detection-chosen), percentage points,
    averaged over the summer's four-weekly schedules. Reproduces archived SWMP values (-0.108 pp, 13; -0.474 pp, 16).
Reserve-cluster bootstrap (10,000) on hierarchical means. Outputs: r2C/C2_*.csv, r2C/C3_*.csv
"""
from pathlib import Path
import numpy as np, pandas as pd

W = Path(__file__).resolve().parents[1] / '_work'; T = W / 'tables'; OUT = W / 'r2C'
HOURS = [8, 10, 12, 14, 16]; TOL = 1e-9; B = 10000
rng = np.random.default_rng(20261206)
KEY = ['network', 'threshold', 'year', 'weekday', 'phase']


def tw(scores, k):
    cut = np.sort(scores)[-k]; high = scores > cut; tied = scores == cut
    return high + tied * ((k - high.sum()) / tied.sum())


def load(code):
    s = pd.concat([pd.read_csv(T / f'scores_{code}.csv.gz'), pd.read_csv(T / f'scores_{code}_A4.csv.gz')], ignore_index=True)
    s = s[s.cadence == 4]
    if code == 'md':
        s = s[s.year <= 2024]
    return s


def per_schedule_hour(s):
    rows = []
    for key, g in s.groupby(KEY + ['hour'], sort=False):
        k = int(g.capacity.iat[0]); frac = (g.low_count / g.visits).to_numpy()
        w = tw(frac, k)
        rows.append((*key, frac.size, tuple(sorted(g.station)), w @ g.fullseason_low_hours.to_numpy(),
                     w @ g.offvisit_low_hours.to_numpy(), g.offvisit_low_hours.sum(), g.detected_sustained_days.sum(),
                     g.sustained_visit_days.sum(), bool(g.cutoff_positive.iat[0]),
                     np.sort(g.fullseason_low_hours.to_numpy())[-k] > 0))
    return pd.DataFrame(rows, columns=KEY + ['hour', 'n', 'stations', 'cov_full', 'cov_off', 'tot_off', 'det', 'ev',
                                            'cutoff_pos_off', 'cutoff_pos_full'])


def argmax_conflict(cov, det):
    return cov.max() - cov[det == det.max()].max() > TOL


def hier_ci(df, col, sw):
    ys = df.groupby(['network', 'year'])[col].mean()
    per = (ys.groupby(level=0).mean() if sw else ys).dropna().to_numpy()
    if len(per) < 2:
        return per.mean() if len(per) else np.nan, np.nan, np.nan, len(per)
    sims = per[rng.integers(0, len(per), (B, len(per)))].mean(1)
    return per.mean(), *np.quantile(sims, [.025, .975]), len(per)


if __name__ == '__main__':
    c2, c3 = [], []
    for code, label in (('swmp', 'SWMP reserves'), ('md', 'Maryland 2020-24'), ('ri', 'Narragansett 2008-11')):
        sw = code == 'swmp'
        P = per_schedule_hour(load(code))
        P = P[P.cutoff_pos_full]
        # ---- C2
        rows = []
        for (net, thr, yr, ph), g in P.groupby(['network', 'threshold', 'year', 'phase']):
            if g.weekday.nunique() != 5 or g.stations.nunique() != 1 or g.groupby('weekday').hour.nunique().min() < 5:
                continue
            for wd, q in g.groupby('weekday'):
                rows.append(dict(network=net, threshold=thr, year=yr, kind='real (hours)', c=argmax_conflict(q.cov_full.to_numpy(), q.det.to_numpy())))
            for h, q in g.groupby('hour'):
                share = np.where(q.ev > 0, q.det / q.ev.where(q.ev > 0, 1), 0.0)
                rows.append(dict(network=net, threshold=thr, year=yr, kind='placebo (weekdays), detections',
                                 c=argmax_conflict(q.cov_full.to_numpy(), q.det.to_numpy())))
                rows.append(dict(network=net, threshold=thr, year=yr, kind='placebo (weekdays), detected share',
                                 c=argmax_conflict(q.cov_full.to_numpy(), share)))
        R = pd.DataFrame(rows); R['c'] = R.c.astype(float)
        for (thr, kind), d in R.groupby(['threshold', 'kind']):
            e, lo, hi, nu = hier_ci(d, 'c', sw)
            c2.append(dict(cohort=label, threshold=thr, kind=kind, tests=len(d), conflicts=int(d.c.sum()), rate=e, lo=lo, hi=hi, clusters=nu))
        # ---- C3
        Q = P[P.cutoff_pos_off].assign(share=lambda x: x.cov_off / x.tot_off)
        ann = Q.groupby(['network', 'threshold', 'year', 'hour']).agg(share=('share', 'mean'), det=('det', 'mean'), ev=('ev', 'mean')).reset_index()
        g3 = []
        for (net, thr), a in ann.groupby(['network', 'threshold']):
            for yr in sorted(a.year.unique()):
                past = a[a.year < yr]
                if past[past.ev > 0].year.nunique() < 2:
                    continue
                hist = past.groupby('hour')[['share', 'det']].mean().reset_index()
                pick = {t: hist.sort_values([t, 'hour'], ascending=[False, True]).hour.iat[0] for t in ('share', 'det')}
                test = Q[(Q.network == net) & (Q.threshold == thr) & (Q.year == yr)]
                tc = test[test.hour == pick['share']].set_index(['weekday', 'phase']).share
                td = test[test.hour == pick['det']].set_index(['weekday', 'phase']).share
                j = (tc - td).dropna()
                if len(j):
                    g3.append(dict(network=net, threshold=thr, year=yr, gain_pp=100 * j.mean(), hour_cov=pick['share'],
                                   hour_det=pick['det'], same_hour=pick['share'] == pick['det']))
        G = pd.DataFrame(g3)
        if len(G):
            G.to_csv(OUT / f'C3_exante_by_summer_{code}.csv', index=False)
            for thr, d in G.groupby('threshold'):
                e, lo, hi, nu = hier_ci(d, 'gain_pp', sw)
                c3.append(dict(cohort=label, threshold=thr, network_summers=len(d), same_hour=int(d.same_hour.sum()),
                               mean_gain_pp_simple=d.gain_pp.mean(), gain_pp=e, lo=lo, hi=hi, clusters=nu))
    C2 = pd.DataFrame(c2); C2.to_csv(OUT / 'C2_date_placebo_fullseason.csv', index=False)
    C3 = pd.DataFrame(c3); C3.to_csv(OUT / 'C3_exante_hour_choice.csv', index=False)
    pd.set_option('display.width', 220)
    print(C2.round(3).to_string(index=False)); print(C3.round(3).to_string(index=False))
