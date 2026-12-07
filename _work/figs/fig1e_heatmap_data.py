"""Data for Fig. 1e (descriptive reporting addition): one row per truly exceeding site (the 50 river
gauges, then the 34 reserve sites), 96 quarter-hour columns; cell = share of the site's in-season window days with a reading
present at that quarter-hour on which that reading was below 4.0 mg/l. No inference; nothing registered except the legend counts.

Frames are the frozen ones: reserves = section_E_plan load('swmp'), supports, windows 2021-2024; rivers = rivers_run.build(river
sites, manifest), supports, windows 2021-2024 (as rivers_run and Round B). Truly exceeding: section_E_plan.truth T_time > 0.10.
Assertion: the count-weighted row mean, sum over columns of (days below) / sum over columns of (days present), equals the
site's T_time to 1e-12; the unweighted mean over the 96 columns is reported as a diagnostic (largest absolute gap).
Row order: rivers block first, then reserves; within each block by the quarter-hour at which the share below 4.0 is
highest (earliest such quarter-hour if several), ties by the overall share (descending). Writes figs/v4/data/fig1e_heatmap.npz
(matrix, site ids, system, order keys) and fig1e_heatmap_rows.csv."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

W = Path(__file__).resolve().parents[2] / '_work'
for p in (W, W / 'rivers'):
    sys.path.insert(0, str(p))
from section_E_plan import load, supports, windows, truth  # noqa: E402
import rivers_run as RR  # noqa: E402

L = 4.0; OUT = W / 'figs' / 'v4' / 'data'


def rows(V, w, system):
    out = []
    for (net, st), g in w.groupby(['network', 'station']):
        idx = g.index.to_numpy(); T = truth(V, idx, L)[0]
        if not T > .10:
            continue
        v = V[idx].astype(float)                       # days x 96
        present = np.isfinite(v).sum(0); below = (v < L).sum(0)
        with np.errstate(invalid='ignore', divide='ignore'):
            share = np.where(present > 0, below / present, np.nan)
        wmean = below.sum() / present.sum()
        assert abs(wmean - T) <= 1e-12, (st, wmean, T)
        q = int(np.nanargmax(share))
        out.append(dict(system=system, cluster=net, site=st, T_time=float(T), peak_qh=q, peak_share=float(share[q]),
                        unweighted_mean=float(np.nanmean(share)), gap=float(abs(np.nanmean(share) - T)),
                        days=int(len(idx)), min_present=int(present.min()), share=share))
    df = pd.DataFrame(out).sort_values(['peak_qh', 'T_time'], ascending=[True, False], kind='mergesort')
    return df


S_ = pd.read_csv(W / 'rivers/river_sites.csv'); man = pd.read_csv(W / 'rivers/river_manifest.csv')
Vr, M, _ = RR.build(S_, man); _, fr = supports(Vr); R = rows(Vr, windows(M, fr, range(2021, 2025)), 'river')
Ve, meta = load('swmp'); _, fe = supports(Ve); E = rows(Ve, windows(meta, fe, range(2021, 2025)), 'estuary')
assert len(R) == 50 and len(E) == 34, (len(R), len(E))
assert R.cluster.nunique() == 21 and E.cluster.nunique() == 14
D = pd.concat([R, E], ignore_index=True)
X = np.vstack(D.share.to_numpy())
OUT.mkdir(parents=True, exist_ok=True)
np.savez_compressed(OUT / 'fig1e_heatmap.npz', share=X, site=D.site.to_numpy(str), system=D.system.to_numpy(str), cluster=D.cluster.to_numpy(str),
                    T_time=D.T_time.to_numpy(), peak_qh=D.peak_qh.to_numpy())
D.drop(columns='share').to_csv(OUT / 'fig1e_heatmap_rows.csv', index=False)
summary = dict(rows=len(D), rivers=len(R), river_jurisdictions=int(R.cluster.nunique()), reserves_sites=len(E), reserves=int(E.cluster.nunique()),
               max_gap_unweighted_vs_T_time=float(D.gap.max()), median_gap=float(D.gap.median()), nan_cells=int(np.isnan(X).sum()),
               min_days_present_any_cell=int(D.min_present.min()),
               peak_quarter_hour_median={'river': float(R.peak_qh.median() / 4), 'estuary': float(E.peak_qh.median() / 4)},
               peak_before_09={'river': int((R.peak_qh < 36).sum()), 'estuary': int((E.peak_qh < 36).sum())})
json.dump(summary, open(OUT / 'fig1e_heatmap_summary.json', 'w'), indent=1)
print(json.dumps(summary, indent=1))
