"""C2 (audit round, 2026-12-03; post hoc, descriptive). Fig. 1e: at how many of the 84 impaired sites is the share of days
with a low reading (below 4.0 mg/l) highest strictly before 09:00 (quarter-hour index < 36)?
A site counts as 'before 09:00' only when its maximum share is reached before 09:00 and not also at or after 09:00.
Input: _work/figs/v4/data/fig1e_heatmap.npz (the data the figure draws). Output: _work/r2AUD/C2_fig1e_peak.json."""
import json, sys
from pathlib import Path
import numpy as np

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
W = Path(__file__).resolve().parents[2] / '_work'
z = np.load(W / 'figs/v4/data/fig1e_heatmap.npz')
S = z['share']; site = z['site']
assert S.shape == (84, 96) and np.isfinite(S).all()
mx = S.max(1)
at_max = np.isclose(S, mx[:, None], rtol=0, atol=1e-12)
early = at_max[:, :36].any(1); late = at_max[:, 36:].any(1)
only_early, both, only_late = early & ~late, early & late, ~early & late
out = dict(status='post hoc (audit round, 2026-12-03)', source='_work/figs/v4/data/fig1e_heatmap.npz',
           impaired_sites=int(len(S)), max_strictly_before_0900=int(only_early.sum()),
           max_reached_before_and_after_0900=int(both.sum()), sites_tied=[str(s) for s in site[both]],
           tied_max_share=[float(x) for x in mx[both]], max_at_or_after_0900=int(only_late.sum()),
           max_before_0900_including_ties=int(early.sum()),
           check_peak_qh_lt_36=int((z['peak_qh'] < 36).sum()))
json.dump(out, open(W / 'r2AUD' / 'C2_fig1e_peak.json', 'w', encoding='utf8'), indent=1)
print(json.dumps(out, indent=1))
