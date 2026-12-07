"""Reporting addition (Table 1): mean four-weekly sample size of each held-out site-window, a descriptive
count of the replay frame (no outcome). Uses the frozen frame loader and helper unchanged (amplification_run.frame_heldout -> heldout_run
build/site_windows; amplification_run.mean_n4: mean over the 20 weekday x phase four-weekly starts of the window's eligible days).
Output: r2H/H_n4.json (site-windows, median, quartiles, mean). Logged in heldout/REPORTING_ADDITIONS.md."""
import json, sys
from pathlib import Path
import numpy as np

W = Path(__file__).resolve().parents[2] / '_work'; sys.path.insert(0, str(W / 'amplification'))
import amplification_run as AR  # noqa: E402

AR.check_freeze()
Vh, wh, Hs = AR.frame_heldout()
N = AR.mean_n4(wh, ['station', 'window'])
assert len(N) == 182, len(N)
out = dict(site_windows=len(N), sites=int(N.station.nunique()), median_n4=float(np.median(N.n4)), quartiles=np.quantile(N.n4, [.25, .5, .75]).tolist(),
           mean_n4=float(N.n4.mean()), below_10=int((N.n4 < 10).sum()))
json.dump(out, open(W / 'r2H/H_n4.json', 'w'), indent=1)
print(out)
