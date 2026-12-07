"""C4 (audit round, 2026-12-03; post hoc sensitivity). Held-out replication (2013-2020) without Grand Bay and Weeks Bay,
the two reserves whose 2015-2020 summers entered earlier work on the same records (_repro/validation_historical_hours.py).
Procedure and seed: heldout_run.contrast (reserve-cluster bootstrap B = 10,000, default_rng(20261125)), applied to the frozen
per-site-window output r2H/H_site_windows.csv with the two reserves removed. Check: the full table reproduces r2H/H_primary.json.
Output: _work/r2AUD/C4_heldout_without_gnd_wkb.json."""
import json, sys
from pathlib import Path
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
W = Path(__file__).resolve().parents[2] / '_work'
sys.path.insert(0, str(W / 'heldout'))
import heldout_run as HR        # noqa: E402  (import has no side effect beyond r2H.mkdir(exist_ok=True))

T = pd.read_csv(W / 'r2H/H_site_windows.csv', dtype={'station': str})
print(sorted(T.network.unique()))
full = HR.contrast(T, 'check')
Hp = json.load(open(W / 'r2H/H_primary.json'))
for k in ('dBER', 'dBER_lo', 'dBER_hi', 'FA_12', 'FA_07', 'FI_12', 'FI_07'):
    assert abs(full[k] - Hp[k]) < 1e-12, (k, full[k], Hp[k])
DROP = ['Grand Bay', 'Weeks Bay']
assert all(d in set(T.network) for d in DROP)
r = HR.contrast(T[~T.network.isin(DROP)], 'held-out replication without Grand Bay and Weeks Bay')
r['status'] = 'post hoc (audit round, 2026-12-03)'
r['reserves_removed'] = DROP
json.dump(r, open(W / 'r2AUD/C4_heldout_without_gnd_wkb.json', 'w', encoding='utf8'), indent=1, default=float)
print(json.dumps(r, indent=1, default=float))
