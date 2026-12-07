"""Wrapper: the amplification addendum's river quantities A_FI and A_FA and the same-window rows, computed by the frozen
functions of amplification_run.py (hash checked against AMPLIFICATION_FREEZE.txt, amendment for deviation 2), with the frozen code
untouched. It reproduces the first half of amplification_run.run_rivers line for line: the river frame (rivers_run.build,
section_E_plan.supports and windows 2021-2024), curves_for with generator seed 20261203, the truth check against
r2R/R_site_listing.csv.gz, and amplification(..., posthoc=False).
Also the same-window (descriptive) straddle rows, exactly as run_rivers (single window).
SKIPPED (held until the frozen remedy is named): the forward straddle test (river_forward: earliest-summer class), which
run_rivers also computes; it will run later with the frozen run_rivers stage.
Because curves_for is the first consumer of the generator in run_rivers, the A_FI and A_FA values equal those the full frozen stage
will produce. Outputs: r2N/A_amplification_rivers.csv and r2N/A_curves_rivers.csv (the same names run_rivers writes); the full
stage, when released, rewrites them identically and adds the straddle files."""
import sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).parent; sys.path.insert(0, str(HERE))
import amplification_run as AR  # noqa: E402

if __name__ == '__main__':
    AR.check_freeze()
    if not (AR.W / 'r2R/R_site_listing.csv.gz').exists():
        sys.exit('the frozen river primary has not run yet')
    import rivers_run as RR
    S = pd.read_csv(AR.W / 'rivers/river_sites.csv'); man = pd.read_csv(AR.W / 'rivers/river_manifest.csv')
    Rl = pd.read_csv(AR.W / 'r2R/R_site_listing.csv.gz'); Rl = Rl[(Rl.threshold == 4.0) & (Rl.cadence == 4)]
    V, M, _ = RR.build(S, man); _, full = AR.supports(V)
    w = AR.windows(M, full, range(2021, 2025))
    rng = np.random.default_rng(AR.SEED_A)
    U = AR.curves_for(V, w, ['network', 'station'], rng)
    chk = U.merge(Rl[['site', 'T_time']], left_on='station', right_on='site', suffixes=('', '_r'))
    assert len(chk) == len(U) and np.allclose(chk.T_time, chk.T_time_r), 'river truth mismatch'
    amp, curves = AR.amplification(U, 'network', 'station', 'rivers', posthoc=False)
    # same-window straddle rows (single window; descriptive), exactly as run_rivers; no generator involved
    H = AR.classify_units(AR.hour_shares(V, w, ['network', 'station']))
    err = Rl.rename(columns={'site': 'station'})[['station', 'T_time', 'Pnot_12', 'Plist_7']].merge(AR.mean_n4(w, ['station']), on='station')
    st = AR.straddle_contrast(H.merge(err, on='station'), 'network', 'station', 'rivers', 'same-window', posthoc=False)
    AR.OUT.mkdir(exist_ok=True)
    pd.DataFrame(amp).to_csv(AR.OUT / 'A_amplification_rivers.csv', index=False)
    pd.DataFrame(curves).to_csv(AR.OUT / 'A_curves_rivers.csv', index=False)
    pd.DataFrame(st).to_csv(AR.OUT / 'A_straddle_rivers_same_window_only.csv', index=False)
    H.assign(dataset='rivers').to_csv(AR.OUT / 'A_straddle_classes_rivers_same_window_only.csv.gz', index=False,
                                      compression={'method': 'gzip', 'mtime': 0})
    with pd.option_context('display.width', 250, 'display.max_columns', 30):
        print(pd.DataFrame(amp).to_string(index=False)); print(pd.DataFrame(st).to_string(index=False))
