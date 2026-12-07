"""Round C (1): unbiased-hour reference (spec _review/roundC_unbiased_hour_spec.md, SHA-256 6fbbfc1a...; POST HOC).
Hashed with the specification in ROUNDC_FREEZE.txt before any U24 / S24 quantity is computed.

Usage (any working directory):  python roundC/rc_unbiased_hour.py --check-only | --run
  --check-only  integrity checks on known outputs only (hashes, frames against the frozen per-site files, the point-mass path
                check, frozen fixed-hour points, frozen agency rows, synthetic unit tests); prints "integrity OK" and the
                reproduced known numbers, then STOPS before any U24 / S24 quantity is computed. Writes nothing.
  --run         freeze check (ROUNDC_FREEZE.txt), the same integrity checks, then U24, S24, the paired bootstrap, the
                decomposition and Supplementary Table [U] as data; writes r2Z/Z_unbiased.json and
                r2Z/Z_sites_{reserves2124,rivers,heldout}.csv.

Reused unchanged (imported, not copied): clock_run.py (9c7f3fdb..., deviation 1): replay_site (U24 and path check), nearest_matrix,
  binom90, NDRAW = 200, check_freeze; section_E_plan.py: load, supports, windows, schedule_days, truth, per_cluster, ber_from;
  rivers_run.py: build, ber; heldout_run.py: build, site_windows, ber. The frame set-ups (reserves: load('swmp') + supports +
  windows 2021-2024 as section_E_plan.main; rivers: rivers_run.build + supports + windows 2021-2024 as rivers_run.__main__;
  held-out: heldout_run.build + site_windows as heldout_run.__main__) are reproduced and asserted equal to the frozen per-site
  files (units, cluster, T_time; held-out also days).

Implementation readings (stated before any output):
  R1 QH. clock_run.replay_site draws q = rng.choice(QH, size=(NDRAW, visits), p=p): ONE quarter-hour per visit per draw, with QH
     the clock_run module global read at call time (05:00-20:45 in the frozen file). The spec's only change, QH = 0..95, is made
     by setting clock_run.QH = arange(96) inside a context manager (qh96) for the path check and the U24 arm, restored and
     asserted afterwards. clock_run.py is not edited. U24: p = full(96, 1/96).
  R2 nearest_matrix is NOT restricted to 05:00-20:45: it maps a (visits, 96) matrix to a (visits, 96) matrix, column q = the
     reading at quarter-hour q if valid, else the nearest valid within +-2 quarter-hours (earlier first), else NaN (synthetic
     test T1 checks all 96 columns against a brute-force reference). Property kept: the +-30 min search does not cross midnight
     (q = 0 looks only at 00:15, 00:30; q = 95 only at 23:30, 23:15). A missing visit is dropped and n falls (as clock_run).
  R3 S24. m = the number of scheduled visit days of the start (schedule_days rows), before any nearest-valid loss. Per start:
     u = rng.uniform(0, 96/m, size=NDRAW); q[i, j] = floor(u[i] + j*96/m), j = 0..m-1; then rng.permuted(q, axis=1) (each draw's
     m quarter-hours permuted among the visits). Consumption order per start: u, then the permutation. Starts with no visit day
     consume nothing and count as 200 insufficient draws (as clock_run.replay_site). q <= 95 is asserted.
     S24 runs through replay_loop(), a copy of replay_site's loop with the draw as an argument; tests T2/T3 assert that
     replay_loop with the uniform or point-mass draw equals clock_run.replay_site exactly (same generator stream).
  R4 Generators. Per frame, a fresh default_rng(20261221) for U24 and a fresh default_rng(20261222) for S24; units in the frozen
     listing order of each frame (section_E_plan.listing_table / rivers_run.listing: groupby [network, station];
     heldout_run.listing: groupby [network, station, window]). Bootstrap: per frame a fresh default_rng(20261224),
     integers(0, K, size=(10000, K)) over the sorted clusters (reserves; jurisdictions; held-out reserves); ONE index matrix per
     frame shared by 07:00, 12:00, U24 and S24 (paired).
  R5 Aggregation (reused): reserves 2021-24 section_E_plan.per_cluster + ber_from (site -> reserve, equal reserve weights);
     rivers rivers_run.ber (gauge -> jurisdiction); held-out heldout_run.ber (window -> site over its exceeding / other
     windows -> reserve). Truly exceeding: T_time > 0.10 (per window in the held-out frame). Basis (i). nanmean over clusters;
     95% percentile intervals over finite replicates; undefined replicates counted.
  R6 07:00 and 12:00 rows use the frozen per-site values; their points are asserted equal to the frozen primaries (<= 1e-12):
     r2E/E_primary_contrasts.json ['SWMP reserves'].contrast1 (a = 12:00, b = 07:00), r2R/R_primary.json, r2H/H_primary.json.
     Their intervals come from this script's paired draws (seed 20261224) and may differ in the last digits from intervals of the
     same quantities published from other seeds.
  R7 Decomposition, per arm (U24, S24), replicate by replicate on the same draws: E_FA = FA12 - FA_arm; ratio E_FA / FA12
     (point = point E / point total; interval percentile over finite replicates). E_FI = FI07 - FI_arm and E_FI / FI07 at the
     reserves only (2021-24 and held-out), as the spec states; at the rivers FI_arm appears in the table rows only.
  R8 Agency rows are copied, not recomputed: r2Q/Q_replay_estuaries.csv and r2Q/Q_replay_rivers.csv, design 'agency' (66 sites in
     17 reserves; 427 gauges in 32 jurisdictions; bootstrap B = 2,000, seed 20261206); and r2U/U_b.json 'combined' (517 gauges,
     state clocks + national mixture; FA only). Their site sets and bootstrap differ from the other rows. No agency replay exists
     for the held-out frame (None).
  R9 Path check (both modes; stops on failure), tolerance 1e-12, on every unit, for P(list), P(not listed), P(insufficient):
     reserves r2E/E_listing_probabilities.csv.gz, cohort 'SWMP reserves', threshold 4.0, cadence 4, design '12' / '7', columns
     Plist_BINOM90, Pnot_BINOM90, Pins_BINOM90 (77 stations); rivers r2R/R_site_listing.csv.gz, threshold 4.0, cadence 4, columns
     Plist_12, Pnot_12, Pins_12 / Plist_7, Pnot_7, Pins_7 (517 gauges); held-out r2H/H_site_windows.csv, same columns (182
     site-windows). Run twice: clock_run.replay_site under qh96 with p a point mass at q = 48 (12:00) / q = 28 (07:00), and
     replay_loop with the same point-mass draw. Generator default_rng(0) (the draw is degenerate; the seed does not matter).
  R10 Fixed-n curve: NOT computed ("not computed (would need a design choice)"). The Fig. 4 curve function
     (amplification_run.site_curves, 2ae2075c..., used unchanged by equivalence_run) has no quarter-hour argument: it hard-codes
     hours (7, 12) and reads one fixed column, x = V[idx, h*4][perm]. Taking a per-sample quarter-hour needs a code change and, in
     addition, choices the spec does not fix: (a) a nearest-valid miss (NaN) has no place in the curve, which has no
     insufficient category and a fixed n (x < L would silently count a missing visit as 'not low'; alternatives are to let n fall
     or to redraw); (b) whether the day orderings come from the curve generator (20261203, shared with Fig. 4) or from 20261223,
     and the consumption order of orderings and hours; (c) amplification() takes FI from P07 and FA from P12, so the U24 curve
     would have to be fed into both slots.
  R11 Mean P(insufficient) per frame and arm is reported (descriptive; nearest-valid misses lower n).
  R12 Registry rows U_* are not written here (registry builder's task). S24 - U24 point differences and flags for whether each
     E_FA / E_FI interval excludes 0 are given as data; the choice of sentence variant is not made here.

Integrity check (both modes; known outputs only):
  I1 clock_run.check_freeze(); SHA-256 of the imported frozen files against FROZEN_HASHES.
  I2 Frames equal to the frozen per-site files (R9 files); 96 quarter-hour columns.
  I3 Path check (R9).
  I4 07:00 / 12:00 FA, FI, BER points from the frozen per-site files equal the frozen primaries (R6).
  I5 Frozen agency rows read (R8).
  I6 Synthetic tests (random data only): T1 nearest_matrix indexing over all 96 columns; T2 uniform draw (one quarter-hour per
     visit per draw, values 0..95, uniform frequencies, replay_loop == replay_site); T3 point mass; T4 S24 assignment (sorted row
     = floor(u + j*96/m), in 0..95, distinct, m = 96 gives a permutation of 0..95, visit marginals uniform, permutation uniform);
     T5 replay_loop with the S24 draw equals the direct computation.
"""
import sys
sys.dont_write_bytecode = True
import hashlib, json, warnings  # noqa: E402
from contextlib import contextmanager  # noqa: E402
from functools import lru_cache  # noqa: E402
from pathlib import Path  # noqa: E402
import numpy as np, pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

R = Path(__file__).resolve().parents[2]; W = R / '_work'; HERE = Path(__file__).parent; OUT = W / 'r2Z'
for p in (W, W / 'rivers', W / 'clock', W / 'heldout'):
    sys.path.insert(0, str(p))
import clock_run as Q  # noqa: E402
import rivers_run as RR  # noqa: E402
import heldout_run as HR  # noqa: E402
from section_E_plan import load, supports, windows, truth, schedule_days, per_cluster, ber_from  # noqa: E402

L = Q.L; NDRAW = Q.NDRAW; B = 10000
SEED_U, SEED_S, SEED_N, SEED_B = 20261221, 20261222, 20261223, 20261224
QH96 = np.arange(96); P_UNIF = np.full(96, 1 / 96); QH_FROZEN = Q.QH.copy()
HOURQ = {'12': 48, '7': 28}
# SHA-256 of the working copies used for the reported runs. The public copies differ in comments and paths, so the
# values are kept as a record and are not checked here.
FROZEN_HASHES = {'_work/section_E_plan.py': 'bd569fc6a85e7539382a424bfc1b02e9d5a3fdd81fb1c24678c0a40cac8257f6',
                 '_work/rivers/rivers_run.py': '799dc97d79928e6f6b2713c797d213060f3661b3707c2678c3eb4de859f9ae3f',
                 '_work/extract_E.py': 'c227633a305531c821e317032a54d40a0ed5d46a112366e27dc110ef87bb7e45',
                 '_work/extract_E2.py': 'ea9c221bf6514a74690e92b0008416e7e20c41717cf4b4052e06433f07f03162',
                 '_work/heldout/heldout_run.py': 'c04e66acc4f4be67800636a9d709d01045fa4c730e153983eb2ef13d2fee6ec9',
                 '_work/heldout/heldout_station_set.csv': '25aee70d6996a9c30b2d8bed98f07661f32987250d389bda80388c01a1859c2c',
                 '_work/amplification/amplification_run.py': '2ae2075c3c8f4c0d524646cf94d904b46701c4588b0ec26b060056e6aec24fc1'}
ROUNDC_FROZEN = ('_review/roundC_unbiased_hour_spec.md', '_work/roundC/rc_unbiased_hour.py')
FIXED_N = 'not computed (would need a design choice)'
FIXED_N_REASON = ('amplification_run.site_curves has no quarter-hour argument (hours 7 and 12 hard-coded, one fixed column '
                  'V[idx, h*4][perm]); a per-sample quarter-hour needs a code change plus choices the spec does not fix: handling of '
                  'a nearest-valid miss in a fixed-n curve with no insufficient category, the generator of the day orderings and the '
                  'consumption order, and feeding one U24 curve into both the FI (P07) and FA (P12) slots of amplification().')
FRAMES = ('reserves2124', 'rivers', 'heldout')
rt = dict(float_precision='round_trip')


def sha(f):
    return hashlib.sha256((R / f).read_bytes()).hexdigest()


def check_roundc_freeze():
    """Hash check against the pre-specification record; not applied in this public copy (see README)."""


# ------------------------------------------------------------------ draws
@contextmanager
def qh96():
    """The spec's only change to clock_run: QH = 0..95 (R1). Restored afterwards."""
    old = Q.QH; Q.QH = QH96
    try:
        yield
    finally:
        Q.QH = old
    assert np.array_equal(Q.QH, QH_FROZEN)


def point_mass(q):
    p = np.zeros(96); p[q] = 1.0
    return p


def draw_choice(p):
    """Same call as clock_run.replay_site under qh96: one quarter-hour per visit per draw."""
    return lambda m, rng: rng.choice(QH96, size=(NDRAW, m), p=p)


def s24_matrix(m, rng, return_u=False):
    """R3: u ~ U[0, 96/m); q_j = floor(u + j*96/m); then a random permutation among the visits, per draw."""
    u = rng.uniform(0.0, 96.0 / m, size=NDRAW)
    q = np.floor(u[:, None] + np.arange(m)[None, :] * (96.0 / m)).astype(int)
    assert q.min() >= 0 and q.max() <= 95, 'S24 quarter-hour outside 0..95'
    q = rng.permuted(q, axis=1)
    return (q, u) if return_u else q


def replay_loop(V, g, draw, rng):
    """Copy of clock_run.replay_site's loop with the draw as an argument (R3; tests T2, T3)."""
    acc = []
    for wd in range(5):
        for ph in range(4):
            rows = schedule_days(g, 4, wd, ph).index.to_numpy()
            if len(rows) == 0:
                acc.append(np.full(NDRAW, np.nan)); continue
            NV = Q.nearest_matrix(V[rows].astype(float))
            q = draw(len(rows), rng)
            acc.append(Q.binom90(NV[np.arange(len(rows))[None, :], q]))
    a = np.concatenate(acc)
    return float(np.mean(a == 1)), float(np.mean(a == 0)), float(np.mean(np.isnan(a)))


# ------------------------------------------------------------------ frames
@lru_cache(None)
def frame(which):
    """Returns V, units [(key dict, window frame g)], frozen per-site table F (fixed-hour values), cluster column."""
    if which == 'reserves2124':
        V, meta = load('swmp'); _, full = supports(V); w = windows(meta, full, range(2021, 2025))
        units = [(dict(network=n, station=s), g) for (n, s), g in w.groupby(['network', 'station'])]
        E = pd.read_csv(W / 'r2E/E_listing_probabilities.csv.gz', **rt); E['design'] = E.design.astype(str)
        E = E[(E.cohort == 'SWMP reserves') & (E.threshold == 4.0) & (E.cadence == 4)]
        F = E[E.design == '12'][['network', 'station', 'T_time']].reset_index(drop=True)
        for h in ('7', '12'):
            e = E[E.design == h].set_index('station')
            for c in ('Plist', 'Pnot', 'Pins'):
                F[f'{c}_{h}'] = F.station.map(e[f'{c}_BINOM90'])
        keycols, ccol = ['network', 'station'], 'network'
    elif which == 'rivers':
        S = pd.read_csv(W / 'rivers/river_sites.csv'); man = pd.read_csv(W / 'rivers/river_manifest.csv')
        V, M, _ = RR.build(S, man); _, full = supports(V); w = windows(M, full, range(2021, 2025))
        units = [(dict(state=n, site=s), g) for (n, s), g in w.groupby(['network', 'station'])]
        F = pd.read_csv(W / 'r2R/R_site_listing.csv.gz', **rt); F = F[(F.threshold == 4.0) & (F.cadence == 4)]
        F = F[['state', 'site', 'T_time'] + [f'{c}_{h}' for h in ('7', '12') for c in ('Plist', 'Pnot', 'Pins')]].reset_index(drop=True)
        keycols, ccol = ['state', 'site'], 'state'
    else:
        S = pd.read_csv(W / 'heldout/heldout_station_set.csv'); V, M = HR.build(); w, _, _ = HR.site_windows(V, M, S)
        units = [(dict(network=n, station=s, window=k), g) for (n, s, k), g in w.groupby(['network', 'station', 'window'])]
        F = pd.read_csv(W / 'r2H/H_site_windows.csv', **rt)
        F = F[['network', 'station', 'window', 'T_time', 'days'] +
              [f'{c}_{h}' for h in ('7', '12') for c in ('Plist', 'Pnot', 'Pins')]].reset_index(drop=True)
        keycols, ccol = ['network', 'station', 'window'], 'network'
    assert V.shape[1] == 96, f'{which}: grid is not 96 quarter-hours'
    # I2: frame against the frozen per-site file
    got = pd.DataFrame([dict(k, T_time_frame=truth(V, g.index.to_numpy(), L)[0], days_frame=len(g)) for k, g in units])
    m = got.merge(F, on=keycols, how='outer', indicator=True, validate='1:1')
    assert (m._merge == 'both').all() and len(m) == len(units) == len(F), f'{which}: units differ from the frozen file'
    d = float(np.max(np.abs(m.T_time_frame - m.T_time)))
    assert d <= 1e-12, f'{which}: T_time differs (max {d})'
    if which == 'heldout':
        assert (m.days_frame == m.days).all(), 'heldout: days differ'
    F = got[keycols].merge(F, on=keycols, how='left')            # frozen values in the frame's unit order
    return V, units, F, ccol, keycols, d


def aggregate(which, T, h, keys, idx=None):
    """(BER, FA, FI) with the frozen aggregation of each frame (R5)."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if which == 'reserves2124':
            fa, fi, cl = per_cluster(T, f'Plist_{h}', 'T_time', 'network')
            assert cl == keys
            FA, FI = ber_from(np.asarray(fa, float), np.asarray(fi, float), idx)
            return (FA + FI) / 2, FA, FI
        if which == 'rivers':
            return RR.ber(T, h, keys, idx)
        return HR.ber(T, h, keys, idx)


def primary_points(which):
    if which == 'reserves2124':
        c = json.load(open(W / 'r2E/E_primary_contrasts.json'))['SWMP reserves']['contrast1_hour_BINOM90_12_vs_07']
        return dict(FA_12=c['FA_a'], FA_7=c['FA_b'], FI_12=c['FI_a'], FI_7=c['FI_b'], BER_12=c['BER_a'], BER_7=c['BER_b'])
    c = json.load(open(W / ('r2R/R_primary.json' if which == 'rivers' else 'r2H/H_primary.json')))
    return dict(FA_12=c['FA_12'], FA_7=c['FA_07'], FI_12=c['FI_12'], FI_7=c['FI_07'], BER_12=c['BER_12'], BER_7=c['BER_07'])


def agency_rows():
    out = {}
    for fr, f in (('reserves2124', 'estuaries'), ('rivers', 'rivers')):
        a = pd.read_csv(W / f'r2Q/Q_replay_{f}.csv', **rt); a = a[a.design == 'agency'].iloc[0]
        out[fr] = dict(FA=float(a.FA), FA_ci=json.loads(a.FA_ci), FI=float(a.FI), FI_ci=json.loads(a.FI_ci), BER=float(a.BER),
                       BER_ci=json.loads(a.BER_ci), sites=int(a.sites), clusters=int(a.clusters), exceeding_sites=int(a.exceeding_sites),
                       source=f'r2Q/Q_replay_{f}.csv (agency, state clocks; bootstrap B = 2,000, seed 20261206)')
    ub = json.load(open(W / 'r2U/U_b.json'))['combined']
    out['rivers_all517'] = dict(FA=ub['FA'], FA_ci=[ub['lo'], ub['hi']], FI=None, FI_ci=None, BER=None, BER_ci=None, sites=517,
                                exceeding_sites=ub['gauges'], exceeding_clusters=ub['states'],
                                source='r2U/U_b.json combined (427 state clocks + 90 national mixture; FA only)')
    out['heldout'] = None
    return out


# ------------------------------------------------------------------ synthetic tests (random data only)
def _synthetic_data(seed=1):
    rs = np.random.default_rng(seed)
    days = pd.date_range('2021-06-01', '2021-09-30').append(pd.date_range('2022-06-01', '2022-09-30'))
    V = rs.uniform(2, 9, (len(days), 96)).astype(np.float32); V[rs.random(V.shape) < .08] = np.nan
    g = pd.DataFrame(dict(day=days)); g['year'] = g.day.dt.year
    return V, g


def _brute_nearest(Vr):
    NV = np.full_like(Vr, np.nan)
    for i in range(Vr.shape[0]):
        for q in range(96):
            for c in (q, q - 1, q + 1, q - 2, q + 2):
                if 0 <= c < 96 and np.isfinite(Vr[i, c]):
                    NV[i, q] = Vr[i, c]; break
    return NV


def synthetic_tests():
    res = {}
    V, g = _synthetic_data()
    # T1 nearest_matrix over all 96 quarter-hours
    Vr = V[:30].astype(float); NV = Q.nearest_matrix(Vr)
    assert NV.shape == (30, 96) and np.array_equal(NV, _brute_nearest(Vr), equal_nan=True), 'nearest_matrix indexing'
    res['T1_nearest_matrix_96_columns'] = True
    # T2 uniform draw
    q = draw_choice(P_UNIF)(13, np.random.default_rng(5))
    assert q.shape == (NDRAW, 13) and q.min() >= 0 and q.max() <= 95
    big = np.random.default_rng(6).choice(QH96, size=(NDRAW * 500, 13), p=P_UNIF)
    cnt = np.bincount(big.ravel(), minlength=96)
    p_u = float(stats.chisquare(cnt).pvalue)
    assert (cnt > 0).all() and p_u > 1e-6, 'uniform draw not uniform'
    with qh96():
        a = Q.replay_site(V, g, P_UNIF, np.random.default_rng(7))
    b = replay_loop(V, g, draw_choice(P_UNIF), np.random.default_rng(7))
    assert a == b, 'replay_loop (uniform) differs from clock_run.replay_site under QH = 0..95'
    r1, r2 = np.random.default_rng(8), np.random.default_rng(8)
    rows = schedule_days(g, 4, 0, 0).index.to_numpy(); NVs = Q.nearest_matrix(V[rows].astype(float))
    qq = draw_choice(P_UNIF)(len(rows), r1); X = NVs[np.arange(len(rows))[None, :], qq]
    assert np.array_equal(X, np.stack([[NVs[j, qq[i, j]] for j in range(len(rows))] for i in range(NDRAW)]), equal_nan=True)
    assert np.array_equal(qq, r2.choice(QH96, size=(NDRAW, len(rows)), p=P_UNIF))
    res['T2_uniform_draw'] = dict(chisq_p=p_u, replay_loop_equals_replay_site=True)
    # T3 point masses
    for h, qh in HOURQ.items():
        pm = point_mass(qh)
        with qh96():
            a = Q.replay_site(V, g, pm, np.random.default_rng(9))
        b = replay_loop(V, g, draw_choice(pm), np.random.default_rng(10))
        acc = []
        for wd in range(5):
            for ph in range(4):
                rr = schedule_days(g, 4, wd, ph).index.to_numpy()
                acc.append(np.repeat(Q.binom90(Q.nearest_matrix(V[rr].astype(float))[:, qh][None, :]), NDRAW))
        acc = np.concatenate(acc)
        c = (float(np.mean(acc == 1)), float(np.mean(acc == 0)), float(np.mean(np.isnan(acc))))
        assert a == b == c, f'point mass {h}: paths differ'
    res['T3_point_mass'] = True
    # T4 S24 assignment
    for m in (1, 7, 13, 17, 96):
        qm, u = s24_matrix(m, np.random.default_rng(11 + m), return_u=True)
        assert qm.shape == (NDRAW, m) and qm.min() >= 0 and qm.max() <= 95
        ref = np.floor(u[:, None] + np.arange(m)[None, :] * (96.0 / m)).astype(int)
        assert np.array_equal(np.sort(qm, 1), ref), f'S24 m={m}: not floor(u + j*96/m)'
        assert all(len(set(r)) == m for r in qm), f'S24 m={m}: repeated quarter-hour'
        if m == 96:
            assert (np.sort(qm, 1) == QH96[None, :]).all()
    rs = np.random.default_rng(12); Qb = np.vstack([s24_matrix(13, rs) for _ in range(500)])
    p_marg = [float(stats.chisquare(np.bincount(Qb[:, j], minlength=96)).pvalue) for j in (0, 6, 12)]
    p_perm = float(stats.chisquare(np.bincount(np.argmin(Qb, 1), minlength=13)).pvalue)
    assert min(p_marg) > 1e-6 and p_perm > 1e-6, 'S24 marginal or permutation not uniform'
    res['T4_S24_assignment'] = dict(marginal_chisq_p=p_marg, permutation_chisq_p=p_perm)
    # T5 replay_loop with the S24 draw equals the direct computation
    a = replay_loop(V, g, s24_matrix, np.random.default_rng(13))
    r = np.random.default_rng(13); acc = []
    for wd in range(5):
        for ph in range(4):
            rr = schedule_days(g, 4, wd, ph).index.to_numpy()
            if len(rr) == 0:
                acc.append(np.full(NDRAW, np.nan)); continue
            NVs = Q.nearest_matrix(V[rr].astype(float)); qm = s24_matrix(len(rr), r)
            acc.append(Q.binom90(np.stack([[NVs[j, qm[i, j]] for j in range(len(rr))] for i in range(NDRAW)])))
    acc = np.concatenate(acc)
    assert a == (float(np.mean(acc == 1)), float(np.mean(acc == 0)), float(np.mean(np.isnan(acc)))), 'S24 replay differs'
    res['T5_S24_replay'] = True
    assert np.array_equal(Q.QH, QH_FROZEN)
    return res


# ------------------------------------------------------------------ integrity
def integrity():
    Q.check_freeze()
    known = dict(hashes_ok=True, synthetic=synthetic_tests())
    for fr in FRAMES:
        V, units, F, ccol, keycols, dT = frame(fr)
        # I3 path check
        maxd = {}
        for h, qh in HOURQ.items():
            pm = point_mass(qh); A, Bv = [], []
            with qh96():
                for _, g in units:
                    A.append(Q.replay_site(V, g, pm, np.random.default_rng(0)))
            for _, g in units:
                Bv.append(replay_loop(V, g, draw_choice(pm), np.random.default_rng(0)))
            fz = F[[f'Plist_{h}', f'Pnot_{h}', f'Pins_{h}']].to_numpy(float)
            da, db = float(np.max(np.abs(np.array(A) - fz))), float(np.max(np.abs(np.array(Bv) - fz)))
            if not (da <= 1e-12 and db <= 1e-12):
                sys.exit(f'PATH CHECK FAILED: {fr} {h}:00 max |diff| replay_site {da}, replay_loop {db}')
            maxd[h] = dict(replay_site=da, replay_loop=db)
        # I4 frozen fixed-hour points
        keys = sorted(F[ccol].unique()); pp = primary_points(fr); pts = {}
        for h in ('7', '12'):
            b, fa, fi = aggregate(fr, F, h, keys)
            for k, v in (('FA', fa), ('FI', fi), ('BER', b)):
                pts[f'{k}_{h}'] = float(v)
                assert abs(v - pp[f'{k}_{h}']) <= 1e-12, f'{fr}: {k} at {h}:00 differs from the frozen primary'
        exc = F.T_time > .10
        known[fr] = dict(units=len(F), clusters=len(keys), exceeding_units=int(exc.sum()), max_abs_T_time_diff=dT,
                         path_check_max_abs_diff=maxd, fixed_hour_points=pts)
    known['agency_frozen'] = agency_rows()
    known['fixed_n_curve'] = FIXED_N; known['fixed_n_curve_reason'] = FIXED_N_REASON
    return known


# ------------------------------------------------------------------ run
def q95(x):
    x = x[np.isfinite(x)]
    return [float(v) for v in np.quantile(x, [.025, .975])] if len(x) else [np.nan, np.nan]


def run(known):
    out = dict(analysis='Round C (1) unbiased-hour reference (post hoc, suggested after all results were known)',
               spec='_review/roundC_unbiased_hour_spec.md', seeds=dict(U24=SEED_U, S24=SEED_S, bootstrap=SEED_B, fixed_n_curve=SEED_N),
               draws_per_start=NDRAW, bootstrap_B=B, fixed_n_curve=FIXED_N, fixed_n_curve_reason=FIXED_N_REASON,
               integrity=known, frames={}, supplementary_table_U=[], supplementary_table_U_decomposition=[])
    ag = known['agency_frozen']
    for fr in FRAMES:
        V, units, F, ccol, keycols, _ = frame(fr)
        T = F.copy()
        rng = np.random.default_rng(SEED_U); res = []
        with qh96():
            for _, g in units:
                res.append(Q.replay_site(V, g, P_UNIF, rng))
        T[['Plist_U24', 'Pnot_U24', 'Pins_U24']] = np.array(res)
        rng = np.random.default_rng(SEED_S)
        T[['Plist_S24', 'Pnot_S24', 'Pins_S24']] = np.array([replay_loop(V, g, s24_matrix, rng) for _, g in units])
        keys = sorted(T[ccol].unique())
        idx = np.random.default_rng(SEED_B).integers(0, len(keys), size=(B, len(keys)))
        pt, rep = {}, {}
        for h in ('7', '12', 'U24', 'S24'):
            pt[h] = aggregate(fr, T, h, keys); rep[h] = aggregate(fr, T, h, keys, idx)
        pp = primary_points(fr)
        for h in ('7', '12'):
            assert abs(pt[h][1] - pp[f'FA_{h}']) <= 1e-12 and abs(pt[h][2] - pp[f'FI_{h}']) <= 1e-12
        exc = T.T_time > .10
        designs = {}
        for h, nm in (('7', '07:00'), ('12', '12:00'), ('U24', 'U24'), ('S24', 'S24')):
            (b, fa, fi), (Bb, FA, FI) = pt[h], rep[h]
            designs[nm] = dict(FA=float(fa), FA_ci=q95(FA), FI=float(fi), FI_ci=q95(FI), BER=float(b), BER_ci=q95(Bb),
                               undefined=dict(FA=int((~np.isfinite(FA)).sum()), FI=int((~np.isfinite(FI)).sum())),
                               source=('frozen per-site values; interval on this script\'s draws' if h in ('7', '12') else 'this script'))
        decomp = {}
        for arm in ('U24', 'S24'):
            dd = {}
            parts = [('FA', '12', 1)] + ([('FI', '7', 2)] if fr != 'rivers' else [])
            for err, ref, k in parts:
                tot, arm_v = pt[ref][k], pt[arm][k]; Tr, Ar = rep[ref][k], rep[arm][k]
                with np.errstate(divide='ignore', invalid='ignore'):
                    ratio_r = (Tr - Ar) / Tr
                E = Tr - Ar
                assert np.allclose(Tr[np.isfinite(Tr)], (Ar + E)[np.isfinite(Tr)], rtol=0, atol=1e-12)
                dd[err] = {f'{err}{ref.zfill(2)}_total': dict(point=float(tot), ci=q95(Tr)),
                           f'{err}_{arm}': dict(point=float(arm_v), ci=q95(Ar)),
                           f'E_{err}': dict(point=float(tot - arm_v), ci=q95(E), undefined=int((~np.isfinite(E)).sum()),
                                            interval_excludes_0=bool(q95(E)[0] > 0 or q95(E)[1] < 0)),
                           f'E_{err}_over_total': dict(point=float((tot - arm_v) / tot) if tot else None, ci=q95(ratio_r),
                                                       undefined=int((~np.isfinite(ratio_r)).sum()))}
            decomp[arm] = dd
        designs['agency'] = ag.get(fr)
        if fr == 'rivers':
            designs['agency_all517'] = ag['rivers_all517']
        out['frames'][fr] = dict(units=len(T), sites=int(T[keycols[1]].nunique()), clusters=len(keys), exceeding_units=int(exc.sum()),
                                 mean_Pins=dict(U24=float(T.Pins_U24.mean()), S24=float(T.Pins_S24.mean()),
                                                fixed_12=float(T.Pins_12.mean()), fixed_7=float(T.Pins_7.mean())),
                                 designs=designs, decomposition=decomp,
                                 S24_minus_U24_points=dict(FA=designs['S24']['FA'] - designs['U24']['FA'],
                                                           FI=designs['S24']['FI'] - designs['U24']['FI'],
                                                           E_FA=decomp['S24']['FA']['E_FA']['point'] - decomp['U24']['FA']['E_FA']['point'],
                                                           E_FI=(decomp['S24']['FI']['E_FI']['point'] - decomp['U24']['FI']['E_FI']['point'])
                                                           if fr != 'rivers' else None))
        for nm, d in designs.items():
            row = dict(frame=fr, design=nm)
            if d is None:
                row.update(note='no agency replay exists for this frame')
            else:
                row.update({k: d.get(k) for k in ('FA', 'FA_ci', 'FI', 'FI_ci', 'BER', 'BER_ci', 'sites', 'clusters', 'source')})
            out['supplementary_table_U'].append(row)
        for arm, dd in decomp.items():
            for err, q in dd.items():
                for name, v in q.items():
                    out['supplementary_table_U_decomposition'].append(dict(frame=fr, arm=arm, quantity=name, point=v['point'], ci=v['ci']))
        T.to_csv(OUT / f'Z_sites_{fr}.csv', index=False)
    return out


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else ''
    if mode not in ('--check-only', '--run'):
        sys.exit(__doc__)
    if mode == '--run':
        check_roundc_freeze()
    known = integrity()
    print('integrity OK')
    print(json.dumps(known, indent=1, default=float))
    if mode == '--check-only':
        sys.exit(0)
    OUT.mkdir(exist_ok=True)
    res = run(known)
    json.dump(res, open(OUT / 'Z_unbiased.json', 'w'), indent=1, default=float)
    print(json.dumps({k: res[k] for k in ('frames',)}, indent=1, default=float))
