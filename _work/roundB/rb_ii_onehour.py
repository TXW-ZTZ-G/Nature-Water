"""Round B, part (ii): agency-hour scenario with ONE quarter-hour per site and start (spec _review/roundB_spec.md, section (ii);
post hoc). Hashed with the specification in ROUNDB_FREEZE.txt before any output of this part is computed.

Usage (run from _work):  python roundB/rb_ii_onehour.py --check-only | --run
  --check-only  integrity check only (reproduces already-frozen published outputs), prints "integrity OK" and the reproduced
                known numbers, and STOPS before any new quantity of the specification is computed. Writes nothing.
  --run         freeze check (ROUNDB_FREEZE.txt), the same integrity check, then the part (ii) computation; writes r2Y/Y_ii.json
                and the per-site tables r2Y/Y_ii_sites_{reserves,rivers,all50}.csv.

Specification (ii), verbatim in substance.
  Known: clock_run.py draws each visit's quarter-hour independently from the host state's clock (200 draws per start; nearest valid
  quarter-hour within +-30 min). Results so far: reserves (66 sites) FA 14.3%, FI 1.8%; rivers (427 gauges, 32 jurisdictions) FA 27%
  of 40 (15 to 41%); all 50 gauges with the national mixture 33% (21 to 46%).
  Change: for each site and each of the 200 draws, draw one quarter-hour once from the same clock and use it for every visit of that
  start. Keep the nearest-valid rule per visit. Nothing else changes.
  Outputs: the same three rows (reserves, rivers, all 50), each with FA and FI with intervals (clock_run's bootstrap, B = 2,000) and
  the paired difference from the independent-draw result, with a paired interval. New seed for part (ii): 20261212.

Reused unchanged (imported, not copied): clock_run.py (as amended by its deviation 1, SHA 9c7f3fdb...): nearest_matrix, binom90,
  replay_site (integrity check only), replay (integrity check only), NDRAW = 200, QH (05:00-20:45), L = 4.0; section_E_plan.py:
  load, supports, windows, schedule_days, truth (and, through binom90, kmin); rivers_run.py: build; rplus_run.py: run_b (integrity
  check only). The frame set-up of clock_run.replay (estuaries: SWMP 2021-24 windows, host state from station_locations.csv via
  wqp_probe.ABBR, cluster = reserve; rivers: rivers_run.build, supports, windows 2021-2024, host state = cluster = jurisdiction) is
  reproduced line for line in frame() and checked against the frozen per-site outputs. The clocks are the frozen saved per-state
  distributions r2Q/Q_clock_distributions.csv (the national mixture is their row mean, renormalised, exactly as rplus_run.run_b).

Implementation readings (all stated before any output):
  R1 "one quarter-hour per site and draw, used for every visit of that start": for each site, each of the 20 four-weekly starts
     (weekday x phase) and each of the 200 draws, ONE quarter-hour q is drawn from the host clock; every visit (day) of that start
     takes NV[day, q], where NV is clock_run.nearest_matrix (q if valid that day, else the nearest valid quarter-hour within +-30 min,
     ties to the earlier, else missing and n falls). Draws are per start, as clock_run's "200 draws per start"; the hour is not
     shared across the 20 starts of a site. (Sharing it across starts would give the same expected per-site probabilities; only the
     Monte Carlo correlation between starts differs.)
  R2 Per start, the generator is called once: rng.choice(QH, size=200, p=clock); starts with no visit days consume nothing and count
     as 200 insufficient draws (as clock_run.replay_site).
  R3 Generators. Replay: numpy default_rng(20261212). Reserves: one generator, sites in clock_run's order (sorted site code), sites
     without a usable state clock skipped and consuming nothing. Rivers: one generator for the 427 state-clock gauges in clock_run's
     order, then CONTINUING THE SAME generator for the 90 gauges without a usable clock (national mixture), in rplus_run.run_b's order
     (sorted site code). Bootstrap: a separate default_rng(20261212) created afresh for each row (as clock_run.summarise creates its
     own per call), B = 2,000, clusters resampled with replacement (reserves; jurisdictions for rivers and all 50). So the bootstrap
     generator also uses 20261212 (the spec gives one seed per part), not clock_run's 20261206. For the all-50 row this is the same
     bootstrap draw as rplus_run.run_b (20261212, 43 jurisdictions), so its independent-draw FA interval reproduces r2U/U_b.json.
  R4 Bootstrap procedure frozen (clock_run.summarise / rplus_run.run_b): truly exceeding = T_time > 0.10; FA = mean over clusters
     (equal weights) of the cluster mean of P(not listed) over exceeding sites; FI likewise with P(listed) over the other sites; basis
     (i) (insufficient draws stay in the denominator, as neither); clusters with no site of the class are NaN and dropped (nanmean);
     95% percentile interval over the finite replicates. The cluster keys are the sorted clusters of all sites in the row.
  R5 Rows. reserves = the 66 sites (17 reserves) replayed by clock_run; rivers = the 427 state-clock gauges (32 jurisdictions),
     FA over its 40 truly exceeding; all 50 = the 517 gauges (43 jurisdictions): 427 with their state clock + 90 with the national
     mixture, FA over the 50 truly exceeding. FI for all 50 (not reported by rplus_run.run_b) is computed the same way over the 467
     others.
  R6 Independent-draw comparison values per site are the frozen per-site outputs (not recomputed): r2Q/Q_replay_sites_estuaries.csv,
     r2Q/Q_replay_sites_rivers.csv and r2U/U_b_sites.csv (columns Plist_agency, Pnot_agency), read with round-trip float precision.
     Paired difference = one-hour minus independent-draw, point and replicate by replicate on the SAME bootstrap index matrix; 95%
     percentile interval over finite replicates. The independent-draw FA/FI on the new bootstrap draws are reported alongside; their
     points must equal the frozen points (asserted to <= 1e-12), and the all-50 independent FA interval must equal r2U/U_b.json
     combined (same seed and clusters; asserted to <= 1e-12).
  R7 BER is not an output of (ii) and is not computed.

Integrity check (both modes; known outputs only):
  I1 SHA-256 of clock_run.py and of rplus_run.py against their freeze records (their own check_freeze), and of section_E_plan.py,
     rivers_run.py, extract_E.py, extract_E2.py against the recorded hashes below.
  I2 clock_run.replay('estuaries') and clock_run.replay('rivers'), called unchanged with the saved clocks and the frozen generator
     (20261206), must reproduce r2Q/Q_replay_sites_{estuaries,rivers}.csv and r2Q/Q_replay_{estuaries,rivers}.csv exactly (agency
     rows and comparators). rivers_run.build is memoised in this process (same inputs, same returned objects; no change in values).
  I3 rplus_run.run_b, called unchanged with its output folder redirected to a temporary directory, must reproduce r2U/U_b.json and
     r2U/U_b_sites.csv exactly (national mixture, generators seeded 20261212).
  I4 frame() (this script's copy of the frame set-up) must give the same sites, clusters, states and T_time as the frozen per-site
     files, and the same 90 skipped gauges.
  I5 Synthetic unit test (random data, no real record): the one-hour draw uses one column per draw for all visits, equals
     NV[visit, q]; with a degenerate clock it equals clock_run.replay_site exactly.
"""
import hashlib, json, sys, tempfile, warnings
from pathlib import Path
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[2]; W = R / '_work'; HERE = Path(__file__).parent; OUT = W / 'r2Y'
for p in (W, W / 'rivers', W / 'clock', W / 'rplus'):
    sys.path.insert(0, str(p))
import clock_run as Q  # noqa: E402
import rplus_run as RP  # noqa: E402
import rivers_run as RR  # noqa: E402
from section_E_plan import load, supports, windows, schedule_days, truth  # noqa: E402

SEED = 20261212; B = 2000; L = Q.L; NDRAW = Q.NDRAW; QH = Q.QH
# SHA-256 of the working copies used for the reported runs. The public copies differ in comments and paths, so the
# values are kept as a record and are not checked here.
FROZEN_HASHES = {'_work/section_E_plan.py': 'bd569fc6a85e7539382a424bfc1b02e9d5a3fdd81fb1c24678c0a40cac8257f6',
                 '_work/rivers/rivers_run.py': '799dc97d79928e6f6b2713c797d213060f3661b3707c2678c3eb4de859f9ae3f',
                 '_work/extract_E.py': 'c227633a305531c821e317032a54d40a0ed5d46a112366e27dc110ef87bb7e45',
                 '_work/extract_E2.py': 'ea9c221bf6514a74690e92b0008416e7e20c41717cf4b4052e06433f07f03162'}
ROUNDB_FROZEN = ('_review/roundB_spec.md', '_work/roundB/rb_ii_onehour.py')
rt = dict(float_precision='round_trip')


def sha(f):
    return hashlib.sha256((R / f).read_bytes()).hexdigest()


def check_roundb_freeze():
    """Hash check against the pre-specification record; not applied in this public copy (see README)."""


# ------------------------------------------------------------------ shared inputs
_build_cache = {}


def _memo_build(S, man):
    key = (int(pd.util.hash_pandas_object(S, index=True).sum()), int(pd.util.hash_pandas_object(man, index=True).sum()))
    if key not in _build_cache:
        _build_cache[key] = _orig_build(S, man)
    return _build_cache[key]


_orig_build = RR.build
RR.build = _memo_build


def clocks():
    d = pd.read_csv(W / 'r2Q/Q_clock_distributions.csv', index_col=0, **rt)
    dist = {s: d[s].to_numpy() for s in d.columns}
    nat = d.mean(1).to_numpy(); nat = nat / nat.sum()                      # exactly as rplus_run.run_b
    return dist, nat


def frame(which):
    """Line-for-line copy of the frame set-up of clock_run.replay (no listing values)."""
    if which == 'estuaries':
        V, meta = load('swmp'); _, full = supports(V); w = windows(meta, full, range(2021, 2025))
        loc = pd.read_csv(R / '_repro/data/validation_nerrs/station_locations.csv')
        sys.path.insert(0, str(W / 'probes2')); from wqp_probe import ABBR
        st_of = dict(zip(loc.station_code, loc.state.str.lower().map(ABBR)))
        w = w.rename(columns={'network': 'cluster', 'station': 'site'}); state = {s: st_of.get(s) for s in w.site.unique()}
    else:
        S = pd.read_csv(W / 'rivers/river_sites.csv'); man = pd.read_csv(W / 'rivers/river_manifest.csv')
        V, M, _ = RR.build(S, man); _, full = supports(V); w = windows(M, full, range(2021, 2025))
        w = w.rename(columns={'network': 'cluster', 'station': 'site'}); state = {s: c for s, c in zip(w.site, w.cluster)}
    return V, w, state


# ------------------------------------------------------------------ the one change: one quarter-hour per draw for all visits
def onehour_draw(NV, p, rng):
    """NV: (visits, 96) nearest-valid matrix of one start. One quarter-hour per draw, used at every visit: X[i, j] = NV[j, q[i]]."""
    q = rng.choice(QH, size=NDRAW, p=p)
    return NV[:, q].T, q


def replay_site_onehour(V, g, p, rng):
    """As clock_run.replay_site, except the draw (see R1-R2)."""
    acc = []
    for wd in range(5):
        for ph in range(4):
            rows = schedule_days(g, 4, wd, ph).index.to_numpy()
            if len(rows) == 0:
                acc.append(np.full(NDRAW, np.nan)); continue
            NV = Q.nearest_matrix(V[rows].astype(float))
            X, _ = onehour_draw(NV, p, rng)
            acc.append(Q.binom90(X))
    a = np.concatenate(acc)
    return float(np.mean(a == 1)), float(np.mean(a == 0)), float(np.mean(np.isnan(a)))


# ------------------------------------------------------------------ integrity check
def _cmp_frame(a, b, what):
    assert list(a.columns) == list(b.columns), f'{what}: columns differ'
    assert len(a) == len(b), f'{what}: rows differ ({len(a)} vs {len(b)})'
    a = a.reset_index(drop=True); b = b.reset_index(drop=True)
    for c in a.columns:
        x, y = a[c], b[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            x, y = x.to_numpy(float), y.to_numpy(float)
            assert np.array_equal(x, y, equal_nan=True), f'{what}: column {c} differs (max abs {np.nanmax(np.abs(x - y))})'
        else:
            assert (x.astype(str) == y.astype(str)).all(), f'{what}: column {c} differs'


def _cmp_summary(res, f, what):
    F = pd.read_csv(f, **rt)
    assert len(F) == len(res), f'{what}: rows differ'
    for r, (_, fr) in zip(res, F.iterrows()):
        for k, v in r.items():
            fv = fr[k]
            if isinstance(v, list):
                assert json.loads(fv) == v, f'{what}: {r["design"]} {k} differs'
            elif isinstance(v, str):
                assert fv == v, f'{what}: {k} differs'
            else:
                assert float(fv) == float(v), f'{what}: {r["design"]} {k} differs ({fv} vs {v})'


def _synthetic_test():
    rs = np.random.default_rng(1)
    days = pd.date_range('2021-06-01', '2021-09-30').append(pd.date_range('2022-06-01', '2022-09-30'))
    V = rs.uniform(2, 9, (len(days), 96)).astype(np.float32); V[rs.random(V.shape) < .05] = np.nan
    g = pd.DataFrame(dict(day=days)); g['year'] = g.day.dt.year
    NV = Q.nearest_matrix(V[:20].astype(float))
    p = rs.random(len(QH)); p /= p.sum()
    X, q = onehour_draw(NV, p, np.random.default_rng(2))
    assert X.shape == (NDRAW, 20)
    assert np.array_equal(X, np.stack([NV[:, qq] for qq in q]), equal_nan=True), 'one-hour draw is not NV[visit, q]'
    pd_ = np.zeros(len(QH)); pd_[QH == 48] = 1.0
    a = replay_site_onehour(V, g, pd_, np.random.default_rng(3)); b = Q.replay_site(V, g, pd_, np.random.default_rng(3))
    assert a == b, 'degenerate clock: one-hour and independent replays differ'
    return True


def integrity():
    Q.check_freeze(); RP.check_freeze()
    dist, nat = clocks()
    known = {}
    frozen_sites = {}
    for fr in ('estuaries', 'rivers'):
        T, res, sk = Q.replay(fr, dist)
        F = pd.read_csv(W / f'r2Q/Q_replay_sites_{fr}.csv', **rt)
        _cmp_frame(T, F, f'Q_replay_sites_{fr}')
        _cmp_summary(res, W / f'r2Q/Q_replay_{fr}.csv', f'Q_replay_{fr}')
        _cmp_frame(sk.fillna(''), pd.read_csv(W / f'r2Q/Q_replay_skipped_{fr}.csv', **rt).fillna(''), f'Q_replay_skipped_{fr}')
        a = res[0]
        known[fr] = dict(sites=int(a['sites']), clusters=int(a['clusters']), exceeding=int(a['exceeding_sites']),
                         FA=a['FA'], FA_ci=a['FA_ci'], FI=a['FI'], FI_ci=a['FI_ci'])
        frozen_sites[fr] = F
    with tempfile.TemporaryDirectory() as td:
        RP.OUT = Path(td)
        ub = RP.run_b()
        ub_frozen = json.load(open(W / 'r2U/U_b.json'))
        assert json.loads(json.dumps(ub, default=float)) == ub_frozen, 'U_b.json not reproduced'
        same_bytes = (Path(td) / 'U_b_sites.csv').read_bytes() == (W / 'r2U/U_b_sites.csv').read_bytes()
        if not same_bytes:
            _cmp_frame(pd.read_csv(Path(td) / 'U_b_sites.csv', **rt), pd.read_csv(W / 'r2U/U_b_sites.csv', **rt), 'U_b_sites')
    known['all50_U_b_combined'] = ub_frozen['combined']; known['U_b_sites_byte_identical'] = same_bytes
    # I4: this script's frame against the frozen per-site files
    for fr in ('estuaries', 'rivers'):
        V, w, state = frame(fr); F = frozen_sites[fr]
        got = [(st, g.cluster.iloc[0], state.get(st), truth(V, g.index.to_numpy(), L)[0]) for st, g in w.groupby('site')
               if state.get(st) in dist]
        assert [x[0] for x in got] == F.site.tolist(), f'{fr}: site list differs'
        assert [x[1] for x in got] == F.cluster.tolist() and [x[2] for x in got] == F.state.tolist(), f'{fr}: cluster/state differ'
        assert np.array_equal([x[3] for x in got], F.T_time.to_numpy()), f'{fr}: T_time differs'
        if fr == 'rivers':
            skipped = sorted(s for s in w.site.unique() if state.get(s) not in dist)
            assert skipped == sorted(pd.read_csv(W / 'r2Q/Q_replay_skipped_rivers.csv').site), 'skipped gauges differ'
            assert len(skipped) == 90
    known['synthetic_one_hour_test'] = _synthetic_test()
    return known, dist, nat


# ------------------------------------------------------------------ part (ii)
def row_summary(Tn, Ti, keys, label):
    """Tn: one-hour per-site table; Ti: independent-draw per-site table (frozen); same sites. Frozen bootstrap procedure (R4)."""
    m = Tn[['site', 'cluster', 'T_time', 'Plist_onehour', 'Pnot_onehour', 'Pins_onehour']].merge(
        Ti[['site', 'cluster', 'T_time', 'Plist_agency', 'Pnot_agency']], on='site', suffixes=('', '_frozen'), validate='1:1')
    assert len(m) == len(Tn) == len(Ti) and (m.cluster == m.cluster_frozen).all()
    assert ((m.T_time > .10) == (m.T_time_frozen > .10)).all() and np.allclose(m.T_time, m.T_time_frozen, rtol=0, atol=1e-12)
    exc = m.T_time > .10
    idx = np.random.default_rng(SEED).integers(0, len(keys), size=(B, len(keys)))

    def sv(col, mask):
        return m[mask].groupby('cluster')[col].mean().reindex(keys).to_numpy(float)

    def q(x):
        x = x[np.isfinite(x)]
        return [float(v) for v in np.quantile(x, [.025, .975])]
    out = dict(row=label, sites=len(m), clusters=len(keys), exceeding_sites=int(exc.sum()),
               exceeding_clusters=int(m[exc].cluster.nunique()), bootstrap=dict(B=B, seed=SEED, undefined={}))
    for err, col_n, col_i, mask in (('FA', 'Pnot_onehour', 'Pnot_agency', exc), ('FI', 'Plist_onehour', 'Plist_agency', ~exc)):
        a, b = sv(col_n, mask), sv(col_i, mask)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            Ra, Rb = np.nanmean(a[idx], 1), np.nanmean(b[idx], 1)
        D = Ra - Rb
        out[f'{err}_onehour'] = float(np.nanmean(a)); out[f'{err}_onehour_ci'] = q(Ra)
        out[f'{err}_independent'] = float(np.nanmean(b)); out[f'{err}_independent_ci_same_draws'] = q(Rb)
        out[f'd{err}_onehour_minus_independent'] = float(np.nanmean(a) - np.nanmean(b)); out[f'd{err}_ci'] = q(D)
        out['bootstrap']['undefined'][err] = int(B - np.isfinite(D).sum())
    out['mean_Pins_onehour'] = float(m.Pins_onehour.mean())
    return out, m


def run(dist, nat, known):
    rng_e = np.random.default_rng(SEED); rows = {}
    V, w, state = frame('estuaries'); recs = []
    for st, g in w.groupby('site'):
        s = state.get(st)
        if s not in dist:
            continue
        g = g.assign(year=g.day.dt.year)
        pl, pn, pi = replay_site_onehour(V, g, dist[s], rng_e)
        recs.append(dict(cluster=g.cluster.iloc[0], site=st, state=s, clock='state', T_time=truth(V, g.index.to_numpy(), L)[0],
                         Plist_onehour=pl, Pnot_onehour=pn, Pins_onehour=pi))
    Te = pd.DataFrame(recs)
    Fe = pd.read_csv(W / 'r2Q/Q_replay_sites_estuaries.csv', **rt)
    rows['reserves'], Me = row_summary(Te, Fe, sorted(Te.cluster.unique()), 'reserves (66 sites, state clocks)')
    rng_r = np.random.default_rng(SEED)
    V, w, state = frame('rivers'); recs = []
    for st, g in w.groupby('site'):
        s = state.get(st)
        if s not in dist:
            continue
        g = g.assign(year=g.day.dt.year)
        pl, pn, pi = replay_site_onehour(V, g, dist[s], rng_r)
        recs.append(dict(cluster=g.cluster.iloc[0], site=st, state=s, clock='state', T_time=truth(V, g.index.to_numpy(), L)[0],
                         Plist_onehour=pl, Pnot_onehour=pn, Pins_onehour=pi))
    for st in sorted(pd.read_csv(W / 'r2Q/Q_replay_skipped_rivers.csv').site):        # continuing the same generator (R3)
        g = w[w.site == st].assign(year=lambda d: d.day.dt.year)
        pl, pn, pi = replay_site_onehour(V, g, nat, rng_r)
        recs.append(dict(cluster=g.cluster.iloc[0], site=st, state=g.cluster.iloc[0], clock='national',
                         T_time=truth(V, g.index.to_numpy(), L)[0], Plist_onehour=pl, Pnot_onehour=pn, Pins_onehour=pi))
    Tall = pd.DataFrame(recs); Tr = Tall[Tall.clock == 'state']
    Fr = pd.read_csv(W / 'r2Q/Q_replay_sites_rivers.csv', **rt)
    rows['rivers'], Mr = row_summary(Tr, Fr, sorted(Tr.cluster.unique()), 'rivers (427 gauges, state clocks)')
    Fu = pd.read_csv(W / 'r2U/U_b_sites.csv', **rt)
    rows['all50'], Ma = row_summary(Tall, Fu, sorted(Tall.cluster.unique()), 'all 50 (517 gauges; 90 with the national mixture)')
    # consistency with frozen points (independent draws) and with run_b's interval (same seed, same clusters)
    close = lambda a, b: abs(a - b) <= 1e-12
    for k, ref in (('reserves', known['estuaries']), ('rivers', known['rivers'])):
        assert close(rows[k]['FA_independent'], ref['FA']) and close(rows[k]['FI_independent'], ref['FI']), f'{k}: frozen points'
        assert rows[k]['exceeding_sites'] == ref['exceeding'] and rows[k]['clusters'] == ref['clusters']
    ub = known['all50_U_b_combined']; ci = rows['all50']['FA_independent_ci_same_draws']
    assert close(rows['all50']['FA_independent'], ub['FA']) and close(ci[0], ub['lo']) and close(ci[1], ub['hi']), 'U_b combined'
    assert rows['all50']['exceeding_sites'] == ub['gauges'] == 50 and rows['all50']['sites'] == 517
    for nm, M_ in (('reserves', Me), ('rivers', Mr), ('all50', Ma)):
        M_.to_csv(OUT / f'Y_ii_sites_{nm}.csv', index=False)
    return dict(part='(ii) agency-hour scenario, one quarter-hour per site and start (post hoc)', seeds=dict(replay=SEED, bootstrap=SEED),
                draws_per_start=NDRAW, rows=rows, integrity=known)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else ''
    if mode not in ('--check-only', '--run'):
        sys.exit(__doc__)
    if mode == '--run':
        check_roundb_freeze()
    known, dist, nat = integrity()
    print('integrity OK')
    print(json.dumps(known, indent=1, default=float))
    if mode == '--check-only':
        sys.exit(0)
    OUT.mkdir(exist_ok=True)
    res = run(dist, nat, known)
    json.dump(res, open(OUT / 'Y_ii.json', 'w'), indent=1, default=float)
    print(json.dumps(res['rows'], indent=1, default=float))
