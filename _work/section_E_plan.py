"""Section E: listing-rule audit implemented per _review/listing_audit_plan.md (SHA-256 8ac7d292...; see r2E/PLAN_FREEZE.txt).

Stages (run in order, once):
  1. support check (plan s3 25% rule), site-windows, truth (T_time primary, T_daymin secondary), assumption checks;
  2. n-curves (1,000 uniform date draws per n, n = 8..80) for BINOM90 and VAR_SMITH_A90 at 07:00 and 12:00;
  3. schedule-based listing probabilities, all designs x cadences x rules x thresholds;
  4. pre-specified primary contrasts with the plan's materiality rules (classification coded before running);
  5. secondary tables (all cells, T_daymin, zero-count, flips, visibility, Chesapeake 3-summer design).
Deviations from the plan are listed in r2E/DEVIATIONS.md.
"""
import sys, json
from functools import lru_cache
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

W = Path(__file__).resolve().parents[1] / '_work'
OUT = W / 'r2E'; OUT.mkdir(exist_ok=True)
BYN = pd.read_csv(str(Path(__file__).resolve().parents[1] / '_review/listing_rules_by_n.csv')).set_index('n')
FIXED = [6, 7, 8, 10, 12, 14, 16]
DESIGNS = [str(h) for h in FIXED] + ['cb_half_early_07_12', 'working_hours_random']
CADENCES = (4, 2, 1)
THRESHOLDS = (4.0, 2.0, 3.2, 5.0)
PRIMARY_L = 4.0
RULES = ['RAW', 'BINOM80', 'BINOM90', 'CA_LIST', 'VAR_SMITH_A90', 'VAR_SMITH_A80', 'VAR_LOGNORMAL', 'VAR_GIBBONS95',
         'RAW_le', 'BINOM90_le']          # *_le: <= sensitivity (instrument resolution)
B = 10000
N_RANDOM = 200
N_CURVE = range(8, 81)
DRAWS = 1000
Z90 = 1.2815516
SEED = 20261128


# ------------------------------------------------------------------ rule constants (verified against the rules table)
@lru_cache(None)
def kmin(rule, n):
    """Minimum count to list; np.inf = never; None = insufficient data."""
    if rule.startswith('RAW'):
        return int(np.floor(0.1 * n)) + 1
    if rule == 'BINOM80':
        if n < 10: return None
        return next(k for k in range(n + 2) if stats.binom.sf(k - 1, n, .1) <= .20)
    if rule.startswith('BINOM90'):
        if n < 10: return None
        return next(k for k in range(3, n + 2) if k / n > .1 and stats.binom.sf(k - 1, n, .1) <= .10)
    if rule == 'CA_LIST':
        if n < 5: return None
        if n <= 25: return 5
        best = None
        for k in range(1, n + 1):
            a, b = stats.binom.sf(k - 1, n, .10), stats.binom.cdf(k - 1, n, .25)
            if a < .2 and b < .2 and (best is None or abs(a - b) < best[0]):
                best = (abs(a - b), k)
        return best[1] if best else 5
    raise KeyError(rule)


@lru_cache(None)
def kA(n, conf):
    return stats.nct.ppf(1 - conf, n - 1, Z90 * np.sqrt(n)) / np.sqrt(n)


def verify_constants():
    bad = []
    for n in BYN.index:
        for rule, col in (('RAW', 'epa_raw_gt10pct_min_k'), ('BINOM80', 'fl_planning_80_min_k'),
                          ('BINOM90', 'nc_list_min_k'), ('CA_LIST', 'ca_list_min_k')):
            t = BYN.loc[n, col]; g = kmin(rule, n)
            if (pd.isna(t) and g is not None) or (not pd.isna(t) and g != int(t)):
                bad.append((rule, n, t, g))
        for conf, col in ((.80, 'var_kA_conf80'), (.90, 'var_kA_conf90'), (.95, 'var_kA_conf95')):
            if abs(kA(n, conf) - BYN.loc[n, col]) > 6e-5:
                bad.append(('kA', conf, n, BYN.loc[n, col], kA(n, conf)))
    return bad


def decide(X, L):
    """X: array (r, n) of sampled DO. Returns dict rule -> array (r,) with 1 list, 0 not listed, nan insufficient."""
    r, n = X.shape
    out = {}
    k = (X < L).sum(1); kle = (X <= L).sum(1)
    for rule, kk in (('RAW', k), ('BINOM80', k), ('BINOM90', k), ('CA_LIST', k), ('RAW_le', kle), ('BINOM90_le', kle)):
        m = kmin(rule.replace('_le', ''), n) if n else None
        out[rule] = np.full(r, np.nan) if m is None or n == 0 else (kk >= m).astype(float)
    if n >= 4:
        mu, sd = X.mean(1), X.std(1, ddof=1)
        lx = np.log(np.maximum(X, 0.01)); lmu, lsd = lx.mean(1), lx.std(1, ddof=1)
        for rule, conf, m_, s_, LL in (('VAR_SMITH_A90', .90, mu, sd, L), ('VAR_SMITH_A80', .80, mu, sd, L),
                                       ('VAR_GIBBONS95', .95, mu, sd, L), ('VAR_LOGNORMAL', .90, lmu, lsd, np.log(L))):
            with np.errstate(divide='ignore', invalid='ignore'):
                T = (m_ - LL) / s_
            out[rule] = np.where(s_ > 0, T < kA(n, conf), m_ < LL).astype(float)
    else:
        for rule in ('VAR_SMITH_A90', 'VAR_SMITH_A80', 'VAR_GIBBONS95', 'VAR_LOGNORMAL'):
            out[rule] = np.full(r, np.nan)
    return out, k


# ------------------------------------------------------------------ data and windows
def load(code):
    z = np.load(W / f'tables/E2_days_{code}.npz')
    meta = pd.DataFrame(dict(network=z['network'], station=z['station'], day=pd.to_datetime(z['day'])))
    return z['values'], meta


def supports(V):
    orig = np.isfinite(V[:, [32, 40, 48, 56, 64]]).all(1)
    full = orig & np.isfinite(V[:, [24, 28]]).all(1)
    return orig, full


def windows(meta, mask, years, min_summers=2, min_days=45):
    m = meta.loc[mask & meta.day.dt.year.isin(years)].copy()
    m['year'] = m.day.dt.year
    per = m.groupby(['station', 'year']).size()
    ok = per[per >= min_days].groupby(level=0).size()
    keep = ok.index[ok >= min_summers]
    return m.loc[m.station.isin(keep)]


def truth(V, idx, L):
    v = V[idx]
    t_time = np.sum(v < L) / np.isfinite(v).sum()
    t_daymin = np.mean(np.nanmin(v, axis=1) < L)
    return t_time, t_daymin


# ------------------------------------------------------------------ schedules
def schedule_days(w, cadence, weekday, phase):
    wk = (w.day - pd.to_datetime(w.year.astype(str) + '-06-01')).dt.days // 7
    s = w.loc[w.day.dt.dayofweek.eq(weekday) & wk.mod(cadence).eq(phase % cadence)]
    return s.sort_values('day')


def design_samples(V, s, design, rng):
    rows = s.index.to_numpy()   # row ids into V
    if design.isdigit():
        return V[rows, int(design) * 4][None, :]
    if design == 'cb_half_early_07_12':
        X = []
        for off in (0, 1):
            x = []
            for _, g in s.groupby('year'):
                rr = g.index.to_numpy(); i = np.arange(len(rr))
                x.append(np.where((i + off) % 2 == 0, V[rr, 28], V[rr, 48]))
            X.append(np.concatenate(x) if x else np.array([]))
        return np.vstack(X)
    # working-hours random: uniform quarter-hour 08:00-16:00 among valid slots, 200 replicates
    slots = np.arange(32, 65)
    sub = V[rows][:, slots]
    X = np.empty((N_RANDOM, len(rows)))
    for j in range(len(rows)):
        valid = np.flatnonzero(np.isfinite(sub[j]))
        X[:, j] = sub[j, rng.choice(valid, N_RANDOM)]
    return X


def listing_table(V, wins, cohort, rng):
    rows, zero = [], []
    for (net, st), w in wins.groupby(['network', 'station']):
        idx = w.index.to_numpy()
        tr = {L: truth(V, idx, L) for L in THRESHOLDS}
        for cad in CADENCES:
            scheds = [schedule_days(w, cad, wd, ph) for wd in range(5) for ph in range(4)]
            for design in DESIGNS:
                Xs = [design_samples(V, s, design, rng) for s in scheds]
                for L in THRESHOLDS:
                    acc = {r: [] for r in RULES}; ns = []; ks = []
                    for X, s in zip(Xs, scheds):
                        d, k = decide(X, L)
                        for r in RULES:
                            acc[r].append(d[r])
                        ns.append(X.shape[1]); ks.append(k)
                        if design.isdigit() and tr[L][0] > .10:
                            zero.append((cohort, net, st, L, cad, design, X.shape[1], int(k[0]),
                                         float(np.min(X)) if X.shape[1] else np.nan))
                    rec = dict(cohort=cohort, network=net, station=st, threshold=L, cadence=cad, design=design,
                               T_time=tr[L][0], T_daymin=tr[L][1], days=len(idx), summers=w.year.nunique(),
                               mean_n=np.mean(ns), min_n=np.min(ns), share_k0=np.mean(np.concatenate(ks) == 0))
                    for r in RULES:
                        a = np.concatenate(acc[r])
                        rec[f'Plist_{r}'] = np.mean(a == 1)
                        rec[f'Pnot_{r}'] = np.mean(a == 0)
                        rec[f'Pins_{r}'] = np.mean(np.isnan(a))
                    rows.append(rec)
    return pd.DataFrame(rows), pd.DataFrame(zero, columns=['cohort', 'network', 'station', 'threshold', 'cadence',
                                                           'design', 'n', 'k', 'sample_min'])


def ncurves(V, wins, rng, L=PRIMARY_L):
    """P(list) by n for BINOM90 and VAR_SMITH_A90 at 07:00 and 12:00; 1,000 uniform date draws per n."""
    out = []
    for (net, st), w in wins.groupby(['network', 'station']):
        idx = w.index.to_numpy(); N = len(idx)
        perm = np.argsort(rng.random((DRAWS, N)), axis=1)
        for hour in (7, 12):
            x = V[idx, hour * 4].astype(float)[perm]          # (DRAWS, N) random order
            low = np.cumsum(x < L, axis=1); s1 = np.cumsum(x, axis=1); s2 = np.cumsum(x * x, axis=1)
            for n in N_CURVE:
                if n > N: break
                k = low[:, n - 1]; mu = s1[:, n - 1] / n
                var = (s2[:, n - 1] - n * mu * mu) / (n - 1); sd = np.sqrt(np.maximum(var, 0))
                m90 = kmin('BINOM90', n)
                b90 = np.nan if m90 is None else (k >= m90).mean()     # n < 10: insufficient data
                with np.errstate(divide='ignore', invalid='ignore'):
                    v90 = np.where(sd > 1e-12, (mu - L) / sd < kA(n, .90), mu < L)
                out.append((net, st, hour, n, b90, v90.mean()))
    return pd.DataFrame(out, columns=['network', 'station', 'hour', 'n', 'Plist_BINOM90', 'Plist_VAR_SMITH_A90'])


# ------------------------------------------------------------------ aggregation and bootstrap
def per_cluster(df, pcol, truth_col='T_time', cluster='network'):
    """Per-cluster mean FA (P not list among impaired) and FI (P list among unimpaired)."""
    imp = df[truth_col] > .10
    fa = df.loc[imp].groupby(cluster)[pcol.replace('Plist', 'Pnot')].mean()
    fi = df.loc[~imp].groupby(cluster)[pcol].mean()
    cl = sorted(df[cluster].unique())
    return fa.reindex(cl).to_numpy(), fi.reindex(cl).to_numpy(), cl


def ber_from(fa, fi, idx=None):
    if idx is None:
        return np.nanmean(fa), np.nanmean(fi)
    return np.nanmean(fa[idx], axis=1), np.nanmean(fi[idx], axis=1)


def classify(delta, lo, hi, flip=None, flip_lo=None, flip_hi=None, eq=None, eq_lo=None, eq_hi=None):
    """Plan s7, coded before any contrast was computed."""
    material = (abs(delta) >= .05 and (lo > 0 or hi < 0))
    if flip is not None and flip >= .10 and flip_lo > .05:
        material = True
    if eq is not None and eq >= 1.5 and eq_lo > 1.0:
        material = True
    if material:
        return 'MATERIAL'
    null = (lo <= 0 <= hi) and abs(delta) < .025
    if flip is not None:
        null = null and flip < .05
    if eq is not None:
        null = null and eq < 1.2
    return 'NULL' if null else 'INCONCLUSIVE'


def main():
    rng = np.random.default_rng(SEED)
    log = {}
    bad = verify_constants()
    log['constant_mismatches_vs_rules_table'] = [list(map(str, b)) for b in bad]
    print('constant mismatches:', bad[:10], flush=True)
    cohorts = {'swmp': ('SWMP reserves', range(2021, 2025)), 'md': ('Maryland 2020-24', range(2020, 2025)),
               'ri': ('Narragansett 2008-11', range(2008, 2012))}
    tables, zeros, curves, checks = [], [], [], []
    for code, (label, years) in cohorts.items():
        V, meta = load(code)
        orig, full = supports(V)
        lost = 1 - full.sum() / orig.sum()
        log[f'{code}_support'] = dict(orig_site_days=int(orig.sum()), full_site_days=int(full.sum()), share_removed=lost)
        print(label, 'site-days with 08-16:', orig.sum(), 'with 06-16:', full.sum(), f'removed {lost:.1%}', flush=True)
        if lost > .25:
            raise SystemExit(f'{label}: 06/07 arms remove {lost:.1%} of site-dates (> 25%): plan fallback needed')
        wins = windows(meta, full, years)
        log[f'{code}_windows'] = dict(sites=int(wins.station.nunique()), clusters=int(wins.network.nunique()),
                                      site_days=len(wins))
        # stage 1: truth distribution and assumption checks
        for (net, st), w in wins.groupby(['network', 'station']):
            idx = w.index.to_numpy()
            for hour in (7, 12):
                x = V[idx, hour * 4].astype(float)
                sw = stats.shapiro(x[:5000]).pvalue if len(x) >= 3 and np.ptp(x) > 0 else np.nan
                checks.append(dict(cohort=label, network=net, station=st, hour=hour, n_days=len(x), shapiro_p=sw,
                                   skew=stats.skew(x)))
        # stage 2: n-curves
        c = ncurves(V, wins, rng); c['cohort'] = label; curves.append(c)
        # stage 3: listing probabilities
        t, z = listing_table(V, wins, label, rng); tables.append(t); zeros.append(z)
        print(label, 'site-windows', t.groupby('station').ngroups, flush=True)
    T = pd.concat(tables, ignore_index=True); Z = pd.concat(zeros, ignore_index=True)
    C = pd.concat(curves, ignore_index=True); K = pd.DataFrame(checks)
    T.to_csv(OUT / 'E_listing_probabilities.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
    Z.to_csv(OUT / 'E_zero_count_starts.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
    C.to_csv(OUT / 'E_ncurves.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
    K.to_csv(OUT / 'E_assumption_checks.csv', index=False)
    json.dump(log, open(OUT / 'E_run_log.json', 'w'), indent=1, default=str)
    print('stages 1-3 written', flush=True)


if __name__ == '__main__':
    main()
