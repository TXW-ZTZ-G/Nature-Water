"""Round 2, Section C: honest accounting of the earlier best-of-five formulation (feeds R4 and one Extended Data figure).

C1  within-site-date hour-relabelling null: for every site-date, the five hourly readings (low flag at 08/10/12/14/16 and
    the sustained-day flag, which is hour-free) are randomly re-assigned to hour labels; all schedules are then rescored.
    Conflict (best-of-five): every hour with the most detected sustained station-days covers less than the best hour.
      coverage definition: covered = uniform-tie shortlist weights (by low fraction) . off-visit-day low hours
      overlap definition : expected overlap with the best same-size list on off-visit days, divided by list size
    Observed counts must reproduce the archived off-visit mechanism tables (SWMP 63/946 at 2.0, 213/1,054 at 3.2).
    1,000 draws; SWMP pooled and per reserve-summer; Maryland; Narragansett; thresholds 2.0, 3.2, 4.0, 5.0.
C2  date placebo on the clean full-season frame (reference = full-season low hours, identical across weekdays).
C3  ex-ante hour choice: hour chosen from >= 2 earlier informative summers by mean coverage share vs by mean detections;
    gain in coverage share (percentage points) in the test summer; reserve-cluster bootstrap (10,000).
Outputs: _work/r2C/
"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy import sparse

W = Path(__file__).resolve().parents[1] / '_work'; T = W / 'tables'; OUT = W / 'r2C'; OUT.mkdir(exist_ok=True)
HOURS = [8, 10, 12, 14, 16]; CAD4 = 2; TOL = 1e-9; DRAWS = 1000
rng = np.random.default_rng(20261205)
COH = {'swmp': ('SWMP reserves', 3), 'md': ('Maryland 2020-24', 8), 'ri': ('Narragansett 2008-11', 6)}


def load_readings(code):
    r = pd.concat([pd.read_csv(T / f'readings_{code}.csv.gz', parse_dates=['day']),
                   pd.read_csv(T / f'readings_{code}_A4.csv.gz', parse_dates=['day'])], ignore_index=True)
    if code == 'md':
        r = r[r.year <= 2024]
    return r.reset_index(drop=True)


def schedules(r, minimum):
    """Replicates sustainability_replay.build_schedule (four-week cadence only). Yields per schedule:
    key, site list, visit row indices per site, off-visit low hours per site, full-season low hours, capacity."""
    for (net, thr, yr), p in r.groupby(['network', 'threshold', 'year']):
        p = p[p.groupby('station').station.transform('size') >= 75]
        wk = (p.day - pd.Timestamp(year=yr, month=6, day=1)).dt.days // 7
        dow = p.day.dt.dayofweek
        interval = p.interval.iat[0] if 'interval' in p else 15
        full = p.groupby('station').low_bins.sum() * interval / 60
        for wd in range(5):
            samp = p[dow == wd]; off = p[dow != wd]
            for ph in range(4):
                sp = samp[(wk[samp.index] % 4) == ph]
                el = sp.groupby('station').size()
                names = el.index[el >= CAD4]
                ho = off[off.station.isin(names)].groupby('station')
                names = names.intersection(ho.size().index[ho.size() >= 45])
                if len(names) < minimum:
                    continue
                k = max(1, round(.2 * len(names)))
                held = (ho.low_bins.sum() * interval / 60).reindex(names).to_numpy()
                if np.sort(held)[-k] <= 0:
                    continue
                rows = [sp.index[sp.station == s].to_numpy() for s in names]
                yield (net, thr, yr, wd, ph), list(names), rows, held, full.reindex(names).to_numpy(), k


def build(code, minimum):
    r = load_readings(code)
    low = r[[f'low_{h}' for h in HOURS]].to_numpy(bool); sus = r.sustained.to_numpy(bool)
    S = list(schedules(r, minimum))
    nmax = max(len(s[1]) for s in S)
    # sparse incidence: (schedule*nmax + site) x readings rows, normalised to mean
    ri, ci, vv, di, dc = [], [], [], [], []
    held = np.full((len(S), nmax), -np.inf); full = np.full((len(S), nmax), -np.inf)
    ks = np.zeros(len(S), int); keys = []
    for i, (key, names, rows, h, f, k) in enumerate(S):
        keys.append(key); ks[i] = k; held[i, :len(names)] = h; full[i, :len(names)] = f
        for j, rr in enumerate(rows):
            ri += [i * nmax + j] * len(rr); ci += list(rr); vv += [1 / len(rr)] * len(rr)
            di += [i] * len(rr); dc += list(rr)
    A = sparse.csr_matrix((vv, (ri, ci)), shape=(len(S) * nmax, len(r)))
    D = sparse.csr_matrix((np.ones(len(di)), (di, dc)), shape=(len(S), len(r)))
    return dict(r=r, low=low, sus=sus, A=A, D=D, held=held, full=full, k=ks, keys=pd.DataFrame(keys, columns=['network', 'threshold', 'year', 'weekday', 'phase']), nmax=nmax)


def top_weights_batch(v, k):
    """v: (n, m) with -inf padding; k: (n,) -> uniform-tie top-k weights (n, m)."""
    srt = np.sort(v, axis=1)
    cut = srt[np.arange(len(v)), v.shape[1] - k][:, None]
    high = v > cut; tied = (v == cut) & np.isfinite(v)
    rem = (k - high.sum(1))[:, None]
    return high + tied * (rem / np.maximum(tied.sum(1), 1)[:, None])


def conflicts(M, low):
    n, m = len(M['k']), M['nmax']
    frac = (M['A'] @ low.astype(float)).reshape(n, m, 5)
    pad = ~np.isfinite(M['held'])
    frac[pad] = -np.inf
    det = M['D'] @ (low & M['sus'][:, None]).astype(float)              # (n, 5)
    ref_w = top_weights_batch(M['held'], M['k'])
    held0 = np.where(pad, 0, M['held'])
    cov = np.zeros((n, 5)); ov = np.zeros((n, 5))
    for h in range(5):
        w = top_weights_batch(frac[:, :, h], M['k'])
        cov[:, h] = (w * held0).sum(1); ov[:, h] = (w * ref_w).sum(1) / M['k']
    best = det == det.max(1, keepdims=True)
    c_cov = cov.max(1) - np.where(best, cov, -np.inf).max(1) > TOL
    c_ov = ov.max(1) - np.where(best, ov, -np.inf).max(1) > TOL
    return c_cov, c_ov, det, cov


def permuted(low, rng):
    idx = np.argsort(rng.random(low.shape), axis=1)
    return np.take_along_axis(low, idx, axis=1)


if __name__ == '__main__':
    summary, units = [], []
    for code, (label, minimum) in COH.items():
        M = build(code, minimum)
        oc, oo, det, cov = conflicts(M, M['low'])
        keys = M['keys']
        nulls = {'cov': [], 'ov': []}
        unit_ids = keys.groupby(['network', 'threshold', 'year']).ngroup().to_numpy()
        per_unit_null_cov = []
        for b in range(DRAWS):
            pc, po, _, _ = conflicts(M, permuted(M['low'], rng))
            nulls['cov'].append(pd.Series(pc).groupby(keys.threshold.to_numpy()).sum())
            nulls['ov'].append(pd.Series(po).groupby(keys.threshold.to_numpy()).sum())
            per_unit_null_cov.append(np.bincount(unit_ids, weights=pc, minlength=unit_ids.max() + 1))
        for defn, obs in (('cov', oc), ('ov', oo)):
            N = pd.DataFrame(nulls[defn])
            ob = pd.Series(obs).groupby(keys.threshold.to_numpy()).sum()
            n_s = keys.groupby('threshold').size()
            for thr in ob.index:
                x = N[thr].to_numpy()
                summary.append(dict(cohort=label, threshold=thr, definition='coverage' if defn == 'cov' else 'overlap',
                                    schedules=int(n_s[thr]), observed=int(ob[thr]), null_mean=x.mean(),
                                    null_lo=np.quantile(x, .025), null_hi=np.quantile(x, .975),
                                    p_one_sided=((x >= ob[thr]).sum() + 1) / (DRAWS + 1),
                                    observed_minus_null=ob[thr] - x.mean()))
        # per network-summer (coverage definition)
        PU = np.array(per_unit_null_cov)
        ou = np.bincount(unit_ids, weights=oc, minlength=unit_ids.max() + 1)
        uk = keys.assign(u=unit_ids).drop_duplicates('u').set_index('u').sort_index()
        nu = np.bincount(unit_ids, minlength=unit_ids.max() + 1)
        for u, row in uk.iterrows():
            units.append(dict(cohort=label, network=row.network, threshold=row.threshold, year=row.year, schedules=int(nu[u]),
                              observed=int(ou[u]), null_mean=PU[:, u].mean(), null_hi=np.quantile(PU[:, u], .975),
                              p_one_sided=((PU[:, u] >= ou[u]).sum() + 1) / (DRAWS + 1)))
        print(label, 'done', flush=True)
    S = pd.DataFrame(summary); S.to_csv(OUT / 'C1_relabelling_null.csv', index=False)
    U = pd.DataFrame(units); U.to_csv(OUT / 'C1_relabelling_null_by_unit.csv', index=False)
    pd.set_option('display.width', 220)
    print(S.round(3).to_string(index=False))
    sw = U[U.cohort == 'SWMP reserves']
    print(sw.groupby('threshold').apply(lambda d: pd.Series(dict(units=len(d), units_with_conflicts=int((d.observed > 0).sum()),
          units_above_null_975=int((d.observed > d.null_hi).sum()), units_p_lt_05=int((d.p_one_sided < .05).sum()))), include_groups=False))
