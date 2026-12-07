"""Section E secondary: state-faithful subset (plan s6). Choices logged in r2E/DEVIATIONS.md #19-20 before running.
Output: r2E/followup/F5_state_faithful_*.csv
"""
import numpy as np, pandas as pd
from scipy import stats
from section_E_plan import load, supports, windows, schedule_days, kmin, OUT

FO = OUT / 'followup'; FO.mkdir(exist_ok=True)
rng = np.random.default_rng(20261201)
B = 10000
HOURS = [6, 7, 8, 10, 12, 14, 16]
DESIGNS = [str(h) for h in HOURS] + ['cb_half_early_07_12']

# station -> (state, L, unit, rule)
SPEC = {}
for s in ('wkbfrwq', 'wkbmbwq', 'wkbwbwq'): SPEC[s] = ('AL', 5.0, 'hourly', 'AL')
SPEC['wkbmrwq'] = ('AL', 5.5, 'hourly', 'AL')
for s in ('gndbcwq', 'gndbhwq', 'gndblwq', 'gndpcwq'): SPEC[s] = ('MS', 4.0, 'grab', 'MS')
for s in ('elkapwq', 'elknmwq', 'elksmwq', 'elkvmwq'): SPEC[s] = ('CA', 7.0, 'grab_daymin', 'CA')
SPEC['sfbccwq'] = ('CA', 5.0, 'grab_daymin', 'CA')
for s in ('tjrbrwq', 'tjroswq', 'tjrsbwq', 'tjrprwq'): SPEC[s] = ('CA', 5.0, 'grab_daymin', 'CA')
for s in ('soschwq', 'sosvawq', 'soswiwq', 'sosecwq'): SPEC[s] = ('OR', 6.5, 'grab_daymin', 'OR')
for s in ('grbgbwq', 'grblrwq', 'grborwq', 'grbsqwq'): SPEC[s] = ('NH', 5.0, 'grab_daymin', 'NH')
for s in ('hudtnwq', 'hudtswq', 'hudscwq'): SPEC[s] = ('NY', 4.0, 'grab', 'NY')
for s in ('jacb6wq', 'jacb9wq', 'jacnewq'): SPEC[s] = ('NJ', 4.0, 'grab', 'NJ')
for s in ('delblwq', 'deldswq', 'delllwq', 'delslwq'): SPEC[s] = ('DE', 4.0, 'grab', 'DE')


def fl90(n):
    return next(k for k in range(n + 2) if stats.binom.sf(k - 1, n, .1) <= .10)


def decide(rule, x, years, L):
    """1 list, 0 not listed, nan insufficient."""
    n = len(x); k = int((x < L).sum())
    if rule == 'AL':
        return np.nan if n < 8 else float(k >= fl90(n))
    if rule == 'MS':
        return np.nan if n < 10 else float(k >= kmin('BINOM90', n))
    if rule == 'CA':
        m = kmin('CA_LIST', n); return np.nan if m is None else float(k >= m)
    if rule == 'OR':
        if n < 5: return np.nan
        return float(k >= (2 if n <= 11 else fl90(n)))
    if rule == 'NH':
        if n < 10: return np.nan
        return float(k >= max(2, int(np.floor(0.1 * n + 0.5))) or int((x < 4.5).sum()) >= 2)
    if rule == 'NY':
        if n < 8: return np.nan
        yrs = np.unique(years[x < L]); return float(k > 1 and len(yrs) >= 2)
    if rule == 'NJ':
        return np.nan if n < 8 else float(k >= 2)
    if rule == 'DE':
        return float(k >= 2) if n else np.nan
    raise KeyError(rule)


def sample(V, s, design, unit):
    rows = s.index.to_numpy()
    def at(h):
        if unit == 'hourly':
            return np.nanmean(V[rows, h * 4:h * 4 + 4], axis=1)
        return V[rows, h * 4].astype(float)
    if design.isdigit():
        return at(int(design)), s.year.to_numpy()
    xs = []
    for off in (0, 1):
        x = np.empty(len(rows)); e, m = at(7), at(12)
        pos = 0
        for _, g in s.groupby('year', sort=False):
            i = np.arange(len(g)); seg = slice(pos, pos + len(g))
            x[seg] = np.where((i + off) % 2 == 0, e[seg], m[seg]); pos += len(g)
        xs.append(x)
    return xs, s.year.to_numpy()


V, meta = load('swmp'); _, full = supports(V)
wins = windows(meta, full, range(2021, 2025))
wins = wins[wins.station.isin(SPEC)]
rows = []
for (net, st), w in wins.groupby(['network', 'station']):
    state, L, unit, rule = SPEC[st]
    w = w.sort_values('day'); v = V[w.index.to_numpy()]
    if unit == 'hourly':
        hm = np.nanmean(v.reshape(len(v), 24, 4), axis=2); truth = np.nanmean(hm < L) if np.isfinite(hm).any() else np.nan
        truth = np.sum(hm < L) / np.isfinite(hm).sum()
    elif unit == 'grab_daymin':
        truth = np.mean(np.nanmin(v, 1) < L)
    else:
        truth = np.sum(v < L) / np.isfinite(v).sum()
    for cad in (4, 2, 1):
        scheds = [schedule_days(w, cad, wd, ph) for wd in range(5) for ph in range(4)]
        for des in DESIGNS:
            dec = []
            for s in scheds:
                x, yrs = sample(V, s, des, unit)
                if isinstance(x, list):
                    dec += [decide(rule, xx, yrs, L) for xx in x]
                else:
                    dec.append(decide(rule, x, yrs, L))
            dec = np.array(dec)
            rows.append(dict(network=net, station=st, state=state, L=L, unit=unit, rule=rule, cadence=cad, design=des,
                             truth=truth, impaired=truth > .10, Plist=np.mean(dec == 1), Pnot=np.mean(dec == 0),
                             Pins=np.mean(np.isnan(dec))))
F = pd.DataFrame(rows); F.to_csv(FO / 'F5_state_faithful_site_windows.csv', index=False)

summ = []
for (cad, des), d in F.groupby(['cadence', 'design']):
    keys = sorted(d.network.unique()); idx = rng.integers(0, len(keys), (B, len(keys)))
    fa = d[d.impaired].groupby('network').Pnot.mean().reindex(keys).to_numpy()
    fi = d[~d.impaired].groupby('network').Plist.mean().reindex(keys).to_numpy()
    with np.errstate(all='ignore'):
        FA, FI = np.nanmean(fa[idx], 1), np.nanmean(fi[idx], 1)
    summ.append(dict(cadence=cad, design=des, reserves=len(keys), site_windows=len(d), impaired=int(d.impaired.sum()),
                     reserves_with_impaired=int(np.isfinite(fa).sum()), FA=np.nanmean(fa), FA_lo=np.nanquantile(FA, .025),
                     FA_hi=np.nanquantile(FA, .975), FI=np.nanmean(fi), FI_lo=np.nanquantile(FI, .025),
                     FI_hi=np.nanquantile(FI, .975), BER=(np.nanmean(fa) + np.nanmean(fi)) / 2,
                     BER_lo=np.nanquantile((FA + FI) / 2, .025), BER_hi=np.nanquantile((FA + FI) / 2, .975),
                     P_insufficient=d.Pins.mean()))
S = pd.DataFrame(summ); S.to_csv(FO / 'F5_state_faithful_summary.csv', index=False)
per_state = F.groupby(['state', 'cadence', 'design']).apply(lambda d: pd.Series(dict(
    site_windows=len(d), impaired=int(d.impaired.sum()), FA=d[d.impaired].Pnot.mean(), FI=d[~d.impaired].Plist.mean(),
    P_insufficient=d.Pins.mean())), include_groups=False).reset_index()
per_state.to_csv(FO / 'F5_state_faithful_by_state.csv', index=False)
# 12 vs 07 paired contrast, 28-day
d12 = F[(F.cadence == 4) & (F.design == '12')].set_index('station'); d07 = F[(F.cadence == 4) & (F.design == '7')].set_index('station')
keys = sorted(F.network.unique()); idx = rng.integers(0, len(keys), (B, len(keys)))
def ber(d):
    fa = d[d.impaired].groupby('network').Pnot.mean().reindex(keys).to_numpy()
    fi = d[~d.impaired].groupby('network').Plist.mean().reindex(keys).to_numpy()
    with np.errstate(all='ignore'):
        return (np.nanmean(fa) + np.nanmean(fi)) / 2, (np.nanmean(fa[idx], 1) + np.nanmean(fi[idx], 1)) / 2
b12, B12 = ber(d12.reset_index()); b07, B07 = ber(d07.reset_index())
flip = ((d12.Plist >= .5) != (d07.Plist >= .5)).mean()
pd.DataFrame([dict(contrast='state-faithful BER 12:00 minus 07:00, 28-day', BER_12=b12, BER_07=b07, dBER=b12 - b07,
                   lo=np.nanquantile(B12 - B07, .025), hi=np.nanquantile(B12 - B07, .975), flip_unweighted=flip,
                   reserves=len(keys), site_windows=len(d12))]).to_csv(FO / 'F5_state_faithful_contrast.csv', index=False)
print(S[S.cadence == 4].round(3).to_string(index=False))
print(pd.read_csv(FO / 'F5_state_faithful_contrast.csv').round(3).to_string(index=False))
