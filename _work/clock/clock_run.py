"""Specification B (_review/sampling_clock_spec.md, hashed with this file in CLOCK_FREEZE.txt before any sampling-time distribution
or listing outcome was computed): the clocks state organisations use for dissolved oxygen, and a replay scenario at our sensors.

Usage: python clock_run.py clocks | replay_estuaries | replay_rivers
  clocks           screen and form the clock distributions (spec s1); writes the per-organisation screening table, the per-state
                   distributions and the national distribution (descriptive).
  replay_estuaries replay at the 2021-2024 SWMP frame sensors (spec s2-s3).
  replay_rivers    replay at the river frame sensors (run only after the frozen river primary).

s1 Records: Result service files from clock_download.py. Kept: CharacteristicName 'Dissolved oxygen (DO)'; ActivityMediaName
   'Water'; ActivityTypeCode in KEEP_TYPES (field measurements and routine samples; quality-control, logger and continuous
   activity types excluded); ActivityStartDate in June-September 2019-2024. Organisations: OrganizationType in STATE_TYPES in the
   portal's organisation metadata. Unit: the activity (one time per OrganizationIdentifier + ActivityIdentifier; the first record's
   time and time zone; conflicting times within an activity are counted).
   Per-organisation screening over its activities (all states), on the RECORDED clock time:
     (1) missing time or time-zone code <= 20% of activities; (2) exactly 00:00:00 <= 5%;
     (3) noon heaping: share in the 12:00 quarter-hour [12:00, 12:15) <= 2 x the mean share of the eight other quarter-hours
         "from 11:00 to 13:00", read symmetrically: [11:00, 11:15) ... [11:45, 12:00) and [12:15, 12:30) ... [13:00, 13:15);
         (4) minute :00 <= 50% of activities with a time;
     (5) time-zone consistency: >= 95% of activities with a time-zone code carry a code of the zones of the state of the activity.
   Failing organisations are listed with every failed reason.
   Passing organisations: activities with a missing time or code, exactly 00:00:00, or a code outside the state's zones are
   dropped (counted); times converted to local standard time (standard UTC offset of the code; daylight codes shifted back 1 h);
   kept 05:00-20:45 LST; quarter-hour = floor. Per state: the distribution over quarter-hours, used only with >= 200 activities;
   national distribution = equal-weight mean of the usable states' distributions. Reported: activities, organisations, the share
   before 09:00 and the median (LST) by state and nationally; screening losses by state.
s2 Replay: each visit of every four-weekly start (20 weekday x phase starts) takes a quarter-hour drawn independently from the clock
   of the state hosting the site (200 draws per start; generator seeded 20261206); if that quarter-hour is missing on the day, the
   nearest valid quarter-hour within +-30 min is used (ties: earlier); otherwise the visit is missing and n falls. BINOM90, 4.0
   mg/l, T_time, basis (i). Sites in states without a usable clock are not replayed (counted).
s3 Outputs (descriptive): FA, FI, BER under the agency clock beside fixed 07:00, fixed 12:00 and the random 08:00-16:00 design, on the
   same sites, with 95% percentile intervals from a cluster bootstrap (reserves; states for rivers; B = 2,000, seed 20261206); and the
   differences agency - 07:00 and agency - 12:00 with intervals. Estuary comparators come from the frozen listing table; river 07:00
   and 12:00 from the frozen river table; the river random 08:00-16:00 design is computed here (section_E_plan.design_samples).
Outputs: _work/r2Q/."""
import glob, hashlib, io, json, sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[2]; W = R / '_work'; HERE = Path(__file__).parent
for p in (W, W / 'rivers'):
    sys.path.insert(0, str(p))
from section_E_plan import load, supports, windows, schedule_days, design_samples, decide, truth, kmin  # noqa: E402
RAW = R / '_repro/data/wqp/raw'; OUT = W / 'r2Q'
L = 4.0; NDRAW = 200; B = 2000; SEED = 20261206; MIN_ACT = 200
FROZEN = ('_review/sampling_clock_spec.md', '_work/clock/clock_run.py')
STATE_TYPES = {'State/US Government', '*State Government US'}
KEEP_TYPES = {'Field Msr/Obs', 'Sample-Routine'}
STD = {'EST': -5, 'EDT': -5, 'CST': -6, 'CDT': -6, 'MST': -7, 'MDT': -7, 'PST': -8, 'PDT': -8, 'AKST': -9, 'AKDT': -9,
       'HST': -10, 'HDT': -10, 'AST': -4, 'ADT': -4,
       'HAST': -10}   # deviation 1: WQX code for Hawaii-Aleutian Standard Time (standard; no daylight shift)
DAYLIGHT = {'EDT', 'CDT', 'MDT', 'PDT', 'AKDT', 'HDT', 'ADT'}
Z = {'E': {'EST', 'EDT'}, 'C': {'CST', 'CDT'}, 'M': {'MST', 'MDT'}, 'P': {'PST', 'PDT'}, 'AK': {'AKST', 'AKDT'}, 'H': {'HST', 'HDT', 'HAST'},
     'A': {'AST', 'ADT'}}
STATE_ZONES = {'Alabama': 'C', 'Alaska': 'AK H', 'Arizona': 'M', 'Arkansas': 'C', 'California': 'P', 'Colorado': 'M', 'Connecticut': 'E',
               'Delaware': 'E', 'District of Columbia': 'E', 'Florida': 'E C', 'Georgia': 'E', 'Hawaii': 'H', 'Idaho': 'M P', 'Illinois': 'C',
               'Indiana': 'E C', 'Iowa': 'C', 'Kansas': 'C M', 'Kentucky': 'E C', 'Louisiana': 'C', 'Maine': 'E', 'Maryland': 'E',
               'Massachusetts': 'E', 'Michigan': 'E C', 'Minnesota': 'C', 'Mississippi': 'C', 'Missouri': 'C', 'Montana': 'M',
               'Nebraska': 'C M', 'Nevada': 'P M', 'New Hampshire': 'E', 'New Jersey': 'E', 'New Mexico': 'M', 'New York': 'E',
               'North Carolina': 'E', 'North Dakota': 'C M', 'Ohio': 'E', 'Oklahoma': 'C', 'Oregon': 'P M', 'Pennsylvania': 'E',
               'Puerto Rico': 'A', 'Rhode Island': 'E', 'South Carolina': 'E', 'South Dakota': 'C M', 'Tennessee': 'E C', 'Texas': 'C M',
               'Utah': 'M', 'Vermont': 'E', 'Virginia': 'E', 'Washington': 'P', 'West Virginia': 'E', 'Wisconsin': 'C', 'Wyoming': 'M'}
ZONES = {s: set().union(*(Z[z] for z in v.split())) for s, v in STATE_ZONES.items()}
QH = np.arange(20, 84)                                               # quarter-hours 05:00 ... 20:45


def check_freeze():
    """Hash check against the pre-specification record; not applied in this public copy (see README)."""


# ------------------------------------------------------------------ s1: records, screening, clocks
def read_zip(f, usecols=None):
    with zipfile.ZipFile(f) as z:
        b = z.read(z.namelist()[0])
    return pd.read_csv(io.BytesIO(b), dtype=str, low_memory=False, usecols=usecols)


def activities():
    man = pd.read_csv(HERE / 'wqp_manifest.csv', dtype=str); man = man[man.status == 'ok']
    orgs = pd.concat([read_zip(RAW / f, ['OrganizationIdentifier', 'OrganizationType']) for f in man[man.kind == 'organizations'].file])
    otype = orgs.dropna(subset=['OrganizationIdentifier']).drop_duplicates('OrganizationIdentifier').set_index('OrganizationIdentifier').OrganizationType
    cols = ['OrganizationIdentifier', 'ActivityIdentifier', 'ActivityTypeCode', 'ActivityMediaName', 'ActivityStartDate',
            'ActivityStartTime/Time', 'ActivityStartTime/TimeZoneCode', 'CharacteristicName']
    parts = []
    for r in man[man.kind == 'results'].itertuples():
        d = read_zip(RAW / r.file, lambda c: c in cols)
        parts.append(d.assign(state=r.state))
    A = pd.concat(parts, ignore_index=True)
    loss = dict(records=len(A))
    A = A[A.CharacteristicName.eq('Dissolved oxygen (DO)') & A.ActivityMediaName.eq('Water')]; loss['characteristic_media'] = len(A)
    loss['excluded_activity_types'] = A.loc[~A.ActivityTypeCode.isin(KEEP_TYPES), 'ActivityTypeCode'].fillna('<missing>').value_counts().to_dict()
    A = A[A.ActivityTypeCode.isin(KEEP_TYPES)]; loss['activity_type'] = len(A)
    dt = pd.to_datetime(A.ActivityStartDate, errors='coerce')
    A = A[dt.dt.month.between(6, 9) & dt.dt.year.between(2019, 2024)]; loss['june_september_2019_2024'] = len(A)
    A = A.assign(otype=A.OrganizationIdentifier.map(otype))
    A = A[A.otype.isin(STATE_TYPES)]; loss['state_organisations'] = len(A)
    key = ['OrganizationIdentifier', 'ActivityIdentifier']
    conflicts = int((A.groupby(key)['ActivityStartTime/Time'].nunique() > 1).sum())
    A = A.drop_duplicates(key); loss['activities'] = len(A); loss['activities_with_conflicting_times'] = conflicts
    return A.rename(columns={'ActivityStartTime/Time': 'time', 'ActivityStartTime/TimeZoneCode': 'tz'}), loss


def screen(A):
    t = pd.to_timedelta(A.time, errors='coerce'); mins = t.dt.total_seconds() / 60
    A = A.assign(t_min=mins, missing=t.isna() | A.tz.isna(), midnight=A.time.eq('00:00:00'),
                 tz_ok=[(z in ZONES.get(s, set())) for z, s in zip(A.tz, A.state)])
    rows = []
    for org, g in A.groupby('OrganizationIdentifier'):
        n = len(g); ht = g[g.t_min.notna()]
        qh = (ht.t_min // 15).astype(int)
        noon = float((qh == 48).mean()) if len(ht) else np.nan
        others = float(np.mean([(qh == q).mean() for q in (44, 45, 46, 47, 49, 50, 51, 52)])) if len(ht) else np.nan
        on_hour = float((ht.t_min % 60 == 0).mean()) if len(ht) else np.nan
        wz = g[g.tz.notna()]; tzc = float(wz.tz_ok.mean()) if len(wz) else np.nan
        r = dict(organisation=org, activities=n, states=';'.join(sorted(g.state.unique())), share_missing=float(g.missing.mean()),
                 share_midnight=float(g.midnight.mean()), share_noon=noon, mean_share_other_11_13=others,
                 share_on_hour=on_hour, share_tz_in_state_zones=tzc)
        fails = []
        if not r['share_missing'] <= .20: fails.append('missing time or zone > 20%')
        if not r['share_midnight'] <= .05: fails.append('00:00 > 5%')
        if not (np.isfinite(noon) and noon <= 2 * others): fails.append('noon heaping > 2x')
        if not (np.isfinite(on_hour) and on_hour <= .50): fails.append(':00 minutes > 50%')
        if not (np.isfinite(tzc) and tzc >= .95): fails.append('time zones < 95% in state zones')
        r['passes'] = not fails; r['reasons'] = '; '.join(fails); rows.append(r)
    return A, pd.DataFrame(rows)


def clocks(A, S):
    ok = set(S.loc[S.passes, 'organisation'])
    P = A[A.OrganizationIdentifier.isin(ok)]
    loss = dict(activities_passing_orgs=len(P))
    P = P[~P.missing & ~P.midnight & P.tz_ok]; loss['after_drop_missing_midnight_offzone'] = len(P)
    loss['time_zone_codes_used'] = P.tz.value_counts().to_dict()                  # daylight codes are shifted back 1 h
    loss['daylight_codes_mapped'] = sorted(set(P.tz) & DAYLIGHT)
    lst = P.t_min - np.where(P.tz.isin(DAYLIGHT), 60, 0)
    P = P.assign(qh=(lst // 15).astype(int)); P = P[P.qh.between(QH[0], QH[-1])]; loss['within_05_00_20_45_lst'] = len(P)
    dist, by_state = {}, []
    for s, g in P.groupby('state'):
        c = g.qh.value_counts().reindex(QH, fill_value=0).to_numpy(float)
        rec = dict(state=s, activities=len(g), organisations=int(g.OrganizationIdentifier.nunique()), usable=len(g) >= MIN_ACT)
        if len(g):
            p = c / c.sum(); cum = np.cumsum(p)
            rec.update(share_before_0900=float(p[QH < 36].sum()), median_lst=f'{int(QH[np.searchsorted(cum, .5)]) // 4:02d}:{int(QH[np.searchsorted(cum, .5)]) % 4 * 15:02d}')
            if rec['usable']:
                dist[s] = p
        by_state.append(rec)
    nat = np.mean(list(dist.values()), 0) if dist else None
    out = dict(screening_losses=loss, usable_states=sorted(dist), national=None)
    if nat is not None:
        cum = np.cumsum(nat); m = int(QH[np.searchsorted(cum, .5)])
        U = P[P.state.isin(dist)]
        out['national'] = dict(states=len(dist), organisations=int(U.OrganizationIdentifier.nunique()), activities=len(U),
                               share_before_0900=float(nat[QH < 36].sum()), median_lst=f'{m // 4:02d}:{m % 4 * 15:02d}')
    return dist, nat, pd.DataFrame(by_state), out


# ------------------------------------------------------------------ s2: replay
def nearest_matrix(Vr):
    """Vr: (days, 96). NV[d, q] = reading at q if valid, else the nearest valid quarter-hour within +-30 min (ties: earlier)."""
    NV = Vr.copy()
    for d in (1, 2):
        for s in (-d, d):                                                  # earlier (q - d) is tried before later (q + d)
            sh = np.full_like(Vr, np.nan)
            if s < 0:
                sh[:, d:] = Vr[:, :-d]
            else:
                sh[:, :-d] = Vr[:, d:]
            NV = np.where(np.isnan(NV), sh, NV)
    return NV


def binom90(X):
    """X: (draws, visits) with NaN = missing visit. 1 listed, 0 not listed, NaN insufficient (n < 10), as section_E_plan.decide."""
    valid = np.isfinite(X); n = valid.sum(1); k = ((X < L) & valid).sum(1)
    out = np.full(len(X), np.nan)
    for nn in np.unique(n):
        m = kmin('BINOM90', int(nn)) if nn else None
        if m is not None:
            sel = n == nn; out[sel] = (k[sel] >= m).astype(float)
    return out


def replay_site(V, g, p, rng):
    """P(list), P(not listed), P(insufficient) under the clock p for one site window g (index into V)."""
    acc = []
    for wd in range(5):
        for ph in range(4):
            rows = schedule_days(g, 4, wd, ph).index.to_numpy()
            if len(rows) == 0:
                acc.append(np.full(NDRAW, np.nan)); continue
            NV = nearest_matrix(V[rows].astype(float))
            q = rng.choice(QH, size=(NDRAW, len(rows)), p=p)
            acc.append(binom90(NV[np.arange(len(rows))[None, :], q]))
    a = np.concatenate(acc)
    return float(np.mean(a == 1)), float(np.mean(a == 0)), float(np.mean(np.isnan(a)))


def summarise(T, keys, designs, label):
    idx = np.random.default_rng(SEED).integers(0, len(keys), size=(B, len(keys)))
    exc = T.T_time > .10

    def parts(d, ix=None):
        fa = T.loc[exc, f'Pnot_{d}'].groupby(T.loc[exc, 'cluster']).mean().reindex(keys).to_numpy(float)
        fi = T.loc[~exc, f'Plist_{d}'].groupby(T.loc[~exc, 'cluster']).mean().reindex(keys).to_numpy(float)
        return (np.nanmean(fa), np.nanmean(fi)) if ix is None else (np.nanmean(fa[ix], 1), np.nanmean(fi[ix], 1))
    q = lambda x: [float(v) for v in np.quantile(x[np.isfinite(x)], [.025, .975])]
    rows, reps = [], {}
    for d in designs:
        fa, fi = parts(d); FA, FI = parts(d, idx); reps[d] = (FA, FI)
        rows.append(dict(frame=label, design=d, FA=fa, FA_ci=q(FA), FI=fi, FI_ci=q(FI), BER=(fa + fi) / 2, BER_ci=q((FA + FI) / 2),
                         sites=int(T.site.nunique()), clusters=len(keys), exceeding_sites=int(exc.sum())))
    for ref in ('7', '12'):
        FA, FI = reps['agency'][0] - reps[ref][0], reps['agency'][1] - reps[ref][1]
        a, b = rows[designs.index('agency')], rows[designs.index(ref)]
        rows.append(dict(frame=label, design=f'agency - {ref}', FA=a['FA'] - b['FA'], FA_ci=q(FA), FI=a['FI'] - b['FI'], FI_ci=q(FI),
                         BER=a['BER'] - b['BER'], BER_ci=q((FA + FI) / 2)))
    return rows


def replay(frame, dist):
    rng = np.random.default_rng(SEED)
    if frame == 'estuaries':
        V, meta = load('swmp'); _, full = supports(V); w = windows(meta, full, range(2021, 2025))
        loc = pd.read_csv(R / '_repro/data/validation_nerrs/station_locations.csv')
        sys.path.insert(0, str(W / 'probes2')); from wqp_probe import ABBR
        st_of = dict(zip(loc.station_code, loc.state.str.lower().map(ABBR)))
        E = pd.read_csv(W / 'r2E/E_listing_probabilities.csv.gz'); E['design'] = E.design.astype(str)
        E = E[(E.cohort == 'SWMP reserves') & (E.threshold == 4.0) & (E.cadence == 4)]
        comp = {d: E[E.design == d].set_index('station') for d in ('7', '12', 'working_hours_random')}
        w = w.rename(columns={'network': 'cluster', 'station': 'site'}); state = {s: st_of.get(s) for s in w.site.unique()}
    else:
        import rivers_run as RR
        S = pd.read_csv(W / 'rivers/river_sites.csv'); man = pd.read_csv(W / 'rivers/river_manifest.csv')
        V, M, _ = RR.build(S, man); _, full = supports(V); w = windows(M, full, range(2021, 2025))
        Rl = pd.read_csv(W / 'r2R/R_site_listing.csv.gz'); Rl = Rl[(Rl.threshold == 4.0) & (Rl.cadence == 4)].set_index('site')
        w = w.rename(columns={'network': 'cluster', 'station': 'site'}); state = {s: c for s, c in zip(w.site, w.cluster)}
    rows, skipped = [], []
    for st, g in w.groupby('site'):
        s = state.get(st)
        if s not in dist:
            skipped.append(dict(site=st, state=s)); continue
        g = g.assign(year=g.day.dt.year)
        pl, pn, pi = replay_site(V, g, dist[s], rng)
        rec = dict(cluster=g.cluster.iloc[0], site=st, state=s, T_time=truth(V, g.index.to_numpy(), L)[0],
                   Plist_agency=pl, Pnot_agency=pn, Pins_agency=pi)
        if frame == 'estuaries':
            for d, nm in (('7', '7'), ('12', '12'), ('working_hours_random', 'random_08_16')):
                rec[f'Plist_{nm}'] = comp[d].loc[st, 'Plist_BINOM90']; rec[f'Pnot_{nm}'] = comp[d].loc[st, 'Pnot_BINOM90']
        else:
            for h in ('7', '12'):
                rec[f'Plist_{h}'] = Rl.loc[st, f'Plist_{h}']; rec[f'Pnot_{h}'] = Rl.loc[st, f'Pnot_{h}']
            a = np.concatenate([decide(design_samples(V, sch, 'working_hours_random', rng), L)[0]['BINOM90']
                                for sch in [schedule_days(g, 4, wd, ph) for wd in range(5) for ph in range(4)]])
            rec['Plist_random_08_16'] = float(np.mean(a == 1)); rec['Pnot_random_08_16'] = float(np.mean(a == 0))
        rows.append(rec)
    T = pd.DataFrame(rows)
    res = summarise(T, sorted(T.cluster.unique()), ['agency', '7', '12', 'random_08_16'], frame)
    return T, res, pd.DataFrame(skipped, columns=['site', 'state'])


if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else ''
    if which not in ('clocks', 'replay_estuaries', 'replay_rivers'):
        sys.exit(__doc__)
    check_freeze(); OUT.mkdir(exist_ok=True)
    A, loss = activities(); A, S = screen(A); dist, nat, by_state, out = clocks(A, S)
    if which == 'clocks':
        S.to_csv(OUT / 'Q_organisation_screening.csv', index=False); by_state.to_csv(OUT / 'Q_clock_by_state.csv', index=False)
        pd.DataFrame({s: p for s, p in dist.items()}, index=[f'{q // 4:02d}:{q % 4 * 15:02d}' for q in QH]).to_csv(OUT / 'Q_clock_distributions.csv')
        out.update(record_losses=loss, organisations=len(S), organisations_passing=int(S.passes.sum()))
        json.dump(out, open(OUT / 'Q_clocks.json', 'w'), indent=1, default=float); print(json.dumps(out, indent=1, default=float))
    else:
        frame = which.split('_')[1]
        T, res, sk = replay(frame, dist)
        T.to_csv(OUT / f'Q_replay_sites_{frame}.csv', index=False); sk.to_csv(OUT / f'Q_replay_skipped_{frame}.csv', index=False)
        pd.DataFrame(res).to_csv(OUT / f'Q_replay_{frame}.csv', index=False)
        print(pd.DataFrame(res).to_string(index=False)); print('sites skipped (no usable clock):', len(sk))
