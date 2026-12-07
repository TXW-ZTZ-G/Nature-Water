"""C5 (audit round, 2026-12-03; post hoc, descriptive). Agency sampling clocks: facts for the Methods and Fig. 3 legend.
Uses the amended (deviation 1) screening of clock/clock_run.py by import (screen, clocks and constants unchanged) on the
local Water Quality Portal files already retrieved (_repro/data/wqp/raw; no download). The activity table is rebuilt exactly as
clock_run.activities() does, with one extra column read (MonitoringLocationIdentifier) to count distinct visits; the counts
are asserted against the stored r2Q/Q_clocks.json.
  (a) pooled equal-weight median at minute resolution (amended run), and the frozen 37-jurisdiction quarter-hour median;
  (b) distinct visits (organisation, site, date, time) among the retained records;
  (c) the clocks without South Dakota, Arizona and Arkansas (recording artefacts), and river false attainment at agency
      hours without Arkansas's gauges (from the stored per-gauge replay r2Q/Q_replay_sites_rivers.csv); reserve sites per clock;
  (d) which jurisdictions were retrieved (clock_download.states()), for Nevada and Vermont.
Output: _work/r2AUD/C5_agency_clocks.json."""
import io, json, sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
R = Path(__file__).resolve().parents[2]; W = R / '_work'
sys.path.insert(0, str(W / 'clock'))
import clock_run as C     # noqa: E402  (no side effect at import beyond sys.path)

man = pd.read_csv(W / 'clock/wqp_manifest.csv', dtype=str); man = man[man.status == 'ok']


def read_zip(f, usecols):
    with zipfile.ZipFile(f) as z:
        b = z.read(z.namelist()[0])
    return pd.read_csv(io.BytesIO(b), dtype=str, low_memory=False, usecols=usecols)


# ---- clock_run.activities(), with MonitoringLocationIdentifier kept
orgs = pd.concat([read_zip(C.RAW / f, ['OrganizationIdentifier', 'OrganizationType']) for f in man[man.kind == 'organizations'].file])
otype = orgs.dropna(subset=['OrganizationIdentifier']).drop_duplicates('OrganizationIdentifier').set_index('OrganizationIdentifier').OrganizationType
cols = ['OrganizationIdentifier', 'ActivityIdentifier', 'ActivityTypeCode', 'ActivityMediaName', 'ActivityStartDate',
        'ActivityStartTime/Time', 'ActivityStartTime/TimeZoneCode', 'CharacteristicName', 'MonitoringLocationIdentifier']
A = pd.concat([read_zip(C.RAW / r.file, lambda c: c in cols).assign(state=r.state) for r in man[man.kind == 'results'].itertuples()], ignore_index=True)
A = A[A.CharacteristicName.eq('Dissolved oxygen (DO)') & A.ActivityMediaName.eq('Water')]
A = A[A.ActivityTypeCode.isin(C.KEEP_TYPES)]
dt = pd.to_datetime(A.ActivityStartDate, errors='coerce')
A = A[dt.dt.month.between(6, 9) & dt.dt.year.between(2019, 2024)]
A = A.assign(otype=A.OrganizationIdentifier.map(otype)); A = A[A.otype.isin(C.STATE_TYPES)]
A = A.drop_duplicates(['OrganizationIdentifier', 'ActivityIdentifier'])
A = A.rename(columns={'ActivityStartTime/Time': 'time', 'ActivityStartTime/TimeZoneCode': 'tz'})
A, S = C.screen(A)
dist, nat, by_state, out0 = C.clocks(A, S)
Q = json.load(open(W / 'r2Q/Q_clocks.json'))
assert out0['national'] == Q['national'], (out0['national'], Q['national'])
assert len(A) == Q['record_losses']['activities']

# retained records, exactly as clocks() forms them
ok = set(S.loc[S.passes, 'organisation'])
P = A[A.OrganizationIdentifier.isin(ok)]
P = P[~P.missing & ~P.midnight & P.tz_ok]
lst = P.t_min - np.where(P.tz.isin(C.DAYLIGHT), 60, 0)
P = P.assign(lst_min=lst, qh=(lst // 15).astype(int)); P = P[P.qh.between(C.QH[0], C.QH[-1])]
U = P[P.state.isin(dist)]
assert len(U) == Q['national']['activities'] == 573398
MIN = np.arange(C.QH[0] * 15, (C.QH[-1] + 1) * 15)          # 05:00 ... 20:59 LST


def pooled(sub, states):
    """Equal-weight pooled clock over states: quarter-hour and minute medians (first class with cumulative share >= 0.5), share before 09:00."""
    pq = np.mean([sub[sub.state == s].qh.value_counts(normalize=True).reindex(C.QH, fill_value=0).to_numpy() for s in states], 0)
    pm = np.mean([sub[sub.state == s].lst_min.astype(int).value_counts(normalize=True).reindex(MIN, fill_value=0).to_numpy() for s in states], 0)
    q = int(C.QH[np.searchsorted(np.cumsum(pq), .5)]); m = int(MIN[np.searchsorted(np.cumsum(pm), .5)])
    return dict(jurisdictions=len(states), organisations=int(sub[sub.state.isin(states)].OrganizationIdentifier.nunique()),
                records=int(sub.state.isin(states).sum()), median_quarter_hour=f'{q // 4:02d}:{q % 4 * 15:02d}',
                median_minute=f'{m // 60:02d}:{m % 60:02d}', share_before_0900=float(pq[C.QH < 36].sum()),
                share_before_0900_minutes=float(pm[MIN < 540].sum()))


res = dict(status='post hoc (audit round, 2026-12-03)', source='local WQP files (clock/wqp_manifest.csv), screened by clock_run.screen/clocks (amended run)')
res['a_amended'] = pooled(U, sorted(dist))
assert res['a_amended']['median_quarter_hour'] == Q['national']['median_lst']
FZ = json.load(open(W / 'r2Q/frozen_version_before_dev1/Q_clocks.json'))
res['a_frozen_before_dev1'] = dict(jurisdictions=FZ['national']['states'], median_quarter_hour=FZ['national']['median_lst'],
                                   share_before_0900=FZ['national']['share_before_0900'], records=FZ['national']['activities'])
res['b_distinct_visits'] = int(U.drop_duplicates(['OrganizationIdentifier', 'MonitoringLocationIdentifier', 'ActivityStartDate', 'time']).shape[0])
res['b_records'] = len(U)
# (c) recorded-hour profiles of the three organisations and the pooled clock without their jurisdictions
prof = {}
for org in ('SDDENR_WQX', 'AZDEQ_SW', 'ARDEQH2O_WQX'):
    g = A[(A.OrganizationIdentifier == org) & A.t_min.notna()]
    h = (g.t_min // 60).astype(int).value_counts().sort_index()
    prof[org] = dict(records=int(len(g)), passes=bool(S.set_index('organisation').loc[org, 'passes']),
                     states=S.set_index('organisation').loc[org, 'states'], recorded_hour_counts={int(k): int(v) for k, v in h.items()},
                     tz_codes=g.tz.value_counts().to_dict(), latest_recorded=str(g.time.max()), earliest_recorded=str(g.time.min()))
res['c_organisation_profiles'] = prof
drop = ['South Dakota', 'Arizona', 'Arkansas']
res['c_orgs_in_dropped_states'] = {s: sorted(U.loc[U.state == s, 'OrganizationIdentifier'].unique()) for s in drop}
res['c_without_SD_AZ_AR'] = pooled(U[~U.state.isin(drop)], sorted(set(dist) - set(drop)))
# river false attainment at agency hours on the gauges with a state clock, without Arkansas
RS = pd.read_csv(W / 'r2Q/Q_replay_sites_rivers.csv')


def fa(T):
    e = T[T.T_time > .10]
    return dict(gauges=int(T.site.nunique()), jurisdictions=int(T.cluster.nunique()), impaired=int(len(e)), impaired_jurisdictions=int(e.cluster.nunique()),
                FA_agency=float(e.groupby('cluster').Pnot_agency.mean().mean()))


res['c_rivers_all_state_clock'] = fa(RS)
res['c_rivers_without_AR'] = fa(RS[~RS.state.isin(drop)])
res['c_rivers_gauges_by_dropped_state'] = {s: int((RS.state == s).sum()) for s in drop}
RE = pd.read_csv(W / 'r2Q/Q_replay_sites_estuaries.csv')
res['c_reserve_sites_by_dropped_state'] = {s: int((RE.state == s).sum()) for s in drop}
# (d) retrieval
retrieved = sorted(man.state.unique())
rs = pd.read_csv(W / 'rivers/river_sites.csv')
res['d_retrieved_jurisdictions'] = len(retrieved)
res['d_rule'] = 'clock_download.states(): jurisdictions of the river gauge candidates (rivers/river_sites.csv) and of the reserves'
res['d_nevada_vermont'] = {s: dict(retrieved=s in retrieved, river_candidates=int((rs.state == s).sum())) for s in ('Nevada', 'Vermont')}
res['d_retrieved_without_usable_clock'] = sorted(set(retrieved) - set(dist))
json.dump(res, open(W / 'r2AUD/C5_agency_clocks.json', 'w', encoding='utf8'), indent=1, default=str)
print(json.dumps(res, indent=1, default=str))
