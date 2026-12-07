# Official code for "Sampling hour decides how often oxygen-impaired river and estuary sites would be listed"

This repository contains the analysis code and the derived data for the paper. The scripts retrieve and screen continuous dissolved-oxygen records from estuaries and rivers, replay grab-sampling schedules on them and score the resulting listing decisions.

## Repository structure

Paths are relative to the repository root. The folder names (`r2E`, `roundB` and so on) are working labels.

| Analysis | Scripts | Outputs |
|---|---|---|
| Retrieval and screening of the estuarine records; base replay functions | `_repro/*.py`, `_work/fetch_maryland.py` | `_repro/data/`, `_repro/results/` |
| Site-day tables built from the screened records | `_work/build_tables.py`, `build_tables_A4.py`, `extract_E.py`, `extract_E2.py` | `_work/tables/` (column descriptions in its `README.md`) |
| Listing analysis at the estuarine reserves, 2021–2024: hour and rule contrasts, secondary tables, follow-ups | `_work/section_E_*.py` | `_work/r2E/` |
| Schedule-level comparisons of cadence, hour and scoring, with their checks and sensitivities | `_work/section_A4*.py`, `section_B*.py`, `section_C*.py`, `section_D*.py` | `_work/r2A4/`, `r2B/`, `r2C/`, `r2D/`, `tables_D2/` |
| Held-out replication at the reserves, 2013–2020 | `_work/heldout/` | `_work/r2H/` |
| River gauges: site selection, download, replay, salinity secondary | `_work/rivers/` | `_work/r2R/` |
| Agency sampling hours from the Water Quality Portal and their replay | `_work/clock/`, `_work/probes2/wqp_probe.py` | `_work/r2Q/` |
| Uniform-hour reference; English rivers | `_work/roundC/` | `_work/r2Z/`, `_work/r2E2/` |
| Change in errors with sample size; straddling; equivalence | `_work/amplification/`, `_work/equivalence/` | `_work/r2N/`, `_work/r2X/` |
| Site-specific translation from a short deployment; two-stage assessment and candidate remedies | `_work/deploy/`, `_work/twostage/`, `_work/solution/` | `_work/r2K/`, `_work/r2W/` |
| Design search | `_work/framework/` | `_work/r2F/` |
| Further river analyses and the Texas case | `_work/rplus/`, `_work/roundB/`, `_work/texas/` | `_work/r2U/`, `_work/r2Y/`, `_work/r2TX/` |
| Tidal-stage check; pH; severity | `_work/tidal/`, `_work/vars2/`, `_work/ph/`, `_work/section_S_severity.py` | `_work/r2T/`, `_work/r2V/`, `_work/r2S/` |
| Post hoc items and later checks | `_work/posthoc/`, `_work/audit_round/` | `_work/r2P/`, `_work/r2AUD/` |
| Per-site shares of low readings by quarter-hour (the data behind Fig. 1e) | `_work/figs/fig1e_heatmap_data.py` | `_work/figs/v4/data/` |

`_review/` holds the listing rules and the criteria by reserve that the scripts read. `_repro/data/geography/` holds the Natural Earth boundary files.

The Maryland and Narragansett Bay readings are in `_work/tables/` (`readings_md`, `readings_ri`, `E2_days_md`, `E2_days_ri`) and in `_repro/data/ridem_network_bottom_2008_2011.csv.gz`.

`SHA256SUMS.txt` gives the SHA-256 of every file in the repository.

## Data

The repository includes the derived site-level and schedule-level outputs, the download manifests, and the Maryland and Narragansett Bay readings used in the regional analyses.

Records of the NERRS System-Wide Monitoring Program (SWMP) are not redistributed, at the request of the NERRS Centralized Data Management Office ([CDMO](https://cdmo.baruch.sc.edu/)). `SWMP_manifest.csv` lists the SWMP files used in the analysis, with the SHA-256 of each file and the script that retrieves or rebuilds it.

The other raw records are public and are retrieved by the download scripts: the [USGS Water Data API](https://api.waterdata.usgs.gov/ogcapi/), the [Water Quality Portal](https://www.waterqualitydata.us/), the [Environment Agency Hydrology API](https://environment.data.gov.uk/hydrology/), Maryland [Eyes on the Bay](https://www.eyesonthebay.dnr.maryland.gov/contmon/ContMon.cfm) and the [Narragansett Bay Fixed-Site Monitoring Network](https://dem.ri.gov/environmental-protection-bureau/water-resources/research-monitoring/narraganset-bay-assessment-data). Each download has a manifest with the SHA-256 of every response.

## Installation

Python 3.11.18 with the packages listed in `requirements.txt`:

```
pip install -r requirements.txt
```

## Usage

Run the commands from the `_work` folder. A script takes no argument unless one is shown.

### 1. Retrieve the raw records

```
python ../_repro/validation_nerrs.py     # SWMP oxygen at the reserves, 2021-2024
python heldout/heldout_download.py       # SWMP oxygen, 2013-2020
python fetch_maryland.py                 # Maryland Eyes on the Bay, 2020-2024
python rivers/rivers_download.py         # USGS river gauges, 2021-2024 (about 0.9 GB)
python clock/clock_download.py           # sampling times from the Water Quality Portal
```

### 2. Build the site-day tables

```
python build_tables.py
python extract_E.py
python extract_E2.py
```

### 3. Run the analyses

```
python section_E_plan.py                 # reserves, 2021-2024: listing probabilities by visit hour, cadence, rule and criterion
python section_E_contrasts.py            # hour and rule contrasts with bootstrap intervals
python section_E_secondary.py            # secondary tables
python heldout/heldout_run.py            # held-out replication, 2013-2020
python rivers/rivers_run.py              # river gauges
python clock/clock_run.py clocks         # agency sampling hours
python clock/clock_run.py replay_estuaries
python clock/clock_run.py replay_rivers
```

The other analyses listed under [Repository structure](#repository-structure) are run in the same way. The docstring at the top of each script gives its inputs, outputs and arguments. Outputs are written to the folders listed there and replace the files provided. Random seeds are fixed in the scripts.

## Citation

If you use this code or data, please cite:

```bibtex
@unpublished{tao2026sampling,
  title  = {Sampling hour decides how often oxygen-impaired river and estuary sites would be listed},
  author = {Tao, Xiaowen and Zhang, Tianze and Wang, Daichao and Cao, Dongpu and Qin, Hongde},
  year   = {2026},
  note   = {Manuscript submitted to Nature Water}
}
```

## Licence

The code is released under the MIT License (see `LICENSE`).
