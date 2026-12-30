# Air Quality Guard

A complete, local-first M.Tech software project prototype for contextual air-quality sensor monitoring. It scores PM2.5 readings against both their station's recent history and readings from peer stations at the same time. The dashboard helps reviewers triage likely sensor faults versus broader pollution events.

> **Research honesty:** This is a baseline/prototype, not a validated environmental monitoring product. The included incidents are synthetic and must not be presented as real-world accuracy. The weather columns are currently captured and validated but not included in the baseline scoring; weather-aware modeling is a suitable extension and evaluation question.

## Features

- Streamlit dashboard with interactive station time series.
- Built-in deterministic demo dataset including shared events and injected sensor faults.
- CSV upload with schema, date, and range validation.
- Interpretable robust temporal and peer-station scores.
- Configurable history window and anomaly threshold.
- Demo-only precision, recall, and F1 evaluation.
- Focused unit tests.

## Run locally

Python 3.10 or later is recommended.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit. The built-in demo works without downloading data.

## CSV format

Each row must contain:

| Column | Meaning | Example |
|---|---|---|
| `timestamp` | Reading time (ISO date/time recommended) | `2025-01-01T04:00:00Z` |
| `station_id` | Stable station identifier | `North-01` |
| `latitude` | Decimal degrees, -90 to 90 | `28.681` |
| `longitude` | Decimal degrees, -180 to 180 | `77.221` |
| `pm25` | PM2.5 concentration in µg/m³; non-negative | `42.7` |
| `temperature` | Temperature; unit should be consistent in your dataset | `19.2` |
| `humidity` | Relative humidity; unit should be consistent | `58.0` |

Optional `event_type` labels are used only for evaluation. Do not include them for ordinary unlabeled data.

## Run tests

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest
```

## Method and limitations

For each station, the app compares the current value with a trailing rolling median and median absolute deviation (MAD). It also compares the value with the median of stations reporting at the same timestamp. A high score on both axes is labeled **Likely sensor fault**; a historical spike shared by peers is labeled **Possible shared pollution event**. The labels are cautious interpretations, not causal findings.

This baseline currently:

- expects readings to be sampled consistently enough for a row-count rolling window;
- compares peers at exactly matching timestamps;
- does not yet use weather, geographic distance, or time interpolation;
- cannot reliably distinguish a localized pollution event from a faulty sensor without external evidence.

## M.Tech extension / research plan

1. Establish a literature review and baseline comparisons (rolling robust z-score, Isolation Forest, and a peer-consensus method).
2. Obtain a documented real dataset and define a leakage-safe time/station holdout.
3. Add weather features and a distance-aware station graph; compare against the baseline using ablations.
4. Evaluate detection and fault/event triage separately, report uncertainty and coverage limitations.
5. Document reproducibility, data provenance, ethical use, and failure cases.

## Project layout

```text
air-quality-guard/
  airguard/       validation, demo data, detector, evaluation
  tests/          focused behavior tests
  app.py          Streamlit dashboard
  requirements.txt
```
