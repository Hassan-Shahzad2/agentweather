# AgentWeather

Agentic multi-metric weather and air-quality forecasting for **Lahore, Pakistan**.
10Pearls SHINE Internship, Cohort 10.

AgentWeather forecasts six metrics for the next 24 hours on a fully managed, serverless and free
stack. A LangGraph agent layer produces the forecasts, writes hazard alerts and a news-style
weather report, and watches for data and model drift. Every agent decision is logged.

[![ci](https://github.com/Hassan-Shahzad2/agentweather/actions/workflows/ci.yml/badge.svg)](https://github.com/Hassan-Shahzad2/agentweather/actions/workflows/ci.yml)
[![feature-pipeline](https://github.com/Hassan-Shahzad2/agentweather/actions/workflows/feature_pipeline.yml/badge.svg)](https://github.com/Hassan-Shahzad2/agentweather/actions/workflows/feature_pipeline.yml)
[![train](https://github.com/Hassan-Shahzad2/agentweather/actions/workflows/train.yml/badge.svg)](https://github.com/Hassan-Shahzad2/agentweather/actions/workflows/train.yml)

> **Status:** all phases are built and running: setup, ingestion, the hourly Feature Store
> pipeline, the 4-year backfill, the EDA, training (six model families, SHAP, Model Registry,
> daily training), the four agents, drift detection, full automation and the dashboard. Every
> production model beats the naive baseline ([report, section 8](report/AgentWeather_Report.pdf)). The brief is tracked
> line by line in [`docs/requirements_checklist.md`](docs/requirements_checklist.md).
>
> **Live dashboard: [agentweather-m-hassan.streamlit.app](https://agentweather-m-hassan.streamlit.app/)** ([how it works](docs/dashboard.md)).

## Submission at a glance

| The brief asks for | Where it is |
|---|---|
| End-to-end automated forecasting system with a working agentic layer | this repository: hourly feature pipeline + 4 LangGraph agents, daily training, drift-triggered retraining, all on GitHub Actions ([Actions tab](https://github.com/Hassan-Shahzad2/agentweather/actions)) |
| Deployed, publicly accessible dashboard | **https://agentweather-m-hassan.streamlit.app/** |
| Report: complete implementation, setup, data sources, imputation, model choices, challenges and fixes, agent performance (alert quality, drift detection, LLM call failures) | **[report/AgentWeather_Report.pdf](report/AgentWeather_Report.pdf)** (PDF) |
| Every requirement of the brief, line by line | [docs/requirements_checklist.md](docs/requirements_checklist.md) |

## Architecture

1. **Feature pipeline** (hourly, GitHub Actions): fetches weather and pollution data, fuses and
   time-aligns the sources, imputes gaps, computes features, and stores raw observations and
   features in the Hopsworks Feature Store, with a backup copy outside Hopsworks
   ([fallback](docs/fallback.md)).
2. **Training pipeline** (daily, and when the Drift Agent asks): trains statistical, classical ML
   and deep learning models against a naive baseline, chooses on held-out data, refits the chosen
   model on all data, and registers it only if it beats the current one on validation.
3. **Agent layer** (LangGraph): Forecast, Alert, Weather Report and Drift agents in one graph,
   sharing state through the Forecast Ledger.
4. **Dashboard** (Streamlit): a public weather-report website with forecasts and their 80 %
   ranges, the report, agent activity, model insights, monitoring and a live-run button.

## Schedule (GitHub Actions, UTC)

| Workflow | When | What it runs |
|---|---|---|
| `feature_pipeline.yml` | every hour at :05 (started by cron-job.org), GitHub's own schedule at :17 and :47 as a backup, + button | ingestion and features, then the agent graph: Forecast → Alert → Drift → Weather Report; backup copy updated |
| `train.yml` | daily 01:43 + Drift Agent + button | all model families, refit on all data, Model Registry update (replace only if better), SHAP, backup of models and dataset |
| `maintain_store.yml` | daily 00:23 + button | Delta table upkeep: table settings, checkpoint, compact, prune, vacuum (no paid Hopsworks job) |
| `keep_dashboard_awake.yml` | every 2 hours + button | opens the public dashboard in a headless browser so Streamlit does not put it to sleep |
| `ci.yml` | every push and pull request | lint (ruff) and unit tests |
| `agent_report.yml` | button | agent performance tables for report §6 |
| `backfill.yml`, `eda.yml`, `migrate_delta.yml` | button | history backfill, EDA report, one-off table migration |

## Data sources

| Source | Used for |
|---|---|
| Open-Meteo Forecast and Historical Forecast APIs | Temperature, humidity, precipitation, wind and UV (history and live) |
| Open-Meteo Air Quality API | US AQI, PM2.5 and PM10 (history and live) |
| OpenWeather Current Weather and Air Pollution APIs | Second source for weather and pollutant concentrations |
| AQICN | Nearest live station (Amritsar, about 50 km away) as a regional AQI feature and cross-check |

Details, units, history depth and the reasons behind each choice: [`docs/data_sources.md`](docs/data_sources.md).

## Tech stack

Python, scikit-learn (Ridge, gradient boosting), PyTorch (LSTM), statsmodels SARIMAX, Hopsworks
(Feature Store and Model Registry), LangGraph, OpenAI and Groq LLM APIs, OpenWeather, AQICN and
Open-Meteo APIs, GitHub Actions, Streamlit Community Cloud, SHAP, Git.

## Project structure

```
agentweather/
├── config/          settings.yaml (city, hosts, station, model names)
├── .github/         GitHub Actions workflows (hourly features + agents, training, upkeep, CI)
├── docs/            data sources, issues log, report
├── notebooks/       exploration and EDA (00_api_exploration, 01_eda)
├── app/             Streamlit dashboard (pages in app/sections/)
├── reports/         EDA and model reports: figures, tables, SHAP (read by the dashboard)
├── report/          final project report (PDF)
├── pipelines/       runnable pipelines (features, backfill, training, agents, upkeep, reports)
├── scripts/         helper scripts (secret check, dashboard checks, keep-awake visit)
├── tests/           unit tests (pytest), no internet or keys needed
├── src/
│   ├── ingestion/   one client per data source
│   ├── features/    fusion, imputation, feature engineering
│   ├── training/    models, evaluation, registry
│   ├── agents/      LangGraph graph and agents
│   ├── monitoring/  drift detection and logging
│   └── utils/       configuration and shared helpers
├── requirements.txt
└── .env.example     names of the required keys (values stay private)
```

## Setup (Windows, PowerShell)

Requires Python 3.11.

```powershell
git clone https://github.com/Hassan-Shahzad2/agentweather.git
cd agentweather
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Fill in the keys in `.env` (OpenWeather, AQICN, Hopsworks, OpenAI, Groq). The same names are
stored as GitHub Actions secrets for the automated pipelines.

Build the fused hourly table for the last 3 days and print a summary (`--no-keys` uses only
Open-Meteo, which needs no key):

```powershell
python -m src.features.dataset --days 3
```

Run the hourly feature pipeline once without writing anything (`--dry-run`), then for real:

```powershell
python -m pipelines.feature_pipeline --dry-run
python -m pipelines.feature_pipeline --wait
```

Train every model family and write the comparison report (tables, figures, SHAP) to
`reports/models/`, or run the daily registry update:

```powershell
python -m pipelines.train --report
python -m pipelines.train
```

Open the dashboard (reads the Feature Store; details in [`docs/dashboard.md`](docs/dashboard.md)):

```powershell
streamlit run app/streamlit_app.py
```

Run the tests:

```powershell
python -m pytest
```

Before every commit, check that no key has leaked into a project file:

```powershell
.\scripts\check_secrets.ps1
```

## Documentation

- [Data sources](docs/data_sources.md)
- [Imputation](docs/imputation.md)
- [Feature Store, hourly pipeline and backfill](docs/feature_store.md)
- [EDA summary](docs/eda_summary.md)
- [Model choices and results](docs/model_choices.md)
- [Agents](docs/agents.md)
- [Drift detection](docs/drift.md)
- [Dashboard](docs/dashboard.md)
- [Running without Hopsworks (fallback)](docs/fallback.md)
- [Requirements checklist](docs/requirements_checklist.md)
- **[Final report (PDF)](report/AgentWeather_Report.pdf)**
- [Detailed results in Markdown](docs/REPORT.md): full score tables and agent measurements
- [Issues and fixes](docs/ISSUES.md)

## License

MIT
