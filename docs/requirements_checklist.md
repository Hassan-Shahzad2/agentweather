# Requirements checklist

Every requirement of the project brief (*AgentWeather: Agentic Multi-Metric Weather & AQI
Forecasting System*), where it is met, and its status. Updated at the end of each phase.

✅ done (every line below).

## §2 Metrics to predict

| Requirement | Where | Status |
|---|---|---|
| AQI | `aqi_us` | ✅ |
| Temperature (°C) | `temp_c` | ✅ |
| Precipitation: mm **and** rain probability | `precip_mm` + `rain_occurred` (probability) | ✅ |
| Humidity (%) | `humidity_pct` | ✅ |
| UV index | `uv_index` | ✅ |
| Wind: speed **and** direction | `wind_speed_ms`, direction via sine and cosine | ✅ |
| Choose a city, fetch from available sources | Lahore; Open-Meteo, OpenWeather, AQICN (`docs/data_sources.md`) | ✅ |
| Predict each metric 24 h ahead | every hour +1 ... +24, official score at +24 (`docs/model_choices.md` §1) | ✅ |
| One model per metric, or one for all six | one per metric | ✅ |
| Judge with RMSE, MAE and R² | all three for every metric, plus Brier/PR-AUC for rain and circular error for wind direction | ✅ |

## §3 Data and feature pipeline (every hour)

| Requirement | Where | Status |
|---|---|---|
| Runs every hour | `.github/workflows/feature_pipeline.yml` | ✅ cron-job.org starts it every hour at :05; GitHub's own schedule is the backup (`docs/feature_store.md`) |
| 1. Fetch weather and pollutant data | `src/ingestion/` | ✅ |
| 2. Fuse and time-align to one record per timestamp | `src/features/fusion.py`: sources kept as separate features | ✅ |
| 3. Impute with a documented strategy | `src/features/imputation.py`, `docs/imputation.md`, past-only, every filled value flagged | ✅ |
| 4. Time features and derived features (rate of change, rolling averages) | `src/features/engineering.py`: 222 features | ✅ |
| 5. Store features **and raw observations** in Hopsworks | `weather_features` v4, `raw_observations` v4 (Delta tables) | ✅ |

## §4 Backfill

| Requirement | Where | Status |
|---|---|---|
| Same script for past dates | `pipelines/backfill.py` reuses the hourly code | ✅ |
| Targets by shifting 24 h ahead | `weather_targets`, `src/features/targets.py` | ✅ |
| Newest 24 h: forecasting only | no target row is stored for them | ✅ |
| (Internship guidance) at least 4 years | 2022-08-05 → present: 38,106 hours, 0 missing, 0 duplicates | ✅ |

## §5 Training pipeline (every day, and when the Drift Agent asks)

| Requirement | Where | Status |
|---|---|---|
| Runs every day | `.github/workflows/train.yml` (01:43 UTC) | ✅ |
| Runs when the Drift Agent asks | Drift Agent → `workflow_dispatch` of `train.yml`, 24 h cooldown (`docs/drift.md`) | ✅ |
| 1. Features and targets from the Feature Store | `weather_features` + `weather_targets` read from Hopsworks on every run | ✅ |
| 2. At least 3 families: statistical, classical ML, deep learning | SARIMAX; Ridge and gradient boosting; LSTM | ✅ |
| Time-based split | train / 24 h gap / validation / test (`docs/model_choices.md` §4) | ✅ |
| Compare with the naive baseline (value 24 h ago) | `naive` family in every table | ✅ |
| Report scores for each metric | `reports/models/results_h24.csv`, `best_models.csv`, figures | ✅ |
| 3. Store models in the Model Registry | `aw_<metric>` models in Hopsworks | ✅ |
| Replace only if better on validation | production re-scored on the same window; ≥1 % better and beats naive; decisions logged in `model_promotions` | ✅ |
| (Review) refit the chosen model on all data before deploying | `pipelines/train.py` `refit()`; `refit_window` in the model metadata (`docs/model_choices.md` §7) | ✅ |

## §6 Agentic reasoning layer

| Requirement | Where | Status |
|---|---|---|
| Four agents as nodes of one LangGraph graph, one shared state | `src/agents/graph.py` (`docs/agents.md`) | ✅ |
| State saved in the Forecast Ledger between runs | `agent_state` feature group, loaded at the start of each run | ✅ |
| Forecast Agent every hour after ingestion, then Alert and Drift | `agents` job after `features` in `feature_pipeline.yml` | ✅ |
| Weather Report Agent daily and after a new alert | rewritten on every run (covers daily and new alert); daily and new-alert editions are marked | ✅ |
| Forecast Agent: latest features + best registry model → forecast → Feature Store | `src/agents/forecast.py`: all 24 hours ahead, `forecasts` group | ✅ |
| Alert Agent: fixed rules for all six metrics; messages for public, sensitive groups, outdoor workers | `config/alert_rules.yaml` (cited thresholds), `src/agents/alerts.py` | ✅ |
| Weather Report Agent: one news-style report | `src/agents/report.py`: headline, lede, the day ahead, the air, what to do; `reports` group | ✅ |
| Drift Agent: data drift **and** model drift; alerts and starts retraining past a threshold | seasonal data drift and +24 h error ratio; GitHub issue + training run (`docs/drift.md`) | ✅ |
| Any LLM (e.g. Groq) with proper fallbacks | OpenAI → Groq → template; timeout, retries, JSON validation (`src/agents/llm.py`) | ✅ |
| Forecast Ledger (time, metric, forecast) in the Feature Store | `forecasts` + `agent_state` feature groups | ✅ |
| Agent call log (prompt, response, latency, status); failed calls = failure log | `agent_call_log`; failures = status error/timeout/invalid/fallback | ✅ |
| Drift log (time, metric, type, score, threshold, action) | `drift_log`: every check, not only alarms | ✅ |

## §7 Automated pipeline

| Requirement | Where | Status |
|---|---|---|
| Feature script every hour (GitHub Actions) | `feature_pipeline.yml` | ✅ see §3 |
| Training every day, and on drift | `train.yml`: daily schedule + dispatch from the Drift Agent | ✅ |

## §8 Guidelines

| Requirement | Where | Status |
|---|---|---|
| Thorough EDA on each metric before modelling | `notebooks/01_eda.ipynb`, `docs/eda_summary.md`, `reports/eda/` | ✅ |
| Explain models with SHAP/LIME | `reports/models/shap/`: global and per-forecast SHAP for every target | ✅ |
| Alerts for hazardous levels across all metrics | 18 rules over AQI, UV, temperature, heat index, humidity, rain, wind | ✅ |

## §9 Final submissions

| Requirement | Where | Status |
|---|---|---|
| End-to-end, automated system with a working agentic layer | hourly features + agents, daily training, drift retraining (GitHub Actions) | ✅ |
| Dashboard on a free host, presented as a weather report | Streamlit Community Cloud: https://agentweather-m-hassan.streamlit.app/ (`app/`) | ✅ |
| ... 24 h forecasts for all six metrics | Forecast page: cards and observed + forecast charts for all metrics | ✅ |
| ... the news-style report | Weather report page, with earlier reports and the writer | ✅ |
| ... "Agent Activity" panel with alerts | Alerts page (by audience) and Agent activity page (runs, LLM calls) | ✅ |
| ... EDA and SHAP explanations | Insights page: EDA charts, model comparison, SHAP global and local | ✅ |
| ... drift events and metrics, failed agent calls | Monitoring page (drift scores, forecast error, events) and the failure log on Agent activity | ✅ |
| Report: sources | `report/AgentWeather_Report.pdf` §4 (detail: `docs/data_sources.md`) | ✅ |
| Report: imputation | `report/AgentWeather_Report.pdf` §5 (detail: `docs/imputation.md`) | ✅ |
| Report: model choices | `report/AgentWeather_Report.pdf` §8 (detail: `docs/model_choices.md`) | ✅ |
| Report: issues and fixes | `report/AgentWeather_Report.pdf` §14 (full log: `docs/ISSUES.md`) | ✅ |
| Report: agent performance (alert quality, drift detection, LLM failures) | `report/AgentWeather_Report.pdf` §13; measured by `pipelines/agent_report.py` (agent-report button) | ✅ measured 11–27 Dec 2026: 302 agent runs, alert precision 100 %, recall 64 % (all misses rain), model drift caught for AQI and wind direction with 3 retrains, 310/310 alert LLM calls answered, template never needed |

## Beyond the brief

- 4+ years of history, every hour checked; raw data kept in a never-overwrite store.
- Data-quality detection: a real source error (Dec 2022 PM2.5) found and excluded.
- All 24 horizons every run, with error-by-horizon charts.
- Two baselines (naive and climatology) and rain/wind-specific scores.
- Automatic tests on every pipeline run, plus lint and tests on every push (`ci.yml`).
- Drift thresholds calibrated on a year of unseen data (false alarms about one week a year).
- The LLM can never change a number in an alert: numbers are written by code, advice with digits is rejected.

## Changes after the mentor review (30 Dec 2026 – 2 Jan 2027)

| Review point | Where | Status |
|---|---|---|
| 1. Refit the chosen model on all data after validation | `pipelines/train.py` (`refit`, `promote`), `docs/model_choices.md` §7 | ✅ every metric refit on about 38,600 hours daily |
| 2. Fallback for Hopsworks: saved models and recent features, forecast readable by the dashboard | `src/utils/snapshot.py`, `docs/fallback.md`; GitHub release `fallback-snapshot` | ✅ tested with Hopsworks blocked |
| 3. Insights page matching the live models, with MAE and R², LSTM explanations | `app/sections/insights.py`, `src/training/explain.py` (gradient SHAP for LSTMs) | ✅ |
| 4. A range around each forecast | `intervals()` in `pipelines/train.py`, `src/dashboard/views.py`, `app/charts.py` | ✅ 80 % range from out-of-sample errors |
| 5. News-style report, updated with every forecast | `src/agents/report.py`, `src/agents/graph.py` | ✅ |
| 6. Live inference button | `app/live_panel.py`, `src/dashboard/live.py` | ✅ |
| (Guidance to the cohort) near-real-time sources and their delay | `docs/data_sources.md` §8 | ✅ |
| (Guidance to the cohort) keep running while Hopsworks is frozen, show last update and source, sync back, mention outages | `docs/fallback.md`; dashboard "Last updated · Data source" line; `ISSUES.md` 31 Dec | ✅ |

