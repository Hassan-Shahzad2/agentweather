# Drift detection

The Drift Agent runs every hour after the Forecast and Alert agents (`src/agents/drift_agent.py`,
`src/monitoring/drift.py`). It checks **data drift** and **model drift** for every metric and
logs **every check**, not only the alarms, to the `drift_log` feature group (time, metric,
drift type, score, threshold, action taken).

## Data drift: are the live inputs unusual?

- **Live window:** the last 7 days of hourly features.
- **Reference:** the training years at the **same time of year** (day of year within ±15 days
  of the live week).
- **Key features per metric**, for example AQI: AQI, PM2.5, PM10, temperature, humidity, wind
  speed (full list in `KEY_FEATURES`).
- **Score per feature:** |z| = |live 7-day mean − seasonal mean| / the usual spread of 7-day
  means in the reference. The metric's score is the median over its key features.
- **Threshold: 2.5.**

### Why not compare with the whole training set?

Weather is seasonal. A December week compared with a whole year looks like drift every winter.
The seasonal reference removes that.

### Why not PSI?

The Population Stability Index (PSI) was tried first, with bins at the reference deciles. On
the 66 weeks after the training period (Sep 2025 – Dec 2026, never used for training), it went
above 0.5 in **30-80 % of weeks**. One week of weather is always narrower than a whole season,
so PSI calls normal weather "drift". The PSI values are still logged in the `detail` column.

### Calibration of the threshold

| Threshold on median \|z\| | Weeks flagged (66 weeks, worst metric) |
|---|---|
| 2.0 | 9 % |
| **2.5** | **1.5 %** |
| 3.0 | 1.5 % |

**2.5** keeps false alarms to about one week a year. A real shift is still caught clearly: adding
+8 °C, ×3 PM and −15 hPa to a real week scored **3.9-7.6** (test: `tests/test_drift.py`).

## Model drift: are the forecasts getting worse?

- Every +24 h forecast whose target hour has now been observed is compared with the observation
  (Forecast Ledger joined with the feature table).
- **Score:** the 7-day MAE divided by the production model's validation MAE at +24 h (stored in
  the Model Registry). Wind direction uses the circular error in degrees and skips calm hours.
- **Threshold: 1.5.** The forecasts are 50 % worse than validation.
- **At least 72 matured forecasts** are needed before judging, so a few bad hours are not an alarm.
  In the first day after deployment the check reports "waiting for 72 matured forecasts".

## Actions

When any check crosses its threshold (`src/monitoring/actions.py`):

1. **Alert the team:** a GitHub issue labelled `drift` with the scores (GitHub emails the owner).
   While an issue with the same title is open, no new one is opened ("team already alerted");
   closing the issue re-arms the alert.
2. **Start training:** `workflow_dispatch` of `train.yml`. Events from the default `GITHUB_TOKEN`
   don't start workflows, except `workflow_dispatch` and `repository_dispatch`, so this works
   from inside Actions. The workflow needs `actions: write` and `issues: write`.
3. **Cooldown:** at most one drift-triggered training run per 24 hours (read from the drift log).
   The training run still replaces production only if the new model is better, and since
   30 Dec 2026 the deployed model is refit on all data up to the newest hour, so a drift
   retrain learns the recent conditions that caused the drift ([model_choices.md](model_choices.md)).

`--dry-run` (and every local run) skips both actions; the drift log then says so.
