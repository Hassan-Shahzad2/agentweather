# Model choices

How the forecasting models were chosen, trained, compared and promoted (brief §2 and §5).
All numbers come from `python -m pipelines.train --report` (files in `reports/models/`).

## 1. What "24-hour forecast" means

Every run forecasts **every hour of the next 24** (horizons +1 h ... +24 h) for every metric.

- The brief's **official score is at +24 h** ("predict each metric 24 hours ahead"). All tables
  that compare models use +24 h.
- The other 23 horizons cost almost nothing extra and give the dashboard a full 24-hour curve
  from **every single run**. With the earlier plan (one value 24 h ahead per run), the curve
  would be built from the last 24 runs, and GitHub's unreliable hourly schedule left holes.
- `reports/models/error_by_horizon.png` shows how the error grows from +1 h to +24 h.
- Labels for +1 ... +24 come from shifting the hourly features table, exactly like the
  +24 h targets in `weather_targets` (Phase 3). The +24 h labels are cross-checked against
  `weather_targets` on every run; differences are reported, not hidden (see `ISSUES.md`).

## 2. What is predicted

| Brief metric | Target(s) | Notes |
|---|---|---|
| AQI | `aqi_us` (0-500) | Open-Meteo US AQI; OpenWeather and AQICN stay separate inputs, never averaged |
| Temperature | `temp_c` | |
| Precipitation | `precip_mm` **and** `rain_occurred` | amount (regression) and probability of at least 0.1 mm (classification) |
| Humidity | `humidity_pct` | capped at 100 |
| UV index | `uv_index` | forced to 0 for hours that were night in every training hour of that month |
| Wind | `wind_speed_ms`, `wind_dir_sin`, `wind_dir_cos` | direction is learned as sine and cosine, turned back into degrees |

One model **per metric** (the brief allows either). Each model outputs all 24 horizons.
Negative amounts are clipped to 0, probabilities to 0-1.

## 3. Model families (brief: at least 3 different families)

| Family | Model | How it is set up |
|---|---|---|
| Baseline | **naive**: the value 24 h before the target hour | the brief's baseline; every model must beat it |
| Baseline | **climatology**: average for that hour of day and month | a second, harder baseline for wind and rain |
| Statistical | **SARIMAX(1,0,1)(1,0,1)24** | fitted on the latest 90 days (longer fits take minutes and gain nothing); forecasts all 24 h from each hour |
| Classical ML | **Ridge** regression | all ~190 features, standardised; penalty chosen on a time-ordered inner split; logistic regression for rain |
| Classical ML | **Gradient boosting** (HistGradientBoosting) | one model for all horizons with "hours ahead" and target hour as inputs |
| Deep learning | **LSTM** (PyTorch) | last 72 hours of 19 core series in, 24 values out; early stopping on the last 10 % of training |

Prophet was not used: SARIMAX already covers the statistical family and Prophet adds a heavy
dependency. Random Forest was replaced by gradient boosting, which is faster and usually better
on tabular data.

## 4. Time-based split

No shuffling: neighbouring hours are almost identical, so a random split would leak the future.

| Split | Hours | Used for |
|---|---|---|
| Train | 2022-08-05 → 2025-08-31 (26,928 h) | fitting |
| Gap | 24 h | the last training labels reach 24 h into the next block, so they are dropped |
| Validation | 2025-09-01 → 2026-02-28 (4,344 h) | choosing the best family |
| Test | 2026-03-01 → newest (6,816 h) | reported once, never used for choices |

The daily run (§7) uses a **rolling** split instead: the newest 180 days are validation and
everything before them is training, so production models always see the newest data.

Excluded: the AQI hours of the December 2022 PM2.5 glitch (EDA finding, `config/settings.yaml`).

## 5. Scores

- Every metric: **RMSE, MAE and R²** (the brief's three).
- Rain probability: also **Brier score** and **PR-AUC**. Rain falls in ~7 % of hours, so
  accuracy would mislead.
- Wind direction: **circular mean error in degrees** (350° vs 10° is 20° apart, not 340°);
  calm hours (< 1 m/s) are skipped because direction means little there.
- The score that picks the winner: RMSE; Brier for rain; circular error for wind direction.

## 6. Results (validation, +24 h)

| Metric | Best family | Score | Best | Naive | Better than naive |
|---|---|---|---|---|---|
| AQI | Ridge | RMSE | 20.1 | 25.5 | 21 % |
| Temperature (°C) | Ridge | RMSE | 1.31 | 1.33 | 1 % |
| Precipitation (mm) | LSTM | RMSE | 0.27 | 0.57 | 52 % |
| Rain probability | Gradient boosting | Brier | 0.024 | 0.050 | 51 % |
| Humidity (%) | Ridge | RMSE | 7.4 | 7.9 | 7 % |
| UV index | Gradient boosting | RMSE | 0.34 | 0.41 | 17 % |
| Wind speed (m/s) | Ridge | RMSE | 0.72 | 0.85 | 15 % |
| Wind direction | Ridge | mean error | 48.6° | 55.9° | 13 % |

Every metric beats the naive baseline. On the test period (never used for choices), the
validation winners still beat naive on every metric, e.g. AQI RMSE 23.5 vs 30.3.
Full tables: `results_h24.csv` (all families, validation and test), `results_all_horizons.csv`.

What we learned:
- **Temperature** 24 h ahead is almost the same as now (EDA: r = 0.96), so naive is very hard
  to beat; the gain is small but real, and larger on the test period (2.11 vs 2.25).
- **SARIMAX** is the weakest learned model. It only sees its own past and the latest 90 days,
  while the others also use the other metrics and 3 years of history.
- **No single family wins everything**, which is why the registry keeps the best family per metric.
- Rain amount is hard for every model (R² ≈ 0). The probability model is the useful one.

## 7. Model Registry and the replace-only-if-better rule

Daily run (`.github/workflows/train.yml`, 01:43 UTC):

1. Train all families on the rolling split and score them on the newest 180 days.
2. For each metric, take the best family as the candidate.
3. Load the current production model from the Hopsworks Model Registry and **re-score it on the
   same 180 days** (scores from different windows can't be compared).
4. **Replace** only if the candidate beats the naive baseline **and** is at least 1 % better
   than production. A tie keeps the current model, so the registry doesn't flip-flop on noise.
5. The candidate is saved as a new version of `aw_<metric>` with its features, training window,
   scores per horizon and training statistics (used by the Drift Agent, Phase 7).
6. Every decision, kept or replaced, with both scores, goes to the `model_promotions` feature
   group. The newest "replaced" row of a metric names its production version.

### Refit on all data before deploying (since 30 Dec 2026)

The 180 validation days are only used to **choose** the family. The chosen family is then
**refit on every labelled hour** (training, gap and validation: about 38,600 hours) and that
refit model is what goes to the Model Registry. Before this change the newest 180 days were
never learnt, so a retrain after drift could not learn the conditions that caused the drift:
the retrains of 24–26 Dec kept every model unchanged while AQI drift kept rising. The model's
metadata keeps both windows: `train_window` (what it was scored on, used by the Drift Agent's
reference) and `refit_window` (what the deployed model was fitted on).

### 80 % range around each forecast

For every metric and horizon, the training saves the 10th and 90th percentiles of the
out-of-sample errors on the newest 90 validation days (`interval` in the model metadata). The
dashboard adds them to each forecast: "likely 166–226 US AQI (80 % range)". Wind direction uses
the signed angle error (calm hours below 1 m/s skipped); rain probability has no range.

## 8. Explanations (SHAP)

After each daily training, the **deployed** model of every metric is explained: Ridge and
gradient boosting with SHAP's standard explainers, and the **LSTMs with SHAP's gradient
explainer** on the +24 h output, summed over the 72-hour input window (an input is then shown
as "temp_c (last 72 h)"). The charts (a global ranking and one forecast explained) and a
summary are saved with the models and shown on the dashboard's Insights page, so they always
match the live models. The December study's charts stay in `reports/models/shap/`.

Top drivers found:
- AQI: recent temperature, dew point and humidity (the winter inversion pattern) and the
  24 h PM2.5 average.
- Temperature: the current temperature and its lags.
- UV and rain probability: the hour of day of the target and the season; for rain also cloud cover.
