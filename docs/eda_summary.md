# EDA summary (Phase 4)

All numbers are from the **training hours only**: 5 Aug 2022 – 31 Aug 2025, 26,952 hours
(split fixed before the EDA in `config/settings.yaml`; validation Sep 2025 – Feb 2026,
test from Mar 2026). Times in profiles are Lahore local time (UTC+5).

Reproduce: `python -m pipelines.eda --source hopsworks` (or `--source cache` after one
Hopsworks run). Figures: `reports/eda/figures/`, tables: `reports/eda/tables/`, all numbers:
`reports/eda/summary.json`. Notebook: `notebooks/01_eda.ipynb`.

Each metric has: `<metric>.png` (time series with imputed hours in red, daily and seasonal
profile, hour × month, histogram and box plot), `<metric>_acf.png` (ACF and PACF to 72 h),
`<metric>_target_corr.png` (features most related to the value 24 h later).

## Summary table

| Metric | Mean | Median | Std | Min | Max | Imputed | Corr. now → +24 h | Corr. same hour yesterday → +24 h | ADF (p) |
|---|---|---|---|---|---|---|---|---|---|
| US AQI | 153 | 153 | 47 | 12 | 500 | 0.03 % (9 h) | 0.81 | 0.65 | < 0.001 |
| Temperature (°C) | 23.7 | 25.2 | 8.6 | 1.1 | 46.5 | 0 % | 0.97 | 0.96 | 0.06 |
| Precipitation (mm/h) | 0.09 | 0 | 0.70 | 0 | 19.9 | 0 % | 0.07 | 0.05 | < 0.001 |
| Humidity (%) | 65.6 | 69 | 22.4 | 5 | 100 | 0 % | 0.90 | 0.85 | < 0.001 |
| UV index | 1.68 | 0.05 | 2.42 | 0 | 8.55 | 0 % | 0.95 | 0.95 | < 0.001 |
| Wind speed (m/s) | 2.03 | 1.9 | 1.11 | 0 | 10.3 | 0 % | 0.31 | 0.17 | < 0.001 |

"Corr. now → +24 h" is the Pearson correlation of the value at issue time t with the target
(the value at t + 24 h). It is what a persistence forecast already achieves: the bar every
model has to beat.

## US AQI

Findings
1. **Strong winter smog season.** The monthly mean is 216 in January and above 185 from
   November to January, against 116 in April. Validation and test both include a winter.
2. **Daily cycle with an evening peak.** It is flat at about 149 from midnight to 13:00, then
   rises to 170 at 18:00 (evening traffic and a shallow night-time boundary layer).
3. **Persistence is strong but fades.** ACF is 0.99 at 1 h, 0.81 at 24 h and 0.57 at 72 h.
   PACF is −0.55 at lag 2 and −0.25 at lag 24. The best single predictors of AQI 24 h later
   are the current AQI (0.81), its 3 h mean (0.80) and the 24 h mean of PM2.5 (0.77).
4. **PM2.5 sets the AQI in 99.4 % of hours.** It is 100 % in winter and autumn, but only
   96.7 % in summer, when PM10 dust sometimes takes over.
5. **Outliers are real events, with one exception.** 61 hours (0.2 %) lie more than 3 × IQR
   from the quartiles, all inside 0–500. They are the November 2024 smog peak (436) and the
   22–23 May 2025 dust storm (500). The exception is a **source error**: CAMS PM2.5 drops to
   about 0.7 µg/m³ for 60 hours on 13–15 Dec 2022, so the AQI falls to 12. That is impossible
   in a Lahore December, and the 24 h AQI stays wrong until 16 Dec 23:00.
6. **The sources disagree.** OpenWeather PM converted to US AQI is **75 points higher on
   average** than Open-Meteo (r = 0.63, 36,634 shared hours). It sits at the 500 ceiling in
   49 % of winter hours, against 5 % of other hours. AQICN (Amritsar, about 50 km away) has
   only 8 hours that overlap, which is too few to compare yet.

Decisions for Phase 5
- The baselines to beat are persistence (AQI now) and same hour yesterday. The report shows
  both.
- The 13–16 Dec 2022 hours are excluded from AQI training and evaluation (`data_quality` in
  `config/settings.yaml`).
- Key features: current AQI, short rolling means, PM2.5 24 h mean, hour and month encodings.
- The OpenWeather and AQICN values stay **features only**, never the target. They are never
  averaged with Open-Meteo, because of the bias and the 500 ceiling.
- SARIMAX: d = 0 (stationary) with a seasonal period of 24.
- Errors are reported per season, since winter carries most of the error.

## Temperature

Findings
1. **Clear daily and yearly cycles.** The low is at 05:00 and the peak at 14:00; the monthly
   mean is 10.6 °C in January and 32.8 °C in June.
2. **Same hour yesterday is almost as good as now.** The 24 h autocorrelation is 0.97 and
   persistence correlates 0.96 with the target, so the baselines are hard to beat.
3. **Not stationary at the 5 % level** (ADF p = 0.06). The level drifts with the season.
4. There are no outliers. The extremes are a 46.5 °C heat wave (11 Jun 2025) and 1.1 °C
   winter nights, both plausible.

Decisions
- Baseline: same hour yesterday (seasonal naive). A model is only useful if it beats it.
- Day-of-year and month encodings capture the drift. SARIMAX gets a seasonal difference
  (D = 1, s = 24) or day-of-year regressors instead of d = 1.
- Features: lag 24, 3 h mean, dew point, cloud cover and pressure (pressure correlates
  −0.82 with temperature).

## Precipitation and rain probability

Findings
1. **Rare and seasonal.** Only 7.2 % of hours have rain (≥ 0.1 mm), an imbalance of 12.8 to 1.
   92.8 % of hours are exactly 0 mm. July and August have rain in 21–22 % of hours; December
   only 1 %.
2. **Heavy tail.** It rains 1.25 mm/h on average when it rains, with a maximum of 19.9 mm/h
   (monsoon bursts, all physically possible).
3. **Almost no persistence.** The 1 h ACF is 0.38, and the 24 h ACF only 0.07. Rain now
   correlates 0.07 with rain in 24 h, and the best features (3–6 h rain sums, 24 h mean dew
   point) only reach about 0.25.

Decisions
- Two targets: a **classifier for rain_occurred** (class weights for the 13:1 imbalance) and
  a **regressor for the amount**.
- The classifier is scored with PR-AUC, Brier score and recall on rainy hours, not accuracy:
  "never rains" is already 93 % accurate.
- The amount is scored with overall MAE and MAE on rainy hours only.
- Humidity and dew point features matter more than past rain. Monsoon month encoding is
  needed.
- Realistic expectation: rain 24 h ahead from local history alone has limited skill. The
  report says so honestly.

## Relative humidity

Findings
1. **Opposite of temperature.** It peaks at 06:00 and is lowest at 15:00; the monthly mean
   is 82.6 % in January and 40.3 % in May.
2. **Strongly tied to temperature.** The correlation is −0.57 overall and −0.70 to −0.88
   within each season (summer −0.70, monsoon −0.88).
3. **Strong 24 h cycle** (ACF 0.90 at 24 h, persistence 0.85 at the same hour) and stationary
   (ADF p < 0.001).
4. The range is 5–100 %, with no physical errors. Readings of 100 % are fog and rain hours.

Decisions
- Features: lag 24, temperature, dew point, hour encoding.
- Predictions are clipped to 0–100 %.
- The temperature–humidity link is a reason to try one multi-output model in Phase 5, next
  to separate models.

## UV index

Findings
1. **Zero at night, as expected.** The maximum in 13,192 night hours is 0.25, and only 2.6 %
   of night hours are above 0.05. Those are dawn and dusk hours at the `is_day` boundary.
2. **Midday peak at 12:00, strongly seasonal.** The mean at 11:00–13:00 is 7.7 in summer and
   3.8 in winter.
3. **Almost fully explained by the sun's position.** The same hour yesterday correlates 0.95
   with the target and `hour_cos` −0.91. Clouds and haze cause the rest.

Decisions
- Predict 0 when the target hour is at night (known from the clock) and clip negatives.
- Features: lag 24, hour and day-of-year encodings, cloud cover, AQI (haze lowers UV).
- Score both overall MAE and daytime-only MAE, since night hours are trivially right.

## Wind speed and direction

Findings
1. **Light winds.** The mean is 2.0 m/s and 15 % of hours are calm (< 1 m/s). The fastest are
   storm gusts up to 10.3 m/s, all physically possible. April is the windiest month and
   January the calmest.
2. **Afternoon maximum** at 15:00 (daytime mixing) and minimum at 09:00.
3. **Weak predictability.** The 24 h ACF is 0.31. The current speed correlates 0.31 with the
   speed 24 h later, and the same hour yesterday only 0.17.
4. **Direction** (wind rose): mostly from the east and south-east, with a second lobe from
   the north-west. The circular mean is 49°. Raw degrees are never averaged.

Decisions
- Climatology (mean by hour and month) is added as a second baseline, because persistence is
  weak for wind.
- Direction is forecast as sine and cosine and turned back into degrees. It is scored with
  angular error, ignoring calm hours, where direction has no meaning.
- Gust and pressure features. Wind is expected to be the hardest metric after rain.

## Cross-metric (`correlation_heatmap.png`, Spearman)

- Temperature–pressure −0.82 and temperature–humidity −0.54: the main weather variables
  overlap a lot.
- AQI goes up with pressure (0.39, calm high-pressure winter air) and down with temperature
  (−0.32) and wind (−0.25). Smog builds when the air is cold, still and stable.
- Rain lowers AQI a little (−0.16) and goes with cloud cover (0.31).

## How the findings shape Phase 5

| Finding | Decision |
|---|---|
| Strong 24 h cycle for temperature, humidity, UV and AQI | Hour encodings, lag 24 features, SARIMAX seasonal period 24 |
| Seasonal drift (temperature not stationary) | Month and day-of-year encodings; time-ordered split with a winter in validation and test |
| Persistence already strong | Persistence, same-hour-yesterday and climatology baselines in every comparison |
| Rain in 7 % of hours | Separate classifier with class weights; PR-AUC and Brier scores |
| Data glitch 13–16 Dec 2022 | Excluded from AQI training and evaluation |
| OpenWeather AQI +75 points and capped at 500 | Secondary sources are features only, never averaged into the target |
| Imputed share 0–0.03 % | Imputed target hours are dropped from evaluation (few enough to cost nothing) |
| Wind direction is circular | Sine and cosine targets, angular error, skip calm hours |
