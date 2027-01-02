# Dashboard

Live: **https://agentweather-m-hassan.streamlit.app/**

A public Streamlit website that presents the agents' work as a weather report for Lahore.
It **only reads** the Hopsworks Feature Store: it never trains, predicts or writes anything,
so it is fast and cannot break the pipelines.

Code: `app/` (pages) and `src/dashboard/` (data loading and the logic behind each page, tested
in `tests/test_dashboard.py`).

## Pages

| Page | What it shows | Read from |
|---|---|---|
| Forecast (home) | A **Run live now** button, the report headline, active alerts, one card per metric (now, in 24 h with its **80 % range**, lowest and highest of the next 24 h), and a chart per metric with the last 48 h observed and the next 24 h forecast inside a shaded 80 % band | `forecasts`, `alerts`, `reports`, `weather_features`, `model_meta.json` |
| Weather report | The news-style report, with a selector for earlier reports and who wrote it (OpenAI, Groq or the template) | `reports` |
| Alerts | Current alerts by audience (general public, sensitive groups, outdoor workers), each with the forecast value, threshold and peak time; 14-day history | `alerts` |
| Agent activity | Every LangGraph run (ok / degraded / failed), LLM calls by agent, provider and status with latency, and the failure log | `agent_state`, `agent_call_log` |
| Monitoring | Data and model drift scores against their thresholds, the +24 h forecast error over time, and drift events with the action taken | `drift_log`, `forecasts`, `weather_features` |
| Insights | **Live models** (family, version, RMSE, MAE and R² against naive), **SHAP** for every live model including the LSTMs, the EDA charts, and the December model study in its own tab | `model_meta.json`, `insights.json` and SHAP charts from the daily training; `reports/eda`, `reports/models` |

Every page starts with **"Last updated … · Data source: …"**: the time of the newest agent run
and whether the data comes from the Hopsworks Feature Store or the backup copy
([fallback.md](fallback.md)).

### Run live now

The button on the forecast page fetches the newest observations, rebuilds the features, runs
the production models and the four agents in the app, and shows the result next to the hourly
forecast. Nothing is written. Runs share a 10-minute cooldown. It needs no secret to work: with
no API keys it uses Open-Meteo only and the template report. Adding these optional Streamlit
secrets gives it the full set of sources and the LLM-written alerts and report:
`OPENWEATHER_API_KEY`, `AQICN_TOKEN`, `OPENAI_API_KEY`, `GROQ_API_KEY`.

All times are shown in Lahore time (UTC+5). Data is cached for 10 minutes; the **Refresh data**
button in the sidebar reads it again at once. Every page shows a friendly message instead of an
error when a log is still empty.

## Run it on your PC

With `HOPSWORKS_API_KEY` in `.env`:

```powershell
python -m pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

Without keys, using the CSV logs from `python -m pipelines.run_agents --local` and the EDA cache:

```powershell
$env:AW_DASHBOARD_SOURCE = "local"; streamlit run app/streamlit_app.py
```

Check every page without a browser (used on GitHub before deploying):

```powershell
python scripts/check_dashboard.py
```

## Deploy on Streamlit Community Cloud (free)

1. Sign in at share.streamlit.io with GitHub.
2. **Create app** → *Deploy a public app from GitHub* → repository `Hassan-Shahzad2/agentweather`,
   branch `main`, main file path `app/streamlit_app.py`.
3. **Advanced settings**: Python **3.11**, and under *Secrets*:
   `HOPSWORKS_API_KEY = "…"` (the key never goes into the repository).
4. Deploy. Streamlit installs `app/requirements.txt` (the main file's folder), which holds only
   what the dashboard needs, so no PyTorch or scikit-learn.

The app sleeps after a few days without visitors; opening it wakes it in about a minute.

## Design choices

- **Read-only, from the Feature Store only.** The brief asks for the dashboard to show what the
  agents logged; reading the logs (instead of re-running models) means the website always shows
  exactly what the agents decided, with the model version that made each forecast.
- **Separate requirements file.** The full project needs PyTorch (about 1 GB); the website does
  not. A small file keeps the free host fast to start.
- **Logic outside Streamlit.** All selection and joining (newest forecast, worst alert first,
  matching forecasts with observations) is in `src/dashboard/views.py`, so it is unit-tested.

## Keeping the app awake

Streamlit Community Cloud puts a free app to sleep after a stretch without visitors; the next
visitor then sees "This app has gone to sleep" and has to wait for it to start. The workflow
`keep-dashboard-awake` (`scripts/keep_dashboard_awake.py`) opens the dashboard in a headless
Chromium every 2 hours, presses "Yes, get this app back up!" if the app is asleep, and waits until
the first page has drawn. A plain HTTP ping is not enough, because the app runs over a websocket.
First run (27 Dec 2026): the app was asleep, was woken and loaded.
