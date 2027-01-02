# Agent layer

The four agents of the brief (§6) are nodes of **one LangGraph graph** with **one shared state**
(`src/agents/graph.py`). One command runs it: `python -m pipelines.run_agents`.

```
forecast ──> alert ──> drift ──> weather_report ──> end      (every run)
```

| Agent | When | What it does | Code |
|---|---|---|---|
| Forecast | every hour, after the feature pipeline | newest features + current production model of each metric (Model Registry) → forecast for every hour of the next 24 → Forecast Ledger | `src/agents/forecast.py` |
| Alert | after Forecast | fixed rules (`config/alert_rules.yaml`) check all six metrics; each hazard gets messages for the general public, sensitive groups and outdoor workers | `src/agents/alerts.py` |
| Drift | after Alert | data drift and model drift for every metric; alerts the team and starts training past a threshold | `src/agents/drift_agent.py`, `src/monitoring/` ([drift.md](drift.md)) |
| Weather Report | every run (the daily and new-alert runs are marked as editions) | a news forecast of the day ahead: a specific headline, how the morning, afternoon and evening will feel, the air, and what to do | `src/agents/report.py` |

The report used to be written only daily and after a new alert, so the dashboard's report fell
behind the numbers on the forecast page, and it read like a list of statistics under a generic
headline. Since 2 Jan 2027 it is rewritten on every run and structured as a news story: the
LLM must return a headline (at most 14 words, generic ones such as "Weather update" are
rejected), a lede, "The day ahead", "The air" and "What to do". The template fallback follows
the same structure, so the report reads the same when both LLMs fail.

## Shared state and the Forecast Ledger

The state (run id, run type, forecasts, active alerts, new-alert flag, report, drift results,
errors, LLM call counts) is saved in the `agent_state` feature group at the end of every run
and loaded at the start of the next one. GitHub Actions runners are wiped after each run, so
an in-memory LangGraph checkpointer would not survive.

The previous state answers two questions:
- **Is an alert new?** A rule that was not active in the previous run (raised or upgraded).
- **Is a daily report due?** The run is "daily" when the last report is older than 20 hours.
  This works even when GitHub delays or skips scheduled runs, unlike a fixed hour.

## Logs in the Feature Store

| Feature group | One row per | Brief |
|---|---|---|
| `forecasts` | metric × issue hour × horizon (time, metric, forecast, model version) | Forecast Ledger |
| `agent_state` | graph run | shared state, saved between runs |
| `alerts` | alert decision: rule × audience, or one "no alert" row | every agent decision |
| `reports` | weather report (text, model used, fallback flag, trigger) | |
| `agent_call_log` | LLM call attempt: prompt, response, latency, status, error | agent call log |
| failed calls | `agent_call_log` rows with status `error`, `timeout`, `invalid` or `fallback` | failure log |
| `drift_log` | drift check: metric, type, score, threshold, action | drift log |

Every forecast is kept, not only the newest one per target hour. The dashboard shows the
newest forecast per hour; the Drift Agent scores the +24 h forecasts once they can be checked.
Every row carries the `run_id`, so a run can be traced end to end.

## Alert rules

Rules alone decide whether an alert exists. Thresholds and their sources are in
`config/alert_rules.yaml`:

| Metric | Rules (next 24 hours) | Source |
|---|---|---|
| AQI | 101 sensitive groups, 151 unhealthy, 201 very unhealthy, 301 hazardous | US EPA AQI |
| UV index | 8 very high, 11 extreme | WHO UV index guide |
| Temperature | 40 °C heatwave, 45 °C severe; 5 °C cold wave, 2 °C frost risk | Pakistan Meteorological Department |
| Humidity | heat index 39.4 °C danger, 51.7 °C extreme danger; humidity 15 % and below | NOAA heat index, NWS |
| Precipitation | 7.6 mm in one hour, 50 mm in 24 h, rain probability 70 % | AMS glossary, PMD |
| Wind | 10.8 m/s strong wind, 17.2 m/s gale | WMO Beaufort scale |

For each hazard only the highest triggered level is kept (AQI 250 gives "very unhealthy",
not three alerts).

**The LLM cannot change a number.** Each message starts with a sentence written by code
(level, hazard, peak value, time, threshold). The LLM only writes the advice, and advice
containing any digit is rejected.

## LLM fallbacks

`src/agents/llm.py` wraps every call:
1. OpenAI `gpt-4o-mini`: 30 s timeout, 3 attempts with backoff (2 s, 4 s).
2. Groq `openai/gpt-oss-20b`, the same way.
3. A deterministic template that fills in the numbers.

The answer must be valid JSON with every expected field, otherwise it counts as a failed call
(`invalid`) and the next attempt runs. **The pipeline never stops because of the LLM.** Keys are
read from the environment and never written to prompts or logs.

## Tests and how to check it

- `python -m pipelines.run_agents --local`: offline run (EDA cache, local registry, ledger
  as CSV in `data/agents/`). Without keys, it also tests the template fallback.
- `python -m pipelines.run_agents --local --force-hazard`: a hazardous forecast (AQI 320,
  46 °C, gale). Alerts for all three audiences and a weather report are written.
- `tests/test_agents.py`: fallback chain, a wrong key ending in the template, rule levels,
  advice with numbers rejected, new vs repeated alerts, and the whole graph twice (the second
  run reads the saved state).
