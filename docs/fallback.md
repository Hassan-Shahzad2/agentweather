# Running without Hopsworks (fallback)

Hopsworks holds the features, the models and the agent logs. If it is frozen (free-tier limit),
down, or its storage fails, the forecasts, the agents and the dashboard must keep working. This
page explains the backup, why it lives where it does, and how the system switches over and back.

## What is saved, and when

Everything inference and training need is copied to one GitHub release of this repository, tag
[`fallback-snapshot`](https://github.com/Hassan-Shahzad2/agentweather/releases/tag/fallback-snapshot).
Code: `src/utils/snapshot.py`.

| File | Updated by | Contents |
|---|---|---|
| `models.zip`, `model_meta.json` | daily training | every production model with its scores and 80 % range |
| `dataset.parquet` | daily training | the full training table: every hour since Aug 2022, features and targets |
| `recent_features.parquet` | every agent run (and the feature run on the backup) | the last 40 days of hourly features |
| `latest.json` | every agent run | the newest forecast, alerts, report, run state, LLM calls and drift checks |
| `status.json` | feature run, when the source changes | active source (`hopsworks` or `backup`), outage start and end |
| `pending_ledger.json` | agent runs on the backup | agent rows not yet written to the Feature Store |

## Why a GitHub release

| Option | Cost | New account or key | Works from GitHub Actions and Streamlit | Verdict |
|---|---|---|---|---|
| **GitHub release assets** | free (2 GB a file) | none: `GITHUB_TOKEN` writes, anyone can read | yes, plain HTTPS | **chosen** |
| Commit the files to the repo | free | none | yes | rejected: a binary commit every hour would bloat the history and spam it |
| Actions artifacts / cache | free | none | not from Streamlit Cloud; artifacts expire | rejected |
| Hugging Face Hub dataset | free | new account and token | yes | possible, but one more service and secret to manage |
| S3 / Google Cloud Storage / Cloudflare R2 | free tier, card needed | new account, keys | yes | rejected: card and keys for a student project |

The data is not secret (public weather and air data, and public models), so a public release
is fine. Uploads use the workflow's own `GITHUB_TOKEN` (`contents: write`); no new secret exists.

## How it switches over

1. **Feature run** (`pipelines/feature_pipeline.py`): if writing to Hopsworks fails after the
   retries, it computes the same features without the Feature Store (24 h plus the 48 h warm-up
   is enough for every lag and rolling window), merges them into `recent_features.parquet` and
   sets `status.json` to `backup` with the outage start time. The run stays green with a warning.
2. **Agents** (`pipelines/run_agents.py`): if Hopsworks can't be read, they load the models and
   features from the snapshot and run as usual. Their rows go into `latest.json` (for the
   dashboard) and are added to `pending_ledger.json`.
3. **Training** (`pipelines/train.py`): if the Feature Store can't be read, it trains on
   `dataset.parquet` plus the newer hours in `recent_features.parquet`, with the same split and
   the same "replace only if better" rule. The new models go to `models.zip`.
4. **Dashboard** (`src/dashboard/data.py`): it reads the snapshot when Hopsworks can't be read,
   or when `status.json` says the pipeline is on the backup (the copy is then newer than the
   Feature Store). Every page shows **when the data was last updated** and **the active source**.

## How it switches back

- The first feature run that writes to Hopsworks again recomputes **every hour since the outage
  started** (raw values, features and targets) and writes them, then sets `status.json` back to
  `hopsworks` and records the outage start and end. If the catch-up fails, the outage stays
  recorded and the next run tries again.
- The next agent run writes the rows waiting in `pending_ledger.json` to the Feature Store and
  empties it.
- The backup is never switched off: it keeps being updated every hour, ready for the next outage.

## Effect on evaluation

- The test months (Aug–Nov 2026) and every model score were computed before any outage, so an
  outage doesn't change them.
- Missing weather hours are backfilled from the sources (Open-Meteo keeps its history), so the
  training table has no hole.
- Forecasts are only ever made in real time, from the data available at that hour. None is
  created afterwards for a past hour. If one ever were (for example to score the outage
  period), it would be labelled a **backtest** and kept apart from the live forecasts.

## Outages so far

| When (UTC) | What happened | Effect |
|---|---|---|
| 13 Dec 2026 | Free compute budget at 80 % because every write started a paid job | fixed by moving to append-only Delta tables (0 paid jobs since 14 Dec) |
| 31 Dec 2026, 00:08–02:47 | Hopsworks storage errors (`HdfsObjectStore error`) on writes | 3 hourly runs failed, the retries got the others through; this backup was added the same day |
