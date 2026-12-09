# Model choices (decisions made before training)

Decisions that shape Phase 5, written down early so the report can explain them.

## 1. What "24-hour forecast" means

Two readings of the brief:

| Option | What is predicted at hour t | Models | Status |
|---|---|---|---|
| A. Rolling 24 h ahead | the value at t + 24 h | one per metric | **built (Phase 3 targets)** |
| B. Every hour of the next 24 | the values at t + 1 ... t + 24 | one per metric and horizon, or one multi-output model | possible extension |

We start with **A**. It is the usual meaning of "24 hours ahead", needs 6 models instead of
144, and the hourly pipeline produces a new forecast every hour, so after one day the
dashboard has a full 24-hour line anyway (each point made exactly 24 h earlier).

Option B reuses the same code: `make_targets` only needs a horizon parameter (1 ... 24).
**Open question for the mentor:** does the brief expect one value 24 h ahead (A) or a value
for each of the next 24 hours (B)? The answer decides what the dashboard shows first.

## 2. Labels

- Labels come from `weather_targets` through the Feature View `weather_training`.
- Rows whose target hour was imputed (`target_any_imputed = 1`) are excluded from evaluation
  and down-weighted or excluded in training, so models are not scored on filled-in values.
- Wind direction is learned as sine and cosine and turned back into degrees; rain is a separate
  yes/no target (`rain_occurred`, at least 0.1 mm) next to the amount.

## 3. Splits

Time-ordered only (no shuffling): train on the oldest hours, validate on the next block,
test on the newest block. Random splits would leak the future into training, because
neighbouring hours are almost identical.
