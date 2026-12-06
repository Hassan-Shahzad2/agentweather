# Issues and fixes

A running log of problems found and how they were solved. It becomes the
"Issues and fixes" section of the final report.

| Date | Area | Issue | Fix or decision |
|---|---|---|---|
| 2026-11-25 | Data: AQICN | Both the city lookup ("lahore") and the geo lookup return Golden Temple, Amritsar, India (idx 11321). The only Lahore station in the API (US Embassy, uid 11765) has had no data since 2025-02-18. | Forecast AQI from Open-Meteo Air Quality `us_aqi`, which has history and live data from one source. Use AQICN Amritsar as a regional feature and cross-check. |
| 2026-11-25 | Data: AQICN | Station reading was about 5 hours old when fetched, and its timestamps are in Indian time (+05:30). | Align every source on observation time converted to UTC. The pipeline must handle late data. |
| 2026-11-25 | Data: UV | The Open-Meteo archive API returns null for `uv_index`. | Take UV from the Open-Meteo Historical Forecast and Air Quality APIs, which have history from at least 2023-01-01. |
| 2026-11-28 | LLM: Groq | Fallback model `llama-3.1-8b-instant` returned HTTP 404 (retired by Groq). | Listed current models with the API and switched to `openai/gpt-oss-20b` in settings.yaml. The notebook lists Groq models first so retired names are caught early. |
| 2026-12-06 | Data: history | The brief asks for at least 4 years of history. The Open-Meteo Air Quality API (our AQI target) only starts on 2022-08-04 (US AQI on 2022-08-05). | Checked every source's first full day. Backfill from 2022-08-05, which gives about 4 years and 4 months for all six metrics, with no missing AQI hours since 2022-12-01. |
| 2026-12-06 | Data: network | Open-Meteo calls sometimes failed with a reset connection or HTTP 429 during bulk checks. | All clients use one helper (`src/ingestion/http.py`) with a 30 s timeout and 4 retries with exponential backoff (2, 4, 8, 16 s); errors never show keys. |
| 2026-12-06 | Data: AQICN | A test run stamped an AQICN reading that was 13.8 hours old with the fetch hour, which would misplace it by 14 hours. | The AQICN client keeps the station's observation time (converted to UTC) and fusion aligns on it; a unit test checks the +05:30 conversion. `aqicn_age_h` records how late it was. |
| 2026-12-06 | Code: pandas | pandas 3 stores times in microseconds, pandas 2 in nanoseconds. The hour key computed as int64 // 10^9 was wrong on pandas 3, and `merge_asof` refused to join the two precisions. | The key is computed with time arithmetic that works for any precision, and the as-of join converts both sides to nanoseconds. The tests run on both pandas versions. |
| 2026-12-06 | Code: raw storage | Turning long raw rows back into tables with `pivot_table(dropna=False)` created fake rows for every combination of observation and fetch time. | Rebuilt with group-by on observation time; a test checks that the round trip returns the same rows. |
| 2026-12-06 | Hopsworks | First real write from Windows failed: `Cannot use time_travel_format='DELTA': delta library is not installed`. hopsworks 5.2.3 only installs its Delta library on Linux and Apple-chip Macs. | Feature groups are created with `time_travel_format="HUDI"`, written by a Hopsworks job, so Windows and GitHub Actions behave the same. The failed attempts created nothing. |
