# Issues and fixes

A running log of problems found and how they were solved. It becomes the
"Issues and fixes" section of the final report.

| Date | Area | Issue | Fix or decision |
|---|---|---|---|
| 2026-11-25 | Data: AQICN | Both the city lookup ("lahore") and the geo lookup return Golden Temple, Amritsar, India (idx 11321). The only Lahore station in the API (US Embassy, uid 11765) has had no data since 2025-02-18. | Forecast AQI from Open-Meteo Air Quality `us_aqi`, which has history and live data from one source. Use AQICN Amritsar as a regional feature and cross-check. |
| 2026-11-25 | Data: AQICN | Station reading was about 5 hours old when fetched, and its timestamps are in Indian time (+05:30). | Align every source on observation time converted to UTC. The pipeline must handle late data. |
| 2026-11-25 | Data: UV | The Open-Meteo archive API returns null for `uv_index`. | Take UV from the Open-Meteo Historical Forecast and Air Quality APIs, which have history from at least 2023-01-01. |