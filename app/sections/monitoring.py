import streamlit as st

import charts
import common as C
from src.dashboard import views as V

C.sidebar()
data = C.get()
C.header("Monitoring", "The Drift Agent checks every hour whether today's weather looks unlike the training "
                       "data (data drift) and whether the forecasts got worse (model drift).")

latest = V.drift_latest(data["drift_log"])
if latest.empty:
    C.empty("No drift check yet.")
    st.stop()

events = V.drift_events(data["drift_log"])
checked = V.local_time(int(latest["run_ts"].max()))
if (latest["drifted"] == 1).any():
    st.error(f"Drift detected in the latest check ({checked:%a %d %b %H:%M}). Retraining is started automatically "
             "(at most once a day).")
else:
    st.success(f"No drift in the latest check ({checked:%a %d %b %H:%M}).")

left, right = st.columns(2)
for col, kind, title, text in (
    (left, "data", "Data drift",
     "Typical difference between the last 7 days and the same season in the training years, in standard "
     "deviations (threshold 2.5)."),
    (right, "model", "Model drift",
     "Error of the +24 h forecasts over the last 7 days ÷ the error on the validation months (threshold 1.5). "
     "Needs at least 72 checked forecasts."),
):
    with col:
        st.subheader(title)
        st.caption(text)
        d = latest[(latest["drift_type"] == kind) & latest["score"].notna()]
        if d.empty:
            st.info("Not enough data yet: the check starts once enough forecasts have been compared with "
                    "what was observed.")
        else:
            st.altair_chart(charts.scores_vs_threshold(d), width="stretch")

st.subheader("Forecast error (+24 h)")
errors = V.forecast_errors(data["forecasts"], data["observed"])
if errors.empty:
    st.caption("Forecasts are checked once their target hour has been observed (after 24 h).")
else:
    from src.agents.forecast import UNITS
    labels = dict(zip(errors["metric"], errors["label"]))
    metric = st.selectbox("Metric", list(labels), format_func=labels.get)
    e = errors[errors["metric"] == metric]
    st.metric("Mean absolute error", C.fmt(e["error"].mean(), UNITS[metric]), help=f"{len(e)} checked forecasts")
    st.altair_chart(charts.error_over_time(e, UNITS[metric]), width="stretch")

st.subheader("Drift events")
if events.empty:
    st.caption("No drift in the last 30 days.")
else:
    st.dataframe(events, hide_index=True, width="stretch",
                 column_config={"time": st.column_config.DatetimeColumn(format="ddd D MMM, HH:mm")})
