import streamlit as st

import common as C
from src.dashboard import views as V

C.sidebar()
data = C.get()
C.header("Alerts", "The Alert Agent checks the 24 h forecast against fixed thresholds (EPA, WHO, PMD, NOAA) "
                   "every hour and writes advice for each audience.")

alerts = V.active_alerts(data["alerts"])
if data["alerts"].empty:
    C.empty("The Alert Agent has not run yet.")
    st.stop()

st.subheader("Right now")
if alerts.empty:
    st.success("No hazard expected in the next 24 hours.")
else:
    tabs = st.tabs([V.AUDIENCE_LABELS.get(a, a) for a in V.AUDIENCE_LABELS])
    for tab, audience in zip(tabs, V.AUDIENCE_LABELS):
        with tab:
            for _, a in alerts[alerts["audience"] == audience].iterrows():
                box = st.error if a["level"] in ("severe", "warning") else st.warning
                new = " · 🆕 new" if int(a["is_new"]) == 1 else ""
                box(f"**{a['level'].upper()}: {a['hazard']}**{new}\n\n{a['message'].split('. ', 1)[-1]}")
                st.caption(f"Forecast {a['value']:.1f} vs threshold {a['threshold']:.1f}, peak around "
                           f"{a['peak_time']:%a %H:%M} · advice by {a['llm_model'] or a['source']}")

st.subheader("History (last 14 days)")
hist = V.alert_history(data["alerts"])
if hist.empty:
    st.caption("No alert raised in this period.")
else:
    st.dataframe(hist, hide_index=True, width="stretch",
                 column_config={"time": st.column_config.DatetimeColumn(format="ddd D MMM, HH:mm"),
                                "peak_time": st.column_config.DatetimeColumn(format="ddd D MMM, HH:mm"),
                                "is_new": st.column_config.CheckboxColumn("new")})
