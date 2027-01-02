import streamlit as st

import common as C
from src.dashboard import views as V

C.sidebar()
data = C.get()
C.header("Weather report", "Rewritten by the Weather Report Agent after every hourly forecast, so it always matches the numbers on the Forecast page.")

reports = data["reports"]
if reports.empty:
    C.empty("No report yet. The first one is written by the daily agent run.")
    st.stop()

reports = reports.sort_values("run_ts", ascending=False).reset_index(drop=True)
times = V.local_time(reports["run_ts"])
labels = [f"{t:%a %d %b %H:%M} · {h}" for t, h in zip(times, reports["headline"])]
pick = st.selectbox("Report", range(len(reports)), format_func=lambda i: labels[i])
r = reports.iloc[pick]
with st.container(border=True):
    st.markdown(r["report_text"])
writer = "template (no AI model answered)" if int(r["used_fallback"]) == 1 else r["llm_model"]
st.caption(f"Written by: {writer} · trigger: {r['trigger']} · run {r['run_id']}")
