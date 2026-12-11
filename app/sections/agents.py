import streamlit as st

import common as C
from src.dashboard import views as V

C.sidebar()
data = C.get()
C.header("Agent activity", "Every run of the LangGraph workflow (Forecast → Alert → Drift → Weather Report) "
                           "and every call to a language model.")

runs = V.run_timeline(data["agent_state"])
if runs.empty:
    C.empty("No agent run yet.")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Runs (14 days)", len(runs))
c2.metric("OK", int((runs["status"] == "ok").sum()))
c3.metric("Degraded", int((runs["status"] == "degraded").sum()),
          help="Finished, but something used a fallback (for example the template instead of an AI model).")
c4.metric("Failed", int((runs["status"] == "failed").sum()))

st.subheader("Runs")
st.dataframe(runs, hide_index=True, width="stretch",
             column_config={"time": st.column_config.DatetimeColumn(format="ddd D MMM, HH:mm"),
                            "new_alert": st.column_config.CheckboxColumn("new alert"),
                            "report_written": st.column_config.CheckboxColumn("report")})

st.subheader("Language model calls (last 7 days)")
st.caption("Order tried: OpenAI gpt-4o-mini → Groq → a fixed template, so a report is always written.")
summary = V.llm_summary(data["agent_call_log"])
if summary.empty:
    st.caption("No calls logged.")
else:
    st.dataframe(summary, hide_index=True, width="stretch",
                 column_config={"median_latency_ms": st.column_config.NumberColumn("median latency (ms)",
                                                                                   format="%.0f")})

st.subheader("Failure log")
failed = V.failed_calls(data["agent_call_log"])
if failed.empty:
    st.success("No failed call in the last 7 days.")
else:
    st.dataframe(failed, hide_index=True, width="stretch",
                 column_config={"time": st.column_config.DatetimeColumn(format="ddd D MMM, HH:mm")})
