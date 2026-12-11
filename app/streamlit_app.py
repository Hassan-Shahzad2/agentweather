"""AgentWeather dashboard (Streamlit). Start it with:  streamlit run app/streamlit_app.py"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:                    # so `src` imports work on Streamlit Cloud too
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="AgentWeather · Lahore", page_icon="🌤️", layout="wide")

pages = [
    st.Page("sections/forecast.py", title="Forecast", icon="🌤️", default=True),
    st.Page("sections/report.py", title="Weather report", icon="📰"),
    st.Page("sections/alerts.py", title="Alerts", icon="⚠️"),
    st.Page("sections/agents.py", title="Agent activity", icon="🤖"),
    st.Page("sections/monitoring.py", title="Monitoring", icon="📈"),
    st.Page("sections/insights.py", title="Insights", icon="🔍"),
]
st.navigation(pages).run()
