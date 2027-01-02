import pandas as pd
import streamlit as st

import charts
import common as C
import live_panel
from src.dashboard import views as V

C.sidebar()
data = C.get()
C.header("Lahore: the next 24 hours", "Forecasts from the production models, updated every hour by the Forecast Agent.")

latest = V.with_ranges(V.latest_forecast(data["forecasts"]), data.get("_meta", {}).get("models"))
observed = data["observed"]
if latest.empty:
    C.empty("No forecast yet. The Forecast Agent writes one after the next hourly pipeline run.")
    st.stop()

issued = V.local_time(int(latest["issue_ts"].iloc[0]))
st.caption(f"Issued from the data of **{issued:%a %d %b, %H:%M}** (Lahore time) · "
           f"each line shows +1 h … +24 h ahead.")

live_panel.panel(data.get("_meta", {}).get("models") or {})

report = V.latest_report(data["reports"])
if report:
    st.subheader(report["headline"])

alerts = V.active_alerts(data["alerts"])
public = alerts[alerts["audience"] == "general_public"] if not alerts.empty else alerts
for _, a in public.iterrows():
    box = st.error if a["level"] in ("severe", "warning") else st.warning
    box(f"**{a['level'].upper()}: {a['hazard']}**, around {a['peak_time']:%a %H:%M}. {a['message'].split('. ', 1)[-1]}")
if public.empty and not data["alerts"].empty:
    st.success("No weather or air-quality hazard expected in the next 24 hours.")

cards = V.metric_cards(latest, observed)
for row in range(0, len(cards), 4):
    cols = st.columns(4)
    for col, c in zip(cols, cards[row:row + 4]):
        with col, st.container(border=True):
            st.markdown(f"**{c['label']}**")
            st.metric("in 24 h", C.fmt(c["in_24h"], c["unit"]),
                      help=f"Model: {c['model']}. The likely range comes from the model's errors on the "
                           "newest 90 days it was tested on: the real value fell inside it 8 times out of 10.")
            if c["lower_24h"] is not None and c["metric"] == "wind_dir":
                spread = max(abs(c["upper_24h"] - c["in_24h"]), abs(c["in_24h"] - c["lower_24h"])) % 360
                st.caption(f"likely within ±{min(spread, 360 - spread):.0f}° (80 % range)")
            elif c["lower_24h"] is not None:
                st.caption(f"likely {C.fmt_range(c['lower_24h'], c['upper_24h'], c['unit'])} (80 % range)")
            st.caption(f"now {C.fmt(c['now'], c['unit'])} · next 24 h: lowest "
                       f"{C.fmt(c['low'], c['unit'])}, highest {C.fmt(c['high'], c['unit'])}")

st.subheader("Observed and forecast")
names = {c["metric"]: c["label"] for c in cards}
tabs = st.tabs(list(names.values()))
now = pd.Timestamp(issued)
for tab, (metric, label) in zip(tabs, names.items()):
    with tab:
        df = V.history_and_forecast(latest, observed, metric)
        if df.empty:
            C.empty("No data for this metric yet.")
            continue
        st.altair_chart(charts.history_forecast(df, latest.loc[latest["metric"] == metric, "unit"].iloc[0], now),
                        width="stretch")
        if "lower" in df and df["lower"].notna().any():
            st.caption("Shaded: the 80 % likely range around the forecast, from the model's recent errors.")
        if metric == "rain_occurred":
            st.caption("Chance that at least 0.1 mm of rain falls in that hour (observed: 0 = dry, 1 = rain).")
