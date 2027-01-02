"""The "Run now" panel on the Forecast page: live inference with the models and agents."""

import threading
import time

import pandas as pd
import streamlit as st

import common as C
from src.dashboard import views as V

COOLDOWN_S = 600          # one live run every 10 minutes for everyone (it calls the APIs and an LLM)


@st.cache_resource
def _shared() -> dict:
    return {"lock": threading.Lock(), "result": None, "ts": 0}


def panel(models: dict) -> None:
    shared = _shared()
    with st.expander("Run the models and agents now (live)", expanded=shared["result"] is not None):
        st.caption("Fetches the newest data, runs the 8 production models and the four agents (Forecast, Alert, "
                   "Drift, Weather Report) right now, and shows the result here. It takes about a minute. "
                   "Nothing is saved: the hourly pipeline keeps the official record.")
        age = time.time() - shared["ts"]
        if st.button("Run live now", type="primary"):
            if shared["result"] is not None and age < COOLDOWN_S:
                st.info(f"A live run finished {age / 60:.0f} min ago; showing it (one run every "
                        f"{COOLDOWN_S // 60} minutes).")
            elif not shared["lock"].acquire(blocking=False):
                st.info("Someone else's live run is in progress; try again in a minute.")
            else:
                try:
                    from src.dashboard.live import run_live

                    with st.status("Running live…", expanded=True) as status:
                        shared["result"] = run_live(log=status.write)
                        shared["ts"] = time.time()
                        status.update(label=f"Done in {shared['result']['seconds']:.0f} s", state="complete")
                except Exception as e:  # noqa: BLE001 - show why, never a stack trace with secrets
                    st.error(f"The live run failed ({type(e).__name__}): {str(e)[:200]}")
                finally:
                    shared["lock"].release()
        if shared["result"] is not None:
            show(shared["result"], models)


def show(res: dict, models: dict) -> None:
    latest = V.with_ranges(V.latest_forecast(res["forecasts"]), models)
    if latest.empty:
        st.warning("The live run produced no forecast.")
        return
    when = V.local_time(res["finished_ts"])
    issued = V.local_time(int(latest["issue_ts"].iloc[0]))
    st.markdown(f"**Live run at {when:%H:%M}** (Lahore time), from the data of {issued:%a %d %b, %H:%M}"
                + ("" if res["keyed"] else " · Open-Meteo only (no OpenWeather/AQICN keys on this server)"))
    if res.get("fetch_error"):
        st.warning("New data could not be fetched just now (a free data source refused or timed out), so this "
                   "live run forecast from the newest stored hour.")
    alerts = V.active_alerts(res["alerts"])
    public = alerts[alerts["audience"] == "general_public"] if not alerts.empty else alerts
    for _, a in public.iterrows():
        st.error(f"**{a['level'].upper()}: {a['hazard']}**, around {a['peak_time']:%a %H:%M}.")
    if public.empty:
        st.success("No hazard expected in the next 24 hours.")
    cards = V.metric_cards(latest, res["observed"])
    cols = st.columns(4)
    for i, c in enumerate(cards):
        with cols[i % 4]:
            extra = ""
            if c["lower_24h"] is not None and c["metric"] != "wind_dir":
                extra = f" (likely {C.fmt_range(c['lower_24h'], c['upper_24h'], c['unit'])})"
            st.markdown(f"**{c['label']}** in 24 h: {C.fmt(c['in_24h'], c['unit'])}{extra}")
    report = V.latest_report(res["reports"])
    if report:
        with st.container(border=True):
            st.markdown(report.get("report_text", ""))
    calls = res.get("agent_call_log", pd.DataFrame())
    if not calls.empty:
        st.caption(f"Language model calls in this run: {len(calls)} "
                   f"({int((calls['status'] != 'ok').sum())} not ok, answered by the fallback chain).")
