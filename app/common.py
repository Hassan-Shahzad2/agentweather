"""Shared helpers for all dashboard pages: cached data and small display helpers."""

import pandas as pd
import streamlit as st

from src.dashboard import data as D

REFRESH_S = 600          # the hourly pipeline writes new rows; re-read at most every 10 minutes


@st.cache_data(ttl=REFRESH_S, show_spinner="Reading the Feature Store…")
def load() -> dict:
    return D.load_all()


def get() -> dict:
    try:
        data = load()
        meta = data.get("_meta", {})
        source_line(meta)
        if meta.get("source") == "snapshot":
            when = pd.Timestamp(meta.get("snapshot_ts", 0), unit="s", tz="UTC").tz_convert("Asia/Karachi")
            st.warning(f"The Feature Store cannot be reached right now, so this page shows the saved copy "
                       f"from {when:%a %d %b, %H:%M} (Lahore time). History is limited until it is back.")
        return data
    except Exception as e:  # noqa: BLE001 - show the reason, never a stack trace with secrets
        st.error(f"Could not read the Feature Store ({type(e).__name__}). Try again in a few minutes.")
        st.caption(str(e)[:300])
        st.stop()


SOURCE_NAMES = {"hopsworks": "Hopsworks Feature Store", "snapshot": "backup copy on GitHub (Hopsworks unreachable)",
                "local": "local test files"}


def source_line(meta: dict) -> None:
    """'Last updated … · Data source: …' at the top of every page."""
    ts = meta.get("last_updated")
    when = (pd.Timestamp(ts, unit="s", tz="UTC").tz_convert("Asia/Karachi").strftime("%a %d %b, %H:%M")
            if ts else "unknown")
    st.caption(f"Last updated {when} (Lahore time) · Data source: "
               f"{SOURCE_NAMES.get(meta.get('source'), meta.get('source', '?'))}")


def header(title: str, caption: str) -> None:
    st.title(title)
    st.caption(caption)


def sidebar() -> None:
    with st.sidebar:
        st.markdown("**AgentWeather** · Lahore, Pakistan")
        st.caption("Forecasts, alerts and reports written by four AI agents every hour.")
        if st.button("Refresh data"):
            load.clear()
            st.rerun()
        if D.source() == "local":
            st.info("Local test data (not the Feature Store).")


def empty(msg: str) -> None:
    st.info(msg)


def fmt_range(lo, hi, unit: str) -> str:
    """'180–230 US AQI' (the unit once)."""
    a, b = fmt(lo, unit), fmt(hi, unit)
    suffix = f" {unit}"
    if unit not in ("probability", "degrees") and a.endswith(suffix) and b.endswith(suffix):
        return f"{a[:-len(suffix)]}–{b}"
    return f"{a} – {b}"


def fmt(value, unit: str) -> str:
    if value is None or pd.isna(value):
        return "–"
    if unit == "probability":
        return f"{value * 100:.0f}%"
    if unit == "degrees":
        from src.dashboard.views import wind_dir_name
        return f"{value:.0f}° {wind_dir_name(value)}"
    digits = 0 if unit in ("US AQI", "%") else 1
    return f"{value:.{digits}f} {unit}"
