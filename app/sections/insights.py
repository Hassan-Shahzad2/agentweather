import json
from pathlib import Path

import pandas as pd
import streamlit as st

import common as C
from src.dashboard import views as V
from src.utils import snapshot as SN

ROOT = Path(__file__).resolve().parents[2]
EDA, MODELS = ROOT / "reports" / "eda", ROOT / "reports" / "models"

C.sidebar()
data = C.get()
C.header("Insights", "The models in production right now and why they forecast what they do (updated by the daily "
                     "training), what 4 years of Lahore data show, and the original model comparison.")

tab_live, tab_shap, tab_eda, tab_models = st.tabs(
    ["Live models", "Why the model says so (SHAP)", "Data (EDA)", "Model comparison (Dec 2026 study)"])

models = data.get("_meta", {}).get("models") or {}

with tab_live:
    table = V.live_models(models)
    if table.empty:
        C.empty("The live model details appear after the next daily training run.")
    else:
        st.dataframe(table, hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.3f")
                                    for c in ("RMSE", "MAE", "R²", "Naive RMSE")}
                     | {"Better than naive (%)": st.column_config.NumberColumn(format="%.1f")})
        st.caption("Scores at +24 h on the newest 180 days, which the model had NOT seen when it was scored "
                   "(out of sample). After scoring, the chosen model is refitted on all data, including those "
                   "180 days, and that refitted model is the one in production. Rain probability is scored "
                   "with the Brier score and wind direction with the mean angle error in degrees, both in the "
                   "RMSE column. Lower RMSE and MAE are better; R² closer to 1 is better.")

with tab_shap:
    targets = V.shap_targets(models)
    if not targets:
        C.empty("Explanations appear after the next daily training run.")
    else:
        pick = st.selectbox("Model", list(targets), format_func=lambda t: targets[t])
        g, loc = st.columns(2)
        g.image(SN.url(f"shap_{pick}_global.png"), width="stretch")
        g.caption("Which inputs matter most overall (mean |SHAP value| over recent hours). For an LSTM, each "
                  "input series is summed over the 72 hours the network reads.")
        loc.image(SN.url(f"shap_{pick}_local.png"), width="stretch")
        loc.caption("Why the model made one recent forecast: blue pushes it up, orange pushes it down.")

FIGS = {
    "Air quality over 4 years": ("aqi_us.png", "Smog peaks every November–January; the monsoon cleans the air."),
    "Sources compared": ("aqi_sources.png", "OpenWeather reads much higher than Open-Meteo, so sources are never "
                                            "averaged."),
    "Temperature": ("temp_c.png", "Strong yearly and daily cycle."),
    "Rain": ("rain.png", "Rain falls in about 7% of hours, mostly July–August."),
    "Wind rose": ("wind_rose.png", "Where the wind comes from."),
    "Correlations": ("correlation_heatmap.png", "How the metrics move together."),
}
with tab_eda:
    pick = st.selectbox("Chart", list(FIGS))
    name, text = FIGS[pick]
    if (EDA / "figures" / name).exists():
        st.image(str(EDA / "figures" / name), width="stretch")
    st.caption(text)
    st.markdown("Full write-up: `docs/eda_summary.md` in the repository.")

with tab_models:
    st.caption("The first full comparison of every model family on a fixed split (training Aug 2022 – Aug 2025, "
               "validation Sep 2025 – Feb 2026, test from Mar 2026). It chose the starting models; since then "
               "the daily training picks and refits the production models (see Live models).")
    results = MODELS / "results_h24.csv"
    if results.exists():
        r = pd.read_csv(results)
        split = st.radio("Period", ["validation", "test"], horizontal=True)
        st.dataframe(V.family_comparison(r, split), hide_index=True, width="stretch")
        st.caption("Each cell: RMSE / MAE / R² at +24 h (rain: Brier score; wind direction: mean angle error in "
                   "degrees). Naive = \"same as 24 hours ago\", the baseline the brief asks for.")
    for name, text in (("skill_vs_naive.png", "How much better than naive each family is."),
                       ("error_by_horizon.png", "How the error grows from +1 h to +24 h ahead.")):
        if (MODELS / name).exists():
            st.image(str(MODELS / name), width="stretch")
            st.caption(text)
    summary = MODELS / "summary.json"
    if summary.exists():
        split = json.loads(summary.read_text()).get("split", {})
        if split:
            st.caption("Data split: " + ", ".join(f"{k} {v[0][:10]} → {v[1][:10]}" for k, v in split.items()))
