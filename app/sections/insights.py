import json
from pathlib import Path

import pandas as pd
import streamlit as st

import common as C
from src.agents.forecast import LABELS

ROOT = Path(__file__).resolve().parents[2]
EDA, MODELS = ROOT / "reports" / "eda", ROOT / "reports" / "models"

C.sidebar()
C.header("Insights", "What 4 years of Lahore data show, and how the models compare. Made by the EDA and "
                     "training pipelines (they update these files).")

tab_eda, tab_models, tab_shap = st.tabs(["Data (EDA)", "Model comparison", "Why the model says so (SHAP)"])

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
    best = MODELS / "best_models.csv"
    if best.exists():
        b = pd.read_csv(best)
        b["metric"] = b["metric"].map(lambda m: LABELS.get(m, m.replace("_", " ")))
        b = b.rename(columns={"best_family": "best model", "score": "score type", "best": "best model score",
                              "naive": "naive score", "skill_vs_naive_pct": "better than naive (%)",
                              "beats_naive": "beats naive"})
        st.dataframe(b, hide_index=True, width="stretch",
                     column_config={"best model score": st.column_config.NumberColumn(format="%.3f"),
                                    "naive score": st.column_config.NumberColumn(format="%.3f"),
                                    "better than naive (%)": st.column_config.NumberColumn(format="%.1f")})
        st.caption("Scores on the validation months at +24 h (lower is better). Naive = "
                   "\"same as 24 hours ago\", the baseline the brief asks for.")
    for name, text in (("skill_vs_naive.png", "How much better than naive each metric's best model is."),
                       ("error_by_horizon.png", "How the error grows from +1 h to +24 h ahead.")):
        if (MODELS / name).exists():
            st.image(str(MODELS / name), width="stretch")
            st.caption(text)
    summary = MODELS / "summary.json"
    if summary.exists():
        split = json.loads(summary.read_text()).get("split", {})
        if split:
            st.caption("Data split: " + ", ".join(f"{k} {v[0][:10]} → {v[1][:10]}" for k, v in split.items()))

with tab_shap:
    shap_dir = MODELS / "shap"
    files = sorted(shap_dir.glob("*_shap_global.png")) if shap_dir.exists() else []
    if not files:
        st.caption("No SHAP explanations yet.")
    else:
        metrics = [f.name.replace("_shap_global.png", "") for f in files]
        m = st.selectbox("Metric", metrics, format_func=lambda x: LABELS.get(x, x.replace("_", " ")))
        g, loc = st.columns(2)
        g.image(str(shap_dir / f"{m}_shap_global.png"), width="stretch")
        g.caption("Which inputs matter most overall.")
        if (shap_dir / f"{m}_shap_local.png").exists():
            loc.image(str(shap_dir / f"{m}_shap_local.png"), width="stretch")
            loc.caption("Why the model made one recent forecast.")
