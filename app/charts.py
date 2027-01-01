"""Altair charts used by the pages (Altair ships with Streamlit)."""

import altair as alt
import pandas as pd

COLORS = {"observed": "#2b6cb0", "forecast": "#dd6b20"}


def history_forecast(df: pd.DataFrame, unit: str, now) -> alt.Chart:
    scale = alt.Scale(domain=list(COLORS), range=list(COLORS.values()))
    y_title = "chance of rain" if unit == "probability" else unit
    y = alt.Y("value:Q", title=y_title, axis=alt.Axis(format="%") if unit == "probability" else alt.Axis())
    base = alt.Chart(df).encode(
        x=alt.X("time:T", title="Lahore time", axis=alt.Axis(format="%a %H:%M")),
        y=y,
        color=alt.Color("kind:N", scale=scale, title=None, legend=alt.Legend(orient="top")),
        strokeDash=alt.StrokeDash("kind:N", scale=alt.Scale(domain=list(COLORS), range=[[1, 0], [6, 3]]),
                                  legend=None),
        tooltip=[alt.Tooltip("time:T", title="time", format="%a %d %b %H:%M"), alt.Tooltip("kind:N"),
                 alt.Tooltip("value:Q", format=".2f")],
    )
    rule = alt.Chart(pd.DataFrame({"time": [now]})).mark_rule(color="#888", strokeDash=[2, 2]).encode(x="time:T")
    layers = [base.mark_line(strokeWidth=2.5), base.mark_point(size=18, filled=True), rule]
    if "lower" in df and df["lower"].notna().any():
        band = alt.Chart(df[df["lower"].notna()]).mark_area(opacity=0.18, color=COLORS["forecast"]).encode(
            x="time:T", y=alt.Y("lower:Q", title=y_title), y2="upper:Q",
            tooltip=[alt.Tooltip("time:T", title="time", format="%a %d %b %H:%M"),
                     alt.Tooltip("lower:Q", title="80 % range from", format=".2f"),
                     alt.Tooltip("upper:Q", title="to", format=".2f")])
        layers.insert(0, band)
    return alt.layer(*layers).properties(height=300)


def scores_vs_threshold(df: pd.DataFrame) -> alt.Chart:
    """Bars of score / threshold; 1.0 = the drift threshold."""
    bars = alt.Chart(df).mark_bar().encode(
        x=alt.X("share_of_threshold:Q", title="score ÷ threshold (1 = drift)", scale=alt.Scale(domainMin=0)),
        y=alt.Y("label:N", title=None, sort=None),
        color=alt.condition("datum.drifted == 1", alt.value("#c53030"), alt.value("#2b6cb0")),
        tooltip=["label", "drift_type", alt.Tooltip("score:Q", format=".2f"), "threshold", "n"],
    )
    line = alt.Chart(pd.DataFrame({"x": [1.0]})).mark_rule(color="#c53030", strokeDash=[4, 3]).encode(x="x:Q")
    return (bars + line).properties(height=34 * max(len(df), 1))


def error_over_time(df: pd.DataFrame, unit: str) -> alt.Chart:
    return alt.Chart(df).mark_line(point=True).encode(
        x=alt.X("time:T", title="target hour (Lahore time)"),
        y=alt.Y("error:Q", title=f"absolute error ({unit})"),
        tooltip=[alt.Tooltip("time:T", format="%a %d %b %H:%M"), alt.Tooltip("error:Q", format=".2f")],
    ).properties(height=260)
