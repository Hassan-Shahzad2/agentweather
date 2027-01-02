"""Weather Report Agent: one news-style report from the forecasts and alerts (brief §6).

It is rewritten after every forecast, so it never falls behind the numbers on the dashboard.
The LLM gets the day part by part (overnight, morning, afternoon, evening, in Lahore time)
with the peaks and their times, and writes it like a newspaper weather story: a headline that
names the day's main story, a lede, the day in order, the air, and advice. The exact numbers are also printed
by code in a "Forecast at a glance" table under the prose, so the report stays correct even
if the wording is vague. If no model answers, a template report is written from the facts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.agents import llm
from src.agents.alerts import fact
from src.agents.forecast import LABELS

SYSTEM = ("You are the weather editor of a Lahore news site. You write lively but accurate forecast "
          "stories in plain English that tell readers what their day will be like, and you answer with "
          "JSON only.")
ORDER = ["aqi_us", "temp_c", "rain_occurred", "precip_mm", "humidity_pct", "uv_index", "wind_speed_ms", "wind_dir"]
COMPASS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]


def compass(deg: float) -> str:
    return COMPASS[int((deg % 360) / 22.5 + 0.5) % 16]


def aqi_band(v: float) -> str:
    for limit, name in [(50, "good"), (100, "moderate"), (150, "unhealthy for sensitive groups"),
                        (200, "unhealthy"), (300, "very unhealthy")]:
        if v <= limit:
            return name
    return "hazardous"


def circular_mean(deg: pd.Series) -> float:
    r = np.radians(deg.dropna())
    return float(np.degrees(np.arctan2(np.sin(r).mean(), np.cos(r).mean())) % 360)


def facts(table: pd.DataFrame) -> dict[str, str]:
    """One line of exact numbers per metric for the next 24 hours."""
    out, t = {}, table
    if "aqi_us" in t:
        out["aqi_us"] = (f"US AQI between {t.aqi_us.min():.0f} and {t.aqi_us.max():.0f} "
                         f"(peak {aqi_band(t.aqi_us.max())})")
    if "temp_c" in t:
        out["temp_c"] = f"{t.temp_c.min():.0f} °C to {t.temp_c.max():.0f} °C"
    if "rain_occurred" in t:
        out["rain_occurred"] = f"highest hourly chance of rain {100 * t.rain_occurred.max():.0f} %"
    if "precip_mm" in t:
        out["precip_mm"] = f"{t.precip_mm.sum():.1f} mm in total, at most {t.precip_mm.max():.1f} mm in one hour"
    if "humidity_pct" in t:
        out["humidity_pct"] = f"{t.humidity_pct.min():.0f} % to {t.humidity_pct.max():.0f} %"
    if "uv_index" in t:
        out["uv_index"] = f"UV index up to {t.uv_index.max():.1f}"
    if "wind_speed_ms" in t:
        out["wind_speed_ms"] = (f"{t.wind_speed_ms.mean():.1f} m/s on average, up to "
                                f"{t.wind_speed_ms.max():.1f} m/s ({3.6 * t.wind_speed_ms.max():.0f} km/h)")
    if "wind_dir" in t:
        out["wind_dir"] = f"mostly from the {compass(circular_mean(t.wind_dir))}"
    return out


TZ = "Asia/Karachi"
PERIODS = [("overnight", 0, 6), ("morning", 6, 12), ("afternoon", 12, 17), ("evening", 17, 21), ("late evening", 21, 24)]


def _period(hour: int) -> str:
    return next(name for name, a, b in PERIODS if a <= hour < b)


def story(table: pd.DataFrame) -> dict:
    """The day as a reader lives it: one line of exact numbers per part of the day (in the
    order they come, Lahore time) and the peaks with their times."""
    t = table.copy()
    t.index = t.index.tz_convert(TZ)
    parts = []
    for name, g in t.groupby([_period(h) for h in t.index.hour], sort=False):
        bits = [f"{g.index[0]:%H:%M}-{(g.index[-1] + pd.Timedelta(hours=1)):%H:%M}"]
        if "temp_c" in g:
            bits.append(f"{g.temp_c.min():.0f}-{g.temp_c.max():.0f} °C")
        if "aqi_us" in g:
            bits.append(f"US AQI {g.aqi_us.min():.0f}-{g.aqi_us.max():.0f} ({aqi_band(g.aqi_us.max())})")
        if "rain_occurred" in g:
            bits.append(f"chance of rain up to {100 * g.rain_occurred.max():.0f} %")
        if "humidity_pct" in g:
            bits.append(f"humidity {g.humidity_pct.min():.0f}-{g.humidity_pct.max():.0f} %")
        if "wind_speed_ms" in g:
            w = f"wind {3.6 * g.wind_speed_ms.mean():.0f} km/h"
            if "wind_dir" in g:
                w += f" from the {compass(circular_mean(g.wind_dir))}"
            bits.append(w)
        if "uv_index" in g and g.uv_index.max() >= 1:
            bits.append(f"UV up to {g.uv_index.max():.1f}")
        parts.append(f"- {name.capitalize()} ({', '.join(bits)})")
    peaks = []
    if "aqi_us" in t:
        peaks.append(f"worst air: US AQI {t.aqi_us.max():.0f} ({aqi_band(t.aqi_us.max())}) around {t.aqi_us.idxmax():%H:%M}")
        peaks.append(f"cleanest air: US AQI {t.aqi_us.min():.0f} around {t.aqi_us.idxmin():%H:%M}")
    if "temp_c" in t:
        peaks.append(f"warmest: {t.temp_c.max():.0f} °C around {t.temp_c.idxmax():%H:%M}")
        peaks.append(f"coldest: {t.temp_c.min():.0f} °C around {t.temp_c.idxmin():%H:%M}")
    if "rain_occurred" in t and t.rain_occurred.max() >= 0.3:
        peaks.append(f"most likely rain: {100 * t.rain_occurred.max():.0f} % around {t.rain_occurred.idxmax():%H:%M}")
    return {"parts": parts, "peaks": peaks}


def prompt(f: dict[str, str], hits: list[dict], start: pd.Timestamp, s: dict | None = None) -> str:
    day = start.tz_convert(TZ).strftime("%A %d %B %Y, %H:%M")
    s = s or {"parts": [], "peaks": []}
    alerts = "\n".join(f"- {fact(h)}" for h in hits) or "- none"
    return (f"Write the weather forecast story for Lahore for the 24 hours from {day} (Lahore time), "
            "the way a newspaper or TV weather desk tells readers what their day will be like.\n\n"
            "The day, part by part (use only these numbers, do not invent others):\n" + "\n".join(s["parts"]) +
            "\n\nPeaks:\n" + "\n".join(f"- {p}" for p in s["peaks"]) +
            f"\n\nActive alerts:\n{alerts}\n\n"
            "Style: plain, warm, specific. Lead with the main story of the day (for example smog, a cold "
            "night, rain, heat or a clear calm day). Say WHEN things happen (this morning, by the evening, "
            "overnight). Give feelings and consequences, not a list of statistics. No more than two numbers "
            "per sentence.\n\n"
            "Answer with one flat JSON object (no nesting), every value a plain string, exactly these keys:\n"
            '{"headline": "news headline naming the main story, max 12 words, never \'weather report\'", '
            '"lede": "2 sentences: what the day will feel like", '
            '"the_day": "one paragraph walking through the day in order, from now to tomorrow", '
            '"air": "2-3 sentences on the air quality: how bad, when it is worst and best", '
            '"advice": "2-3 practical sentences, including people with asthma or heart conditions"}')


KEYS = ["headline", "lede", "the_day", "air", "advice"]


ALIASES = {"summary": "lede", "intro": "lede", "overview": "lede", "standfirst": "lede",
           "day": "the_day", "day_ahead": "the_day", "timeline": "the_day", "forecast": "the_day", "story": "the_day",
           "air_quality": "air", "aqi": "air", "air_quality_index": "air", "title": "headline",
           "recommendations": "advice", "health_advice": "advice", "what_to_do": "advice"}
GENERIC = ("weather report", "weather forecast for", "weather update")


def _flatten(data: dict) -> dict:
    """Accept the small shape changes models make: sections nested one level down (for example
    {"sections": {"lede": ...}}), keys with spaces or capitals, common synonyms, and lists of
    sentences instead of one string."""
    flat: dict = {}

    def put(key, value):
        k = ALIASES.get(str(key).strip().lower().replace(" ", "_").replace("-", "_"),
                        str(key).strip().lower().replace(" ", "_").replace("-", "_"))
        if isinstance(value, list):
            value = " ".join(str(v) for v in value if isinstance(v, (str, int, float)))
        if isinstance(value, str) and value.strip() and k not in flat:
            flat[k] = value.strip()

    for key, value in data.items():
        if isinstance(value, dict):
            for k2, v2 in value.items():
                put(k2, v2)
        else:
            put(key, value)
    return flat


def validate(text: str) -> dict:
    data = _flatten(llm.parse_json(text))
    missing = [k for k in KEYS if not isinstance(data.get(k), str) or not data[k].strip()]
    if missing:
        raise ValueError(f"missing sections: {missing}")
    head = data["headline"].strip().strip('"')
    if len(head) > 110 or len(head.split()) > 14:
        raise ValueError("headline too long")
    if any(g in head.lower() for g in GENERIC):
        raise ValueError("generic headline")
    data["headline"] = head
    return data


def _main_story(table: pd.DataFrame, hits: list[dict]) -> str:
    t = table.copy()
    t.index = t.index.tz_convert(TZ)
    if hits:
        h = hits[0]
        when = _period(pd.Timestamp(h["peak_ts"], unit="s", tz="UTC").tz_convert(TZ).hour) if h.get("peak_ts") else ""
        return f"{h['hazard']} expected in Lahore" + (f" this {when}" if when and when != "overnight" else " overnight" if when else "")
    if "rain_occurred" in t and t.rain_occurred.max() >= 0.5:
        return f"Rain likely in Lahore around {t.rain_occurred.idxmax():%H:%M}"
    if "temp_c" in t:
        return f"A {('cold' if t.temp_c.min() < 8 else 'mild' if t.temp_c.max() < 28 else 'hot')} day in Lahore, " \
               f"{t.temp_c.min():.0f} to {t.temp_c.max():.0f} °C"
    return "Quiet weather in Lahore"


def template(f: dict[str, str], hits: list[dict], table: pd.DataFrame | None = None, s: dict | None = None) -> dict:
    """Used when no language model answers: the same facts in plain sentences."""
    s = s or {"parts": [], "peaks": []}
    head = _main_story(table, hits) if table is not None and not table.empty else (
        f"{hits[0]['hazard']} expected" if hits else "No weather hazards expected")
    lede = f"Over the next 24 hours: temperature {f.get('temp_c', 'n/a')}, air quality {f.get('aqi_us', 'n/a')}."
    the_day = " ".join(p.lstrip("- ") + "." for p in s["parts"]) or "No detailed forecast available."
    air = (f"Air quality: {f.get('aqi_us', 'not available')}. "
           + " ".join(p[0].upper() + p[1:] + "." for p in s["peaks"] if "air" in p))
    advice = ("Follow the alerts below. People with asthma or heart conditions should limit time outdoors."
              if hits else "No special precautions are needed.")
    return {"headline": head[0].upper() + head[1:], "lede": lede, "the_day": the_day, "air": air, "advice": advice}


def render(sections: dict, f: dict[str, str], hits: list[dict], model: str, start: pd.Timestamp | None = None) -> str:
    glance = "\n".join(f"| {LABELS[m]} | {f[m]} |" for m in ORDER if m in f)
    alerts = "\n".join(f"- {fact(h)}" for h in hits) or "- No alerts."
    by = "template (no language model available)" if model == "template" else model
    when = f"*{start.tz_convert(TZ):%A %d %B, %H:%M} · the next 24 hours*\n\n" if start is not None else ""
    return (f"# {sections['headline']}\n\n{when}{sections['lede']}\n\n"
            f"## The day ahead\n{sections['the_day']}\n\n## The air\n{sections['air']}\n\n"
            f"## What to do\n{sections['advice']}\n\n"
            f"## Alerts\n{alerts}\n\n## Forecast at a glance (next 24 hours)\n| Metric | Forecast |\n|---|---|\n{glance}\n\n"
            f"_Written by the AgentWeather Weather Report Agent ({by})._")


def run(table: pd.DataFrame, hits: list[dict], run_id: str, run_ts: int, issue_ts: int, trigger: str,
        call=llm.call) -> tuple[dict, list[dict]]:
    f = facts(table)
    s = story(table)
    start = pd.Timestamp(issue_ts, unit="s", tz="UTC")
    result, sections = call("weather_report", run_id, prompt(f, hits, start, s), SYSTEM, validate)
    sections = sections or template(f, hits, table, s)
    row = {"run_id": run_id, "run_ts": run_ts, "issue_ts": issue_ts, "headline": sections["headline"],
           "report_text": render(sections, f, hits, result.model, start), "llm_model": result.model,
           "used_fallback": int(result.used_fallback), "trigger": trigger}
    return row, result.calls
