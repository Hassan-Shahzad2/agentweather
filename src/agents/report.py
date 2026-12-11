"""Weather Report Agent: one news-style report from the forecasts and alerts (brief §6).

The LLM writes the headline and prose from a fact sheet. The exact numbers are also printed
by code in a "Forecast at a glance" table under the prose, so the report stays correct even
if the wording is vague. If no model answers, a template report is written from the facts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.agents import llm
from src.agents.alerts import fact
from src.agents.forecast import LABELS

SYSTEM = ("You are the weather editor of a Lahore news site. You write clear, factual weather "
          "reports in plain English and answer with JSON only.")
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


def prompt(f: dict[str, str], hits: list[dict], start: pd.Timestamp) -> str:
    day = start.tz_convert("Asia/Karachi").strftime("%A %d %B %Y, %H:%M")
    lines = "\n".join(f"- {LABELS[m]}: {f[m]}" for m in ORDER if m in f)
    alerts = "\n".join(f"- {fact(h)}" for h in hits) or "- none"
    return (f"Write the weather report for Lahore for the 24 hours from {day} (Lahore time).\n\n"
            f"Forecast facts (use only these numbers, do not invent others):\n{lines}\n\n"
            f"Active alerts:\n{alerts}\n\n"
            "Answer with one flat JSON object (no nesting), every value a plain string, exactly these keys:\n"
            '{"headline": "max 12 words", "summary": "2-3 sentences", "air_quality": "one short paragraph", '
            '"temperature": "one short paragraph", "rain": "one short paragraph", "humidity": "one short paragraph", '
            '"uv": "one short paragraph", "wind": "one short paragraph", "advice": "2-3 practical sentences"}')


KEYS = ["headline", "summary", "air_quality", "temperature", "rain", "humidity", "uv", "wind", "advice"]


ALIASES = {"air": "air_quality", "aqi": "air_quality", "air_quality_index": "air_quality", "temp": "temperature",
           "precipitation": "rain", "uv_index": "uv", "wind_speed": "wind", "title": "headline",
           "overview": "summary", "recommendations": "advice", "health_advice": "advice"}


def _flatten(data: dict) -> dict:
    """Accept the small shape changes models make: sections nested one level down (for example
    {"sections": {"rain": ...}}), keys with spaces or capitals, common synonyms, and lists of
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
    if len(data["headline"]) > 140:
        raise ValueError("headline too long")
    return data


def template(f: dict[str, str], hits: list[dict]) -> dict:
    aqi = f.get("aqi_us", "not available")
    head = (f"Lahore: {hits[0]['hazard'].lower()} expected" if hits else "Lahore: no weather hazards expected")
    return {"headline": head[0].upper() + head[1:],
            "summary": f"Over the next 24 hours: air quality {aqi}; temperature {f.get('temp_c', 'n/a')}; "
                       f"{f.get('rain_occurred', 'rain chance not available')}.",
            "air_quality": f"{aqi[0].upper() + aqi[1:]}.", "temperature": f"From {f.get('temp_c', 'n/a')}.",
            "rain": f"{f.get('rain_occurred', 'n/a').capitalize()}; {f.get('precip_mm', 'n/a')}.",
            "humidity": f"Between {f.get('humidity_pct', 'n/a')}.", "uv": f"{f.get('uv_index', 'n/a')}.",
            "wind": f"{f.get('wind_speed_ms', 'n/a').capitalize()}, {f.get('wind_dir', '')}.",
            "advice": "Follow the alerts below." if hits else "No special precautions are needed."}


def render(sections: dict, f: dict[str, str], hits: list[dict], model: str) -> str:
    glance = "\n".join(f"| {LABELS[m]} | {f[m]} |" for m in ORDER if m in f)
    alerts = "\n".join(f"- {fact(h)}" for h in hits) or "- No alerts."
    by = "template (no language model available)" if model == "template" else model
    return (f"# {sections['headline']}\n\n{sections['summary']}\n\n"
            f"**Air quality.** {sections['air_quality']}\n\n**Temperature.** {sections['temperature']}\n\n"
            f"**Rain.** {sections['rain']}\n\n**Humidity.** {sections['humidity']}\n\n**UV.** {sections['uv']}\n\n"
            f"**Wind.** {sections['wind']}\n\n**Advice.** {sections['advice']}\n\n"
            f"## Alerts\n{alerts}\n\n## Forecast at a glance (next 24 hours)\n| Metric | Forecast |\n|---|---|\n{glance}\n\n"
            f"_Written by the AgentWeather Weather Report Agent ({by})._")


def run(table: pd.DataFrame, hits: list[dict], run_id: str, run_ts: int, issue_ts: int, trigger: str,
        call=llm.call) -> tuple[dict, list[dict]]:
    f = facts(table)
    start = pd.Timestamp(issue_ts, unit="s", tz="UTC")
    result, sections = call("weather_report", run_id, prompt(f, hits, start), SYSTEM, validate)
    sections = sections or template(f, hits)
    row = {"run_id": run_id, "run_ts": run_ts, "issue_ts": issue_ts, "headline": sections["headline"],
           "report_text": render(sections, f, hits, result.model), "llm_model": result.model,
           "used_fallback": int(result.used_fallback), "trigger": trigger}
    return row, result.calls
