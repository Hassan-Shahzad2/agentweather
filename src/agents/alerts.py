"""Alert Agent: fixed rules (config/alert_rules.yaml) check the 24-hour forecast of all six
metrics. Rules alone decide whether an alert exists. For each alert, three messages are
written: general public, sensitive groups, outdoor workers.

The numbers in a message are always filled in by code. The LLM only writes the advice
sentences, and an answer that contains digits is rejected, so the LLM cannot change or
invent a number. If no model answers, a fixed advice text per hazard is used.
"""

from __future__ import annotations

import json
from functools import lru_cache

import pandas as pd
import yaml

from src.agents import llm
from src.agents.forecast import LABELS
from src.utils.config import ROOT

AUDIENCES = ["general_public", "sensitive_groups", "outdoor_workers"]
AUDIENCE_LABEL = {"general_public": "General public",
                  "sensitive_groups": "Sensitive groups (children, older adults, people with asthma or heart conditions)",
                  "outdoor_workers": "Outdoor workers"}
LEVEL_RANK = {"advisory": 1, "warning": 2, "severe": 3}
UNITS = {"aqi_us": "", "temp_c": " °C", "heat_index_c": " °C (feels like)", "humidity_pct": " %",
         "precip_mm": " mm", "rain_occurred": "", "uv_index": "", "wind_speed_ms": " m/s"}
NAMES = {**LABELS, "heat_index_c": "Heat index", "precip_mm": "Rain"}

# Advice used when no LLM answers (one text per hazard kind and audience).
TEMPLATE = {
    "aqi": {"general_public": "Limit long or intense outdoor activity and keep windows closed during the worst hours.",
            "sensitive_groups": "Stay indoors where possible, wear a well-fitting N95 mask outside and keep medicines at hand.",
            "outdoor_workers": "Wear an N95 mask, take regular breaks indoors and avoid heavy work at peak smog hours."},
    "uv": {"general_public": "Seek shade around midday and use sunscreen, a hat and sunglasses.",
           "sensitive_groups": "Keep children and older adults out of direct midday sun.",
           "outdoor_workers": "Cover skin, wear a hat, reapply sunscreen and schedule breaks in the shade."},
    "heat": {"general_public": "Drink water often, avoid the afternoon sun and check on elderly neighbours.",
             "sensitive_groups": "Stay in a cool room, drink water regularly and watch for dizziness or confusion.",
             "outdoor_workers": "Move heavy work to the early morning, rest in shade and drink water every 20 minutes."},
    "cold": {"general_public": "Dress in layers and take care with heaters and gas in closed rooms.",
             "sensitive_groups": "Keep warm indoors and make sure rooms with heaters are ventilated.",
             "outdoor_workers": "Wear warm layers and gloves and take warm breaks."},
    "rain": {"general_public": "Avoid underpasses and flooded roads and keep drains clear.",
             "sensitive_groups": "Plan trips ahead and avoid walking through standing water.",
             "outdoor_workers": "Stop work near open drains and electric lines during heavy rain."},
    "dry": {"general_public": "Drink water and use moisturiser; avoid burning waste.",
            "sensitive_groups": "People with asthma should keep inhalers at hand in the dry, dusty air.",
            "outdoor_workers": "Drink water often and cover your nose and mouth in dust."},
    "wind": {"general_public": "Secure loose objects and keep away from billboards and weak walls.",
             "sensitive_groups": "Stay indoors during strong gusts.",
             "outdoor_workers": "Stop work at height and on scaffolding during strong wind."},
}
KIND = {"aqi_us": "aqi", "uv_index": "uv", "temp_c": None, "heat_index_c": "heat", "humidity_pct": "dry",
        "precip_mm": "rain", "rain_occurred": "rain", "wind_speed_ms": "wind"}


@lru_cache(maxsize=1)
def rules() -> list[dict]:
    with open(ROOT / "config" / "alert_rules.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)["rules"]


def kind(rule: dict) -> str:
    if rule["metric"] == "temp_c":
        return "heat" if rule["op"] == ">=" else "cold"
    return KIND[rule["metric"]]


def evaluate(table: pd.DataFrame, rule_list=None) -> list[dict]:
    """Rule hits for a forecast table (one row per target hour, one column per metric). For
    each hazard (metric, direction) only the highest triggered level is kept."""
    hits = []
    for r in rule_list or rules():
        if r["metric"] not in table:
            continue
        s = table[r["metric"]].dropna()
        if s.empty:
            continue
        stat = {"max": s.max(), "min": s.min(), "sum": s.sum()}[r["stat"]]
        if (stat >= r["threshold"]) if r["op"] == ">=" else (stat <= r["threshold"]):
            peak = s.idxmax() if r["op"] == ">=" else s.idxmin()
            hits.append({**r, "value": round(float(stat), 2), "peak_ts": int(peak.timestamp())})
    best = {}
    for h in hits:
        k = (h["metric"], h["op"])
        if k not in best or (LEVEL_RANK[h["level"]], h["threshold"] if h["op"] == ">=" else -h["threshold"]) > \
                (LEVEL_RANK[best[k]["level"]], best[k]["threshold"] if best[k]["op"] == ">=" else -best[k]["threshold"]):
            best[k] = h
    return sorted(best.values(), key=lambda h: -LEVEL_RANK[h["level"]])


def fmt_value(metric: str, v: float) -> str:
    if metric == "rain_occurred":
        return f"{100 * v:.0f} % chance of rain"
    return f"{v:.0f}{UNITS[metric]}" if metric in ("aqi_us", "humidity_pct") else f"{v:.1f}{UNITS[metric]}"


def fact(h: dict) -> str:
    """The fixed, code-written part of every message."""
    when = pd.Timestamp(h["peak_ts"], unit="s", tz="UTC").tz_convert("Asia/Karachi").strftime("%a %H:%M")
    stat = {"max": "peak", "min": "lowest", "sum": "24-hour total"}[h["stat"]]
    return (f"{h['level'].upper()}: {h['hazard']}. {NAMES[h['metric']]} {stat} {fmt_value(h['metric'], h['value'])}"
            f" around {when} Lahore time (threshold {fmt_value(h['metric'], h['threshold'])}).")


def prompt(hits: list[dict]) -> str:
    lines = [f"- {h['id']}: {h['hazard']} ({h['level']}), {NAMES[h['metric']]} {fmt_value(h['metric'], h['value'])}" for h in hits]
    return ("Forecast hazards for Lahore, Pakistan in the next 24 hours:\n" + "\n".join(lines) +
            "\n\nFor EACH hazard id, write one or two short, practical advice sentences for each audience: "
            "general_public, sensitive_groups (children, older adults, people with asthma or heart "
            "conditions) and outdoor_workers. Do NOT write any numbers or digits (the numbers are added "
            "separately). Plain, calm language.\nAnswer with JSON only: "
            '{"<hazard id>": {"general_public": "...", "sensitive_groups": "...", "outdoor_workers": "..."}}')


SYSTEM = "You are a public-health weather alert writer for Lahore. You answer with JSON only."


def validator(hits: list[dict]):
    def check(text: str) -> dict:
        data = llm.parse_json(text)
        for h in hits:
            entry = data.get(h["id"])
            if not isinstance(entry, dict):
                raise ValueError(f"missing hazard {h['id']}")
            for a in AUDIENCES:
                msg = entry.get(a)
                if not isinstance(msg, str) or not msg.strip():
                    raise ValueError(f"missing {a} for {h['id']}")
                if any(ch.isdigit() for ch in msg):
                    raise ValueError(f"advice for {h['id']}/{a} contains a number")
                if len(msg) > 400:
                    raise ValueError(f"advice for {h['id']}/{a} is too long")
        return data
    return check


def active_keys(previous: dict | None) -> set[str]:
    return set((previous or {}).get("active_alerts", []))


def run(table: pd.DataFrame, previous: dict | None, run_id: str, run_ts: int, issue_ts: int,
        call=llm.call) -> tuple[list[dict], list[dict], bool, list[dict]]:
    """Returns (alert rows, hits, new_alert, llm call rows). An alert is NEW if its rule was not
    active in the previous run's state (raised or upgraded)."""
    hits = evaluate(table)
    before = active_keys(previous)
    if not hits:
        row = {"run_id": run_id, "run_ts": run_ts, "issue_ts": issue_ts, "rule": "none", "metric": "",
               "hazard": "No hazard in the next 24 hours", "level": "none", "value": None, "threshold": None,
               "peak_ts": None, "audience": "all", "message": "No alert: every metric is below its hazard threshold.",
               "is_new": 0, "source": "", "llm_model": ""}
        return [row], [], False, []
    result, advice = call("alert", run_id, prompt(hits), SYSTEM, validator(hits))
    rows, new = [], False
    for h in hits:
        is_new = h["id"] not in before
        new |= is_new
        for a in AUDIENCES:
            text = advice[h["id"]][a].strip() if advice else TEMPLATE[kind(h)][a]
            rows.append({"run_id": run_id, "run_ts": run_ts, "issue_ts": issue_ts, "rule": h["id"],
                         "metric": h["metric"], "hazard": h["hazard"], "level": h["level"], "value": h["value"],
                         "threshold": h["threshold"], "peak_ts": h["peak_ts"], "audience": a,
                         "message": f"{fact(h)} {AUDIENCE_LABEL[a]}: {text}", "is_new": int(is_new),
                         "source": h["source"], "llm_model": result.model})
    return rows, hits, new, result.calls


def summary(hits: list[dict]) -> str:
    return json.dumps([{"id": h["id"], "level": h["level"], "value": h["value"]} for h in hits])
