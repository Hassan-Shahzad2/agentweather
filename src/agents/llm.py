"""One helper for every LLM call (brief §6: "any LLM, with proper fallbacks").

Order: primary model (OpenAI gpt-4o-mini) -> fallback model (Groq) -> the caller's
deterministic template. Each provider gets a timeout and retries with exponential backoff.
EVERY attempt is logged (agent call log): prompt, response, latency, status and error.
Failed attempts (status error / timeout / invalid) form the failure log. The pipeline never
stops because of the LLM: when every model fails, the template is used and logged as
status "fallback". API keys never appear in prompts or logs.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Callable

import requests

from src.utils.config import get_settings

BASE_URLS = {"openai": "https://api.openai.com/v1", "groq": "https://api.groq.com/openai/v1"}
KEYS = {"openai": "OPENAI_API_KEY", "groq": "GROQ_API_KEY"}
TIMEOUT_S = 30
RETRIES = 2            # extra attempts per provider after the first
BACKOFF_S = 2.0        # 2 s, 4 s


@dataclass
class LLMResult:
    text: str | None            # None = every model failed; the caller uses its template
    model: str                  # model that answered, or "template"
    used_fallback: bool         # True if the primary model did not answer
    calls: list[dict] = field(default_factory=list)


def providers() -> list[tuple[str, str]]:
    llm = get_settings()["llm"]
    return [(llm["primary"]["provider"], llm["primary"]["model"]),
            (llm["fallback"]["provider"], llm["fallback"]["model"])]


def _post(provider: str, model: str, prompt: str, system: str, json_mode: bool) -> str:
    from src.utils.config import _load_env

    _load_env()
    key = os.getenv(KEYS[provider], "").strip()
    if not key:
        raise RuntimeError(f"no {KEYS[provider]} set")
    body = {"model": model, "temperature": 0.2, "max_completion_tokens": 1500,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    r = requests.post(f"{BASE_URLS[provider]}/chat/completions", json=body, timeout=TIMEOUT_S,
                      headers={"Authorization": f"Bearer {key}"})
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    text = r.json()["choices"][0]["message"].get("content") or ""
    if not text.strip():
        raise RuntimeError("empty response")
    return text


def call(agent: str, run_id: str, prompt: str, system: str, validate: Callable[[str], object] | None = None,
         json_mode: bool = True, post=_post, sleep=time.sleep, chain=None) -> tuple[LLMResult, object]:
    """Returns (result, parsed): parsed is validate(text) of the first valid answer, else None.
    `validate` raises ValueError for an answer that is not usable (bad JSON, missing fields)."""
    calls, chain = [], chain or providers()
    for i, (provider, model) in enumerate(chain):
        for attempt in range(RETRIES + 1):
            t0 = time.perf_counter()
            row = {"call_id": uuid.uuid4().hex, "run_id": run_id, "agent": agent, "provider": provider,
                   "model": model, "attempt": attempt + 1, "prompt": prompt, "response": "",
                   "status": "ok", "error": "", "called_ts": int(time.time())}
            try:
                text = post(provider, model, prompt, system, json_mode)
                row["response"] = text
                parsed = validate(text) if validate else text
            except requests.Timeout as e:
                row.update(status="timeout", error=f"{type(e).__name__}: {e}"[:500])
            except ValueError as e:                       # answered, but not usable
                row.update(status="invalid", error=f"{type(e).__name__}: {e}"[:500])
            except Exception as e:  # noqa: BLE001 - network, HTTP, missing key
                row.update(status="error", error=f"{type(e).__name__}: {e}"[:500])
            row["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            calls.append(row)
            if row["status"] == "ok":
                return LLMResult(row["response"], model, i > 0, calls), parsed
            if "no " in row["error"] and "set" in row["error"]:
                break                                     # missing key: retrying cannot help
            if attempt < RETRIES:
                sleep(BACKOFF_S * 2 ** attempt)
    calls.append({"call_id": uuid.uuid4().hex, "run_id": run_id, "agent": agent, "provider": "template",
                  "model": "template", "attempt": 1, "prompt": "", "response": "", "status": "fallback",
                  "error": "every model failed; deterministic template used", "latency_ms": 0.0,
                  "called_ts": int(time.time())})
    return LLMResult(None, "template", True, calls), None


def parse_json(text: str) -> dict:
    """JSON object from a model answer (tolerates ```json fences)."""
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`")
        t = t[t.find("{"):]
    start, end = t.find("{"), t.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object in the answer")
    try:
        out = json.loads(t[start:end + 1])
    except json.JSONDecodeError as e:
        raise ValueError(f"invalid JSON: {e}") from e
    if not isinstance(out, dict):
        raise ValueError("answer is not a JSON object")
    return out
