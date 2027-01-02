"""One shared way to call a JSON API: timeout, retries with exponential backoff, safe errors.

Every client in src/ingestion uses get_json(), so all sources behave the same when a
network hiccup, a rate limit (HTTP 429) or a server error (HTTP 5xx) happens.
"""

from __future__ import annotations

import os
import time

import requests

# Query parameters that hold secrets. Their values are never put in an error message.
SECRET_PARAMS = {"appid", "token", "apikey", "api_key", "key"}

RETRY_STATUS = {429, 500, 502, 503, 504}


class DailyLimitError(RuntimeError):
    """The API's daily request quota is used up; retrying today will not help.

    Open-Meteo counts its free quota per IP address, and GitHub's hosted runners share IPs
    with many other users, so the quota can be gone before our first call of the day.
    """


def _safe(params: dict | None) -> dict:
    return {k: ("***" if k.lower() in SECRET_PARAMS else v) for k, v in (params or {}).items()}


def get_json(url: str, params: dict | None = None, *, timeout: float = 30,
             retries: int | None = None, backoff: float = 2.0, sleep=time.sleep) -> dict:
    """GET url and return the JSON body.

    Tries 1 + `retries` times. Waits 2 s, 4 s, 8 s, 16 s between tries (or the server's
    Retry-After). Raises RuntimeError with a clear message (keys hidden) when it gives up.
    """
    if retries is None:       # the live dashboard run lowers this (AW_HTTP_RETRIES) to answer quickly
        retries = int(os.getenv("AW_HTTP_RETRIES", "4"))
    last_error = ""
    for attempt in range(retries + 1):
        wait = backoff * (2 ** attempt)
        try:
            r = requests.get(url, params=params, timeout=timeout)
        except (requests.ConnectionError, requests.Timeout) as e:
            last_error = f"network error: {type(e).__name__}"
        else:
            if r.status_code == 200:
                return r.json()
            last_error = f"HTTP {r.status_code}: {r.text[:200]}"
            if r.status_code == 429 and "daily" in r.text.lower():
                raise DailyLimitError(f"GET {url}: daily request limit reached ({last_error})")
            if r.status_code not in RETRY_STATUS:
                break  # 400/401/404: trying again will not help
            retry_after = r.headers.get("Retry-After", "")
            if retry_after.isdigit():
                wait = min(float(retry_after), 60.0)
        if attempt < retries:
            sleep(wait)
    raise RuntimeError(f"GET {url} failed after {attempt + 1} tries ({last_error}). "
                       f"Params: {_safe(params)}")
