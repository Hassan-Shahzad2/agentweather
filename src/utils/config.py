"""Project settings and secrets.

Settings (city, hosts, station id, model names) come from config/settings.yaml.
Secrets (API keys) come from environment variables:
- on your PC they are loaded from the .env file in the project root;
- on GitHub Actions they are injected from GitHub Secrets (there is no .env there).
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml
from dotenv import load_dotenv

# Project root = two folders above this file (src/utils/config.py -> project root).
ROOT = Path(__file__).resolve().parents[2]
SETTINGS_PATH = ROOT / "config" / "settings.yaml"
ENV_PATH = ROOT / ".env"

REQUIRED_SECRETS = (
    "HOPSWORKS_API_KEY",
    "OPENWEATHER_API_KEY",
    "AQICN_TOKEN",
    "OPENAI_API_KEY",
    "GROQ_API_KEY",
)


@lru_cache(maxsize=1)
def get_settings() -> dict:
    """Read config/settings.yaml once and reuse it."""
    with open(SETTINGS_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _load_env() -> None:
    # Does nothing if .env is missing (GitHub Actions). Never overrides
    # variables that are already set, so GitHub Secrets always win.
    load_dotenv(ENV_PATH, override=False)


def get_secret(name: str) -> str:
    """Return a secret by name, or stop with a clear message if it is missing.

    The error names the variable but never shows any value.
    """
    _load_env()
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(
            f"Missing secret {name}. Add it to .env (local) or to GitHub Secrets (Actions)."
        )
    return value


def check_secrets() -> dict[str, bool]:
    """Report which required secrets are present (True/False only, never values)."""
    _load_env()
    return {name: bool(os.getenv(name, "").strip()) for name in REQUIRED_SECRETS}
