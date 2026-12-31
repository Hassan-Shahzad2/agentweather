"""A saved copy of everything inference needs, kept OUTSIDE Hopsworks (fallback).

If the Feature Store or the Model Registry cannot be reached, the agents still forecast from
this copy and the dashboard still shows the latest forecast. The copy lives as files on one
GitHub release of this repository (tag `fallback-snapshot`), which GitHub serves publicly:

| File | Written by | Contents |
|---|---|---|
| `models.zip` | daily training | every production model (registry folders + promotions.json) |
| `model_meta.json` | daily training | family, version, scores, 80 % range per metric |
| `recent_features.parquet` | every agent run (and the feature run when Hopsworks is down) | the last 40 days of hourly features |
| `latest.json` | every agent run | the newest forecast, alerts, report, run state, LLM calls and drift checks |
| `dataset.parquet` | daily training | the full training table (every hour since Aug 2022, features and targets) |
| `status.json` | feature run, when the source changes | active source (hopsworks / backup), outage start and end |
| `pending_ledger.json` | agent runs while Hopsworks is down | agent rows not yet in the Feature Store |

When Hopsworks works again, the feature run recomputes and writes the hours it missed, and the
next agent run writes the pending agent rows; then `status.json` goes back to "hopsworks".
The copy stays in place and keeps being updated, ready for the next outage.

Writing needs a GitHub token with `contents: write` (GITHUB_TOKEN inside Actions); reading
needs nothing. A failed upload never stops a pipeline: it is reported and the run goes on.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
import requests

TAG = "fallback-snapshot"
API = "https://api.github.com"
DEFAULT_REPO = "Hassan-Shahzad2/agentweather"
TIMEOUT = 60


def repo() -> str:
    return os.getenv("GITHUB_REPOSITORY") or DEFAULT_REPO


def url(name: str) -> str:
    return f"https://github.com/{repo()}/releases/download/{TAG}/{name}"


# ---------- reading (public, no token) ----------

def fetch_bytes(name: str, session=requests) -> bytes:
    r = session.get(url(name), timeout=TIMEOUT)
    r.raise_for_status()
    return r.content


def fetch_json(name: str, session=requests) -> dict:
    return json.loads(fetch_bytes(name, session))


def fetch_parquet(name: str, session=requests) -> pd.DataFrame:
    import io

    return pd.read_parquet(io.BytesIO(fetch_bytes(name, session)))


def fetch_models(dest: str | Path, session=requests) -> Path:
    """Download models.zip and unpack it as a LocalRegistry folder; returns the folder."""
    dest = Path(dest)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        z = Path(tmp) / "models.zip"
        z.write_bytes(fetch_bytes("models.zip", session))
        with zipfile.ZipFile(z) as f:
            f.extractall(dest)
    return dest


# ---------- writing (GitHub Actions) ----------

class Publisher:
    def __init__(self, token: str | None = None, session=None):
        self.token = os.getenv("GITHUB_TOKEN", "") if token is None else token
        self.s = session or requests.Session()
        if self.token:
            self.s.headers.update({"Authorization": f"Bearer {self.token}",
                                   "Accept": "application/vnd.github+json",
                                   "X-GitHub-Api-Version": "2022-11-28"})

    @property
    def enabled(self) -> bool:
        return bool(self.token)

    def release(self) -> dict:
        r = self.s.get(f"{API}/repos/{repo()}/releases/tags/{TAG}", timeout=TIMEOUT)
        if r.status_code == 200:
            return r.json()
        r = self.s.post(f"{API}/repos/{repo()}/releases", timeout=TIMEOUT, json={
            "tag_name": TAG, "name": "Fallback snapshot (updated automatically)", "prerelease": True,
            "body": "Saved copy of the production models, recent features and the latest forecast, "
                    "used when Hopsworks cannot be reached. Updated by the pipelines; see "
                    "src/utils/snapshot.py."})
        r.raise_for_status()
        return r.json()

    def upload(self, files: dict[str, bytes]) -> list[str]:
        """Replace each named asset. Returns the names uploaded."""
        rel = self.release()
        existing = {a["name"]: a["id"] for a in rel.get("assets", [])}
        base = rel["upload_url"].split("{")[0]
        done = []
        for name, data in files.items():
            if name in existing:
                self.s.delete(f"{API}/repos/{repo()}/releases/assets/{existing[name]}", timeout=TIMEOUT)
            r = self.s.post(base, params={"name": name}, data=data, timeout=300,
                            headers={"Content-Type": "application/octet-stream"})
            r.raise_for_status()
            done.append(name)
        return done


def publish(files: dict[str, bytes], log=print, publisher: Publisher | None = None) -> bool:
    """Upload files to the snapshot release; never raises."""
    p = publisher or Publisher()
    if not p.enabled:
        log("  [snapshot] no GitHub token: snapshot not updated")
        return False
    try:
        names = p.upload(files)
        log(f"  [snapshot] updated {', '.join(names)}")
        return True
    except Exception as e:  # noqa: BLE001 - the copy must never break a pipeline
        log(f"  [snapshot] update failed: {type(e).__name__}: {str(e)[:200]}")
        return False


# ---------- building the files ----------

def parquet_bytes(df: pd.DataFrame) -> bytes:
    import io

    buf = io.BytesIO()
    df.to_parquet(buf)
    return buf.getvalue()


def json_bytes(obj) -> bytes:
    return json.dumps(obj, default=str).encode()


def models_zip(artifacts: dict) -> bytes:
    """Production artifacts (metric -> Artifact with meta['version']) as a LocalRegistry folder."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "registry"
        promotions = []
        for metric, art in artifacts.items():
            v = int(art.meta.get("version", 1))
            art.save(root / metric / str(v))
            promotions.append({"metric": metric, "decided_ts": 0, "decision": "replaced", "version": v})
        (root / "promotions.json").write_text(json.dumps(promotions))
        z = Path(tmp) / "models.zip"
        with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
            for p in root.rglob("*"):
                if p.is_file():
                    f.write(p, p.relative_to(root))
        return z.read_bytes()


META_KEYS = ["family", "version", "validation_scores_h24", "naive_score_h24", "primary_score", "interval",
             "train_window", "validation_window", "refit_window", "trained_at"]


def model_meta(artifacts: dict) -> dict:
    return {m: {k: a.meta.get(k) for k in META_KEYS} | {"family": a.family} for m, a in artifacts.items()}


def merge_features(old: pd.DataFrame, new: pd.DataFrame, days: int = 40) -> pd.DataFrame:
    """Recent feature table: newer rows win, only the last `days` kept."""
    both = pd.concat([old, new]) if old is not None and not old.empty else new
    both = both[~both.index.duplicated(keep="last")].sort_index()
    return both.loc[both.index.max() - pd.Timedelta(days=days):]


# ---------- outage bookkeeping ----------

STATUS = "status.json"
PENDING = "pending_ledger.json"


def read_status(session=requests) -> dict:
    """The active data source as last recorded; {} if none is saved yet or GitHub can't be read."""
    try:
        return fetch_json(STATUS, session)
    except Exception:  # noqa: BLE001
        return {}


def status_after(old: dict, source: str, now: int) -> dict:
    """New status after a run that used `source` ("hopsworks" or "backup")."""
    old = old or {}
    last = old.get("last_outage")
    if source == "hopsworks":
        if old.get("outage_since"):
            last = {"since": old["outage_since"], "until": now}
        return {"active_source": "hopsworks", "changed_ts": now, "outage_since": None, "last_outage": last}
    since = old.get("outage_since") or now
    changed = old.get("changed_ts") if old.get("active_source") == "backup" else now
    return {"active_source": "backup", "changed_ts": changed or now, "outage_since": since, "last_outage": last}


def add_pending(old: dict, tables: dict[str, list[dict]]) -> dict:
    """Agent rows waiting for the Feature Store: old rows plus this run's rows."""
    out = {name: list(rows) for name, rows in (old or {}).items()}
    for name, rows in tables.items():
        out.setdefault(name, []).extend(rows)
    return out
