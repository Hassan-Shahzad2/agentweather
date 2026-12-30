"""Model Registry with the replace-only-if-better rule.

Every trained candidate is saved as an artifact folder (models.pkl + meta.json). Which version
is in production, and every promotion decision (kept or replaced, with both scores), is written
to a small decision log: the `model_promotions` feature group in Hopsworks, or a JSON file for
local runs and tests. The newest "replaced" row of a metric names its production version.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd

MODEL_PREFIX = "aw_"          # Hopsworks model names: aw_aqi_us, aw_wind_dir, ...
PROMOTIONS_FG, PROMOTIONS_VERSION = "model_promotions", 3  # v1 HUDI, v2 ICEBERG (both paid jobs), v3 DELTA


@dataclass
class Artifact:
    metric: str
    family: str
    models: dict              # target -> fitted model (wind_dir has two: sine and cosine)
    meta: dict                # features, training window, scores, feature statistics, ...

    def save(self, folder: Path) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.models, folder / "models.pkl", compress=3)
        (folder / "meta.json").write_text(json.dumps(self.meta, indent=2, default=str))
        return folder

    @classmethod
    def load(cls, folder: Path) -> "Artifact":
        meta = json.loads((Path(folder) / "meta.json").read_text())
        return cls(meta["metric"], meta["family"], joblib.load(Path(folder) / "models.pkl"), meta)


class Registry(ABC):
    @abstractmethod
    def register(self, art: Artifact) -> int: ...          # returns the new version number

    @abstractmethod
    def load(self, metric: str, version: int) -> Artifact: ...

    @abstractmethod
    def decisions(self) -> pd.DataFrame: ...

    @abstractmethod
    def log_decisions(self, rows: list[dict]) -> None: ...   # one write for the whole run

    def production_version(self, metric: str) -> int | None:
        d = self.decisions()
        if d.empty:
            return None
        d = d[(d["metric"] == metric) & (d["decision"] == "replaced")]
        return int(d.sort_values("decided_ts")["version"].iloc[-1]) if len(d) else None

    def production(self, metric: str) -> Artifact | None:
        v = self.production_version(metric)
        return self.load(metric, v) if v is not None else None


class LocalRegistry(Registry):
    """Folders on disk: <root>/<metric>/<version>/ and <root>/promotions.json."""

    def __init__(self, root="models/registry"):
        self.root = Path(root)

    def register(self, art):
        folder = self.root / art.metric
        version = 1 + max([int(p.name) for p in folder.glob("*") if p.name.isdigit()], default=0)
        art.meta["version"] = version
        art.save(folder / str(version))
        return version

    def load(self, metric, version):
        art = Artifact.load(self.root / metric / str(version))
        art.meta["version"] = int(version)   # assigned after saving, so not inside meta.json
        return art

    def decisions(self):
        p = self.root / "promotions.json"
        return pd.DataFrame(json.loads(p.read_text())) if p.exists() else pd.DataFrame()

    def log_decisions(self, rows):
        rows = self.decisions().to_dict("records") + list(rows)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "promotions.json").write_text(json.dumps(rows, indent=2, default=str))


class HopsworksRegistry(Registry):
    def __init__(self):
        import hopsworks

        from src.utils.config import get_secret, get_settings

        cfg = get_settings()["hopsworks"]
        self.project = hopsworks.login(host=cfg["host"], project=cfg["project"],
                                       api_key_value=get_secret("HOPSWORKS_API_KEY"))
        self.mr = self.project.get_model_registry()
        self.fs = self.project.get_feature_store()

    def register(self, art):
        scores = {k: float(v) for k, v in art.meta["validation_scores_h24"].items()
                  if isinstance(v, (int, float)) and v == v}
        with tempfile.TemporaryDirectory() as tmp:
            art.save(Path(tmp) / "artifact")
            model = self.mr.python.create_model(
                name=MODEL_PREFIX + art.metric, metrics=scores,
                description=f"{art.metric}: {art.family}, fitted on {art.meta.get('refit_window', art.meta['train_window'])[0][:10]} -> "
                            f"{art.meta.get('refit_window', art.meta['train_window'])[1][:10]} (AgentWeather)")
            model.save(str(Path(tmp) / "artifact"))
        art.meta["version"] = int(model.version)
        return int(model.version)

    def load(self, metric, version):
        model = self.mr.get_model(MODEL_PREFIX + metric, version=version)
        path = Path(model.download())
        found = next(path.rglob("meta.json"))
        art = Artifact.load(found.parent)
        art.meta["version"] = int(version)   # assigned after saving, so not inside meta.json
        shutil.rmtree(path, ignore_errors=True)
        return art

    def decisions(self):
        try:
            fg = self.fs.get_feature_group(PROMOTIONS_FG, version=PROMOTIONS_VERSION)
        except Exception:  # noqa: BLE001 - not created yet (first run)
            return pd.DataFrame()
        return fg.read() if fg is not None else pd.DataFrame()

    def log_decisions(self, rows):
        if not rows:
            return
        fg = self.fs.get_or_create_feature_group(
            name=PROMOTIONS_FG, version=PROMOTIONS_VERSION, primary_key=["metric", "decided_ts"],
            description="Every Model Registry promotion decision: candidate vs production on the "
                        "same validation window (kept or replaced).",
            online_enabled=False, time_travel_format="DELTA", stream=False, statistics_config=False)
        fg.insert(pd.DataFrame(rows), operation="insert")


def decide(metric: str, candidate_score: float, naive_score: float, current_score: float | None,
           margin: float) -> tuple[str, str]:
    """Replace only if the candidate beats the naive baseline AND is at least `margin` better
    than the current production model on the same validation window. A tie keeps the current."""
    if not candidate_score < naive_score:
        return "kept", "candidate does not beat the naive baseline"
    if current_score is None:
        return "replaced", "no production model yet"
    if candidate_score <= current_score * (1 - margin):
        return "replaced", f"better than production by {100 * (1 - candidate_score / current_score):.1f} %"
    return "kept", f"not at least {100 * margin:.0f} % better than production"


def now_ts() -> int:
    return int(time.time())
