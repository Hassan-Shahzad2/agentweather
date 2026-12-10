"""Load the hourly dataset for the EDA: weather_features joined with weather_targets.

Source "hopsworks" reads the Feature Store and saves a local copy (data/eda/dataset.parquet,
git-ignored). Source "cache" reads that copy, so the notebook can be re-run without logging in.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.features.split import split_of

CACHE = Path("data/eda/dataset.parquet")


def from_hopsworks(start="2022-08-05", end=None) -> pd.DataFrame:
    from pipelines.feature_pipeline import utc_hour, window
    from src.features.store import HopsworksStore

    store = HopsworksStore()
    start, end = window(utc_hour(start), end)
    f = store.read_features(start, end)
    t = store.read_targets(start, end)
    drop = [c for c in ("city", "time", "computed_ts") if c in t.columns]
    df = f.merge(t.drop(columns=drop), on="ts", how="left")  # newest 24 h: no target yet
    return tidy(df)


def tidy(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["time"] = pd.to_datetime(df["ts"], unit="s", utc=True)
    df = df.sort_values("time").drop_duplicates("time").set_index("time")
    df["split"] = split_of(df.index).to_numpy()
    return df


def load(source: str = "cache", path: Path = CACHE) -> pd.DataFrame:
    if source == "cache":
        return tidy(pd.read_parquet(path))
    df = from_hopsworks()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.reset_index(drop=True).to_parquet(path, index=False)
    return df
