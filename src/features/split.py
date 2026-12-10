"""The fixed time-ordered split: train -> validation -> test (config/settings.yaml, `split`).

Hours are never shuffled: neighbouring hours are almost identical, so a random split would let
the model "see" the test period during training.
"""

from __future__ import annotations

import pandas as pd

from src.utils.config import get_settings

SPLITS = ("train", "validation", "test")


def bounds() -> dict[str, tuple[pd.Timestamp, pd.Timestamp | None]]:
    s = get_settings()["split"]
    ts = lambda v: pd.Timestamp(v, tz="UTC")  # noqa: E731
    hour = pd.Timedelta(hours=1)
    return {
        "train": (ts(s["train_start"]), ts(s["train_end"])),
        "validation": (ts(s["train_end"]) + hour, ts(s["validation_end"])),
        "test": (ts(s["validation_end"]) + hour, None),
    }


def split_of(times: pd.Series | pd.DatetimeIndex) -> pd.Series:
    """Label each UTC time 'train', 'validation', 'test' (or 'before' the training start)."""
    t = pd.Series(pd.to_datetime(times, utc=True))
    b = bounds()
    out = pd.Series("test", index=t.index)
    out[t <= b["validation"][1]] = "validation"
    out[t <= b["train"][1]] = "train"
    out[t < b["train"][0]] = "before"
    return out


def select(df: pd.DataFrame, name: str, time_col: str = "time") -> pd.DataFrame:
    """Rows of one split. `time_col` is a column, or the index when it is not a column."""
    times = df[time_col] if time_col in df.columns else df.index
    mask = (split_of(times) == name).to_numpy()
    return df[mask]
