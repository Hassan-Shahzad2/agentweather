import pandas as pd

from src.features.split import bounds, select, split_of


def test_splits_are_ordered_and_touch():
    b = bounds()
    hour = pd.Timedelta(hours=1)
    assert b["train"][0] < b["train"][1] < b["validation"][1]
    assert b["validation"][0] == b["train"][1] + hour
    assert b["test"][0] == b["validation"][1] + hour


def test_split_of_labels_each_hour():
    b = bounds()
    hour = pd.Timedelta(hours=1)
    t = pd.Series([b["train"][0] - hour, b["train"][0], b["train"][1], b["validation"][0],
                   b["validation"][1], b["test"][0]])
    assert split_of(t).tolist() == ["before", "train", "train", "validation", "validation", "test"]


def test_select_uses_column_or_index():
    b = bounds()
    idx = pd.date_range(b["train"][1] - pd.Timedelta(hours=2), periods=5, freq="h", tz="UTC")
    df = pd.DataFrame({"x": range(5)}, index=idx)
    assert len(select(df, "train")) == 3 and len(select(df, "validation")) == 2
    assert len(select(df.reset_index(names="time"), "validation")) == 2
