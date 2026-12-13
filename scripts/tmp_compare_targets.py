"""TEMPORARY: compare target(t) with value(t + 24 h) in the old HUDI and the new DELTA versions."""
import numpy as np
import pandas as pd

from src.features import store as S

st = S.HopsworksStore()
fs = st.fs
a = int((pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=30)).floor("h").timestamp())


def load(name, v):
    fg = fs.get_feature_group(name, version=v)
    df = fg.select_all().filter(fg.ts >= a).read()
    key, order = S.NEWEST_BY[name]
    return S.newest_rows(df, key, order).set_index("ts")


for label, fv, tv in (("OLD HUDI", 2, 1), ("NEW DELTA", S.VERSION, S.TARGETS_VERSION)):
    f, t = load(S.FEATURES_FG, fv), load(S.TARGETS_FG, tv)
    bad = []
    for ts, row in t.iterrows():
        later = ts + 86400
        if later in f.index:
            for m in ("aqi_us", "temp_c", "humidity_pct"):
                if not np.isclose(row[f"target_{m}"], f.loc[later, m]):
                    bad.append((pd.Timestamp(ts, unit="s"), m, row[f"target_{m}"], f.loc[later, m],
                                row["computed_ts"], f.loc[later, "computed_ts"]))
    print(f"{label}: {len(t)} targets, {len(bad)} mismatches (all rows, last 30 days)")
    for b in bad[:12]:
        print("   ", b)
