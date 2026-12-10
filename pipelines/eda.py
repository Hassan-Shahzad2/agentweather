"""EDA report: figures, tables and a JSON summary for every metric (training hours only).

    python -m pipelines.eda --source hopsworks     # read the Feature Store (and cache it)
    python -m pipelines.eda                        # use the local cache data/eda/dataset.parquet
    python -m pipelines.eda --export-only          # only download and cache the dataset
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.eda.load import CACHE, load

OUT = Path("reports/eda")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="AgentWeather EDA")
    p.add_argument("--source", choices=["cache", "hopsworks"], default="cache")
    p.add_argument("--out", default=str(OUT))
    p.add_argument("--export-only", action="store_true")
    a = p.parse_args(argv)
    df = load(a.source)
    print(f"Loaded {len(df):,} hours, {df.shape[1]} columns; split sizes: "
          f"{df['split'].value_counts().to_dict()}")
    if a.export_only:
        print(f"Cached at {CACHE}")
        return 0
    from src.eda.report import build_report

    build_report(df, Path(a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
