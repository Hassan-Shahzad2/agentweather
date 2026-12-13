"""List the Hopsworks jobs and their latest run, to check that writes start no paid job.

    python -m scripts.list_hopsworks_jobs            # every job with its latest execution
    python -m scripts.list_hopsworks_jobs --since-minutes 60   # fail if any job ran in that window
    python -m scripts.list_hopsworks_jobs --since-minutes 60 --match "raw_observations_4|weather_"
"""

from __future__ import annotations

import argparse
import re
import sys

import pandas as pd

from src.features.store import HopsworksStore


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--since-minutes", type=int, default=None)
    p.add_argument("--match", default=None, help="only jobs whose name matches this regex")
    a = p.parse_args()
    store = HopsworksStore()
    _ = store.fs  # logs in
    jobs = store._project.get_job_api().get_jobs()
    cutoff = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=a.since_minutes)
              if a.since_minutes else None)
    recent = []
    for job in sorted(jobs, key=lambda j: j.name):
        if a.match and not re.search(a.match, job.name):
            continue
        runs = job.get_executions() or []
        last = max(runs, key=lambda e: str(e.submission_time)) if runs else None
        when = pd.Timestamp(last.submission_time, tz="UTC") if last else None
        if when is not None and when.tzinfo is None:
            when = when.tz_localize("UTC")
        flag = ""
        if cutoff is not None and when is not None and when >= cutoff:
            recent.append(job.name)
            flag = "  <-- ran in the window"
        print(f"{job.name}: {len(runs)} runs, last {when} {last.final_status if last else ''}{flag}")
    if cutoff is not None:
        print(f"Jobs run in the last {a.since_minutes} min: {recent or 'none'}")
        return 1 if recent else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
