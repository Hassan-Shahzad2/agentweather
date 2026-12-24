"""What the Drift Agent does when drift crosses a threshold (brief §6):

1. Alert the team: a GitHub issue in this repository (GitHub emails the owner). While an issue
   with the same title is still open, the agent does not open another one: the drift is
   already reported, and a new issue every hour would only flood the owner's inbox. Closing
   the issue re-arms the alert.
2. Start an extra training run: workflow_dispatch of .github/workflows/train.yml. Events
   created with the default GITHUB_TOKEN don't start workflows, except workflow_dispatch and
   repository_dispatch, so this works from inside GitHub Actions.

Cooldown: at most one drift-triggered retraining per 24 hours (read from the drift log), so a
drifting week cannot start a retraining storm. Outside GitHub Actions (no GITHUB_TOKEN) or
with dry_run, nothing is sent and the action says so.
"""

from __future__ import annotations

import os

import pandas as pd
import requests

COOLDOWN_S = 24 * 3600
WORKFLOW = "train.yml"
API = "https://api.github.com"


def in_cooldown(drift_log: pd.DataFrame, now_ts: int, cooldown_s: int = COOLDOWN_S) -> bool:
    if drift_log is None or drift_log.empty or "action_taken" not in drift_log:
        return False
    recent = drift_log[drift_log["run_ts"] > now_ts - cooldown_s]
    return bool(recent["action_taken"].astype(str).str.contains("retraining started").any())


def _github():
    token, repo = os.getenv("GITHUB_TOKEN", ""), os.getenv("GITHUB_REPOSITORY", "")
    if not token or not repo:
        return None
    s = requests.Session()
    s.headers.update({"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                      "X-GitHub-Api-Version": "2022-11-28"})
    return s, repo


def open_issue_number(session, repo: str, title: str) -> int | None:
    """Number of an open drift issue with this exact title, or None (also on any API error)."""
    try:
        r = session.get(f"{API}/repos/{repo}/issues", params={"labels": "drift", "state": "open",
                                                              "per_page": 100}, timeout=30)
        if r.status_code != 200:
            return None
        for issue in r.json():
            if issue.get("title") == title and "pull_request" not in issue:
                return issue.get("number")
    except (requests.RequestException, ValueError):
        return None
    return None


def issue_text(events: list[dict], run_id: str) -> tuple[str, str]:
    names = ", ".join(sorted({f"{e['metric']} ({e['drift_type']})" for e in events}))
    lines = "\n".join(f"| {e['metric']} | {e['drift_type']} | {e['score']:.2f} | {e['threshold']} | {e['n']} |"
                      for e in events)
    body = (f"The Drift Agent found drift in run `{run_id}`.\n\n| Metric | Type | Score | Threshold | Hours |\n"
            f"|---|---|---|---|---|\n{lines}\n\nData drift score: median |z| of the key features' 7-day "
            "mean against the same season in the training years. Model drift score: 7-day MAE of the "
            "+24 h forecasts divided by the validation MAE.\n\nAn extra training run was requested "
            "(unless a drift-triggered run already started in the last 24 hours). See docs/drift.md.")
    return f"Drift detected: {names}", body


def act(events: list[dict], drift_log: pd.DataFrame, run_id: str, now_ts: int, dry_run: bool = False,
        github=_github) -> str:
    """Returns the action text stored in the drift log for the drifted checks."""
    if not events:
        return "none"
    if dry_run:
        return "dry run: no issue, no retraining"
    gh = github()
    if gh is None:
        return "not on GitHub Actions: no issue, no retraining"
    session, repo = gh
    done = []
    title, body = issue_text(events, run_id)
    existing = open_issue_number(session, repo, title)
    if existing is not None:
        done.append(f"team already alerted (issue #{existing} still open)")
    else:
        r = session.post(f"{API}/repos/{repo}/issues", json={"title": title, "body": body, "labels": ["drift"]},
                         timeout=30)
        done.append(f"team alerted (issue #{r.json().get('number')})" if r.status_code == 201
                    else f"issue failed (HTTP {r.status_code})")
    if in_cooldown(drift_log, now_ts):
        done.append("retraining skipped (cooldown: one drift retrain per 24 h)")
    else:
        r = session.post(f"{API}/repos/{repo}/actions/workflows/{WORKFLOW}/dispatches", json={"ref": "main"}, timeout=30)
        done.append("retraining started" if r.status_code == 204 else f"retraining request failed (HTTP {r.status_code})")
    return "; ".join(done)
