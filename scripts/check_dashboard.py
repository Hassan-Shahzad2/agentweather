"""Run every dashboard page without a browser and fail if one raises an error.

    python scripts/check_dashboard.py                 # reads the Feature Store (needs HOPSWORKS_API_KEY)
    AW_DASHBOARD_SOURCE=local python scripts/check_dashboard.py   # local test data
"""

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "app")]
PAGES = ["forecast", "report", "alerts", "agents", "monitoring", "insights"]


def main() -> int:
    failed = 0
    for page in PAGES:
        at = AppTest.from_file(str(ROOT / "app" / "sections" / f"{page}.py"), default_timeout=300).run()
        errors = [e.value for e in at.exception]
        shown = [m.value for m in (*at.error, *at.warning, *at.success, *at.info)]
        print(f"{page:<11} {'ERROR' if errors else 'ok':<6} titles={[t.value for t in at.title]} "
              f"messages={[s[:70] for s in shown][:4]}")
        for e in errors:
            print("   ", str(e)[:500])
        failed += bool(errors)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
