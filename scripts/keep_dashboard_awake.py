"""Open the public dashboard in a real (headless) browser so Streamlit Community Cloud keeps it awake.

Streamlit puts a free app to sleep after a stretch without visitors; the next visitor then sees
"This app has gone to sleep due to inactivity" and has to wait for it to start. A plain HTTP
request does not count as a visit (the app runs over a websocket), so this opens the page in
Chromium, presses the wake-up button if the app is already asleep, and waits until the app has
drawn its first page, then checks that the page shows its title and no error box. Run by .github/workflows/keep_dashboard_awake.yml every few hours.
"""

from __future__ import annotations

import sys

from playwright.sync_api import TimeoutError as PlaywrightTimeout
from playwright.sync_api import sync_playwright

URL = "https://agentweather-m-hassan.streamlit.app/"
WAKE_BUTTON = "Yes, get this app back up!"


def main(url: str = URL) -> int:
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(url, wait_until="domcontentloaded", timeout=120_000)
        page.wait_for_timeout(10_000)
        button = page.get_by_role("button", name=WAKE_BUTTON)
        if button.count():
            print("App was asleep: pressing the wake-up button")
            button.first.click()
        else:
            print("App was awake")
        # The app itself runs in an iframe on *.streamlit.app; wait for its first page to render.
        try:
            frame = page.frame_locator("iframe[title='streamlitApp']")
            frame.locator("[data-testid='stApp']").first.wait_for(timeout=240_000)
            frame.locator("h1").first.wait_for(timeout=180_000)   # the page's title: data was read
            page.wait_for_timeout(5_000)
            errors = frame.locator("[data-testid='stException']").count()
            print(f"Dashboard loaded: '{frame.locator('h1').first.inner_text()}'"
                  + (f", {errors} error box(es) on the page" if errors else ""))
            ok = errors == 0
        except PlaywrightTimeout:
            print("Dashboard did not finish loading within the time limit")
            ok = False
        page.screenshot(path="dashboard.png", full_page=True)
        browser.close()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
