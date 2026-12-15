"""
Keep the free Streamlit Community Cloud demo awake and warm.

Community Cloud puts an app to sleep after a period without visitors, and
the next visitor then waits about a minute for it to wake. Only a real
browser session counts as a visit, so this opens the app in headless
Chromium, presses the wake-up button if the app is asleep, and waits until
the Citewise UI has rendered. Run on a schedule by
.github/workflows/keep-awake.yml.

    python deploy/keep_awake.py [url]
"""

import sys

from playwright.sync_api import TimeoutError as PlaywrightTimeout
from playwright.sync_api import sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "https://citewise-rag.streamlit.app"
WAKE_BUTTON = "Yes, get this app back up"
READY_TEXT = "Ask your documents"


def main() -> int:
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(f"{URL}/?ws=keepawake", wait_until="domcontentloaded", timeout=120_000)

        try:
            page.get_by_role("button", name=WAKE_BUTTON).click(timeout=15_000)
            print("App was asleep: wake-up requested")
        except PlaywrightTimeout:
            print("App was awake")

        # The app renders inside an iframe on *.streamlit.app.
        for _ in range(60):  # up to ~5 minutes for a cold start
            for frame in page.frames:
                try:
                    if frame.get_by_text(READY_TEXT).count():
                        print("Citewise UI is up")
                        browser.close()
                        return 0
                except Exception:
                    pass
            page.wait_for_timeout(5_000)

        print("Citewise UI did not appear in time")
        browser.close()
        return 1


if __name__ == "__main__":
    sys.exit(main())
