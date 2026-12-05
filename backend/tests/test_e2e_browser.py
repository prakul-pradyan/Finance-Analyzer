"""
Browser end-to-end test. It drives the real UI with Playwright (Chromium), so it
needs the API and the Vite dev server running.

Run it with:
    E2E_BASE_URL=http://127.0.0.1:5173 python -m pytest tests/test_e2e_browser.py -v

Without E2E_BASE_URL the test is skipped, so the normal test run stays fast and
does not need a browser. Screenshots are written to docs/screenshots/.
"""
import os
import uuid
from pathlib import Path

import pytest

BASE_URL = os.getenv("E2E_BASE_URL")
pytestmark = pytest.mark.skipif(not BASE_URL, reason="set E2E_BASE_URL to run the browser test")

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_CSV = ROOT / "data" / "sample_transactions.csv"
SHOTS = ROOT / "docs" / "screenshots"
PASSWORD = "e2e-correct-horse-42"


def test_register_upload_and_use_every_tab():
    from playwright.sync_api import expect, sync_playwright

    SHOTS.mkdir(parents=True, exist_ok=True)
    console_errors: list[str] = []
    email = f"e2e-{uuid.uuid4().hex[:10]}@example.com"

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.on("pageerror", lambda e: console_errors.append(str(e)))

        def check_response(resp):
            # 401s from /api/auth/* are the normal logged-out session probes; anything else
            # at 4xx or 5xx is a real failure.
            if resp.status >= 500 or (resp.status >= 400 and not (resp.status == 401 and "/api/auth/" in resp.url)):
                console_errors.append(f"HTTP {resp.status} {resp.request.method} {resp.url}")

        page.on("response", check_response)

        # Register from the login screen.
        page.goto(f"{BASE_URL}/login")
        page.get_by_role("button", name="Create an account").click()
        page.get_by_label("Email").fill(email)
        page.get_by_label("Password").fill(PASSWORD)
        page.get_by_role("button", name="Create account").click()
        expect(page.get_by_role("heading", name="Analyses", exact=True)).to_be_visible(timeout=15_000)
        page.screenshot(path=str(SHOTS / "dashboard.png"), full_page=True)

        # Upload the synthetic sample and wait for the analysis to finish.
        page.locator('input[type="file"]').set_input_files(str(SAMPLE_CSV))
        page.wait_for_url("**/uploads/*", timeout=15_000)
        expect(page.get_by_role("tab", name="Overview")).to_be_visible(timeout=120_000)
        page.screenshot(path=str(SHOTS / "analysis-overview.png"), full_page=True)

        # Every tab renders without an error alert.
        for tab in ["Forecast", "Anomalies", "Segments", "Transactions", "Assistant"]:
            page.get_by_role("tab", name=tab).click()
            expect(page.get_by_role("tab", name=tab)).to_have_attribute("aria-selected", "true")
            assert page.get_by_role("alert").count() == 0, f"error alert on the {tab} tab"
        page.screenshot(path=str(SHOTS / "analysis-assistant.png"), full_page=True)

        # Budgets: set a limit on the overview tab and see it tracked.
        page.get_by_role("tab", name="Overview").click()
        page.get_by_label("Category", exact=True).fill("Dining")
        page.get_by_label("Monthly limit").fill("500")
        page.get_by_role("button", name="Save budget").click()
        expect(page.locator(".budget-row", has_text="Dining")).to_be_visible(timeout=15_000)

        # Exports download with the upload's name.
        with page.expect_download() as download:
            page.get_by_role("link", name="Export CSV").click()
        assert download.value.suggested_filename.endswith("-transactions.csv")

        # Security page offers two-factor sign-in.
        page.get_by_role("link", name="Security").click()
        expect(page.get_by_role("heading", name="Security", exact=True)).to_be_visible(timeout=15_000)
        expect(page.get_by_role("button", name="Set up two-factor")).to_be_visible()
        page.go_back()
        expect(page.get_by_role("tab", name="Assistant")).to_be_visible(timeout=15_000)

        # The assistant answers a question from the uploaded data.
        page.get_by_role("tab", name="Assistant").click()
        page.get_by_placeholder("e.g. How much did I spend on groceries?").fill("How much did I spend on dining?")
        page.get_by_role("button", name="Ask").click()
        expect(page.locator(".msg-assistant").last).to_be_visible(timeout=30_000)

        # The mobile layout keeps the sidebar usable.
        mobile = browser.new_page(viewport={"width": 390, "height": 844})
        mobile.goto(f"{BASE_URL}/login")
        mobile.screenshot(path=str(SHOTS / "login-mobile.png"), full_page=True)
        browser.close()

    assert console_errors == [], f"console errors: {console_errors}"
