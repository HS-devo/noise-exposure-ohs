"""Headless Chromium E2E tests for the interactive OHS Noise Exposure Dashboard."""

from __future__ import annotations

from functools import partial
from http.server import ThreadingHTTPServer
import re
import threading

from playwright.sync_api import sync_playwright
import pytest

from noise_exposure.config import DASHBOARD_DIR, PROJECT_ROOT
from noise_exposure.serve import DashboardHTTPRequestHandler


def _launch_chromium(playwright, tmp_path):
    return playwright.chromium.launch(
        headless=True,
        args=[
            "--disable-logging",
            f"--log-file={tmp_path / 'chromium.log'}",
        ],
    )


@pytest.fixture(scope="module")
def dashboard_server_url():
    """Serve dashboard/ over an ephemeral localhost port using stdlib HTTP server."""
    dash_dir = (PROJECT_ROOT / DASHBOARD_DIR).resolve()
    handler = partial(DashboardHTTPRequestHandler, directory=str(dash_dir))
    ThreadingHTTPServer.allow_reuse_address = True
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _attach_error_collectors(page):
    console_errors: list[str] = []
    page_errors: list[str] = []
    failed_requests: list[str] = []
    bad_responses: list[str] = []

    page.on(
        "console",
        lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
    )
    page.on("pageerror", lambda err: page_errors.append(str(err)))
    page.on(
        "requestfailed",
        lambda req: failed_requests.append(f"{req.method} {req.url}: {req.failure}"),
    )
    page.on(
        "response",
        lambda res: bad_responses.append(f"{res.status} {res.url}") if res.status >= 400 else None,
    )
    return console_errors, page_errors, failed_requests, bad_responses


def _assert_no_runtime_errors(console_errors, page_errors, failed_requests, bad_responses):
    assert not console_errors, f"Console errors detected: {console_errors}"
    assert not page_errors, f"Uncaught page errors detected: {page_errors}"
    assert not failed_requests, f"Failed network requests detected: {failed_requests}"
    assert not bad_responses, f"HTTP >= 400 responses detected: {bad_responses}"


def _assert_svg_non_empty(locator, label: str):
    locator.wait_for(state="visible", timeout=5000)
    box = locator.bounding_box()
    assert box is not None, f"SVG bounding box is None for {label}"
    assert box["width"] > 100 and box["height"] > 30, f"Degenerate SVG size for {label}: {box}"


def test_dashboard_desktop_all_tabs_filters_and_predictor(dashboard_server_url, tmp_path):
    """Walk all 4 tabs, test Explorer filters/reset, and verify all 4 presets + models in Tab 3."""
    with sync_playwright() as p:
        browser = _launch_chromium(p, tmp_path)
        try:
            context = browser.new_context(viewport={"width": 1280, "height": 800})
            page = context.new_page()
            collectors = _attach_error_collectors(page)

            page.goto(dashboard_server_url, wait_until="networkidle")

            # Tab 1: Overview
            page.locator("#overview-histogram svg").wait_for(state="visible")
            assert "1,479" in page.locator("#overview-kpis").inner_text()
            assert page.locator("#site-header").is_visible()
            assert page.locator("#status-banner").is_hidden()
            _assert_svg_non_empty(page.locator("#overview-histogram svg"), "overview histogram")

            # Tab 2: Exposure Risk Explorer
            page.locator("#btn-tab-explorer").click()
            assert page.locator("#panel-explorer").is_visible()
            _assert_svg_non_empty(page.locator("#explorer-sector-chart svg"), "explorer sector chart")
            _assert_svg_non_empty(page.locator("#explorer-noise-type-chart svg"), "explorer noise type chart")

            initial_count_text = page.locator("#explorer-table-count").inner_text()
            assert "1,479 samples" in initial_count_text.lower()

            page.select_option("#filter-nora", "Manufacturing")
            page.select_option("#filter-noise-type", "C")
            page.fill("#filter-search", "press")

            filtered_count_text = page.locator("#explorer-table-count").inner_text()
            assert filtered_count_text != initial_count_text
            assert "1,479 samples" not in filtered_count_text.lower()

            page.locator("#btn-reset-filters").click()
            assert page.locator("#explorer-table-count").inner_text() == initial_count_text

            # Tab 3: Predictive Estimator & Auditable Decision Path
            page.locator("#btn-tab-predictor").click()
            assert page.locator("#panel-predictor").is_visible()

            preset_buttons = page.locator("#preset-buttons .btn-preset")
            assert preset_buttons.count() == 4
            for idx in range(4):
                preset_buttons.nth(idx).click()
                cls_text = page.locator("#classification-output").inner_text().lower()
                reg_text = page.locator("#regression-output").inner_text().lower()
                assert "dba" in reg_text
                assert ("safe" in cls_text) or ("not safe" in cls_text)
                assert page.locator("#regression-output .tier-badge").is_visible()
                _assert_svg_non_empty(page.locator("#rf-range-svg svg"), f"rf gauge preset {idx}")
                assert page.locator("#decision-path-output .path-step").count() >= 2

            for model_key in ("enhanced_depth5", "enhanced_depth7", "baseline_depth7", "regression_forest"):
                page.select_option("#pred-model", model_key)
                assert page.locator("#decision-path-output .path-step").count() >= 2
                tag_text = page.locator("#cls-model-tag").inner_text().strip().lower()
                if model_key == "regression_forest":
                    assert "companion" in tag_text
                    assert page.locator("#decision-path-output .rf-summary-panel").is_visible()
                else:
                    assert tag_text == model_key

            # Tab 4: Model Validation & Explainability
            page.locator("#btn-tab-validation").click()
            assert page.locator("#panel-validation").is_visible()
            _assert_svg_non_empty(page.locator("#validation-depth-sweep svg"), "depth sweep chart")
            _assert_svg_non_empty(page.locator("#validation-chi-square svg"), "chi-square chart")
            _assert_svg_non_empty(page.locator("#validation-roc-chart svg"), "roc comparison chart")
            _assert_svg_non_empty(page.locator("#validation-reg-scatter svg"), "regression scatter chart")
            assert page.locator("#validation-confusion-matrices .cm-card").count() == 3

            # Tab 5: Reference & Dataset Attribution
            page.locator("#btn-tab-reference").click()
            assert page.locator("#panel-reference").is_visible()
            assert "87ea-ip25" in page.locator("#panel-reference").inner_text()

            _assert_no_runtime_errors(*collectors)
        finally:
            browser.close()
            debug_log = PROJECT_ROOT / "debug.log"
            if debug_log.exists():
                debug_log.unlink()


def test_dashboard_trailing_space_activity_js_python_parity(dashboard_server_url, tmp_path):
    """Regression test: JS inference matches Python on trailing-space activity 'Production '."""
    with sync_playwright() as p:
        browser = _launch_chromium(p, tmp_path)
        try:
            context = browser.new_context(viewport={"width": 1280, "height": 800})
            page = context.new_page()
            collectors = _attach_error_collectors(page)

            page.goto(dashboard_server_url, wait_until="networkidle")
            page.locator("#btn-tab-predictor").click()

            page.fill("#pred-naics", "221111")
            page.fill("#pred-job", "laborer")
            page.fill("#pred-activity", "Production ")
            page.select_option("#pred-noise-type", "C")
            page.select_option("#pred-model", "enhanced_depth5")
            page.locator("#btn-run-prediction").click()

            # Activity encoder chip must match exact key (82.02), not global mean fallback
            encoded_text = page.locator("#encoded-vector-strip").inner_text()
            assert "Noise-generating activities: 82.02 (matched)" in encoded_text

            # Classification must match Python enhanced_depth5: Safe (<85 dBA), P(Not Safe) = 0.0%
            cls_badge = page.locator("#classification-output .tier-badge").inner_text().strip()
            assert cls_badge.lower() == "safe (<85 dba)"
            cls_text = page.locator("#classification-output").inner_text()
            assert "0.0%" in cls_text

            # Continuous RF prediction must match Python (~81.48 dBA -> 81.5 dBA)
            reg_val_text = page.locator("#regression-output .result-big-value").inner_text()
            m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*dBA", reg_val_text, flags=re.IGNORECASE)
            assert m is not None, f"Unexpected RF output text: {reg_val_text}"
            assert float(m.group(1)) == pytest.approx(81.5, abs=0.1)

            # Tab 5: Reference & Dataset Attribution
            page.locator("#btn-tab-reference").click()
            assert page.locator("#panel-reference").is_visible()
            assert "87ea-ip25" in page.locator("#panel-reference").inner_text()

            _assert_no_runtime_errors(*collectors)
        finally:
            browser.close()
            debug_log = PROJECT_ROOT / "debug.log"
            if debug_log.exists():
                debug_log.unlink()


def test_dashboard_mobile_and_embed_modes(dashboard_server_url, tmp_path):
    """Verify mobile viewport (390x844) and ?embed=1 header/footer-free mode with zero errors."""
    with sync_playwright() as p:
        browser = _launch_chromium(p, tmp_path)
        try:
            # 1. Mobile viewport (390x844)
            mobile_ctx = browser.new_context(viewport={"width": 390, "height": 844})
            m_page = mobile_ctx.new_page()
            m_collectors = _attach_error_collectors(m_page)
            m_page.goto(dashboard_server_url, wait_until="networkidle")
            _assert_svg_non_empty(m_page.locator("#overview-histogram svg"), "mobile overview histogram")
            assert "1,479" in m_page.locator("#overview-kpis").inner_text()
            m_page.locator("#btn-tab-predictor").click()
            assert m_page.locator("#decision-path-output .path-step").count() >= 2
            _assert_no_runtime_errors(*m_collectors)
            mobile_ctx.close()

            # 2. Embed mode (?embed=1)
            embed_ctx = browser.new_context(viewport={"width": 1280, "height": 800})
            e_page = embed_ctx.new_page()
            e_collectors = _attach_error_collectors(e_page)
            e_page.goto(f"{dashboard_server_url}/?embed=1", wait_until="networkidle")
            assert e_page.locator("html.embed-mode").count() == 1
            assert e_page.locator("#site-header").is_hidden()
            assert e_page.locator(".tab-nav-wrapper").is_visible()
            _assert_svg_non_empty(e_page.locator("#overview-histogram svg"), "embed overview histogram")
            assert "1,479" in e_page.locator("#overview-kpis").inner_text()
            _assert_no_runtime_errors(*e_collectors)
            embed_ctx.close()
        finally:
            browser.close()
            debug_log = PROJECT_ROOT / "debug.log"
            if debug_log.exists():
                debug_log.unlink()
