import json
import base64
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from literature.web_observer import (
    LITERATURE_REVIEW_SCRIPT,
    PaperAccessPreflightService,
    browser_capture_attempt_urls,
    browser_navigation_retry_needed,
    capture_live_browser_pdf_response,
    capture_queued_literature_pdfs,
    final_queued_literature_events,
    decoded_cdp_response_body,
    launch_observed_browser_context,
    matched_item_for_live_pdf_response,
    observed_browser_profile_root,
    paper_access_payload_urls,
    scholarly_pdf_links_from_html,
)


class BrowserLiteratureQueueTests(unittest.TestCase):
    class FakeChromium:
        def __init__(self, failures=None):
            self.failures = list(failures or [])
            self.calls = []

        def launch_persistent_context(self, profile, **options):
            self.calls.append((profile, options))
            if self.failures:
                failure = self.failures.pop(0)
                if failure is not None:
                    raise failure
            return {"profile": profile, "options": options}

    class FakePlaywright:
        def __init__(self, chromium):
            self.chromium = chromium

    class FakeResponse:
        def __init__(
            self,
            data: bytes,
            *,
            status: int = 200,
            content_type: str = "application/pdf",
            url: str = "",
            request=None,
        ):
            self._data = data
            self.status = status
            self.headers = {"content-type": content_type}
            self.url = url
            self.request = request
            self.disposed = False

        def body(self) -> bytes:
            return self._data

        def dispose(self) -> None:
            self.disposed = True

    class FakeRequest:
        def __init__(self, responses):
            self.responses = list(responses)
            self.urls = []

        def get(self, url, **_kwargs):
            self.urls.append(url)
            return self.responses.pop(0)

    class FakeBrowserRequest:
        def __init__(self, url: str, redirected_from=None):
            self.url = url
            self.redirected_from = redirected_from

    class FakeContext:
        def __init__(self, responses):
            self.request = BrowserLiteratureQueueTests.FakeRequest(responses)

    @staticmethod
    def write_events(path: Path, events: list[dict]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "".join(json.dumps(event) + "\n" for event in events),
            encoding="utf-8",
        )

    def test_import_button_is_a_reversible_queue_toggle(self) -> None:
        self.assertIn('decision: "remove_from_queue"', LITERATURE_REVIEW_SCRIPT)
        self.assertIn('"Remove from queue"', LITERATURE_REVIEW_SCRIPT)
        self.assertIn("Remove this paper from the Zotero queue", LITERATURE_REVIEW_SCRIPT)
        self.assertNotIn('button.textContent = "Queued for Zotero"', LITERATURE_REVIEW_SCRIPT)

    def test_finish_search_shows_live_pdf_progress_overlay(self) -> None:
        self.assertIn("collab-lit-pdf-progress-overlay", LITERATURE_REVIEW_SCRIPT)
        self.assertIn("collab-lit-pdf-progress-bar", LITERATURE_REVIEW_SCRIPT)
        self.assertIn("window.collabUpdatePdfDownloadProgress", LITERATURE_REVIEW_SCRIPT)
        self.assertIn("Preparing selected PDFs", LITERATURE_REVIEW_SCRIPT)
        self.assertIn("Downloaded files will be validated", LITERATURE_REVIEW_SCRIPT)

    def test_scholar_search_starts_with_pdf_access_explanation(self) -> None:
        self.assertIn(
            "window.__collabLiteratureReviewInstallScheduled",
            LITERATURE_REVIEW_SCRIPT,
        )
        self.assertIn(
            'document.addEventListener("DOMContentLoaded", installLiteratureReview, { once: true })',
            LITERATURE_REVIEW_SCRIPT,
        )
        self.assertIn("function installSearchIntroOverlay()", LITERATURE_REVIEW_SCRIPT)
        self.assertIn('id="collab-lit-start-searching"', LITERATURE_REVIEW_SCRIPT)
        self.assertIn("View search results", LITERATURE_REVIEW_SCRIPT)
        self.assertNotIn("Yellow result: Agent access limited", LITERATURE_REVIEW_SCRIPT)
        self.assertIn("Queue papers from Scholar.", LITERATURE_REVIEW_SCRIPT)
        self.assertIn("return to the Scholar results", LITERATURE_REVIEW_SCRIPT)
        self.assertIn("First, click the paper's [PDF] link", LITERATURE_REVIEW_SCRIPT)
        self.assertIn("Then return to the Scholar results", LITERATURE_REVIEW_SCRIPT)
        self.assertIn(
            "increases the chance that the paper can be downloaded and imported into Zotero successfully",
            LITERATURE_REVIEW_SCRIPT,
        )
        self.assertIn("Skip papers without accessible PDFs.", LITERATURE_REVIEW_SCRIPT)
        self.assertIn("If a paper has no [PDF] link", LITERATURE_REVIEW_SCRIPT)
        self.assertIn("do not add it to the queue", LITERATURE_REVIEW_SCRIPT)
        self.assertIn("The system will not be able to download that paper", LITERATURE_REVIEW_SCRIPT)
        self.assertNotIn("#fff9d6", LITERATURE_REVIEW_SCRIPT)
        self.assertNotIn("#eab308", LITERATURE_REVIEW_SCRIPT)
        self.assertIn('const key = "collab-lit-search-intro-seen"', LITERATURE_REVIEW_SCRIPT)
        self.assertIn("sessionStorage.setItem(key, \"seen\")", LITERATURE_REVIEW_SCRIPT)
        self.assertNotIn("collab-lit-panel", LITERATURE_REVIEW_SCRIPT)
        self.assertNotIn("Identifying paper", LITERATURE_REVIEW_SCRIPT)
        self.assertNotIn("Paper identity unavailable", LITERATURE_REVIEW_SCRIPT)
        self.assertNotIn("collabGetLiteratureCandidate", LITERATURE_REVIEW_SCRIPT)
        self.assertNotIn("collabReportVisiblePdf", LITERATURE_REVIEW_SCRIPT)

    def test_queue_state_is_restored_after_page_refresh(self) -> None:
        self.assertIn("collabUpdateLiteratureQueue", LITERATURE_REVIEW_SCRIPT)
        self.assertIn("collabGetLiteratureQueue", LITERATURE_REVIEW_SCRIPT)
        self.assertIn("function restoreQueueState()", LITERATURE_REVIEW_SCRIPT)
        self.assertIn("restoreQueueState();", LITERATURE_REVIEW_SCRIPT)
        self.assertIn(
            "Boolean(window.__collabLiteratureQueue[hrefKey])",
            LITERATURE_REVIEW_SCRIPT,
        )
        self.assertIn(
            'item.access_status === "no_access"',
            LITERATURE_REVIEW_SCRIPT,
        )

    def test_injected_controls_do_not_change_paper_identity_on_revisit(self) -> None:
        self.assertIn("function stableNearbyText(container)", LITERATURE_REVIEW_SCRIPT)
        self.assertIn("const primary = primaryPaperAnchor(result)", LITERATURE_REVIEW_SCRIPT)
        self.assertIn(
            'clean.querySelectorAll("[data-collab-lit-href], .collab-lit-no-access-badge',
            LITERATURE_REVIEW_SCRIPT,
        )
        self.assertIn("const nearbyText = stableNearbyText(container)", LITERATURE_REVIEW_SCRIPT)

    def test_observed_browser_prefers_installed_chrome_with_dedicated_profile(self) -> None:
        chromium = self.FakeChromium()
        with tempfile.TemporaryDirectory() as temporary:
            profile_root = Path(temporary) / "observed"
            context, runtime = launch_observed_browser_context(
                self.FakePlaywright(chromium),
                profile_root,
                session_id="LE-test-search",
            )

        self.assertEqual(runtime["runtime"], "google_chrome")
        self.assertFalse(runtime["fallback"])
        self.assertEqual(context["options"]["channel"], "chrome")
        self.assertTrue(context["options"]["no_viewport"])
        self.assertIn("google-chrome-sessions", context["profile"])
        self.assertTrue(context["profile"].endswith("LE-test-search"))
        self.assertIn("--new-window", context["options"]["args"])
        self.assertIn(
            "--disable-blink-features=AutomationControlled",
            context["options"]["args"],
        )
        self.assertEqual(context["options"]["ignore_default_args"], ["--enable-automation"])

    def test_pdf_click_registers_page_provenance_before_navigation(self) -> None:
        self.assertIn("function registerPdfVisit(anchor, opened = false)", LITERATURE_REVIEW_SCRIPT)
        self.assertIn("collabRegisterLiteraturePdfVisit", LITERATURE_REVIEW_SCRIPT)
        self.assertIn("registerPdfVisit(anchor, event.type", LITERATURE_REVIEW_SCRIPT)
        self.assertIn('document.addEventListener("pointerdown", registerPdfVisitFromEvent, true)', LITERATURE_REVIEW_SCRIPT)

    def test_chrome_verified_pdf_can_clear_a_search_result_access_warning(self) -> None:
        self.assertIn("window.collabMarkPdfAccessVerified", LITERATURE_REVIEW_SCRIPT)
        self.assertIn('container.dataset.collabAccessStatus = "resolvable"', LITERATURE_REVIEW_SCRIPT)
        self.assertIn("markNoAccessResult(container, false)", LITERATURE_REVIEW_SCRIPT)
        self.assertIn("candidate_urls", LITERATURE_REVIEW_SCRIPT)

    def test_returning_to_search_rechecks_only_unresolved_access_states(self) -> None:
        self.assertIn("function refreshUncertainSearchAccess()", LITERATURE_REVIEW_SCRIPT)
        self.assertIn(
            'container.dataset.collabAccessStatus === "resolvable"',
            LITERATURE_REVIEW_SCRIPT,
        )
        self.assertIn(
            "scheduleAccessPreflight(container, anchor, true)",
            LITERATURE_REVIEW_SCRIPT,
        )
        self.assertIn("preserveVisibleState", LITERATURE_REVIEW_SCRIPT)
        refresh_body = LITERATURE_REVIEW_SCRIPT.split(
            "function refreshUncertainSearchAccess()", 1
        )[1].split("  installSearchResultButtons();", 1)[0]
        self.assertNotIn('container.dataset.collabAccessStatus = ""', refresh_body)
        self.assertIn("refreshUncertainSearchAccess();", LITERATURE_REVIEW_SCRIPT)

    def test_observed_browser_does_not_fallback_when_google_chrome_is_unavailable(self) -> None:
        chromium = self.FakeChromium(
            failures=[RuntimeError("Chrome executable does not exist")]
        )
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(RuntimeError, "no longer falls back"):
                launch_observed_browser_context(
                    self.FakePlaywright(chromium),
                    Path(temporary),
                )

        self.assertEqual(len(chromium.calls), 1)

    def test_observed_browser_retries_a_locked_profile_with_a_fresh_directory(self) -> None:
        chromium = self.FakeChromium(
            failures=[RuntimeError("user data directory is already in use"), None]
        )
        with tempfile.TemporaryDirectory() as temporary:
            context, runtime = launch_observed_browser_context(
                self.FakePlaywright(chromium),
                Path(temporary),
                session_id="LE-locked",
            )

        self.assertEqual(len(chromium.calls), 2)
        self.assertIn("-retry-", context["profile"])
        self.assertEqual(runtime["profile"], context["profile"])

    def test_default_observed_profile_is_scoped_to_browser_runtime_data(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "web" / "web-session.jsonl"
            profile = observed_browser_profile_root(output)

        self.assertEqual(profile, (output.parent / "observed-browser-profile").resolve())

    def test_search_can_finish_without_manually_quitting_chrome(self) -> None:
        self.assertIn("collabFinishLiteratureSearch", LITERATURE_REVIEW_SCRIPT)
        self.assertIn('id="collab-lit-finish-search"', LITERATURE_REVIEW_SCRIPT)
        self.assertIn("Finishing search...", LITERATURE_REVIEW_SCRIPT)

    def test_search_results_support_direct_and_resolvable_papers(self) -> None:
        self.assertIn("function primaryPaperAnchor(container)", LITERATURE_REVIEW_SCRIPT)
        self.assertIn("function preferredQueueAnchor(container)", LITERATURE_REVIEW_SCRIPT)
        self.assertIn("direct_pdf_count: directPdf", LITERATURE_REVIEW_SCRIPT)
        self.assertIn("resolvable_count: resolvable", LITERATURE_REVIEW_SCRIPT)
        self.assertIn("result_links: resultLinksForContainer(container)", LITERATURE_REVIEW_SCRIPT)

    def test_direct_pdf_link_still_runs_identity_aware_access_preflight(self) -> None:
        service = PaperAccessPreflightService(max_workers=1)
        payload = {
            "paper_title": "Blocked Direct PDF",
            "href": "https://researchgate.net/paper.pdf",
            "nearbyText": "Blocked Direct PDF Yifang Wang - CHI, 2026",
            "direct_pdf_link": True,
        }
        try:
            with patch(
                "literature.paper_pdf_recovery.preflight_pdf_access",
                return_value={"status": "unknown", "reason": "direct link returned 403"},
            ) as preflight:
                result = service.check(payload)
                for _ in range(20):
                    if result["status"] != "checking":
                        break
                    time.sleep(0.01)
                    result = service.check(payload)
        finally:
            service.close()

        self.assertEqual(result["status"], "unknown")
        preflight.assert_called_once()

    def test_search_results_hide_only_jointly_confirmed_no_pdf_papers(self) -> None:
        self.assertIn("collabCheckPaperAccess", LITERATURE_REVIEW_SCRIPT)
        self.assertIn('accessStatus === "confirmed_unavailable"', LITERATURE_REVIEW_SCRIPT)
        self.assertIn("confirmed_unavailable_count: unavailable", LITERATURE_REVIEW_SCRIPT)
        self.assertIn("results whose provided paper URL the Agent cannot access remain visible without highlighting", LITERATURE_REVIEW_SCRIPT)

    def test_no_access_results_keep_metadata_without_visual_blocks(self) -> None:
        self.assertIn("collab-lit-no-access-result", LITERATURE_REVIEW_SCRIPT)
        self.assertNotIn(
            'badge.textContent = "Agent access limited"',
            LITERATURE_REVIEW_SCRIPT,
        )
        self.assertNotIn("open [PDF] to verify", LITERATURE_REVIEW_SCRIPT)
        self.assertIn("markNoAccessResult(container, true)", LITERATURE_REVIEW_SCRIPT)
        self.assertIn("collab-lit-no-access-badge", LITERATURE_REVIEW_SCRIPT)

    def test_search_result_statistics_do_not_create_a_floating_badge(self) -> None:
        self.assertNotIn("function installFilterBadge", LITERATURE_REVIEW_SCRIPT)
        self.assertNotIn('badge.id = "collab-lit-filter-badge"', LITERATURE_REVIEW_SCRIPT)
        self.assertIn('document.getElementById("collab-lit-filter-badge")?.remove()', LITERATURE_REVIEW_SCRIPT)
        self.assertIn('type: "literature_review_filter_stats"', LITERATURE_REVIEW_SCRIPT)

    def test_no_access_count_comes_from_visible_result_metadata(self) -> None:
        self.assertIn("function isActuallyVisible(element)", LITERATURE_REVIEW_SCRIPT)
        self.assertIn(
            'container.dataset.collabManualPdfMayBeNeeded === "1"',
            LITERATURE_REVIEW_SCRIPT,
        )
        self.assertIn("isActuallyVisible(container)", LITERATURE_REVIEW_SCRIPT)
        self.assertIn("no_access_count: noAccess", LITERATURE_REVIEW_SCRIPT)

    def test_queued_no_access_paper_gets_a_persistent_warning(self) -> None:
        self.assertIn("function setQueuedAccessWarning(href, warning, reason)", LITERATURE_REVIEW_SCRIPT)
        self.assertIn('marker.textContent = "Agent access unavailable"', LITERATURE_REVIEW_SCRIPT)
        self.assertIn('access_status: noAccess ? "no_access" : ""', LITERATURE_REVIEW_SCRIPT)
        self.assertIn('item.access_status === "no_access"', LITERATURE_REVIEW_SCRIPT)

    def test_nested_search_result_blocks_are_deduplicated_by_paper(self) -> None:
        self.assertIn("const paperIdentities = new Set();", LITERATURE_REVIEW_SCRIPT)
        self.assertIn("paperIdentities.has(identity)", LITERATURE_REVIEW_SCRIPT)

    def test_title_identity_without_visible_doi_runs_access_preflight(self) -> None:
        service = PaperAccessPreflightService(max_workers=1)
        payload = {
            "paper_title": "Interaction History in Human-AI Workflows",
            "href": "https://publisher.example/paper",
            "nearbyText": (
                "Interaction History in Human-AI Workflows Yifang Wang - CHI, 2026"
            ),
            "direct_pdf_link": False,
        }
        try:
            with patch(
                "literature.paper_pdf_recovery.preflight_pdf_access",
                return_value={
                    "status": "confirmed_unavailable",
                    "reason": "joint negative OA evidence",
                },
            ) as preflight:
                result = service.check(payload)
                for _ in range(20):
                    if result["status"] != "checking":
                        break
                    time.sleep(0.01)
                    result = service.check(payload)
        finally:
            service.close()

        self.assertEqual(result["status"], "confirmed_unavailable")
        self.assertNotIn("doi", preflight.call_args.args[0])

    def test_access_preflight_stops_showing_checking_after_interactive_deadline(self) -> None:
        service = PaperAccessPreflightService(max_workers=1, max_wait_seconds=0.01)
        payload = {
            "paper_title": "Slow Third Party Verification",
            "href": "https://publisher.example/slow-paper",
            "nearbyText": "Slow Third Party Verification A Researcher - CHI, 2026",
        }
        try:
            with patch(
                "literature.paper_pdf_recovery.preflight_pdf_access",
                side_effect=lambda _paper: (time.sleep(0.1) or {"status": "unknown"}),
            ):
                self.assertEqual(service.check(payload)["status"], "checking")
                time.sleep(0.02)
                result = service.check(payload)
        finally:
            service.close()

        self.assertEqual(result["status"], "unknown")
        self.assertIn("interactive time limit", result["reason"])

    def test_default_access_preflight_deadline_is_interactive(self) -> None:
        service = PaperAccessPreflightService(max_workers=1)
        try:
            self.assertEqual(service.max_wait_seconds, 3.5)
        finally:
            service.close()

    def test_final_queue_excludes_removed_paper_and_allows_requeue(self) -> None:
        url = "https://example.org/paper.pdf"
        add = {
            "type": "literature_review_decision",
            "decision": "unread",
            "href": url,
            "paper_title": "Paper",
        }
        remove = {**add, "decision": "remove_from_queue"}
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "sessions" / "search.jsonl"
            self.write_events(output, [add, remove])
            self.assertEqual(final_queued_literature_events(output), [])
            self.write_events(output, [add, remove, add])
            self.assertEqual(len(final_queued_literature_events(output)), 1)

    def test_final_queue_reuses_pdf_url_observed_in_live_browser(self) -> None:
        queued_url = "https://publisher.example/article"
        resolved_url = "https://publisher.example/pdfdirect/article.pdf"
        events = [
            {
                "type": "literature_review_decision",
                "decision": "unread",
                "href": queued_url,
                "paper_title": "Resolved Paper",
            },
            {
                "type": "literature_pdf_access_verified",
                "href": queued_url,
                "resolved_pdf_url": resolved_url,
                "candidate_urls": [queued_url, resolved_url],
            },
        ]
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "sessions" / "search.jsonl"
            self.write_events(output, events)
            queued = final_queued_literature_events(output)

        self.assertEqual(queued[0]["resolved_pdf_url"], resolved_url)
        self.assertIn(resolved_url, queued[0]["candidate_urls"])
        self.assertEqual(browser_capture_attempt_urls(queued[0])[0], resolved_url)

    def test_browser_capture_prefers_live_resolved_url(self) -> None:
        queued_url = "https://publisher.example/doi/pdf/article"
        resolved_url = "https://publisher.example/doi/pdfdirect/article"
        events = [
            {
                "type": "literature_review_decision",
                "decision": "unread",
                "href": queued_url,
                "paper_title": "Publisher Paper",
            },
            {
                "type": "literature_pdf_access_verified",
                "href": queued_url,
                "resolved_pdf_url": resolved_url,
            },
        ]
        context = self.FakeContext(
            [self.FakeResponse(b"%PDF-1.7\n" + b"0" * 128, url=resolved_url)]
        )
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "web" / "sessions" / "search.jsonl"
            self.write_events(output, events)
            result = capture_queued_literature_pdfs(
                context,
                output,
                "LE-resolved",
                include_alternate_recovery=False,
                include_scholar_version_recovery=False,
            )

        self.assertEqual(result["captured"], 1)
        self.assertEqual(context.request.urls, [resolved_url])

    def test_browser_capture_tries_recorded_repository_bitstream_after_landing_page(self) -> None:
        landing_url = "https://repository.example/items/second"
        bitstream_url = "https://repository.example/bitstreams/second/download"
        events = [
            {
                "type": "literature_review_decision",
                "decision": "unread",
                "href": landing_url,
                "paper_title": "Repository Paper",
                "result_links": [
                    {
                        "href": bitstream_url,
                        "text": "[PDF] repository.example",
                        "direct_pdf_link": False,
                    }
                ],
            }
        ]
        context = self.FakeContext(
            [
                self.FakeResponse(
                    b"<html><body>Repository item</body></html>",
                    content_type="text/html",
                    url=landing_url,
                ),
                self.FakeResponse(
                    b"%PDF-1.7\n" + b"0" * 128,
                    url=bitstream_url,
                ),
            ]
        )
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "web" / "sessions" / "search.jsonl"
            self.write_events(output, events)
            result = capture_queued_literature_pdfs(
                context,
                output,
                "LE-bitstream",
                include_alternate_recovery=False,
                include_scholar_version_recovery=False,
            )

        self.assertEqual(result["captured"], 1)
        self.assertEqual(context.request.urls, [landing_url, bitstream_url])

    def test_live_pdf_matching_prefers_redirect_provenance_over_stale_page_state(self) -> None:
        first_url = "https://publisher.example/first.pdf"
        second_page = "https://repository.example/items/second"
        second_download = "https://repository.example/bitstreams/second/download"
        final_url = "https://repository.example/api/bitstreams/second/content"
        request = self.FakeBrowserRequest(
            final_url,
            redirected_from=self.FakeBrowserRequest(second_download),
        )
        response = self.FakeResponse(
            b"%PDF-1.7\n" + b"0" * 128,
            url=final_url,
            request=request,
        )
        queue = {
            first_url: {"href": first_url, "paper_title": "First Paper"},
            second_page: {
                "href": second_page,
                "paper_title": "Second Paper",
                "result_links": [{"href": second_download}],
            },
        }

        matched, matched_queue, _requests = matched_item_for_live_pdf_response(
            response,
            page_url="https://scholar.google.com/scholar?q=shared",
            literature_queue=queue,
        )

        self.assertTrue(matched_queue)
        self.assertEqual(matched["href"], second_page)
        self.assertEqual(matched["paper_title"], "Second Paper")

    def test_browser_navigation_retry_is_not_limited_to_known_publishers(self) -> None:
        self.assertTrue(
            browser_navigation_retry_needed(
                "https://advanced.onlinelibrary.wiley.com/doi/pdf/article",
                {"status": 403, "content_type": "text/html"},
            )
        )
        self.assertTrue(
            browser_navigation_retry_needed(
                "https://publisher.example/paper.pdf",
                {"status": 200, "content_type": "application/pdf"},
            )
        )

    def test_browser_session_capture_requires_real_pdf_signature(self) -> None:
        events = [
            {
                "type": "literature_review_decision",
                "decision": "unread",
                "href": "https://example.org/valid.pdf",
                "paper_title": "Valid Paper",
                "url": "https://scholar.google.com/scholar?q=valid",
            },
            {
                "type": "literature_review_decision",
                "decision": "unread",
                "href": "https://example.org/blocked.pdf",
                "paper_title": "Blocked Paper",
                "url": "https://scholar.google.com/scholar?q=blocked",
            },
        ]
        valid_response = self.FakeResponse(b"%PDF-1.7\n" + b"0" * 128)
        blocked_response = self.FakeResponse(
            b"<html>Forbidden</html>", status=403, content_type="text/html"
        )
        context = self.FakeContext([valid_response, blocked_response])
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "web" / "sessions" / "search.jsonl"
            self.write_events(output, events)
            result = capture_queued_literature_pdfs(context, output, "LE-test")
            recorded = [json.loads(line) for line in output.read_text().splitlines()]
            captures = [event for event in recorded if event.get("type") == "literature_pdf_capture"]

            self.assertEqual(result, {"queued": 2, "captured": 1, "failed": 1})
            self.assertEqual(len(captures), 2)
            captured_path = Path(captures[0]["local_pdf_path"])
            self.assertTrue(captured_path.is_file())
            self.assertTrue(captured_path.read_bytes().startswith(b"%PDF-"))
            self.assertNotIn("local_pdf_path", captures[1])
            self.assertTrue(valid_response.disposed)
            self.assertTrue(blocked_response.disposed)

    def test_browser_session_capture_reports_per_paper_progress(self) -> None:
        events = [
            {
                "type": "literature_review_decision",
                "decision": "unread",
                "href": "https://example.org/first.pdf",
                "paper_title": "First Paper",
            },
            {
                "type": "literature_review_decision",
                "decision": "unread",
                "href": "https://example.org/second.pdf",
                "paper_title": "Second Paper",
            },
        ]
        context = self.FakeContext(
            [
                self.FakeResponse(b"%PDF-1.7\n" + b"0" * 32),
                self.FakeResponse(
                    b"<html>Unavailable</html>",
                    status=403,
                    content_type="text/html",
                ),
            ]
        )
        progress = []
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "web" / "sessions" / "search.jsonl"
            self.write_events(output, events)
            result = capture_queued_literature_pdfs(
                context,
                output,
                "LE-progress",
                include_alternate_recovery=False,
                progress_callback=progress.append,
            )

        self.assertEqual(result, {"queued": 2, "captured": 1, "failed": 1})
        self.assertEqual(progress[0], {"phase": "starting", "total": 2, "completed": 0})
        self.assertEqual(
            [item["phase"] for item in progress],
            ["starting", "downloading", "captured", "downloading", "failed", "complete"],
        )
        self.assertEqual(progress[-1]["completed"], 2)
        self.assertEqual(progress[-1]["captured"], 1)
        self.assertEqual(progress[-1]["failed"], 1)

    def test_browser_session_capture_stops_network_work_at_total_budget(self) -> None:
        events = [
            {
                "type": "literature_review_decision",
                "decision": "unread",
                "href": "https://example.org/first.pdf",
                "paper_title": "First Paper",
            },
            {
                "type": "literature_review_decision",
                "decision": "unread",
                "href": "https://example.org/second.pdf",
                "paper_title": "Second Paper",
            },
        ]
        context = self.FakeContext([])
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "web" / "sessions" / "search.jsonl"
            self.write_events(output, events)
            with patch("literature.web_observer.time.monotonic", side_effect=[0.0, 2.0, 2.0]):
                result = capture_queued_literature_pdfs(
                    context,
                    output,
                    "LE-budget",
                    max_total_seconds=1.0,
                )
            captures = [
                json.loads(line)
                for line in output.read_text(encoding="utf-8").splitlines()
                if json.loads(line).get("type") == "literature_pdf_capture"
            ]

        self.assertEqual(result, {"queued": 2, "captured": 0, "failed": 2})
        self.assertEqual(context.request.urls, [])
        self.assertTrue(all("time budget" in event.get("reason", "") for event in captures))

    def test_scholarly_html_metadata_resolves_relative_pdf_links(self) -> None:
        html = b"""
        <html><head>
          <meta name="citation_pdf_url" content="/articles/paper.pdf">
          <link rel="alternate" type="application/pdf" href="/duplicate.pdf">
        </head><body>
          <a href="supplement.txt">Supplement</a>
          <a href="/downloads/fulltext">Download PDF</a>
        </body></html>
        """
        links = scholarly_pdf_links_from_html(
            html,
            "https://repository.example.edu/item/123",
        )

        self.assertEqual(links[0]["url"], "https://repository.example.edu/articles/paper.pdf")
        self.assertEqual(links[0]["source"], "citation_pdf_url")
        self.assertIn(
            "https://repository.example.edu/downloads/fulltext",
            [item["url"] for item in links],
        )

    def test_scholarly_html_resolves_embedded_bitstream_pdf(self) -> None:
        html = b"""
        <html><body>
          <iframe src="/bitstream/handle/123/paper.pdf"></iframe>
        </body></html>
        """
        links = scholarly_pdf_links_from_html(
            html,
            "https://repository.example.edu/item/123",
        )

        self.assertEqual(
            links[0]["url"],
            "https://repository.example.edu/bitstream/handle/123/paper.pdf",
        )
        self.assertEqual(links[0]["source"], "html_iframe")

    def test_browser_session_resolves_landing_page_before_capture(self) -> None:
        landing_url = "https://repository.example.edu/item/123"
        pdf_url = "https://repository.example.edu/files/paper.pdf"
        events = [
            {
                "type": "literature_review_decision",
                "decision": "unread",
                "href": landing_url,
                "paper_title": "Resolvable Paper",
                "url": "https://scholar.google.com/scholar?q=resolvable",
            }
        ]
        landing = self.FakeResponse(
            b'<meta name="citation_pdf_url" content="/files/paper.pdf">',
            content_type="text/html",
            url=landing_url,
        )
        pdf = self.FakeResponse(
            b"%PDF-1.7\n" + b"0" * 128,
            url=pdf_url,
        )
        context = self.FakeContext([landing, pdf])
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "web" / "sessions" / "search.jsonl"
            self.write_events(output, events)

            result = capture_queued_literature_pdfs(context, output, "LE-resolve")
            recorded = [json.loads(line) for line in output.read_text().splitlines()]
            capture = next(
                event for event in recorded if event.get("type") == "literature_pdf_capture"
            )

            self.assertEqual(result["captured"], 1)
            self.assertEqual(context.request.urls, [landing_url, pdf_url])
            self.assertEqual(capture["resolved_pdf_url"], pdf_url)
        self.assertEqual(capture["resolution_method"], "citation_pdf_url")

    def test_live_browser_pdf_response_is_saved_for_queued_paper(self) -> None:
        queued_url = "https://publisher.example/paper.pdf"
        response = self.FakeResponse(
            b"%PDF-1.7\n" + b"0" * 128,
            url=queued_url,
        )
        queue = {
            queued_url: {
                "href": queued_url,
                "paper_title": "Live Browser Paper",
                "source_page_url": "https://scholar.google.com/scholar?q=live",
            }
        }
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "web" / "sessions" / "search.jsonl"
            output.parent.mkdir(parents=True, exist_ok=True)
            output.touch()
            event = capture_live_browser_pdf_response(
                response,
                page_url=queued_url,
                literature_queue=queue,
                output=output,
                session_id="LE-live",
            )

            self.assertIsNotNone(event)
            self.assertEqual(event["resolution_method"], "live_browser_response")
            captured = Path(event["local_pdf_path"])
            self.assertTrue(captured.is_file())
            self.assertTrue(captured.read_bytes().startswith(b"%PDF-"))
            recorded = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual(recorded[-1]["href"], queued_url)

    def test_cdp_pdf_body_is_decoded_before_browser_viewer_consumes_it(self) -> None:
        pdf = b"%PDF-1.7\n" + b"0" * 128
        decoded = decoded_cdp_response_body(
            {
                "body": base64.b64encode(pdf).decode("ascii"),
                "base64Encoded": True,
            }
        )

        self.assertEqual(decoded, pdf)

    def test_live_browser_pdf_uses_redirect_chain_without_shared_result_page(self) -> None:
        scholar_url = "https://scholar.google.com/scholar?q=shared"
        first_url = "https://publisher.example/first"
        second_url = "https://publisher.example/second"
        redirected_request = self.FakeBrowserRequest(second_url)
        final_request = self.FakeBrowserRequest(
            "https://cdn.example/signed-paper.pdf?token=short-lived",
            redirected_from=redirected_request,
        )
        response = self.FakeResponse(
            b"%PDF-1.7\n" + b"0" * 128,
            url=final_request.url,
            request=final_request,
        )
        queue = {
            first_url: {
                "href": first_url,
                "paper_title": "First Paper",
                "source_page_url": scholar_url,
            },
            second_url: {
                "href": second_url,
                "paper_title": "Second Paper",
                "source_page_url": scholar_url,
            },
        }
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "web" / "sessions" / "search.jsonl"
            output.parent.mkdir(parents=True, exist_ok=True)
            output.touch()
            event = capture_live_browser_pdf_response(
                response,
                page_url=scholar_url,
                literature_queue=queue,
                output=output,
                session_id="LE-redirect",
            )

        self.assertIsNotNone(event)
        self.assertEqual(event["href"], second_url)
        self.assertEqual(event["paper_title"], "Second Paper")

    def test_live_browser_pdf_response_rejects_unqueued_pdf(self) -> None:
        response = self.FakeResponse(
            b"%PDF-1.7\n" + b"0" * 128,
            url="https://publisher.example/unrelated.pdf",
        )
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "web" / "sessions" / "search.jsonl"
            output.parent.mkdir(parents=True, exist_ok=True)
            output.touch()
            event = capture_live_browser_pdf_response(
                response,
                page_url="https://publisher.example/unrelated.pdf",
                literature_queue={},
                output=output,
                session_id="LE-live",
            )

            self.assertIsNone(event)
            self.assertEqual(output.read_text(), "")

    def test_live_browser_pdf_can_verify_known_candidate_without_queueing_it(self) -> None:
        paper_url = "https://publisher.example/paper"
        pdf_url = "https://publisher.example/paper.pdf"
        request = self.FakeBrowserRequest(
            pdf_url,
            redirected_from=self.FakeBrowserRequest(paper_url),
        )
        response = self.FakeResponse(
            b"%PDF-1.7\n" + b"0" * 128,
            url=pdf_url,
            request=request,
        )
        candidates = {
            paper_url: {
                "href": paper_url,
                "paper_title": "Browser Verified Paper",
                "result_links": [{"href": pdf_url, "direct_pdf_link": True}],
            }
        }
        queue = {}
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "web" / "sessions" / "search.jsonl"
            output.parent.mkdir(parents=True, exist_ok=True)
            output.touch()
            event = capture_live_browser_pdf_response(
                response,
                page_url="about:blank",
                literature_queue=queue,
                literature_candidates=candidates,
                output=output,
                session_id="LE-candidate",
            )

            self.assertIsNotNone(event)
            self.assertFalse(event["queued"])
            self.assertEqual(event["href"], paper_url)
            self.assertIn(pdf_url, event["candidate_urls"])
            self.assertEqual(queue, {})
            self.assertTrue(Path(event["local_pdf_path"]).is_file())

    def test_access_payload_urls_are_stable_across_result_and_pdf_pages(self) -> None:
        urls = paper_access_payload_urls(
            {
                "href": "https://publisher.example/paper#section",
                "resolved_pdf_url": "https://cdn.example/paper.pdf#page=2",
                "result_links": [{"href": "https://doi.org/10.1234/paper"}],
                "candidate_urls": ["https://repository.example/paper.pdf"],
            }
        )

        self.assertEqual(
            urls,
            {
                "https://publisher.example/paper",
                "https://cdn.example/paper.pdf",
                "https://doi.org/10.1234/paper",
                "https://repository.example/paper.pdf",
            },
        )

    def test_browser_session_retries_identity_bound_alternate_with_cookies(self) -> None:
        original_url = "https://publisher.example/doi/pdf/10.1234/paper"
        alternate_url = "https://repository.example.edu/paper.pdf"
        events = [
            {
                "type": "literature_review_decision",
                "decision": "unread",
                "href": original_url,
                "paper_title": "Identity Bound Paper",
                "nearbyText": "Identity Bound Paper A Researcher - Journal, 2026",
                "url": "https://scholar.google.com/scholar?q=paper",
            }
        ]
        blocked = self.FakeResponse(
            b"<html>Forbidden</html>",
            status=403,
            content_type="text/html",
            url=original_url,
        )
        recovered = self.FakeResponse(
            b"%PDF-1.7\n" + b"0" * 128,
            url=alternate_url,
        )
        context = self.FakeContext([blocked, recovered])
        recovery = {
            "urls": [alternate_url],
            "sources": {alternate_url: "Unpaywall repository"},
        }
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "web" / "sessions" / "search.jsonl"
            self.write_events(output, events)
            with patch(
                "literature.paper_pdf_recovery.alternate_pdf_candidates",
                return_value=recovery,
            ) as alternate:
                result = capture_queued_literature_pdfs(
                    context,
                    output,
                    "LE-browser-fallback",
                )
            recorded = [json.loads(line) for line in output.read_text().splitlines()]
            capture = next(
                event for event in recorded if event.get("type") == "literature_pdf_capture"
            )

            self.assertEqual(result["captured"], 1)
            self.assertEqual(context.request.urls, [original_url, alternate_url])
            self.assertIn("browser_assisted:Unpaywall repository", capture["resolution_method"])
            alternate.assert_called_once()
            self.assertFalse(alternate.call_args.kwargs["include_llm"])

    def test_browser_session_checks_scholar_all_versions_before_external_recovery(self) -> None:
        original_url = "https://researchgate.net/blocked.pdf"
        versions_url = "https://scholar.google.com/scholar?cluster=123"
        repository_url = "https://repository.example.edu/paper.pdf"
        events = [
            {
                "type": "literature_review_decision",
                "decision": "unread",
                "href": original_url,
                "paper_title": "Identity Bound Paper",
                "nearbyText": "Identity Bound Paper A Researcher - Journal, 2026",
                "source_page_url": "https://scholar.google.com/scholar?q=paper",
                "result_links": [
                    {"href": versions_url, "text": "All 6 versions", "direct_pdf_link": False}
                ],
            }
        ]
        blocked = self.FakeResponse(
            b"<html>Forbidden</html>",
            status=403,
            content_type="text/html",
            url=original_url,
        )
        versions = self.FakeResponse(
            f'<html><a href="{repository_url}">[PDF] repository.example.edu</a></html>'.encode(),
            content_type="text/html",
            url=versions_url,
        )
        recovered = self.FakeResponse(
            b"%PDF-1.7\n" + b"0" * 128,
            url=repository_url,
        )
        context = self.FakeContext([blocked, versions, recovered])
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "web" / "sessions" / "search.jsonl"
            self.write_events(output, events)
            with patch("literature.paper_pdf_recovery.alternate_pdf_candidates") as alternate:
                result = capture_queued_literature_pdfs(context, output, "LE-versions")
            recorded = [json.loads(line) for line in output.read_text().splitlines()]
            capture = next(
                event for event in recorded if event.get("type") == "literature_pdf_capture"
            )

        self.assertEqual(result["captured"], 1)
        self.assertEqual(context.request.urls, [original_url, versions_url, repository_url])
        self.assertIn("Google Scholar All versions", capture["resolution_method"])
        alternate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
