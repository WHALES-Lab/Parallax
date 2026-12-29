"""Exercise the injected visual helper in Chromium with offline search fixtures."""
import unittest

from literature.web_observer import LITERATURE_REVIEW_SCRIPT


SEARCH_URL = "https://scholar.google.com/scholar?q=collaboration"
SEARCH_HTML = """<!doctype html><html><body>
<div class="gs_r gs_or" id="paper-a"><h3 class="gs_rt"><a href="https://papers.test/paper/a">Human AI Collaboration A</a></h3>
<p>First paper abstract.</p><a id="pdf-a" href="https://papers.test/a.pdf">[PDF]</a></div>
<div class="gs_r gs_or" id="paper-b"><h3 class="gs_rt"><a href="https://papers.test/paper/b">Human AI Collaboration B</a></h3>
<p>Second paper abstract.</p><a id="pdf-b" target="_blank" href="https://papers.test/b.pdf">[PDF]</a></div>
</body></html>"""


class RecentPaperBrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            raise unittest.SkipTest("Playwright is required for browser integration tests")
        cls.playwright = sync_playwright().start()
        try:
            cls.browser = cls.playwright.chromium.launch(headless=True)
        except Exception:
            cls.playwright.stop()
            raise

    @classmethod
    def tearDownClass(cls):
        cls.browser.close()
        cls.playwright.stop()

    def setUp(self):
        self.latest = {}
        self.visits = []
        self.context = self.browser.new_context()
        self.context.route("**/*", lambda route: route.fulfill(
            content_type="text/html",
            body=SEARCH_HTML if "scholar?" in route.request.url else "<html><body>PDF link destination</body></html>",
        ))
        self.context.expose_binding("collabRegisterLiteraturePdfVisit", self.register)
        self.context.expose_binding("collabGetLatestLiteraturePdfVisit", lambda _: dict(self.latest))
        self.context.expose_binding("collabCheckPaperAccess", lambda *_: {"status": "resolvable"})
        self.context.add_init_script('sessionStorage.setItem("collab-lit-search-intro-seen", "seen");')
        self.context.add_init_script(LITERATURE_REVIEW_SCRIPT)
        self.page = self.context.new_page()
        self.page.goto(SEARCH_URL)
        self.page.wait_for_function("window.__collabLiteratureReviewInstalled")

    def tearDown(self):
        self.context.close()

    def register(self, _, item):
        self.visits.append(item)
        if item.get("opened"):
            self.latest = dict(item)
        return item

    def assert_marked(self, paper):
        self.page.wait_for_function("id => document.querySelector('.collab-lit-recent-paper')?.id === id", arg=paper)
        self.assertEqual(self.page.locator(".collab-lit-recent-paper").count(), 1)
        self.assertEqual(self.page.locator(".collab-lit-recent-paper-tag").count(), 1)
        self.assertEqual(self.page.locator(".collab-lit-recent-paper-tag").inner_text(), "You just viewed this paper")
        self.assertEqual(self.page.locator(".collab-lit-recent-paper").evaluate("el => getComputedStyle(el).backgroundColor"), "rgb(239, 246, 255)")
        self.assertEqual(self.page.locator("#collab-lit-import-list").count(), 0)

    def test_back_popup_reload_and_revisit_move_one_marker(self):
        self.assertEqual(self.page.locator(".collab-lit-recent-paper").count(), 0)
        self.page.locator("#pdf-a").click()
        self.page.wait_for_url("**/a.pdf")
        self.page.go_back()
        self.assert_marked("paper-a")
        with self.page.expect_popup() as popup:
            self.page.locator("#pdf-b").click()
        popup.value.close()
        self.page.bring_to_front()
        self.assert_marked("paper-b")
        self.page.reload()
        self.assert_marked("paper-b")
        # Revisiting A must work; visits are not permanently deduplicated by URL.
        self.page.locator("#pdf-a").focus()
        self.page.keyboard.press("Enter")
        self.page.wait_for_url("**/a.pdf")
        self.page.go_back()
        self.assert_marked("paper-a")
        self.assertNotIn("You just viewed", self.latest["nearbyText"])
        self.assertEqual(self.latest["paper_title"], "Human AI Collaboration A")

    def test_shared_tabs_middle_click_and_cancelled_pointer(self):
        self.page.locator("#pdf-a").dispatch_event("pointerdown", {"button": 2})
        self.page.locator("#pdf-a").dispatch_event("pointerdown", {"button": 0})
        self.assertEqual(self.page.locator(".collab-lit-recent-paper").count(), 0)
        # Chromium's macOS headless shell does not open tabs on middle-click;
        # exercise the auxclick event while normal popup navigation is above.
        self.page.locator("#pdf-b").dispatch_event("auxclick", {"button": 1})
        self.assert_marked("paper-b")
        other = self.context.new_page()
        other.goto(SEARCH_URL)
        other.locator("#pdf-a").click()
        other.wait_for_url("**/a.pdf")
        self.page.evaluate("window.dispatchEvent(new Event('focus'))")
        self.assert_marked("paper-a")
        # A rebuilt results list recovers the marker from the session identity.
        self.page.locator("#paper-a").evaluate("el => el.outerHTML = el.outerHTML.replace('collab-lit-recent-paper', '')")
        self.page.evaluate("window.dispatchEvent(new Event('focus'))")
        self.assert_marked("paper-a")


if __name__ == "__main__":
    unittest.main()
