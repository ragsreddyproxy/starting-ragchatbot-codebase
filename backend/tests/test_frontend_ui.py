"""Frontend tests: the real page in a headless browser, with /api stubbed.

Run with:  uv run pytest -m ui --browser-channel chrome
(or install Playwright's own browser: uv run playwright install chromium)
The page loads `marked` from a CDN, so these tests need network access.
"""
import functools
import json
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

pytestmark = pytest.mark.ui

FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


@pytest.fixture(scope="session")
def frontend_url():
    handler = functools.partial(QuietHandler, directory=str(FRONTEND_DIR))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/"
    server.shutdown()


class FakeApi:
    """Stubs /api/*. Query replies are queued with `reply`, or held and
    released later with `hold_next` / `release`."""

    def __init__(self, page):
        self.queries = []      # request bodies sent to /api/query
        self.replies = []
        self.held = []
        self.hold = False
        self.courses = {"total_courses": 2, "course_titles": ["Course A", "Course B"]}
        page.route("**/api/courses", lambda route: route.fulfill(json=self.courses))
        page.route("**/api/query", self._on_query)

    def reply(self, answer="An answer", sources=(), session_id="session_1"):
        self.replies.append({"answer": answer, "sources": list(sources), "session_id": session_id})

    def _on_query(self, route):
        self.queries.append(json.loads(route.request.post_data))
        if self.hold:
            self.held.append(route)
        else:
            route.fulfill(json=self.replies.pop(0))

    def release(self, answer, session_id="session_old"):
        self.held.pop(0).fulfill(json={"answer": answer, "sources": [], "session_id": session_id})


@pytest.fixture
def api(page):
    return FakeApi(page)


@pytest.fixture
def app_page(page, api, frontend_url):
    page.goto(frontend_url)
    page.locator(".welcome-message").wait_for()
    return page


def ask(page, question):
    page.fill("#chatInput", question)
    page.press("#chatInput", "Enter")


def last_answer(page):
    return page.locator(".message.assistant:not(.welcome-message)").last


def test_sidebar_shows_course_stats(app_page):
    assert app_page.locator("#totalCourses").text_content() == "2"
    assert app_page.locator(".course-title-item").all_text_contents() == ["Course A", "Course B"]


def test_sidebar_course_titles_are_escaped(page, api, frontend_url):
    api.courses = {"total_courses": 1, "course_titles": ["<img src=x onerror=alert(1)>"]}
    page.goto(frontend_url)
    item = page.locator(".course-title-item")
    item.wait_for(state="attached")
    assert item.text_content() == "<img src=x onerror=alert(1)>"
    assert page.locator("#courseTitles img").count() == 0


def test_answer_and_source_links(app_page, api):
    api.reply("**Lesson 1** is about clients.", sources=[
        {"label": "MCP - Lesson 1", "url": "https://example.com/l1"},
        {"label": "MCP", "url": None},
        {"label": "Sneaky", "url": "javascript:alert(1)"},
    ])
    ask(app_page, "What is in lesson 1?")

    answer = last_answer(app_page)
    answer.locator(".sources-collapsible").wait_for()
    assert answer.locator(".message-content strong").text_content() == "Lesson 1"

    link = answer.locator("a.source-link")
    assert link.count() == 1
    assert link.text_content() == "MCP - Lesson 1"
    assert link.get_attribute("href") == "https://example.com/l1"
    assert link.get_attribute("target") == "_blank"
    assert "noopener" in link.get_attribute("rel")

    spans = answer.locator("span.source-link")
    assert spans.all_text_contents() == ["MCP", "Sneaky"]


def test_source_label_is_escaped(app_page, api):
    api.reply("ok", sources=[{"label": "<img src=x onerror=alert(1)>", "url": "https://example.com"}])
    ask(app_page, "q")
    link = last_answer(app_page).locator("a.source-link")
    link.wait_for(state="attached")
    assert link.text_content() == "<img src=x onerror=alert(1)>"
    assert link.locator("img").count() == 0


def test_source_url_quotes_are_escaped(app_page, api):
    # Regression: a quote in the URL must not break out of the href attribute
    api.reply("ok", sources=[{"label": "L", "url": 'https://example.com/"onmouseover="alert(1)'}])
    ask(app_page, "q")
    link = last_answer(app_page).locator("a.source-link")
    link.wait_for(state="attached")
    assert link.get_attribute("onmouseover") is None
    assert link.get_attribute("href") == 'https://example.com/"onmouseover="alert(1)'


def test_user_message_is_escaped(app_page, api):
    api.reply("ok")
    ask(app_page, "<b>bold?</b>")
    user = app_page.locator(".message.user").last
    user.wait_for()
    assert user.text_content().strip() == "<b>bold?</b>"
    assert user.locator("b").count() == 0


def test_session_id_reused_for_follow_up(app_page, api):
    api.reply("first", session_id="session_7")
    api.reply("second", session_id="session_7")
    ask(app_page, "one")
    app_page.get_by_text("first").wait_for()
    ask(app_page, "two")
    app_page.get_by_text("second").wait_for()

    assert [q["session_id"] for q in api.queries] == [None, "session_7"]


def test_new_chat_clears_messages_and_session(app_page, api):
    api.reply("first", session_id="session_7")
    api.reply("fresh", session_id="session_8")
    ask(app_page, "one")
    app_page.get_by_text("first").wait_for()

    app_page.click("#newChatButton")
    messages = app_page.locator("#chatMessages .message")
    assert messages.count() == 1
    assert messages.first.get_attribute("class").split() == ["message", "assistant", "welcome-message"]

    ask(app_page, "two")
    app_page.get_by_text("fresh").wait_for()
    assert [q["session_id"] for q in api.queries] == [None, None]


def test_reply_after_new_chat_is_dropped(app_page, api):
    api.hold = True
    ask(app_page, "slow question")
    app_page.locator(".loading").wait_for()

    app_page.click("#newChatButton")
    api.release("stale answer", session_id="session_old")
    app_page.wait_for_function("() => !document.querySelector('#chatInput').disabled")

    assert app_page.get_by_text("stale answer").count() == 0
    assert app_page.locator("#chatMessages .message").count() == 1

    # The stale reply's session id must not be adopted by the new chat
    api.hold = False
    api.reply("new answer", session_id="session_new")
    ask(app_page, "next")
    app_page.get_by_text("new answer").wait_for()
    assert api.queries[-1]["session_id"] is None


def test_api_error_shows_message(page, api, frontend_url):
    page.route("**/api/query", lambda route: route.fulfill(status=500, json={"detail": "boom"}))
    page.goto(frontend_url)
    ask(page, "q")
    page.get_by_text("Error: Query failed").wait_for()
