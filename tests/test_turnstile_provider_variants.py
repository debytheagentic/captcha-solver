"""Turnstile provider variants: challenge_api harvest, late mount, landed clicks.

Stubs only — no network, no browser. The harvest snippet runs in node against a
scripted `document`; the flow tests drive `solve_turnstile_realpage` with a fake
CloakBrowser.
"""
import asyncio
import logging
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from turnstile.solve import (_ENGAGED_JS, _GET_TOKEN_JS, _HAS_WIDGET_JS, _TOKEN_SOURCE_JS,
                             _click_turnstile_checkbox, solve_turnstile_realpage)

NODE = shutil.which("node")

_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
       "(KHTML, like Gecko) Chrome/146.0.0.0 Safari/537.36")

# Selector strings inside _GET_TOKEN_JS; the fake document answers by exact match.
_INPUT_SEL = 'input[name="cf-turnstile-response"], [name="cf-turnstile-response"]'
_TEXTAREA_SEL = 'textarea[name="cf-turnstile-response"]'
_RESPONSE_SEL = '[name^="cf-"][name$="-response"], [id^="cf-"][id$="-response"]'
_CONTAINER_SEL = '[id^="cf-chl-widget-"], .cf-turnstile'
_WIDGET_INPUT_SEL = '[id^="cf-chl-widget-"] input, [id^="cf-chl-widget-"] textarea'
_DATA_SEL = '[data-response]'


# ── A. Harvest ──────────────────────────────────────────────────────────────

_HARVEST_HARNESS = """
const extract = (%s);

function run(name, setup, expected, expectedSource) {
  delete globalThis.turnstile;
  delete globalThis.window;
  delete globalThis.document;
  setup();
  const got = extract();
  if (got !== expected) {
    throw new Error(name + ': token expected ' + JSON.stringify(expected) +
                    ', got ' + JSON.stringify(got));
  }
  const src = globalThis.window.__turnstileTokenSource;
  if (src !== expectedSource) {
    throw new Error(name + ': source expected ' + JSON.stringify(expectedSource) +
                    ', got ' + JSON.stringify(src));
  }
}

const INPUT_SEL = %r;
const TEXTAREA_SEL = %r;
const RESPONSE_SEL = %r;
const CONTAINER_SEL = %r;
const WIDGET_INPUT_SEL = %r;
const DATA_SEL = %r;

run('challenge-response-input', () => {
  globalThis.window = {};
  globalThis.document = {querySelectorAll: (sel) => sel === RESPONSE_SEL
    ? [{name: 'cf-challenge-response', id: '', value: 'TOKEN_A'}]
    : []};
}, 'TOKEN_A', 'input:cf-challenge-response');

run('widget-id-from-chl-container', () => {
  globalThis.window = {};
  globalThis.turnstile = {getResponse: (arg) => {
    if (arg === 'abc123') { return 'TOKEN_B'; }
    return '';
  }};
  globalThis.document = {querySelectorAll: (sel) => sel === CONTAINER_SEL
    ? [{id: 'cf-chl-widget-abc123', className: 'cf-turnstile'}]
    : []};
}, 'TOKEN_B', 'api:widget-id');

run('token-inside-chl-widget', () => {
  globalThis.window = {};
  globalThis.document = {querySelectorAll: (sel) => {
    if (sel === CONTAINER_SEL) { return [{id: 'cf-chl-widget-zz', className: 'cf-turnstile'}]; }
    if (sel === WIDGET_INPUT_SEL) { return [{name: '', id: 'cf-chl-widget-zz-response', value: 'TOKEN_C'}]; }
    return [];
  }};
}, 'TOKEN_C', 'input:cf-chl-widget-zz-response');

run('data-response-attribute', () => {
  globalThis.window = {};
  globalThis.document = {querySelectorAll: (sel) => sel === DATA_SEL
    ? [{name: '', id: 'cf-chl-widget-dd', getAttribute: (n) => n === 'data-response' ? 'TOKEN_D' : null}]
    : []};
}, 'TOKEN_D', 'data-response');

run('placeholders-rejected', () => {
  globalThis.window = {turnstileToken: 'true'};
  globalThis.turnstile = {getResponse: () => '0'};
  globalThis.document = {querySelectorAll: () => [{value: 'false'}]};
}, '', '');

run('oversized-token-rejected', () => {
  globalThis.window = {};
  globalThis.document = {querySelectorAll: (sel) => sel === RESPONSE_SEL
    ? [{name: 'cf-challenge-response', value: 'x'.repeat(4097)}]
    : []};
}, '', '');
"""


@pytest.mark.skipif(NODE is None, reason="node not available")
def test_harvest_covers_challenge_api_vectors():
    """Every vector the challenge_api provider can use yields a token + its source."""
    harness = _HARVEST_HARNESS % (_GET_TOKEN_JS, _INPUT_SEL, _TEXTAREA_SEL, _RESPONSE_SEL,
                                  _CONTAINER_SEL, _WIDGET_INPUT_SEL, _DATA_SEL)
    p = subprocess.run([NODE, "-e", harness], capture_output=True, text=True)
    assert p.returncode == 0, f"node harness failed: {p.stderr}"


# ── B. Mount poll vs injection ──────────────────────────────────────────────

def _fake_browser(monkeypatch, *, mount_after_s=None, token="TOK"):
    """Fake resident CloakBrowser; `mount_after_s` delays the native widget (None = never)."""
    calls = {"inject": 0, "inject_sitekey": None, "reload": 0, "probes": 0}
    state = {"t0": None}

    class _Page:
        frames = []          # no CF iframe: the click is stubbed below

        def __init__(self):
            self.context = self

        async def goto(self, *a, **k):
            pass

        async def reload(self, *a, **k):
            calls["reload"] += 1

        async def evaluate(self, js, *a):
            if js is _HAS_WIDGET_JS:
                now = time.monotonic()
                if state["t0"] is None:
                    state["t0"] = now
                calls["probes"] += 1
                return mount_after_s is not None and now - state["t0"] >= mount_after_s
            if js is _GET_TOKEN_JS:
                return token
            if js is _TOKEN_SOURCE_JS:
                return "api:widget-id"
            if "navigator.userAgent" in js:
                return _UA
            return {}

        async def cookies(self):
            return []

        async def close(self):
            pass

    class _Context:
        async def new_page(self):
            return _Page()

    class _Browser:
        contexts = []

        async def new_context(self, **kw):
            return _Context()

    class _Launcher:
        async def __aenter__(self):
            return _Browser()

        async def __aexit__(self, *a):
            return False

    async def _launch(**_kw):
        return _Launcher()

    async def _inject(page, sitekey, action=None, cdata=None):
        calls["inject"] += 1
        calls["inject_sitekey"] = sitekey

    async def _landed(page, attempts=25):
        return True

    monkeypatch.setattr("turnstile.solve.cloakbrowser.launch_async", _launch)
    monkeypatch.setattr("turnstile.solve._inject_turnstile_widget", _inject)
    monkeypatch.setattr("turnstile.solve._click_turnstile_checkbox", _landed)
    return calls


def test_late_mounting_widget_is_not_overwritten_by_an_injected_one(monkeypatch, caplog):
    """challenge_api mounts `#cf-chl-widget-*` ~3s after domcontentloaded: injecting at
    load time installs a widget the page never accepts."""
    calls = _fake_browser(monkeypatch, mount_after_s=3.0, token="TOK")
    monkeypatch.setenv("TURNSTILE_MOUNT_POLL_S", "6")

    with caplog.at_level(logging.INFO, logger="turnstile.solve"):
        t0 = time.monotonic()
        r = asyncio.run(solve_turnstile_realpage("https://dash.example.com/sign-up", "0xSITEKEY"))
        waited = time.monotonic() - t0

    assert calls["inject"] == 0, "injected a synthetic widget before the native one mounted"
    assert 2.5 <= waited < 6, f"poll did not wait for the late widget (waited {waited:.1f}s)"
    assert r["token"] == "TOK" and r["token_source"] == "api:widget-id"
    assert any("native widget found after" in m for m in caplog.messages)


def test_absent_widget_is_injected_after_the_poll_expires(monkeypatch, caplog):
    calls = _fake_browser(monkeypatch, mount_after_s=None, token="TOK")
    monkeypatch.setenv("TURNSTILE_MOUNT_POLL_S", "0.6")

    with caplog.at_level(logging.INFO, logger="turnstile.solve"):
        r = asyncio.run(solve_turnstile_realpage("https://bare.example.com/", "0xSITEKEY"))

    assert calls["inject"] == 1 and calls["inject_sitekey"] == "0xSITEKEY"
    assert r["token"] == "TOK"
    assert any(m.startswith("Turnstile: no native widget in") and "injecting" in m
               for m in caplog.messages)


def test_no_token_logs_one_diagnostic_line_before_the_server_deadline(monkeypatch, caplog):
    """The harvest must end inside the caller's deadline: cancelled at timeout_s it can
    never log requirement-D's line (the repro's silent 408)."""
    _fake_browser(monkeypatch, mount_after_s=0.0, token="")
    monkeypatch.setenv("TURNSTILE_MOUNT_POLL_S", "0")

    with caplog.at_level(logging.WARNING, logger="turnstile.solve"):
        t0 = time.monotonic()
        r = asyncio.run(solve_turnstile_realpage("https://dash.example.com/sign-up", "0xSITEKEY",
                                                 timeout_s=3))
        waited = time.monotonic() - t0

    assert r["token"] == "" and waited < 3, f"harvest ran past timeout_s ({waited:.1f}s)"
    diag = [m for m in caplog.messages if "no token" in m]
    assert len(diag) == 1 and "mount=native widget found after" in diag[0]
    assert "iframes=" in diag[0] and "checkbox=" in diag[0]


# ── C. Landed clicks ────────────────────────────────────────────────────────

class _Box:
    def __init__(self, width=300):
        self.width = width

    async def bounding_box(self):
        return {"x": 10, "y": 10, "width": self.width, "height": 65}


class _Frame:
    url = "https://challenges.cloudflare.com/cdn-cgi/challenge-platform/h/b/orchestrate"

    def __init__(self, engage="", box_width=300, child_frames=None, explode=False):
        self.engage = engage
        self.box_width = box_width
        self.child_frames = child_frames or []
        self.explode = explode

    def __getattribute__(self, name):
        if name == "child_frames" and object.__getattribute__(self, "explode"):
            raise RuntimeError("child_frames boom")
        return object.__getattribute__(self, name)

    async def frame_element(self):
        return _Box(self.box_width)

    async def evaluate(self, js, *a):
        assert js is _ENGAGED_JS
        if self.explode:
            raise RuntimeError("evaluate boom")
        return self.engage

    async def click(self, sel, timeout=None):
        raise AssertionError("selector click used on a measurable iframe")


class _ClickPage:
    """Page whose only frame is the CF widget; mouse clicks are counted."""

    def __init__(self, engage="", token="", collapse_after_click=False):
        self.frames = [_Frame(engage)]
        self.token = token
        self.collapse = collapse_after_click
        self.clicks = 0
        self.mouse = self

    async def click(self, x, y):        # page.mouse.click
        self.clicks += 1
        if self.collapse:               # a solved widget may collapse right after the pass
            self.frames[0].box_width = 0

    async def evaluate(self, js, *a):
        return self.token if js is _GET_TOKEN_JS else ""


def test_click_reports_landed_only_on_engagement(monkeypatch):
    monkeypatch.setattr("turnstile.solve._ENGAGE_S", 0.2)
    page = _ClickPage(engage="checkbox")

    assert asyncio.run(_click_turnstile_checkbox(page)) is True
    assert page.clicks == 1


def test_click_landed_on_descendant_frame(monkeypatch):
    """The top frame shows no engagement; a child frame's checkbox does."""
    monkeypatch.setattr("turnstile.solve._ENGAGE_S", 0.2)
    page = _ClickPage(engage="")
    page.frames[0].child_frames = [_Frame(engage="checkbox")]

    assert asyncio.run(_click_turnstile_checkbox(page)) is True
    assert page.clicks == 1


def test_descendant_scan_tolerates_frame_errors(monkeypatch):
    """An exploding child_frames/evaluate must not abort the scan for later frames."""
    monkeypatch.setattr("turnstile.solve._ENGAGE_S", 0.2)
    page = _ClickPage(engage="")
    broken = _Frame(engage="", explode=True)
    page.frames[0].child_frames = [_Frame(engage="", explode=True), broken,
                                   _Frame(engage="checkbox")]

    assert asyncio.run(_click_turnstile_checkbox(page)) is True
    assert page.clicks == 1


def test_covered_click_is_not_reported_as_landed(monkeypatch):
    """An overlay swallows the dispatched click: no engagement means `clicked=False`,
    and the dead point is not clicked more than _MAX_MISSED times."""
    monkeypatch.setattr("turnstile.solve._ENGAGE_S", 0.2)
    page = _ClickPage(engage="")
    assert asyncio.run(_click_turnstile_checkbox(page)) is False
    assert page.clicks == 2, f"clicked a covered point {page.clicks} times"


def test_landed_click_survives_a_widget_that_collapses_after_the_pass():
    """The expanded-iframe check already ran before dispatch. Re-measuring it after the
    click would call a solved widget (width 0, token already set) "not landed" and send
    the caller into a reload that discards the token."""
    page = _ClickPage(engage="", token="0.tok", collapse_after_click=True)
    assert asyncio.run(_click_turnstile_checkbox(page, attempts=1)) is True
    assert page.clicks == 1


def test_covered_click_triggers_at_most_two_reload_retries(monkeypatch):
    calls = _fake_browser(monkeypatch, mount_after_s=0.0, token="TOK")
    click_results = []

    async def _click(page, attempts=25):
        click_results.append(attempts)
        return False

    async def _mount(page, sitekey, action=None, cdata=None, poll_s=None):
        return "native widget found after 0.0s"

    monkeypatch.setattr("turnstile.solve._click_turnstile_checkbox", _click)
    monkeypatch.setattr("turnstile.solve._mount_widget", _mount)

    r = asyncio.run(solve_turnstile_realpage("https://dash.example.com/sign-up", "0xSITEKEY",
                                             timeout_s=30))

    assert len(click_results) == 3, f"expected click + 2 retries, got {len(click_results)}"
    assert calls["reload"] == 2, f"expected 2 bounded reloads, got {calls['reload']}"
    assert r["token"] == "TOK"


def test_retry_round_is_not_entered_when_the_budget_cannot_fit_it(monkeypatch):
    """A reload (bounded to 15s) plus a click round must fit in the remaining budget;
    entering one anyway is how a solve ends at the server's 408 with no diagnosis."""
    calls = _fake_browser(monkeypatch, mount_after_s=0.0, token="TOK")
    clicks = []

    async def _click(page, attempts=25):
        clicks.append(attempts)
        return False

    async def _mount(page, sitekey, action=None, cdata=None, poll_s=None):
        return "native widget found after 0.0s"

    monkeypatch.setattr("turnstile.solve._click_turnstile_checkbox", _click)
    monkeypatch.setattr("turnstile.solve._mount_widget", _mount)

    r = asyncio.run(solve_turnstile_realpage("https://dash.example.com/sign-up", "0xSITEKEY",
                                             timeout_s=10))

    assert len(clicks) == 1, "entered a reload round with less than its own timeout left"
    assert calls["reload"] == 0
    assert r["token"] == "TOK"
