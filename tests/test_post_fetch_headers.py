"""post_fetch transport: caller headers, response headers, body-less GET.

No browser, no network. run_post_fetch is driven with a stub page; the in-page
request shape (header merge, body rule, status/header surfacing) is executed in
node against a mocked fetch, self-skipping when node is absent.
"""
import asyncio
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import common.browser as browser
from common.browser import _FETCH_JS, run_post_fetch
from server import PostFetch
from turnstile.solve import _GET_TOKEN_JS, _TOKEN_SOURCE_JS, _realpage_flow

NODE = shutil.which("node")


class _Page:
    """Stub Playwright page: records evaluate() args, returns a canned result."""

    def __init__(self, result):
        self.result = result
        self.calls = []

    async def evaluate(self, js, arg):
        self.calls.append(arg)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def _run(entry: dict, result=None, token="TOK"):
    page = _Page(result if result is not None else
                 {"status": 200, "body": "ok", "headers": {"x-a": "b"}})
    out = asyncio.run(run_post_fetch(page, [{"url": "https://t.example/api", **entry}], token))
    return page.calls[0], out


# ── run_post_fetch → evaluate() args ────────────────────────────────

def test_headers_forwarded_and_token_substituted():
    arg, out = _run({"method": "POST", "body": {"token": "__TOKEN__"},
                     "headers": {"x-cross-site-security": "dash"}})
    assert arg == {"u": "https://t.example/api", "m": "POST",
                   "b": '{"token": "TOK"}', "h": {"x-cross-site-security": "dash"}}
    assert out == [{"url": "https://t.example/api", "status": 200, "body": "ok",
                    "headers": {"x-a": "b"}}]


def test_header_values_stringified():
    arg, _ = _run({"headers": {"x-retries": 2}})
    assert arg["h"] == {"x-retries": "2"}


def test_get_still_returns_headers_key():
    arg, out = _run({"method": "GET"})
    assert arg["m"] == "GET"
    assert arg["h"] == {}
    assert out[0] == {"url": "https://t.example/api", "status": 200, "body": "ok",
                      "headers": {"x-a": "b"}}


def test_python_exception_keeps_uniform_keys():
    _, out = _run({}, result=ValueError("evaluate exploded"))
    assert out == [{"url": "https://t.example/api", "status": 0,
                    "body": "evaluate exploded", "headers": {}}]


def test_string_body_passes_through_verbatim():
    raw = "return_to=/&route=email&email=a%40b.c&cf-turnstile-response=__TOKEN__"
    arg, out = _run({"method": "POST", "body": raw})
    assert arg["b"] == "return_to=/&route=email&email=a%40b.c&cf-turnstile-response=TOK"
    assert out[0]["status"] == 200


def test_dict_body_json_encodes_as_before():
    arg, _ = _run({"method": "POST", "body": {"token": "__TOKEN__", "n": 1}})
    assert arg["b"] == '{"token": "TOK", "n": 1}'


def test_none_body_yields_empty_json_object_for_post():
    arg, _ = _run({"method": "POST", "body": None})
    assert arg["b"] == "{}"


def test_absent_body_still_yields_empty_json_object_for_post():
    arg, _ = _run({"method": "POST"})
    assert arg["b"] == "{}"


def test_string_body_on_get_passed_to_js_which_drops_it():
    arg, _ = _run({"method": "GET", "body": "a=1&token=__TOKEN__"})
    assert arg["b"] == "a=1&token=TOK"


def test_postfetch_model_accepts_str_and_dict_body():
    assert PostFetch(url="https://t.example/api", body="a=1&b=2").body == "a=1&b=2"
    assert PostFetch(url="https://t.example/api", body={"a": 1}).body == {"a": 1}
    assert PostFetch(url="https://t.example/api").body is None


# ── In-page fetch shape (node) ──────────────────────────────────────

def _node_probe(args: dict, *, throw: bool = False, stub: str = None) -> dict:
    handler = ("throw new Error('boom');" if throw else
               "captured.push({u, init});" +
               (stub or "return {status: 207, text: async () => 'payload',"
                        " headers: new Headers([['X-Custom', 'v'],"
                        " ['Content-Type', 'text/html']])};"))
    harness = f"""
const fn = ({_FETCH_JS});
const captured = [];
globalThis.fetch = async (u, init) => {{ {handler} }};
(async () => {{
  const r = await fn({json.dumps(args)});
  console.log(JSON.stringify({{captured, r}}));
}})();
"""
    p = subprocess.run([NODE], input=harness, capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout)


@pytest.mark.skipif(NODE is None, reason="node not available")
def test_string_body_on_get_is_dropped():
    probe = _node_probe({"u": "https://t.example/api", "m": "GET",
                         "b": "a=1&b=2", "h": {}})
    assert "body" not in probe["captured"][0]["init"]

@pytest.mark.skipif(NODE is None, reason="node not available")
def test_post_with_headers_caller_wins_on_clash():
    probe = _node_probe({"u": "https://t.example/api", "m": "POST", "b": '{"a":1}',
                         "h": {"x-cross-site-security": "dash",
                               "Content-Type": "text/plain"}})
    assert probe["captured"][0]["init"]["headers"] == {
        "Content-Type": "text/plain", "x-cross-site-security": "dash"}
    assert probe["captured"][0]["init"]["body"] == '{"a":1}'


@pytest.mark.skipif(NODE is None, reason="node not available")
def test_post_without_headers_is_pre_change_request():
    probe = _node_probe({"u": "https://t.example/api", "m": "POST", "b": '{"a":1}', "h": {}})
    assert probe["captured"][0]["init"] == {
        "method": "POST",
        "headers": {"Content-Type": "application/json"},
        "credentials": "include",
        "body": '{"a":1}',
    }


@pytest.mark.skipif(NODE is None, reason="node not available")
@pytest.mark.parametrize("method", ["GET", "HEAD", "get"])
def test_get_and_head_send_no_body_or_content_type(method):
    probe = _node_probe({"u": "https://t.example/api", "m": method, "b": "{}", "h": {}})
    init = probe["captured"][0]["init"]
    assert "body" not in init
    assert init["headers"] == {}
    assert set(probe["r"]) == {"status", "body", "headers"}


@pytest.mark.skipif(NODE is None, reason="node not available")
def test_response_headers_surface_lowercased():
    probe = _node_probe({"u": "https://t.example/api", "m": "POST", "b": "{}", "h": {}})
    assert probe["r"] == {"status": 207, "body": "payload",
                          "headers": {"x-custom": "v", "content-type": "text/html"}}


@pytest.mark.skipif(NODE is None, reason="node not available")
def test_thrown_fetch_returns_uniform_failure_shape():
    probe = _node_probe({"u": "https://t.example/api", "m": "POST", "b": "{}", "h": {}},
                        throw=True)
    assert probe["r"] == {"status": 0, "body": "Error: boom", "headers": {}}


@pytest.mark.skipif(NODE is None, reason="node not available")
def test_manual_redirect_reaches_fetch_init():
    probe = _node_probe(
        {"u": "https://uts.example/api/email/code", "m": "POST", "b": "code=1",
         "h": {}, "rd": "manual"},
        stub="return {status: 302, text: async () => '',"
             " headers: new Headers([['Location', '/signin/create?id=abc']])};")
    assert probe["captured"][0]["init"]["redirect"] == "manual"
    assert probe["captured"][0]["init"]["method"] == "POST"
    # The stub pins the JS boundary only: it hands the engine's response back unmodified.
    # Chromium itself filters manual redirects to an opaque response (status 0, empty
    # headers) even same-origin — see the note on _FETCH_JS.
    assert probe["r"] == {"status": 302, "body": "",
                          "headers": {"location": "/signin/create?id=abc"}}


# ── wait_for / capture_location ─────────────────────────────────────

class _ChainPage(_Page):
    """Stub page returning one canned result per evaluate() call (last one repeats)."""

    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    async def evaluate(self, js, arg):
        self.calls.append(arg)
        result = self.results.pop(0) if len(self.results) > 1 else self.results[0]
        if isinstance(result, Exception):
            raise result
        return result


def _poll_stub(monkeypatch, polls):
    """Replace the blocking GET with a scripted sequence; the last item repeats."""
    calls = []
    state = {"i": 0}

    def fake_poll(url, headers, timeout_s):
        calls.append({"url": url, "headers": headers})
        item = polls[state["i"]] if state["i"] < len(polls) else polls[-1]
        state["i"] += 1
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(browser, "_poll_once", fake_poll)
    return calls


def _wait_entry(**overrides):
    entry = {"url": "https://t.example/api", "method": "POST", "body": "code=__CODE__",
             "wait_for": {"kind": "http_poll", "url": "https://inbox.example/api",
                          "regex": r"enter this code:\s*(\d{6})", "group": 1,
                          "placeholder": "__CODE__", "timeout_s": 5, "interval_s": 0.05}}
    entry.update(overrides)
    return entry


def test_wait_for_substitutes_captured_group_into_body(monkeypatch):
    polls = _poll_stub(monkeypatch, [(200, "waiting"), (200, "waiting"),
                                     (200, "enter this code: 123456")])
    page = _Page({"status": 200, "body": "ok", "headers": {}})
    out = asyncio.run(run_post_fetch(page, [_wait_entry()], "TOK"))
    assert len(polls) == 3
    assert page.calls[0]["b"] == "code=123456"
    assert page.calls[0]["h"] == {}
    assert out[0] == {"url": "https://t.example/api", "status": 200, "body": "ok",
                      "headers": {}}


def test_wait_for_substitutes_captured_group_into_headers(monkeypatch):
    _poll_stub(monkeypatch, [(200, "enter this code: 654321")])
    page = _Page({"status": 200, "body": "ok", "headers": {}})
    entry = _wait_entry(headers={"x-otp": "__OTP__"},
                        wait_for={"kind": "http_poll", "url": "https://inbox.example/api",
                                  "regex": r"enter this code:\s*(\d{6})", "group": 1,
                                  "placeholder": "__OTP__", "timeout_s": 5,
                                  "interval_s": 0.05})
    asyncio.run(run_post_fetch(page, [entry], "TOK"))
    assert page.calls[0]["h"] == {"x-otp": "654321"}
    assert page.calls[0]["b"] == "code=__CODE__"


def test_wait_for_timeout_fails_entry_and_later_entries_run(monkeypatch):
    polls = _poll_stub(monkeypatch, [(200, "no code yet")])
    page = _Page({"status": 200, "body": "ok", "headers": {}})
    entries = [
        _wait_entry(wait_for={"kind": "http_poll", "url": "https://inbox.example/api",
                              "regex": r"(\d{6})", "timeout_s": 0.1, "interval_s": 5}),
        {"url": "https://t.example/next", "method": "POST", "body": "id=__ID__"},
    ]
    out = asyncio.run(run_post_fetch(page, entries, "TOK"))
    assert len(polls) == 1
    assert len(page.calls) == 1
    assert page.calls[0] == {"u": "https://t.example/next", "m": "POST",
                             "b": "id=__ID__", "h": {}}
    assert out[0] == {"url": "https://t.example/api", "status": 0,
                      "body": "wait_for timed out after 0.1s: no match "
                              "(polls=1, errors=0)", "headers": {}}
    assert out[1]["status"] == 200


def test_poll_errors_and_5xx_are_not_matches(monkeypatch):
    _poll_stub(monkeypatch, [ConnectionError("refused"),
                             (503, "enter this code: 111111"),
                             (200, "enter this code: 222222")])
    page = _Page({"status": 200, "body": "ok", "headers": {}})
    out = asyncio.run(run_post_fetch(page, [_wait_entry()], "TOK"))
    assert page.calls[0]["b"] == "code=222222"
    assert out[0]["status"] == 200


def test_wait_for_timeout_is_clamped_to_ceiling_and_deadline(monkeypatch):
    assert browser._wait_budget({"timeout_s": 999}, None) == browser._POST_FETCH_WAIT_CEILING_S
    remaining = browser._wait_budget({"timeout_s": 120}, time.monotonic() + 2)
    assert 0 < remaining <= 2

    monkeypatch.setattr(browser, "_POST_FETCH_WAIT_CEILING_S", 0.1)
    polls = _poll_stub(monkeypatch, [(200, "no code")])
    page = _Page({"status": 200, "body": "ok", "headers": {}})
    entry = _wait_entry(wait_for={"kind": "http_poll", "url": "https://inbox.example/api",
                                  "regex": r"(\d{6})", "timeout_s": 999, "interval_s": 5})
    out = asyncio.run(run_post_fetch(page, [entry], "TOK"))
    assert len(polls) == 1
    assert out[0]["body"].startswith("wait_for timed out after 0.1s:")


# ── two-step wait_for (follow: list -> detail) ──────────────────────

def _route_stub(monkeypatch, routes):
    """Script _poll_once per URL prefix; each route's list repeats its last item.
    Longer prefixes first: the detail URL starts with the list URL's prefix."""
    calls = []
    idx = {}

    def fake_poll(url, headers, timeout_s):
        calls.append(url)
        for prefix, items in routes.items():
            if url.startswith(prefix):
                i = idx.setdefault(prefix, 0)
                idx[prefix] = i + 1
                item = items[i] if i < len(items) else items[-1]
                if isinstance(item, Exception):
                    raise item
                return item
        raise AssertionError(f"unexpected poll url: {url}")

    monkeypatch.setattr(browser, "_poll_once", fake_poll)
    return calls


def _follow_wait(**overrides):
    wait = {"kind": "http_poll", "url": "https://inbox.example/api/inbox?address=a@b.c",
            "regex": r"enter this code[^:]*:\s*(\d{6})", "group": 1,
            "placeholder": "__CODE__", "timeout_s": 5, "interval_s": 0.05,
            "follow": {"url": "https://inbox.example/api/inbox/{id}?address=a@b.c",
                       "id_regex": r'"id"\s*:\s*"([^"]+)"', "id_group": 1}}
    wait.update(overrides)
    return wait


def test_follow_two_step_substitutes_code_from_detail(monkeypatch):
    monkeypatch.setattr(browser, "_ALLOW_PRIVATE", True, raising=False)
    polls = _route_stub(monkeypatch, {
        "https://inbox.example/api/inbox/": [
            (200, '{"textContent": "enter this code: 246810"}')],
        "https://inbox.example/api/inbox?": [(200, '[{"id": "abc/1"}]')],
    })
    page = _Page({"status": 200, "body": "ok", "headers": {}})
    out = asyncio.run(run_post_fetch(page, [_wait_entry(wait_for=_follow_wait())], "TOK"))
    assert polls == ["https://inbox.example/api/inbox?address=a@b.c",
                     "https://inbox.example/api/inbox/abc%2F1?address=a@b.c"]
    assert page.calls[0]["b"] == "code=246810"
    assert out[0] == {"url": "https://t.example/api", "status": 200, "body": "ok",
                      "headers": {}}


def test_follow_absent_is_byte_identical_single_step(monkeypatch):
    polls = _poll_stub(monkeypatch, [(200, "enter this code: 123456")])
    page = _Page({"status": 200, "body": "ok", "headers": {}})
    out = asyncio.run(run_post_fetch(page, [_wait_entry()], "TOK"))
    assert page.calls == [{"u": "https://t.example/api", "m": "POST",
                           "b": "code=123456", "h": {}}]
    assert out == [{"url": "https://t.example/api", "status": 200, "body": "ok",
                    "headers": {}}]
    assert len(polls) == 1


def test_follow_detail_failures_keep_polling(monkeypatch):
    monkeypatch.setattr(browser, "_ALLOW_PRIVATE", True, raising=False)
    polls = _route_stub(monkeypatch, {
        "https://inbox.example/api/inbox/": [
            ConnectionError("detail down"), (500, "boom"),
            (200, '{"textContent": "enter this code: 135790"}')],
        "https://inbox.example/api/inbox?": [(200, '{"id": "m1"}')],
    })
    page = _Page({"status": 200, "body": "ok", "headers": {}})
    out = asyncio.run(run_post_fetch(page, [_wait_entry(wait_for=_follow_wait())], "TOK"))
    assert len(polls) == 6                       # 3 list polls, 3 detail fetches
    assert page.calls[0]["b"] == "code=135790"
    assert out[0]["status"] == 200


def test_follow_detail_errors_count_toward_timeout(monkeypatch):
    monkeypatch.setattr(browser, "_ALLOW_PRIVATE", True, raising=False)
    _route_stub(monkeypatch, {
        "https://inbox.example/api/inbox/": [ValueError("detail exploded")],
        "https://inbox.example/api/inbox?": [(200, '{"id": "m1"}')],
    })
    page = _Page({"status": 200, "body": "ok", "headers": {}})
    entries = [_wait_entry(wait_for=_follow_wait(timeout_s=0.15)),
               {"url": "https://t.example/next", "method": "POST", "body": "n=1"}]
    out = asyncio.run(run_post_fetch(page, entries, "TOK"))
    assert out[0]["status"] == 0
    assert out[0]["body"].startswith("wait_for timed out after")
    m = re.search(r"polls=(\d+), errors=(\d+)", out[0]["body"])
    assert m and int(m.group(2)) >= 1            # detail failures counted, not matches
    assert "last=follow: ValueError" in out[0]["body"]
    assert page.calls == [{"u": "https://t.example/next", "m": "POST", "b": "n=1", "h": {}}]


def test_follow_detail_shares_the_poll_budget(monkeypatch):
    """The list fetch spends the whole budget -> no detail fetch past the deadline."""
    monkeypatch.setattr(browser, "_ALLOW_PRIVATE", True, raising=False)
    calls = []

    def slow_list(url, headers, timeout_s):
        calls.append(url)
        time.sleep(0.1)
        return 200, '{"id": "m1"}'

    monkeypatch.setattr(browser, "_poll_once", slow_list)
    page = _Page({"status": 200, "body": "ok", "headers": {}})
    out = asyncio.run(run_post_fetch(
        page, [_wait_entry(wait_for=_follow_wait(timeout_s=0.05, interval_s=5))], "TOK"))
    assert calls == ["https://inbox.example/api/inbox?address=a@b.c"]
    assert out[0] == {"url": "https://t.example/api", "status": 0,
                      "body": "wait_for timed out after 0.1s: no match (polls=1, errors=0)",
                      "headers": {}}


def test_follow_list_without_id_times_out_and_later_entries_run(monkeypatch):
    monkeypatch.setattr(browser, "_ALLOW_PRIVATE", True, raising=False)
    polls = _route_stub(monkeypatch, {
        "https://inbox.example/api/inbox?": [(200, '{"messages": []}')],
    })
    page = _Page({"status": 200, "body": "ok", "headers": {}})
    entries = [_wait_entry(wait_for=_follow_wait(timeout_s=0.1, interval_s=5)),
               {"url": "https://t.example/next", "method": "POST", "body": "id=__ID__"}]
    out = asyncio.run(run_post_fetch(page, entries, "TOK"))
    assert set(polls) == {"https://inbox.example/api/inbox?address=a@b.c"}
    assert page.calls == [{"u": "https://t.example/next", "m": "POST",
                           "b": "id=__ID__", "h": {}}]
    assert out[0] == {"url": "https://t.example/api", "status": 0,
                      "body": "wait_for timed out after 0.1s: no match "
                              "(polls=1, errors=0)", "headers": {}}
    assert out[1]["status"] == 200


def test_follow_substituted_url_guard_rejects_private_host(monkeypatch):
    monkeypatch.setattr(browser, "_ALLOW_PRIVATE", False, raising=False)
    polls = _route_stub(monkeypatch, {
        "https://inbox.example/api/inbox?": [(200, '{"id": "10.1.2.3"}')],
    })
    page = _Page({"status": 200, "body": "ok", "headers": {}})
    entries = [_wait_entry(wait_for=_follow_wait(
        timeout_s=0.1, interval_s=5,
        follow={"url": "http://{id}/api/inbox",
                "id_regex": r'"id"\s*:\s*"([^"]+)"', "id_group": 1}))]
    out = asyncio.run(run_post_fetch(page, entries, "TOK"))
    assert set(polls) == {"https://inbox.example/api/inbox?address=a@b.c"}
    assert not any("10.1.2.3" in p for p in polls)   # escaped URL never requested
    assert out[0]["status"] == 0
    assert "polls=1, errors=1, last=follow rejected" in out[0]["body"]


def test_entry_without_wait_for_is_byte_identical(monkeypatch):
    def must_not_poll(*_a):
        raise AssertionError("polled without wait_for")

    monkeypatch.setattr(browser, "_poll_once", must_not_poll)
    page = _Page({"status": 200, "body": "ok", "headers": {"x-a": "b"}})
    entry = {"url": "https://t.example/api", "method": "POST",
             "body": "a=1&token=__TOKEN__",
             "headers": {"x-a": "b", "x-token": "__TOKEN__"}}
    out = asyncio.run(run_post_fetch(page, [entry], "TOK"))
    assert page.calls == [{"u": "https://t.example/api", "m": "POST",
                           "b": "a=1&token=TOK",
                           "h": {"x-a": "b", "x-token": "__TOKEN__"}}]
    assert out == [{"url": "https://t.example/api", "status": 200, "body": "ok",
                    "headers": {"x-a": "b"}}]


def test_location_capture_feeds_later_entries():
    page = _ChainPage([
        {"status": 302, "body": "", "headers": {
            "location": "https://auth.example/callback/abc123?state=x"}},
        {"status": 200, "body": "ok", "headers": {}},
    ])
    entries = [
        {"url": "https://t.example/start", "method": "POST", "body": "step=start",
         "capture_location": {"regex": r"/callback/([^?]+)", "placeholder": "__ID__"}},
        {"url": "https://t.example/create", "method": "POST", "body": "id=__ID__",
         "headers": {"x-id": "__ID__"}},
    ]
    asyncio.run(run_post_fetch(page, entries, "TOK"))
    assert page.calls[1] == {"u": "https://t.example/create", "m": "POST",
                             "b": "id=abc123", "h": {"x-id": "abc123"}}


def test_location_capture_without_location_leaves_placeholder():
    page = _ChainPage([
        {"status": 200, "body": "", "headers": {}},
        {"status": 200, "body": "ok", "headers": {}},
    ])
    entries = [
        {"url": "https://t.example/start", "method": "POST",
         "capture_location": {"regex": r"/callback/(\w+)"}},
        {"url": "https://t.example/create", "method": "POST", "body": "id=__ID__"},
    ]
    asyncio.run(run_post_fetch(page, entries, "TOK"))
    assert page.calls[1]["b"] == "id=__ID__"


# ── redirect mode ───────────────────────────────────────────────────

def test_manual_redirect_feeds_location_capture():
    page = _ChainPage([
        {"status": 302, "body": "", "headers": {
            "location": "https://uts.example/signin/create?id=9f2c17ab"}},
        {"status": 200, "body": "ok", "headers": {}},
    ])
    entries = [
        {"url": "https://uts.example/api/email/code", "method": "POST",
         "body": "code=123456", "redirect": "manual",
         "capture_location": {"regex": r"[?&]id=([^&]+)", "placeholder": "__ID__"}},
        {"url": "https://uts.example/api/signin/create", "method": "POST",
         "body": "id=__ID__"},
    ]
    out = asyncio.run(run_post_fetch(page, entries, "TOK"))
    assert page.calls[0]["rd"] == "manual"
    assert out[0]["status"] == 302                     # real status, not a followed 200
    assert page.calls[1]["b"] == "id=9f2c17ab"


def test_absent_redirect_keeps_evaluate_args_identical():
    arg, _ = _run({"method": "POST", "body": {"a": 1}})
    assert arg == {"u": "https://t.example/api", "m": "POST", "b": '{"a": 1}', "h": {}}


def test_explicit_follow_is_same_request_as_absent():
    arg, _ = _run({"method": "POST", "body": {"a": 1}, "redirect": "follow"})
    assert arg == {"u": "https://t.example/api", "m": "POST", "b": '{"a": 1}', "h": {}}


@pytest.mark.parametrize("value", ["MANUAL", "manual_redirect", "", "no-follow"])
def test_invalid_redirect_rejected_at_validation(value):
    with pytest.raises(ValueError):
        PostFetch(url="https://t.example/api", redirect=value)


class _FlowPage:
    """Minimal page for _realpage_flow: the cookie jar only fills once a post_fetch fires."""

    def __init__(self):
        self.jar = []

    async def goto(self, *a, **kw):
        pass

    async def close(self):
        pass

    async def evaluate(self, js, arg=None):
        if js is _GET_TOKEN_JS:
            return "FLOWTOKEN"
        if js is _TOKEN_SOURCE_JS:
            return "widget"
        if js == "() => navigator.userAgent":
            return "Chrome/146.0.0.0"
        if js is _FETCH_JS:
            self.jar = [{"name": "sid", "value": "SESSION"}]
            return {"status": 200, "body": "ok", "headers": {}}
        raise AssertionError(f"unexpected js: {js!r}")

    @property
    def context(self):
        return self

    async def cookies(self):
        return list(self.jar)


def test_realpage_flow_fingerprints_after_post_fetch():
    page = _FlowPage()
    result = asyncio.run(_realpage_flow(
        page, url="https://t.example/login", sitekey=None, timeout_s=30,
        pre_actions=None, post_fetch=[{"url": "https://t.example/api",
                                       "body": {"token": "__TOKEN__"}}],
        action=None, cdata=None, managed=True, t0=time.monotonic()))
    assert result["token"] == "FLOWTOKEN"
    assert result["post_fetch"][0]["status"] == 200
    assert result["cookies"] == [{"name": "sid", "value": "SESSION"}]
