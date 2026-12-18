"""Caller cookie-jar injection (real_page) + airtight browser teardown.

Stubbed only — no network, no real browser. Flows drive fake
browser/context/page objects that record an ordered call ledger.
"""
import ast
import asyncio
import importlib
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import server as server_mod
import turnstile.offload as offload
from common.browser import (COOKIE_MAX_ENTRIES, COOKIE_MAX_VALUE_BYTES,
                            normalize_cookie_jar)
from turnstile.solve import solve_turnstile_realpage

client = TestClient(server_mod.app)
_PRIVATE_URL = "http://127.0.0.1/app"


# ── normalize_cookie_jar ──────────────────────────────────────────────

def test_normalize_defaults_and_idempotence():
    raw = [{"name": "sid", "value": "S", "expires": 1893456000,
            "httpOnly": True, "secure": True, "sameSite": "Lax"}]
    once = normalize_cookie_jar(raw, "https://uts.kiloapps.io/signin/create")
    assert once == [{"name": "sid", "value": "S", "url": "https://uts.kiloapps.io/",
                     "expires": 1893456000, "httpOnly": True, "secure": True,
                     "sameSite": "Lax"}]
    assert normalize_cookie_jar(once, "https://uts.kiloapps.io/signin/create") == once


def test_normalize_domain_defaults_path():
    out = normalize_cookie_jar(
        [{"name": "a", "value": "1", "domain": "uts.kiloapps.io"}], None)
    assert out == [{"name": "a", "value": "1", "domain": "uts.kiloapps.io", "path": "/"}]


def test_host_cookie_domain_stripped_and_logged_without_value(caplog):
    with caplog.at_level(logging.INFO, logger="common.browser"):
        out = normalize_cookie_jar(
            [{"name": "__Host-sid", "value": "SECRET-VALUE", "domain": "uts.kiloapps.io",
              "path": "/x"}], "https://uts.kiloapps.io/")
    assert out == [{"name": "__Host-sid", "value": "SECRET-VALUE",
                    "url": "https://uts.kiloapps.io/"}]
    assert "domain" not in out[0]
    assert "__Host-" in caplog.text and "1" in caplog.text
    assert "SECRET-VALUE" not in caplog.text


_BIG_JAR = [{"name": c, "value": c * 4000, "domain": "a.example"}
            for c in "abcdefghijklmnopq"]  # 17 * ~4001 bytes > 64 KiB


@pytest.mark.parametrize("jar,target,match", [
    ([{"name": "a", "value": "1"}] * (COOKIE_MAX_ENTRIES + 1), None, "cookies: at most"),
    ([{"name": "a", "value": "x" * (COOKIE_MAX_VALUE_BYTES + 1)}], None,
     r"cookies\[0\]\.value: exceeds"),
    (_BIG_JAR, None, "cookies: total name\\+value bytes"),
    ([{"value": "v"}], "https://a.example/", r"cookies\[0\]\.name"),
    ([{"name": "a"}], "https://a.example/", r"cookies\[0\]\.value"),
    ([{"name": "a", "value": 5}], "https://a.example/", r"cookies\[0\]\.value"),
    ([{"name": "a", "value": "v", "expires": "2027-01-01"}], "https://a.example/",
     r"cookies\[0\]\.expires"),
    ([{"name": "a", "value": "v", "expires": -2}], "https://a.example/",
     r"cookies\[0\]\.expires"),
    ([{"name": "a", "value": "v", "expires": True}], "https://a.example/",
     r"cookies\[0\]\.expires"),
    ([{"name": "a", "value": "v", "domain": "a.example", "url": "https://a.example/"}],
     None, r"cookies\[0\]: pass either"),
    ([{"name": "a", "value": "v", "domain": "a.example", "sameSite": "bogus"}], None,
     r"cookies\[0\]\.sameSite"),
    ([{"name": "a", "value": "v", "domain": "a.example", "secure": "yes"}], None,
     r"cookies\[0\]\.secure"),
    ([{"name": "a", "value": "v"}], None, r"cookies\[0\]: needs 'domain' or 'url'"),
    ({"name": "a"}, "https://a.example/", "cookies: must be a list"),
])
def test_normalize_rejects_bad_entries_with_named_field(jar, target, match):
    with pytest.raises(ValueError, match=match):
        normalize_cookie_jar(jar, target)


def test_validation_error_never_echoes_value():
    secret = "TOPSECRETJARVALUE" * 300
    with pytest.raises(ValueError) as ei:
        normalize_cookie_jar([{"name": "a", "value": secret}], "https://a.example/")
    assert "TOPSECRETJARVALUE" not in str(ei.value)
    assert f"cookies[0].value: exceeds {COOKIE_MAX_VALUE_BYTES} bytes" in str(ei.value)


# ── turnstile real_page stub ledger ───────────────────────────────────

def _install_turnstile_stub(monkeypatch, *, token="0.tok", hang_harvest=False,
                            close_error=False, add_error=False):
    log = {"launch": 0, "add_cookies": [], "goto": 0, "events": [],
           "page_closed": 0, "context_closed": 0, "browser_exited": 0,
           "harvest_entered": asyncio.Event()}

    class _Ctx:
        def __init__(self):
            self.jar = []

        async def add_cookies(self, cookies):
            log["add_cookies"].append(cookies)
            log["events"].append("add_cookies")
            if add_error:
                raise RuntimeError("cookie SECRETVAL rejected")
            self.jar = list(cookies)

        async def cookies(self):
            return list(self.jar)

        async def close(self):
            log["context_closed"] += 1
            log["events"].append("context_close")
            await asyncio.sleep(0)

        async def new_page(self):
            return _Page()

    class _Page:
        def __init__(self):
            self.context = _Ctx()
            self.url = "https://uts.kiloapps.io/signin/create"

        async def goto(self, *a, **k):
            log["goto"] += 1
            log["events"].append("goto")

        async def title(self):
            return "Sign in"

        async def evaluate(self, js, *a):
            from turnstile.solve import _HAS_WIDGET_JS, _GET_TOKEN_JS, _TOKEN_SOURCE_JS
            if "navigator.userAgent" in js:
                return "Chrome/146.0.0.0"
            if js is _HAS_WIDGET_JS:
                return True
            if js is _GET_TOKEN_JS:
                if hang_harvest:
                    log["harvest_entered"].set()
                    await asyncio.sleep(3600)
                return token
            if js is _TOKEN_SOURCE_JS:
                return "widget"
            return {"status": 200, "body": "{}"}

        async def close(self):
            log["page_closed"] += 1
            log["events"].append("page_close")
            await asyncio.sleep(0)
            if close_error:
                raise RuntimeError("page close failed")

    class _Browser:
        contexts = []

        async def new_context(self, **kw):
            return _Ctx()

    class _Launcher:
        async def __aenter__(self):
            return _Browser()

        async def __aexit__(self, *a):
            log["browser_exited"] += 1
            log["events"].append("browser_exit")
            return False

    async def _launch(**kw):
        log["launch"] += 1
        return _Launcher()

    async def _no_click(page, attempts=25):
        return True

    monkeypatch.setattr("turnstile.solve.cloakbrowser.launch_async", _launch)
    monkeypatch.setattr("turnstile.solve._click_turnstile_checkbox", _no_click)
    return log


def test_add_cookies_runs_before_goto_and_round_trips_into_response(monkeypatch):
    log = _install_turnstile_stub(monkeypatch)
    jar = [{"name": "oauth_state", "value": "st", "domain": "uts.kiloapps.io",
            "path": "/", "httpOnly": True, "secure": True, "sameSite": "Lax"}]

    r = asyncio.run(solve_turnstile_realpage(
        "https://uts.kiloapps.io/signin/create", "0xSITEKEY", timeout_s=30,
        cookies=jar))

    assert log["events"][:2] == ["add_cookies", "goto"]
    assert log["add_cookies"] == [jar]
    assert r["token"] == "0.tok"
    assert r["cookies"] == jar  # fingerprint read-back keeps its meaning


def test_no_cookies_never_calls_add_cookies(monkeypatch):
    log = _install_turnstile_stub(monkeypatch)

    r = asyncio.run(solve_turnstile_realpage(
        "https://uts.kiloapps.io/signin/create", "0xSITEKEY", timeout_s=30))

    assert log["add_cookies"] == []
    assert "add_cookies" not in log["events"]
    assert log["events"][0] == "goto"
    assert r["token"] == "0.tok"


def test_host_cookie_reaches_add_cookies_without_domain(monkeypatch):
    log = _install_turnstile_stub(monkeypatch)

    asyncio.run(solve_turnstile_realpage(
        "https://uts.kiloapps.io/signin/create", "0xSITEKEY", timeout_s=30,
        cookies=[{"name": "__Host-sid", "value": "v", "domain": "uts.kiloapps.io",
                  "path": "/"}]))

    sent = log["add_cookies"][0][0]
    assert "domain" not in sent
    assert sent["url"] == "https://uts.kiloapps.io/"
    assert sent["name"] == "__Host-sid" and sent["value"] == "v"


def test_add_cookies_browser_error_is_valueerror_without_values(monkeypatch):
    log = _install_turnstile_stub(monkeypatch, add_error=True)

    with pytest.raises(ValueError) as ei:
        asyncio.run(solve_turnstile_realpage(
            "https://uts.kiloapps.io/", "0xSITEKEY", timeout_s=30,
            cookies=[{"name": "a", "value": "SECRETVAL"}]))
    assert str(ei.value) == "cookies: rejected by browser (RuntimeError)"
    assert "SECRETVAL" not in str(ei.value)
    assert log["page_closed"] == 1 and log["context_closed"] == 1
    assert log["browser_exited"] == 1


def test_forced_cancellation_mid_harvest_closes_page_context_browser(monkeypatch):
    log = _install_turnstile_stub(monkeypatch, hang_harvest=True)

    async def _run():
        task = asyncio.create_task(solve_turnstile_realpage(
            "https://uts.kiloapps.io/", "0xSITEKEY", timeout_s=30,
            cookies=[{"name": "sid", "value": "v"}]))
        await log["harvest_entered"].wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(_run())

    assert log["page_closed"] == 1
    assert log["context_closed"] == 1
    assert log["browser_exited"] == 1
    assert log["events"][-3:] == ["page_close", "context_close", "browser_exit"]



def test_teardown_bounds_wedged_close_and_still_closes_context(monkeypatch):
    from common import browser as cb
    monkeypatch.setattr(cb, "_TEARDOWN_CLOSE_TIMEOUT_S", 0.05)
    events = []

    class _Ctx:
        async def close(self):
            events.append("context")

    class _Page:
        context = _Ctx()

        async def close(self):
            events.append("page-started")
            await asyncio.sleep(1)  # wedged browser close
            events.append("page-finished")

    asyncio.run(cb.close_page_context(_Page()))
    assert events == ["page-started", "context"]


def test_teardown_failure_does_not_mask_result_or_skip_context(monkeypatch):
    log = _install_turnstile_stub(monkeypatch, close_error=True)

    r = asyncio.run(solve_turnstile_realpage(
        "https://uts.kiloapps.io/", "0xSITEKEY", timeout_s=30))

    assert r["token"] == "0.tok"
    assert log["page_closed"] == 1 and log["context_closed"] == 1
    assert log["browser_exited"] == 1


def test_cancelled_teardown_completes_both_closes_then_reraises():
    from common.browser import close_page_context
    events = []
    page_started = asyncio.Event()
    ctx_started = asyncio.Event()
    release_page = asyncio.Event()
    release_ctx = asyncio.Event()

    class _Ctx:
        async def close(self):
            events.append("ctx-start")
            ctx_started.set()
            await release_ctx.wait()
            events.append("ctx-done")

    class _Page:
        context = _Ctx()

        async def close(self):
            events.append("page-start")
            page_started.set()
            await release_page.wait()
            events.append("page-done")

    async def _run():
        task = asyncio.create_task(close_page_context(_Page()))
        await page_started.wait()
        task.cancel()
        await asyncio.sleep(0.05)
        assert not task.done()
        assert not ctx_started.is_set(), "context close started before page close finished"
        release_page.set()
        await ctx_started.wait()
        task.cancel()
        await asyncio.sleep(0.05)
        assert not task.done(), "teardown returned before context close finished"
        release_ctx.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(_run())
    assert events == ["page-start", "page-done", "ctx-start", "ctx-done"]


def test_every_launch_site_bonds_close_page_context():
    expected = {"turnstile/solve.py": (3, 3), "recaptcha/solve.py": (5, 5),
                "hcaptcha/solve.py": (3, 3)}
    root = Path(__file__).resolve().parent.parent
    for rel, (want_launch, want_close) in expected.items():
        tree = ast.parse((root / rel).read_text())
        calls = [n.func for n in ast.walk(tree) if isinstance(n, ast.Call)]
        launches = sum(isinstance(f, ast.Attribute) and f.attr == "launch_async"
                       for f in calls)
        closes = sum(isinstance(f, ast.Name) and f.id == "close_page_context"
                     for f in calls)
        page_close = any(isinstance(f, ast.Attribute) and f.attr == "close"
                         and isinstance(f.value, ast.Name) and f.value.id == "page"
                         for f in calls)
        assert (launches, closes, page_close) == (want_launch, want_close, False), rel



# ── server validation + dispatch wiring ───────────────────────────────

_DISPATCH_CASES = [
    ("turnstile", "turnstile.solve", "solve_turnstile_realpage",
     {"type": "turnstile", "real_page": True, "sitekey": "0xSITEKEY"}),
    ("recaptcha", "recaptcha.solve", "solve_recaptcha_v2_realpage",
     {"type": "recaptcha", "version": "v2", "real_page": True, "sitekey": "6Lx"}),
    ("recaptcha", "recaptcha.solve", "solve_recaptcha_v3_realpage",
     {"type": "recaptcha", "version": "v3", "real_page": True, "sitekey": "6Lx"}),
    ("recaptcha", "recaptcha.solve", "solve_recaptcha_invisible_realpage",
     {"type": "recaptcha", "version": "invisible", "real_page": True, "sitekey": "6Lx"}),
    ("hcaptcha", "hcaptcha.solve", "solve_hcaptcha_realpage",
     {"type": "hcaptcha", "real_page": True,
      "sitekey": "10000000-ffff-ffff-ffff-000000000001"}),
]


@pytest.mark.parametrize("case", _DISPATCH_CASES, ids=[c[2] for c in _DISPATCH_CASES])
def test_solve_passes_normalized_jar_to_realpage_solver(monkeypatch, case):
    _, modname, fname, body = case
    monkeypatch.setattr(server_mod, "_ALLOW_PRIVATE", True)
    monkeypatch.setattr(offload, "_OFFLOAD_ENABLED", False)
    mod = importlib.import_module(modname)
    calls = []

    async def fake(*a, **k):
        calls.append(k)
        return {"token": "tok", "verify_success": True, "method": "real-page"}

    monkeypatch.setattr(mod, fname, fake)
    body = {**body, "url": _PRIVATE_URL,
            "cookies": [{"name": "sid", "value": "s"}]}

    resp = client.post("/solve", json=body)

    assert resp.status_code == 200, resp.text
    assert len(calls) == 1
    assert calls[0]["cookies"] == [{"name": "sid", "value": "s", "url": "http://127.0.0.1/"}]


@pytest.mark.parametrize("body", [
    {"type": "turnstile", "sitekey": "0xSITEKEY"},                       # route path
    {"type": "turnstile", "sitekey": "0xSITEKEY", "real_page": True,     # verify wins
     "verify_url": "https://v.example/", "verify_payload": {"a": 1}},
    {"type": "cloudflare"},                                              # not wired
    {"type": "hcaptcha", "sitekey": "k", "real_page": True, "action": "invisible"},
], ids=["route", "verify-precedence", "cloudflare", "hcaptcha-invisible"])
def test_solve_rejects_cookies_on_unwired_paths(monkeypatch, body):
    monkeypatch.setattr(server_mod, "_ALLOW_PRIVATE", True)
    monkeypatch.setattr(offload, "_OFFLOAD_ENABLED", False)
    body = {**body, "url": _PRIVATE_URL, "cookies": [{"name": "sid", "value": "s"}]}

    resp = client.post("/solve", json=body)

    assert resp.status_code == 400
    assert resp.json()["detail"].startswith("cookies: only supported for real_page")


def test_solve_rejects_bad_jar_before_any_browser_launch(monkeypatch):
    monkeypatch.setattr(server_mod, "_ALLOW_PRIVATE", True)
    monkeypatch.setattr(offload, "_OFFLOAD_ENABLED", False)
    calls = []

    async def fake(*a, **k):
        calls.append(k)
        return {"token": "tok"}

    monkeypatch.setattr("turnstile.solve.solve_turnstile_realpage", fake)
    resp = client.post("/solve", json={
        "type": "turnstile", "real_page": True, "sitekey": "0xSITEKEY",
        "url": _PRIVATE_URL,
        "cookies": [{"name": "a", "value": "x" * (COOKIE_MAX_VALUE_BYTES + 1)}],
    })

    assert resp.status_code == 400
    assert f"cookies[0].value: exceeds {COOKIE_MAX_VALUE_BYTES} bytes" in resp.json()["detail"]
    assert calls == [], "solver ran despite an invalid jar"

    resp = client.post("/solve", json={
        "type": "turnstile", "real_page": True, "sitekey": "0xSITEKEY",
        "url": _PRIVATE_URL,
        "cookies": [{"name": "a", "value": "v", "expires": "not-a-timestamp"}],
    })
    assert resp.status_code == 400
    assert "cookies[0].expires" in resp.json()["detail"]
    assert calls == []


def test_should_offload_false_when_jar_present():
    req = SimpleNamespace(real_page=False, proxy=None,
                          cookies=[{"name": "a", "value": "v"}])
    assert asyncio.run(offload.should_offload(asyncio.Lock(), req)) is False


def test_jar_values_never_logged_by_solve(monkeypatch, caplog):
    monkeypatch.setattr(server_mod, "_ALLOW_PRIVATE", True)
    monkeypatch.setattr(offload, "_OFFLOAD_ENABLED", False)

    async def fake(*a, **k):
        return {"token": "tok", "verify_success": True, "method": "real-page"}

    monkeypatch.setattr("turnstile.solve.solve_turnstile_realpage", fake)
    secret = "COOKIESECRET_9f3a"
    with caplog.at_level(logging.DEBUG):
        resp = client.post("/solve", json={
            "type": "turnstile", "real_page": True, "sitekey": "0xSITEKEY",
            "url": _PRIVATE_URL,
            "cookies": [{"name": "sid", "value": secret}],
        })
    assert resp.status_code == 200
    assert secret not in caplog.text
    assert secret not in resp.text


# ── recaptcha / hcaptcha real_page cookie seeding ─────────────────────

class _FlowCtx:
    def __init__(self, events):
        self.events = events

    async def add_cookies(self, cookies):
        self.events.append(("add_cookies", cookies))

    async def cookies(self):
        return []

    async def close(self):
        self.events.append(("context_close", None))


class _FlowPage:
    def __init__(self):
        self.events = []
        self.context = _FlowCtx(self.events)

    async def goto(self, *a, **k):
        self.events.append(("goto", None))

    async def evaluate(self, js, arg=None):
        if ("h-captcha-response" in js or "window.__rc_token" in js
                or "g-recaptcha-response" in js):
            return "tok"
        return None

    async def close(self):
        self.events.append(("page_close", None))
        await asyncio.sleep(0)

    async def frame_locator(self, sel):
        raise AssertionError("frame_locator should not be reached in these stubs")


def _install_flow_browser(monkeypatch, page):
    class _Browser:
        async def new_page(self):
            return page

    class _Launcher:
        async def __aenter__(self):
            return _Browser()

        async def __aexit__(self, *a):
            return False

    async def _launch(**kw):
        return _Launcher()

    monkeypatch.setattr("cloakbrowser.launch_async", _launch)


def _fast_asyncio(real):
    class _Fast:
        @staticmethod
        async def sleep(_s):
            return None

        def __getattr__(self, name):
            return getattr(real, name)
    return _Fast()


def test_recaptcha_v2_realpage_seeds_cookies_before_goto(monkeypatch):
    import recaptcha.solve as rsolve
    page = _FlowPage()
    _install_flow_browser(monkeypatch, page)
    monkeypatch.setattr(rsolve, "_get_keypool", lambda classifier=None: None)
    monkeypatch.setattr(rsolve, "asyncio", _fast_asyncio(asyncio))

    async def _click(*a, **k):
        return 10.0, 10.0

    monkeypatch.setattr(rsolve, "click_in_frame", _click)
    r = asyncio.run(rsolve.solve_recaptcha_v2_realpage(
        "https://uts.kiloapps.io/", sitekey="6Lx", timeout_s=30,
        cookies=[{"name": "sid", "value": "v"}]))

    assert page.events[0][0] == "add_cookies" and page.events[1][0] == "goto"
    assert page.events[0][1] == [{"name": "sid", "value": "v",
                                  "url": "https://uts.kiloapps.io/"}]
    assert ("context_close", None) in page.events
    assert r["token"] == "tok"


def test_recaptcha_v3_realpage_seeds_cookies_before_goto(monkeypatch):
    import recaptcha.solve as rsolve
    page = _FlowPage()
    _install_flow_browser(monkeypatch, page)
    monkeypatch.setattr(rsolve, "asyncio", _fast_asyncio(asyncio))

    r = asyncio.run(rsolve.solve_recaptcha_v3_realpage(
        "https://uts.kiloapps.io/", sitekey="6Lx", timeout_s=30,
        cookies=[{"name": "sid", "value": "v"}]))

    assert page.events[0][0] == "add_cookies" and page.events[1][0] == "goto"
    assert ("context_close", None) in page.events
    assert r["token"] == "tok"


def test_recaptcha_invisible_realpage_seeds_cookies_before_goto(monkeypatch):
    import recaptcha.solve as rsolve
    page = _FlowPage()
    _install_flow_browser(monkeypatch, page)
    monkeypatch.setattr(rsolve, "_get_keypool", lambda classifier=None: None)
    monkeypatch.setattr(rsolve, "asyncio", _fast_asyncio(asyncio))

    r = asyncio.run(rsolve.solve_recaptcha_invisible_realpage(
        "https://uts.kiloapps.io/", sitekey="6Lx", timeout_s=30,
        cookies=[{"name": "sid", "value": "v"}]))

    assert page.events[0][0] == "add_cookies" and page.events[1][0] == "goto"
    assert ("context_close", None) in page.events
    assert r["token"] == "tok"


def test_hcaptcha_realpage_seeds_cookies_before_goto(monkeypatch):
    import hcaptcha.solve as hsolve
    page = _FlowPage()
    _install_flow_browser(monkeypatch, page)
    monkeypatch.setattr(hsolve, "asyncio", _fast_asyncio(asyncio))

    async def _click(page, attempts=20):
        return True

    monkeypatch.setattr(hsolve, "_click_hcaptcha_checkbox", _click)
    monkeypatch.setattr(hsolve, "_has_challenge", lambda page: False)
    r = asyncio.run(hsolve.solve_hcaptcha_realpage(
        "https://uts.kiloapps.io/", sitekey=None, timeout_s=30,
        cookies=[{"name": "sid", "value": "v"}]))

    assert page.events[0][0] == "add_cookies" and page.events[1][0] == "goto"
    assert ("context_close", None) in page.events
    assert r["token"] == "tok"
