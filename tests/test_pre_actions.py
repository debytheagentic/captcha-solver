"""Pre-actions must survive a page navigation under the locator, and name the failure.

No browser launch and no network: a page/locator stub raises the same CDP error a
real Playwright locator reports once the page's execution context is replaced, and
the /solve check stubs the solver entry point so only server wiring is exercised.
"""
import asyncio
import socket
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.browser import run_pre_actions
from server import app

client = TestClient(app)

_PAGE_URL = "https://auth.subq.ai/u/signup/identifier"
_ACTION = {"type": "fill", "selector": "input[type=email]", "value": "alias@example.com"}
_CTX_ERROR = ("Locator.fill: CDPSession.send: Protocol error (Runtime.evaluate): "
              "Cannot find context with specified id\n"
              "Call log:\n  - waiting for locator(\"input[type=email]\")")


class _Locator:
    def __init__(self, page):
        self.page = page

    def filter(self, **kwargs):
        assert kwargs == {"visible": True}
        return self

    @property
    def first(self):
        return self

    async def fill(self, value, timeout):
        self.page.fills += 1
        if self.page.fills <= self.page.fail_fills:
            raise RuntimeError(_CTX_ERROR)


class _Page:
    def __init__(self, fail_fills=0, settle_error=None):
        self.fail_fills = fail_fills
        self.fills = 0
        self.settles = 0
        self.settle_error = settle_error
        self.locators = []

    async def wait_for_load_state(self, state, timeout):
        assert state == "domcontentloaded"
        assert timeout == 5000
        self.settles += 1
        if self.settle_error:
            raise self.settle_error

    def locator(self, selector):
        assert selector == "input[type=email]"
        self.locators.append(_Locator(self))
        return self.locators[-1]


def test_context_loss_retries_once_with_a_freshly_resolved_locator():
    page = _Page(fail_fills=1)

    asyncio.run(run_pre_actions(page, [_ACTION]))

    assert page.fills == 2
    assert len(page.locators) == 2 and page.locators[0] is not page.locators[1]
    assert page.settles == 2  # initial settle + settle before the retry


def test_context_loss_twice_raises_a_named_valueerror():
    page = _Page(fail_fills=2)

    with pytest.raises(ValueError) as ei:
        asyncio.run(run_pre_actions(page, [_ACTION]))

    msg = str(ei.value)
    assert msg.startswith("pre_action_failed: fill input[type=email]:")
    assert "Cannot find context with specified id" in msg
    assert page.fills == 2


def test_settle_timeout_is_not_fatal():
    page = _Page(settle_error=TimeoutError("page never settled"))

    asyncio.run(run_pre_actions(page, [_ACTION]))

    assert page.fills == 1
    assert page.settles == 1


@pytest.fixture
def public_dns(monkeypatch):
    """Resolve every host to a public IP so /solve never touches the network."""
    monkeypatch.setattr(
        "url_guard.socket.getaddrinfo",
        lambda *args, **kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))])


def test_solve_reports_pre_action_failure_as_400(monkeypatch, public_dns):
    """A pre-action ValueError out of the solver path is bad input, not a crash."""
    async def _fail(*args, **kwargs):
        raise ValueError("pre_action_failed: fill input[type=email]: "
                         "Cannot find context with specified id" + "\nCall log")

    monkeypatch.setattr("recaptcha.solve.solve_recaptcha_v2_realpage", _fail)
    r = client.post("/solve", json={
        "type": "recaptcha", "version": "v2", "real_page": True,
        "sitekey": "6LeIxAcTAAAAAJcZVRqyHh71UMIEGNQ_MXjiZKhI",
        "url": _PAGE_URL, "pre_actions": [_ACTION]})

    assert r.status_code == 400
    assert r.json()["detail"].startswith("pre_action_failed:")


def test_solve_rejects_a_navigate_pre_action_to_a_private_host():
    """navigate is the only pre-action that leaves the guarded page — it gets the
    same SSRF guard as url/post_fetch, before the solver is ever dispatched."""
    r = client.post("/solve", json={
        "type": "turnstile", "real_page": True, "sitekey": "0xSITEKEY",
        # A numeric public literal: _validate_urls resolves the request url too, and
        # a hostname here would make this test flake on a transient DNS outage (502).
        "url": "https://93.184.216.34/",
        "pre_actions": [{"type": "navigate",
                         "value": "http://169.254.169.254/latest/meta-data/"}]})

    assert r.status_code == 400
    assert r.json()["detail"].startswith("pre_actions.navigate.value:")
