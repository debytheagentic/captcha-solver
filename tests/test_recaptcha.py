"""Regression tests for the reCAPTCHA classifier policy, unknown-target tri-state,
frame-click fallback, and SSRF DNS-retry semantics.

No network and no browser launch: every Playwright surface is a local stub.
"""
import asyncio
import io
import socket
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture
def no_keys(monkeypatch, tmp_path):
    """Make the Mistral key path resolve to a file that cannot exist."""
    from recaptcha import classifier

    missing = tmp_path / "absent.key"
    monkeypatch.setenv("SOLVER_MISTRAL_KEYFILE", str(missing))
    monkeypatch.setattr(classifier, "mistral_keyfile", lambda: missing)
    monkeypatch.setattr(classifier, "_keypool_cache", {})
    return missing


def test_auto_with_onnx_and_no_keys_returns_onnx_only(monkeypatch, no_keys):
    from recaptcha.solve import _get_keypool

    sentinel = object()
    monkeypatch.setattr("recaptcha.onnx_classifier.get_classifier", lambda: sentinel)

    assert _get_keypool("auto") is sentinel


def test_mistral_without_keys_raises_value_error(no_keys):
    from recaptcha.solve import _get_keypool

    with pytest.raises(ValueError, match="requires a Mistral key file"):
        _get_keypool("mistral")


def test_auto_with_neither_onnx_nor_keys_names_the_fix(monkeypatch, no_keys):
    from recaptcha.solve import _get_keypool

    monkeypatch.setattr("recaptcha.onnx_classifier.get_classifier", lambda: None)

    with pytest.raises(ValueError) as exc:
        _get_keypool("auto")

    assert "SOLVER_MISTRAL_KEYFILE" in str(exc.value)


class _StubOnnx:
    def classify(self, *args, **kwargs):
        raise AssertionError("known-class path must not run for an unknown target")


def test_unknown_target_without_mistral_is_unjudgeable():
    from recaptcha.onnx_classifier import HybridClassifier, _normalize_target

    assert _normalize_target("zebra") is None
    assert HybridClassifier(_StubOnnx(), None).classify("", "zebra") is None


def _grid_png(size: int = 300) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (size, size), (30, 30, 30)).save(buf, "PNG")
    return buf.getvalue()


class _Table:
    async def wait_for_element_state(self, *args, **kwargs):
        return None

    async def screenshot(self):
        return _grid_png()


class _BFrame:
    def __init__(self, meta):
        self.url = "https://www.google.com/recaptcha/api2/bframe?k=stub"
        self._meta = meta
        self.evaluate_calls = 0

    async def evaluate(self, js):
        self.evaluate_calls += 1
        return self._meta

    async def query_selector(self, selector):
        return _Table()


class _Page:
    def __init__(self, bf):
        self.frames = [bf]


class _NullKeypool:
    def classify(self, image_b64, target, *args, **kwargs):
        return None


def test_unknown_target_image_challenge_returns_structured_error(monkeypatch):
    from recaptcha.image_solve import solve_image_challenge

    bf = _BFrame({"target": "zebra", "rows": 3, "cols": 3,
                  "dynamic": False, "has_table": True})
    page = _Page(bf)
    verify_calls = []

    async def _verify(*args, **kwargs):
        verify_calls.append(True)
        return 0.0, 0.0

    monkeypatch.setattr("recaptcha.image_solve.click_in_frame", _verify)

    result = asyncio.run(solve_image_challenge(page, _NullKeypool(), max_rounds=1))

    assert result == {"ok": False, "error": "unsupported_target: zebra"}
    assert verify_calls == []
    assert bf.evaluate_calls == 1  # only _challenge_meta, never a verify fallback


class UnsupportedHumanizeSelectorError(Exception):
    pass


class _RejectingLocator:
    async def click(self, **kwargs):
        raise UnsupportedHumanizeSelectorError("Humanized selector unsupported")


class _RejectingFrameLocator:
    def locator(self, selector):
        return _RejectingLocator()


class _Mouse:
    def __init__(self):
        self.events = []

    async def move(self, x, y, steps=1):
        self.events.append(("move", x, y))

    async def down(self):
        self.events.append(("down",))

    async def up(self):
        self.events.append(("up",))


class _BoxLocator:
    def __init__(self, box):
        self._box = box

    async def bounding_box(self):
        return self._box


class _Frame:
    def __init__(self, box):
        self.url = "https://www.google.com/recaptcha/api2/anchor?k=stub"
        self._box = box

    def locator(self, selector):
        return _BoxLocator(self._box)


class _ClickPage:
    def __init__(self, box):
        self.frames = [_Frame(box)]
        self.mouse = _Mouse()

    def frame_locator(self, selector):
        return _RejectingFrameLocator()


def test_click_falls_back_to_mouse_at_box_centre():
    from common.browser import click_in_frame

    page = _ClickPage({"x": 100.0, "y": 50.0, "width": 40.0, "height": 20.0})

    assert asyncio.run(click_in_frame(page, "iframe", "#target")) == (120.0, 60.0)
    assert ("move", 120.0, 60.0) in page.mouse.events
    assert page.mouse.events[-2:] == [("down",), ("up",)]


def test_click_without_bounding_box_dispatches_nothing():
    from common.browser import click_in_frame

    page = _ClickPage(None)

    assert asyncio.run(click_in_frame(page, "iframe", "#target")) is None
    assert page.mouse.events == []


def _solve(url: str):
    from fastapi.testclient import TestClient
    import server

    return TestClient(server.app).post("/solve", json={
        "type": "recaptcha", "version": "v2", "sitekey": "6Lx", "url": url})


def test_dns_two_failures_then_success_is_200(monkeypatch):
    import server
    import url_guard

    monkeypatch.setattr(server, "_ALLOW_PRIVATE", False)
    attempts = []

    def _flaky(*args, **kwargs):
        attempts.append(True)
        if len(attempts) < 3:
            raise socket.gaierror(-2, "Name or service not known")
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))]

    async def _fake_dispatch(req):
        return {"type": "recaptcha", "token": "tok"}

    monkeypatch.setattr(url_guard.socket, "getaddrinfo", _flaky)
    monkeypatch.setattr(url_guard.time, "sleep", lambda *_: None)
    monkeypatch.setattr(server, "_dispatch", _fake_dispatch)

    resp = _solve("https://flaky-host.example/")

    assert resp.status_code == 200
    assert len(attempts) == 3


def test_dns_three_failures_is_502(monkeypatch):
    import server
    import url_guard

    monkeypatch.setattr(server, "_ALLOW_PRIVATE", False)
    attempts = []

    def _unresolvable(*args, **kwargs):
        attempts.append(True)
        raise socket.gaierror(-2, "Name or service not known")

    monkeypatch.setattr(url_guard.socket, "getaddrinfo", _unresolvable)
    monkeypatch.setattr(url_guard.time, "sleep", lambda *_: None)

    resp = _solve("https://no-such-host.invalid/")

    assert resp.status_code == 502
    assert len(attempts) == 3
    assert "DNS resolution failed" in resp.json()["detail"]


def test_private_host_is_400(monkeypatch):
    import server
    import url_guard

    monkeypatch.setattr(server, "_ALLOW_PRIVATE", False)
    monkeypatch.setattr(
        url_guard.socket, "getaddrinfo",
        lambda *args, **kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.1.2.3", 0))])

    resp = _solve("https://internal.example/")

    assert resp.status_code == 400
    assert "private/loopback host blocked" in resp.json()["detail"]
