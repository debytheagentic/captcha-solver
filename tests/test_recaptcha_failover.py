"""Fail-over tests for the reCAPTCHA image challenge — stubs only.

No network and no browser: the grid, tiles, bframe and both classifiers are
local stubs. Each test drives `solve_image_challenge` and asserts what the
second-opinion pass does (or must not do).
"""
import asyncio
import io
import logging
import sys
import threading
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _grid_png(size: int = 300) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (size, size), (30, 30, 30)).save(buf, "PNG")
    return buf.getvalue()


class _Tile:
    def __init__(self, clicks):
        self._clicks = clicks

    async def click(self, **kwargs):
        self._clicks.append(True)


class _Table:
    async def wait_for_element_state(self, *a, **k):
        return None

    async def screenshot(self):
        return _grid_png()


class _BFrame:
    def __init__(self, meta, clicks):
        self.url = "https://www.google.com/recaptcha/api2/bframe?k=stub"
        self._meta = meta
        self._clicks = clicks
        self.evaluate_calls = 0

    async def evaluate(self, js):
        self.evaluate_calls += 1
        return self._meta

    async def query_selector(self, selector):
        return _Table()

    async def query_selector_all(self, selector):
        return [_Tile(self._clicks) for _ in range(self._meta["rows"] ** 2)]


class _Page:
    def __init__(self, bf):
        self.frames = [bf]


class _Classifier:
    """First-pass stub. `.keypool` is the Mistral pool (absent when attach=False)."""

    def __init__(self, verdict, keypool=None, attach=True):
        self._verdict = verdict
        self.calls = 0
        self._lock = threading.Lock()
        if attach:
            self.keypool = keypool

    def classify(self, image_b64, target, *a, **k):
        with self._lock:
            self.calls += 1
            n = self.calls
        return self._verdict(n)


class _Pool:
    def __init__(self, verdict):
        self._verdict = verdict
        self.calls = 0
        self._lock = threading.Lock()

    def classify(self, image_b64, target, *a, **k):
        with self._lock:
            self.calls += 1
            n = self.calls
        return self._verdict(n)


def _run(monkeypatch, keypool, meta, max_rounds=1):
    from recaptcha.image_solve import solve_image_challenge

    clicks = []
    bf = _BFrame(meta, clicks)
    verify = []

    async def _verify(*a, **k):
        verify.append(True)
        return 0.0, 0.0

    monkeypatch.setattr("recaptcha.image_solve.click_in_frame", _verify)
    result = asyncio.run(solve_image_challenge(_Page(bf), keypool, max_rounds=max_rounds))
    return result, clicks, verify, bf


_STATIC = {"target": "cars", "rows": 3, "cols": 3,
           "dynamic": False, "has_table": True}


def _false(_n):
    return False


def test_zero_positives_with_pool_runs_one_second_opinion(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="recaptcha.image_solve")
    # First pass: all negative. Second opinion: exactly one positive (one call).
    pool = _Pool(lambda n: n == 1)
    first = _Classifier(_false, keypool=pool)

    result, clicks, verify, _ = _run(monkeypatch, first, _STATIC)

    assert result == {"ok": True, "error": None}
    assert pool.calls == 9                       # one full pass over the same grid
    assert len(clicks) == 1                      # its positive drove the click
    assert verify == [True]                      # verify still pressed
    assert caplog.text.count("second opinion found") == 1
    assert "first pass found 0/9 for 'cars'" in caplog.text


def test_any_positive_never_calls_mistral(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="recaptcha.image_solve")
    pool = _Pool(lambda n: True)
    first = _Classifier(lambda n: n % 3 == 0, keypool=pool)  # three positives

    result, clicks, verify, _ = _run(monkeypatch, first, _STATIC)

    assert result == {"ok": True, "error": None}
    assert pool.calls == 0
    assert len(clicks) == 3
    assert verify == [True]
    assert "second opinion" not in caplog.text


def test_no_pool_zero_positives_presses_verify_without_rescue(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="recaptcha.image_solve")
    first = _Classifier(_false, attach=False)    # bare ONNX-only object

    result, clicks, verify, _ = _run(monkeypatch, first, _STATIC)

    assert result == {"ok": True, "error": None}
    assert clicks == []
    assert verify == [True]                      # identical to pre-fail-over behaviour
    assert not hasattr(first, "keypool")
    assert "second opinion" not in caplog.text


def test_unjudgeable_target_without_pool_refuses_without_verify(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="recaptcha.image_solve")
    first = _Classifier(lambda n: None, attach=False)
    meta = {**_STATIC, "target": "zebra"}

    result, clicks, verify, bf = _run(monkeypatch, first, meta)

    assert result == {"ok": False, "error": "unsupported_target: zebra"}
    assert clicks == []
    assert verify == []
    assert bf.evaluate_calls == 1                # only _challenge_meta, no verify fallback
    assert "no class mapping" in caplog.text
    assert "no Mistral pool" in caplog.text
    assert "image challenge unreadable" not in caplog.text


def test_unreadable_grid_logs_the_other_refusal_cause(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="recaptcha.image_solve")
    meta = {**_STATIC, "has_table": False}

    result, clicks, verify, _ = _run(monkeypatch, _Classifier(_false), meta)

    assert result == {"ok": False, "error": None}
    assert verify == []
    assert "image challenge unreadable" in caplog.text
    assert "no class mapping" not in caplog.text


def test_second_opinion_cap_is_one_per_solve(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="recaptcha.image_solve")
    pool = _Pool(lambda n: n == 1)               # one positive L
    first = _Classifier(_false, keypool=pool)    # always negative, every round
    dynamic = {**_STATIC, "dynamic": True}

    result, clicks, verify, _ = _run(monkeypatch, first, dynamic, max_rounds=2)

    assert result == {"ok": True, "error": None}
    assert first.calls == 18                     # two rounds x 9 tiles
    assert pool.calls == 9                       # cap=1: only the first round rescued
    assert caplog.text.count("second opinion found") == 1
    assert len(clicks) == 1
    assert verify == [True]

def test_second_opinion_failure_degrades_to_onnx_verdict(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="recaptcha.image_solve")

    class _BrokenPool:
        calls = 0

        def classify(self, *a, **k):
            self.calls += 1
            raise RuntimeError("all keys parked")

    pool = _BrokenPool()
    first = _Classifier(_false, keypool=pool)

    result, clicks, verify, _ = _run(monkeypatch, first, _STATIC)

    assert result == {"ok": True, "error": None}   # ONNX "no matches" still submits
    assert pool.calls >= 1
    assert clicks == []
    assert verify == [True]
    assert "keeping the ONNX verdict" in caplog.text

def test_out_of_vocabulary_target_does_not_rerun_mistral(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="recaptcha.image_solve")
    pool = _Pool(lambda n: False)                # would answer if called
    first = _Classifier(_false, keypool=pool)
    meta = {**_STATIC, "target": "zebra"}        # not an ONNX class

    result, clicks, verify, _ = _run(monkeypatch, first, meta)

    assert result == {"ok": True, "error": None}
    assert pool.calls == 0                       # first pass already used Mistral
    assert clicks == []
    assert verify == [True]
    assert "second opinion" not in caplog.text
