"""browser_kwargs: platform-matching fingerprint flag, proxy, headless, GEOIP."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.browser import browser_kwargs


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in ("BROWSER_FINGERPRINT_PLATFORM", "BROWSER_HEADLESS",
                "TURNSTILE_GEOIP", "RECAPTCHA_GEOIP"):
        monkeypatch.delenv(key, raising=False)


@pytest.mark.parametrize("system,expected", [
    ("Linux", "linux"),
    ("Darwin", "macos"),
    ("Windows", "windows"),
])
def test_platform_flag_follows_host_os(monkeypatch, system, expected):
    monkeypatch.setattr("common.browser.platform.system", lambda: system)
    assert browser_kwargs("TURNSTILE")["args"] == [f"--fingerprint-platform={expected}"]


@pytest.mark.parametrize("raw,expected", [
    ("windows", "windows"),
    ("  WiNdOwS  ", "windows"),
    (" LINUX ", "linux"),
    ("macos", "macos"),
])
def test_platform_env_override(monkeypatch, raw, expected):
    monkeypatch.setenv("BROWSER_FINGERPRINT_PLATFORM", raw)
    monkeypatch.setattr("common.browser.platform.system", lambda: "Linux")
    assert browser_kwargs("TURNSTILE")["args"] == [f"--fingerprint-platform={expected}"]


@pytest.mark.parametrize("system,expected", [
    ("Linux", "linux"),
    ("Darwin", "macos"),
])
def test_invalid_platform_env_falls_back_to_host(monkeypatch, system, expected):
    monkeypatch.setenv("BROWSER_FINGERPRINT_PLATFORM", "solaris")
    monkeypatch.setattr("common.browser.platform.system", lambda: system)
    assert browser_kwargs("TURNSTILE")["args"] == [f"--fingerprint-platform={expected}"]


def test_proxy_passthrough(monkeypatch):
    monkeypatch.setattr("common.browser.platform.system", lambda: "Linux")
    kw = browser_kwargs("TURNSTILE", proxy="http://127.0.0.1:8080")
    assert kw["proxy"] == "http://127.0.0.1:8080"
    assert "proxy" not in browser_kwargs("TURNSTILE")


def test_headless_follows_env_with_per_prefix_defaults(monkeypatch):
    monkeypatch.setattr("common.browser.platform.system", lambda: "Linux")
    assert browser_kwargs("TURNSTILE")["headless"] is True
    assert browser_kwargs("RECAPTCHA")["headless"] is False

    monkeypatch.setenv("BROWSER_HEADLESS", "0")
    assert browser_kwargs("TURNSTILE")["headless"] is False
    assert browser_kwargs("RECAPTCHA")["headless"] is False

    monkeypatch.setenv("BROWSER_HEADLESS", "1")
    assert browser_kwargs("TURNSTILE")["headless"] is True
    assert browser_kwargs("RECAPTCHA")["headless"] is True


def test_prefixes_keep_humanize_and_geoip_semantics(monkeypatch):
    monkeypatch.setattr("common.browser.platform.system", lambda: "Linux")
    monkeypatch.setenv("TURNSTILE_GEOIP", "1")

    ts = browser_kwargs("TURNSTILE")
    rc = browser_kwargs("RECAPTCHA")

    assert ts["humanize"] is True and rc["humanize"] is True
    assert ts.get("geoip") is True
    assert "geoip" not in rc
    for kw in (ts, rc):
        assert kw["args"] == ["--fingerprint-platform=linux"]
