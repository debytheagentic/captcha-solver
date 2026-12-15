"""post_fetch transport: caller headers, response headers, body-less GET.

No browser, no network. run_post_fetch is driven with a stub page; the in-page
request shape (header merge, body rule, status/header surfacing) is executed in
node against a mocked fetch, self-skipping when node is absent.
"""
import asyncio
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.browser import _FETCH_JS, run_post_fetch
from server import PostFetch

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

def _node_probe(args: dict, *, throw: bool = False) -> dict:
    handler = ("throw new Error('boom');" if throw else
               "captured.push({u, init});"
               "return {status: 207, text: async () => 'payload',"
               " headers: new Headers([['X-Custom', 'v'], ['Content-Type', 'text/html']])};")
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
