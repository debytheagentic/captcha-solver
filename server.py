"""Captcha solver HTTP sidecar — unified endpoints."""
import asyncio
import itertools
import json
import logging
import os
import sys
import time
from collections import deque
from typing import Any, Literal, Optional, Union

from fastapi import Body, Depends, FastAPI, HTTPException, Query
from fastapi.security import HTTPBearer
from pydantic import BaseModel, Field
from url_guard import assert_public_url

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("captcha-solver")

_DESCRIPTION = """
Local captcha-solving HTTP sidecar built on **CloakBrowser** (self-hosted anti-detect
Chromium). Solves challenges by driving them in a real browser engine.

**Supported:** Turnstile · reCAPTCHA (v2 / v3 / invisible, incl. Enterprise) · hCaptcha ·
Cloudflare clearance (`cf_clearance` — full-page Managed / JS challenge) ·
AWS WAF (`aws-waf-token` — silent JS challenge).

Dispatch is by the `type` field of `POST /solve`; optional fields select the variant
(`version`, `real_page`, `verify_url`, …). `/health` is public; behind the public
domain every other path needs a Bearer token (enforced at the Caddy layer).

Caller-supplied URLs (`url`, `verify_url`, `page_url`, `post_fetch[].url`) are fetched
from the browser session and are **SSRF-guarded**: private/loopback/link-local targets
are rejected unless `SOLVER_ALLOW_PRIVATE=1`.
"""

_TAGS = [
    {"name": "solve", "description": "Solve a captcha challenge."},
    {"name": "monitoring", "description": "Liveness, current tasks, recent solve log."},
]

# Public base URL shown in the OpenAPI docs (contact + servers dropdown). The repo ships a
# neutral placeholder; the live service injects its real domain at runtime via SOLVER_PUBLIC_URL.
_PUBLIC_URL = os.getenv("SOLVER_PUBLIC_URL", "https://solver.example.com")

app = FastAPI(
    title="Captcha Solver",
    description=_DESCRIPTION,
    version="1.0.0",
    openapi_tags=_TAGS,
    contact={"name": "solver", "url": _PUBLIC_URL},
    servers=[
        {"url": _PUBLIC_URL, "description": "Public (Bearer token required)"},
        {"url": "http://127.0.0.1:8877", "description": "Local (no auth)"},
    ],
    swagger_ui_parameters={
        "docExpansion": "list",
        "persistAuthorization": True,     # keep the Bearer token across reloads
        "tryItOutEnabled": True,
        "displayRequestDuration": True,
        "filter": True,
    },
)

# Non-enforcing Bearer scheme: makes Swagger UI show an Authorize button and forward the
# token on "Try it out". auto_error=False means a missing/malformed token yields None and
# the endpoint proceeds — real enforcement stays at the Caddy layer (public domain only).
_bearer = HTTPBearer(auto_error=False, description="Bearer token (required on the public "
                     "domain; enforced by the reverse proxy). Ignored for local calls.")
SUPPORTED = ["turnstile", "recaptcha", "hcaptcha", "cloudflare", "awswaf", "botguard", "datadome", "perimeterx", "akamai", "aliyun", "arkose", "image", "ocr", "math", "clerk_protect"]
# Page-level solvers that harvest a cookie/token from the live page (no sitekey needed).
_PAGE_LEVEL = ("cloudflare", "awswaf", "botguard", "datadome", "perimeterx", "akamai", "clerk_protect")
# Browser types whose real_page path accepts a caller cookie jar (`cookies`).
_COOKIE_TYPES = ("turnstile", "recaptcha", "hcaptcha")
# Solvers that supply their own canonical URL (caller need not pass `url`).
# datadome is NOT here: the caller passes the DataDome-fronted url (+ referer) itself.
_SELF_URL = ("botguard", "perimeterx", "aliyun", "arkose", "image", "ocr", "math")
# Allow private/loopback targets only when explicitly opted in (dev/testing).
_ALLOW_PRIVATE = os.getenv("SOLVER_ALLOW_PRIVATE") == "1"

# ── Monitoring ring buffer ───────────────────────────────────────────
_solve_log = deque(maxlen=100)
# Concurrent solves of different types can run at once (per-type locks), so track
# current tasks by id rather than a single global that they'd clobber.
_solve_current: dict = {}
_task_ids = itertools.count(1)


def _is_solved(result: dict) -> bool:
    """The ONE success predicate for every solver type — the single source of truth for
    the injected `solved` field + logs. Token solvers signal via truthy `token`, realpage
    variants via `verify_success`, page-level cookie solvers via `success`/`cf_clearance`;
    a truthy value in ANY of these = solved.
    """
    return bool(result.get("token") or result.get("cf_clearance")
                or result.get("verify_success") or result.get("success")
                or result.get("result") or (result.get("value") is not None))


def _log_solve(type_: str, sitekey: Optional[str], url: str, result: dict):
    """Push a solve event to the ring buffer."""
    sitekey = sitekey or ""  # cloudflare has no sitekey
    url = url or ""          # self-hosted solvers (aliyun, botguard, ...) carry no url
    solved = _is_solved(result)
    _solve_log.appendleft({
        "type": type_,
        "sitekey": sitekey[:12] + ("..." if len(sitekey) > 12 else ""),
        "url": url[:60] + ("..." if len(url) > 60 else ""),
        "token": solved,
        "error": result.get("error"),
        "elapsed": result.get("elapsed"),
        "method": result.get("method"),
        "timestamp": time.time(),
        "success": solved and not result.get("error"),
    })


def _validate_urls(req: "SolveRequest"):
    # _ALLOW_PRIVATE stays here: tests toggle it on this module at call time.
    assert_public_url(req.url, "url", _ALLOW_PRIVATE)
    assert_public_url(req.verify_url, "verify_url", _ALLOW_PRIVATE)
    assert_public_url(req.page_url, "page_url", _ALLOW_PRIVATE)
    for pf in (req.post_fetch or []):
        assert_public_url(pf.url, "post_fetch.url", _ALLOW_PRIVATE)
        if pf.wait_for:
            assert_public_url(pf.wait_for.url, "post_fetch.wait_for.url", _ALLOW_PRIVATE)
            if pf.wait_for.follow:
                assert_public_url(pf.wait_for.follow.url,
                                  "post_fetch.wait_for.follow.url", _ALLOW_PRIVATE)
    # navigate is the only pre-action that leaves the guarded page: a real goto from
    # the solver's browser would otherwise reach any host the caller names.
    for pa in (req.pre_actions or []):
        if pa.type == "navigate":
            assert_public_url(pa.value, "pre_actions.navigate.value", _ALLOW_PRIVATE)


class PreAction(BaseModel):
    """One UI step to run before the captcha appears (real_page mode)."""
    type: str = Field(..., description="click | fill | select | press | navigate | wait",
                      examples=["click"])
    selector: Optional[str] = Field(
        None, description="Target selector. Formats: CSS (default), XPath (//…), "
        "text=…, regex=…, role=name[name='…']", examples=["text=Continue with Email"])
    value: Optional[str] = Field(
        None, description="Value for fill/select/press, seconds for wait, or the URL "
        "for navigate (a real document navigation bounded by `timeout`)")
    timeout: Optional[int] = Field(10000, description="Element wait timeout (ms)")


class Follow(BaseModel):
    """Second step of a two-step wait_for (list -> detail): the list body yields an id,
    the detail URL built from it is fetched, and the OUTER regex/group is matched
    against the DETAIL body (e.g. a nomail list payload carries only ids; the OTP code
    lives only in the detail's textContent)."""
    url: str = Field(..., description="Detail URL. `{id}` is replaced with the id found "
                     "in the list body, URL-quoted as a single path segment, and the "
                     "result is SSRF-guarded AFTER substitution so a hostile id cannot "
                     "change the host.",
                     examples=["https://inbox.example/api/inbox/{id}?address=a@b.c"])
    id_regex: str = Field(..., description="Matched against each 2xx LIST body to extract "
                          "the id; a list body without a match just means 'not yet'.",
                          examples=[r'"id"\s*:\s*"([^"]+)"'])
    id_group: Optional[int] = Field(1, description="Capturing group holding the id.")


class WaitFor(BaseModel):
    """Poll an external URL for a late input (e.g. an emailed OTP) before a post_fetch fires."""
    kind: str = Field("http_poll", description="Only http_poll is implemented.")
    url: str = Field(..., description="Polled with a plain server-side HTTP GET (no browser "
                     "session). SSRF-guarded like the other caller URLs.",
                     examples=["https://inbox.example/api/inbox?address=a@b.c"])
    headers: Optional[dict] = Field(None, description="Headers for the poll GET.",
                                    examples=[{"x-api-key": "..."}])
    regex: str = Field(..., description="Matched against each 2xx response body. Only a 2xx "
                       "body can match; errors are never treated as matches.",
                       examples=[r"enter this code[^:]*:\s*(\d{6})"])
    group: Optional[int] = Field(1, description="Capturing group substituted for the placeholder.")
    placeholder: Optional[str] = Field(
        "__CODE__", description="Replaced in THIS entry's body and headers with the captured group.")
    timeout_s: Optional[float] = Field(
        120, description="Max seconds to wait. Capped at 300 and by the solve deadline.")
    interval_s: Optional[float] = Field(5, description="Seconds between polls.")
    follow: Optional[Follow] = Field(
        None, description="Two-step poll (list -> detail): when the list body yields an "
        "id, the detail URL is fetched and THIS model's regex/group is applied to the "
        "detail body instead. Same budget; a detail fetch that errors, is non-2xx, "
        "fails the SSRF guard, or does not match is a poll error, never a match.")


class LocationCapture(BaseModel):
    """Capture part of a post_fetch response Location header for later entries."""
    regex: str = Field(..., description="Applied to the response Location header; group 1 is "
                       "substituted into SUBSEQUENT entries.", examples=[r"/signin/email/(\w+)"])
    placeholder: Optional[str] = Field(
        "__ID__", description="Placeholder replaced in later entries' body and headers.")


class PostFetch(BaseModel):
    """An API call fired from the SAME browser session after solving."""
    url: str = Field(..., description="Endpoint to call (SSRF-guarded, same as top-level url)",
                     examples=["https://target.com/api/verify"])
    method: Optional[str] = Field("POST", examples=["POST"])
    body: Optional[Union[dict, str]] = Field(
        None, description="POST body. A dict is JSON-encoded; a str is sent "
        "verbatim (use for form-urlencoded etc.). Use the literal __TOKEN__ "
        "anywhere to inject the solved token — substitution happens in both forms.",
        examples=[{"token": "__TOKEN__"}, "return_to=/&email=a@b.c&token=__TOKEN__"])
    headers: Optional[dict] = Field(
        None, description="Extra request headers, sent unchanged from the page's fetch. "
        "Forbidden ones (Host, Cookie, …) are dropped by the browser. Values are "
        "stringified.", examples=[{"x-cross-site-security": "dash"}])
    wait_for: Optional[WaitFor] = Field(
        None, description="Hold the session and poll an external URL until `regex` matches, "
        "then substitute the captured group for `placeholder` in this entry's body and "
        "headers. On timeout the entry fails (status 0) and its fetch is not fired.")
    capture_location: Optional[LocationCapture] = Field(
        None, description="Capture group 1 of this entry's Location response header and "
        "substitute it for `placeholder` in subsequent entries.")
    redirect: Optional[Literal["follow", "manual"]] = Field(
        None, description="Fetch redirect mode; absent = browser default (follow). "
        "\"manual\" stops the browser following the redirect, but Chromium returns an "
        "opaque-redirect response there (status 0, empty headers), so Location is not "
        "readable and capture_location cannot use it.")
    navigate: Optional[bool] = Field(
        False, description="Leave the page by a real document navigation (a temporary "
        "form POST carrying the substituted body as hidden fields, a plain goto for "
        "GET) instead of fetch — for redirect chains (e.g. OAuth create -> authorize "
        "-> app callback) a cross-origin fetch cannot follow: it dies with TypeError: "
        "Failed to fetch on the first cross-origin hop, while a document navigation is "
        "never CORS-checked. Result: status 200 with final_url = page.url and body = "
        "the landed document's HTML once the navigation settles (bounded by the solve "
        "deadline); 0 with the failure string otherwise. headers is always {} — a "
        "document navigation exposes no response-header map and cannot carry caller "
        "headers (they are warned about and dropped). capture_location reads "
        "final_url as usual, so a callback ?code= on the landed URL is captured.")


class SolveRequest(BaseModel):
    # Required
    type: str = Field(..., description="Captcha type — dispatch key.",
                      examples=["turnstile"])
    sitekey: Optional[str] = Field(
        None, description="Site key from the target page. Required for turnstile/recaptcha/"
        "hcaptcha; not used for type=cloudflare (page-level clearance).",
        examples=["0x4AAAAAAA..."])
    url: Optional[str] = Field(None, description="Page the captcha is on (also the intercept origin). "
                     "Required for all types except botguard (which defaults to the Google sign-in page).",
                     examples=["https://target.com"])

    # All-captcha optional
    action: Optional[str] = Field(
        None, description="Turnstile action, or reCAPTCHA v3/invisible action. "
        "For hCaptcha, the literal \"invisible\" selects the invisible-execute path.")
    cdata: Optional[str] = Field(None, description="Turnstile customer data bound into the token.")
    real_page: Optional[bool] = Field(
        False, description="Solve on the live target page (navigate + drive) instead of a stub.")
    timeout_s: Optional[int] = Field(
        60, description="Overall solve deadline (seconds). Enforced server-side; on expiry the "
        "call returns 408 and the browser is released.")
    pre_actions: Optional[list[PreAction]] = Field(None, description="Steps to run before solving (real_page).")
    post_fetch: Optional[list[PostFetch]] = Field(None, description="API calls after solving (real_page).")
    cookies: Optional[list[dict]] = Field(
        None, description="Caller cookie jar seeded into the browser context BEFORE navigation "
        "(real_page only, types turnstile/recaptcha/hcaptcha; Playwright add_cookies shape). "
        "name + value required; domain and path optional (path defaults to '/'; omitting both "
        "domain and url seeds a host-only cookie for the request url's origin; pass `url` "
        "instead of domain/path for an explicit URL-scoped cookie). Bounds: max 50 entries, "
        "4096 bytes per value, 64 KiB name+value total; out-of-bounds or invalid entries are "
        "400 and nothing is applied. `__Host-` cookies are forced host-only (domain stripped, "
        "count logged). Values are never logged, echoed, or persisted. Not accepted on "
        "route-intercept solves.")
    managed: Optional[bool] = Field(
        False, description="Turnstile real_page only: managed/interaction-only challenge "
        "(token-first polling, no upfront blocking checkbox click). Default False preserves "
        "legacy click-first behavior for global consumers.")
    proxy: Optional[str] = Field(
        None, description="Per-request proxy (scheme://user:pass@host:port). Honored for ALL "
        "solver types. No env fallback — omit to solve without proxy. For IP-bound cookies "
        "(cloudflare/awswaf/datadome/perimeterx/botguard), replay from this same proxy IP.")

    # reCAPTCHA-only
    version: Optional[str] = Field(None, description="reCAPTCHA only: v2 | v3 | invisible (default v2).")
    secret: Optional[str] = Field(None, description="reCAPTCHA v3 only: target's secret key, to also return the score.")
    enterprise: Optional[bool] = Field(False, description="reCAPTCHA only: load enterprise.js / grecaptcha.enterprise.")
    classifier: Optional[str] = Field(
        None,
        description="reCAPTCHA tile classifier for image challenges — "
        "'yolo' (local ONNX, no fallback), 'mistral' (vision API only), "
        "'hybrid' (ONNX-first + Mistral for unknown targets), "
        "'auto' or omit (hybrid if ONNX model present, else mistral). "
        "Used by v2 checkbox and by invisible real_page when a bframe "
        "image challenge appears. Ignored for pure score-based v3.")

    # solve-and-verify (turnstile)
    verify_url: Optional[str] = Field(None, description="Turnstile: verify the token from the same session at this URL.")
    verify_payload: Optional[dict] = Field(None, description="Turnstile: body for verify_url; token is injected as \"token\".")
    page_url: Optional[str] = Field(None, description="Turnstile: origin to intercept (defaults to verify_url).")

    # botguard-only (Google OAuth token extraction)
    email: Optional[str] = Field(None, description="BotGuard: account email to enter — drives the sign-in flow to the token-bearing RPC.")
    password: Optional[str] = Field(None, description="BotGuard: optional password — if set, drives to the password step and grabs the B4hajb hard-gate token instead of the MI613e lookup token.")

    # datadome-only (DataDome bot-management clearance cookie)
    referer: Optional[str] = Field(None, description="datadome: optional framing Referer so DataDome serves the same config/scoring as the real flow. The caller supplies its own site's referer (e.g. https://github.com/ when harvesting via octocaptcha). Pair with a `url` pointing at the DataDome-fronted page that loads tags.js.")

    # perimeterx-only (HUMAN/PerimeterX 'Press & Hold')
    render_flow: Optional[str] = Field(None, description="perimeterx: named site trigger that makes the gate render when it doesn't show on plain load (default 'outlook_signup'). Throwaway navigation only — NOT account creation. Pass null with a `url` for deployments whose gate renders on goto(). Harvests the _px3 clearance cookie (bound to _pxvid+IP+UA; replay under the same proxy+UA within TTL).")

    # aliyun-only (Aliyun Captcha 2.0 slide-puzzle). No sitekey — the challenge identity
    # is scene_id + prefix (prefix selects the captcha-open endpoint). Harvest-only:
    # returns {sceneId, certifyId, deviceToken, data}; the caller replays it immediately
    # into VerifyCaptchaV3 (token is session-bound + one-time-use, deviceToken time-bound).
    scene_id: Optional[str] = Field(None, description="aliyun: the SceneId of the target site's captcha (e.g. read from the page config). Required for type=aliyun.")
    prefix: Optional[str] = Field(None, description="aliyun: the captcha-open endpoint prefix (e.g. '13lbkb5' -> <prefix>.captcha-open-southeast.aliyuncs.com). Required for type=aliyun.")
    region: Optional[str] = Field(None, description="aliyun: captcha region — 'sgp' (default), 'cn', or 'intl'.")

    # arkose-only (Arkose FunCaptcha)
    public_key: Optional[str] = Field(None, description="arkose: Arkose public key from the target site's embed. Required for type=arkose.")
    game_type: Optional[str] = Field("4", description="arkose: Arkose game type (default '4').")

    # image/ocr/math
    image: Optional[str] = Field(None, description="Base64-encoded image string or data URL for image captcha")
    math_mode: Optional[str] = Field("auto", description="Math evaluation mode: auto | force_math | text (default: auto)")


# Named request examples → Swagger UI renders these as a dropdown picker on /solve.
_SOLVE_EXAMPLES = {
    "turnstile": {
        "summary": "Turnstile (route-intercept)",
        "value": {"type": "turnstile", "sitekey": "0x4AAAAAAA...", "url": "https://target.com"},
    },
    "recaptcha_v3": {
        "summary": "reCAPTCHA v3 Enterprise (score)",
        "value": {"type": "recaptcha", "version": "v3", "enterprise": True,
                  "sitekey": "6Lc...", "url": "https://target.com", "action": "login"},
    },
    "recaptcha_v2": {
        "summary": "reCAPTCHA v2 checkbox",
        "value": {"type": "recaptcha", "version": "v2", "sitekey": "6Lf...",
                  "url": "https://target.com/form", "classifier": "hybrid"},
    },
    "hcaptcha": {
        "summary": "hCaptcha (checkbox)",
        "value": {"type": "hcaptcha", "sitekey": "10000000-ffff-ffff-ffff-000000000001",
                  "url": "https://target.com"},
    },
    "turnstile_realpage": {
        "summary": "Turnstile on the live page (pre_actions + post_fetch)",
        "value": {"type": "turnstile", "real_page": True, "url": "https://app.example.com/login",
                  "pre_actions": [{"type": "fill", "selector": "input[type=email]", "value": "u@ex.com"},
                                  {"type": "click", "selector": "button[type=submit]"}],
                  "post_fetch": [{"url": "https://app.example.com/api/verify",
                                  "body": {"token": "__TOKEN__"}}]},
    },
    "cloudflare_clearance": {
        "summary": "Cloudflare clearance (cf_clearance — Managed or JS challenge)",
        "value": {"type": "cloudflare", "url": "https://protected.example.com",
                  "proxy": "http://user:pass@ip:port"},
    },
    "aws_waf": {
        "summary": "AWS WAF token (silent JS challenge → aws-waf-token)",
        "value": {"type": "awswaf", "url": "https://protected.example.com/waitlist",
                  "proxy": "http://user:pass@ip:port"},
    },
    "botguard": {
        "summary": "BotGuard (Google OAuth bgRequest token + session cookies)",
        "value": {"type": "botguard", "email": "user@example.com",
                  "password": "optional-for-hard-gate-token"},
    },
    "datadome": {
        "summary": "DataDome clearance cookie — caller passes the DataDome-fronted url (+ referer)",
        "value": {"type": "datadome",
                  "url": "https://octocaptcha.com/datadome?origin_page=github_signup_redesign",
                  "referer": "https://github.com/",
                  "proxy": "http://user:pass@ip:port"},
    },
    "akamai": {
        "summary": "Harvest an Akamai Bot Manager _abck clearance cookie (caller passes the Akamai-fronted url)",
        "value": {"type": "akamai",
                  "url": "https://www.example-akamai-site.com/",
                  "proxy": "http://user:pass@ip:port"},
    },
    "perimeterx": {
        "summary": "PerimeterX/HUMAN 'Press & Hold' → harvest _px3 clearance cookie (render_flow trigger)",
        "value": {"type": "perimeterx", "render_flow": "outlook_signup",
                  "proxy": "http://user:pass@ip:port"},
    },
    "arkose": {
        "summary": "Arkose FunCaptcha (ONNX image prediction)",
        "value": {"type": "arkose", "public_key": "0x0000000000000000000000000000000"},
    },
    "image": {
        "summary": "Base64 image OCR / math solver",
        "value": {"type": "image", "image": "data:image/png;base64,...", "math_mode": "auto"},
    },
}


# ── Response models (documentation shapes; solvers return supersets) ──
class SolveResponse(BaseModel):
    type: str = Field(..., description="Echoes the request type — the dispatch discriminator.",
                      examples=["turnstile"])
    solved: bool = Field(..., description="THE success signal. True iff the captcha was solved, "
                         "uniform across every type — read this instead of branching per-type.")
    token: Optional[str | dict] = Field(None, description="Solved token for token types (turnstile/"
                                 "recaptcha/hcaptcha). Absent for type=cloudflare (see cf_clearance); "
                                 "empty string on a failed/realpage solve — trust `solved`, not this. "
                                 "aliyun returns a dict {sceneId, certifyId, deviceToken, data}.")
    method: Optional[str] = Field(None, description="Which path solved it (route | execute | real-page | image | …).")
    elapsed: Optional[float] = Field(None, description="Solve time (seconds).")
    error: Optional[str] = Field(None, description="Set when the solve failed but returned 200.")
    landed_url: Optional[str] = Field(None, description="turnstile real-page: the URL the "
        "browser actually landed on, captured after the initial navigation and again after "
        "pre_actions (the last capture wins) — i.e. the redirect target such as an OAuth "
        "authorize URL. Also set on nav_failed (\"\" if the page never loaded).")
    landed_title: Optional[str] = Field(None, description="turnstile real-page: "
        "document.title at those same points, first 200 chars — a cheap \"is this the "
        "authorize page?\" signal that needs no DOM probe.")
    # Per-type success/detail discriminators (present only for their type):
    verify_success: Optional[bool] = Field(None, description="realpage variants: token harvested + verified.")
    success: Optional[bool] = Field(None, description="Page-level (cloudflare/awswaf): cookie obtained.")
    cf_clearance: Optional[str | dict] = Field(None, description="cloudflare: the whole cf_clearance "
                                               "cookie record. turnstile: the raw cookie VALUE (str, "
                                               "None when the origin never set one).")
    result: Optional[str] = Field(None, description="OCR text or math result for image captchas.")
    raw_text: Optional[str] = Field(None, description="Raw OCR text before math evaluation.")
    is_math: Optional[bool] = Field(None, description="Whether the captcha was evaluated as math.")
    value: Optional[int] = Field(None, description="Integer result for math captchas.")
    # Turnstile (route / real-page / verify) also carries the replay fingerprint —
    # user_agent, cf_clearance, cookies, browser.major — reuse them verbatim from the
    # same egress IP the solve ran on (see the turnstile replay note on POST /solve).
    model_config = {"extra": "allow"}  # solvers add expires_in, score, cookies, browser, post_fetch, ...


class ErrorResponse(BaseModel):
    detail: str = Field(..., description="Human-readable error message")


# Schematized non-2xx responses for /solve (422 is auto-documented by FastAPI).
_SOLVE_ERROR_RESPONSES = {
    400: {"model": ErrorResponse, "description": "Bad request — unsupported type, missing sitekey for a widget type, or an SSRF-rejected URL"},
    408: {"model": ErrorResponse, "description": "Global deadline (timeout_s) exceeded before a result"},
    500: {"model": ErrorResponse, "description": "Unhandled solver error"},
    502: {"model": ErrorResponse, "description": "URL host failed DNS resolution after one retry — transport failure, not bad input"},
}


class HealthResponse(BaseModel):
    status: str = Field(examples=["ok"])
    supported_types: list[str] = Field(examples=[["turnstile", "recaptcha", "hcaptcha"]])


class StatusResponse(BaseModel):
    services: dict[str, str]
    current: list[dict[str, Any]] = Field(description="Currently running solve tasks.")


class LogsResponse(BaseModel):
    logs: list[dict[str, Any]]
    total: int


@app.get("/health", response_model=HealthResponse, tags=["monitoring"],
         operation_id="health",
         summary="Liveness + supported types (public, no auth)")
async def health():
    """Public liveness probe. Lists the captcha types this service can solve."""
    return {"status": "ok", "supported_types": SUPPORTED}


def _extract(req: SolveRequest):
    """Unpack pre_actions + post_fetch for realpage endpoints."""
    actions = [a.model_dump() for a in req.pre_actions] if req.pre_actions else None
    fetches = [f.model_dump() for f in req.post_fetch] if req.post_fetch else None
    return actions, fetches


async def _dispatch(req: SolveRequest) -> dict:
    """Run the actual solver for req.type/version and return its result dict.

    Result always carries a top-level "type"; the caller logs + returns it.
    """
    if req.type in ("image", "ocr", "math"):
        from ocr.solve import solve_image_captcha
        mode = "force_math" if req.type == "math" else ("text" if req.type == "ocr" else (req.math_mode or "auto"))
        r = await solve_image_captcha(req.image, math_mode=mode)
        return {**r, "type": req.type}

    if req.type == "turnstile":
        from turnstile.solve import solve_turnstile, solve_and_verify, solve_turnstile_realpage
        # route-intercept turnstile raises TimeoutError on no-token; catch it here so an
        # unsolved turnstile returns a uniform 200 {error}, not a collision with the real
        # asyncio deadline (408).
        try:
            # Each mode becomes a zero-arg closure so the hybrid router can pick the lane
            # (local seat vs SCTG pool offload) without duplicating the per-mode plumbing.
            if req.verify_url and req.verify_payload:
                kind = "verify"

                async def _local():
                    return await solve_and_verify(
                        req.sitekey, req.verify_url, req.verify_payload, req.action,
                        cdata=req.cdata, page_url=req.page_url, proxy=req.proxy)
            elif req.real_page:
                actions, fetches = _extract(req)
                kind = "real_page"

                async def _local():
                    return await solve_turnstile_realpage(
                        req.url, req.sitekey, req.timeout_s, actions, fetches,
                        action=req.action, cdata=req.cdata, proxy=req.proxy,
                        managed=bool(req.managed), cookies=req.cookies)
            else:
                kind = "route"

                async def _local():
                    return await solve_turnstile(
                        req.sitekey, req.url, req.action, req.cdata, proxy=req.proxy)
            from turnstile.solve import _solve_lock
            from turnstile.offload import solve_turnstile_maybe_offload
            r = await solve_turnstile_maybe_offload(req, _local, kind, lock=_solve_lock)
        except TimeoutError as e:
            r = {"token": "", "error": str(e), "method": "route"}
        return {"type": "turnstile", **r}

    if req.type == "hcaptcha":
        from hcaptcha.solve import solve_hcaptcha, solve_hcaptcha_invisible, solve_hcaptcha_realpage
        if req.action == "invisible":
            r = await solve_hcaptcha_invisible(req.sitekey, req.url, proxy=req.proxy)
        elif req.real_page:
            actions, fetches = _extract(req)
            r = await solve_hcaptcha_realpage(
                req.url, req.sitekey, req.timeout_s, actions, fetches, proxy=req.proxy,
                cookies=req.cookies)
        else:
            r = await solve_hcaptcha(req.sitekey, req.url, proxy=req.proxy)
        return {"type": "hcaptcha", **r}

    if req.type == "cloudflare":
        from cloudflare.solve import solve_cf_clearance
        actions, fetches = _extract(req)
        r = await solve_cf_clearance(req.url, req.proxy, req.timeout_s, actions, fetches)
        return {"type": "cloudflare", **r}

    if req.type == "awswaf":
        from awswaf.solve import solve_aws_waf
        actions, fetches = _extract(req)
        r = await solve_aws_waf(req.url, req.proxy, req.timeout_s, actions, fetches)
        return {"type": "awswaf", **r}

    if req.type == "botguard":
        from botguard.solve import solve_botguard
        actions, _ = _extract(req)
        r = await solve_botguard(
            url=req.url, email=req.email, password=req.password,
            proxy=req.proxy, timeout_s=req.timeout_s or 90, pre_actions=actions)
        return {"type": "botguard", **r}

    if req.type == "datadome":
        from datadome.solve import solve_datadome
        r = await solve_datadome(
            url=req.url, referer=req.referer,
            proxy=req.proxy, timeout_s=req.timeout_s or 60)
        return {"type": "datadome", **r}

    if req.type == "perimeterx":
        from perimeterx.solve import solve_perimeterx
        r = await solve_perimeterx(
            url=req.url, render_flow=req.render_flow or "outlook_signup",
            proxy=req.proxy, timeout_s=req.timeout_s or 200)
        return {"type": "perimeterx", **r}

    if req.type == "akamai":
        from akamai.solve import solve_akamai
        actions, fetches = _extract(req)
        r = await solve_akamai(req.url, req.proxy, req.timeout_s or 90, actions, fetches)
        return {"type": "akamai", **r}

    if req.type == "clerk_protect":
        from clerk_protect.solve import solve_clerk_protect
        actions, _ = _extract(req)
        # Navigation / attestation failures (proxy refused, ERR_INVALID_AUTH_CREDENTIALS,
        # timeout) surface as a structured 200 {solved: false, error}, not a 500.
        try:
            r = await solve_clerk_protect(
                url=req.url, proxy=req.proxy,
                timeout_s=req.timeout_s or 45, pre_actions=actions)
            return {"type": "clerk_protect", **r}
        except Exception as e:
            log.warning("clerk_protect solve failed: %s", e)
            return {"type": "clerk_protect", "solved": False, "error": str(e)}

    if req.type == "aliyun":
        # Dispatch to a SUBPROCESS (aliyun._run), not an inline await. The drag trajectory
        # depends on precise CDP Input.dispatchMouseEvent timing that is fidelity-sensitive
        # to running on the MAIN thread with a clean event loop. Proven empirically:
        #   asyncio.run(solve_aliyun) on main thread   -> 3/3 T001
        #   awaited on uvicorn's loop                  -> 0/12 F001
        #   asyncio.run inside asyncio.to_thread       -> 0/12 F001 (off main thread)
        # A subprocess runs its own main-thread asyncio.run, exactly reproducing the
        # working direct-call conditions -> T001.
        import os as _os
        _to = req.timeout_s or 90
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "aliyun._run",
            req.scene_id or "", req.prefix or "", req.region or "sgp",
            str(_to), req.proxy or "",
            cwd=_os.path.dirname(_os.path.abspath(__file__)),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        try:
            out, err = await asyncio.wait_for(proc.communicate(), timeout=_to + 30)
        except asyncio.TimeoutError:
            proc.kill()
            return {"type": "aliyun", "solved": False, "error": "subprocess deadline"}
        r = {"solved": False, "error": "no result from runner"}
        for line in (out or b"").decode(errors="replace").splitlines():
            if line.startswith("__ALIYUN_RESULT__"):
                r = json.loads(line[len("__ALIYUN_RESULT__"):])
                break
        return {"type": "aliyun", **r}

    if req.type == "arkose":
        from arkose.solve import solve_arkose
        actions, _ = _extract(req)
        r = await solve_arkose(
            public_key=req.public_key or "", page_url=req.url,
            game_type=req.game_type or "4", proxy=req.proxy,
            timeout_s=req.timeout_s or 120, pre_actions=actions)
        return {"type": "arkose", **r}

    # reCAPTCHA
    from recaptcha.solve import (
        solve_recaptcha_v3, solve_recaptcha_v3_realpage, solve_recaptcha_invisible,
        solve_recaptcha_invisible_realpage,
        solve_recaptcha_v2, solve_recaptcha_v2_realpage,
    )
    version = req.version or "v2"  # default v2 (checkbox)
    if version == "v3":
        if req.real_page:
            actions, _ = _extract(req)
            r = await solve_recaptcha_v3_realpage(
                req.url, req.sitekey, req.action or "submit",
                enterprise=req.enterprise, timeout_s=req.timeout_s,
                pre_actions=actions, proxy=req.proxy, cookies=req.cookies)
        else:
            r = await solve_recaptcha_v3(
                req.sitekey, req.url, req.action or "submit",
                req.secret, enterprise=req.enterprise, proxy=req.proxy)
    elif version == "invisible":
        if req.real_page:
            actions, _ = _extract(req)
            r = await solve_recaptcha_invisible_realpage(
                req.url, req.sitekey, req.action or "submit",
                enterprise=req.enterprise, timeout_s=req.timeout_s,
                pre_actions=actions, proxy=req.proxy,
                classifier=req.classifier, cookies=req.cookies)
        else:
            r = await solve_recaptcha_invisible(
                req.sitekey, req.url, req.action or "submit",
                enterprise=req.enterprise, proxy=req.proxy)
    elif version == "v2":
        if req.real_page:
            actions, fetches = _extract(req)
            r = await solve_recaptcha_v2_realpage(
                req.url, req.sitekey, actions, fetches,
                timeout_s=req.timeout_s, proxy=req.proxy,
                classifier=req.classifier, cookies=req.cookies)
        else:
            r = await solve_recaptcha_v2(
                req.sitekey, req.url, enterprise=req.enterprise,
                proxy=req.proxy, classifier=req.classifier)
    else:
        raise HTTPException(400, f"Unknown version: {version}. Use v3|invisible|v2")
    return {"type": "recaptcha", **r}


@app.post("/solve", response_model=SolveResponse, tags=["solve"],
          operation_id="solve",
          dependencies=[Depends(_bearer)],
          summary="Solve a captcha (dispatch by type)",
          responses=_SOLVE_ERROR_RESPONSES)
async def solve(req: SolveRequest = Body(..., openapi_examples=_SOLVE_EXAMPLES)):
    """Solve any supported captcha and return the token.

    Dispatch is by `type`; the variant is selected by optional fields:

    - **Turnstile** — default route-intercept; `verify_url`+`verify_payload` to
      solve-and-verify; `real_page:true` to drive the live page (pre_actions/post_fetch).
      Every turnstile answer carries the replay fingerprint: `user_agent`, `cf_clearance`,
      `cookies` and `browser.major` (Chrome major, for picking a matching `curl_cffi`
      impersonation). On the route path the solver loads the real page first so
      Cloudflare's JSD can set `cf_clearance`. A caller replaying the token over
      curl_cffi/HTTP MUST reuse all four verbatim — same egress IP, same UA, same cookie
      jar — otherwise the origin answers `403 browser_check_failed`.
    - **reCAPTCHA** — `version`: `v2` (checkbox + Mistral image fallback, `real_page` supported),
      `v3` (score; pass `secret` to also return the score; `real_page` supported),
      `invisible` (execute path; `real_page` supported — required for Enterprise keys that
      403 `enterprise.js?render=<sitekey>` on stub pages). `enterprise:true` for Enterprise keys.
    - **hCaptcha** — default checkbox (Mistral image/drag fallback); `action:"invisible"`
      for the execute path; `real_page:true` for the live page.
    - **cloudflare** — pass the full-page Cloudflare interstitial (Managed or JS challenge)
      and return the `cf_clearance` cookie + `user_agent` + all cookies. No `sitekey`;
      pass `proxy` so the cookie is bound to a replayable IP. See the README for the
      replay contract (IP + JA3 + UA must match).
    - **awswaf** — navigate an AWS-WAF-protected URL, let the silent JS challenge set
      `aws-waf-token`, and return it + `user_agent` + all cookies. No `sitekey`; pass
      `proxy` (same IP-bound replay contract as cloudflare). Silent challenge only —
      no interactive visual-puzzle support.
    - **clerk_protect** — navigate any Clerk-fronted URL (no `sitekey`) and return the
      Clerk Protect attestation bundle: `token` (`__clerk_protect_token`) + `protect_params`,
      `cookies`, `user_agent`, `publishable_key`, `fapi_url`, `client_id`. Replay from the
      same proxy IP with this exact jar/UA and do it immediately — the attestation is
      short-lived and bound to the session that minted it. `pre_actions` can open the
      sign-in/sign-up form first when ClerkJS only loads after that interaction.

    **Success signal:** every response carries a uniform top-level `solved` bool — read
    it and don't branch per-type. Type-specific detail still rides along (`token`,
    `cf_clearance`, `score`, `expires_in`, `cookies`, `user_agent`, `post_fetch`, …).

    **Error contract (two rules):** a solve that ran but didn't succeed returns **200**
    with `solved:false` + `error` set. A **4xx/5xx** means the request never solved —
    FastAPI's `{detail}` envelope (400 bad input, 408 timeout, 422 schema, 500 crash,
    502 URL host did not resolve — bounded 3-attempt retry, then treated as transport
    failure).
    So: 2xx → read `solved`; non-2xx → read `detail`. Never both.
    """
    if req.type not in SUPPORTED:
        raise HTTPException(400, f"Unsupported type: {req.type}. Supported: {SUPPORTED}")
    # Self-URL solvers default their own canonical URL so downstream logging has a str.
    if req.type == "botguard" and not req.url:
        req.url = "https://accounts.google.com/signin/v2/identifier?flowName=GlifWebSignIn"
    if req.type == "perimeterx" and not req.url:
        # PerimeterX press-hold gate is reached via the new-@outlook.com-mailbox flow.
        req.url = ("https://go.microsoft.com/fwlink/p/?linkid=2125440"
                   "&clcid=0x409&culture=en-us&country=us")
    if not req.url and req.type not in _SELF_URL:  # goto("") is meaningless
        raise HTTPException(400, "url is required")
    if req.type == "aliyun" and (not req.scene_id or not req.prefix):
        raise HTTPException(400, "scene_id and prefix are required for type=aliyun")
    if req.type == "arkose" and not req.public_key:
        raise HTTPException(400, "public_key is required for type=arkose")
    if req.type in ("image", "ocr", "math"):
        if not req.image:
            raise HTTPException(400, "image is required for image captcha")
    if req.type not in _PAGE_LEVEL and req.type not in ("aliyun", "arkose", "image", "ocr", "math") and not req.sitekey:
        raise HTTPException(400, f"sitekey is required for type={req.type}")
    _validate_urls(req)
    if req.cookies is not None:
        turnstile_verify = (req.type == "turnstile" and req.verify_url and req.verify_payload)
        hcaptcha_invisible = (req.type == "hcaptcha" and req.action == "invisible")
        if (req.type not in _COOKIE_TYPES or not req.real_page
                or turnstile_verify or hcaptcha_invisible):
            raise HTTPException(400, "cookies: only supported for real_page solves of "
                                     + "/".join(_COOKIE_TYPES))
        try:
            from common.browser import normalize_cookie_jar
            req.cookies = normalize_cookie_jar(req.cookies, req.url)
        except ValueError as e:
            raise HTTPException(400, str(e))

    sk = req.sitekey or ""  # cloudflare has no sitekey
    log.info("Solve: type=%s sitekey=%s url=%s", req.type, sk[:12], req.url)

    task_id = next(_task_ids)
    _url = req.url or ""   # self-hosted solvers (aliyun, botguard, ...) carry no url
    _solve_current[task_id] = {
        "type": req.type,
        "sitekey": sk[:12] + ("..." if len(sk) > 12 else ""),
        "url": _url[:60] + ("..." if len(_url) > 60 else ""),
        "version": req.version or None,
        "started_at": time.time(),
    }
    try:
        # Global deadline: a hung browser can't wedge the per-type lock forever — the
        # timeout cancels the coroutine, releasing the lock (caller sees 408). A solver's
        # own no-token TimeoutError is caught INSIDE _dispatch, so a bare TimeoutError
        # here is only ever the real deadline.
        async with asyncio.timeout(req.timeout_s or 60):
            result = await _dispatch(req)
        # ONE success signal for every type — callers read result["solved"], never branch.
        result["solved"] = _is_solved(result)
        _log_solve(req.type, req.sitekey, req.url, result)
        return result
    except (TimeoutError, asyncio.TimeoutError):
        raise HTTPException(408, f"solve timed out after {req.timeout_s or 60}s")
    except HTTPException:
        raise
    except ValueError as e:
        # Bad optional params (e.g. classifier not in yolo|mistral|hybrid|auto)
        raise HTTPException(400, str(e))
    except Exception as e:
        log.error("Solve failed: %s", e, exc_info=True)
        raise HTTPException(500, str(e))
    finally:
        _solve_current.pop(task_id, None)


@app.get("/logs", response_model=LogsResponse, tags=["monitoring"],
         operation_id="getLogs",
         dependencies=[Depends(_bearer)],
         summary="Recent solve events (ring buffer)")
async def get_logs(lines: int = Query(50, ge=1, le=200, description="How many recent events (max 200)")):
    """Last N solve events (max 200). Tokens are recorded as a boolean, never stored.
    `total` is the full ring-buffer size; `logs` is the requested slice of it."""
    # lines is already clamped to [1,200] by Query(ge/le) — no re-clamp needed.
    return {"logs": list(_solve_log)[:lines], "total": len(_solve_log)}


@app.get("/status", response_model=StatusResponse, tags=["monitoring"],
         operation_id="status",
         dependencies=[Depends(_bearer)],
         summary="Service status + currently running tasks")
async def solver_status():
    """Per-type online status and the list of in-flight solve tasks."""
    return {
        "services": {t: "online" for t in SUPPORTED},
        "current": list(_solve_current.values()),
    }


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "8877"))
    uvicorn.run(app, host="0.0.0.0", port=port)
