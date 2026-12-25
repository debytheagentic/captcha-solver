"""Shared browser helpers for the captcha solvers.

Single source for selector resolution, pre-action execution, per-solver browser
kwargs, and the post_fetch loop. All caller values reach the browser as evaluate()
args, never interpolated into JS source (injection-safe).
"""
import asyncio
import json
import logging
import os
import platform
import re
import time
from urllib.error import HTTPError
from urllib.parse import parse_qsl, quote, urlsplit
from urllib.request import Request, urlopen

from url_guard import assert_public_url

log = logging.getLogger(__name__)

# wait_for bounds: the hard ceiling wins over the entry's timeout_s, and both are
# further clipped by the solve's own deadline.
_POST_FETCH_WAIT_CEILING_S = 300.0
_POST_FETCH_WAIT_DEFAULT_S = 120.0
_POST_FETCH_POLL_INTERVAL_S = 5.0
_POLL_MAX_BYTES = 1 << 20

# Follow URLs get the same SSRF guard after id substitution; mirrors server.py's dev
# opt-in (tests toggle it on this module at call time).
_ALLOW_PRIVATE = os.getenv("SOLVER_ALLOW_PRIVATE") == "1"

# Parameterized fetch: caller values (url, method, body, headers, redirect) arrive as
# evaluate() args, NEVER interpolated into JS source — safe against quotes/injection.
# GET/HEAD carry no body (fetch throws on one); Content-Type is only implied by a
# JSON body, and caller headers win on a clash. Response headers come back lowercased.
# `r.url` is the landed URL: the redirect target under the default "follow" mode, but
# only the URL fetched under "manual". `rd` is sent only for a non-default mode, so the
# init object is otherwise exactly the pre-existing request. Chromium answers
# redirect:"manual" with an opaque-redirect response (status 0, type "opaqueredirect",
# empty headers) even same-origin — Location is not readable there; that is why the
# followed URL is returned too.
_FETCH_JS = (
    "async ({u, m, b, h, rd}) => { try {"
    " const bodiless = ['GET', 'HEAD'].includes(m.toUpperCase());"
    " const headers = bodiless ? {...h} : {'Content-Type': 'application/json', ...h};"
    " const init = {method: m, headers, credentials: 'include'};"
    " if (rd) init.redirect = rd;"
    " if (!bodiless) init.body = b;"
    " const r = await fetch(u, init);"
    " return {status: r.status, body: await r.text(), url: r.url,"
    " headers: Object.fromEntries(r.headers)};"
    " } catch(e) { return {status: 0, body: String(e), headers: {}, url: ''}; } }"
)


async def resolve_selector(page, selector: str, timeout: int = 10000):
    """Resolve a selector string to a Playwright locator.

    Supports:
      - CSS (default): input[type=email]
      - XPath:         //button[@type='submit']
      - Text:          text=Continue with Email
      - Regex:         regex=Continue.*Email
      - Role:          role=button[name='Submit']
    """
    if selector.startswith("//") or selector.startswith("(//"):
        return page.locator(f"xpath={selector}")
    if selector.startswith("text="):
        return page.get_by_text(selector[5:], exact=False)
    if selector.startswith("regex="):
        return page.locator(f"text=/{selector[6:]}/")
    if selector.startswith("role="):
        m = re.match(r"role=(\w+)(?:\[name=['\"](.+?)['\"]\])?", selector)
        if m:
            role, name = m.group(1), m.group(2)
            kwargs = {"name": name} if name else {}
            return page.get_by_role(role, **kwargs)
    return page.locator(selector)


async def _locator_action(loc, atype: str, selector: str, value: str, timeout: int):
    """Run a locator pre-action, retrying on the raw Playwright locator when the
    humanize engine rejects the selector shape (.filter()/.first chaining)."""
    try:
        if atype == "click":
            await loc.click(timeout=timeout)
        elif atype == "fill":
            await loc.fill(value, timeout=timeout)
        else:
            await loc.select_option(value, timeout=timeout)
    except Exception as e:
        if ("UnsupportedHumanizeSelectorError" not in type(e).__name__
                and "isolated-world resolver" not in str(e)):
            raise
        log.debug("Humanized %s unsupported for %s, falling back to unhumanized: %s",
                  atype, selector, e)
        impl = loc._impl_obj
        if atype == "click":
            await impl.click(timeout=timeout)
        elif atype == "fill":
            await impl.fill(value, timeout=timeout)
        else:
            await impl.select_option(value, timeout=timeout)


# Reasons the humanized frame_locator click cannot run: the engine rejects the
# selector chain, or the comma-alternative iframe selector matches more than one
# frame (Playwright strict mode). Both degrade to the measured mouse gesture.
_CLICK_FALLBACK_REASONS = ("isolated-world resolver", "Humanized selector",
                           "strict mode violation")


def _click_fallback_needed(e: Exception) -> bool:
    if "UnsupportedHumanizeSelector" in type(e).__name__:
        return True
    msg = str(e)
    return any(marker in msg for marker in _CLICK_FALLBACK_REASONS)


async def _frame_box(page, hint: str, selector: str):
    """Bounding box (main-frame relative) of `selector` in the first frame whose
    URL contains `hint`; None when no such frame or the element has no box."""
    for fr in page.frames:
        try:
            if hint in (fr.url or ""):
                box = await fr.locator(selector).bounding_box()
                if box:
                    return box
        except Exception:
            continue
    return None


async def click_in_frame(page, iframe_selector: str, target_selector: str,
                         timeout: int = 8000, frame_hint: str = None):
    """Click `target_selector` inside an iframe, surviving humanize=True.

    Tries the humanized frame_locator path first. When the engine rejects the
    chained frame selector (UnsupportedHumanizeSelectorError / isolated-world
    resolver), or the iframe selector is ambiguous (Playwright strict mode),
    falls back to a real mouse gesture at the element's centre, measured through
    page.frames — no blind clicks, no body fallback.

    Returns the gesture coordinates, or None when no click was dispatched.
    The humanized path reports (0.0, 0.0) if its click point cannot be measured.
    """
    hint = frame_hint or "/anchor"
    try:
        await page.frame_locator(iframe_selector).locator(target_selector).click(
            timeout=timeout)
        box = await _frame_box(page, hint, target_selector)
        if box:
            cx = box["x"] + box["width"] / 2.0
            cy = box["y"] + box["height"] / 2.0
            log.info("click_in_frame: humanized click %s >> %s at %.0f,%.0f",
                     iframe_selector, target_selector, cx, cy)
            return cx, cy
        log.info("click_in_frame: humanized click %s >> %s (no box to report)",
                 iframe_selector, target_selector)
        return 0.0, 0.0
    except Exception as e:
        if not _click_fallback_needed(e):
            raise
        log.info("click_in_frame: %s >> %s unusable (%s); mouse fallback",
                 iframe_selector, target_selector, str(e).splitlines()[0])

    box = await _frame_box(page, hint, target_selector)
    if not box:
        log.warning("click_in_frame: no bounding box for %s in frame %r; not clicking",
                    target_selector, hint)
        return None
    cx = box["x"] + box["width"] / 2.0
    cy = box["y"] + box["height"] / 2.0
    dx = min(6.0, box["width"] / 4.0)
    dy = min(4.0, box["height"] / 4.0)
    await page.mouse.move(cx - dx, cy - dy, steps=9)
    await page.mouse.move(cx, cy, steps=4)
    await page.mouse.down()
    await asyncio.sleep(0.05)
    await page.mouse.up()
    log.info("click_in_frame: mouse gesture at %.0f,%.0f (%s in %s frame)",
             cx, cy, target_selector, hint)
    return cx, cy


_CONTEXT_LOST = ("Cannot find context", "Execution context was destroyed",
                 "Execution context is not available")


def _first_line(e: Exception) -> str:
    return (str(e).splitlines() or [""])[0]


async def _settle(page):
    """Best-effort wait for the document to settle; a page that never does is not fatal."""
    try:
        await page.wait_for_load_state("domcontentloaded", timeout=5000)
    except Exception as e:
        log.debug("Pre-action settle skipped: %s", _first_line(e))


async def _locator_once(page, atype: str, selector: str, value: str, timeout: int):
    loc = (await resolve_selector(page, selector, timeout)).filter(visible=True).first
    await _locator_action(loc, atype, selector, value, timeout)


async def run_pre_actions(page, actions: list):
    """Execute a list of pre-actions before solving.

    Each action: {"type": "click|fill|select|press|navigate|wait", "selector": "...",
                  "value": "...", "timeout": N}
    A navigate action is a real document navigation to `value` (page.goto, bounded by
    the action timeout) — the caller drives the entry page itself before the widget
    mounts. It clicks nothing and fills nothing, and the URL is a value, never JS.
    Each selector resolves to its first *visible* match: a page carrying both a hidden
    mobile and a visible desktop copy of the same control is neither a Playwright
    strict-mode error nor a click that waits forever on the hidden copy.

    A page that navigates on load (Auth0 identity pages) replaces the execution context
    the locator resolved against, so the action dies mid-flight. That failure is retried
    ONCE after a re-settle, with a freshly resolved locator. Any failure that survives
    becomes ValueError("pre_action_failed: ...") — the server maps that to 400, so a
    mis-sequenced pre-action is distinguishable from a dead solver seat.
    """
    await _settle(page)
    for i, action in enumerate(actions):
        atype = action.get("type", "")
        selector = action.get("selector", "")
        value = action.get("value", "")
        timeout = action.get("timeout", 10000)
        log.info("Pre-action %d: %s %s", i + 1, atype, (selector or "")[:60])
        if atype in ("click", "fill", "select"):
            try:
                await _locator_once(page, atype, selector, value, timeout)
            except Exception as e:
                if not any(m in str(e) for m in _CONTEXT_LOST):
                    raise ValueError(
                        f"pre_action_failed: {atype} {selector}: {_first_line(e)}") from e
                log.info("Pre-action %d: execution context replaced, retrying %s",
                         i + 1, selector[:60])
                await _settle(page)
                try:
                    await _locator_once(page, atype, selector, value, timeout)
                except Exception as e2:
                    raise ValueError(
                        f"pre_action_failed: {atype} {selector}: {_first_line(e2)}") from e2
        elif atype == "press":
            await page.keyboard.press(value)
        elif atype == "navigate":
            try:
                await page.goto(value, wait_until="domcontentloaded", timeout=timeout)
            except Exception as e:
                raise ValueError(
                    f"pre_action_failed: navigate {value}: {_first_line(e)}") from e
        elif atype == "wait":
            await asyncio.sleep(float(value or 1))
        else:
            log.warning("Unknown pre-action type: %s", atype)
        await asyncio.sleep(0.5)


def _fingerprint_platform() -> str:
    """CloakBrowser fingerprint platform: must match the host OS (Linux binaries spoof
    Windows by default while fonts/GPU come from the host, which anti-bot checks flag).
    BROWSER_FINGERPRINT_PLATFORM pins it to linux/windows/macos; unset/invalid falls
    back to the host OS."""
    override = os.getenv("BROWSER_FINGERPRINT_PLATFORM", "").strip().lower()
    if override in ("linux", "windows", "macos"):
        return override
    system = platform.system()
    if system == "Darwin":
        return "macos"
    if system == "Windows":
        return "windows"
    return "linux"


def browser_kwargs(prefix: str, proxy: str = None) -> dict:
    """Browser-trust levers shared by all browser solvers.

    Headless is GLOBAL via BROWSER_HEADLESS (all providers share it).
    Code defaults when unset: Turnstile family headless=1; interactive
    checkbox solvers (recaptcha/hcaptcha/botguard) headless=0.
    Service sets BROWSER_HEADLESS=0 so every solver runs headed under Xvfb.

    Fingerprint platform follows the host OS via BROWSER_FINGERPRINT_PLATFORM
    (linux/windows/macos; unset/invalid falls back to the host OS) so the
    spoofed platform matches the host fonts/GPU.

    Proxy is per-request only — pass `proxy` explicitly. No env fallback.
    GEOIP stays per-prefix ({PREFIX}_GEOIP) because only proxy-aligned paths need it.
    """
    default_headless = "1" if prefix == "TURNSTILE" else "0"
    kw = {"humanize": True,
          "headless": os.getenv("BROWSER_HEADLESS", default_headless) != "0",
          "args": [f"--fingerprint-platform={_fingerprint_platform()}"]}
    if proxy:
        kw["proxy"] = proxy
    if os.getenv(f"{prefix}_GEOIP") == "1":
        kw["geoip"] = True
    return kw


# ── Caller cookie-jar injection + airtight teardown (real_page flows) ──
# Hard bounds on a caller-supplied jar: out of bounds is a 400, never a silent truncation.
COOKIE_MAX_ENTRIES = 50
COOKIE_MAX_VALUE_BYTES = 4096
COOKIE_MAX_TOTAL_BYTES = 64 * 1024
_COOKIE_MAX_EXPIRES = 253402300799     # Playwright kMaxCookieExpiresDateInSeconds
_COOKIE_SAMESITE = ("Strict", "Lax", "None")
_TEARDOWN_CLOSE_TIMEOUT_S = 5.0


def normalize_cookie_jar(cookies, target_url: str = None):
    """Validate + normalize a caller cookie jar into Playwright `add_cookies` shape.

    Idempotent: the server pre-validates (400 before any browser launch) and the
    real-page flows call this again so direct callers get the same checks.
    Raises ValueError("cookies: ...") naming the entry/field — never truncates,
    never echoes values. Defaults: `path` -> "/"; with neither `domain` nor `url`
    the cookie is host-only for `target_url`'s origin (passed as `url`, so the
    installed Playwright derives path "/" and secure from the target scheme).
    `url` and `domain`/`path` are mutually exclusive. `__Host-` names are forced
    host-only on an https origin (Chrome drops __Host- cookies with a Domain
    attribute); domain/url/path adjustments are counted in the log, never values.
    """
    if cookies is None:
        return None
    if not isinstance(cookies, list):
        raise ValueError("cookies: must be a list of cookie objects")
    if len(cookies) > COOKIE_MAX_ENTRIES:
        raise ValueError(f"cookies: at most {COOKIE_MAX_ENTRIES} entries (got {len(cookies)})")
    out, total, host_adjusted = [], 0, 0
    for i, c in enumerate(cookies):
        if not isinstance(c, dict):
            raise ValueError(f"cookies[{i}]: must be an object")
        name, value = c.get("name"), c.get("value")
        if not isinstance(name, str) or not name:
            raise ValueError(f"cookies[{i}].name: required non-empty string")
        if not isinstance(value, str):
            raise ValueError(f"cookies[{i}].value: required string")
        vbytes = len(value.encode("utf-8"))
        if vbytes > COOKIE_MAX_VALUE_BYTES:
            raise ValueError(f"cookies[{i}].value: exceeds {COOKIE_MAX_VALUE_BYTES} bytes")
        domain, path, url = c.get("domain"), c.get("path"), c.get("url")
        for field, val in (("domain", domain), ("path", path), ("url", url)):
            if val is not None and not isinstance(val, str):
                raise ValueError(f"cookies[{i}].{field}: must be a string")
        if url is not None and (domain is not None or path is not None):
            raise ValueError(f"cookies[{i}]: pass either 'url' or 'domain'/'path', not both")
        entry = {"name": name, "value": value}
        if name.startswith("__Host-"):
            # Chrome silently drops __Host- cookies carrying a Domain attribute (and
            # requires Path=/ + Secure). Force host-only via an https origin url.
            host = (urlsplit(url).netloc if url else
                    domain.strip().lstrip(".") if domain else
                    urlsplit(target_url).netloc if target_url else "")
            if not host:
                raise ValueError(f"cookies[{i}]: __Host- cookie needs a host "
                                 "(domain, url, or request url)")
            if (domain or path not in (None, "/")
                    or (url and urlsplit(url).path not in ("", "/"))):
                host_adjusted += 1
            url, domain = f"https://{host}/", None
        if url is not None:
            entry["url"] = url
        elif domain:
            entry["domain"] = domain
            entry["path"] = path or "/"
        elif target_url:
            parts = urlsplit(target_url)
            if not parts.scheme or not parts.netloc:
                raise ValueError(f"cookies[{i}]: no 'domain'/'url' and request url is not absolute")
            entry["url"] = f"{parts.scheme}://{parts.netloc}/"
        else:
            raise ValueError(f"cookies[{i}]: needs 'domain' or 'url'")
        expires = c.get("expires")
        if expires is not None:
            if (not isinstance(expires, (int, float)) or isinstance(expires, bool)
                    or expires != expires or expires in (float("inf"), float("-inf"))):
                raise ValueError(f"cookies[{i}].expires: must be a unix timestamp number")
            if expires < 0 and expires != -1:
                raise ValueError(f"cookies[{i}].expires: must be -1 or a positive unix timestamp")
            if expires > _COOKIE_MAX_EXPIRES:
                raise ValueError(f"cookies[{i}].expires: exceeds the browser cap")
            entry["expires"] = expires
        for flag in ("httpOnly", "secure"):
            v = c.get(flag)
            if v is not None:
                if not isinstance(v, bool):
                    raise ValueError(f"cookies[{i}].{flag}: must be a boolean")
                entry[flag] = v
        same = c.get("sameSite")
        if same is not None:
            if same not in _COOKIE_SAMESITE:
                raise ValueError(f"cookies[{i}].sameSite: must be Strict, Lax, or None")
            entry["sameSite"] = same
        total += len(name.encode("utf-8")) + vbytes
        out.append(entry)
    if total > COOKIE_MAX_TOTAL_BYTES:
        raise ValueError(f"cookies: total name+value bytes exceed {COOKIE_MAX_TOTAL_BYTES}")
    if host_adjusted:
        log.info("cookies: forced %d __Host- cookie(s) host-only", host_adjusted)
    return out


async def apply_cookies(page, cookies) -> None:
    """Seed the normalized jar before page.goto. No jar -> no add_cookies call at all."""
    if not cookies:
        return
    try:
        await page.context.add_cookies(cookies)
    except Exception as e:
        # Playwright's own cookie errors can name cookies; never echo jar data.
        raise ValueError(f"cookies: rejected by browser ({type(e).__name__})") from None


async def _run_teardown_step(label: str, closer) -> None:
    """One bounded close. A closer that ignores cancellation is abandoned at the
    budget instead of stalling the teardown sequence."""
    try:
        task = asyncio.ensure_future(closer())
    except BaseException as e:
        log.debug("Teardown %s failed: %s", label,
                  (str(e) or type(e).__name__).splitlines()[0]
                  if isinstance(e, Exception) else type(e).__name__)
        return
    done, _ = await asyncio.wait({task}, timeout=_TEARDOWN_CLOSE_TIMEOUT_S)
    if task not in done:
        task.cancel()
        log.debug("Teardown %s timed out after %.1fs", label, _TEARDOWN_CLOSE_TIMEOUT_S)
        return
    try:
        task.result()
    except BaseException as e:
        log.debug("Teardown %s failed: %s", label,
                  (str(e) or type(e).__name__).splitlines()[0]
                  if isinstance(e, Exception) else type(e).__name__)


async def close_page_context(page) -> None:
    """Airtight real_page teardown: close the page AND its browser context.

    The close sequence runs in its own task, sealed off from the caller's
    cancellation; the caller awaits it with shield() and remembers any
    CancelledError, so both closes still start and complete even when the solve
    task is cancelled mid-teardown, then the cancellation is re-raised. Each close
    is bounded by _TEARDOWN_CLOSE_TIMEOUT_S so a wedged browser cannot stall the
    launch context manager's unwind, and a wedged page close still lets the
    context close run.
    """
    async def _teardown():
        context = getattr(page, "context", None)
        steps = [("page", getattr(page, "close", None))]
        if context is not None and context is not page:
            steps.append(("context", getattr(context, "close", None)))
        for label, closer in steps:
            if callable(closer):
                await _run_teardown_step(label, closer)

    task = asyncio.create_task(_teardown())
    cancelled = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as e:
            cancelled = e
    if not task.cancelled():
        task.result()
    if cancelled is not None:
        raise cancelled


def route_glob(url: str) -> str:
    """Glob for page.route() that matches the target with or without a trailing slash,
    plus any sub-path.

    goto("https://ex.com") actually requests "https://ex.com/", so a bare-URL route
    pattern silently misses and the solve hangs until timeout. Appending `/**` matches
    the bare, trailing-slash, and deeper-path forms. Only origin-only URLs are rewritten;
    a URL that already carries a path matches exactly as-is.
    """
    from urllib.parse import urlsplit
    parts = urlsplit(url)
    if parts.path in ("", "/"):          # origin-only → needs the glob
        return f"{parts.scheme}://{parts.netloc}/**"
    return url                            # has a path → exact match already works


async def fetch_from_page(page, url: str, method: str, body: str,
                          headers: dict = None, redirect: str = None) -> dict:
    """One parameterized fetch from the page's session.

    Returns {status, body, headers, final_url}. `final_url` is the URL the response
    landed on: the redirect target under the default "follow" mode, but the request
    URL itself under "manual" (Chromium hides a manual redirect's target).

    `redirect` reaches the page as `rd` only when it changes the request: absent and an
    explicit "follow" (the fetch default) both send the pre-existing args unchanged.
    """
    args = {"u": url, "m": method.upper(), "b": body, "h": headers or {}}
    if redirect and redirect != "follow":
        args["rd"] = redirect
    fr = await page.evaluate(_FETCH_JS, args)
    fr["final_url"] = fr.pop("url", "")
    return fr


def _substitute(text: str, subs: dict) -> str:
    for placeholder, value in subs.items():
        text = text.replace(placeholder, value)
    return text


# The one quoted placeholder: it carries a path and query, so a raw "&"/"=" would split
# a form-urlencoded body into extra fields. "Authorize page" = path contains "/authorize"
# (OAuth style .../authorize?client_id=...&state=...).
_RETURN_TO = "__RETURN_TO__"
_RETURN_TO_PATH_MARK = "/authorize"


def _return_to_value(landed_url: str) -> str:
    """URL-quoted `path[?query]` of `landed_url` when it is an authorize page, else "".

    A query-less authorize URL yields the bare path. Quoted with safe="" — the only
    placeholder here that is quoted (see run_post_fetch).
    """
    parts = urlsplit(landed_url or "")
    if _RETURN_TO_PATH_MARK not in parts.path:
        return ""
    return quote(parts.path + (f"?{parts.query}" if parts.query else ""), safe="")


def _poll_once(url: str, headers: dict, timeout_s: float) -> tuple:
    """One plain server-side HTTP GET (not the browser). Returns (status, body).

    Non-2xx raises HTTPError; its body is discarded so an error page can never match.
    """
    req = Request(url, headers=headers or {}, method="GET")
    try:
        with urlopen(req, timeout=timeout_s) as r:
            return r.status, r.read(_POLL_MAX_BYTES).decode("utf-8", "replace")
    except HTTPError as e:
        return e.code, ""


def _wait_budget(wait: dict, deadline=None) -> float:
    """Effective wait seconds: entry timeout, capped by the ceiling and the solve deadline."""
    timeout_s = wait.get("timeout_s")
    if timeout_s is None:
        timeout_s = _POST_FETCH_WAIT_DEFAULT_S
    budget = min(float(timeout_s), _POST_FETCH_WAIT_CEILING_S)
    if deadline is not None:
        budget = min(budget, deadline - time.monotonic())
    return max(0.0, budget)


class _WaitFailed(RuntimeError):
    pass


async def _poll_body(url: str, headers: dict, left: float) -> tuple:
    """One poll GET. Returns (body, None) for a 2xx response, else (None, error label)."""
    try:
        status, body = await asyncio.to_thread(
            _poll_once, url, headers, max(0.5, min(10.0, left)))
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"
    if 200 <= status < 300:
        return body, None
    return None, f"HTTP {status}"


async def _await_value(wait: dict, deadline=None) -> str:
    """Poll wait["url"] until the regex matches a 2xx body; return the captured group.

    Connection errors and non-2xx responses are not matches: they are counted and the
    poll continues. The wait is bounded by the entry timeout, the module ceiling, and
    the solve deadline.

    Optional follow (two-step poll, list -> detail): the list body yields an id via
    follow["id_regex"]/["id_group"]; `{id}` in follow["url"] is replaced with that id
    URL-quoted as one path segment, fetched with the same headers, and the OUTER
    regex/group is matched against the DETAIL body. A detail fetch that errors, is
    non-2xx, fails the SSRF guard, or does not match is a poll error — the list keeps
    being polled until the budget expires.
    """
    try:
        pattern = re.compile(wait["regex"])
        group = int(wait.get("group", 1))
    except (re.error, TypeError, ValueError) as e:
        raise _WaitFailed(f"wait_for_failed: bad regex/group: {e}") from e
    follow = wait.get("follow")
    if follow:
        try:
            id_pattern = re.compile(follow["id_regex"])
            id_group = int(follow.get("id_group", 1))
            follow_url = follow["url"]
        except (re.error, TypeError, ValueError, KeyError) as e:
            raise _WaitFailed(f"wait_for_failed: bad follow id_regex/id_group: {e}") from e
    url = wait.get("url") or ""
    if not url:
        raise _WaitFailed("wait_for_failed: no url")
    headers = {str(k): str(v) for k, v in (wait.get("headers") or {}).items()}
    interval_s = wait.get("interval_s")
    if interval_s is None:
        interval_s = _POST_FETCH_POLL_INTERVAL_S
    interval = max(0.05, float(interval_s))
    budget = _wait_budget(wait, deadline)
    end = time.monotonic() + budget
    polls = errors = 0
    last_error = ""
    while True:
        left = end - time.monotonic()
        if left <= 0:
            break
        polls += 1
        body, error = await _poll_body(url, headers, left)
        if error:
            errors += 1
            last_error = error
        elif follow:
            m = id_pattern.search(body)
            if m:
                try:
                    detail_url = follow_url.replace(
                        "{id}", quote(m.group(id_group), safe=""))
                except IndexError as e:
                    raise _WaitFailed(
                        f"wait_for_failed: follow id_regex has no group {id_group}") from e
                try:
                    await asyncio.to_thread(assert_public_url, detail_url,
                                            "post_fetch.wait_for.follow.url", _ALLOW_PRIVATE)
                except Exception as e:
                    errors += 1
                    last_error = f"follow rejected: {_first_line(e)}"
                else:
                    left = end - time.monotonic()
                    if left <= 0:
                        break          # list poll spent the budget: no detail fetch
                    dbody, derror = await _poll_body(detail_url, headers, left)
                    if derror:
                        errors += 1
                        last_error = f"follow: {derror}"
                    else:
                        dm = pattern.search(dbody)
                        if dm:
                            try:
                                return dm.group(group)
                            except IndexError as e:
                                raise _WaitFailed(
                                    f"wait_for_failed: regex has no group {group}") from e
        else:
            m = pattern.search(body)
            if m:
                try:
                    return m.group(group)
                except IndexError as e:
                    raise _WaitFailed(
                        f"wait_for_failed: regex has no group {group}") from e
        left = end - time.monotonic()
        if left <= 0:
            break
        await asyncio.sleep(min(interval, left))
    detail = f"polls={polls}, errors={errors}"
    if last_error:
        detail += f", last={last_error}"
    raise _WaitFailed(f"wait_for timed out after {budget:.1f}s: no match ({detail})")


def _capture_location(pf_url: str, cap: dict, response: dict, subs: dict) -> None:
    """Store group 1 of the Location header, else of the response's final URL.

    Chromium answers a manual redirect with an opaque response, so `Location` is
    unreadable exactly where a redirect id lives. Under the default/follow mode the
    landed URL carries that id, so `final_url` is the fallback. Under "manual" the
    response was never followed and `final_url` is only the URL fetched: a redirect
    target cannot appear there (the warning says so).
    """
    location = (response.get("headers") or {}).get("location")
    source, subject = "Location header", location
    if not subject:
        source, subject = "final_url", response.get("final_url")
    if not subject:
        log.warning("post_fetch %s: capture_location: no Location header or final_url",
                    pf_url)
        return
    try:
        m = re.search(cap["regex"], subject)
    except (re.error, TypeError) as e:
        log.warning("post_fetch %s: capture_location bad regex: %s", pf_url, e)
        return
    if not m:
        caveat = ("" if source == "Location header" else
                  " (redirect=manual never exposes the redirect target as final_url)")
        log.warning("post_fetch %s: capture_location: %r did not match %s %r%s",
                    pf_url, cap["regex"], source, subject, caveat)
        return
    try:
        value = m.group(1)
    except IndexError:
        log.warning("post_fetch %s: capture_location regex has no group 1", pf_url)
        return
    subs[str(cap.get("placeholder", "__ID__"))] = value
    log.info("post_fetch %s: capture_location: captured %r from %s",
             pf_url, value, source)


# Document navigation for navigate:true entries: a temporary form is injected and
# submitted (page.goto for GET). CORS never applies to a document navigation, so a
# redirect chain that kills a cross-origin fetch (TypeError: Failed to fetch on the
# first cross-origin hop) completes. All values arrive as evaluate() args, NEVER
# interpolated into JS source — same discipline as _FETCH_JS.
_NAV_JS = (
    "({u, m, pairs}) => {"
    " const f = document.createElement('form');"
    " f.action = u; f.method = m; f.style.display = 'none';"
    " for (const [n, v] of pairs) {"
    "  const i = document.createElement('input');"
    "  i.type = 'hidden'; i.name = n; i.value = v; f.appendChild(i);"
    " }"
    " document.body.appendChild(f); f.submit(); }"
)


async def navigate_from_page(page, url: str, method: str, fields: list,
                             deadline=None) -> dict:
    """Land on `url` with a real document navigation: a form submit for POST (the
    injected form carries `fields` as hidden inputs), a plain page.goto for GET.
    Bounded by the remaining solve deadline (via _wait_budget's default cap) and
    wait_until="load" — never an unbounded wait.

    The submit's evaluate often dies with "Execution context was destroyed": the
    navigation it started tears the context down. That is success — only
    expect_navigation's verdict counts, so only its timeout/failure propagates.

    Returns {status, body, headers, final_url}: 200 with final_url = page.url and
    body = the landed document's HTML (capped at _POLL_MAX_BYTES) once settled;
    0 with the failure string and final_url = page.url at failure otherwise — a
    navigation failure never raises, so capture_location still reads a
    landed-but-never-idle callback URL. headers is always {} — a document
    navigation exposes no response-header map.
    """
    budget = _wait_budget({}, deadline)   # no entry timeout knob: default + deadline
    if budget <= 0:
        return {"status": 0, "body": "no time left for navigation",
                "headers": {}, "final_url": page.url}
    try:
        if method.upper() == "GET":
            await page.goto(url, wait_until="load", timeout=int(budget * 1000))
        else:
            try:
                async with page.expect_navigation(wait_until="load",
                                                  timeout=int(budget * 1000)):
                    await page.evaluate(_NAV_JS, {"u": url, "m": method.upper(),
                                                  "pairs": fields})
            except Exception as e:
                if not any(m in str(e) for m in _CONTEXT_LOST):
                    raise   # expect_navigation's verdict: timeout or failed nav
        return {"status": 200, "body": (await page.content())[:_POLL_MAX_BYTES],
                "headers": {}, "final_url": page.url}
    except Exception as e:
        return {"status": 0, "body": str(e) or type(e).__name__,
                "headers": {}, "final_url": page.url}



async def run_post_fetch(page, post_fetch: list, token: str, deadline=None,
                         return_to: str = None) -> list:
    """Run post_fetch API calls from the SAME browser session (keeps cookies/origin).

    Each entry: {"url": ..., "method": "POST", "body": {...} | "...", "headers": {...}}.
    A dict body is JSON-encoded; a string body is sent verbatim (form-urlencoded etc.).
    `__TOKEN__` is replaced with the solved token in the body. All values are
    passed as evaluate() args (never interpolated into JS source). GET/HEAD send no
    body. Each result carries {url, status, body, headers, final_url}.

    `return_to` is the solver's landed URL. It seeds `__RETURN_TO__` once, before the
    first entry: an authorize page (path contains "/authorize") becomes its URL-quoted
    `path[?query]` — quoted with safe="" because this is the one placeholder carrying
    `&`/`=` by construction, which would split a form-urlencoded body into extra
    fields. No authorize page (or no landed URL) leaves the literal in place, with one
    WARNING when an entry actually references it. A capture_location/wait_for naming
    `__RETURN_TO__` later in the chain wins: it is written after the seed.

    Optional wait_for: before the entry fires, poll wait_for["url"] with a plain
    server-side GET until wait_for["regex"] matches a 2xx body; the captured group
    replaces wait_for["placeholder"] in this entry's body and headers. A wait that
    times out (or outlives `deadline`) fails the entry without firing the fetch;
    later entries still run. With wait_for["follow"], the list body only yields an
    id (follow["id_regex"]): `{id}` in follow["url"] is fetched URL-quoted and the
    regex must match the DETAIL body; detail failures are poll errors, not matches.
    Optional capture_location: group 1 of this entry's Location response header —
    falling back to `final_url`, which under the default/follow mode is the landed
    redirect URL — is substituted for its placeholder in subsequent entries.
    Optional navigate (default False): instead of fetch, the entry leaves the page by
    a real document navigation — a temporary form submitted with this entry's
    substituted body as hidden fields (a string body is parsed as form-urlencoded
    pairs; each dict-body value is sent exactly as json.dumps would write it), or a
    plain page.goto for GET. CORS never applies to a document navigation, so redirect
    chains a cross-origin fetch dies on complete here. Result: status 200 with
    final_url = page.url and body = the landed HTML (capped) once the navigation
    settles, 0 with the failure string (final_url = page.url at failure) otherwise;
    headers is always {} — a document navigation exposes no response-header map and
    cannot carry caller headers (they are warned about and dropped).
    capture_location reads final_url as usual.
    """
    results = []
    subs = {}
    # Seeded once, before the loop; a later capture into the same placeholder overrides it.
    if return_to and (value := _return_to_value(return_to)):
        subs[_RETURN_TO] = value
    warned_return_to = False
    for pf in post_fetch:
        pf_url = pf["url"]
        wait = pf.get("wait_for")
        if wait:
            if wait.get("kind", "http_poll") != "http_poll":
                err = f"wait_for_failed: unsupported kind: {wait.get('kind')}"
                log.warning("post_fetch %s: %s", pf_url, err)
                results.append({"url": pf_url, "status": 0, "body": err,
                                "headers": {}, "final_url": ""})
                continue
            try:
                value = await _await_value(wait, deadline)
            except _WaitFailed as e:
                log.warning("post_fetch %s: %s", pf_url, e)
                results.append({"url": pf_url, "status": 0, "body": str(e),
                                "headers": {}, "final_url": ""})
                continue
            subs[str(wait.get("placeholder", "__CODE__"))] = value
        pf_method = pf.get("method", "POST")
        pf_body = pf.get("body")
        if pf_body is None:
            pf_body = {}
        body_str = (pf_body if isinstance(pf_body, str)
                    else json.dumps(pf_body)).replace("__TOKEN__", token)
        body_str = _substitute(body_str, subs)
        headers = {str(k): _substitute(str(v), subs)
                   for k, v in (pf.get("headers") or {}).items()}
        if not warned_return_to and any(_RETURN_TO in s
                                        for s in (body_str, *headers.values())):
            warned_return_to = True
            log.warning("post_fetch %s: %s left unsubstituted: %s", pf_url, _RETURN_TO,
                        f"landed URL {return_to!r} is not an authorize page"
                        if return_to else "no landed URL")
        if pf.get("navigate"):
            if headers:
                log.warning("post_fetch %s: navigate entry ignores headers %s "
                            "(a document navigation cannot carry them)",
                            pf_url, ", ".join(sorted(headers)))
            if pf_method.upper() == "GET":
                fields = []                    # a document GET carries no fields
            elif isinstance(pf_body, str):     # form-urlencoded is the wire format
                fields = list(parse_qsl(body_str, keep_blank_values=True))
            else:                              # each value as json.dumps writes it
                fields = [(k, v if isinstance(v, str) else json.dumps(v))
                          for k, v in json.loads(body_str).items()]
        try:
            if pf.get("navigate"):
                fr = await navigate_from_page(page, pf_url, pf_method, fields,
                                              deadline)
            else:
                fr = await fetch_from_page(page, pf_url, pf_method, body_str, headers,
                                           pf.get("redirect"))
            log.info("post_fetch %s: %d", pf_url, fr["status"])
            results.append({"url": pf_url, **fr})
        except Exception as e:
            log.warning("post_fetch %s failed: %s", pf_url, e)
            results.append({"url": pf_url, "status": 0, "body": str(e),
                            "headers": {}, "final_url": ""})
            continue
        cap = pf.get("capture_location")
        if cap:
            _capture_location(pf_url, cap, fr, subs)
    return results
