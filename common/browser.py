"""Shared browser helpers for the captcha solvers.

Single source for selector resolution, pre-action execution, per-solver browser
kwargs, and the post_fetch loop. All caller values reach the browser as evaluate()
args, never interpolated into JS source (injection-safe).
"""
import asyncio
import json
import logging
import os
import re

log = logging.getLogger(__name__)

# Parameterized fetch: caller values (url, method, body, headers) arrive as
# evaluate() args, NEVER interpolated into JS source — safe against quotes/injection.
# GET/HEAD carry no body (fetch throws on one); Content-Type is only implied by a
# JSON body, and caller headers win on a clash. Response headers come back lowercased.
_FETCH_JS = (
    "async ({u, m, b, h}) => { try {"
    " const bodiless = ['GET', 'HEAD'].includes(m.toUpperCase());"
    " const headers = bodiless ? {...h} : {'Content-Type': 'application/json', ...h};"
    " const init = {method: m, headers, credentials: 'include'};"
    " if (!bodiless) init.body = b;"
    " const r = await fetch(u, init);"
    " return {status: r.status, body: await r.text(), headers: Object.fromEntries(r.headers)};"
    " } catch(e) { return {status: 0, body: String(e), headers: {}}; } }"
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

    Each action: {"type": "click|fill|select|press|wait", "selector": "...",
                  "value": "...", "timeout": N}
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
        elif atype == "wait":
            await asyncio.sleep(float(value or 1))
        else:
            log.warning("Unknown pre-action type: %s", atype)
        await asyncio.sleep(0.5)


def browser_kwargs(prefix: str, proxy: str = None) -> dict:
    """Browser-trust levers shared by all browser solvers.

    Headless is GLOBAL via BROWSER_HEADLESS (all providers share it).
    Code defaults when unset: Turnstile family headless=1; interactive
    checkbox solvers (recaptcha/hcaptcha/botguard) headless=0.
    Service sets BROWSER_HEADLESS=0 so every solver runs headed under Xvfb.

    Proxy is per-request only — pass `proxy` explicitly. No env fallback.
    GEOIP stays per-prefix ({PREFIX}_GEOIP) because only proxy-aligned paths need it.
    """
    default_headless = "1" if prefix == "TURNSTILE" else "0"
    kw = {"humanize": True,
          "headless": os.getenv("BROWSER_HEADLESS", default_headless) != "0"}
    if proxy:
        kw["proxy"] = proxy
    if os.getenv(f"{prefix}_GEOIP") == "1":
        kw["geoip"] = True
    return kw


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
                          headers: dict = None) -> dict:
    """One parameterized fetch from the page's session. Returns {status, body, headers}."""
    return await page.evaluate(_FETCH_JS, {"u": url, "m": method.upper(), "b": body,
                                           "h": headers or {}})


async def run_post_fetch(page, post_fetch: list, token: str) -> list:
    """Run post_fetch API calls from the SAME browser session (keeps cookies/origin).

    Each entry: {"url": ..., "method": "POST", "body": {...} | "...", "headers": {...}}.
    A dict body is JSON-encoded; a string body is sent verbatim (form-urlencoded etc.).
    `__TOKEN__` is replaced with the solved token in both. All values are
    passed as evaluate() args (never interpolated into JS source). GET/HEAD send no
    body. Each result carries {url, status, body, headers}.
    """
    results = []
    for pf in post_fetch:
        pf_url = pf["url"]
        pf_method = pf.get("method", "POST")
        pf_body = pf.get("body")
        if pf_body is None:
            pf_body = {}
        body_str = (pf_body if isinstance(pf_body, str)
                    else json.dumps(pf_body)).replace("__TOKEN__", token)
        headers = {str(k): str(v) for k, v in (pf.get("headers") or {}).items()}
        try:
            fr = await fetch_from_page(page, pf_url, pf_method, body_str, headers)
            log.info("post_fetch %s: %d", pf_url, fr["status"])
            results.append({"url": pf_url, **fr})
        except Exception as e:
            log.warning("post_fetch %s failed: %s", pf_url, e)
            results.append({"url": pf_url, "status": 0, "body": str(e), "headers": {}})
    return results
