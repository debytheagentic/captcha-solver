"""Solve + verify Cloudflare Turnstile locally via CloakBrowser.

Route-intercept → solve the Turnstile widget on a fake page served at the
target origin, then verify the token from the same browser session (keeps the
origin/cookies and stays inside the token's 300s single-use window).
"""
import asyncio
import json
import logging
import os
import re
import time
from pathlib import Path

import cloakbrowser

from common.browser import (browser_kwargs, run_pre_actions, run_post_fetch, fetch_from_page,
                            route_glob, normalize_cookie_jar, apply_cookies, close_page_context)

log = logging.getLogger(__name__)
_solve_lock = asyncio.Lock()
_TEMPLATE_PATH = Path(__file__).parent / "template.html"
HTML_TEMPLATE = _TEMPLATE_PATH.read_text()


def _browser_kwargs(proxy: str = None) -> dict:
    return browser_kwargs("TURNSTILE", proxy=proxy)


def _error_codes(body: str) -> list:
    """Pull Cloudflare siteverify error-codes out of a verify response."""
    try:
        data = json.loads(body)
    except (ValueError, TypeError):
        return []
    return data.get("error-codes") or data.get("details") or []


def _turnstile_div(sitekey: str, action: str = None, cdata: str = None) -> str:
    """Build the .cf-turnstile widget div for the route-intercept template."""
    parts = [f'<div class="cf-turnstile" data-sitekey="{sitekey}"']
    if action:
        parts.append(f' data-action="{action}"')
    if cdata:
        parts.append(f' data-cdata="{cdata}"')
    parts.append('></div>')
    return "".join(parts)


# ── Route-intercept (fast, generic) ─────────────────────────────────
_CHROME_MAJOR_RE = re.compile(r"Chrome/(\d+)\.")


def _browser_major(user_agent: str | None) -> int | None:
    """Chrome major out of a UA (`Chrome/146.0.0.0` → 146), else None — never invent one."""
    m = _CHROME_MAJOR_RE.search(user_agent or "")
    return int(m.group(1)) if m else None


async def _fingerprint(page) -> dict:
    """Replay material for the token: UA + cf_clearance value + full cookie jar + Chrome major.

    The token is only honoured for the client that produced it, so a caller replaying it
    (curl_cffi etc.) MUST reuse these verbatim from the SAME egress IP.
    """
    try:
        ua = await page.evaluate("() => navigator.userAgent")
    except Exception:
        ua = None
    try:
        cookies = await page.context.cookies()
    except Exception:
        cookies = []
    clg = next((c.get("value") for c in cookies if c.get("name") == "cf_clearance"), None)
    return {"user_agent": ua, "cf_clearance": clg, "cookies": cookies,
            "browser": {"major": _browser_major(ua)}}


async def _prime_cf_clearance(page, target: str) -> None:
    """Phase 1 of the route solve: load the REAL page once so Cloudflare's JSD can set
    cf_clearance in the context jar — the intercepted shell never does.

    Best-effort: an unreachable target still yields the token, just without the cookie
    (the caller sees cf_clearance null instead of a dead solve).
    """
    try:
        await page.goto(target, wait_until="networkidle", timeout=30000)
    except Exception as e:
        log.warning("cf_clearance priming nav failed (continuing): %s", e)


async def _get_turnstile_response_route(page, max_attempts: int = 25) -> str:
    """Retrieve token from route-intercepted page (Theyka pattern)."""
    clicked = False
    for attempt in range(max_attempts):
        try:
            val = await page.input_value("[name=cf-turnstile-response]")
            if val:
                return val
        except Exception:
            pass
        if not clicked and attempt >= 2:
            clicked = True
            try:
                await _click_turnstile_checkbox(page, attempts=5)
            except Exception:
                pass
        await asyncio.sleep(1)
    raise TimeoutError("Token not received via route-intercept")


async def solve_turnstile(sitekey: str, url: str, action: str = None,
                          cdata: str = None, proxy: str = None) -> dict:
    """Solve Turnstile via route interception. Returns {token, expires_in} plus the
    replay fingerprint (user_agent, cf_clearance, cookies, browser.major)."""
    t0 = time.monotonic()
    async with _solve_lock:
        target = url
        div = _turnstile_div(sitekey, action, cdata)
        page_data = HTML_TEMPLATE.replace("<!-- cf turnstile -->", div)

        async with await cloakbrowser.launch_async(**_browser_kwargs(proxy)) as browser:
            page = await browser.new_page()
            try:
                # Phase 1: one real load so Cloudflare's JSD can set cf_clearance on the
                # origin; best-effort (see _prime_cf_clearance).
                await _prime_cf_clearance(page, target)
                # Phase 2: token off the intercepted shell.
                await page.route(route_glob(target), lambda r: r.fulfill(body=page_data,
                                                             status=200))
                await page.goto(target, wait_until="domcontentloaded")
                token = await _get_turnstile_response_route(page)
                fp = await _fingerprint(page)
                return {"token": token, "expires_in": 300,
                        "elapsed": round(time.monotonic() - t0, 1),
                        "method": "route", **fp}
            finally:
                await close_page_context(page)


# ── solve_and_verify ────────────────────────────────────────────────

async def solve_and_verify(sitekey: str, verify_url: str,
                           verify_payload: dict = None,
                           action: str = None, cdata: str = None,
                           page_url: str = None, proxy: str = None) -> dict:
    """Solve via route-intercept, then verify from the same browser session."""
    t0 = time.monotonic()
    async with _solve_lock:
        target = page_url or verify_url
        div = _turnstile_div(sitekey, action, cdata)
        page_data = HTML_TEMPLATE.replace("<!-- cf turnstile -->", div)

        async with await cloakbrowser.launch_async(**_browser_kwargs(proxy)) as browser:
            page = await browser.new_page()
            try:
                await page.route(route_glob(target), lambda r: r.fulfill(
                    body=page_data, status=200))
                await page.goto(target, wait_until="domcontentloaded",
                                timeout=30000)
                token = await _get_turnstile_response_route(page)
                log.info("Route-intercept: token obtained in %.1fs",
                         time.monotonic() - t0)

                payload = dict(verify_payload or {})
                payload["token"] = token
                # Parameterized: verify_url + payload pass as evaluate() args, never
                # interpolated into JS source (injection-safe).
                result = await fetch_from_page(
                    page, verify_url, "POST", json.dumps(payload))
                codes = _error_codes(result["body"])
                # Do NOT log the response body — it may carry session tokens/JWTs.
                log.info("Route-intercept verify: %d codes=%s",
                         result["status"], codes)

                fp = await _fingerprint(page)
                return {"token": token, "expires_in": 300,
                        "verify_status": result["status"],
                        "verify_body": result["body"],
                        "verify_error_codes": codes,
                        "method": "route",
                        "elapsed": round(time.monotonic() - t0, 1), **fp}
            finally:
                await close_page_context(page)


# ── Real-page solver ────────────────────────────────────────────────

# Evaluated parameters ({ sitekey, action, cdata }) are passed as arguments — never interpolated into JS source
# (injection-safe). No data-theme: a hard-coded theme is a fixed real-page fingerprint.
_WIDGET_INJECT_JS = """
async ({ sitekey, action, cdata }) => {
  const SRC = 'https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit';
  if (!document.querySelector('script[src*="turnstile/v0/api.js"]')) {
    const s = document.createElement('script');
    s.src = SRC;
    s.async = true;
    document.head.appendChild(s);
  }
  const deadline = Date.now() + 5000;
  while (!(window.turnstile && typeof window.turnstile.render === 'function')) {
    if (Date.now() >= deadline) { break; }
    await new Promise(r => setTimeout(r, 100));
  }
  let container = document.getElementById('cf-turnstile-auto-container');
  if (!container) {
    container = document.createElement('div');
    container.id = 'cf-turnstile-auto-container';
    container.className = 'cf-turnstile';
    document.body.prepend(container);
  }
  if (window.turnstile && typeof window.turnstile.render === 'function') {
    try {
      const renderOpts = { sitekey };
      if (action) renderOpts.action = action;
      if (cdata) renderOpts.cData = cdata;
      window.__turnstileWidgetId = window.turnstile.render(container, renderOpts);
      return;
    } catch (e) { /* fall through to attribute fallback */ }
  }
  container.setAttribute('data-sitekey', sitekey);
  if (action) container.setAttribute('data-action', action);
  if (cdata) container.setAttribute('data-cdata', cdata);
}
"""


async def _inject_turnstile_widget(page, sitekey: str, action: str = None, cdata: str = None) -> None:
    """Inject a .cf-turnstile widget with sitekey, action, and cdata passed as evaluate data (injection-safe)."""
    await page.evaluate(_WIDGET_INJECT_JS, {
        "sitekey": sitekey,
        "action": action,
        "cdata": cdata,
    })


# The page's own widget can arrive late: dash.cloudflare.com/sign-up renders nothing
# on load, then its React app calls /api/v4/captcha/challenge and only then mounts
# `#cf-chl-widget-*` (hidden response input named `cf-challenge-response`). Probing
# once at domcontentloaded therefore sees an empty page and injects a synthetic
# widget the challenge_api flow never accepts.
_HAS_WIDGET_JS = """
() => !!document.querySelector(
  '.cf-turnstile, [name^="cf-"][name$="-response"], [id^="cf-chl-widget-"], iframe[src*="challenges.cloudflare.com"]')
"""

_DEFAULT_MOUNT_POLL_S = 12.0


def _mount_poll_s() -> float:
    """Bound for the native-widget mount poll; TURNSTILE_MOUNT_POLL_S overrides it."""
    try:
        return max(0.0, float(os.getenv("TURNSTILE_MOUNT_POLL_S", _DEFAULT_MOUNT_POLL_S)))
    except ValueError:
        return _DEFAULT_MOUNT_POLL_S


# Token harvest across every vector a provider may use: the JS API (per widget id,
# per container, default widget), a custom property, and any response element.
# challenge_api writes `cf-challenge-response` — or the value lands inside the
# `#cf-chl-widget-*` container / its `data-response` attribute.
_GET_TOKEN_JS = """
() => {
  const PLACEHOLDERS = ['0', 'true', 'false', 'undefined', 'null'];
  const MAX_LEN = 4096;
  const ok = v => typeof v === 'string' && v.length > 0 && v.length <= MAX_LEN &&
                  PLACEHOLDERS.indexOf(v) < 0;
  const all = sel => {
    try { return Array.prototype.slice.call(document.querySelectorAll(sel)); }
    catch (e) { return []; }
  };
  const attr = (el, name) => {
    try { return (el && el.getAttribute) ? (el.getAttribute(name) || '') : ''; }
    catch (e) { return ''; }
  };
  let token = '';
  let source = '';
  const take = (v, src) => {
    if (token || v === undefined || v === null) { return; }
    const s = String(v);
    if (ok(s)) { token = s; source = src; }
  };

  const api = (typeof turnstile !== 'undefined' && turnstile) ? turnstile : (window.turnstile || null);
  const containers = all('[id^="cf-chl-widget-"], .cf-turnstile');
  if (api && typeof api.getResponse === 'function') {
    const wid = window.__turnstileWidgetId;
    if (wid !== undefined && wid !== null) {
      try { take(api.getResponse(wid), 'api:widget-id'); } catch (e) {}
    }
    for (const c of containers) {
      const m = /^cf-chl-widget-(.+)$/.exec(c.id || '');
      if (m) { try { take(api.getResponse(m[1]), 'api:widget-id'); } catch (e) {} }
      try { take(api.getResponse(c), 'api:container'); } catch (e) {}
    }
    try { take(api.getResponse(), 'api:default'); } catch (e) {}
  }
  if (!token && window.turnstileToken) { take(window.turnstileToken, 'window.turnstileToken'); }

  for (const sel of [
    'input[name="cf-turnstile-response"], [name="cf-turnstile-response"]',
    'textarea[name="cf-turnstile-response"]',
    '[name^="cf-"][name$="-response"], [id^="cf-"][id$="-response"]',
    '[id^="cf-chl-widget-"] input, [id^="cf-chl-widget-"] textarea']) {
    if (token) { break; }
    for (const el of all(sel)) { take(el.value, 'input:' + (el.name || el.id || 'cf-response')); }
  }
  if (!token) {
    for (const el of all('[data-response]')) { take(attr(el, 'data-response'), 'data-response'); }
  }

  window.__turnstileTokenSource = source;
  return token;
}
"""

# The harvest JS returns only the token (callers/tests depend on the string); the
# vector that produced it is stashed alongside and read once on success.
_TOKEN_SOURCE_JS = "() => window.__turnstileTokenSource || ''"

# Evidence that a dispatched click actually landed inside the cross-origin widget.
_ENGAGED_JS = """
() => {
  const cb = document.querySelector('input[type=checkbox]');
  if (cb && (cb.checked || cb.getAttribute('aria-checked') === 'true')) { return 'checkbox'; }
  const on = document.querySelector('[aria-checked="true"], [data-state="checked"]');
  return on ? 'aria-checked' : '';
}
"""

# One-line no-token diagnosis: bounded element list, frame count, widget ids, checkbox state.
_DIAG_JS = """
() => {
  const out = {cf: [], iframes: 0, widgets: [], checkbox: 'none'};
  for (const el of document.querySelectorAll('[name^="cf-"], [id^="cf-chl-widget-"], [data-response]')) {
    if (out.cf.length >= 12) { break; }
    let v = '';
    try {
      v = (el.value !== undefined && el.value !== null) ? String(el.value)
                                                       : (el.getAttribute('data-response') || '');
    } catch (e) {}
    out.cf.push({name: el.name || '', id: el.id || '', value_len: v.length});
  }
  out.iframes = document.querySelectorAll('iframe').length;
  for (const el of document.querySelectorAll('[id^="cf-chl-widget-"]')) {
    if (out.widgets.length < 8) { out.widgets.push(el.id); }
  }
  const cb = document.querySelector('input[type=checkbox]');
  if (cb) {
    out.checkbox = (cb.checked || cb.getAttribute('aria-checked') === 'true') ? 'checked' : 'unchecked';
  }
  return out;
}
"""

_ENGAGE_S = 3.0      # how long a dispatched click gets to show engagement
_MAX_ENGAGE_DEPTH = 4  # descendant-frame scan bounds for engagement evidence
_MAX_ENGAGE_FRAMES = 32
_MAX_MISSED = 2      # dispatched-but-unengaged clicks before giving up on the point
_MAX_RELOAD_RETRIES = 2
_RETRY_ENTRY_S = 10.0  # remaining budget required before starting a reload round


def _click_attempts(left: float) -> int:
    """Click attempts that fit in `left` seconds: a dispatch plus its 1s retry sleep
    costs at most _ENGAGE_S + 1, so the click phase can never overrun the budget."""
    return max(0, min(25, int(left / (_ENGAGE_S + 1.0))))


async def _await_native_widget(page, poll_s: float) -> tuple[bool, float]:
    """Poll for a widget the page mounts itself; (found, waited_s)."""
    t0 = time.monotonic()
    while True:
        try:
            if await page.evaluate(_HAS_WIDGET_JS):
                return True, time.monotonic() - t0
        except Exception as e:
            log.debug("Widget mount probe failed (page navigating?): %s", e)
        waited = time.monotonic() - t0
        if waited >= poll_s:
            return False, waited
        await asyncio.sleep(min(0.5, poll_s - waited))


async def _mount_widget(page, sitekey: str, action: str = None, cdata: str = None,
                        poll_s: float = None) -> str:
    """Reuse the page's own widget; inject a synthetic one only after the poll expires."""
    found, waited = await _await_native_widget(
        page, _mount_poll_s() if poll_s is None else poll_s)
    if found:
        log.info("Turnstile: native widget found after %.1fs", waited)
        return f"native widget found after {waited:.1f}s"
    log.info("Turnstile: no native widget in %.1fs, injecting", waited)
    await _inject_turnstile_widget(page, sitekey, action=action, cdata=cdata)
    await asyncio.sleep(3)
    return "no native widget, injecting"


async def _human_click_iframe(page, fr) -> bool:
    """Click the Turnstile checkbox via humanized page-level mouse movement.

    CloakBrowser's humanizer hooks page.mouse.click (B-spline paths + overshoot) but
    NOT frame.click, so fr.click() inside the cross-origin iframe sends a robotic instant
    click. Instead we resolve the iframe's page-absolute box and click at the checkbox
    offset (left edge + 30px, vertical centre) via the humanized page.mouse.
    """
    try:
        el = await fr.frame_element()
        box = await el.bounding_box()
    except Exception:
        return False
    if not box or box["width"] < 20:
        return False
    x = box["x"] + 30
    y = box["y"] + box["height"] / 2
    await page.mouse.click(x, y)  # humanized (B-spline) — page-level, not frame
    return True


async def _click_landed(page, fr) -> str:
    """Evidence that a dispatched click reached the widget, or '' if it did not.

    A dispatched mouse event is not a landed click: an overlay (the peer saw
    `Element is covered by <input#_r_m_-control>`) swallows it and the widget never
    reacts. The iframe-expanded half of the contract is enforced pre-dispatch by
    `_human_click_iframe`; re-measuring the box here would be worse than useless — a
    widget that collapses right after a successful pass would be judged "not landed"
    while its token is already sitting in the DOM, and the caller would reload over it.
    So evidence alone decides: checkbox checked/aria-checked (on the iframe or a
    descendant frame), or a token.
    """
    deadline = time.monotonic() + _ENGAGE_S
    while True:
        try:
            if await page.evaluate(_GET_TOKEN_JS):
                return "token"
        except Exception:
            pass
        stack, seen = [(fr, 0)], 0
        while stack and seen < _MAX_ENGAGE_FRAMES:
            frame, depth = stack.pop()
            seen += 1
            try:
                if await frame.evaluate(_ENGAGED_JS):
                    return "checkbox"
            except Exception:
                pass
            if depth < _MAX_ENGAGE_DEPTH:
                try:
                    children = getattr(frame, "child_frames", []) or []
                except Exception:
                    children = []
                for child in children:
                    if seen + len(stack) < _MAX_ENGAGE_FRAMES:
                        stack.append((child, depth + 1))
        if time.monotonic() >= deadline:
            return ""
        await asyncio.sleep(0.25)


async def _click_turnstile_checkbox(page, attempts: int = 25) -> bool:
    """Click the checkbox inside the cross-origin Cloudflare iframe.

    Prefers a humanized page-level mouse click on the iframe's box. Selector
    clicks only run once the iframe is actually expanded (width >= 20): a
    synthetic click into an unrendered 1x1 placeholder document triggers
    Cloudflare fraud code 600010 and permanently fails the challenge, so we
    never blind-click `body`.

    True means the click LANDED (see `_click_landed`), not merely that a mouse
    event was dispatched. A dispatched click with no engagement is a covered
    point: after _MAX_MISSED of those we stop instead of re-clicking a dead spot.
    """
    missed = 0
    for _ in range(attempts):
        for fr in page.frames:
            if "challenges.cloudflare.com" not in (fr.url or ""):
                continue
            dispatched = await _human_click_iframe(page, fr)
            if not dispatched:
                try:
                    el = await fr.frame_element()
                    box = await el.bounding_box()
                    if box and box["width"] >= 20:
                        for sel in ("input[type=checkbox]", "label"):
                            try:
                                await fr.click(sel, timeout=1000)
                                dispatched = True
                                break
                            except Exception:
                                continue
                except Exception:
                    pass
            if not dispatched:
                continue
            landed = await _click_landed(page, fr)
            if landed:
                log.info("Turnstile click landed (%s)", landed)
                return True
            missed += 1
            log.info("Turnstile click did not land (no engagement within %.1fs)", _ENGAGE_S)
            if missed >= _MAX_MISSED:
                return False
        await asyncio.sleep(1)
    return False


async def _log_no_token(page, branch: str) -> None:
    """One WARNING line with the state that explains a missing token."""
    try:
        diag = await page.evaluate(_DIAG_JS)
    except Exception as e:
        log.warning("Turnstile: no token; mount=%s diag unavailable (%s)", branch, e)
        return
    if not isinstance(diag, dict):
        diag = {}
    log.warning("Turnstile: no token; mount=%s cf=%s iframes=%s widgets=%s checkbox=%s",
                branch, diag.get("cf"), diag.get("iframes"), diag.get("widgets"),
                diag.get("checkbox"))


_LANDED_TITLE_MAX = 200
_LANDED_TITLE_TIMEOUT_S = 2.0


async def _landed(page) -> tuple:
    """(url, title) where the browser actually is right now; bounded, never fatal.

    A caller asserting "am I on the authorize page?" needs something cheaper than a DOM
    probe, and document.title is the cheapest honest signal — so it travels with the URL.
    """
    try:
        url = page.url or ""
    except Exception:
        url = ""
    try:
        title = await asyncio.wait_for(page.title(), timeout=_LANDED_TITLE_TIMEOUT_S)
    except Exception:
        title = ""
    return url, (title or "")[:_LANDED_TITLE_MAX]


async def _realpage_flow(page, *, url, sitekey, timeout_s, pre_actions, post_fetch,
                         action, cdata, managed=False, t0, cookies=None) -> dict:
    """Nav → pre_actions → widget → checkbox → harvest → fingerprint on a caller-owned page."""
    try:
        cookies = normalize_cookie_jar(cookies, url)
        await apply_cookies(page, cookies)
        try:
            await page.goto(url, wait_until="domcontentloaded", timeout=45000)
        except Exception as e:
            # A failed goto leaves a blank document: no widget, no token. Harvesting
            # anyway burns the full timeout_s on a dead page while holding the single
            # seat, so fail fast and release the lock immediately. The landing is still
            # reported: an interstitial or a half-redirected URL is diagnostic.
            log.warning("Real-page nav failed: %s", e)
            landed_url, landed_title = await _landed(page)
            return {"token": "", "verify_success": False, "error": f"nav_failed: {e}",
                    "landed_url": landed_url, "landed_title": landed_title,
                    "method": "real-page", "elapsed": round(time.monotonic() - t0, 1)}

        # The navigation target may have redirected (OAuth authorize, app callback):
        # capture where the browser actually is before pre_actions can move it again.
        landed_url, landed_title = await _landed(page)

        if pre_actions:
            await run_pre_actions(page, pre_actions)
            await asyncio.sleep(2)
            landed_url, landed_title = await _landed(page)

        # The server cancels the whole solve at t0 + timeout_s (408), so every phase has
        # to end 1s earlier: a harvest cancelled mid-loop never reaches the no-token
        # diagnostic, which is how the repro produced a 408 with zero diagnosis.
        hard_deadline = t0 + timeout_s - 1.0

        branch = "no sitekey, no injection"
        if sitekey:
            poll_s = min(_mount_poll_s(),
                         max(0.0, hard_deadline - time.monotonic() - 2.0))
            branch = await _mount_widget(page, sitekey, action=action, cdata=cdata,
                                         poll_s=poll_s)

        # Legacy path: upfront click attempts (default — existing consumers rely on it).
        # Managed/interaction-only widgets (Dahl) render no checkbox at all, so `managed`
        # skips that block and instead polls token-first, clicking once the iframe expands.
        # A click that did not land means a covered point: reload + re-mount + click again,
        # at most _MAX_RELOAD_RETRIES times, before falling through to the harvest.
        if not managed:
            clicked = await _click_turnstile_checkbox(
                page, attempts=_click_attempts(hard_deadline - time.monotonic()))
            log.info("Real-page checkbox clicked=%s", clicked)
            retries = 0
            while not clicked and retries < _MAX_RELOAD_RETRIES:
                left = hard_deadline - time.monotonic()
                if left < _RETRY_ENTRY_S:      # a round cannot finish inside the budget
                    break
                retries += 1
                log.info("Turnstile click did not land; retry %d/%d after reload",
                         retries, _MAX_RELOAD_RETRIES)
                try:
                    await page.reload(wait_until="domcontentloaded",
                                      timeout=int(min(15.0, left - 6.0) * 1000))
                except Exception as e:
                    log.warning("Retry reload failed: %s", e)
                if sitekey:
                    branch = await _mount_widget(
                        page, sitekey, action=action, cdata=cdata,
                        poll_s=min(_mount_poll_s(),
                                   max(0.0, hard_deadline - time.monotonic() - 6.0)))
                clicked = await _click_turnstile_checkbox(
                    page, attempts=_click_attempts(hard_deadline - time.monotonic()))
                log.info("Retry checkbox clicked=%s", clicked)

        token = ""
        attempted_click = not managed
        deadline = hard_deadline
        while time.monotonic() < deadline:
            try:
                token = await page.evaluate(_GET_TOKEN_JS)
            except Exception:
                token = ""
            if token:
                break
            if not attempted_click:
                try:
                    clicked = await _click_turnstile_checkbox(page, attempts=1)
                except Exception:
                    clicked = False
                if clicked:
                    attempted_click = True
            await asyncio.sleep(1)

        source = ""
        if token:
            try:
                source = await page.evaluate(_TOKEN_SOURCE_JS)
            except Exception:
                source = ""
            if not isinstance(source, str):
                source = ""
        else:
            await _log_no_token(page, branch)

        result = {"token": token,
                  "token_source": source,
                  "verify_success": bool(token),
                  "landed_url": landed_url,
                  "landed_title": landed_title,
                  "method": "real-page",
                  "elapsed": round(time.monotonic() - t0, 1)}

        # Post_fetch from the same session (parameterized — injection-safe). Waits for
        # late inputs are bounded by the solve deadline. The fingerprint runs AFTER the
        # chain so cookies it sets are part of the returned jar.
        if post_fetch and token:
            result["post_fetch"] = await run_post_fetch(page, post_fetch, token,
                                                        deadline=hard_deadline,
                                                        return_to=landed_url)

        result.update(await _fingerprint(page))
        return result
    finally:
        await close_page_context(page)


async def solve_turnstile_realpage(url: str, sitekey: str = None,
                                   timeout_s: int = 60,
                                   pre_actions: list = None,
                                   post_fetch: list = None,
                                   action: str = None,
                                   cdata: str = None,
                                   proxy: str = None,
                                   managed: bool = False,
                                   cookies: list = None) -> dict:
    """Navigate a real page, execute pre_actions, click the CF Turnstile checkbox,
    return the token and browser cookies.

    pre_actions — optional list of steps before Turnstile appears:
      [{"type": "click", "selector": "text=Continue with Email"},
       {"type": "fill", "selector": "input[type=email]", "value": "user@example.com"},
       {"type": "click", "selector": "button[type=submit]"}]

    post_fetch — optional list of API calls to make from the SAME browser session
    after solving (keeps cookies/session for endpoints that require same-origin):
      [{"url": "https://app.kilo.ai/api/auth/verify-turnstile", "method": "POST", "body": {"token": "__TOKEN__"}},
       {"url": "https://app.kilo.ai/api/auth/magic-link", "method": "POST", "body": {"email": "user@example.com", "callbackUrl": "/"}}]

    Use __TOKEN__ placeholder in body to inject the solved Turnstile token.
    Use __RETURN_TO__ to send the landed authorize page's URL-quoted `path?query`
    (any other landing leaves the literal, with one warning) — e.g. as an OAuth return_to.

    managed — False (default) keeps the legacy upfront `_click_turnstile_checkbox` (25
    attempts). True is for managed / interaction-only challenges that never render a
    checkbox: poll the token first, then click as soon as the expanded iframe resolves.

    cookies — optional caller jar (Playwright add_cookies shape), seeded into the
    browser context before the first navigation; values are never logged.


    Selector formats supported: CSS, XPath (//), text=, regex=, role=
    """
    t0 = time.monotonic()

    opts = {"url": url, "sitekey": sitekey, "timeout_s": timeout_s, "pre_actions": pre_actions,
            "post_fetch": post_fetch, "action": action, "cdata": cdata, "managed": managed,
            "t0": t0, "cookies": cookies}

    async with _solve_lock:
        async with await cloakbrowser.launch_async(**_browser_kwargs(proxy)) as browser:
            context = browser.contexts[0] if browser.contexts else await browser.new_context(
                viewport={"width": 1920, "height": 1080})
            page = await context.new_page()
            return await _realpage_flow(page, **opts)
