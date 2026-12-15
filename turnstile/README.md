# Turnstile Solver

Generic Cloudflare Turnstile solver that works with **any sitekey**. Three solving modes for different scenarios.

## Solving Modes

### 1. Route Intercept (`/solve`)

Fastest. Intercepts the target URL via Playwright's route API, serves a local HTML page with the Turnstile widget, and extracts the token. The target URL is matched with a `/**` glob (`route_glob`), so a bare-domain URL (`https://ex.com`) still catches `goto`'s trailing-slash request (`https://ex.com/`).

**Best for:** Sites that render Turnstile directly on page load.

```bash
curl -X POST http://localhost:8877/solve \
  -H 'Content-Type: application/json' \
  -d '{
    "type": "turnstile",
    "sitekey": "0x4AAAAAA...",
    "url": "https://example.com/login"
  }'
```

**Note:** Some sites reject route-intercept tokens (`invalid-input-response`) because the token is generated on a fake page context. Use `/solve` with `real_page: true` for those.

### 2. Route Intercept + Verify (`/solve`)

Solves via route intercept, then submits the verify call from the **same browser session**. Keeps origin/cookies intact.

```bash
curl -X POST http://localhost:8877/solve \
  -H 'Content-Type: application/json' \
  -d '{
    "type": "turnstile",
    "sitekey": "0x4AAAAAA...",
    "verify_url": "https://example.com/api/verify-captcha",
    "verify_payload": {},
    "page_url": "https://example.com/login"
  }'
```

Use `page_url` to set the page to intercept (defaults to `verify_url` if omitted). Use `__TOKEN__` placeholder in `verify_payload` to inject the solved token automatically.

### 3. Real Page (`/solve`)

Navigates the **actual site**, executes pre-actions, clicks the Turnstile checkbox, and optionally runs post-fetch API calls from the same browser session. The widget is injected with the sitekey handed to the browser as an `evaluate()` argument (never interpolated into the page script), so a sitekey containing special characters can't break out of the markup.

`managed: true` switches the harvest to **token-first**: the upfront 25-attempt checkbox
click is skipped and the token is polled for every second, with at most one click attempt
if none has landed. Use it for managed / `interaction-only` challenges (Dahl) that never
render a checkbox — the default (`false`) keeps the legacy click-first behavior for
existing consumers.

**Best for:** Sites that reject route-intercept tokens, or where Turnstile appears after user interaction.

```bash
curl -X POST http://localhost:8877/solve \
  -H 'Content-Type: application/json' \
  -d '{
    "url": "https://app.kilo.ai/users/sign_in",
    "timeout_s": 60,
    "pre_actions": [
      {"type": "click", "selector": "text=Continue with Email"},
      {"type": "wait", "value": "2"},
      {"type": "fill", "selector": "input[type=email]", "value": "user@example.com"},
      {"type": "click", "selector": "text=Continue"}
    ],
    "post_fetch": [
      {
        "url": "https://app.kilo.ai/api/auth/verify-turnstile",
        "method": "POST",
        "body": {"token": "__TOKEN__"}
      },
      {
        "url": "https://app.kilo.ai/api/auth/magic-link",
        "method": "POST",
        "body": {"email": "user@example.com", "callbackUrl": "/users/after-sign-in"}
      }
    ]
  }'
```

## Pre-Actions

Steps executed **before** the Turnstile widget appears. Each action has:


| Field      | Required | Description                                                   |
| ---------- | -------- | ------------------------------------------------------------- |
| `type`     | Yes      | `click`, `fill`, `wait`, `select`, `press`, `navigate`        |
| `selector` | Depends  | Element selector (not needed for `wait`, `press`, `navigate`) |
| `value`    | Depends  | Text to fill, option to select, key to press, seconds to wait, URL to navigate to |
| `timeout`  | No       | Element wait timeout in ms (default: 10000)                   |


### Selector Formats


| Format | Example                      | Detection            |
| ------ | ---------------------------- | -------------------- |
| CSS    | `input[type=email]`          | Default              |
| XPath  | `//button[@type='submit']`   | Starts with `//`     |
| Text   | `text=Continue with Email`   | Starts with `text=`  |
| Regex  | `regex=Continue.*Email`      | Starts with `regex=` |
| Role   | `role=button[name='Submit']` | Starts with `role=`  |


### Action Types


| Type     | selector | value                     | Description            |
| -------- | -------- | ------------------------- | ---------------------- |
| `click`  | Required | —                         | Click an element       |
| `fill`   | Required | Text to type              | Fill an input field    |
| `select` | Required | Option value              | Select dropdown option |
| `wait`   | —        | Seconds (e.g. `"2"`)      | Wait for N seconds     |
| `press`  | —        | Key name (e.g. `"Enter"`) | Press a keyboard key   |
| `navigate` | —        | URL to open              | Real document navigation (page.goto), bounded by `timeout`; use it to drive the entry page itself before the widget mounts |


## Post-Fetch

API calls executed from the **same browser session** after solving. Use `__TOKEN__` placeholder in `body` to inject the solved Turnstile token.

Each post-fetch entry:


| Field    | Required | Description                                     |
| -------- | -------- | ----------------------------------------------- |
| `url`    | Yes      | API endpoint URL                                |
| `method` | No       | HTTP method (default: `POST`)                   |
| `body`   | No       | JSON body (use `__TOKEN__` for token injection) |


## Response

All endpoints return:

```json
{
  "solved": true,
  "token": "1.0eWQ2WW8abXvc...",
  "expires_in": 300,
  "method": "route|real-page",
  "elapsed": 22.8,
  "landed_url": "https://app.example.com/api/auth/authorize?state=srv",
  "landed_title": "Sign in",
  "verify_success": true,
  "token_source": "api:widget-id",
  "user_agent": "Mozilla/5.0 ... Chrome/146.0.0.0 Safari/537.36",
  "cf_clearance": "<cookie value>",
  "cookies": [ /* full jar — build a Cookie header */ ],
  "browser": { "major": 146 }
}
```

`landed_url`/`landed_title` (real-page only): where the browser actually is — captured
after the entry navigation and again after pre_actions (the last capture wins), so the
redirect target such as a server-issued OAuth authorize URL is what you read back. Also
set on a failed navigation (`""` when the page never loaded).

Every turnstile answer carries the **replay fingerprint**: `user_agent`, `cf_clearance`
(the raw cookie value; `null` when the origin set none), `cookies` (the full jar) and
`browser.major` (Chrome major, for picking a matching `curl_cffi` impersonation such as
`impersonate="chrome146"`). On the route path the solver loads the **real page once
first** (`wait_until="networkidle"`, bounded to 30s and tolerant — a nav failure never
kills the solve) so Cloudflare's JSD can set `cf_clearance` on the origin, and only then
installs the intercept and harvests the token.

Replaying that token from a headless HTTP client (curl_cffi and friends) needs **all four,
verbatim, from the same egress IP**: a different UA/IP/JA3 is a different client and the
origin answers `403 browser_check_failed`. Pass `proxy` so the whole solve runs on the IP
the replay will use.

`solved` is the uniform success signal across every solver type — read it, not the per-type fields. (Other types carry their own detail: `cf_clearance` for cloudflare — a cookie *record* there, a raw *value* string here — `aws_waf_token` for awswaf, `score` for reCAPTCHA v3, etc.)

### Error contract

Two rules, uniform across types:

- A solve that **ran but didn't succeed** → HTTP `200` with `{"solved": false, "error": "..."}`. A turnstile run that never mints a token now returns this (previously could surface as a timeout).
- A request that **never solved** → `4xx`/`5xx` with FastAPI's `{"detail": ...}` envelope: `400` (bad/unsupported type, missing `url`/`sitekey`, SSRF-blocked host), `408` (exceeded `timeout_s`), `422` (invalid body schema — `detail` is a list), `500` (solver crash, e.g. browser launch).

Rule of thumb: **2xx → read `solved`; non-2xx → read `detail`. Never both.**

`real_page` navigation failure is **fail-fast**: when `page.goto()` raises
(`TimeoutError`, `ERR_CONNECTION_CLOSED`, `ERR_TIMED_OUT`, `ERR_EMPTY_RESPONSE`, ...)
the call returns `{"solved": false, "error": "nav_failed: ...", "method": "real-page"}`
immediately instead of harvesting a blank page — the single seat is released at once
rather than after `timeout_s`.


`real_page` is self-contained: it launches the resident CloakBrowser in-process via
`cloakbrowser.launch_async` — the same runtime as every other solver, with no external
CDP endpoint. A `sitekey` only triggers the synthetic widget when the page has none of
its own: the solver polls up to `TURNSTILE_MOUNT_POLL_S` seconds (default 12) for
`.cf-turnstile`, `[name^=cf-][name$=-response]`, `#cf-chl-widget-*`, or
`iframe[src*="challenges.cloudflare.com"]`, and injects only when that poll expires.
Some pages mount Turnstile after an API round-trip — dash.cloudflare.com's
`challenge_api` mounts it after `/api/v4/captcha/challenge` — so injecting at
`domcontentloaded` installs a widget the page never accepts. Sites that render
Turnstile themselves (e.g. Dahl) keep their native challenge. `pre_actions` selectors
target their first *visible* match, so responsive pages with a hidden mobile and a
visible desktop copy of the same control resolve to the desktop one.

`token_source` names the vector that produced the token: `api:widget-id`,
`api:container`, `api:default`, `window.turnstileToken`, `input:<name|id>`, or
`data-response`. The harvest reads the JS API for every widget id present, response
elements named/id'd `cf-(turnstile|challenge)-response` (or any `-response` under
`#cf-chl-widget-*`), and `data-response` attributes — it returns the first non-empty
value and never a placeholder (`"0"`, `"true"`) or anything over 4096 chars.

A checkbox click is reported as `clicked=True` only when it **landed**: the iframe
stays expanded and either the checkbox reports checked/`aria-checked` or a response
element gained a value within 3s. A covered click point is retried at most twice, each
retry reloading the page (bounded to 15s) and re-running the mount step.

`realpage` with `post_fetch` also returns:

```json
{
  "post_fetch": [
    {"url": "https://...", "status": 200, "body": "..."},
    {"url": "https://...", "status": 200, "body": "..."}
  ]
}
```

## Environment Variables


| Variable             | Default | Description                                     |
| -------------------- | ------- | ----------------------------------------------- |
| `PORT`               | `8877`  | HTTP server port                                |
| `BROWSER_HEADLESS`   | `1`     | Global. `0` = headed (needs Xvfb). Service sets `0`. |
| `TURNSTILE_GEOIP`    | —       | Set to `1` to spoof tz/locale/WebGL to match IP |
| `TURNSTILE_MOUNT_POLL_S` | `12` | real_page: how long to wait for the page's own widget before injecting one |
| `TURNSTILE_OFFLOAD_ENABLED` | — | Set to `1` to offload solves to a secondary pool when the local seat is busy |
| `TURNSTILE_OFFLOAD_URL` | — | Pool endpoint, e.g. `http://127.0.0.1:8878/solve` (`{base}/health` is probed first) |
| `TURNSTILE_OFFLOAD_TIMEOUT` | `60` | Offload POST deadline (s) |
| `TURNSTILE_OFFLOAD_HEALTH_TIMEOUT` | `2.0` | `/health` probe deadline (s) |
| `TURNSTILE_OFFLOAD_COOLDOWN` | `30` | Breaker cooldown after a failed offload (s) |

The router never offloads a request the pool cannot reproduce: **`real_page: true`**
(SCTG runs no `jsd/main.js` browser telemetry) and **private-LAN proxies**
(`192.168.x.x`, `127.0.0.1`, `localhost`, link-local, private IPv6 — SCTG strips them).
Such tokens fail Cloudflare's server-side validation; those requests wait for the
local CloakBrowser seat instead.

Proxy is per-request only: pass `"proxy"` on `POST /solve`. No env fallback.


## Python API

```python
import asyncio
from turnstile.solve import solve_turnstile, solve_and_verify, solve_turnstile_realpage

# Route intercept
result = await solve_turnstile(sitekey="0x4AAAAAA...", url="https://example.com/login")

# Route intercept + verify
result = await solve_and_verify(
    sitekey="0x4AAAAAA...",
    verify_url="https://example.com/api/verify",
    verify_payload={},
    page_url="https://example.com/login",
)

# Real page with pre_actions and post_fetch
result = await solve_turnstile_realpage(
    url="https://example.com/login",
    pre_actions=[
        {"type": "click", "selector": "text=Continue with Email"},
        {"type": "fill", "selector": "input[type=email]", "value": "user@example.com"},
        {"type": "click", "selector": "text=Continue"},
    ],
    post_fetch=[
        {"url": "https://example.com/api/verify", "method": "POST", "body": {"token": "__TOKEN__"}},
    ],
)
```

## Files


| File            | Description                                     |
| --------------- | ----------------------------------------------- |
| `solve.py`      | Core solver — all three solving modes           |
| `template.html` | Minimal HTML template with Turnstile API script |
| `__init__.py`   | Package init                                    |


## Dependencies

- `cloakbrowser` — Playwright wrapper with anti-detection
- `fastapi`, `uvicorn`, `pydantic` — HTTP API server

All available in the project venv at `/opt/captcha-solver/venv/`.

## Running

Runs as a systemd service (`captcha-solver.service`, enabled & reboot-safe) —
the whole `server.py` runs under `xvfb-run` with `BROWSER_HEADLESS=0`:

```bash
sudo systemctl restart captcha-solver.service   # picks up code changes
sudo journalctl -u captcha-solver.service -f
```

For ad-hoc/dev runs there is `run.sh` (venv launcher on `:8877`); wrap it in
`xvfb-run` for a headful browser.

## Remote access

Reachable at `https://solver.example.com` (Cloudflare Tunnel → Caddy `:<caddy-port>`).
All paths except `/health` require a static Bearer token (see the parent
`../README.md`):

```bash
TOKEN=$(cut -d= -f2 ~/scripts/captcha-solver/.solver-token.env)
curl -X POST https://solver.example.com/solve \
  -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"type":"turnstile","sitekey":"0x4AAA...","url":"https://example.com/login"}'
```

