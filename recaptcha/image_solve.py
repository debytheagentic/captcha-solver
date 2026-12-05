"""Solve the reCAPTCHA v2 IMAGE challenge with a tile classifier.

The audio fallback is IP-blocked, but the image grid opens normally. We screenshot
the grid, slice it into tiles, classify each yes/no, click the positives, and
submit. Handles the three layouts:

  - 3x3 / 4x4 static : classify every tile once, click matches, verify.
  - dynamic (3x3)    : after a match is clicked the tile reloads a new image, so we
                       loop — classify, click new matches, wait for reload — until a
                       round finds nothing new (or a round cap), then verify.

Classifier policy: ONNX is the first pass for in-vocabulary targets. When an
ONNX-judged pass finds ZERO positives and the classifier carries a Mistral pool
(HybridClassifier), one bounded second-opinion pass re-judges the SAME grid with
Mistral and its positives drive the clicks. Out-of-vocabulary targets already went
to Mistral on the first pass, so they are never re-run. At most
`_MAX_SECOND_OPINIONS` rescue passes run per solve; a pass with any positive tile
never calls Mistral.

Refusals never press verify:
  - `unsupported_target: <prompt>` — the target has no class mapping AND no Mistral
    pool, so the grid cannot be judged. Logged "no class mapping ... no Mistral".
  - grid/target unreadable — no table, no prompt text, or rows still 0. Logged
    "image challenge unreadable", a separate cause an operator can tell apart.

Dynamic-grid decision: if a LATER round of a dynamic grid becomes unjudgeable after
earlier rounds clicked tiles, we still refuse (no verify). The target may have
changed between rounds or the classifier lost its mapping; a blind submit would
contradict the honest-refusal contract, and the caller already retries with a fresh
challenge. This is the one path that discards already-clicked tiles.

Vision-solve is never 100% (reCAPTCHA images are deliberately ambiguous); success is
judged by reCAPTCHA accepting the submit (checkbox -> checked / token appears), not by
our own confidence. Caller retries on failure.

Evidence capture (opt-in, observation only): with SOLVER_IMAGE_DEBUG=1 each grid
pass writes a `pass-NN/` directory under SOLVER_IMAGE_DEBUG_DIR (default
`/tmp/solver-image-debug`) holding the raw grid screenshot, one crop per
classified tile, and `pass-NN.json` (target, grid size, table/tile boxes,
verdicts, positives, classifier, attempt). After tile clicks it adds
`clicks.json` (tiles found, clicked, raised, out of range) to that pass, and
`verify.json` with the anchor iframe class after verify. Off by default and
zero behaviour change when off; at most `_DEBUG_MAX_PASSES` pass directories
per process; capture errors are logged at DEBUG and never escape.
"""
import asyncio
import base64
import io
import json
import logging
import os
from pathlib import Path

from PIL import Image

from common.browser import click_in_frame

log = logging.getLogger(__name__)

_BFRAME = "/bframe"
_BFRAME_IFRAME = "iframe[title*='recaptcha challenge'], iframe[src*='/bframe']"
_VERIFY = "#recaptcha-verify-button"
_MAX_DYNAMIC_ROUNDS = 6
_CLASSIFY_CONCURRENCY = 4  # cap simultaneous Mistral calls per grid (avoid herd)
_MAX_SECOND_OPINIONS = 1  # Mistral rescue passes per solve; 0-positive grids only
_DEBUG_ENV = "SOLVER_IMAGE_DEBUG"
_DEBUG_DIR_ENV = "SOLVER_IMAGE_DEBUG_DIR"
_DEBUG_DIR_DEFAULT = "/tmp/solver-image-debug"
_DEBUG_MAX_PASSES = 12  # pass directories per process; bounds evidence on disk
_debug_passes = 0       # process-wide count of pass directories opened


async def _find_bframe(page):
    for fr in page.frames:
        if _BFRAME in (fr.url or ""):
            return fr
    return None


async def _challenge_meta(bf) -> dict:
    return await bf.evaluate("""() => {
        const t = document.querySelector('table');
        const desc = document.querySelector(
            '.rc-imageselect-desc-no-canonical, .rc-imageselect-desc');
        const strong = desc?.querySelector('strong')?.innerText;
        const rows = t ? t.rows.length : 0;
        const cols = t && t.rows[0] ? t.rows[0].cells.length : 0;
        return {
            target: strong || (desc ? desc.innerText.split('\\n')[0] : ''),
            rows, cols,
            dynamic: !!document.querySelector(
                '.rc-imageselect-dynamic-selected') ||
                /click verify once there are none/i.test(desc?.innerText || ''),
            has_table: !!t,
        };
    }""")


def _err_line(e: Exception) -> str:
    return (str(e).splitlines() or [""])[0]


class _PassCapture:
    """One grid pass's artifact set. Every write is best-effort."""

    def __init__(self, path: Path, meta: dict):
        self.path = path
        self.meta = meta

    def _bytes(self, name: str, data: bytes):
        try:
            (self.path / name).write_bytes(data)
        except Exception as e:
            log.debug("image debug capture %s: %s", name, _err_line(e))

    def _json(self, name: str, obj: dict):
        try:
            (self.path / name).write_text(json.dumps(obj, indent=2))
        except Exception as e:
            log.debug("image debug capture %s: %s", name, _err_line(e))

    def save(self, grid_png: bytes, img: Image.Image, n: int, tw: int, th: int,
             table_box, tile_boxes: list, results: list, positives: list):
        self._bytes("grid.png", grid_png)
        tiles = []
        for idx, verdict in results:
            r, c = divmod(idx, n)
            buf = io.BytesIO()
            img.crop((c * tw, r * th, (c + 1) * tw, (r + 1) * th)).save(buf, "PNG")
            self._bytes(f"tile-{idx:02d}.png", buf.getvalue())
            tiles.append({"index": idx,
                          "box": tile_boxes[idx] if idx < len(tile_boxes) else None,
                          "verdict": verdict})
        self._json(f"{self.path.name}.json", {
            **self.meta, "table_box": table_box, "tiles": tiles,
            "positives": list(positives)})


class _Capture:
    """Opt-in evidence writer for one solve. Never raises out of a write."""

    def __init__(self, root: Path):
        self.root = root
        self.last: _PassCapture | None = None

    def open_pass(self, meta: dict) -> _PassCapture | None:
        global _debug_passes
        if _debug_passes >= _DEBUG_MAX_PASSES:
            log.debug("image debug capture: cap of %d pass directories reached",
                      _DEBUG_MAX_PASSES)
            return None
        _debug_passes += 1
        cap = _PassCapture(self.root / f"pass-{_debug_passes:02d}", meta)
        try:
            cap.path.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            log.debug("image debug capture dir: %s", _err_line(e))
            return None
        self.last = cap
        return cap

    def record_clicks(self, found: int, clicked: list, raised: list,
                      out_of_range: list):
        if self.last is not None:
            self.last._json("clicks.json", {
                "tiles_found": found, "clicked": clicked, "raised": raised,
                "out_of_range": out_of_range})

    def record_verify(self, anchor_class):
        try:
            self.root.joinpath("verify.json").write_text(json.dumps({
                "anchor_iframe_class": anchor_class,
                "pass": self.last.path.name if self.last else None}, indent=2))
        except Exception as e:
            log.debug("image debug capture verify: %s", _err_line(e))


def _debug_capture() -> _Capture | None:
    if os.getenv(_DEBUG_ENV, "0").strip() != "1":
        return None
    root = Path(os.getenv(_DEBUG_DIR_ENV) or _DEBUG_DIR_DEFAULT)
    try:
        root.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        log.debug("image debug capture root: %s", _err_line(e))
        return None
    return _Capture(root)


def _classifier_name(clf, target: str) -> str:
    """Which judge produced these verdicts: `onnx`, `mistral` or `second-opinion`."""
    if hasattr(clf, "onnx"):  # HybridClassifier: ONNX for known targets only
        from .onnx_classifier import _normalize_target
        return "onnx" if _normalize_target(target) is not None else "mistral"
    if hasattr(clf, "sess") or "onnx" in type(clf).__name__.lower():
        return "onnx"
    return "mistral"


async def _tile_boxes(bf, count: int) -> list:
    try:
        handles = await _tiles(bf)
    except Exception as e:
        log.debug("image debug capture tiles: %s", _err_line(e))
        return [None] * count
    boxes = []
    for h in handles[:count]:
        try:
            boxes.append(await h.bounding_box())
        except Exception:
            boxes.append(None)
    return boxes


async def _anchor_class(page):
    try:
        return await page.evaluate("""() => {
            const f = document.querySelector("iframe[src*='/anchor']");
            return f ? f.getAttribute('class') : null;
        }""")
    except Exception as e:
        log.debug("image debug capture anchor class: %s", _err_line(e))
        return None


async def _classify_grid(bf, keypool, target: str, n: int,
                         classifier=None, *, capture=None, dynamic: bool = False,
                         attempt=None) -> tuple[list, bool]:
    """Screenshot the grid, slice into n*n tiles, classify each concurrently.

    `classifier` (default: keypool) lets the second-opinion pass re-judge the same
    grid with the Mistral pool instead of the ONNX-first object.

    Returns (positive tile indices, unjudgeable). `unjudgeable` is True when the
    classifier returned None for any tile — it could not decide, which must not be
    mistaken for "no" (e.g. an out-of-vocabulary target with no Mistral fallback).
    """
    table = await bf.query_selector("table")
    if not table:
        return [], False
    try:
        await asyncio.wait_for(table.wait_for_element_state("stable", timeout=3000),
                               timeout=5)
    except Exception:
        pass
    try:
        grid_png = await asyncio.wait_for(table.screenshot(), timeout=10)
    except asyncio.TimeoutError:
        log.warning("grid screenshot timed out, retrying with frame screenshot")
        try:
            grid_png = await asyncio.wait_for(bf.screenshot(), timeout=10)
        except Exception:
            log.warning("frame screenshot also failed")
            return [], False
    img = Image.open(io.BytesIO(grid_png)).convert("RGB")
    W, H = img.size
    tw, th = W // n, H // n

    sem = asyncio.Semaphore(_CLASSIFY_CONCURRENCY)

    async def judge(idx, r, c):
        tile = img.crop((c * tw, r * th, (c + 1) * tw, (r + 1) * th))
        buf = io.BytesIO(); tile.save(buf, "PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()
        async with sem:  # bound concurrent Mistral calls (thread-pool + rate)
            verdict = await asyncio.to_thread((classifier or keypool).classify,
                                              b64, target)
        return idx, verdict

    tasks = [judge(r * n + c, r, c) for r in range(n) for c in range(n)]
    results = await asyncio.gather(*tasks)
    positives = [idx for idx, verdict in results if verdict]
    unjudgeable = any(verdict is None for _, verdict in results)
    if capture is not None:
        pass_cap = capture.open_pass({
            "target": target, "n": n, "dynamic": dynamic, "attempt": attempt,
            "classifier": ("second-opinion" if classifier is not None
                           else _classifier_name(keypool, target)),
            "grid_size": [W, H],
        })
        if pass_cap is not None:
            try:
                try:
                    table_box = await table.bounding_box()
                except Exception:
                    table_box = None
                pass_cap.save(grid_png, img, n, tw, th, table_box,
                              await _tile_boxes(bf, n * n), results, positives)
            except Exception as e:
                log.debug("image debug capture pass: %s", _err_line(e))
    return positives, unjudgeable


def _second_opinion_pool(keypool, target: str):
    """The Mistral pool that may re-judge an ONNX-negative grid, or None.

    Only ONNX-first verdicts get rescued: an out-of-vocabulary target already
    went to Mistral on the first pass, so re-running the same pool would just
    double cost. A bare OnnxClassifier carries no pool. Never builds a pool:
    absence stays absence.
    """
    pool = getattr(keypool, "keypool", None)
    if pool is None:
        return None
    from .onnx_classifier import _normalize_target
    return pool if _normalize_target(target) is not None else None


def image_failure(img: dict, elapsed: float) -> dict | None:
    """Uniform error surface for an image-solve result.

    Returns {"error", "elapsed"} when the challenge refused (e.g.
    `unsupported_target: <prompt>`), else None. Callers return that dict directly;
    the server maps it to 200 + solved:false. Exceptions inside
    solve_image_challenge are caught and logged by the caller instead.
    """
    err = (img or {}).get("error")
    if not err:
        return None
    return {"error": err, "elapsed": elapsed}


async def _tiles(bf):
    return await bf.query_selector_all("td[role=button], .rc-imageselect-tile")


async def solve_image_challenge(page, keypool, max_rounds: int = _MAX_DYNAMIC_ROUNDS) -> dict:
    """Run the image challenge to a submit.

    Returns {"ok": bool, "error": str | None}. `ok` is True when we pressed verify
    without an obvious error (caller confirms via token/checkbox). `error` is set
    when the target cannot be judged and no fallback exists — in that case VERIFY is
    NOT pressed, because a blind submit would only burn the attempt.
    """
    capture = _debug_capture()
    bf = await _find_bframe(page)
    if not bf:
        return {"ok": False, "error": None}
    meta = await _challenge_meta(bf)
    if not meta.get("has_table") or not meta.get("target"):
        log.info("image challenge unreadable: no grid or no target text — "
                 "refusing without verify")
        return {"ok": False, "error": None}
    # Grid size drives tile slicing — a mis-read (rows=0 on a stale/reloading bframe)
    # would slice a 4x4 as 3x3. Re-read once before falling back, then skip if still 0.
    n = meta["rows"]
    if not n:
        await asyncio.sleep(1.5)
        meta = await _challenge_meta(bf)
        n = meta.get("rows") or 0
        if not n:
            log.warning("image challenge unreadable: grid rows still 0 after "
                        "re-read — refusing without verify")
            return {"ok": False, "error": None}
    target = meta["target"]
    log.info("image challenge: target=%r grid=%dx%d dynamic=%s",
             target, n, meta["cols"], meta["dynamic"])

    rounds = max_rounds if meta["dynamic"] else 1
    clicked_any = False
    second_pool = _second_opinion_pool(keypool, target)
    second_opinions = 0
    for rnd in range(rounds):
        positives, unjudgeable = await _classify_grid(
            bf, keypool, target, n, capture=capture,
            dynamic=meta["dynamic"], attempt=None)
        if unjudgeable:
            log.warning("unsupported_target %r: no class mapping for the tile "
                        "classifier and no Mistral pool — refusing without verify",
                        target)
            return {"ok": False, "error": f"unsupported_target: {target}"}
        if (not positives and second_pool is not None
                and second_opinions < _MAX_SECOND_OPINIONS):
            second_opinions += 1
            log.info("round %d/%d: first pass found 0/%d for %r — second opinion "
                     "with Mistral", rnd + 1, rounds, n * n, target)
            try:
                positives, _ = await _classify_grid(
                    bf, keypool, target, n, classifier=second_pool,
                    capture=capture, dynamic=meta["dynamic"], attempt=None)
            except Exception as e:
                positives = []
                log.warning("second opinion failed (%s) — keeping the ONNX verdict "
                            "for %r", str(e).splitlines()[0], target)
            log.info("round %d/%d: second opinion found %d/%d positive tile(s) "
                     "for %r -> %s", rnd + 1, rounds, len(positives), n * n,
                     target, positives)
        log.info("round %d/%d: %d/%d tiles match %r -> %s",
                 rnd + 1, rounds, len(positives), n * n, target, positives)
        if not positives:
            break
        tiles = await _tiles(bf)
        clicked, raised, out_of_range = [], [], []
        for idx in positives:
            if idx < len(tiles):
                try:
                    await tiles[idx].click(timeout=3000)
                    clicked_any = True
                    clicked.append(idx)
                except Exception as e:
                    raised.append(idx)
                    log.debug("tile %d click: %s", idx, str(e).splitlines()[0])
            else:
                out_of_range.append(idx)
        if capture is not None:
            capture.record_clicks(len(tiles), clicked, raised, out_of_range)
        if not meta["dynamic"]:
            break
        await asyncio.sleep(2.5)  # let reloaded tiles settle before re-classifying
        bf = await _find_bframe(page) or bf

    if not clicked_any:
        log.info("no tiles matched %r", target)
        # still press verify — an all-correct 'none' answer is a valid solve
    for _vtry in range(3):
        try:
            clicked = await click_in_frame(
                page, _BFRAME_IFRAME, _VERIFY, timeout=4000, frame_hint=_BFRAME)
        except Exception as e:
            clicked = None
            log.warning("verify click attempt %d: %s",
                        _vtry + 1, str(e).splitlines()[0])
        if clicked is not None:
            break
        if _vtry == 2:
            try:
                bf2 = await _find_bframe(page)
                if bf2:
                    await bf2.evaluate(
                        "() => { const b=document.querySelector('"
                        "#recaptcha-verify-button'); if(b) b.click(); }")
                    log.info("verify click: JS fallback succeeded")
                    break
            except Exception as e2:
                log.warning("verify JS fallback: %s", str(e2).splitlines()[0])
            if capture is not None:
                capture.record_verify(await _anchor_class(page))
            return {"ok": False, "error": None}
        await asyncio.sleep(1)
        bf = await _find_bframe(page) or bf
    if capture is not None:
        capture.record_verify(await _anchor_class(page))
    await asyncio.sleep(3)
    return {"ok": True, "error": None}
