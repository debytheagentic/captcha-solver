"""Evidence-capture tests for the reCAPTCHA image solve — stubs only.

Drives `solve_image_challenge`/`_classify_grid` against local fakes: no browser,
no network. Each tile carries its row-major index as a colour so a verdict never
depends on classification call order.
"""
import asyncio
import base64
import io
import json
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

_META = {"target": "cars", "rows": 3, "cols": 3,
         "dynamic": False, "has_table": True}
_POSITIVES = (2, 3)
_FAIL_CLICKS = {3}


def _grid_png(size: int = 300, n: int = 3) -> bytes:
    img = Image.new("RGB", (size, size), (0, 0, 0))
    step = size // n
    for idx in range(n * n):
        x, y = (idx % n) * step, (idx // n) * step
        for py in range(y, y + step):
            for px in range(x, x + step):
                img.putpixel((px, py), (idx * 20, 10, 10))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


class _Tile:
    def __init__(self, idx, clicks, fail):
        self.idx = idx
        self._clicks = clicks
        self._fail = fail

    async def click(self, **kwargs):
        if self.idx in self._fail:
            raise RuntimeError("tile detached")
        self._clicks.append(self.idx)

    async def bounding_box(self):
        return {"x": (self.idx % 3) * 100, "y": (self.idx // 3) * 100,
                "width": 100, "height": 100}


class _Table:
    async def wait_for_element_state(self, *a, **k):
        return None

    async def screenshot(self):
        return _grid_png()

    async def bounding_box(self):
        return {"x": 10, "y": 20, "width": 300, "height": 300}


class _BFrame:
    def __init__(self, meta, clicks, fail):
        self.url = "https://www.google.com/recaptcha/api2/bframe?k=stub"
        self._meta = meta
        self._clicks = clicks
        self._fail = fail

    async def evaluate(self, js):
        return self._meta

    async def query_selector(self, selector):
        return _Table()

    async def query_selector_all(self, selector):
        return [_Tile(i, self._clicks, self._fail)
                for i in range(self._meta["rows"] ** 2)]


class _Page:
    def __init__(self, bf):
        self.frames = [bf]

    async def evaluate(self, js):
        return "recaptcha-hidden"


class _Onnx:
    """ONNX-like judge: the tile colour encodes its row-major index."""

    def classify(self, image_b64, target, *a, **k):
        im = Image.open(io.BytesIO(base64.b64decode(image_b64))).convert("RGB")
        idx = im.getpixel((5, 5))[0] // 20
        return idx in _POSITIVES


def _run(monkeypatch, debug_root, *, debug, max_rounds=1):
    import recaptcha.image_solve as m

    monkeypatch.setattr(m, "_debug_passes", 0)
    monkeypatch.setenv("SOLVER_IMAGE_DEBUG_DIR", str(debug_root))
    if debug is None:
        monkeypatch.delenv("SOLVER_IMAGE_DEBUG", raising=False)
    else:
        monkeypatch.setenv("SOLVER_IMAGE_DEBUG", debug)

    clicks = []
    bf = _BFrame(_META, clicks, _FAIL_CLICKS)
    verify = []

    async def _verify(*a, **k):
        verify.append(True)
        return 0.0, 0.0

    monkeypatch.setattr(m, "click_in_frame", _verify)
    result = asyncio.run(
        m.solve_image_challenge(_Page(bf), _Onnx(), max_rounds=max_rounds))
    return result, clicks, verify


def test_flag_off_writes_nothing_and_returns_unchanged(monkeypatch, tmp_path):
    unset_root = tmp_path / "unset"
    zero_root = tmp_path / "zero"

    a = _run(monkeypatch, unset_root, debug=None)
    b = _run(monkeypatch, zero_root, debug="0")

    assert a[0] == b[0] == {"ok": True, "error": None}
    assert a[1] == b[1] == [2]
    assert a[2] == b[2] == [True]
    assert not unset_root.exists() and not zero_root.exists()


def test_flag_on_writes_pass_artifacts(monkeypatch, tmp_path):
    root = tmp_path / "on"

    result, clicks, verify = _run(monkeypatch, root, debug="1")

    assert result == {"ok": True, "error": None}
    assert clicks == [2] and verify == [True]

    pass_dir = root / "pass-01"
    assert (pass_dir / "grid.png").read_bytes() == _grid_png()
    for i in range(9):
        crop = pass_dir / f"tile-{i:02d}.png"
        assert crop.is_file()
        assert Image.open(crop).size == (100, 100)

    data = json.loads((pass_dir / "pass-01.json").read_text())
    assert data["target"] == "cars"
    assert data["n"] == 3 and data["dynamic"] is False
    assert data["classifier"] == "onnx"
    assert data["attempt"] is None
    assert data["grid_size"] == [300, 300]
    assert data["table_box"] == {"x": 10, "y": 20,
                                 "width": 300, "height": 300}
    assert [t["verdict"] for t in data["tiles"]] == [
        i in _POSITIVES for i in range(9)]
    assert data["tiles"][2]["box"] == {"x": 200, "y": 0,
                                       "width": 100, "height": 100}
    assert data["positives"] == [2, 3]

    rec = json.loads((pass_dir / "clicks.json").read_text())
    assert rec == {"tiles_found": 9, "clicked": [2], "raised": [3],
                   "out_of_range": []}

    official = json.loads((root / "verify.json").read_text())
    assert official["anchor_iframe_class"] == "recaptcha-hidden"
    assert official["pass"] == "pass-01"


def test_pass_cap_per_process(monkeypatch, tmp_path):
    import recaptcha.image_solve as m

    assert m._DEBUG_MAX_PASSES == 12
    monkeypatch.setattr(m, "_debug_passes", 0)
    root = tmp_path / "cap"
    monkeypatch.setenv("SOLVER_IMAGE_DEBUG", "1")
    monkeypatch.setenv("SOLVER_IMAGE_DEBUG_DIR", str(root))

    capture = m._debug_capture()
    grader = _Onnx()
    bf = _BFrame(_META, [], set())

    async def _drive():
        for _ in range(m._DEBUG_MAX_PASSES + 3):
            await m._classify_grid(bf, grader, "cars", 3, capture=capture)

    asyncio.run(_drive())

    dirs = sorted(p.name for p in root.iterdir() if p.is_dir())
    assert dirs == [f"pass-{i:02d}" for i in range(1, m._DEBUG_MAX_PASSES + 1)]
    assert m._debug_passes == m._DEBUG_MAX_PASSES


def test_capture_write_failure_does_not_break_solve(monkeypatch, tmp_path):
    def _boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_bytes", _boom)
    monkeypatch.setattr(Path, "write_text", _boom)
    root = tmp_path / "fail"

    result, clicks, verify = _run(monkeypatch, root, debug="1")

    assert result == {"ok": True, "error": None}
    assert clicks == [2] and verify == [True]
    assert root.is_dir()
