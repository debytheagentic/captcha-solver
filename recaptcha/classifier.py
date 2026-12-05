"""Tile-classifier selection for the reCAPTCHA v2 image challenge.

ONNX-first, with an honest missing-key path: a missing Mistral key file is a normal
state, resolves to None, and logs one warning. Selection order for `auto`:
ONNX+keys -> hybrid; ONNX only when keys are absent; Mistral only when the model is
absent; ValueError when neither exists.
"""
import logging
import os
from pathlib import Path

from common.keys import mistral_keyfile
from common.mistral import KeyPool

log = logging.getLogger(__name__)

_VALID_CLASSIFIERS = frozenset({"yolo", "mistral", "hybrid", "auto"})
_keypool_cache: dict = {}  # resolved mode -> classifier instance


def _missing_key_warning(keyfile: Path):
    log.warning("Mistral key file not found at %s — continuing without Mistral", keyfile)


def _build_keypool(keyfile: Path = None):
    """Build the Mistral pool, or None when the key file is absent (never raises)."""
    path = Path(keyfile or mistral_keyfile())
    if not path.is_file():
        _missing_key_warning(path)
        return None
    model = os.getenv("RECAPTCHA_MISTRAL_MODEL", "mistral-medium-latest")
    # vary the start offset by pid so concurrent procs don't hammer key #0
    return KeyPool(str(path), model=model, start_index=os.getpid())


def _keys_required_error(mode: str, keyfile: Path) -> ValueError:
    return ValueError(
        f"classifier={mode!r} requires a Mistral key file, but none exists at {keyfile}. "
        "Write one API key per line to that path (or point SOLVER_MISTRAL_KEYFILE at it), "
        "or use classifier='auto'/'yolo' to run without Mistral.")


def _no_classifier_error(onnx_path: Path, keyfile: Path) -> ValueError:
    return ValueError(
        f"no tile classifier available: ONNX model missing at {onnx_path} and no "
        f"Mistral key file at {keyfile}. Restore the ONNX model, or write one API key "
        "per line to the key path (or point SOLVER_MISTRAL_KEYFILE at it), then retry.")


def get_keypool(classifier: str = None):
    """Lazy tile classifier for the image challenge.

    `classifier` (optional body param on /solve):
      - None / "auto"  — ONNX+keys -> hybrid; ONNX only if no key file; Mistral
                         only if no ONNX model; ValueError if neither is available
      - "hybrid"       — ONNX-first + Mistral fallback for unknown targets
      - "yolo"         — pure local ONNX, no Mistral (fails if model missing)
      - "mistral"      — pure Mistral vision, skip ONNX

    A missing key file is a normal state: it resolves to None and logs one warning,
    never FileNotFoundError. Explicit mistral/hybrid still need keys and raise
    ValueError when they are absent. The returned object only needs a
    .classify(image_b64, target) -> bool|None method. Cached per resolved mode.
    """
    mode = (classifier or "auto").strip().lower()
    if mode not in _VALID_CLASSIFIERS:
        raise ValueError(
            f"classifier must be one of {sorted(_VALID_CLASSIFIERS)}, got {classifier!r}")

    from .onnx_classifier import _DEFAULT_MODEL, HybridClassifier, get_classifier
    onnx = get_classifier()
    keyfile = mistral_keyfile()
    has_keys = Path(keyfile).is_file()

    if mode == "auto":
        if onnx is not None:
            mode = "hybrid" if has_keys else "onnx"
        else:
            mode = "mistral" if has_keys else "none"

    if mode == "none":
        _missing_key_warning(keyfile)
        raise _no_classifier_error(_DEFAULT_MODEL, keyfile)
    if mode in ("mistral", "hybrid") and not has_keys:
        _missing_key_warning(keyfile)
        raise _keys_required_error(mode, keyfile)

    if mode in _keypool_cache:
        return _keypool_cache[mode]

    if mode == "mistral":
        pool = _build_keypool(keyfile)
        log.info("reCAPTCHA image classifier: Mistral only")
    elif mode == "yolo":
        if onnx is None:
            raise RuntimeError(
                "classifier=yolo but ONNX model missing "
                f"(expected {_DEFAULT_MODEL})")
        pool = onnx
        log.info("reCAPTCHA image classifier: YOLO/ONNX only (no Mistral fallback)")
    elif mode == "onnx":
        _missing_key_warning(keyfile)
        pool = onnx
        log.info("reCAPTCHA image classifier: ONNX only (no Mistral key file)")
    elif onnx is None:  # hybrid requested, no ONNX model
        pool = _build_keypool(keyfile)
        log.info("reCAPTCHA image classifier: Mistral only (hybrid requested, no ONNX model)")
    else:
        pool = HybridClassifier(onnx, _build_keypool(keyfile))
        log.info("reCAPTCHA image classifier: ONNX hybrid (Mistral fallback)")

    _keypool_cache[mode] = pool
    return pool
