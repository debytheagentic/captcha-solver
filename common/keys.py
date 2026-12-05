"""Provider-scoped key file paths. Returns paths only, never key contents."""
import os
from pathlib import Path

_COMMON = Path(__file__).resolve().parent
_CANONICAL = _COMMON / "mistral-api.key"
_LEGACY = _COMMON / "apikey.txt"


def mistral_keyfile() -> Path:
    """Resolve the Mistral key pool: env override, canonical name, then legacy name."""
    override = os.getenv("SOLVER_MISTRAL_KEYFILE")
    if override:
        path = Path(override).expanduser()
        if path.is_file():
            return path
    if _CANONICAL.is_file():
        return _CANONICAL
    if _LEGACY.is_file():
        return _LEGACY
    # Nothing on disk: return the canonical name and let the caller decide.
    return _CANONICAL
