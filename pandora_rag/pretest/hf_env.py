"""Pin the Hugging Face cache to repo-root `.hf_cache` to avoid reusing a broken or unavailable system HF_HOME."""
from __future__ import annotations

import os
from pathlib import Path


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def init_pandora_hf_home(*, root: Path | None = None) -> Path:
    """Call before importing datasets / transformers.

    If ``PANDORA_USE_SYSTEM_HF_HOME=1`` (or true/yes), keep the ``HF_HOME`` environment variable.
    """
    r = root if root is not None else repo_root()
    target = (r / ".hf_cache").resolve()
    target.mkdir(parents=True, exist_ok=True)
    if os.environ.get("PANDORA_USE_SYSTEM_HF_HOME", "").lower() not in ("1", "true", "yes"):
        os.environ["HF_HOME"] = str(target)
    return target
