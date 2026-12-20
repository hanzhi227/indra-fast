"""Optional Rust kernels: the indra-rs package (build with maturin in rust/indra_rs).

``lib`` is the module, or None when it is not installed, does not load, has
another API, or the environment sets INDRA_OCR_RUST=0.  Callers keep their
Python (and C++, see native.py) code for the None case and for a kernel that
raises; the kernels give the same results as that code.

- lm.NgramLM's table set-up (load_tables), with an on-disk cache of the
  finished tables (``cache_dir``);
- lm.beam_search and NgramLM.logp_keys.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

API = 1


def _load():
    if os.environ.get("INDRA_OCR_RUST", "").strip() == "0":
        return None
    try:
        import indra_rs as m
    except ImportError:
        return None
    except Exception as e:  # noqa: BLE001
        warnings.warn(f"indra-rs does not load ({type(e).__name__}: {e})", RuntimeWarning, stacklevel=2)
        return None
    if getattr(m, "API", None) != API:
        warnings.warn(f"indra-rs has API {getattr(m, 'API', None)}, need {API}", RuntimeWarning, stacklevel=2)
        return None
    return m


lib = _load()
_reported: set[str] = set()


def cache_dir() -> Path | None:
    """Where the LM table cache lives: INDRA_OCR_CACHE_DIR ("" or "0" turns it
    off), else $XDG_CACHE_HOME/indra-ocr/lm, else ~/.cache/indra-ocr/lm."""
    env = os.environ.get("INDRA_OCR_CACHE_DIR")
    if env is not None:
        return None if env.strip() in ("", "0") else Path(env)
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "indra-ocr" / "lm"


def failed(name: str, e: Exception) -> None:
    """Report a kernel's exception once; the caller runs its other code."""
    if name not in _reported:
        _reported.add(name)
        warnings.warn(f"indra-rs {name} failed ({type(e).__name__}: {e}); using the fallback",
                      RuntimeWarning, stacklevel=3)
