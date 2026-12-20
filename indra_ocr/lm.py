"""Beam search with a token n-gram language model, for lines the recognizer is
unsure of.

The recognizer reads greedily: one best class per step.  On a line whose
confidence is under the gate, a CTC prefix beam search keeps several readings
and the language model breaks close calls between them:
score = log P_ctc + alpha * log P_lm + beta * tokens.  The recognizer's own
probabilities still decide, so a clearly written odd word survives.

lm.npz holds the model as a backoff table (no pickle): per history length n,
sorted keys of the (history, token) pairs the model holds, with their
log-probabilities, and sorted history keys with their backoff weights.  A key
packs tokens ``bits`` bits each (0 = line start, t + 1 = token t): 11 unless
the file says more (a larger vocab), with order x bits at most TAG_SHIFT.

The tables, the lookups and the search run in Rust (indra_ocr._rs).  The
merged tables are cached on disk next to nothing else (``cache_dir``), so a
start reads one flat file per model instead of inflating and sorting the
archive.  tests/_reference.py keeps the former Python code they match.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np

from . import _rs

BITS = 11  # per token, unless lm.npz holds "bits"
TAG_SHIFT = 61  # the history length goes in the top 3 bits
BOS = -1


def _pack(tokens, bits: int = BITS) -> int:
    k = 0
    for t in tokens:
        k = (k << bits) | (0 if t == BOS else t + 1)
    return k


def cache_dir() -> Path | None:
    """Where the merged LM tables are cached: INDRA_OCR_CACHE_DIR ("" or "0"
    turns the cache off), else $XDG_CACHE_HOME/indra-ocr/lm, else
    ~/.cache/indra-ocr/lm.  A cache entry is rebuilt when its archive changes."""
    env = os.environ.get("INDRA_OCR_CACHE_DIR")
    if env is not None:
        return None if env.strip() in ("", "0") else Path(env)
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "indra-ocr" / "lm"


class NgramLM:
    """An lm.npz model: ``p_keys`` / ``p_vals`` (every (history, token) pair,
    the history length in the top bits) and ``h_keys`` / ``h_vals`` (the
    histories and their backoff weights), sorted, float64 values."""

    def __init__(self, path):
        self._path = path
        d = _rs.load_tables(str(path), cache_dir())
        self.order, self.bits = int(d["order"]), int(d["bits"])
        self.vocab_size = int(d["vocab_size"])
        self.max_logp = float(d["max_logp"])  # bounds every logp: the search's pruning uses it
        self.p_keys, self.p_vals = d["p_keys"], d["p_vals"]
        self.h_keys, self.h_vals = d["h_keys"], d["h_vals"]
        self._rust = None

    def __getstate__(self) -> dict:
        # the Rust model lives in this process: rebuilt on demand
        return {**self.__dict__, "_rust": None}

    def rust_lm(self):
        """The Rust model over these tables (it keeps its own lookup cache)."""
        if self._rust is None:
            self._rust = _rs.NgramLM(
                self.order,
                self.bits,
                self.vocab_size,
                self.p_keys,
                self.p_vals,
                self.h_keys,
                self.h_vals,
                self.max_logp,
            )
        return self._rust

    def logp_keys(self, keys: list[int]) -> list[float]:
        """logp for many (history, token) pairs, each given as one key: the
        last order - 1 history tokens and then the token, packed (``_pack``)."""
        return self.rust_lm().logp_keys([int(k) for k in keys])

    def logp(self, hist: tuple, t: int) -> float:
        """log P(t | hist) for a history of any length: the longest suffix of
        ``hist`` (at most order - 1 tokens) the model has seen, backing off
        from there.  (logp_keys packs the history into the key instead, so a
        short history there reads as one that starts the line.)"""
        hist = tuple(hist)
        top = min(len(hist), self.order - 1)
        hs = [hist[len(hist) - n :] if n else () for n in range(top + 1)]

        def find(keys, vals, n, toks):
            q = np.uint64(_pack(toks, self.bits) | (n << TAG_SHIFT))
            i = int(np.searchsorted(keys, q))
            return float(vals[i]) if i < len(keys) and keys[i] == q else None

        m = 0  # the longest history the model has seen
        for n in range(1, top + 1):
            if find(self.h_keys, self.h_vals, n, hs[n]) is None:
                break
            m = n
        acc = 0.0
        for n in range(m, -1, -1):
            v = find(self.p_keys, self.p_vals, n, hs[n] + (t,))
            if v is not None:
                return acc + v
            acc += find(self.h_keys, self.h_vals, n, hs[n])
        return acc - math.log(self.vocab_size)


def beam_search(
    blank: np.ndarray,
    topv: np.ndarray,
    topi: np.ndarray,
    lm: NgramLM,
    alpha: float = 0.5,
    beta: float = 1.5,
    beam: int = 8,
    blank_skip: float = 0.999,
    cand_floor: float = 1e-3,
) -> tuple[list[int], list[int]]:
    """CTC prefix beam search over a line's steps.  blank: [T] blank
    log-probabilities; topv / topi: [T, k] the k best classes per step (blank
    included) and their log-probabilities; a class under ``cand_floor``
    probability at a step is not tried there.  Returns (token ids, the step
    where each token was first emitted)."""
    blank = np.ascontiguousarray(blank, np.float64).reshape(-1)
    topv = np.ascontiguousarray(topv, np.float64)
    topi = np.ascontiguousarray(topi, np.int64)
    if topv.ndim != 2:  # an empty line, or one step given flat
        topv, topi = topv.reshape(len(blank), -1), topi.reshape(len(blank), -1)
    ids, steps = _rs.beam_search(
        blank,
        topv,
        topi,
        lm.rust_lm(),
        alpha,
        beta,
        beam,
        blank_skip,
        cand_floor,
    )
    return list(ids), list(steps)
