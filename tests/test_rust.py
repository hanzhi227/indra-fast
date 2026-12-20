"""The Rust kernels (indra-rs) give the Python code's results.

Each test runs a function with the kernels and with indra_ocr.rust.lib (and
the C++ kernels) set to None, on random inputs.  Skipped when indra-rs is not
installed."""

import os
import pickle
import time

import numpy as np
import pytest

pytest.importorskip("indra_rs")

from indra_ocr import native, rust  # noqa: E402

pytestmark = pytest.mark.skipif(rust.lib is None, reason="Rust kernels off (INDRA_OCR_RUST=0)")


@pytest.fixture
def python(monkeypatch):
    """Call f(*a, **kw) with the Rust and C++ kernels off."""

    def call(f, *a, **kw):
        with monkeypatch.context() as m:
            m.setattr(rust, "lib", None)
            m.setattr(native, "lib", None)
            return f(*a, **kw)

    return call


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    monkeypatch.setenv("INDRA_OCR_CACHE_DIR", str(tmp_path / "lmcache"))


def _random_npz(tmp_path, rng, order=3, vocab=12, bits=11, with_bits=False):
    from indra_ocr.lm import BOS, _pack

    arrays = {"order": np.int64(order), "vocab_size": np.int64(vocab)}
    if with_bits:
        arrays["bits"] = np.int64(bits)
    for n in range(order):
        hists = {tuple(rng.integers(0, vocab, n)) for _ in range(40)}
        if n:
            hists |= {(BOS,) + tuple(rng.integers(0, vocab, n - 1)) for _ in range(5)}
        ents = {h + (int(rng.integers(0, vocab)),) for h in hists for _ in range(3)}
        k = sorted(_pack(e, bits) for e in ents)
        hk = sorted({_pack(h, bits) for h in hists} | ({0} if n == 0 else set()))
        arrays[f"k{n}"] = np.array(k, np.uint64)
        arrays[f"v{n}"] = rng.uniform(-6, -0.1, len(k)).astype(np.float32)
        arrays[f"hk{n}"] = np.array(hk, np.uint64)
        arrays[f"hb{n}"] = rng.uniform(-2, 0.5, len(hk)).astype(np.float32)
    path = tmp_path / f"lm{rng.integers(1 << 30)}.npz"
    np.savez_compressed(path, **arrays) if rng.integers(2) else np.savez(path, **arrays)
    return path


def _both(path, python):
    from indra_ocr.lm import NgramLM

    return NgramLM(path), python(NgramLM, path)


def test_kernels_are_on():
    assert rust.lib is not None and rust.lib.API == rust.API


def test_tables_match(tmp_path, python):
    rng = np.random.default_rng(1)
    for trial in range(30):
        bits = int(rng.choice([11, 13]))
        path = _random_npz(tmp_path, rng, order=int(rng.integers(1, 5)), bits=bits,
                           with_bits=bits != 11)
        r, p = _both(path, python)
        for k in ("p_keys", "p_vals", "h_keys", "h_vals"):
            a, b = getattr(r, k), getattr(p, k)
            assert a.dtype == b.dtype and np.array_equal(a, b), (trial, k)
        assert (r.order, r.bits, r.vocab_size, r.max_logp) == (p.order, p.bits, p.vocab_size, p.max_logp)
        # the per-length tables still load (from the archive) when asked for
        for name in ("k", "v", "hk", "hb"):
            assert all(np.array_equal(x, y) for x, y in zip(getattr(r, name), getattr(p, name)))


def test_cache_is_used_and_refreshed(tmp_path):
    from indra_ocr.lm import NgramLM

    rng = np.random.default_rng(5)
    path = _random_npz(tmp_path, rng)
    first = rust.lib.load_tables(str(path), rust.cache_dir())
    again = rust.lib.load_tables(str(path), rust.cache_dir())
    assert not first["cached"] and again["cached"]
    assert np.array_equal(first["p_keys"], again["p_keys"])
    # a changed archive is rebuilt, not read from the stale cache
    time.sleep(0.01)
    other = _random_npz(tmp_path, rng, order=2)
    os.replace(other, path)
    fresh = rust.lib.load_tables(str(path), rust.cache_dir())
    assert not fresh["cached"] and fresh["order"] == 2
    assert NgramLM(path).order == 2


def test_lm_lookups_match(tmp_path, python):
    rng = np.random.default_rng(2)
    r, p = _both(_random_npz(tmp_path, rng), python)
    keys = [int(k) for k in rng.integers(0, 1 << 33, 3000)] + [
        int(k) for k in p.p_keys[:500] & ((1 << 33) - 1)
    ]
    assert r.rust_lm().logp_keys(keys) == p.logp_keys(keys)


def test_pickles_without_the_rust_model(tmp_path):
    from indra_ocr.lm import NgramLM

    lm = NgramLM(_random_npz(tmp_path, np.random.default_rng(4)))
    lm.rust_lm()
    back = pickle.loads(pickle.dumps(lm))
    assert back._rust is None and np.array_equal(back.p_keys, lm.p_keys)


def _ctc_steps(rng, T, V, K):
    logits = rng.standard_normal((T, V)) * 3
    logits[:, 0] += rng.uniform(-2, 4, T)  # blanks between tokens
    lp = logits - np.log(np.exp(logits).sum(1, keepdims=True))
    topi = np.argsort(-lp, 1, kind="stable")[:, :K]
    return (
        lp[:, 0].astype(np.float32),
        np.take_along_axis(lp, topi, 1).astype(np.float32),
        topi.astype(np.int64),
    )


def test_beam_search_matches(tmp_path, python):
    from indra_ocr.lm import NgramLM, beam_search

    rng = np.random.default_rng(3)
    for trial in range(200):
        path = _random_npz(tmp_path, rng, order=int(rng.integers(1, 5)))
        lm = NgramLM(path)
        steps = _ctc_steps(rng, int(rng.integers(0, 80)), 12, 8)
        kw = dict(
            alpha=float(rng.uniform(0, 1)),
            beta=float(rng.uniform(0, 2)),
            beam=int(rng.integers(1, 10)),
            cand_floor=float(rng.choice([1e-3, 1e-2])),
        )
        assert beam_search(*steps, lm, **kw) == python(beam_search, *steps, lm, **kw), trial
