"""The Rust kernels (indra_ocr._rs) give the results of indra-ocr v1.3.1's
Python code, kept verbatim in tests/_reference.py, on random and edge-case
inputs; and they check their inputs."""

import ctypes
import os
import pickle
import time

import numpy as np
import pytest

import _reference as REF
from indra_ocr import _rs


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    monkeypatch.setenv("INDRA_OCR_CACHE_DIR", str(tmp_path / "lmcache"))


# ------------------------------------------------------------ language model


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
    (np.savez_compressed if rng.integers(2) else np.savez)(path, **arrays)
    return path


def test_tables_match(tmp_path):
    from indra_ocr.lm import NgramLM

    rng = np.random.default_rng(1)
    for trial in range(30):
        bits = int(rng.choice([11, 13]))
        path = _random_npz(
            tmp_path, rng, order=int(rng.integers(1, 5)), bits=bits, with_bits=bits != 11
        )
        r, p = NgramLM(path), REF.NgramLM(path)
        for k in ("p_keys", "p_vals", "h_keys", "h_vals"):
            a, b = getattr(r, k), getattr(p, k)
            assert a.dtype == b.dtype and np.array_equal(a, b), (trial, k)
        assert (r.order, r.bits, r.vocab_size, r.max_logp) == (
            p.order,
            p.bits,
            p.vocab_size,
            p.max_logp,
        )


def test_cache_is_used_and_refreshed(tmp_path):
    from indra_ocr.lm import NgramLM, cache_dir

    rng = np.random.default_rng(5)
    path = _random_npz(tmp_path, rng)
    first = _rs.load_tables(str(path), cache_dir())
    again = _rs.load_tables(str(path), cache_dir())
    assert not first["cached"] and again["cached"]
    assert np.array_equal(first["p_keys"], again["p_keys"])
    # a changed archive is rebuilt, not read from the stale cache
    time.sleep(0.01)
    os.replace(_random_npz(tmp_path, rng, order=2), path)
    fresh = _rs.load_tables(str(path), cache_dir())
    assert not fresh["cached"] and fresh["order"] == 2
    assert NgramLM(path).order == 2


def test_lookups_match(tmp_path):
    from indra_ocr.lm import NgramLM

    rng = np.random.default_rng(2)
    path = _random_npz(tmp_path, rng)
    r, p = NgramLM(path), REF.NgramLM(path)
    keys = [int(k) for k in rng.integers(0, 1 << 33, 3000)] + [
        int(k) for k in p.p_keys[:500] & ((1 << 33) - 1)
    ]
    assert r.logp_keys(keys) == p.logp_keys(keys)
    for _ in range(300):
        hist = tuple(int(t) for t in rng.integers(-1, 12, int(rng.integers(0, 5))))
        t = int(rng.integers(0, 12))
        assert r.logp(hist, t) == p.logp(hist, t)


def test_pickles_without_the_rust_model(tmp_path):
    from indra_ocr.lm import NgramLM

    lm = NgramLM(_random_npz(tmp_path, np.random.default_rng(4)))
    lm.rust_lm()
    back = pickle.loads(pickle.dumps(lm))
    assert back._rust is None and np.array_equal(back.p_keys, lm.p_keys)


def _ctc_steps(rng, T, V, K, dtype):
    logits = rng.standard_normal((T, V)) * 3
    logits[:, 0] += rng.uniform(-2, 4, T)  # blanks between tokens
    lp = logits - np.log(np.exp(logits).sum(1, keepdims=True))
    topi = np.argsort(-lp, 1, kind="stable")[:, :K]
    return (
        lp[:, 0].astype(dtype),
        np.take_along_axis(lp, topi, 1).astype(dtype),
        topi.astype(np.int64),
    )


def test_beam_search_matches(tmp_path):
    from indra_ocr.lm import NgramLM, beam_search

    rng = np.random.default_rng(3)
    for trial in range(200):
        path = _random_npz(tmp_path, rng, order=int(rng.integers(1, 5)))
        dtype = np.float32 if trial % 2 else np.float64
        steps = _ctc_steps(rng, int(rng.integers(0, 80)), 12, 8, dtype)
        kw = dict(
            alpha=float(rng.uniform(0, 1)),
            beta=float(rng.uniform(0, 2)),
            beam=int(rng.integers(1, 10)),
            cand_floor=float(rng.choice([1e-3, 1e-2])),
        )
        got = beam_search(*steps, NgramLM(path), **kw)
        assert got == REF.beam_search(*steps, REF.NgramLM(path), **kw), trial


def test_language_model_checks_its_input():
    keys = np.array([1, 2, 3], np.uint64)
    vals = np.zeros(3)
    with pytest.raises(ValueError):
        _rs.NgramLM(3, 11, 10, keys[::-1].copy(), vals, keys, vals, 0.0)  # unsorted
    with pytest.raises(ValueError):
        _rs.NgramLM(3, 11, 10, keys, vals[:2], keys, vals, 0.0)  # lengths differ
    with pytest.raises(ValueError):
        _rs.NgramLM(6, 11, 10, keys, vals, keys, vals, 0.0)  # 66 bits
    lm = _rs.NgramLM(2, 11, 10, keys, vals, keys, vals, 0.0)
    z = np.zeros(2)
    with pytest.raises(ValueError):  # class id beyond the LM's tokens
        _rs.beam_search(z, z[:, None], np.full((2, 1), 1 << 12, np.int64), lm, 0.5, 1.5, 8, 0.999, 1e-3)
    with pytest.raises(ValueError):  # shapes differ
        _rs.beam_search(z, np.zeros((3, 1)), np.zeros((3, 1), np.int64), lm, 0.5, 1.5, 8, 0.999, 1e-3)


# ------------------------------------------------------------ ordering, lines


def test_cluster_matches():
    from indra_ocr.order_post import _cluster

    rng = np.random.default_rng(4)
    for n in [0, 1, 2, 5, 30, 120]:
        for kind in range(3):
            a = rng.standard_normal((n, n)) * 3
            if kind == 1:
                a = np.round(a)  # ties
            a = (a + a.T) / 2 if kind != 2 else a
            a = a.astype(np.float32)
            assert _cluster(a) == REF._cluster(a)
    with pytest.raises(ValueError):
        _rs.cluster(np.zeros((2, 3)))


def test_split_line_matches():
    from indra_ocr.pipeline import OrtOCR
    from indra_ocr.vocab import Vocab

    ocr = OrtOCR.__new__(OrtOCR)
    ocr.vocab = Vocab.latin()
    space = ocr.vocab.index[" "]
    rng = np.random.default_rng(5)
    for trial in range(300):
        n = int(rng.integers(0, 40))
        xs = np.cumsum(rng.exponential(4, n) * (rng.random(n) < 0.9) + (rng.random(n) < 0.1) * 40)
        if trial % 2:
            toks = [
                (space if rng.random() < 0.2 else int(rng.integers(1, 90)), float(x)) for x in xs
            ]
        else:
            toks = [
                (" " if rng.random() < 0.2 else chr(97 + int(rng.integers(0, 26))), np.float64(x), 3)
                for x in xs
            ]
        box = np.array([0, 10, 400, 20], np.float32)
        at = list(rng.uniform(0, xs[-1] if n else 1, int(rng.integers(0, 3))))
        assert ocr.split_line(box, toks, 3.0, at) == REF.split_line(ocr, box, toks, 3.0, at)


# ------------------------------------------------------------ text layer


def test_is_space_is_str_isspace():
    assert [c for c in range(0x110000) if _rs.is_space(c) != chr(c).isspace()] == []


def _runs(rng, n_runs, page=600.0, with_boxes=True):
    from indra_ocr.textlayer import TextLine

    runs = []
    for s in range(n_runs):
        n = int(rng.integers(1, 30))
        x = np.cumsum(rng.uniform(2, 7, n)) + rng.uniform(0, page * 0.6)
        y = rng.uniform(0, page)
        b = np.stack([x, np.full(n, y), x + 4, np.full(n, y + 9)], 1)
        if s % 3 == 0:  # centres exactly on box sides
            b = np.round(b)
        chars = [" " if rng.random() < 0.15 else chr(0x41 + int(rng.integers(0, 50))) for _ in range(n)]
        seg = [(c, tuple(bb)) for c, bb in zip(chars, b)]
        runs.append(TextLine((0, 0, 1, 1), "".join(chars), seg, 0, s, b if with_boxes else None))
    return runs


def test_assign_runs_matches():
    from indra_ocr.document import assign_runs

    rng = np.random.default_rng(6)
    for trial in range(80):
        runs = _runs(rng, int(rng.integers(0, 25)), with_boxes=trial % 4 != 0)
        k = float(rng.choice([1.0, 200 / 72]))
        m = int(rng.integers(0, 40))
        y0 = rng.uniform(0, 600 * k, m)
        x0 = rng.uniform(0, 400 * k, m)
        boxes = np.stack([x0, y0, x0 + rng.uniform(5, 300 * k, m), y0 + rng.uniform(4, 40, m)], 1)
        if trial % 2:
            boxes = np.round(boxes / 4) * 4  # equal areas and shared sides
        boxes = boxes.astype(np.float32)
        got = assign_runs(runs, boxes, k)
        want = REF.assign_runs(runs, boxes, k)
        assert got == want, trial
        assert [type(t[1]) for tk in got[0] for t in tk] == [type(t[1]) for tk in want[0] for t in tk]


def test_assign_chars_checks_its_input():
    codes = np.array([65, 66], np.uint32)
    cb = np.zeros((2, 4))
    bx = np.zeros((1, 4), np.float32)
    with pytest.raises(ValueError):
        _rs.assign_chars(codes, cb[:1], np.array([0, 2]), bx, 1.0)
    with pytest.raises(ValueError):
        _rs.assign_chars(codes, cb, np.array([0, 1]), bx, 1.0)  # does not end at len(codes)
    with pytest.raises(ValueError):
        _rs.assign_chars(codes, cb, np.array([0, 2, 1, 2]), bx, 1.0)  # decreasing
    with pytest.raises(ValueError):
        _rs.assign_chars(codes, cb, np.array([0, 2]), bx, float("nan"))


def _pdf(path):
    import pypdfium2 as pdfium
    import pypdfium2.raw as R

    doc = pdfium.PdfDocument.new()
    page = doc.new_page(612, 792)
    texts = [
        ("Upright body text, two  spaces", (1, 0, 0, 1, 72, 700)),
        ("Second line \U0001d400\U0001d401 math letters", (1, 0, 0, 1, 72, 680)),
        ("Axis label", (0, 1, -1, 0, 40, 300)),
        ("Upside down", (-1, 0, 0, -1, 400, 200)),
        ("Tilted forty-five", (0.7071, 0.7071, -0.7071, 0.7071, 300, 400)),
        (" nbsp\u3000ideographic em", (1, 0, 0, 1, 72, 600)),
    ]
    for t, mtx in texts:
        obj = R.FPDFPageObj_NewTextObj(doc.raw, b"Helvetica", ctypes.c_float(12.0))
        units = list(t.encode("utf-16-le"))
        u16 = [units[i] | units[i + 1] << 8 for i in range(0, len(units), 2)]
        R.FPDFText_SetText(obj, (ctypes.c_ushort * (len(u16) + 1))(*u16, 0))
        R.FPDFPageObj_Transform(obj, *mtx)
        R.FPDFPage_InsertObject(page.raw, obj)
    R.FPDFPage_GenerateContent(page.raw)
    doc.save(str(path))


def test_extract_runs_matches(tmp_path):
    import pypdfium2 as pdfium

    from indra_ocr.textlayer import extract_runs

    _pdf(tmp_path / "p.pdf")
    page = pdfium.PdfDocument(str(tmp_path / "p.pdf"))[0]
    for turn, frame in [(0, None), (1, None), (2, None), (3, None), (0, 3)]:
        got, gst = extract_runs(page, turn, frame)
        want, wst = REF.extract_runs(page, turn, frame)
        assert gst == wst
        assert [(r.bbox, r.text, r.chars, r.quarter, r.seq) for r in got] == [
            (r.bbox, r.text, r.chars, r.quarter, r.seq) for r in want
        ]
        assert all((a.boxes == b.boxes).all() for a, b in zip(got, want))


def test_char_loop_matches_code_point():
    # surrogate pairs, lone surrogates, breaks, the hyphen mark, spaces, no box
    codes = np.array([0xD835, 0xDC64, 0x61, 0xD835, 0x62, 0xDC64, 0x0D, 0x02, 0x20, 0x63], np.uint32)
    q = np.zeros(len(codes), np.int8)
    ok = np.ones(len(codes), np.uint8)
    chars, qs, src, breaks, counted, n_chars, n_rot, quarters, err = _rs.pdf_char_loop(codes, q, ok, 0)
    want = []
    i, low = 0, False
    for i in range(len(codes)):
        if low:
            low = False
            continue
        u = int(codes[i])
        u2 = int(codes[i + 1]) if 0xD800 <= u <= 0xDBFF and i + 1 < len(codes) else 0
        c, low = REF.code_point(u, u2)
        if c not in "\r\n":
            want.append("-" if c == "\x02" else c)
    assert chars.astype("<u4").tobytes().decode("utf-32-le") == "".join(want) and err == 0
    assert breaks == [5]  # before the carriage return: 𝑤 a \ufffd b \ufffd
    ok[-1] = 0
    assert _rs.pdf_char_loop(codes, q, ok, 0)[-1] == 2  # no box
    big = codes.copy()
    big[2] = 0x110000
    assert _rs.pdf_char_loop(big, q, ok, 0)[-1] == 1  # beyond U+10FFFF
    with pytest.raises(ValueError):
        _rs.pdf_char_loop(codes, np.full(len(codes), 4, np.int8), ok, 0)
    with pytest.raises(ValueError):
        _rs.pdf_char_data(0, 1, 1, 1, 1)  # a null text page
