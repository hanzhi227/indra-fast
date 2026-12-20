"""The beam search on the lines a real page sends to it: Rust vs the v1.3.1 Python
(tests/_reference.py).  Usage: python bench/receipt/bench_beam.py IMAGE"""
import sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
import _reference as REF  # noqa: E402
import indra_ocr  # noqa: E402
from indra_ocr import lm as L  # noqa: E402

calls = []
orig = L.beam_search


def rec(*a, **kw):
    calls.append((a, kw))
    return orig(*a, **kw)


L.beam_search = rec
conv = indra_ocr.load(threads=4, mode="ocr")
list(conv.convert(sys.argv[1]))
L.beam_search = orig
print(f"{len(calls)} lines went to the beam search")
refs = {}


def run(label, f, mk, reps=20):
    jobs = [(a, kw, mk(a[3])) for a, kw in calls]
    outs = [f(*a[:3], m, *a[4:], **kw) for a, kw, m in jobs]  # warm (fills the lookup caches)
    t = time.perf_counter()
    for _ in range(reps):
        for a, kw, m in jobs:
            f(*a[:3], m, *a[4:], **kw)
    print(f"  {label:7s} {(time.perf_counter() - t) / reps * 1000:7.2f} ms per page (warm LM cache)")
    return outs


py = run("python", REF.beam_search, lambda m: refs.setdefault(id(m), REF.NgramLM(m._path)))
rs = run("rust", orig, lambda m: m)
print("identical:", py == rs)
