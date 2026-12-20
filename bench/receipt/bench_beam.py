"""Python vs C++ vs Rust beam search on the lines a real page sends to it."""
import sys, time, numpy as np, indra_ocr
from indra_ocr import lm as L, native, rust
calls = []
orig = L.beam_search
def rec(*a, **kw):
    calls.append((a, kw)); return orig(*a, **kw)
L.beam_search = rec
import indra_ocr.pipeline as P
conv = indra_ocr.load(threads=4, mode="ocr")
list(conv.convert(sys.argv[1]))
L.beam_search = orig
print(f"{len(calls)} lines went to the beam search")
def run(label, rlib, nlib, reps=20):
    rust.lib, native.lib = rlib, nlib
    for a, kw in calls: a[3].cache.clear(); a[3].ikcache.clear(); a[3]._rust = None; a[3]._native = None
    outs = [orig(*a, **kw) for a, kw in calls]  # warm (builds models, fills caches)
    t = time.perf_counter()
    for _ in range(reps):
        for a, kw in calls: orig(*a, **kw)
    dt = (time.perf_counter() - t) / reps
    print(f"  {label:7s} {dt*1000:7.2f} ms per page (warm LM cache)")
    return outs
R, N = rust.lib, native.lib
py = run("python", None, None); cpp = run("c++", None, N); rs = run("rust", R, None)
print("identical:", py == cpp == rs)
