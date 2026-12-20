"""indra_rs.load_tables vs lm.NgramLM (Python): identical tables, and timings."""
import sys, time, tempfile, numpy as np, indra_rs
from indra_ocr.lm import NgramLM
M = sys.argv[1]
cache = tempfile.mkdtemp()
for name in ("lm", "lm_cjk", "lm_world"):
    f = f"{M}/{name}.npz"
    t = time.time(); py = NgramLM(f); tp = time.time() - t
    t = time.time(); r = indra_rs.load_tables(f, cache); tc = time.time() - t
    t = time.time(); r2 = indra_rs.load_tables(f, cache); tw = time.time() - t
    assert not r["cached"] and r2["cached"]
    for d in (r, r2):
        for k in ("p_keys", "p_vals", "h_keys", "h_vals"):
            a, b = getattr(py, k), d[k]
            assert a.dtype == b.dtype and np.array_equal(a, b), (name, k)
        assert d["max_logp"] == py.max_logp and d["order"] == py.order and d["bits"] == py.bits
    print(f"{name:9s} python {tp:5.2f}s | rust build {tc:5.2f}s | rust cached {tw:5.3f}s | identical")
