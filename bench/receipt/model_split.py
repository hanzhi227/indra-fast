"""Per-model ONNX time on a warm page, and the rest (Python / OpenCV)."""
import sys, time, collections, indra_ocr, onnxruntime as ort
from indra_ocr import ort_session
tot = collections.Counter(); cnt = collections.Counter()
orig = ort.InferenceSession.run
def run(self, *a, **kw):
    t = time.perf_counter(); r = orig(self, *a, **kw)
    name = self._model_path.rsplit('/', 1)[-1]; tot[name] += time.perf_counter() - t; cnt[name] += 1; return r
ort.InferenceSession.run = run
conv = indra_ocr.load(threads=int(sys.argv[2]) if len(sys.argv) > 2 else 4, mode="ocr")
list(conv.convert(sys.argv[1])); tot.clear(); cnt.clear()
N = 10; t = time.perf_counter()
for _ in range(N): list(conv.convert(sys.argv[1]))
page = (time.perf_counter() - t) / N
for k, v in tot.most_common(): print(f"  {k:18s} {v/N*1000:6.1f} ms  ({cnt[k]//N} runs)")
print(f"  {'onnx total':18s} {sum(tot.values())/N*1000:6.1f} ms | rest {1000*(page - sum(tot.values())/N):6.1f} ms | page {page*1000:.0f} ms")
