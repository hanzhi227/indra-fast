"""End-to-end: fresh-process load + first page + median of 8 warm pages, CPU or GPU."""
import sys, time, statistics
t0 = time.time()
import indra_ocr
img, dev = sys.argv[1], sys.argv[2]
prov = [("OpenVINOExecutionProvider", {"device_type": "GPU", "cache_dir": sys.argv[3]}), "CPUExecutionProvider"] if dev == "gpu" else None
t = time.time(); conv = indra_ocr.load(threads=4, mode="ocr", providers=prov); load = time.time() - t
t = time.time(); first = [p for _, p in conv.convert(img)]; p0 = time.time() - t
w = []
for _ in range(8):
    t = time.time(); list(conv.convert(img)); w.append(time.time() - t)
print(f"{sys.argv[4]:28s} import+load {load + (t0 and 0):5.2f}s | first page {p0:5.2f}s | warm median {statistics.median(w):.2f}s (min {min(w):.2f}, max {max(w):.2f}) | total to first text {time.time()-t0 - sum(w):5.2f}s")
