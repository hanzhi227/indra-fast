"""Warm page time and output for one configuration: threads, provider."""
import os, sys, tempfile, time, statistics, indra_ocr
img, threads, prov, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
providers = {"cpu": None, "ov-cpu": [("OpenVINOExecutionProvider", {"device_type": "CPU", "cache_dir": os.path.join(tempfile.gettempdir(), "indra-ov-cpu")}), "CPUExecutionProvider"]}[prov]
t = time.time(); conv = indra_ocr.load(threads=threads, mode="ocr", providers=providers); load = time.time() - t
first = "\n".join(str(getattr(p, "markdown", p)) for _, p in conv.convert(img)); open(out, "w").write(first)
w = []
for _ in range(8):
    t = time.time(); list(conv.convert(img)); w.append(time.time() - t)
print(f"threads={threads} {prov:7s} load {load:5.2f}s | warm median {statistics.median(w)*1000:4.0f} ms (min {min(w)*1000:.0f})")
