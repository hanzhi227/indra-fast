"""Load time, warm page times and thread count for one INDRA_OCR_THREAD_POOL mode."""
import os, sys, time, statistics, indra_ocr
img, n = sys.argv[1], int(sys.argv[2])
t = time.time(); c = time.process_time(); conv = indra_ocr.load(threads=4, mode="ocr")
load_w, load_c = time.time() - t, time.process_time() - c
pages = []
for _ in range(n + 1):
    t = time.time(); list(conv.convert(img)); pages.append(time.time() - t)
thr = int([l for l in open("/proc/self/status") if l.startswith("Threads")][0].split()[1])
w = pages[1:]
print(f"{conv.ocr.thread_mode if hasattr(conv,'ocr') else os.environ.get('INDRA_OCR_THREAD_POOL','global'):8s} "
      f"load {load_w:5.2f}s (cpu {load_c:5.1f}s) | page0 {pages[0]:.2f}s | warm median {statistics.median(w):.2f}s "
      f"min {min(w):.2f} max {max(w):.2f} | threads {thr}")
