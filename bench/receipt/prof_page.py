"""Profile indra_ocr on one image: load, then N pages, cProfile of the warm pages."""
import cProfile, pstats, sys, time, indra_ocr
img = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 3
t = time.time(); conv = indra_ocr.load(threads=4, mode="ocr"); print(f"load {time.time()-t:.2f}s")
t = time.time(); list(conv.convert(img)); print(f"page0 {time.time()-t:.2f}s")
pr = cProfile.Profile(); t = time.time(); pr.enable()
for _ in range(n): list(conv.convert(img))
pr.disable(); print(f"warm avg {(time.time()-t)/n:.2f}s")
pstats.Stats(pr).sort_stats(sys.argv[3] if len(sys.argv) > 3 else "tottime").print_stats(22)
