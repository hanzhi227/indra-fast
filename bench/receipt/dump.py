import sys, indra_ocr
conv = indra_ocr.load(threads=4, mode="ocr")
open(sys.argv[2], "w").write("\n".join(str(getattr(p, "markdown", p)) for _, p in conv.convert(sys.argv[1])))
