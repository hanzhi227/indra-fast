# Indra OCR, fast fork: results and method

An unofficial fork of [datalab-to/indra](https://github.com/datalab-to/indra) v1.3.1. The models,
the pipeline and the output are unchanged; what changed is how fast it starts and reads a page on a
small CPU, and which language the hot loops are written in.

## Results

Measured on an Intel N150 (4 cores, 12 GB, Linux 7.0, Python 3.12, onnxruntime-openvino 1.24.1),
reading one phone photo of a thermal-paper receipt (about 40 text lines). "Warm page" is the median
of 8 reads after the first, in the same process. Each row is a fresh process.

| | Load | First page | Warm page | Start to first text |
|---|---|---|---|---|
| upstream v1.3.1, CPU | 17.5 s | 5.8 s | 4.77 s (4.15-5.15) | 23.5 s |
| **this fork, CPU** | **0.78 s** | **0.38 s** | **0.32 s (0.31-0.37)** | **1.3 s** |
| upstream v1.3.1, Intel iGPU (OpenVINO, warm compile cache) | 19.7 s | 3.2 s | 0.63 s | 22.9 s |
| this fork, Intel iGPU (same) | 1.4 s | 1.2 s | 0.61 s | 2.7 s |

The fork's text is byte-identical to upstream's on CPU (same md5). With the fork the 4 CPU cores
beat the iGPU, so on machines like this one there is no reason to set up the GPU path.

The whole `indra-ocr IMAGE --format text --mode ocr --no-math` command, including Python start-up
and imports, takes 1.3 s.

## What was slow

Profiling showed the language-model set-up taking 13.8 s of the 19.9 s load, but loading those
tables alone in a fresh process took 0.25 s. The difference was CPU contention: during load the
process burned 76 s of CPU in 20 s of wall time with 64-71 threads runnable.

ONNX Runtime gives every session its own intra-op thread pool, and by default idle pool threads
spin. Indra opens about 20 sessions (detector, recognizers per script, orientation, layout, tables,
math, ...) with 4 threads each, so on a 4-core machine dozens of spinning threads competed with the
one thread doing real work, during load and during every page.

## Changes

1. **Idle threads sleep** (`indra_ocr/ort_session.py: configure_threads`):
   `session.intra_op.allow_spinning = 0` and `session.inter_op.allow_spinning = 0` for every session.
   This is almost all of the speed-up: load 19.9 s -> 1.7 s, warm page 4.9 s -> 0.33 s, output
   byte-identical. (A single global thread pool gave the same speed with 17 threads instead of 71,
   but it is process-wide state, so the fork uses per-session pools that sleep.)

2. **Rust kernels** (`rust/indra_rs`, built into the package as `indra_ocr._rs` with PyO3 and
   maturin), replacing both the pure-Python loops and the optional C++ package `indra-ocr-native`:

   | kernel | replaces | Python | C++ | Rust |
   |---|---|---|---|---|
   | `load_tables` + on-disk cache | `lm.NgramLM` set-up (inflate, merge, sort) | 0.24 s per table | (Python) | 0.11 s built, 0.03 s cached |
   | `NgramLM.logp_keys`, `beam_search` | `lm.beam_search` | 13.1 ms / page | 2.2 ms / page | 2.0 ms / page |
   | `cluster` | `order_post._cluster` (reading order) | | C++ | Rust |
   | `split_points` | `OrtOCR.split_line` cuts | | C++ | Rust |
   | `assign_chars` | `document.assign_runs` (text-layer chars to lines) | | C++ | Rust |
   | `pdf_char_data`, `pdf_char_loop` | `textlayer.extract_runs` per-character pdfium loop | | C++ | Rust |

   The LM table cache lives in `~/.cache/indra-ocr/lm` (`INDRA_OCR_CACHE_DIR` to move it, `0` to turn
   it off); an entry is rebuilt when its `.npz` changes (size and mtime).

3. **No legacy paths.** The Python fallbacks, the C++ package and its loader are gone; Rust is the only
   implementation. The v1.3.1 Python code is kept verbatim in `tests/_reference.py` as the
   specification, and `tests/test_rust.py` checks every kernel against it on random and edge-case
   inputs (200 random beam searches, 30 random LMs, 80 random text layers, a generated PDF with
   rotated, tilted, surrogate-pair and non-breaking-space text, ...). The former C++ tests passed
   against the Rust kernels before the C++ was deleted. 277 tests pass.

4. Upstream's release and maintenance workflows (PyPI publishing, Hugging Face model card and tags,
   issue and label bots) are removed: they need upstream's secrets. `tests.yml` builds the Rust
   kernels and runs the tests.

## Tried and rejected

| idea | result | why rejected |
|---|---|---|
| Intel iGPU via OpenVINO EP | 0.61 s / page | slower than the fork on CPU; needed a newer Intel compute runtime than Ubuntu 24.04 ships (PCI 8086:46d4 is unknown to NEO 23.43) |
| OpenVINO EP on CPU | 0.25 s / page | 2 s more load, and the text changes (one line worse) |
| int8 dynamic quantization of `rec.onnx` | 0.58 s / page | slower (no VNNI on the N150) and small print much worse |
| 2 or 3 threads instead of 4 | 0.33 / 0.33 s | slower than 4 |
| porting `ctc.peak_prob` / `ctc.lm_inputs` to Rust | ~10 ms / page to gain | float32 `exp`/`log` would not match numpy's bit for bit, so output could change |

## Where a page's time goes now

About 210 ms in ONNX Runtime (recognizer 82 ms, detector 55 ms, orientation 28 ms, the rest small)
and about 110 ms in OpenCV / numpy pre- and post-processing (JPEG decode, the skew search's
rotations, line crops). No Python loop is left on the hot path.

## Reproduce

```bash
uv venv --python 3.12 && uv pip install -e ".[test]"     # needs a Rust toolchain
uv run --no-sync pytest -q
python bench/receipt/e2e.py IMAGE cpu x "this fork, CPU"  # load, first page, warm median
python bench/receipt/model_split.py IMAGE                  # time per ONNX model
python bench/receipt/bench_beam.py IMAGE                   # beam search: Rust on real lines
```

Numbers are from one machine and one receipt photo; other pages and CPUs will differ. The
thread-spinning effect grows with the number of sessions relative to cores, so small CPUs gain most.
