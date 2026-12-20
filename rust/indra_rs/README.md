# indra-rs

Optional Rust kernels for Indra OCR's n-gram language model (`indra_ocr/rust.py` loads them;
`INDRA_OCR_RUST=0` turns them off). Results are identical to the Python code (tests/test_rust.py).

- `load_tables`: lm.NgramLM's table set-up from the .npz, plus an on-disk cache of the finished
  tables (`INDRA_OCR_CACHE_DIR`, default `~/.cache/indra-ocr/lm`; `0` turns it off).
- `NgramLM.logp_keys`, `beam_search`: a port of native/src/cpp/lm.cpp.

Build into the active venv:

```bash
VIRTUAL_ENV=$PWD/../../.venv RUSTFLAGS="-C target-cpu=native" maturin develop --release
```

Measured on an Intel N150 (4 cores), one receipt photo:

| | Python | C++ (indra-ocr-native) | Rust |
|---|---|---|---|
| LM table set-up, lm.npz | 0.24 s | (Python) | 0.11 s build, 0.03 s cached |
| beam search, one page | 13.1 ms | 2.2 ms | 2.0 ms |

The large win in this fork is not here but in `ort_session.configure_threads`: ONNX Runtime's
per-session spinning thread pools (about 20 sessions x 4 threads) oversubscribed the CPU, making
load 19.9 s and a page 4.9 s; with spinning off they are 0.8 s and 0.32 s.
