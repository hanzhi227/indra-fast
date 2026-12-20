# indra_ocr._rs

Indra OCR's Rust kernels (PyO3), built into the `indra-ocr` package by maturin: `pip install .` or
`uv pip install -e ".[test]"` from the repository root compiles them (a Rust toolchain is needed).
There is no Python fallback; `tests/test_rust.py` checks every kernel against the v1.3.1 Python
code kept in `tests/_reference.py`.

- `src/lib.rs`: the n-gram language model. `load_tables` reads an `lm*.npz`, merges and sorts its
  tables and caches the result on disk (`INDRA_OCR_CACHE_DIR`, default `~/.cache/indra-ocr/lm`);
  `NgramLM.logp_keys` and `beam_search` are the CTC prefix beam search with the LM.
- `src/kernels.rs`: `cluster` (reading-order groups), `split_points` (line cuts), `assign_chars`
  (text-layer characters to detected lines), `pdf_char_data` / `pdf_char_loop` (the per-character
  pdfium loop of the PDF text layer), `is_space`.

Results and the method behind them: [docs/fast-fork.md](../../docs/fast-fork.md).
