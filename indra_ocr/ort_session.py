"""ONNX Runtime sessions that give a GPU arena's free memory back after every run.

ONNX Runtime's CUDA provider keeps the largest allocation each session ever
needed (its BFC arena never shrinks on its own), and the line batches change
shape with every page, so a process grows until the device is full.  119 mixed
pages on an A100 (onnxruntime-gpu 1.19.2): 0.57 GB after loading, 2.1 GB after
the run and held for good; in a service with 8 workers on a 16 GB T4, one worker
reached 5.2 GB and pages failed with CUDA OOM.  With
``memory.enable_memory_arena_shrinkage`` on each run the same 119 pages idle at
0.66 GB (peak 1.7 GB while a page runs), at the same speed (4.7 vs 4.5 pages/s).
The CPU arena is off instead (``enable_cpu_mem_arena``), which this does not
touch.  PR #23 by wuxuedaifu (Apache-2.0).
"""

from __future__ import annotations

import os

_GLOBAL_POOL: int | None = None  # the size the process-wide pool was made with


def configure_threads(so, threads: int) -> str:
    """Set how the sessions made with ``so`` get their threads; returns the mode used.

    Every session used to get its own intra-op pool of ``threads`` threads that
    spin while idle.  Indra makes about 20 sessions, so a 4-core machine had 64
    threads, and nearly all of them ran at once: loading took 19 s instead of
    about 1, and pages were slower and erratic.  INDRA_OCR_THREAD_POOL picks:

    - ``nospin`` (default): per-session pools whose threads sleep when idle.
      On a 4-core N150: load 19.9 s -> 1.7 s, a receipt page 4.9 s -> 0.33 s.
    - ``global``: one process-wide pool of ``threads`` shared by every session
      (17 threads instead of 71, the same speed).  ONNX Runtime makes it once,
      before the first session, so the first ``threads`` given wins, and it is
      process-wide state; falls back to ``nospin`` if a session already exists.
    - ``session``: ONNX Runtime's default (per-session pools that spin).
    """
    global _GLOBAL_POOL
    mode = os.environ.get("INDRA_OCR_THREAD_POOL", "nospin").strip().lower() or "nospin"
    if mode == "global":
        if _GLOBAL_POOL is None:
            try:
                import onnxruntime.capi._pybind_state as C

                C.set_global_thread_pool_sizes(threads, 1)
                _GLOBAL_POOL = threads
            except Exception:  # noqa: BLE001  (environment already made: no global pool)
                mode = "nospin"
        if mode == "global":
            so.use_per_session_threads = False
            so.intra_op_num_threads = 0  # the global pool's size applies
            so.inter_op_num_threads = 0
            return mode
    if mode in ("nospin", "global"):
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        so.add_session_config_entry("session.inter_op.allow_spinning", "0")
        return "nospin"
    return "session"


def gpu_run_options(providers: list):
    """RunOptions for sessions on a GPU: give the arena's free memory back after
    every run.  None on CPU.  The device is the provider's ``device_id`` (0 by
    default)."""
    for p in providers:
        name, opts = (p, {}) if isinstance(p, str) else (p[0], p[1] or {})
        if name == "CUDAExecutionProvider":
            import onnxruntime as ort

            ro = ort.RunOptions()
            ro.add_run_config_entry(
                "memory.enable_memory_arena_shrinkage", f"gpu:{opts.get('device_id', 0)}"
            )
            return ro
    return None


class _ShrinkingSession:
    """An InferenceSession whose runs carry the arena-shrinkage RunOptions."""

    def __init__(self, sess, run_options):
        self._sess, self._ro = sess, run_options

    def run(self, output_names, input_feed, run_options=None):
        return self._sess.run(output_names, input_feed, run_options or self._ro)

    def __getattr__(self, name):
        return getattr(self._sess, name)


def session(path, so, providers):
    """ort.InferenceSession(path, so, providers=providers); on a GPU, wrapped so
    that every run gives the arena's free memory back."""
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), so, providers=providers)
    ro = gpu_run_options(providers)
    return sess if ro is None else _ShrinkingSession(sess, ro)
