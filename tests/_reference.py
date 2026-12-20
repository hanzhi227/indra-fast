"""Reference implementations: the pure-Python code of indra-ocr v1.3.1, verbatim.

The library now runs these loops in Rust only (indra_ocr._rs).  The tests compare
the Rust kernels against these copies, so they stay the specification.  Generated
from `git show v1.3.1:indra_ocr/<module>.py`; the native-kernel branches are
skipped (``native.lib`` is None here)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np

from indra_ocr.document import right_to_left
from indra_ocr.textlayer import TextLine, _device_affine, _quarter, _turn_frame, bad_char_count



# ---------------------------------------------------------------- lm.py (whole module)

native = SimpleNamespace(lib=None)  # the reference: no kernels
_assign_native = _native_chars = None  # named only in the skipped kernel branches

BITS = 11  # per token, unless lm.npz holds "bits"
TAG_SHIFT = 61  # the history length goes in the top 3 bits
BOS = -1
SCALAR_KEYS = 4  # logp_keys looks up at most this many new keys one at a time


def _pack(tokens, bits: int = BITS) -> int:
    k = 0
    for t in tokens:
        k = (k << bits) | (0 if t == BOS else t + 1)
    return k


class NgramLM:
    def __init__(self, path):
        z = np.load(path)
        self.order = int(z["order"])
        self.vocab_size = int(z["vocab_size"])
        self.bits = int(z["bits"]) if "bits" in z else BITS
        if self.order * self.bits > TAG_SHIFT:
            raise ValueError(f"order {self.order} x {self.bits} bits do not fit a key")
        self.k = [z[f"k{n}"] for n in range(self.order)]
        self.v = [z[f"v{n}"] for n in range(self.order)]
        self.hk = [z[f"hk{n}"] for n in range(self.order)]
        self.hb = [z[f"hb{n}"] for n in range(self.order)]
        self.cache: dict = {}
        self.ikcache: dict = {}
        # All history lengths in one sorted table, the length in the top bits
        # (keys use at most order x bits), so a step needs one search per table.
        tags = [np.uint64(n) << np.uint64(TAG_SHIFT) for n in range(self.order)]
        for name, keys, vals in (("p", self.k, self.v), ("h", self.hk, self.hb)):
            allk = np.concatenate([k | t for k, t in zip(keys, tags)])
            allv = np.concatenate(vals).astype(np.float64)
            o = np.argsort(allk)
            setattr(self, f"{name}_keys", allk[o])
            setattr(self, f"{name}_vals", allv[o])
        n = np.arange(self.order, dtype=np.uint64)
        self._tags = (n << np.uint64(TAG_SHIFT))[None, :]
        self._masks = ((np.uint64(1) << (np.uint64(self.bits) * n)) - np.uint64(1))[
            None, :
        ]
        self._native = None  # the C++ model over the same tables, made on first use

    def __getstate__(self) -> dict:
        # the native model points into this process's tables: rebuilt on demand
        return {**self.__dict__, "_native": None}

    def native_lm(self):
        """The native kernels' NgramLM over these tables (same values as logp_keys)."""
        if self._native is None:
            self._native = native.lib.NgramLM(
                self.order,
                self.bits,
                self.vocab_size,
                self.p_keys,
                self.p_vals,
                self.h_keys,
                self.h_vals,
                self.max_logp,
            )
        return self._native

    @property
    def max_logp(self) -> float:
        """An upper bound of every value logp and logp_keys return: the largest
        log-probability plus every positive backoff weight a back-off can add."""
        if not hasattr(self, "_max_logp"):
            top = max(float(self.p_vals.max()), -math.log(self.vocab_size))
            bo = sum(max(0.0, float(h.max())) for h in self.hb if len(h))
            self._max_logp = top + bo
        return self._max_logp

    @staticmethod
    def _find(keys: np.ndarray, key: int) -> int:
        i = int(np.searchsorted(keys, np.uint64(key)))
        return i if i < len(keys) and int(keys[i]) == key else -1

    def logp(self, hist: tuple, t: int) -> float:
        ck = (hist, t)
        v = self.cache.get(ck)
        if v is not None:
            return v
        top = min(len(hist), self.order - 1)
        hs = [tuple(hist[len(hist) - n :]) if n else () for n in range(top + 1)]
        m = 0  # the longest history the model has seen
        for n in range(1, top + 1):
            if self._find(self.hk[n], _pack(hs[n], self.bits)) < 0:
                break
            m = n
        acc, v = 0.0, None
        for n in range(m, -1, -1):
            i = self._find(self.k[n], _pack(hs[n] + (t,), self.bits))
            if i >= 0:
                v = acc + float(self.v[n][i])
                break
            acc += float(self.hb[n][self._find(self.hk[n], _pack(hs[n], self.bits))])
        if v is None:
            v = acc - math.log(self.vocab_size)
        if len(self.cache) < 1_000_000:
            self.cache[ck] = v
        return v

    def _logp_key(self, key: int) -> float:
        """logp_keys for one key, without the array set-up (the same table
        searches, and the same float additions in the same order)."""
        if not hasattr(self, "_hb0"):
            i = self._find(self.h_keys, 0)  # the empty history
            self._hb0 = float(self.h_vals[i]) if i >= 0 else 0.0
            self._logv = math.log(self.vocab_size)
        v = self.ikcache.get(key)
        if v is not None:
            return v
        b, N = self.bits, self.order
        ct = key & ((1 << b) - 1)
        hist = key >> b
        hkeys, pkeys = self.h_keys, self.p_keys
        # x[n]: the backoff weight of the length-n history, for n <= m (the
        # longest history the model has seen); m counts the seen lengths from 1.
        x = [self._hb0]
        hs = [0]
        for n in range(1, N):
            h = hist & ((1 << (b * n)) - 1)
            q = np.uint64(h | (n << TAG_SHIFT))
            j = int(hkeys.searchsorted(q))
            if j >= len(hkeys) or hkeys[j] != q:
                break
            x.append(float(self.h_vals[j]))
            hs.append(h)
        m = len(x) - 1
        acc = 0.0
        for n in range(m, -1, -1):
            q = np.uint64((hs[n] << b) | ct | (n << TAG_SHIFT))
            j = int(pkeys.searchsorted(q))
            if j < len(pkeys) and pkeys[j] == q:
                v = acc + float(self.p_vals[j])
                break
            acc += x[n]
        else:
            v = acc - self._logv
        if len(self.ikcache) < 1_000_000:
            self.ikcache[key] = v
        return v

    def logp_keys(self, keys: list[int]) -> list[float]:
        """logp for many (history, token) pairs, each given as one key: the
        last order - 1 history tokens and then the token, packed (``_pack``).
        Shorter histories are the key's low bits, so every history length
        is one vectorized search over all the pairs."""
        get = self.ikcache.get
        out = [get(k) for k in keys]
        miss = [i for i, v in enumerate(out) if v is None]
        if not miss:
            return out
        if len(miss) <= SCALAR_KEYS:
            for i in miss:
                out[i] = self._logp_key(keys[i])
            return out
        N, P = self.order, len(miss)
        full = np.array([keys[i] for i in miss], np.uint64)[:, None]
        b = np.uint64(self.bits)
        ct = full & np.uint64((1 << self.bits) - 1)
        hq = (full >> b) & self._masks
        pq = (hq << b) | ct | self._tags
        hq = hq | self._tags
        found = []
        for table, vals, q in (
            (self.h_keys, self.h_vals, hq),
            (self.p_keys, self.p_vals, pq),
        ):
            j = np.minimum(np.searchsorted(table, q), len(table) - 1)
            hit = table[j] == q
            found.append((hit, np.where(hit, vals[j], 0.0)))
        (h_ok, hb), (p_ok, pv) = found
        h_ok[:, 0] = True
        # m: the longest history length the model has seen, per pair.  The
        # value comes from the longest seen history n <= m that saw the token,
        # plus the backoff weights of the longer seen histories (n, m]; with
        # no such n, all backoffs and a uniform floor.
        m = np.cumprod(h_ok[:, 1:], axis=1).sum(1) if N > 1 else np.zeros(P, int)
        valid = np.arange(N)[None, :] <= m[:, None]
        hitm = valid & p_ok
        has = hitm.any(1)
        chosen = N - 1 - np.argmax(hitm[:, ::-1], axis=1)
        suffix = np.zeros((P, N + 1))
        suffix[:, :N] = np.cumsum((hb * valid)[:, ::-1], axis=1)[:, ::-1]
        rows = np.arange(P)
        res = np.where(
            has,
            suffix[rows, chosen + 1] + pv[rows, chosen],
            suffix[:, 0] - math.log(self.vocab_size),
        )
        for r, i in enumerate(miss):
            out[i] = float(res[r])
            if len(self.ikcache) < 1_000_000:
                self.ikcache[keys[i]] = out[i]
        return out


def _lse(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    m = max(a, b)
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def beam_search(
    blank: np.ndarray,
    topv: np.ndarray,
    topi: np.ndarray,
    lm: NgramLM,
    alpha: float = 0.5,
    beta: float = 1.5,
    beam: int = 8,
    blank_skip: float = 0.999,
    cand_floor: float = 1e-3,
) -> tuple[list[int], list[int]]:
    """CTC prefix beam search over a line's steps.  blank: [T] blank
    log-probabilities; topv / topi: [T, k] the k best classes per step (blank
    included) and their log-probabilities; a class under ``cand_floor``
    probability at a step is not tried there.  Returns (token ids, the step
    where each token was first emitted).  With the native kernels the same
    search runs in C++ (same result: the same float64 steps and tie order)."""
    if native.lib is not None and isinstance(lm, NgramLM):
        try:
            return native.lib.beam_search(
                np.ascontiguousarray(blank, np.float32),
                np.ascontiguousarray(topv, np.float32),
                np.ascontiguousarray(topi, np.int64),
                lm.native_lm(),
                alpha,
                beta,
                beam,
                blank_skip,
                cand_floor,
            )
        except Exception as e:  # noqa: BLE001  (the search below runs instead)
            native.failed("beam_search", e)
    inf = math.inf
    exp, log = math.exp, math.log
    bits = lm.bits
    hmask = (1 << (bits * (lm.order - 1))) - 1
    # A prefix is a node of a token trie: node 0 is the empty prefix, node k
    # extends node parent[k] by token[k]; trie maps (parent, token) -> node.
    # (A tuple of tokens costs its length to hash and to extend.)
    trie: dict = {}
    parent, token = [-1], [-1]
    # Beams in score order: (node, log p ending in blank, log p ending in
    # non-blank, lm score, steps (linked: (step, earlier steps)), the prefix's
    # last order - 1 tokens packed, log p of the prefix).  The log-sums are
    # _lse, inlined.
    beams = [(0, 0.0, -inf, 0.0, None, 0, 0.0)]
    log_skip = log(blank_skip)
    log_floor = log(cand_floor)
    reach = beta + alpha * lm.max_logp
    blank, topv, topi = blank.tolist(), topv.tolist(), topi.tolist()
    for t, b0 in enumerate(blank):
        if b0 > log_skip:
            beams = [
                (p, tot + b0, -inf, s, st, hk, tot + b0)
                for p, b, nb, s, st, hk, tot in beams
            ]
            continue
        cands = [(c, v) for c, v in zip(topi[t], topv[t]) if c != 0 and v >= log_floor]
        # node -> [log p ending in blank, in non-blank, lm score, steps, history]
        nxt: dict = {}
        # Every beam's own entries first (the blank, and a repeat that collapses):
        # their scores only grow below, so with a full beam the lowest of them is
        # a floor; a new prefix that cannot reach it never enters the beam, and
        # its LM score is not looked up (the result is the same).
        for p, b, nb, s, st, hk, tot in beams:
            last = token[p]
            rep = -inf
            for c, lp in cands:
                if c == last:
                    rep = nb + lp
            nxt[p] = [tot + b0, rep, s, st, hk]
        floor = -inf
        if len(beams) >= beam:
            for e in nxt.values():
                x, y = e[0], e[1]
                if y == -inf:
                    v = x + e[2]
                elif x == -inf:
                    v = y + e[2]
                else:
                    m = x if x > y else y
                    v = m + log(exp(x - m) + exp(y - m)) + e[2]
                if v < floor or floor == -inf:
                    floor = v
        floor -= 1e-9  # float slack
        ext = []  # (parent node, class, log p of the new token, lm score, steps, history)
        for p, b, nb, s, st, hk, tot in beams:
            last = token[p]
            for c, lp in cands:
                # after a blank, the same class is a new token
                new_from = b + lp if c == last else tot + lp
                if new_from == -inf:
                    continue
                q = trie.get((p, c))
                old = nxt.get(q) if q is not None else None
                if old is not None:  # an existing beam: merges, its LM score stays
                    y = old[1]
                    if y == -inf:
                        old[1] = new_from
                    else:
                        m = y if y > new_from else new_from
                        old[1] = m + log(exp(y - m) + exp(new_from - m))
                elif new_from + s + reach >= floor:
                    ext.append((p, c, new_from, s, st, hk))
        if ext:
            lps = lm.logp_keys([(e[5] << bits) | (e[1] + 1) for e in ext])
            for (p, c, new_from, s, st, hk), lmp in zip(ext, lps):
                q = trie.get((p, c))
                if q is None:
                    q = trie[(p, c)] = len(parent)
                    parent.append(p)
                    token.append(c)
                nxt[q] = [
                    -inf,
                    new_from,
                    s + alpha * lmp + beta,
                    (t, st),
                    ((hk << bits) | (c + 1)) & hmask,
                ]
        scored = []
        for q, (x, y, s, st, hk) in nxt.items():
            if y == -inf:
                tot = x
            elif x == -inf:
                tot = y
            else:
                m = x if x > y else y
                tot = m + log(exp(x - m) + exp(y - m))
            scored.append((-(tot + s), (q, x, y, s, st, hk, tot)))
        scored.sort(key=_first)
        beams = [e for _, e in scored[:beam]]
    best = max(beams, key=_score)
    ids, steps = [], []
    q, st = best[0], best[4]
    while q > 0:
        ids.append(token[q])
        q = parent[q]
    while st is not None:
        steps.append(st[0])
        st = st[1]
    return ids[::-1], steps[::-1]


def _first(kv):
    return kv[0]


def _score(e):
    return e[6] + e[3]



# ---------------------------------------------------------------- order_post.py
def _cluster(logits: np.ndarray) -> list[list[int]]:
    """Average-linkage clustering of pairwise "same group" logits: merge the two
    groups with the highest mean logit between them while that mean is positive
    (probability above one half).  Unlike connected components, one wrong pair
    cannot join two groups that the other pairs keep apart.

    A merge changes only the merged group's row and column of the mean matrix,
    and each row keeps its best partner, so a page of n lines costs about n^2
    instead of n^3 (an 800-line page: 1.5 s -> tens of ms).  With the native
    kernels the same steps run in C++ (same groups)."""
    n = logits.shape[0]
    if n == 0:
        return []
    if native.lib is not None:
        try:
            return native.lib.cluster(np.ascontiguousarray(logits, np.float64))
        except Exception as e:  # noqa: BLE001  (the loop below runs instead)
            native.failed("cluster", e)
    S = logits.astype(np.float64).copy()
    np.fill_diagonal(S, 0.0)
    size = np.ones(n)
    alive = np.ones(n, bool)
    members = [[i] for i in range(n)]
    M = S.copy()  # mean logit between groups; -inf on the diagonal and dead groups
    np.fill_diagonal(M, -np.inf)
    best = M.argmax(1)
    best_v = M[np.arange(n), best]
    for _ in range(n - 1):
        a = int(np.argmax(best_v))
        b = int(best[a])
        if best_v[a] <= 0:
            break
        a, b = min(a, b), max(a, b)
        S[a] += S[b]
        S[:, a] += S[:, b]
        S[a, a] = 0.0
        size[a] += size[b]
        alive[b] = False
        members[a] += members[b]
        row = S[a] / (size[a] * size)
        row[~alive] = -np.inf
        row[a] = -np.inf
        M[a], M[:, a] = row, row
        M[b], M[:, b] = -np.inf, -np.inf
        best_v[b] = -np.inf
        best[a] = int(row.argmax())
        best_v[a] = row[best[a]]
        # other rows: (j, a) changed and (j, b) is gone
        stale = alive & ((best == a) | (best == b))
        stale[a] = False
        for j in np.flatnonzero(stale):
            best[j] = int(M[j].argmax())
            best_v[j] = M[j, best[j]]
        up = alive & (row > best_v)
        up[a] = False
        best[up], best_v[up] = a, row[up]
    return [sorted(members[i]) for i in range(n) if alive[i]]


# ---------------------------------------------------------------- pipeline.OrtOCR.split_line (call with the OrtOCR as self)
def split_line(
    self, box, toks: list, gap: float, at: list | None = None
) -> list[tuple[list, str, list]]:
    """Cut a line where two neighbouring characters are more than ``gap``
    line heights apart (the detector merged two cells or columns).
    Returns [(box, text, tokens)]; one item when nothing is cut."""
    h = max(1.0, float(box[3] - box[1]))
    segs: list[list] = [[]]
    prev = None
    at = sorted(at or [])
    cuts = None
    if native.lib is not None and isinstance(toks, list):
        # the same cuts, found in C++: the tokens that start a new segment
        try:
            space = self.vocab.index.get(" ")
            cuts = native.lib.split_points(toks, gap * h, at, space)
        except Exception as e:  # noqa: BLE001  (the loop below finds them)
            native.failed("split_points", e)
    if cuts is not None:
        bounds = [0, *cuts, len(toks)]
        segs = [toks[a:b] for a, b in zip(bounds, bounds[1:])]
    else:
        for tk in toks:
            x = tk[1]
            if not self._is_space(tk[0]):
                cut = prev is not None and (
                    x - prev > gap * h or any(prev < c < x for c in at)
                )
                if cut:
                    segs.append([])
                prev = x
            segs[-1].append(tk)
    if len(segs) == 1:
        return [(list(box[:4]), self._decode(toks), toks)]
    out = []
    for sg in segs:
        text = self._decode(sg).strip()
        xs = [tk[1] for tk in sg if not self._is_space(tk[0])]
        if text and xs:
            bx = [
                max(box[0], min(xs) - 0.35 * h),
                box[1],
                min(box[2], max(xs) + 0.35 * h),
                box[3],
            ]
            out.append((bx, text, sg))
    return out


# ---------------------------------------------------------------- document.py
def _smallest_box(
    ink: list, boxes: np.ndarray, area: np.ndarray, k: float
) -> np.ndarray:
    """Per character box in ``ink`` (points; l, b, r, t as the text layer gives
    them), the index of the smallest detected box (pixels, ``k`` per point)
    that holds the character's center, the first one on a tie; -1 for none.
    Same result as testing one character at a time against ``boxes``."""
    out = np.full(len(ink), -1, np.int64)
    if not len(ink) or not len(boxes):
        return out
    # One character's center is a scalar of the box values' type; numpy
    # compares it with ``boxes`` in the dtype its promotion rules give.
    cmp = np.result_type(boxes.dtype, type(ink[0][0])(1.0))
    chars = np.asarray(ink, float).reshape(-1, 4)
    cx = (chars[:, 0] + chars[:, 2]) / 2 * k
    cy = (chars[:, 1] + chars[:, 3]) / 2 * k
    step = max(1, 4_000_000 // len(boxes))  # bounds the [chars, boxes] masks
    for s in range(0, len(chars), step):
        x = cx[s : s + step, None].astype(cmp)
        y = cy[s : s + step, None].astype(cmp)
        inside = (
            (boxes[None, :, 0] <= x)
            & (x <= boxes[None, :, 2])
            & (boxes[None, :, 1] <= y)
            & (y <= boxes[None, :, 3])
        )
        a = np.where(inside, area[None, :], np.inf)
        j = a.argmin(1)
        out[s : s + step] = np.where(inside[np.arange(len(j)), j], j, -1)
    return out

def assign_runs(runs: list, boxes: np.ndarray, k: float) -> tuple[list[list], int]:
    """Tokens (char, x, content index) per detected line.

    A run is one text-layer line piece (``textlayer.TextLine``), in content
    order.  Each character goes to the smallest detected box that contains its
    center (a space follows the character before it), so a run that spans two
    table cells splits between them.  Inside a detected line, each run's part
    keeps the PDF character order, and the parts are ordered by x.  ``boxes``
    are pixels, ``k`` pixels per point.  Returns (tokens per detected line,
    characters outside every box)."""
    parts: list[dict] = [{} for _ in range(len(boxes))]  # line -> run idx -> tokens
    lost = 0
    if not len(boxes):
        return [], sum(not c.isspace() for r in runs for c, _ in r.chars)
    if native.lib is not None:
        try:
            n_lost = _assign_native(runs, boxes, k, parts)
        except Exception as e:  # noqa: BLE001  (the loop below assigns them)
            native.failed("assign_chars", e)
            n_lost = None
            for p in parts:  # start over from empty lines
                p.clear()
        if n_lost is not None:
            lost, runs = n_lost, []  # assigned
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    # Every character's box at once: its center, and the smallest detected box
    # holding it (the first such box on a tie), or -1.
    ink = [b for run in runs for c, b in run.chars if not c.isspace()]
    home = _smallest_box(ink, boxes, area, k)
    n = 0
    for pos, run in enumerate(runs):
        idx = run.seq if run.seq is not None else pos
        j = None
        for c, b in run.chars:
            if not c.isspace():
                j = int(home[n])
                cx = (b[0] + b[2]) / 2 * k
                n += 1
                if j < 0:
                    lost += 1
                    j = None
                    continue
                parts[j].setdefault(idx, []).append((c, cx, idx))
            elif j is not None:
                prev = parts[j][idx][-1]
                parts[j][idx].append((c, prev[1], idx))
    toks: list[list] = []
    for line in parts:
        tk: list = []
        rtl = right_to_left([t for part in line.values() for t in part])
        order = (
            sorted(line, key=lambda i: -max(t[1] for t in line[i]))
            if rtl
            else sorted(line, key=lambda i: min(t[1] for t in line[i]))
        )
        for idx in order:
            if tk:
                tk.append((" ", tk[-1][1], idx))  # parts of different runs
            tk += line[idx]
        toks.append(tk)
    return toks, lost


# ---------------------------------------------------------------- textlayer.py
def code_point(u: int, u2: int = 0) -> tuple[str, bool]:
    """The character of pdfium's UTF-16 code unit ``u`` (``u2``: the next unit),
    and whether it used ``u2``.  A character above U+FFFF (math italic letters,
    emoji, rare CJK) comes as two surrogates; a lone surrogate becomes U+FFFD."""
    if 0xD800 <= u <= 0xDBFF and 0xDC00 <= u2 <= 0xDFFF:
        return chr(0x10000 + ((u - 0xD800) << 10) + (u2 - 0xDC00)), True
    if 0xD800 <= u <= 0xDFFF:
        return "\ufffd", False
    return chr(u), False

def extract_runs(
    page, turn: int = 0, frame: int | None = None
) -> tuple[list[TextLine], dict]:
    """Text runs of a pypdfium2 page that read left to right once the page is
    turned upright by ``turn`` quarter turns (see ``page_turn``), in content
    order; boxes are in the frame turned by ``frame`` (default ``turn``): a
    vertical page has upright characters (turn 0) read in a turned frame (3)."""
    frame = turn if frame is None else frame
    import ctypes

    import pypdfium2
    import pypdfium2.raw as R

    tp = page.get_textpage()
    try:
        n = tp.count_chars()
        # A character is upright when its baseline, mapped through the
        # page-to-render transform, runs left to right after ``turn`` (any
        # /Rotate, any mirroring).
        # Note: pdfium's char angle turns clockwise with y up, and _quarter counts
        # the other way with y down; F L F (F flips y) applies both.  They cancel
        # when L is diagonal (/Rotate 0, 180) but not when it swaps x and y
        # (/Rotate 90, 270), where L alone turns the page 180 degrees the wrong way.
        F = np.diag([1.0, -1.0])
        L = F @ _device_affine(page)[:, :2] @ F
        # The loop below runs once per character: raw pdfium calls with reused
        # buffers, and the upright and font-map tests cached per angle and per
        # character (a page has few distinct ones).
        get_unicode, get_angle = R.FPDFText_GetUnicode, R.FPDFText_GetCharAngle
        get_box, raw_tp = R.FPDFText_GetCharBox, tp.raw
        fast = None
        if native.lib is not None:
            try:
                fast = _native_chars(tp, n, L, turn)
            except Exception as e:  # noqa: BLE001  (the loop below runs instead)
                native.failed("pdf_chars", e)
        if fast is not None:
            chars, raw, breaks, qs, n_chars, n_rot, n_bad, quarters = fast
            n = 0  # the loop below has nothing left to do
        else:
            chars, raw, breaks = [], [], []  # breaks: run ends after these positions
            qs: list = []  # each character's quarter turn relative to ``turn``
            n_chars = n_rot = n_bad = 0
            quarters = [0, 0, 0, 0]
        bl, br, bb, bt = (ctypes.c_double() for _ in range(4))
        pl, pr, pb, pt = (ctypes.byref(v) for v in (bl, br, bb, bt))
        upright: dict = {}
        bad: dict = {}
        cur_q = 0
        low = False  # this index is the second half of a surrogate pair
        for i in range(n):
            if low:
                low = False
                continue
            u = get_unicode(raw_tp, i)
            u2 = (
                get_unicode(raw_tp, i + 1) if 0xD800 <= u <= 0xDBFF and i + 1 < n else 0
            )
            c, low = code_point(u, u2)
            if c in "\r\n":
                breaks.append(len(chars))
                continue
            if c == "\x02":  # pdfium's mark for a hyphen at a line break
                c = "-"
            if not c.isspace():
                n_chars += 1
                k = bad.get(c)
                if k is None:
                    k = bad[c] = bad_char_count(c)
                n_bad += k
                a = get_angle(raw_tp, i)
                q = upright.get(a, -1)
                if q == -1:
                    q = upright[a] = _quarter(L @ np.array([math.cos(a), math.sin(a)]))
                if q is not None:
                    quarters[q] += 1
                if q != turn:
                    n_rot += 1  # not upright on the rendered page
                if q is None:  # not a quarter turn: not read
                    breaks.append(len(chars))
                    continue
                cur_q = (q - turn) % 4
            chars.append(c)
            qs.append(cur_q)
            if not get_box(raw_tp, i, pl, pr, pb, pt):  # yes, l r b t
                raise pypdfium2.PdfiumError("Failed to get charbox.")
            raw.append((bl.value, bb.value, br.value, bt.value))  # l, b, r, t
    finally:
        tp.close()
    stats = {"chars": n_chars, "rotated": n_rot, "bad": n_bad, "quarters": quarters}
    if not chars:
        return [], stats
    # Page space -> rendered frame, all characters at once.
    A = _device_affine(page)
    b = np.asarray(raw, float)
    xs = b[:, [0, 2, 0, 2]]
    ys = b[:, [1, 1, 3, 3]]
    px = A[0, 0] * xs + A[0, 1] * ys + A[0, 2]
    py = A[1, 0] * xs + A[1, 1] * ys + A[1, 2]
    boxes = np.stack([px.min(1), py.min(1), px.max(1), py.max(1)], 1)
    # Characters outside the rendered frame (beyond a crop box) are not on the
    # page: they are dropped, not read.
    W, H = page.get_size()
    cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
    visible = (cx >= 0) & (cx <= W) & (cy >= 0) & (cy <= H)
    stats["off_page"] = int((~visible).sum())
    # Steps between neighbouring upright characters of a run: down (vertical
    # writing) or right (horizontal), in the rendered frame.
    ok = np.ones(max(len(chars) - 1, 0), bool)
    ok[[b - 1 for b in breaks if 0 < b < len(chars)]] = False
    q = np.asarray(qs) != 0
    sp = np.array([c.isspace() for c in chars], bool)
    ok &= ~(q[:-1] | q[1:] | sp[:-1] | sp[1:])
    h = np.maximum(boxes[:-1, 3] - boxes[:-1, 1], 1e-3)
    dx, dy = np.diff(cx), np.diff(cy)
    ok &= (np.abs(dx) <= 3 * h) & (
        np.abs(dy) <= 3 * h
    )  # a jump to another run is not a step
    down = int((ok & (dy > 0.3 * h) & (np.abs(dx) < 0.3 * h)).sum())
    # Horizontal steps go right (left-to-right scripts) or left (right to left).
    right = int((ok & (np.abs(dx) > 0.3 * h) & (np.abs(dy) < 0.3 * h)).sum())
    stats["steps"] = [down, right]
    if frame:
        tx, ty = _turn_frame(px, py, W, H, frame)
        boxes = np.stack([tx.min(1), ty.min(1), tx.max(1), ty.max(1)], 1)
    runs: list[TextLine] = []
    # A run also ends where the quarter turn changes (a sideways label in an
    # upright line of characters).
    turns = [i for i in range(1, len(chars)) if qs[i] != qs[i - 1]]
    cuts = sorted(set(breaks + turns + [len(chars)]))
    start = 0
    for end in cuts:
        sel = [i for i in range(start, end) if visible[i]]
        seg = [(chars[i], tuple(boxes[i])) for i in sel]
        q = qs[start] if start < len(qs) else 0
        start = end
        ink = [bx for c, bx in seg if not c.isspace()]
        if not ink:
            continue
        box = (
            min(v[0] for v in ink),
            min(v[1] for v in ink),
            max(v[2] for v in ink),
            max(v[3] for v in ink),
        )
        text = " ".join("".join(c for c, _ in seg).split())
        if frame != turn and not q and len(ink) > 1:
            # A vertical page read turned: a horizontal run (a header, a
            # caption) runs top to bottom here, so it is a sideways line.
            c0 = [((v[0] + v[2]) / 2, (v[1] + v[3]) / 2) for v in ink]
            dx = abs(c0[-1][0] - c0[0][0])
            dy = abs(c0[-1][1] - c0[0][1])
            if dy > 2 * dx:
                q = 1
        runs.append(TextLine(box, text, seg, q, len(runs), boxes[sel]))
    return runs, stats
