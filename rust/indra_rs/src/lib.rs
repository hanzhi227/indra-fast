//! indra_ocr._rs: Indra OCR's Rust kernels.  The n-gram language model here;
//! reading order, line splitting and the PDF text layer in kernels.rs.
//!
//! * `load_tables`: lm.NgramLM's table set-up (read the .npz, merge the
//!   per-order tables under their length tags, sort, float64 values) done in
//!   Rust, with an on-disk cache of the finished tables so later starts read
//!   one flat file instead of inflating and re-sorting the archive.
//! * `NgramLM.logp_keys` and `beam_search`: a port of native/src/cpp/lm.cpp,
//!   which is itself bit for bit the Python of lm.py (the same float64
//!   operations in the same order and the same tie-breaking).

use std::collections::HashMap;
use std::fs::{self, File};
use std::hash::{Hash, Hasher};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use numpy::{IntoPyArray, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

mod kernels;

const TAG_SHIFT: u32 = 61;
const NEG_INF: f64 = f64::NEG_INFINITY;
const CACHE_MAGIC: &[u8; 8] = b"INDRALM1";

fn verr<E: std::fmt::Display>(e: E) -> PyErr {
    PyValueError::new_err(e.to_string())
}

// ---------------------------------------------------------------- .npy / .npz

enum Arr {
    U64(Vec<u64>),
    F32(Vec<f32>),
    I64(Vec<i64>),
}

/// One .npy member: little-endian u8 / f4 / i8, C order, any shape (flattened).
fn parse_npy(buf: &[u8]) -> Result<Arr, String> {
    if buf.len() < 10 || &buf[..6] != b"\x93NUMPY" {
        return Err("not an .npy member".into());
    }
    let (hlen, start) = match buf[6] {
        1 => (u16::from_le_bytes([buf[8], buf[9]]) as usize, 10),
        2 | 3 => (u32::from_le_bytes(buf[8..12].try_into().unwrap()) as usize, 12),
        v => return Err(format!("npy version {v} not supported")),
    };
    let header = std::str::from_utf8(&buf[start..start + hlen]).map_err(|e| e.to_string())?;
    if header.contains("'fortran_order': True") {
        return Err("fortran-order array".into());
    }
    let descr = header
        .split("'descr':")
        .nth(1)
        .and_then(|s| s.split('\'').nth(1))
        .ok_or("npy header without descr")?;
    let data = &buf[start + hlen..];
    fn take<T, const N: usize>(d: &[u8], f: fn([u8; N]) -> T) -> Vec<T> {
        d.chunks_exact(N).map(|c| f(c.try_into().unwrap())).collect()
    }
    Ok(match descr {
        "<u8" => Arr::U64(take(data, u64::from_le_bytes)),
        "<f4" => Arr::F32(take(data, f32::from_le_bytes)),
        "<i8" => Arr::I64(take(data, i64::from_le_bytes)),
        d => return Err(format!("dtype {d} not supported")),
    })
}

/// Every member of an .npz, inflated in parallel.
fn read_npz(path: &Path) -> Result<HashMap<String, Arr>, String> {
    let raw = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let names: Vec<String> = {
        let z = zip::ZipArchive::new(std::io::Cursor::new(&raw[..])).map_err(|e| e.to_string())?;
        z.file_names().map(|n| n.map(|n| n.to_string()).map_err(|e| e.to_string())).collect::<Result<_, _>>()?
    };
    names
        .par_iter()
        .map(|name| {
            let mut z =
                zip::ZipArchive::new(std::io::Cursor::new(&raw[..])).map_err(|e| e.to_string())?;
            let mut f = z.by_name(name).map_err(|e| e.to_string())?;
            let mut buf = Vec::with_capacity(f.size() as usize);
            f.read_to_end(&mut buf).map_err(|e| e.to_string())?;
            let key = name.strip_suffix(".npy").unwrap_or(name).to_string();
            Ok((key, parse_npy(&buf).map_err(|e| format!("{name}: {e}"))?))
        })
        .collect()
}

// ---------------------------------------------------------------- tables

struct Tables {
    order: u64,
    bits: u64,
    vocab_size: i64,
    max_logp: f64,
    p_keys: Vec<u64>,
    p_vals: Vec<f64>,
    h_keys: Vec<u64>,
    h_vals: Vec<f64>,
}

/// (concat(keys[n] | n << 61), concat(vals[n]) as float64), sorted by key.
fn merge(keys: Vec<Vec<u64>>, vals: Vec<Vec<f32>>) -> (Vec<u64>, Vec<f64>) {
    let n: usize = keys.iter().map(Vec::len).sum();
    let mut k = Vec::with_capacity(n);
    let mut v = Vec::with_capacity(n);
    for (i, (ks, vs)) in keys.into_iter().zip(vals).enumerate() {
        let tag = (i as u64) << TAG_SHIFT;
        k.extend(ks.into_iter().map(|x| x | tag));
        v.extend(vs.into_iter().map(f64::from));
    }
    // The per-length tables come sorted and the tag is the top bits, so the
    // merged table is usually sorted already; sort only when it is not.
    if !k.windows(2).all(|w| w[0] <= w[1]) {
        let mut idx: Vec<u32> = (0..n as u32).collect();
        idx.par_sort_by_key(|&i| k[i as usize]);
        k = idx.iter().map(|&i| k[i as usize]).collect();
        v = idx.iter().map(|&i| v[i as usize]).collect();
    }
    (k, v)
}

fn build(path: &Path) -> Result<Tables, String> {
    let mut z = read_npz(path)?;
    let scalar = |z: &HashMap<String, Arr>, name: &str| -> Option<i64> {
        match z.get(name) {
            Some(Arr::I64(v)) if v.len() == 1 => Some(v[0]),
            _ => None,
        }
    };
    let order = scalar(&z, "order").ok_or("lm: no order")? as u64;
    let vocab_size = scalar(&z, "vocab_size").ok_or("lm: no vocab_size")?;
    let bits = scalar(&z, "bits").unwrap_or(11) as u64;
    if order * bits > TAG_SHIFT as u64 {
        return Err(format!("order {order} x {bits} bits do not fit a key"));
    }
    let mut take = |kind: &str, n: u64| -> Result<Arr, String> {
        z.remove(&format!("{kind}{n}")).ok_or(format!("lm: no {kind}{n}"))
    };
    let (mut k, mut v, mut hk, mut hb) = (vec![], vec![], vec![], vec![]);
    for n in 0..order {
        match (take("k", n)?, take("v", n)?, take("hk", n)?, take("hb", n)?) {
            (Arr::U64(a), Arr::F32(b), Arr::U64(c), Arr::F32(d)) => {
                k.push(a);
                v.push(b);
                hk.push(c);
                hb.push(d);
            }
            _ => return Err(format!("lm: table {n} has unexpected dtypes")),
        }
    }
    // NgramLM.max_logp: the largest log-probability (or the uniform floor)
    // plus every positive backoff weight a back-off can add.
    let pmax = v.iter().flatten().fold(NEG_INF, |a, &x| a.max(x as f64));
    let top = pmax.max(-(vocab_size as f64).ln());
    let bo: f64 = hb
        .iter()
        .filter(|h| !h.is_empty())
        .map(|h| h.iter().fold(NEG_INF, |a, &x| a.max(x as f64)).max(0.0))
        .sum();
    let ((p_keys, p_vals), (h_keys, h_vals)) = rayon::join(|| merge(k, v), || merge(hk, hb));
    Ok(Tables { order, bits, vocab_size, max_logp: top + bo, p_keys, p_vals, h_keys, h_vals })
}

// ---------------------------------------------------------------- cache file
//
// magic, the source's size and mtime (ns), order, bits, vocab_size, max_logp,
// a spare word, n_p, n_h, then p_keys, p_vals, h_keys, h_vals as raw
// little-endian arrays.

fn source_stamp(path: &Path) -> Result<(u64, u64), String> {
    let m = fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let t = m.modified().map_err(|e| e.to_string())?;
    let ns = t.duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0);
    Ok((m.len(), ns))
}

fn cache_path(dir: &Path, src: &Path) -> PathBuf {
    let canon = fs::canonicalize(src).unwrap_or_else(|_| src.to_path_buf());
    let mut h = std::collections::hash_map::DefaultHasher::new();
    canon.hash(&mut h);
    let stem = src.file_stem().and_then(|s| s.to_str()).unwrap_or("lm");
    dir.join(format!("{stem}-{:016x}.lmcache", h.finish()))
}

fn u64s(b: &[u8]) -> Vec<u64> {
    b.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect()
}
fn f64s(b: &[u8]) -> Vec<f64> {
    b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()
}

fn read_cache(file: &Path, stamp: (u64, u64)) -> Option<Tables> {
    let raw = fs::read(file).ok()?;
    if raw.len() < 80 || &raw[..8] != CACHE_MAGIC {
        return None;
    }
    let hdr = u64s(&raw[8..80]);
    if (hdr[0], hdr[1]) != stamp {
        return None; // the source changed: rebuild
    }
    let (np, nh) = (hdr[7] as usize, hdr[8] as usize);
    if raw.len() != 80 + 16 * (np + nh) {
        return None;
    }
    let mut at = 80;
    let mut next = |n: usize| {
        let s = &raw[at..at + 8 * n];
        at += 8 * n;
        s
    };
    let (pk, pv, hk, hv) = (next(np), next(np), next(nh), next(nh));
    // four independent conversions: in parallel
    let ((p_keys, p_vals), (h_keys, h_vals)) = rayon::join(
        || rayon::join(|| u64s(pk), || f64s(pv)),
        || rayon::join(|| u64s(hk), || f64s(hv)),
    );
    Some(Tables {
        order: hdr[2],
        bits: hdr[3],
        vocab_size: hdr[4] as i64,
        max_logp: f64::from_bits(hdr[5]),
        p_keys,
        p_vals,
        h_keys,
        h_vals,
    })
}

fn write_cache(file: &Path, stamp: (u64, u64), t: &Tables) -> std::io::Result<()> {
    if let Some(d) = file.parent() {
        fs::create_dir_all(d)?;
    }
    let tmp = file.with_extension(format!("tmp{}", std::process::id()));
    {
        let mut f = std::io::BufWriter::new(File::create(&tmp)?);
        f.write_all(CACHE_MAGIC)?;
        let hdr = [
            stamp.0,
            stamp.1,
            t.order,
            t.bits,
            t.vocab_size as u64,
            t.max_logp.to_bits(),
            0,
            t.p_keys.len() as u64,
            t.h_keys.len() as u64,
        ];
        for x in hdr {
            f.write_all(&x.to_le_bytes())?;
        }
        for x in &t.p_keys {
            f.write_all(&x.to_le_bytes())?;
        }
        for x in &t.p_vals {
            f.write_all(&x.to_le_bytes())?;
        }
        for x in &t.h_keys {
            f.write_all(&x.to_le_bytes())?;
        }
        for x in &t.h_vals {
            f.write_all(&x.to_le_bytes())?;
        }
        f.flush()?;
    }
    fs::rename(&tmp, file) // atomic: a reader never sees half a file
}

/// lm.NgramLM's tables for an .npz: a dict of order, bits, vocab_size,
/// max_logp, p_keys, p_vals, h_keys, h_vals and ``cached`` (whether they came
/// from the cache).  cache_dir None: build every time, keep nothing.
#[pyfunction]
#[pyo3(signature = (path, cache_dir=None))]
fn load_tables<'py>(
    py: Python<'py>,
    path: PathBuf,
    cache_dir: Option<PathBuf>,
) -> PyResult<Bound<'py, PyDict>> {
    let (t, cached) = py
        .detach(|| -> Result<(Tables, bool), String> {
            let stamp = source_stamp(&path)?;
            let file = cache_dir.as_deref().map(|d| cache_path(d, &path));
            if let Some(t) = file.as_deref().and_then(|f| read_cache(f, stamp)) {
                return Ok((t, true));
            }
            let t = build(&path)?;
            if let Some(f) = file.as_deref() {
                let _ = write_cache(f, stamp, &t); // a cache that cannot be written is only slower
            }
            Ok((t, false))
        })
        .map_err(|e| {
            if e.contains("do not fit") { PyValueError::new_err(e) } else { PyIOError::new_err(e) }
        })?;
    let d = PyDict::new(py);
    d.set_item("order", t.order)?;
    d.set_item("bits", t.bits)?;
    d.set_item("vocab_size", t.vocab_size)?;
    d.set_item("max_logp", t.max_logp)?;
    d.set_item("p_keys", t.p_keys.into_pyarray(py))?;
    d.set_item("p_vals", t.p_vals.into_pyarray(py))?;
    d.set_item("h_keys", t.h_keys.into_pyarray(py))?;
    d.set_item("h_vals", t.h_vals.into_pyarray(py))?;
    d.set_item("cached", cached)?;
    Ok(d)
}

// ---------------------------------------------------------------- the model

#[inline]
fn lse(a: f64, b: f64) -> f64 {
    if a == NEG_INF {
        return b;
    }
    if b == NEG_INF {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

/// numpy searchsorted, then an equality test (lm.cpp's find).
#[inline]
fn find(keys: &[u64], vals: &[f64], key: u64) -> Option<f64> {
    if keys.is_empty() {
        return None;
    }
    let j = keys.partition_point(|&k| k < key).min(keys.len() - 1);
    (keys[j] == key).then(|| vals[j])
}

#[pyclass(module = "indra_ocr._rs")]
struct NgramLM {
    order: usize,
    #[pyo3(get)]
    bits: u32,
    vocab_size: i64,
    #[pyo3(get)]
    max_logp: f64,
    p_keys: Vec<u64>,
    p_vals: Vec<f64>,
    h_keys: Vec<u64>,
    h_vals: Vec<f64>,
    cache: HashMap<u64, f64>,
}

impl NgramLM {
    fn logp_key(&mut self, key: u64) -> f64 {
        if let Some(&v) = self.cache.get(&key) {
            return v;
        }
        let n_ = self.order;
        let b = self.bits as u64;
        let ct = key & ((1u64 << b) - 1);
        let mut hb = [0f64; 8];
        let mut pv = [0f64; 8];
        let mut h_ok = [false; 8];
        let mut p_ok = [false; 8];
        for n in 0..n_ {
            let tag = (n as u64) << TAG_SHIFT;
            let mask = (1u64 << (b * n as u64)) - 1;
            let hq = (key >> b) & mask;
            let pq = (hq << b) | ct | tag;
            if let Some(x) = find(&self.h_keys, &self.h_vals, hq | tag) {
                h_ok[n] = true;
                hb[n] = x;
            }
            if let Some(x) = find(&self.p_keys, &self.p_vals, pq) {
                p_ok[n] = true;
                pv[n] = x;
            }
        }
        h_ok[0] = true;
        // m: the longest history length the model has seen
        let mut m = 0;
        for n in 1..n_ {
            if !h_ok[n] {
                break;
            }
            m = n;
        }
        let chosen = (0..=m).rev().find(|&n| p_ok[n]);
        // suffix[n]: backoffs of the seen histories n..N-1, summed from the end
        let mut suffix = [0f64; 9];
        let mut acc = 0.0;
        for n in (0..n_).rev() {
            let term = hb[n] * if n <= m { 1.0 } else { 0.0 };
            acc = if n == n_ - 1 { term } else { acc + term };
            suffix[n] = acc;
        }
        let res = match chosen {
            Some(c) => suffix[c + 1] + pv[c],
            None => suffix[0] - (self.vocab_size as f64).ln(),
        };
        if self.cache.len() < 1_000_000 {
            self.cache.insert(key, res);
        }
        res
    }
}

#[pymethods]
impl NgramLM {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        order: usize,
        bits: u32,
        vocab_size: i64,
        p_keys: PyReadonlyArray1<u64>,
        p_vals: PyReadonlyArray1<f64>,
        h_keys: PyReadonlyArray1<u64>,
        h_vals: PyReadonlyArray1<f64>,
        max_logp: f64,
    ) -> PyResult<Self> {
        let (pk, pv) = (p_keys.as_slice()?, p_vals.as_slice()?);
        let (hk, hv) = (h_keys.as_slice()?, h_vals.as_slice()?);
        if pk.len() != pv.len() || hk.len() != hv.len() {
            return Err(verr("NgramLM: keys and values differ in length"));
        }
        if order == 0 || order > 8 || order as u64 * bits as u64 > TAG_SHIFT as u64 {
            return Err(verr("NgramLM: order must be 1..8 and order x bits fit 61 bits"));
        }
        if vocab_size < 1 {
            return Err(verr("NgramLM: vocab_size must be positive"));
        }
        if !pk.windows(2).all(|w| w[0] <= w[1]) || !hk.windows(2).all(|w| w[0] <= w[1]) {
            return Err(verr("NgramLM: keys must be sorted"));
        }
        Ok(Self {
            order,
            bits,
            vocab_size,
            max_logp,
            p_keys: pk.to_vec(),
            p_vals: pv.to_vec(),
            h_keys: hk.to_vec(),
            h_vals: hv.to_vec(),
            cache: HashMap::new(),
        })
    }

    fn logp_keys(&mut self, keys: Vec<u64>) -> Vec<f64> {
        keys.into_iter().map(|k| self.logp_key(k)).collect()
    }
}

// ---------------------------------------------------------------- beam search

#[derive(Clone, Copy)]
struct Entry {
    prefix: usize,
    b: f64,
    nb: f64,
    s: f64,
    steps: usize,
    hk: u64,
}

/// A dict keyed by prefix that keeps insertion order.
#[derive(Default)]
struct Beams {
    items: Vec<Entry>,
    pos: HashMap<usize, usize>,
}

impl Beams {
    fn clear(&mut self) {
        self.items.clear();
        self.pos.clear();
    }
    fn add(&mut self, prefix: usize, b: f64, nb: f64, s: f64, steps: usize, hk: u64) {
        match self.pos.get(&prefix) {
            None => {
                self.pos.insert(prefix, self.items.len());
                self.items.push(Entry { prefix, b, nb, s, steps, hk });
            }
            Some(&i) => {
                let e = &mut self.items[i];
                e.b = lse(e.b, b);
                e.nb = lse(e.nb, nb);
            }
        }
    }
}

/// lm.beam_search: (token ids, the step where each token was first emitted).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn beam_search(
    blank: PyReadonlyArray1<f64>,
    topv: PyReadonlyArray2<f64>,
    topi: PyReadonlyArray2<i64>,
    mut lm: PyRefMut<'_, NgramLM>,
    alpha: f64,
    beta: f64,
    beam: usize,
    blank_skip: f64,
    cand_floor: f64,
) -> PyResult<(Vec<i64>, Vec<i64>)> {
    let blank = blank.as_slice()?;
    let (tv, ti) = (topv.as_array(), topi.as_array());
    let t_len = blank.len();
    if tv.dim() != ti.dim() || tv.dim().0 != t_len {
        return Err(verr("beam_search: blank, topv and topi differ in shape"));
    }
    if beam < 1 || !(blank_skip > 0.0 && cand_floor > 0.0) {
        return Err(verr("beam_search: beam >= 1, blank_skip and cand_floor > 0"));
    }
    let lim = (1i64 << lm.bits) - 1;
    if ti.iter().any(|&c| c < 0 || c >= lim) {
        return Err(verr("beam_search: a class id outside the LM's token range"));
    }
    let k_len = tv.dim().1;
    let bits = lm.bits as u64;
    let hmask = (1u64 << (bits * (lm.order as u64 - 1))) - 1;
    let reach = beta + alpha * lm.max_logp;
    // token trie: node 0 is the empty prefix
    let mut parent: Vec<usize> = vec![usize::MAX];
    let mut token: Vec<i64> = vec![-1];
    let mut child: HashMap<(usize, i64), usize> = HashMap::new();
    // step-list nodes: previous node, step
    let mut step_prev: Vec<usize> = vec![usize::MAX];
    let mut step_t: Vec<i64> = vec![-1];
    let mut beams = vec![Entry { prefix: 0, b: 0.0, nb: NEG_INF, s: 0.0, steps: 0, hk: 0 }];
    let mut nxt = Beams::default();
    let log_skip = blank_skip.ln();
    let log_floor = cand_floor.ln();
    let mut cands: Vec<(i64, f64)> = Vec::with_capacity(k_len);
    let mut ext: Vec<(usize, i64, f64, f64, usize, u64)> = Vec::new();
    let mut order: Vec<(f64, usize)> = Vec::new();
    for t in 0..t_len {
        let b0 = blank[t];
        if b0 > log_skip {
            for e in beams.iter_mut() {
                e.b = lse(e.b, e.nb) + b0;
                e.nb = NEG_INF;
            }
            continue;
        }
        nxt.clear();
        cands.clear();
        for k in 0..k_len {
            let (c, v) = (ti[[t, k]], tv[[t, k]]);
            if c != 0 && v >= log_floor {
                cands.push((c, v));
            }
        }
        // every beam's own entries first (the blank, and a repeat that collapses)
        for e in &beams {
            nxt.add(e.prefix, lse(e.b, e.nb) + b0, NEG_INF, e.s, e.steps, e.hk);
            let last = if e.prefix != 0 { token[e.prefix] } else { -1 };
            for &(c, lp) in &cands {
                if c == last {
                    nxt.add(e.prefix, NEG_INF, e.nb + lp, e.s, e.steps, e.hk);
                }
            }
        }
        let mut floor = NEG_INF;
        if beams.len() >= beam {
            floor = f64::INFINITY;
            for e in &nxt.items {
                floor = floor.min(lse(e.b, e.nb) + e.s);
            }
        }
        ext.clear();
        for e in &beams {
            let tot = lse(e.b, e.nb);
            let last = if e.prefix != 0 { token[e.prefix] } else { -1 };
            for &(c, lp) in &cands {
                // after a blank, the same class is a new token
                let new_from = if c == last { e.b + lp } else { tot + lp };
                if new_from == NEG_INF {
                    continue;
                }
                let q = child.get(&(e.prefix, c)).copied();
                if let Some(q) = q.filter(|q| nxt.pos.contains_key(q)) {
                    // an existing beam: merges, its LM score stays
                    nxt.add(q, NEG_INF, new_from, e.s, e.steps, e.hk);
                } else if new_from + e.s + reach >= floor - 1e-9 {
                    ext.push((e.prefix, c, new_from, e.s, e.steps, e.hk));
                }
            }
        }
        for &(p, c, new_from, s, steps, hk) in &ext {
            let key = (hk << bits) | (c + 1) as u64;
            let lmp = lm.logp_key(key);
            step_prev.push(steps);
            step_t.push(t as i64);
            let q = *child.entry((p, c)).or_insert_with(|| {
                parent.push(p);
                token.push(c);
                parent.len() - 1
            });
            nxt.add(q, NEG_INF, new_from, s + alpha * lmp + beta, step_prev.len() - 1, key & hmask);
        }
        // the best ``beam`` prefixes by score (stable: equal scores keep their order)
        order.clear();
        order.extend(nxt.items.iter().enumerate().map(|(i, e)| (-(lse(e.b, e.nb) + e.s), i)));
        order.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        beams.clear();
        beams.extend(order.iter().take(beam).map(|&(_, i)| nxt.items[i]));
    }
    // the best beam (the first on ties, as max() keeps)
    let mut best: Option<(Entry, f64)> = None;
    for e in &beams {
        let v = lse(e.b, e.nb) + e.s;
        if best.is_none_or(|(_, bv)| v > bv) {
            best = Some((*e, v));
        }
    }
    let (best, _) = best.ok_or_else(|| verr("beam_search: no beam left"))?;
    let mut ids = vec![];
    let mut p = best.prefix;
    while p > 0 {
        ids.push(token[p]);
        p = parent[p];
    }
    let mut steps = vec![];
    let mut sn = best.steps;
    while sn > 0 {
        steps.push(step_t[sn]);
        sn = step_prev[sn];
    }
    ids.reverse();
    steps.reverse();
    Ok((ids, steps))
}

#[pymodule]
fn _rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("API", 1)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(load_tables, m)?)?;
    m.add_function(wrap_pyfunction!(beam_search, m)?)?;
    m.add_class::<NgramLM>()?;
    m.add_function(wrap_pyfunction!(kernels::is_space, m)?)?;
    m.add_function(wrap_pyfunction!(kernels::cluster, m)?)?;
    m.add_function(wrap_pyfunction!(kernels::split_points, m)?)?;
    m.add_function(wrap_pyfunction!(kernels::pdf_char_data, m)?)?;
    m.add_function(wrap_pyfunction!(kernels::pdf_char_loop, m)?)?;
    m.add_function(wrap_pyfunction!(kernels::assign_chars, m)?)?;
    Ok(())
}
