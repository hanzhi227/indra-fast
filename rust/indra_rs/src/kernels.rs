//! The per-element loops of reading order, line splitting and the PDF text
//! layer (ported from the former C++ kernels, which matched the Python code
//! step for step: the same float64 operations, the same tie-breaking).

use std::os::raw::{c_int, c_uint, c_void};

use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray2, PyReadonlyArrayDyn};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyList, PyString};

fn verr(msg: &str) -> PyErr {
    PyValueError::new_err(msg.to_string())
}

/// Python's str.isspace of one code point: bidi class WS, B or S, or category Zs.
#[inline]
pub fn space(c: u32) -> bool {
    if c <= 0x20 {
        return (0x09..=0x0D).contains(&c) || c >= 0x1C;
    }
    matches!(c, 0x85 | 0xA0 | 0x1680 | 0x2028 | 0x2029 | 0x202F | 0x205F | 0x3000)
        || (0x2000..=0x200A).contains(&c)
}

#[pyfunction]
pub fn is_space(c: u32) -> bool {
    space(c)
}

// ------------------------------------------------------------ order_post

/// order_post._cluster: average-linkage groups of "same group" logits, each
/// group sorted, groups in index order of their first member's slot.
#[pyfunction]
pub fn cluster(py: Python<'_>, logits: PyReadonlyArray2<f64>) -> PyResult<Vec<Vec<i64>>> {
    let a = logits.as_array();
    let (n, m) = a.dim();
    if n != m {
        return Err(verr("cluster: logits must be square"));
    }
    let s0: Vec<f64> = a.iter().copied().collect(); // C order
    Ok(py.detach(|| cluster_impl(s0, n)))
}

fn cluster_impl(mut s: Vec<f64>, n: usize) -> Vec<Vec<i64>> {
    const NEG_INF: f64 = f64::NEG_INFINITY;
    if n == 0 {
        return vec![];
    }
    for i in 0..n {
        s[i * n + i] = 0.0;
    }
    let mut size = vec![1.0f64; n];
    let mut alive = vec![true; n];
    let mut members: Vec<Vec<i64>> = (0..n as i64).map(|i| vec![i]).collect();
    let mut mm = s.clone();
    for i in 0..n {
        mm[i * n + i] = NEG_INF;
    }
    // argmax keeps the first maximum
    let argmax = |r: &[f64]| {
        let mut k = 0;
        for j in 1..r.len() {
            if r[j] > r[k] {
                k = j;
            }
        }
        k
    };
    let mut best = vec![0usize; n];
    let mut best_v = vec![0f64; n];
    for i in 0..n {
        best[i] = argmax(&mm[i * n..(i + 1) * n]);
        best_v[i] = mm[i * n + best[i]];
    }
    let mut row = vec![0f64; n];
    for _ in 0..n.saturating_sub(1) {
        let a0 = argmax(&best_v);
        let b0 = best[a0];
        if best_v[a0] <= 0.0 {
            break;
        }
        let (a, b) = (a0.min(b0), a0.max(b0));
        for j in 0..n {
            s[a * n + j] += s[b * n + j];
        }
        for i in 0..n {
            s[i * n + a] += s[i * n + b];
        }
        s[a * n + a] = 0.0;
        size[a] += size[b];
        alive[b] = false;
        let mb = std::mem::take(&mut members[b]);
        members[a].extend(mb);
        for j in 0..n {
            row[j] = if alive[j] { s[a * n + j] / (size[a] * size[j]) } else { NEG_INF };
        }
        row[a] = NEG_INF;
        for j in 0..n {
            mm[a * n + j] = row[j];
            mm[j * n + a] = row[j];
        }
        for j in 0..n {
            mm[b * n + j] = NEG_INF;
            mm[j * n + b] = NEG_INF;
        }
        best_v[b] = NEG_INF;
        best[a] = argmax(&row);
        best_v[a] = row[best[a]];
        // other rows: (j, a) changed and (j, b) is gone
        for j in 0..n {
            if j == a || !alive[j] || !(best[j] == a || best[j] == b) {
                continue;
            }
            best[j] = argmax(&mm[j * n..(j + 1) * n]);
            best_v[j] = mm[j * n + best[j]];
        }
        for j in 0..n {
            if j == a || !alive[j] || !(row[j] > best_v[j]) {
                continue;
            }
            best[j] = a;
            best_v[j] = row[j];
        }
    }
    let mut out = vec![];
    for i in 0..n {
        if alive[i] {
            members[i].sort_unstable();
            out.push(std::mem::take(&mut members[i]));
        }
    }
    out
}

// ------------------------------------------------------------ split_line

/// pipeline.OrtOCR.split_line: indices of the tokens that start a new
/// segment.  toks: (str or vocab id, x, ...); a space is " " or ``space_id``
/// and never cuts; a cut is a gap over ``limit`` or a cut position in ``at``
/// strictly between two neighbouring characters.
#[pyfunction]
#[pyo3(signature = (toks, limit, at, space_id=None))]
pub fn split_points(
    toks: &Bound<'_, PyList>,
    limit: f64,
    at: Vec<f64>,
    space_id: Option<i64>,
) -> PyResult<Vec<usize>> {
    let mut cuts = vec![];
    let mut prev: Option<f64> = None;
    for (k, tk) in toks.iter().enumerate() {
        let tok = tk.get_item(0)?;
        let sp = if let Ok(s) = tok.cast::<PyString>() {
            s.to_str()? == " "
        } else if let Some(sid) = space_id {
            tok.extract::<i64>().map(|v| v == sid).unwrap_or(false)
        } else {
            false
        };
        if sp {
            continue;
        }
        let x: f64 = tk.get_item(1)?.extract()?;
        if let Some(p) = prev {
            if x - p > limit || at.iter().any(|&c| p < c && c < x) {
                cuts.push(k);
            }
        }
        prev = Some(x);
    }
    Ok(cuts)
}

// ------------------------------------------------------------ text layer

type GetUnicode = unsafe extern "C" fn(*mut c_void, c_int) -> c_uint;
type GetAngle = unsafe extern "C" fn(*mut c_void, c_int) -> f32;
type GetBox = unsafe extern "C" fn(*mut c_void, c_int, *mut f64, *mut f64, *mut f64, *mut f64) -> c_int;

/// Per character of a pdfium text page: code unit, angle, box (l, b, r, t) and
/// whether pdfium gave the box.  The arguments are the addresses of the text
/// page and of FPDFText_GetUnicode / GetCharAngle / GetCharBox (pypdfium2's
/// own bindings), so pdfium is the one pypdfium2 loaded.  pdfium is not
/// thread-safe: the GIL stays held, as for pypdfium2's calls.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn pdf_char_data<'py>(
    py: Python<'py>,
    textpage: usize,
    n: i64,
    get_unicode: usize,
    get_angle: usize,
    get_box: usize,
) -> PyResult<(
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<u8>>,
)> {
    if textpage == 0 || get_unicode == 0 || get_angle == 0 || get_box == 0 {
        return Err(verr("pdf_char_data: a null text page or pdfium function"));
    }
    if n < 0 || n > c_int::MAX as i64 {
        return Err(verr("pdf_char_data: a character count out of range"));
    }
    let n = n as usize;
    // SAFETY: the caller passes pypdfium2's own function addresses and a live
    // text page with at least n characters (FPDFText_CountChars).
    let (uni, ang, bx): (GetUnicode, GetAngle, GetBox) = unsafe {
        (
            std::mem::transmute::<usize, GetUnicode>(get_unicode),
            std::mem::transmute::<usize, GetAngle>(get_angle),
            std::mem::transmute::<usize, GetBox>(get_box),
        )
    };
    let tp = textpage as *mut c_void;
    let mut codes = Vec::with_capacity(n);
    let mut angles = Vec::with_capacity(n);
    let mut boxes = Vec::with_capacity(4 * n);
    let mut ok = Vec::with_capacity(n);
    for i in 0..n as c_int {
        let (mut l, mut r, mut b, mut t) = (0f64, 0f64, 0f64, 0f64);
        unsafe {
            codes.push(uni(tp, i));
            angles.push(ang(tp, i));
            ok.push(u8::from(bx(tp, i, &mut l, &mut r, &mut b, &mut t) != 0));
        }
        boxes.extend_from_slice(&[l, b, r, t]); // as extract_runs keeps them
    }
    let boxes = numpy::ndarray::Array2::from_shape_vec((n, 4), boxes).expect("n x 4");
    Ok((codes.into_pyarray(py), angles.into_pyarray(py), boxes.into_pyarray(py), ok.into_pyarray(py)))
}

/// The character loop of textlayer.extract_runs: (kept characters, their
/// quarter turns, their pdfium indices, run breaks, non-space characters,
/// character count, turned count, characters per quarter turn, error).
/// error: 1 a code point above U+10FFFF, 2 pdfium gave no box.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn pdf_char_loop<'py>(
    py: Python<'py>,
    codes: PyReadonlyArrayDyn<u32>,
    q_of: PyReadonlyArrayDyn<i8>,
    box_ok: PyReadonlyArrayDyn<u8>,
    turn: i32,
) -> PyResult<(
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<i8>>,
    Bound<'py, PyArray1<i32>>,
    Vec<i32>,
    Bound<'py, PyArray1<u32>>,
    i64,
    i64,
    Vec<i64>,
    i32,
)> {
    let (codes, q_of, box_ok) = (codes.as_slice()?, q_of.as_slice()?, box_ok.as_slice()?);
    let n = codes.len();
    if q_of.len() != n || box_ok.len() != n {
        return Err(verr("pdf_char_loop: codes, q_of and box_ok differ in length"));
    }
    if q_of.iter().any(|&q| !(-1..=3).contains(&q)) {
        return Err(verr("pdf_char_loop: a quarter turn outside -1..3"));
    }
    let (mut chars, mut qs, mut src, mut breaks, mut counted) = (vec![], vec![], vec![], vec![], vec![]);
    let (mut n_chars, mut n_rot, mut quarters, mut error) = (0i64, 0i64, [0i64; 4], 0i32);
    let mut cur_q: i8 = 0;
    let mut low = false; // this index is the second half of a surrogate pair
    for i in 0..n {
        if low {
            low = false;
            continue;
        }
        // textlayer.code_point
        let u = codes[i];
        let hi = (0xD800..=0xDBFF).contains(&u);
        let u2 = if hi && i + 1 < n { codes[i + 1] } else { 0 };
        let mut c = if hi && (0xDC00..=0xDFFF).contains(&u2) {
            low = true;
            0x10000 + ((u - 0xD800) << 10) + (u2 - 0xDC00)
        } else if (0xD800..=0xDFFF).contains(&u) {
            0xFFFD
        } else {
            u
        };
        if c > 0x10FFFF {
            error = 1; // chr() raises
            break;
        }
        if c == '\r' as u32 || c == '\n' as u32 {
            breaks.push(chars.len() as i32);
            continue;
        }
        if c == 0x02 {
            c = '-' as u32; // pdfium's mark for a hyphen at a line break
        }
        if !space(c) {
            n_chars += 1;
            counted.push(c);
            let q = q_of[i] as i32;
            if q >= 0 {
                quarters[q as usize] += 1;
            }
            if q != turn {
                n_rot += 1;
            }
            if q < 0 {
                breaks.push(chars.len() as i32);
                continue;
            }
            cur_q = (q - turn).rem_euclid(4) as i8;
        }
        chars.push(c);
        qs.push(cur_q);
        if box_ok[i] == 0 {
            error = 2;
            break;
        }
        src.push(i as i32);
    }
    Ok((
        chars.into_pyarray(py),
        qs.into_pyarray(py),
        src.into_pyarray(py),
        breaks,
        counted.into_pyarray(py),
        n_chars,
        n_rot,
        quarters.to_vec(),
        error,
    ))
}

#[inline]
fn row_of(y: f64, y_lo: f64, bin: f64, n_bins: usize) -> usize {
    let r = ((y - y_lo) / bin).floor();
    r.max(0.0).min(n_bins as f64 - 1.0) as usize
}

/// document.assign_runs: each character's detected line (-1: none) and x, and
/// the count of non-space characters outside every box.  A character goes to
/// the smallest box (float32 areas, the first on ties) holding its centre; a
/// space follows the character before it in its run.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn assign_chars<'py>(
    py: Python<'py>,
    codes: PyReadonlyArrayDyn<u32>,
    cboxes: PyReadonlyArrayDyn<f64>,
    run_start: PyReadonlyArrayDyn<i64>,
    boxes: PyReadonlyArrayDyn<f32>,
    k: f64,
) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<f64>>, i64)> {
    let (codes, cb, rs, bx) =
        (codes.as_slice()?, cboxes.as_slice()?, run_start.as_slice()?, boxes.as_slice()?);
    let n_chars = codes.len();
    if cb.len() != 4 * n_chars {
        return Err(verr("assign_chars: cboxes must be [len(codes), 4]"));
    }
    if bx.len() % 4 != 0 {
        return Err(verr("assign_chars: boxes must be [N, 4]"));
    }
    if rs.is_empty() || rs[0] != 0 || rs[rs.len() - 1] != n_chars as i64 {
        return Err(verr("assign_chars: run_start must go from 0 to len(codes)"));
    }
    if rs.windows(2).any(|w| w[1] < w[0]) {
        return Err(verr("assign_chars: run_start must not decrease"));
    }
    if !k.is_finite() {
        return Err(verr("assign_chars: k must be finite"));
    }
    let (line_of, x_of, lost) = py.detach(|| assign_impl(codes, cb, rs, bx, k));
    Ok((line_of.into_pyarray(py), x_of.into_pyarray(py), lost))
}

fn assign_impl(codes: &[u32], cb: &[f64], rs: &[i64], bx: &[f32], k: f64) -> (Vec<i32>, Vec<f64>, i64) {
    let n_boxes = bx.len() / 4;
    let mut area = vec![0f32; n_boxes];
    let (mut y_lo, mut y_hi, mut h_sum, mut n_valid) = (f64::INFINITY, f64::NEG_INFINITY, 0f64, 0usize);
    for j in 0..n_boxes {
        let b = &bx[4 * j..4 * j + 4];
        area[j] = (b[2] - b[0]) * (b[3] - b[1]);
        if b[3] >= b[1] {
            y_lo = y_lo.min(b[1] as f64);
            y_hi = y_hi.max(b[3] as f64);
            h_sum += b[3] as f64 - b[1] as f64;
            n_valid += 1;
        }
    }
    let (mut n_bins, mut bin) = (0usize, 1.0f64);
    let mut rows: Vec<Vec<usize>> = vec![];
    if n_valid > 0 {
        bin = (h_sum / n_valid as f64).max(1.0);
        n_bins = ((y_hi - y_lo) / bin).min(1e6) as usize + 1;
        rows = vec![vec![]; n_bins];
        for j in 0..n_boxes {
            let b = &bx[4 * j..4 * j + 4];
            if !(b[3] >= b[1]) {
                continue; // holds no centre
            }
            let (r0, r1) = (row_of(b[1] as f64, y_lo, bin, n_bins), row_of(b[3] as f64, y_lo, bin, n_bins));
            for r in &mut rows[r0..=r1] {
                r.push(j);
            }
        }
    }
    let n_chars = codes.len();
    let mut line_of = vec![-1i32; n_chars];
    let mut x_of = vec![0f64; n_chars];
    let mut lost = 0i64;
    for w in rs.windows(2) {
        let mut j: i32 = -1; // the line of the run's last character
        let mut x_prev = 0f64;
        for i in w[0] as usize..w[1] as usize {
            if !space(codes[i]) {
                let b = &cb[4 * i..4 * i + 4];
                let (cx, cy) = ((b[0] + b[2]) / 2.0 * k, (b[1] + b[3]) / 2.0 * k);
                let mut best: i64 = -1;
                if n_bins > 0 && cy >= y_lo && cy <= y_hi {
                    for &c in &rows[row_of(cy, y_lo, bin, n_bins)] {
                        let q = &bx[4 * c..4 * c + 4];
                        if (q[0] as f64) <= cx
                            && cx <= q[2] as f64
                            && (q[1] as f64) <= cy
                            && cy <= q[3] as f64
                            && (best < 0 || area[c] < area[best as usize])
                        {
                            best = c as i64;
                        }
                    }
                }
                if best < 0 {
                    lost += 1;
                    j = -1;
                    line_of[i] = -1;
                    continue;
                }
                j = best as i32;
                x_prev = cx;
                line_of[i] = j;
                x_of[i] = cx;
            } else if j >= 0 {
                line_of[i] = j;
                x_of[i] = x_prev;
            } else {
                line_of[i] = -1;
            }
        }
    }
    (line_of, x_of, lost)
}
