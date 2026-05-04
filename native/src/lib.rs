//! Rust extension for monkeys-typewriter.
//!
//! Exposes one function, `scan_batches`, which:
//!   - generates `n_batches * batch_size` random bytes per thread
//!   - translates each byte through a 256-byte alphabet table
//!   - tokenises (whitespace split) with optional carry across batches
//!   - looks each token up in a `HashSet<Vec<u8>>` dictionary
//!   - returns aggregate counts plus a small recent-words sample
//!
//! GIL is released for the entire compute section. Rayon thread pool
//! is sized by the caller.

use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

const SPACE: u8 = b' ';

/// Generate, translate, and scan `n_batches` batches per thread.
///
/// Returns a dict with:
///   chars       : total chars generated
///   batches     : total batches done
///   tokens      : total whitespace tokens seen
///   valid       : total dictionary hits
///   longest_len : longest-valid-word byte length
///   recent      : up to `recent_cap` recent valid words (utf-8 strings)
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn scan_batches(
    py: Python<'_>,
    seed: u64,
    batch_size: usize,
    batches_per_thread: usize,
    threads: usize,
    table: Vec<u8>,
    dict_words: Vec<Vec<u8>>,
    min_len: usize,
    max_len: usize,
    boundary_carry: bool,
    recent_cap: usize,
) -> PyResult<PyObject> {
    if table.len() != 256 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "table must be exactly 256 bytes",
        ));
    }
    let mut table_arr = [0u8; 256];
    table_arr.copy_from_slice(&table);

    let dict_set: HashSet<Vec<u8>> = dict_words.into_iter().collect();

    let chars = AtomicU64::new(0);
    let batches_done = AtomicU64::new(0);
    let tokens = AtomicU64::new(0);
    let valid_count = AtomicU64::new(0);
    let longest_len = AtomicU64::new(0);
    let recent: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::with_capacity(recent_cap));

    py.allow_threads(|| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads.max(1))
            .build()
            .expect("rayon pool");

        pool.install(|| {
            (0..threads.max(1)).into_par_iter().for_each(|tid| {
                let mut rng = fastrand::Rng::with_seed(
                    seed.wrapping_add(0x9E37_79B9_7F4A_7C15u64.wrapping_mul((tid as u64) + 1))
                );
                let mut buf: Vec<u8> = vec![0u8; batch_size];
                let mut tail: Vec<u8> = Vec::new();

                let mut local_chars: u64 = 0;
                let mut local_tokens: u64 = 0;
                let mut local_valid: u64 = 0;
                let mut local_longest: usize = 0;
                let mut local_recent: Vec<Vec<u8>> = Vec::new();

                for _ in 0..batches_per_thread {
                    // Fill with random bytes via fastrand. fastrand has
                    // no batch fill; the inner loop is hot but fastrand's
                    // u64 PRNG is C-fast, and we hit each byte position
                    // only once per batch.
                    let chunks = batch_size / 8;
                    for c in 0..chunks {
                        let r = rng.u64(..);
                        let off = c * 8;
                        buf[off]     = (r        ) as u8;
                        buf[off + 1] = (r >> 8   ) as u8;
                        buf[off + 2] = (r >> 16  ) as u8;
                        buf[off + 3] = (r >> 24  ) as u8;
                        buf[off + 4] = (r >> 32  ) as u8;
                        buf[off + 5] = (r >> 40  ) as u8;
                        buf[off + 6] = (r >> 48  ) as u8;
                        buf[off + 7] = (r >> 56  ) as u8;
                    }
                    let tail_start = chunks * 8;
                    if tail_start < batch_size {
                        let r = rng.u64(..);
                        for (k, dst) in buf[tail_start..].iter_mut().enumerate() {
                            *dst = (r >> (8 * k)) as u8;
                        }
                    }
                    // Translate in place.
                    for b in buf.iter_mut() {
                        *b = table_arr[*b as usize];
                    }

                    local_chars += batch_size as u64;

                    // Tokenise. With carry, prefix the previous tail; the
                    // resulting partial trailing token is held as the new
                    // tail for the next batch.
                    let scan_buf: &[u8] = if boundary_carry && !tail.is_empty() {
                        // Allocate a combined buffer once; small.
                        // (tail is at most max_len bytes.)
                        let mut combined = Vec::with_capacity(tail.len() + buf.len());
                        combined.extend_from_slice(&tail);
                        combined.extend_from_slice(&buf);
                        // Use a static-lifetime trick: leak through a Box
                        // would be messy; instead inline scan here.
                        scan_local(
                            &combined,
                            &mut tail,
                            boundary_carry,
                            &dict_set,
                            min_len,
                            max_len,
                            &mut local_tokens,
                            &mut local_valid,
                            &mut local_longest,
                            &mut local_recent,
                            recent_cap,
                        );
                        // Skip the &buf[..] path below.
                        buf.fill(0); // not strictly needed
                        continue;
                    } else {
                        &buf[..]
                    };
                    scan_local(
                        scan_buf,
                        &mut tail,
                        boundary_carry,
                        &dict_set,
                        min_len,
                        max_len,
                        &mut local_tokens,
                        &mut local_valid,
                        &mut local_longest,
                        &mut local_recent,
                        recent_cap,
                    );
                }

                chars.fetch_add(local_chars, Ordering::Relaxed);
                batches_done.fetch_add(batches_per_thread as u64, Ordering::Relaxed);
                tokens.fetch_add(local_tokens, Ordering::Relaxed);
                valid_count.fetch_add(local_valid, Ordering::Relaxed);

                let target = local_longest as u64;
                let mut cur = longest_len.load(Ordering::Relaxed);
                while target > cur {
                    match longest_len.compare_exchange(
                        cur, target, Ordering::Relaxed, Ordering::Relaxed,
                    ) {
                        Ok(_) => break,
                        Err(actual) => cur = actual,
                    }
                }

                let mut g = recent.lock().unwrap();
                let space_left = recent_cap.saturating_sub(g.len());
                let take = space_left.min(local_recent.len());
                for s in local_recent.into_iter().take(take) {
                    g.push(s);
                }
            });
        });
    });

    let recent_strings: Vec<String> = recent
        .into_inner()
        .unwrap()
        .into_iter()
        .filter_map(|b| String::from_utf8(b).ok())
        .collect();

    let d = PyDict::new_bound(py);
    d.set_item("chars", chars.load(Ordering::Relaxed))?;
    d.set_item("batches", batches_done.load(Ordering::Relaxed))?;
    d.set_item("tokens", tokens.load(Ordering::Relaxed))?;
    d.set_item("valid", valid_count.load(Ordering::Relaxed))?;
    d.set_item("longest_len", longest_len.load(Ordering::Relaxed))?;
    d.set_item("recent", recent_strings)?;
    Ok(d.into())
}

#[allow(clippy::too_many_arguments)]
fn scan_local(
    buf: &[u8],
    tail_out: &mut Vec<u8>,
    carry: bool,
    dict: &HashSet<Vec<u8>>,
    min_len: usize,
    max_len: usize,
    tokens: &mut u64,
    valid: &mut u64,
    longest: &mut usize,
    recent: &mut Vec<Vec<u8>>,
    recent_cap: usize,
) {
    let n = buf.len();
    if n == 0 {
        return;
    }

    // Compute scan end + carry tail.
    let scan_end = if carry {
        if buf[n - 1] != SPACE {
            // Trailing token is partial; stash it.
            match buf[..n].iter().rposition(|&b| b == SPACE) {
                Some(last_space) => {
                    tail_out.clear();
                    tail_out.extend_from_slice(&buf[last_space + 1..n]);
                    last_space
                }
                None => {
                    tail_out.clear();
                    tail_out.extend_from_slice(&buf[..n]);
                    return;
                }
            }
        } else {
            tail_out.clear();
            n
        }
    } else {
        n
    };

    let mut i = 0usize;
    while i < scan_end {
        if buf[i] == SPACE {
            i += 1;
            continue;
        }
        // Find next space (or scan_end).
        let mut j = i;
        while j < scan_end && buf[j] != SPACE {
            j += 1;
        }
        *tokens += 1;
        let tlen = j - i;
        if tlen >= min_len && tlen <= max_len {
            let tok = &buf[i..j];
            if dict.contains(tok) {
                *valid += 1;
                if tlen > *longest {
                    *longest = tlen;
                }
                if recent.len() < recent_cap.min(64) {
                    recent.push(tok.to_vec());
                }
            }
        }
        i = j + 1;
    }
}

#[pymodule]
fn monkeys_native(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(scan_batches, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
