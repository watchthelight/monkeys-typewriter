//! Rust extension for monkeys-typewriter.
//!
//! Two surfaces:
//!
//! - ``scan_batches`` (legacy stateless function). Kept for the
//!   benchmark/comparison tests; the dictionary, rayon thread pool,
//!   and per-thread buffers are rebuilt each call.
//!
//! - ``NativeScanner`` (Phase 8A). Owns the rayon ``ThreadPool``, the
//!   translation table, the dictionary as a hashbrown set, and a
//!   ``Vec<Mutex<ThreadState>>`` for persistent per-thread RNG / scratch
//!   buffer / boundary tail. A single ``scan_shard(batches_per_thread)``
//!   call reuses everything; cross-shard token tails are preserved.
//!
//! Both surfaces release the GIL for the entire compute section.

use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use rayon::ThreadPool;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

const SPACE: u8 = b' ';

// ---------------------------------------------------------------------- //
// Shared scanner kernel                                                  //
// ---------------------------------------------------------------------- //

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
    longest_tok: &mut Vec<u8>,
    counts: &mut HashMap<Vec<u8>, u64>,
    recent: &mut Vec<Vec<u8>>,
    recent_cap: usize,
    collect_counts: bool,
) {
    let n = buf.len();
    if n == 0 {
        return;
    }

    let scan_end = if carry {
        if buf[n - 1] != SPACE {
            match memchr::memrchr(SPACE, &buf[..n]) {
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
        let j = match memchr::memchr(SPACE, &buf[i..scan_end]) {
            Some(rel) => i + rel,
            None => scan_end,
        };
        *tokens += 1;
        let tlen = j - i;
        if tlen >= min_len && tlen <= max_len {
            let tok = &buf[i..j];
            if dict.contains(tok) {
                *valid += 1;
                if tlen > *longest {
                    *longest = tlen;
                    longest_tok.clear();
                    longest_tok.extend_from_slice(tok);
                }
                if collect_counts {
                    let entry = counts.entry(tok.to_vec()).or_insert(0);
                    *entry += 1;
                }
                // Recent sample: capped *globally* by recent_cap; the
                // caller will trim further if multiple threads each
                // contribute. Per-thread cap is at most the global
                // cap so a single thread can't hog it all.
                if recent.len() < recent_cap {
                    recent.push(tok.to_vec());
                }
            }
        }
        i = j + 1;
    }
}

fn fill_random(buf: &mut [u8], rng: &mut fastrand::Rng) {
    let chunks = buf.len() / 8;
    for c in 0..chunks {
        let r = rng.u64(..);
        let off = c * 8;
        buf[off] = r as u8;
        buf[off + 1] = (r >> 8) as u8;
        buf[off + 2] = (r >> 16) as u8;
        buf[off + 3] = (r >> 24) as u8;
        buf[off + 4] = (r >> 32) as u8;
        buf[off + 5] = (r >> 40) as u8;
        buf[off + 6] = (r >> 48) as u8;
        buf[off + 7] = (r >> 56) as u8;
    }
    let tail_start = chunks * 8;
    if tail_start < buf.len() {
        let r = rng.u64(..);
        for (k, dst) in buf[tail_start..].iter_mut().enumerate() {
            *dst = (r >> (8 * k)) as u8;
        }
    }
}

fn translate_inplace(buf: &mut [u8], table: &[u8; 256]) {
    for b in buf.iter_mut() {
        *b = table[*b as usize];
    }
}

// ---------------------------------------------------------------------- //
// Legacy stateless function -- kept for benchmark comparison & tests     //
// ---------------------------------------------------------------------- //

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
                let mut local_longest_tok: Vec<u8> = Vec::new();
                let mut local_counts: HashMap<Vec<u8>, u64> = HashMap::new();
                let mut local_recent: Vec<Vec<u8>> = Vec::new();

                for _ in 0..batches_per_thread {
                    fill_random(&mut buf, &mut rng);
                    translate_inplace(&mut buf, &table_arr);
                    local_chars += batch_size as u64;

                    if boundary_carry && !tail.is_empty() {
                        let mut combined = Vec::with_capacity(tail.len() + buf.len());
                        combined.extend_from_slice(&tail);
                        combined.extend_from_slice(&buf);
                        scan_local(
                            &combined, &mut tail, boundary_carry,
                            &dict_set, min_len, max_len,
                            &mut local_tokens, &mut local_valid,
                            &mut local_longest, &mut local_longest_tok,
                            &mut local_counts, &mut local_recent,
                            recent_cap, true,
                        );
                    } else {
                        scan_local(
                            &buf, &mut tail, boundary_carry,
                            &dict_set, min_len, max_len,
                            &mut local_tokens, &mut local_valid,
                            &mut local_longest, &mut local_longest_tok,
                            &mut local_counts, &mut local_recent,
                            recent_cap, true,
                        );
                    }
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

// ---------------------------------------------------------------------- //
// Persistent NativeScanner (Phase 8A)                                    //
// ---------------------------------------------------------------------- //

struct ThreadState {
    rng: fastrand::Rng,
    buf: Vec<u8>,
    tail: Vec<u8>,
}

#[pyclass]
struct NativeScanner {
    threads: usize,
    batch_size: usize,
    table: [u8; 256],
    min_len: usize,
    max_len: usize,
    boundary_carry: bool,
    recent_cap: usize,
    counts_limit: usize,
    collect_counts: bool,
    dict: HashSet<Vec<u8>>,
    pool: ThreadPool,
    states: Vec<Mutex<ThreadState>>,
}

#[pymethods]
impl NativeScanner {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (seed, batch_size, threads, table, dict_words,
        min_len, max_len, boundary_carry, recent_cap, counts_limit,
        collect_counts = true))]
    fn new(
        seed: u64,
        batch_size: usize,
        threads: usize,
        table: Vec<u8>,
        dict_words: Vec<Vec<u8>>,
        min_len: usize,
        max_len: usize,
        boundary_carry: bool,
        recent_cap: usize,
        counts_limit: usize,
        collect_counts: bool,
    ) -> PyResult<Self> {
        if table.len() != 256 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "table must be exactly 256 bytes",
            ));
        }
        let mut table_arr = [0u8; 256];
        table_arr.copy_from_slice(&table);

        let n_threads = threads.max(1);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n_threads)
            .build()
            .map_err(|e| {
                pyo3::exceptions::PyRuntimeError::new_err(
                    format!("rayon pool: {}", e),
                )
            })?;

        let states: Vec<Mutex<ThreadState>> = (0..n_threads)
            .map(|tid| {
                let s = seed.wrapping_add(
                    0x9E37_79B9_7F4A_7C15u64.wrapping_mul((tid as u64) + 1)
                );
                Mutex::new(ThreadState {
                    rng: fastrand::Rng::with_seed(s),
                    buf: vec![0u8; batch_size],
                    tail: Vec::new(),
                })
            })
            .collect();

        Ok(NativeScanner {
            threads: n_threads,
            batch_size,
            table: table_arr,
            min_len,
            max_len,
            boundary_carry,
            recent_cap,
            counts_limit,
            collect_counts,
            dict: dict_words.into_iter().collect(),
            pool,
            states,
        })
    }

    /// Run one shard: ``batches_per_thread`` batches on every thread,
    /// in parallel, with the GIL released. Returns a dict with
    /// aggregate counts plus a recent-words sample and a valid-counts
    /// dict capped at ``counts_limit``.
    fn scan_shard(&self, py: Python<'_>, batches_per_thread: usize)
        -> PyResult<PyObject>
    {
        let chars = AtomicU64::new(0);
        let batches_done = AtomicU64::new(0);
        let tokens = AtomicU64::new(0);
        let valid_count = AtomicU64::new(0);
        let longest_len = AtomicU64::new(0);
        let global_longest_tok: Mutex<Vec<u8>> = Mutex::new(Vec::new());
        let recent: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());
        let global_counts: Mutex<HashMap<Vec<u8>, u64>> = Mutex::new(HashMap::new());

        let dict = &self.dict;
        let table = &self.table;
        let min_len = self.min_len;
        let max_len = self.max_len;
        let carry = self.boundary_carry;
        let batch_size = self.batch_size;
        let collect_counts = self.collect_counts;
        // Per-thread cap on the recent-words contribution so 1 hot
        // thread can't take the whole budget.
        let per_thread_recent =
            (self.recent_cap / self.threads.max(1)).max(8);

        py.allow_threads(|| {
            self.pool.install(|| {
                (0..self.threads).into_par_iter().for_each(|tid| {
                    let mut guard = self.states[tid].lock().unwrap();
                    let state = &mut *guard;  // unify borrow into one

                    let mut local_chars: u64 = 0;
                    let mut local_tokens: u64 = 0;
                    let mut local_valid: u64 = 0;
                    let mut local_longest: usize = 0;
                    let mut local_longest_tok: Vec<u8> = Vec::new();
                    let mut local_counts: HashMap<Vec<u8>, u64> = HashMap::new();
                    let mut local_recent: Vec<Vec<u8>> = Vec::new();

                    for _ in 0..batches_per_thread {
                        fill_random(&mut state.buf, &mut state.rng);
                        translate_inplace(&mut state.buf, table);
                        local_chars += batch_size as u64;

                        // Phase 9A: split disjoint field borrows so the
                        // hot no-tail path scans state.buf in place.
                        // The clone-to-snapshot was a borrow-checker
                        // appeasement that cost us a 200KB memcpy per
                        // batch on 24 threads.
                        let ThreadState { buf, tail, .. } = state;
                        if carry && !tail.is_empty() {
                            let mut combined =
                                Vec::with_capacity(tail.len() + buf.len());
                            combined.extend_from_slice(tail);
                            combined.extend_from_slice(buf);
                            scan_local(
                                &combined, tail, carry,
                                dict, min_len, max_len,
                                &mut local_tokens, &mut local_valid,
                                &mut local_longest, &mut local_longest_tok,
                                &mut local_counts, &mut local_recent,
                                per_thread_recent, collect_counts,
                            );
                        } else {
                            // No carried tail: scan in place. tail is
                            // empty here so scan_local will only ever
                            // *write* the (still empty or new partial)
                            // tail back into it.
                            scan_local(
                                buf, tail, carry,
                                dict, min_len, max_len,
                                &mut local_tokens, &mut local_valid,
                                &mut local_longest, &mut local_longest_tok,
                                &mut local_counts, &mut local_recent,
                                per_thread_recent, collect_counts,
                            );
                        }
                    }

                    chars.fetch_add(local_chars, Ordering::Relaxed);
                    batches_done.fetch_add(
                        batches_per_thread as u64, Ordering::Relaxed,
                    );
                    tokens.fetch_add(local_tokens, Ordering::Relaxed);
                    valid_count.fetch_add(local_valid, Ordering::Relaxed);

                    let target = local_longest as u64;
                    let mut cur = longest_len.load(Ordering::Relaxed);
                    while target > cur {
                        match longest_len.compare_exchange(
                            cur, target, Ordering::Relaxed, Ordering::Relaxed,
                        ) {
                            Ok(_) => {
                                let mut g = global_longest_tok.lock().unwrap();
                                if g.len() < local_longest_tok.len() {
                                    *g = local_longest_tok.clone();
                                }
                                break;
                            }
                            Err(actual) => cur = actual,
                        }
                    }
                    let mut gr = recent.lock().unwrap();
                    let space_left = self.recent_cap.saturating_sub(gr.len());
                    let take = space_left.min(local_recent.len());
                    for s in local_recent.into_iter().take(take) {
                        gr.push(s);
                    }
                    let mut gc = global_counts.lock().unwrap();
                    for (k, v) in local_counts {
                        *gc.entry(k).or_insert(0) += v;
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

        let mut counts_vec: Vec<(Vec<u8>, u64)> = global_counts
            .into_inner()
            .unwrap()
            .into_iter()
            .collect();
        let counts_total = counts_vec.len();
        let counts_dropped: usize;
        if self.counts_limit > 0 && counts_vec.len() > self.counts_limit {
            counts_vec.sort_unstable_by(|a, b| b.1.cmp(&a.1));
            counts_dropped = counts_vec.len() - self.counts_limit;
            counts_vec.truncate(self.counts_limit);
        } else {
            counts_dropped = 0;
        }

        let counts_dict = PyDict::new_bound(py);
        for (k, v) in counts_vec {
            if let Ok(s) = String::from_utf8(k) {
                counts_dict.set_item(s, v)?;
            }
        }

        let longest_str = String::from_utf8(
            global_longest_tok.into_inner().unwrap(),
        )
        .unwrap_or_default();

        let d = PyDict::new_bound(py);
        d.set_item("chars", chars.load(Ordering::Relaxed))?;
        d.set_item("batches", batches_done.load(Ordering::Relaxed))?;
        d.set_item("tokens", tokens.load(Ordering::Relaxed))?;
        d.set_item("valid", valid_count.load(Ordering::Relaxed))?;
        d.set_item("longest_len", longest_len.load(Ordering::Relaxed))?;
        d.set_item("longest", longest_str)?;
        d.set_item("recent", recent_strings)?;
        d.set_item("valid_counts", counts_dict)?;
        d.set_item("valid_unique", counts_total)?;
        d.set_item("counts_dropped", counts_dropped)?;
        Ok(d.into())
    }
}

#[pymodule]
fn monkeys_native(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(scan_batches, m)?)?;
    m.add_class::<NativeScanner>()?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
