//! Post-selected attempts of one gadget, such as a repeat-until-success magic-state factory.
//!
//! An attempt survives if its errors flip no finished check, as in `JitSamplerSession`. Only
//! the logical flips of survivors and the checks they leave to later gadgets are needed then,
//! so no measurement is synthesized, and an attempt costs time proportional to the few errors
//! drawn before a check rejects it. Errors sit on a line on which each has length
//! `-ln(1 - p)`: a unit-rate Poisson process on that line hits an error with probability `p`,
//! so one exponential draw finds the next error, across attempts without any. Errors are
//! ordered by the first check they flip, which settles checks early.
//!
//! The gadget is all this needs: neither the program around it nor its length matters.

use super::clifford_proxy::{CliffordProxy, Law, xor};
use super::{ErrorEffect, JitSampleError, Result, SamplerLibrary, TypePlan, invalid, shot_seed};
use crate::jit;
use hashbrown::HashMap;
use rand::{Rng, SeedableRng};
use rand_distr::{Distribution, Exp1};
use rand_xoshiro::Xoshiro256PlusPlus;
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use std::collections::BTreeMap;
use std::hash::Hash;
use std::ops::Range;

/// Attempts that share a random stream, so that results do not depend on the thread count.
const BLOCK: u64 = 1 << 22;
/// Laws remembered per block, to bound memory at high error rates.
const LAW_CACHE: usize = 65_536;

/// What is flipped relative to the noiseless gadget.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct Flips {
    pub readouts: Vec<u32>,
    /// Output observables.
    pub residual: Vec<u32>,
    /// Unfinished checks of the output port, which the next gadget would report.
    pub unfinished: Vec<u32>,
}

/// The number of surviving attempts with each combination of flips.
pub type Survivors = BTreeMap<Flips, u64>;

/// Run `attempts` attempts of a gadget without input ports, on `threads` threads (0 for all CPUs).
///
/// An attempt is rejected if any finished check flips, or any unfinished check if `reject_unfinished`.
/// `PRESELECT` statements are not part of the library and reject nothing.
///
/// # Errors
/// Returns an error if the gadget is missing, has input ports, or is malformed.
pub fn sample_survivors(
    library: &jit::JitLibrary,
    gadget: &str,
    attempts: u64,
    seed: u64,
    threads: usize,
    reject_unfinished: bool,
) -> Result<Survivors> {
    sample_survivors_until(library, gadget, attempts, seed, threads, reject_unfinished, || false)
}

/// [`sample_survivors`], which fails as soon as `is_interrupted`. The calling thread asks now and then.
fn sample_survivors_until(
    library: &jit::JitLibrary,
    gadget: &str,
    attempts: u64,
    seed: u64,
    threads: usize,
    reject_unfinished: bool,
    is_interrupted: impl Fn() -> bool,
) -> Result<Survivors> {
    let types = SamplerLibrary::new(&library.gadget_types, &library.port_types)?.types;
    let Some(plan) = types.values().find(|plan| plan.name == gadget) else {
        return invalid(format!("no gadget named {gadget}"));
    };
    if plan.loss.is_some() {
        return invalid(format!("gadget {gadget} has a loss model and cannot be post-selected"));
    }
    if !plan.inputs.is_empty() {
        return invalid(format!(
            "gadget {gadget} has input ports, so its attempts are not independent"
        ));
    }
    let layout = Layout::new(plan, reject_unfinished);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|error| JitSampleError::Invalid(error.to_string()))?;
    let run = match layout.bits.div_ceil(64) {
        0..=1 => run::<1>,
        2 => run::<2>,
        3 => run::<3>,
        4 => run::<4>,
        5..=8 => run::<8>,
        9..=16 => run::<16>,
        17..=64 => run::<64>,
        _ => return invalid(format!("gadget {gadget} has too many checks and rotations")),
    };
    run(plan, &layout, attempts, seed, &pool, &is_interrupted)
}

/// Bit positions of an attempt's flips. Rejecting checks that no rotation affects come first: an error
/// that flips one of them rejects the attempt whatever the native outcomes are.
struct Layout {
    finished: Vec<usize>,
    unfinished: Vec<usize>,
    /// The number of leading checks that reject and that no rotation affects.
    unaffected: usize,
    /// The number of leading checks that reject. The unfinished checks follow, unless they reject, too.
    rejecting: usize,
    readouts: usize,
    residual: usize,
    rotations: usize,
    bits: usize,
}

impl Layout {
    fn new(plan: &TypePlan, reject_unfinished: bool) -> Self {
        let mut finished = vec![0; plan.finished.len()];
        let mut unfinished = vec![0; plan.unfinished.len()];
        for footprint in plan.clifford_proxy.iter().flat_map(CliffordProxy::footprints) {
            footprint.finished.iter().for_each(|&check| finished[check as usize] = 1);
            footprint.unfinished.iter().for_each(|&check| unfinished[check as usize] = 1);
        }
        if !reject_unfinished {
            unfinished.fill(2);
        }
        let count = |group| finished.iter().chain(&unfinished).filter(|&&other| other == group).count();
        let unaffected = count(0);
        let rejecting = unaffected + count(1);
        let mut next = [0, unaffected, rejecting];
        for group in finished.iter_mut().chain(&mut unfinished) {
            let bit = &mut next[*group];
            *group = *bit;
            *bit += 1;
        }
        let readouts = finished.len() + unfinished.len();
        let residual = readouts + plan.num_readouts;
        let rotations = residual + plan.num_output_observables;
        Self {
            finished,
            unfinished,
            unaffected,
            rejecting,
            readouts,
            residual,
            rotations,
            bits: rotations + plan.clifford_proxy.as_ref().map_or(0, CliffordProxy::rotation_count),
        }
    }

    fn encode<const WORDS: usize>(&self, effect: &ErrorEffect, inverted: &[u32]) -> [u64; WORDS] {
        let finished = effect.finished.iter().map(|&check| self.finished[check as usize]);
        let unfinished = effect.unfinished.iter().map(|&check| self.unfinished[check as usize]);
        let offset = |indices: &[u32], start: usize| indices.iter().map(move |&index| start + index as usize).collect();
        let others: [Vec<usize>; 3] = [
            offset(&effect.readouts, self.readouts),
            offset(&effect.residual, self.residual),
            offset(inverted, self.rotations),
        ];
        let mut flips = [0; WORDS];
        for bit in finished.chain(unfinished).chain(others.into_iter().flatten()) {
            flips[bit / 64] ^= 1 << (bit % 64);
        }
        flips
    }
}

/// The set of bits in `range`.
fn mask<const WORDS: usize>(range: Range<usize>) -> [u64; WORDS] {
    let mut mask = [0; WORDS];
    range.for_each(|bit| mask[bit / 64] |= 1 << (bit % 64));
    mask
}

fn intersects<const WORDS: usize>(a: &[u64; WORDS], b: &[u64; WORDS]) -> bool {
    a.iter().zip(b).fold(0, |any, (a, b)| any | (a & b)) != 0
}

/// Set bits in increasing order, relative to `range.start`.
fn ones<const WORDS: usize>(flips: &[u64; WORDS], range: Range<usize>) -> impl Iterator<Item = usize> {
    let start = range.start;
    range
        .filter(|bit| flips[bit / 64] >> (bit % 64) & 1 != 0)
        .map(move |bit| bit - start)
}

/// Mutually exclusive errors: the flips and probability of each.
type Fault<const WORDS: usize> = Vec<([u64; WORDS], f64)>;

/// One error's segment of the line.
struct Segment<const WORDS: usize> {
    flips: [u64; WORDS],
    /// Unaffected checks that neither this fault nor a later one can flip.
    settled: [u64; WORDS],
    /// Where the next fault starts.
    fault_end: f64,
}

/// Every fault of the gadget, laid out on a line.
struct Line<const WORDS: usize> {
    segments: Vec<Segment<WORDS>>,
    /// The end of each segment.
    ends: Vec<f64>,
    length: f64,
    /// The first segment that can contain a position in each of equally wide bins.
    bins: Vec<u32>,
    bins_per_length: f64,
}

impl<const WORDS: usize> Line<WORDS> {
    fn new(mut faults: Vec<Fault<WORDS>>, unaffected: &[u64; WORDS]) -> Self {
        let first_check = |fault: &Fault<WORDS>| {
            let checks = fault.iter().flat_map(|(flips, _)| {
                (0..WORDS).find_map(|word| {
                    let checks = flips[word] & unaffected[word];
                    (checks != 0).then(|| word * 64 + checks.trailing_zeros() as usize)
                })
            });
            checks.min().unwrap_or(usize::MAX)
        };
        faults.sort_by_key(first_check);
        let mut segments = vec![];
        let mut ends = vec![];
        let mut start = 0.0;
        for fault in &faults {
            // Errors of a fault are exclusive: the first hit ends it, so error `j` covers the hits
            // between the lengths of the first `j` and `j + 1` errors combined.
            let first = segments.len();
            let (mut total, mut end) = (0.0, start);
            for &(flips, probability) in fault {
                total += probability;
                // A certain error gets a finite length that is missed once in 2^52 attempts.
                end = start - (1.0 - total).max(f64::EPSILON).ln();
                ends.push(end);
                segments.push(Segment {
                    flips,
                    settled: *unaffected,
                    fault_end: 0.0,
                });
            }
            segments[first..].iter_mut().for_each(|segment| segment.fault_end = end);
            start = end;
        }
        let mut open = [0; WORDS];
        let mut index = segments.len();
        for fault in faults.iter().rev() {
            for (flips, _) in fault {
                (0..WORDS).for_each(|word| open[word] |= flips[word]);
            }
            for _ in fault {
                index -= 1;
                (0..WORDS).for_each(|word| segments[index].settled[word] &= !open[word]);
            }
        }
        let bin_count = (4 * segments.len()).next_power_of_two();
        let bins_per_length = bin_count as f64 / start;
        // Rounding must not carry a position past the last segment or the last bin.
        if let Some(last) = ends.last_mut() {
            *last = f64::INFINITY;
        }
        let bins = (0..=bin_count)
            .map(|bin| ends.partition_point(|&end| end * bins_per_length <= bin as f64) as u32)
            .collect();
        Self {
            segments,
            ends,
            length: start,
            bins,
            bins_per_length,
        }
    }

    /// The segment at `position`, or `None` behind the line.
    #[inline]
    fn find(&self, position: f64) -> Option<&Segment<WORDS>> {
        if position >= self.length {
            return None;
        }
        let mut index = self.bins[(position * self.bins_per_length) as usize] as usize;
        while self.ends[index] <= position {
            index += 1;
        }
        Some(&self.segments[index])
    }

    /// How many attempts without an error come before one at `position`, and where it is in the next attempt.
    fn skip(&self, position: f64) -> (u64, f64) {
        let attempts = (position / self.length) as u64;
        (attempts, (position - attempts as f64 * self.length).max(0.0))
    }
}

/// The value of `key` in `known`, which `compute` adds if it is missing. At `limit` entries, all others are forgotten.
fn cached<K: Hash + Eq, V>(known: &mut HashMap<K, V>, limit: usize, key: K, compute: impl FnOnce() -> V) -> &V {
    if known.len() >= limit {
        known.clear();
    }
    known.entry(key).or_insert_with(compute)
}

/// The gadget's faults: its events, with independent errors that flip the same bits combined.
fn faults<const WORDS: usize>(plan: &TypePlan, layout: &Layout) -> Vec<Fault<WORDS>> {
    let mut independent: BTreeMap<[u64; WORDS], f64> = BTreeMap::new();
    let mut faults = vec![];
    for event in &plan.events {
        let fault: Fault<WORDS> = event
            .clone()
            .map(|error| {
                let error = error as usize;
                let inverted = plan.clifford_proxy.as_ref().map_or(&[][..], |proxy| proxy.inverted_by(error));
                (layout.encode(&plan.errors[error], inverted), plan.error_probabilities[error])
            })
            .collect();
        if let [(flips, probability)] = fault[..] {
            let odd = independent.entry(flips).or_default();
            *odd += probability - 2.0 * *odd * probability;
        } else {
            faults.push(fault);
        }
    }
    faults.extend(independent.into_iter().map(|error| vec![error]));
    faults.retain(|fault| fault.iter().any(|(flips, _)| *flips != [0; WORDS]));
    faults
}

fn run<const WORDS: usize>(
    plan: &TypePlan,
    layout: &Layout,
    attempts: u64,
    seed: u64,
    pool: &rayon::ThreadPool,
    is_interrupted: &dyn Fn() -> bool,
) -> Result<Survivors> {
    let unaffected = mask(0..layout.unaffected);
    let line = Line::<WORDS>::new(faults(plan, layout), &unaffected);
    let block = |index: u64| {
        let attempts = BLOCK.min(attempts - index * BLOCK);
        let rng = Xoshiro256PlusPlus::seed_from_u64(shot_seed(seed, index));
        run_block(&line, plan.clifford_proxy.as_ref(), layout, attempts, rng)
    };
    let add = |mut sum: HashMap<[u64; WORDS], u64>, block| {
        for (flips, count) in block {
            *sum.entry(flips).or_default() += count;
        }
        sum
    };
    let blocks = attempts.div_ceil(BLOCK);
    let batch = pool.current_num_threads();
    let mut counts = HashMap::new();
    for start in (0..blocks).step_by(batch) {
        if is_interrupted() {
            return invalid("interrupted");
        }
        let batch = (start..blocks.min(start + batch as u64)).into_par_iter();
        counts = add(counts, pool.install(|| batch.map(block).reduce(HashMap::new, add)));
    }
    let indices = |flips: &[u64; WORDS], range| ones(flips, range).map(|index| index as u32).collect();
    let survivors = counts.into_iter().map(|(flips, count)| {
        let flips = Flips {
            readouts: indices(&flips, layout.readouts..layout.residual),
            residual: indices(&flips, layout.residual..layout.rotations),
            unfinished: indices(&flips, layout.rejecting..layout.readouts),
        };
        (flips, count)
    });
    Ok(survivors.collect())
}

fn run_block<const WORDS: usize>(
    line: &Line<WORDS>,
    clifford_proxy: Option<&CliffordProxy>,
    layout: &Layout,
    mut attempts: u64,
    mut rng: Xoshiro256PlusPlus,
) -> HashMap<[u64; WORDS], u64> {
    let unaffected = mask(0..layout.unaffected);
    let rejecting = mask(0..layout.rejecting);
    let rotations = mask(layout.rotations..layout.bits);
    let mut laws: HashMap<[u64; WORDS], Law<WORDS>> = HashMap::new();
    let mut survivors: HashMap<[u64; WORDS], u64> = HashMap::new();
    let mut without_flips = 0;
    let gap = |rng: &mut Xoshiro256PlusPlus| -> f64 { Exp1.sample(rng) };
    // The next error's position on the line, counted from the start of the current attempt.
    let mut position = if line.segments.is_empty() {
        f64::INFINITY
    } else {
        gap(&mut rng)
    };
    'attempts: loop {
        let (without_errors, next) = line.skip(position);
        if without_errors >= attempts {
            without_flips += attempts;
            break;
        }
        without_flips += without_errors;
        attempts -= without_errors + 1;
        position = next;
        let mut flips = [0; WORDS];
        while let Some(segment) = line.find(position) {
            if intersects(&flips, &segment.settled) {
                position = gap(&mut rng);
                continue 'attempts;
            }
            xor(&mut flips, &segment.flips);
            position = segment.fault_end + gap(&mut rng);
        }
        position -= line.length;
        if intersects(&flips, &unaffected) {
            continue;
        }
        if let Some(clifford_proxy) = clifford_proxy
            && intersects(&flips, &rotations)
        {
            let mut inverted = flips;
            (0..WORDS).for_each(|word| inverted[word] &= rotations[word]);
            let law = cached(&mut laws, LAW_CACHE, inverted, || {
                let rotations = ones(&inverted, layout.rotations..layout.bits).collect();
                clifford_proxy.law(rotations, |effect| layout.encode(effect, &[]))
            });
            xor(&mut flips, &inverted);
            xor(&mut flips, &law.base);
            for generators in law.generators.chunks(64) {
                let coins = rng.next_u64();
                for (index, generator) in generators.iter().enumerate() {
                    if coins >> index & 1 != 0 {
                        xor(&mut flips, generator);
                    }
                }
            }
        }
        if intersects(&flips, &rejecting) {
            continue;
        }
        if flips == [0; WORDS] {
            without_flips += 1;
        } else {
            *survivors.entry(flips).or_default() += 1;
        }
    }
    if without_flips > 0 {
        *survivors.entry([0; WORDS]).or_default() += without_flips;
    }
    survivors
}

/// `(readout flips, output observable flips, unfinished check flips, count)`.
#[cfg(feature = "python_binding")]
type SurvivorRow = (Vec<u32>, Vec<u32>, Vec<u32>, u64);

/// Count the surviving attempts of a gadget; see [`sample_survivors`].
///
/// Returns a row for each combination of flips that occurs.
#[cfg(feature = "python_binding")]
#[pyo3::pyfunction]
#[pyo3(
    name = "sample_survivors",
    signature = (jit_path, gadget, *, attempts, seed = None, threads = 0, reject_unfinished = false)
)]
pub fn py_sample_survivors(
    py: pyo3::Python<'_>,
    jit_path: std::path::PathBuf,
    gadget: &str,
    attempts: u64,
    seed: Option<u64>,
    threads: usize,
    reject_unfinished: bool,
) -> pyo3::PyResult<Vec<SurvivorRow>> {
    let seed = seed.unwrap_or_else(|| rand::rng().next_u64());
    let signal = std::sync::Mutex::new(None);
    let is_interrupted = || {
        let error = pyo3::Python::attach(|py| py.check_signals().err());
        let is_interrupted = error.is_some();
        *signal.lock().unwrap() = error;
        is_interrupted
    };
    let survivors = py
        .detach(|| {
            let library = super::read_library_types(jit_path)?;
            sample_survivors_until(&library, gadget, attempts, seed, threads, reject_unfinished, is_interrupted)
        })
        .map_err(|error| {
            let signal = signal.lock().unwrap().take();
            signal.unwrap_or_else(|| pyo3::exceptions::PyValueError::new_err(error.to_string()))
        })?;
    Ok(survivors
        .into_iter()
        .map(|(flips, count)| (flips.readouts, flips.residual, flips.unfinished, count))
        .collect())
}

#[cfg(test)]
#[path = "../../../tests/unit/survivors_test.rs"]
mod tests;
