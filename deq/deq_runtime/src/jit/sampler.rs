//! Stream physical measurement samples directly from a `.deq.jit` program.
//!
//! The sampler never builds a circuit. It streams the program once and, for
//! every gadget instance:
//!
//! 1. samples the gadget's errors from its JIT error rows. Rows linked through
//!    `metadata["co"]` are mutually exclusive alternatives of one fault, each
//!    with its own probability; other rows are independent. Each such *event*
//!    belongs to a probability class, sampled by geometric skips, so a gadget
//!    costs O(classes) unless an error actually happens. Errors that invert
//!    `@CLIFFORD_PROXY` rotations add a random outcome drawn from the exact law of
//!    the native rotations (`clifford_proxy`);
//! 2. chooses each logical readout: the value fixed by `metadata["assertions"]`
//!    (written by the transpiler from `ASSERT_EQ`) when the gadget completes an
//!    assertion, or a uniformly random bit otherwise;
//! 3. solves for local measurement values whose finished checks equal the
//!    sampled check flips, given the input ports' virtual stabilizer values,
//!    and whose raw readouts produce the chosen logical readouts under the
//!    runtime's Pauli frame (`correction_propagation`, `readout_propagation`,
//!    `logical_correction`, `physical_correction`, and remote conditional
//!    corrections, with the true errors as the decoded correction). Every
//!    remaining degree of freedom is a uniformly random bit;
//! 4. derives the output ports' virtual stabilizer values from the unfinished
//!    checks (flipped by errors on them) and the output Pauli frame.
//!
//! A decoder that identifies the sampled errors exactly therefore reports the
//! asserted logical values. The noiseless reference comes from the assertions,
//! not from a stabilizer simulation, so an incorrect `ASSERT_EQ` produces
//! samples that no physical circuit could produce; verify assertions on small
//! instances with a Stim-based simulation first. Readout-mask semantics are ignored.
//!
//! In a gadget with a loss model, step 1 also samples qubit losses. Losses follow the model's DAG
//! and the output ports into later gadgets. Every Pauli generator that a loss activates is applied
//! with probability 1/2, which samples the loss's Pauli envelope uniformly. The measurements that
//! the loss reaches are set in the loss mask and written as 0.
//!
//! Gadgets are sampled in parallel as soon as their input ports, and the
//! readouts their assertions or remote corrections read, are available. Each
//! gadget draws its errors and free bits from its own random streams, keyed
//! by the seed, the shot, and its program position, so the samples do not
//! depend on the number of threads.
//!
//! Samples are written in Stim's `b8` format: each shot's measurements in
//! program order, eight per byte with the first measurement in the least
//! significant bit, padded to a whole byte per shot.

use crate::jit::JitLibrary;
use crate::misc::program_stream::read_field;
use crate::{bin, jit, util};
use hashbrown::HashMap;
use prost::Message;
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use std::fmt;
use std::io::{BufWriter, Read, Write};
use std::path::Path;

mod clifford_proxy;
mod linear;
pub mod session;
pub mod survivors;

/// Metadata key linking an error or loss row to the next mutually exclusive alternative.
pub const EXCLUSIVE_LINK_KEY: &str = "co";
/// Loss metadata key identifying the deterministic companion Pauli error row of a mixed correlated branch.
pub const EXCLUSIVE_COMPANION_PAULI_KEY: &str = "co_pauli";
/// Loss metadata key listing companion-only `source_errors` excluded from stochastic Pauli-envelope draws.
pub const EXCLUSIVE_SKIP_SOURCES_KEY: &str = "co_skip";
/// Gadget metadata key holding the reduced `ASSERT_EQ` rows completed by the gadget.
pub const ASSERTIONS_KEY: &str = "assertions";

#[derive(Debug)]
pub enum JitSampleError {
    Io(std::io::Error),
    Decode(prost::DecodeError),
    Invalid(String),
}

impl fmt::Display for JitSampleError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(formatter, "I/O error: {error}"),
            Self::Decode(error) => write!(formatter, "invalid .deq.jit protobuf: {error}"),
            Self::Invalid(message) => formatter.write_str(message),
        }
    }
}

impl std::error::Error for JitSampleError {}

impl From<std::io::Error> for JitSampleError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

impl From<prost::DecodeError> for JitSampleError {
    fn from(error: prost::DecodeError) -> Self {
        Self::Decode(error)
    }
}

pub type Result<T> = std::result::Result<T, JitSampleError>;

fn invalid<T>(message: impl Into<String>) -> Result<T> {
    Err(JitSampleError::Invalid(message.into()))
}

/// Options for [`sample_jit_file`].
#[derive(Clone, Debug)]
pub struct JitSampleOptions {
    pub seed: u64,
    pub shots: u64,
    /// Set every measurement and logical readout that the checks and
    /// assertions leave free to 0 instead of a random bit. Errors are still
    /// random. Shots then come from one branch of the free outcomes rather than
    /// a uniform mixture, which makes them far more compressible.
    pub fixed_gauge: bool,
    /// Sampling and compression threads; 0 uses every available CPU. The
    /// samples do not depend on it.
    pub threads: usize,
    /// Optional Stim `b8` file (or `.gz`) receiving the heralded `loss_mask`
    /// bitstream (1 where a measurement was heralded lost, 0 otherwise).
    pub loss_output: Option<std::path::PathBuf>,
}

/// Counts reported after sampling.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct JitSampleSummary {
    pub shots: u64,
    pub gadgets_per_shot: u64,
    pub measurements_per_shot: u64,
    pub readouts_per_shot: u64,
    /// Total sampled error events over all shots (including Pauli-envelope loss generators).
    pub errors: u64,
    /// Total originated physical qubit-loss events over all shots.
    pub losses: u64,
    /// Total heralded lost physical measurements over all shots.
    pub loss_measurements: u64,
    /// Uncompressed sample bytes.
    pub bytes_written: u64,
    /// Bytes in the output file (compressed size for `.gz`; 0 for a FIFO).
    pub stored_bytes: u64,
}

/// Sample `options.shots` shots of the program in `input` and write them to `output`.
///
/// Memory stays proportional to the gadget library and the live frontier of
/// the program, not to its length: the input is read and the output written
/// incrementally.
///
/// # Errors
///
/// Returns an error for unreadable or malformed inputs, contradictory
/// assertions, or measurement constraints that no sample can satisfy.
pub fn sample_jit_file(
    input: impl AsRef<Path>,
    output: impl AsRef<Path>,
    options: &JitSampleOptions,
) -> Result<JitSampleSummary> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(options.threads)
        .thread_name(|index| format!("deq-sample-{index}"))
        .build()
        .map_err(|error| JitSampleError::Invalid(format!("cannot start sampling threads: {error}")))?;
    let mut writer = BitWriter::new(create_sample_file_with_threads(output.as_ref(), pool.current_num_threads())?);
    let mut loss_writer = options
        .loss_output
        .as_deref()
        .map(|path| create_sample_file_with_threads(path, pool.current_num_threads()).map(BitWriter::new))
        .transpose()?;
    let mut summary = JitSampleSummary::default();
    let mut library: Option<SamplerLibrary> = None;
    let ports = PortStore::new();
    let readouts = ReadoutStore::new();
    let slots: Vec<Slot> = (0..WINDOW).map(|_| Slot::default()).collect();
    for shot in 0..options.shots {
        let stream = JitProgramStream::new(open_jit_file(input.as_ref())?)?;
        if library.is_none() {
            library = Some(SamplerLibrary::new(&stream.gadget_types, &stream.port_types)?);
        }
        readouts.clear(summary.readouts_per_shot);
        let state = ShotState {
            library: library.as_ref().unwrap(),
            shot_seed: shot_seed(options.seed, shot),
            fixed_gauge: options.fixed_gauge,
            emit_loss_mask: loss_writer.is_some(),
            ports: &ports,
            readouts: &readouts,
            errors: std::sync::atomic::AtomicU64::new(0),
            losses: std::sync::atomic::AtomicU64::new(0),
            loss_measurements: std::sync::atomic::AtomicU64::new(0),
        };
        let counts = sample_shot(&pool, &state, &slots, stream, &mut writer, loss_writer.as_mut())?;
        writer.pad_to_byte()?;
        if let Some(lw) = loss_writer.as_mut() {
            lw.pad_to_byte()?;
        }
        summary.gadgets_per_shot = counts.gadgets;
        summary.measurements_per_shot = counts.measurements;
        summary.readouts_per_shot = counts.readouts;
        summary.errors += state.errors.load(std::sync::atomic::Ordering::Relaxed);
        summary.losses += state.losses.load(std::sync::atomic::Ordering::Relaxed);
        summary.loss_measurements += state.loss_measurements.load(std::sync::atomic::Ordering::Relaxed);
        summary.shots += 1;
    }
    summary.bytes_written = writer.finish()?;
    if let Some(lw) = loss_writer {
        lw.finish()?;
    }
    summary.stored_bytes = std::fs::metadata(output.as_ref()).map_or(0, |metadata| metadata.len());
    Ok(summary)
}

/// Gadgets of a shot in flight between dispatch and writing.
const WINDOW: usize = 1 << 16;
/// Gadgets that the writer and the dispatcher let accumulate before waking up, because a thread
/// wake-up costs about as much as sampling a gadget.
const WAKE_BATCH: u64 = 1024;
/// Gadgets dispatched between handing the ready ones to the workers, as one task.
const READY_GROUP: usize = 16;
/// Serialized instructions handed from the reader to the dispatcher at a time.
const READ_BATCH: usize = 1024;

#[derive(Default)]
struct ShotCounts {
    gadgets: u64,
    measurements: u64,
    readouts: u64,
}

/// One gadget's place in the dependency window.
#[derive(Default)]
struct SlotState {
    position: u64,
    done: bool,
    dependents: Vec<u64>,
    /// The gadget to run, valid while `queued`.
    job: GadgetJob,
    queued: bool,
    /// Packed measurements once done, until written.
    words: Vec<u64>,
    /// Packed heralded loss mask once done, until written (populated when `emit_loss_mask`).
    loss_words: Vec<u64>,
    bits: usize,
    ready: bool,
}

#[derive(Default)]
struct Slot {
    state: std::sync::Mutex<SlotState>,
    /// Unfinished prerequisites, plus one while the dispatcher registers them.
    pending: std::sync::atomic::AtomicUsize,
}

/// The dependency window of one shot.
struct Schedule<'a> {
    state: &'a ShotState<'a>,
    slots: &'a [Slot],
    /// Gadgets before this position are written.
    written: std::sync::atomic::AtomicU64,
    /// The `written` position the dispatcher waits for, or `u64::MAX`.
    awaited: std::sync::atomic::AtomicU64,
    /// The gadget whose completion unparks the writer.
    needed: std::sync::atomic::AtomicU64,
    failed: std::sync::atomic::AtomicBool,
    error: std::sync::Mutex<Option<JitSampleError>>,
    /// The thread writing measurements in program order, unparked when `needed` is ready, the
    /// dispatcher starts to wait, the shot fails or dispatching finishes.
    writer: std::thread::Thread,
}

impl Schedule<'_> {
    #[allow(clippy::cast_possible_truncation, reason = "the remainder is below WINDOW")]
    fn slot(&self, position: u64) -> &Slot {
        &self.slots[(position % WINDOW as u64) as usize]
    }

    fn fail(&self, error: JitSampleError) {
        self.error.lock().unwrap().get_or_insert(error);
        self.failed.store(true, std::sync::atomic::Ordering::Release);
        self.writer.unpark();
    }

    fn failed(&self) -> bool {
        self.failed.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Run gadget `position`, then release the gadgets waiting for it.
    fn run<'scope>(&'scope self, scope: &rayon::ScopeFifo<'scope>, position: u64) {
        if self.failed() {
            return;
        }
        let slot = self.slot(position);
        let job = {
            let mut state = slot.state.lock().unwrap();
            assert!(std::mem::take(&mut state.queued), "a ready gadget has its job");
            std::mem::take(&mut state.job)
        };
        SCRATCH.with(|scratch| {
            let scratch = &mut *scratch.borrow_mut();
            match self.state.process(&job, scratch) {
                Ok(bits) => {
                    let mut state = slot.state.lock().unwrap();
                    state.job = job;
                    state.words.clear();
                    state.words.extend_from_slice(&scratch.words);
                    if self.state.emit_loss_mask {
                        state.loss_words.clear();
                        state.loss_words.extend_from_slice(&scratch.loss_words);
                    }
                    state.bits = bits;
                    state.done = true;
                    self.mark_ready(&mut state, position);
                    for &dependent in &state.dependents {
                        self.release(scope, dependent);
                    }
                    state.dependents.clear();
                }
                Err(error) => self.fail(error),
            }
        });
    }

    fn release<'scope>(&'scope self, scope: &rayon::ScopeFifo<'scope>, position: u64) {
        if self.slot(position).pending.fetch_sub(1, std::sync::atomic::Ordering::AcqRel) == 1 {
            scope.spawn_fifo(move |scope| self.run(scope, position));
        }
    }

    /// Let the writer take gadget `position`, whose locked slot is `state`.
    fn mark_ready(&self, state: &mut SlotState, position: u64) {
        state.ready = true;
        if self.needed.load(std::sync::atomic::Ordering::SeqCst) == position {
            self.writer.unpark();
        }
    }

    fn is_ready(&self, position: u64) -> bool {
        let state = self.slot(position).state.lock().unwrap();
        state.position == position && state.ready
    }

    /// Park the writer, whose next gadget is `next`, until a batch of gadgets is worth writing or
    /// `stop` holds. The next gadget need not be ready on return.
    ///
    /// The batch never extends to a gadget whose dispatch waits for this writer. Storing `needed`
    /// before locking the slot in [`Schedule::is_ready`] ensures that either this thread sees the
    /// gadget ready or the worker in [`Schedule::mark_ready`] sees that it is needed.
    fn wait_ready(&self, next: u64, stop: impl Fn() -> bool) {
        use std::sync::atomic::Ordering::SeqCst;
        while !stop() {
            let awaited = self.awaited.load(SeqCst);
            let last = (next + WAKE_BATCH).min(awaited).saturating_sub(1).max(next);
            // The last gadget may finish before an earlier one.
            let needed = if self.is_ready(last) { next } else { last };
            self.needed.store(needed, SeqCst);
            if self.is_ready(needed) {
                return;
            }
            std::thread::park();
        }
    }

    /// Block the dispatcher until gadgets before `position` are written, or
    /// the shot fails, calling `before_waiting` whenever they are not written yet.
    ///
    /// Publishing `awaited` before reading `written` is sequentially
    /// consistent, as are the writer's matching store and load in
    /// [`Schedule::record_written`], so either this thread sees the write or
    /// the writer sees the wait and unparks it.
    fn wait_written(&self, position: u64, mut before_waiting: impl FnMut()) -> bool {
        use std::sync::atomic::Ordering::SeqCst;
        if self.written.load(SeqCst) >= position {
            return true;
        }
        self.awaited.store(position, SeqCst);
        // The writer may be waiting for a gadget that follows `position`.
        self.writer.unpark();
        while self.written.load(SeqCst) < position {
            before_waiting();
            if self.failed() {
                return false;
            }
            std::thread::park();
        }
        self.awaited.store(u64::MAX, SeqCst);
        true
    }

    /// Publish that gadgets before `next` are written, unparking `dispatcher`
    /// if it waits for them.
    fn record_written(&self, next: u64, dispatcher: &std::thread::Thread) {
        use std::sync::atomic::Ordering::SeqCst;
        self.written.store(next, SeqCst);
        if self.awaited.load(SeqCst) <= next {
            dispatcher.unpark();
        }
    }
}

/// A varint at `*offset` of `bytes`, advancing past it.
fn slice_varint(bytes: &[u8], offset: &mut usize) -> Result<u64> {
    let mut value = 0_u64;
    for shift in (0..64).step_by(7) {
        let byte = *bytes.get(*offset).ok_or_else(truncated)?;
        *offset += 1;
        value |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Ok(value);
        }
    }
    invalid("varint is too long")
}

/// Visit the fields of the protobuf message `bytes`: varints as values, and
/// length-delimited fields as byte ranges; other wire types are skipped.
fn scan_fields(bytes: &[u8], mut visit: impl FnMut(u64, Field<'_>) -> Result<()>) -> Result<()> {
    let mut offset = 0;
    while offset < bytes.len() {
        let key = slice_varint(bytes, &mut offset)?;
        let (field, wire_type) = (key >> 3, key & 7);
        match wire_type {
            0 => visit(field, Field::Varint(slice_varint(bytes, &mut offset)?))?,
            1 => offset += 8,
            2 => {
                let length = usize::try_from(slice_varint(bytes, &mut offset)?)
                    .map_err(|_| JitSampleError::Invalid("field length exceeds usize".into()))?;
                let end = offset
                    .checked_add(length)
                    .filter(|&end| end <= bytes.len())
                    .ok_or_else(truncated)?;
                visit(field, Field::Bytes(&bytes[offset..end]))?;
                offset = end;
            }
            5 => offset += 4,
            _ => return invalid(format!("unsupported protobuf wire type {wire_type}")),
        }
    }
    if offset > bytes.len() {
        return Err(truncated());
    }
    Ok(())
}

enum Field<'a> {
    Varint(u64),
    Bytes(&'a [u8]),
}

/// Scan a serialized `JitInstruction` for the fields that order its gadget,
/// without decoding it, appending its connectors and remote readouts.
fn scan_header(bytes: &[u8], connectors: &mut Vec<(u64, u64)>, remote_readouts: &mut Vec<(u64, u64)>) -> Result<Header> {
    let mut header = Header {
        gtype: 0,
        gid: 0,
        connectors: connectors.len()..connectors.len(),
        remote_readouts: remote_readouts.len()..remote_readouts.len(),
        expected_remote_references: 0,
        asserts: false,
    };
    let mut has_gadget = false;
    scan_fields(bytes, |field, value| {
        let (1, Field::Bytes(gadget)) = (field, value) else {
            return Ok(());
        };
        has_gadget = true;
        scan_fields(gadget, |field, value| {
            match (field, value) {
                (1, Field::Varint(gtype)) => header.gtype = gtype,
                (5, Field::Varint(gid)) => header.gid = gid,
                (7, Field::Varint(count)) => header.expected_remote_references = count,
                (3, Field::Bytes(connector)) => {
                    let (mut gid, mut port) = (0, 0);
                    scan_fields(connector, |field, value| {
                        match (field, value) {
                            (1, Field::Varint(value)) => gid = value,
                            (2, Field::Varint(value)) => port = value,
                            _ => {}
                        }
                        Ok(())
                    })?;
                    connectors.push((gid, port));
                }
                (6, Field::Bytes(modifier)) => {
                    if let Some(remote) = bin::GadgetModifier::decode(modifier)?.remote_conditional_correction {
                        remote_readouts.extend(
                            remote
                                .remote_readouts
                                .iter()
                                .map(|reference| (reference.gid, reference.readout_index)),
                        );
                    }
                }
                (8, Field::Bytes(metadata)) => {
                    // A `google.protobuf.Struct`: map entries whose key is field 1.
                    scan_fields(metadata, |field, value| {
                        if let (1, Field::Bytes(entry)) = (field, value) {
                            scan_fields(entry, |field, value| {
                                if let (1, Field::Bytes(key)) = (field, value) {
                                    header.asserts |= key == ASSERTIONS_KEY.as_bytes();
                                }
                                Ok(())
                            })?;
                        }
                        Ok(())
                    })?;
                }
                _ => {}
            }
            Ok(())
        })
    })?;
    if !has_gadget {
        return invalid("JIT instruction without gadget");
    }
    header.connectors.end = connectors.len();
    header.remote_readouts.end = remote_readouts.len();
    Ok(header)
}

/// Resolves each gadget's prerequisites in program order.
struct Dispatcher {
    /// Output ports not yet consumed, and the position of their producer.
    outputs: HashMap<(u64, u64), u64>,
    retained: HashMap<u64, RetainedReadouts>,
    position: u64,
    readouts: u64,
    prerequisites: Vec<u64>,
    remote_readouts: Vec<u64>,
    /// Dispatched gadgets whose prerequisites were already done.
    ready: Vec<u64>,
}

impl Dispatcher {
    #[allow(clippy::too_many_lines)]
    fn dispatch<'scope>(
        &mut self,
        schedule: &'scope Schedule<'scope>,
        scope: &rayon::ScopeFifo<'scope>,
        batch: &Batch,
        index: usize,
    ) -> Result<bool> {
        let library = schedule.state.library;
        let position = self.position;
        let header = &batch.headers[index];
        let gid = if header.gid == 0 { position + 1 } else { header.gid };
        let plan = library
            .types
            .get(&header.gtype)
            .ok_or_else(|| JitSampleError::Invalid(format!("gid {gid} uses unknown gadget type {}", header.gtype)))?;
        let fail = |message: String| JitSampleError::Invalid(format!("gid {gid} ({}): {message}", plan.name));
        if header.connectors.len() != plan.inputs.len() {
            return Err(fail("connector count differs from input ports".into()));
        }
        self.prerequisites.clear();
        for &(source, port) in &batch.connectors[header.connectors.clone()] {
            let producer = self
                .outputs
                .remove(&(source, port))
                .ok_or_else(|| fail(format!("input gid {source} port {port} is unknown or already consumed")))?;
            self.prerequisites.push(producer);
        }
        self.remote_readouts.clear();
        let references = &batch.remote_readouts[header.remote_readouts.clone()];
        if !references.is_empty() {
            for &(source, readout_index) in references {
                let retained = self
                    .retained
                    .get(&source)
                    .ok_or_else(|| fail(format!("remote readout source gid {source} is not retained")))?;
                if readout_index >= retained.count {
                    return Err(fail("remote readout index is out of range".into()));
                }
                self.remote_readouts.push(retained.first_readout + readout_index);
                self.prerequisites.push(retained.position);
            }
            let mut sources: Vec<u64> = references.iter().map(|&(source, _)| source).collect();
            sources.sort_unstable();
            sources.dedup();
            for source in sources {
                let retained = self.retained.get_mut(&source).unwrap();
                retained.remaining = retained.remaining.saturating_sub(1);
                if retained.remaining == 0 {
                    self.retained.remove(&source);
                }
            }
        }
        for port in 0..plan.outputs.len() as u64 {
            self.outputs.insert((gid, port), position);
        }
        let first_readout = self.readouts;
        self.readouts += plan.num_readouts as u64;
        if header.expected_remote_references > 0 && plan.num_readouts > 0 {
            self.retained.insert(
                gid,
                RetainedReadouts {
                    remaining: header.expected_remote_references,
                    first_readout,
                    count: plan.num_readouts as u64,
                    position,
                },
            );
        }
        schedule.state.readouts.reserve(self.readouts)?;
        // Assertions read earlier readouts: wait for every earlier gadget.
        let oldest = (position + 1).saturating_sub(WINDOW as u64);
        let wait_for = if header.asserts {
            position
        } else if schedule.written.load(std::sync::atomic::Ordering::Acquire) < oldest {
            oldest + WAKE_BATCH
        } else {
            oldest
        };
        if !schedule.wait_written(wait_for, || self.flush(schedule, scope)) {
            return Ok(false);
        }
        let slot = schedule.slot(position);
        {
            let mut state = slot.state.lock().unwrap();
            state.position = position;
            state.done = false;
            state.ready = false;
            state.dependents.clear();
            let job = &mut state.job;
            job.bytes.clear();
            job.bytes.extend_from_slice(batch.instruction(index));
            job.position = position;
            job.gid = gid;
            job.first_readout = first_readout;
            job.remote_readouts.clear();
            job.remote_readouts.extend_from_slice(&self.remote_readouts);
            state.queued = true;
        }
        slot.pending.store(1, std::sync::atomic::Ordering::Release);
        let written = schedule.written.load(std::sync::atomic::Ordering::Acquire);
        for &producer in &self.prerequisites {
            if producer < written {
                continue;
            }
            let mut state = schedule.slot(producer).state.lock().unwrap();
            if !state.done {
                slot.pending.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                state.dependents.push(position);
            }
        }
        self.position += 1;
        if slot.pending.fetch_sub(1, std::sync::atomic::Ordering::AcqRel) == 1 {
            self.ready.push(position);
        }
        Ok(true)
    }

    /// Hand gadgets that were ready when dispatched to the workers, a group
    /// per task, so that a busy dispatcher does not wake a worker per gadget.
    fn flush<'scope>(&mut self, schedule: &'scope Schedule<'scope>, scope: &rayon::ScopeFifo<'scope>) {
        if self.ready.is_empty() {
            return;
        }
        let group = std::mem::replace(&mut self.ready, Vec::with_capacity(READY_GROUP));
        scope.spawn_fifo(move |scope| {
            for position in group {
                schedule.run(scope, position);
            }
        });
    }
}

/// Read the program's serialized instructions in batches.
fn read_instructions(
    mut stream: JitProgramStream<Box<dyn Read + Send>>,
    batches: &std::sync::mpsc::SyncSender<Result<Batch>>,
) {
    let new_batch = || Batch {
        data: vec![],
        ends: Vec::with_capacity(READ_BATCH),
        headers: Vec::with_capacity(READ_BATCH),
        connectors: vec![],
        remote_readouts: vec![],
    };
    let mut finished = false;
    while !finished {
        let mut batch = new_batch();
        for _ in 0..READ_BATCH {
            match stream.next_instruction() {
                Ok(Some(bytes)) => {
                    match scan_header(bytes, &mut batch.connectors, &mut batch.remote_readouts) {
                        Ok(header) => batch.headers.push(header),
                        Err(error) => {
                            let _ = batches.send(Err(error));
                            return;
                        }
                    }
                    batch.data.extend_from_slice(bytes);
                    batch.ends.push(batch.data.len());
                }
                Ok(None) => {
                    finished = true;
                    break;
                }
                Err(error) => {
                    let _ = batches.send(Err(error));
                    return;
                }
            }
        }
        if batches.send(Ok(batch)).is_err() {
            return;
        }
    }
}

/// Sample one shot: a reader decodes the program, a dispatcher resolves each
/// gadget's prerequisites in program order, workers of `pool` sample gadgets
/// whose inputs are ready, and this thread writes their measurements in
/// program order.
fn sample_shot<W: Write + Send>(
    pool: &rayon::ThreadPool,
    state: &ShotState<'_>,
    slots: &[Slot],
    stream: JitProgramStream<Box<dyn Read + Send>>,
    writer: &mut BitWriter<W>,
    mut loss_writer: Option<&mut BitWriter<W>>,
) -> Result<ShotCounts> {
    let schedule = Schedule {
        state,
        slots,
        written: std::sync::atomic::AtomicU64::new(0),
        awaited: std::sync::atomic::AtomicU64::new(u64::MAX),
        needed: std::sync::atomic::AtomicU64::new(0),
        failed: std::sync::atomic::AtomicBool::new(false),
        error: std::sync::Mutex::new(None),
        writer: std::thread::current(),
    };
    let queued = std::sync::atomic::AtomicU64::new(0);
    let finished = std::sync::atomic::AtomicBool::new(false);
    let mut counts = ShotCounts::default();
    std::thread::scope(|threads| {
        let (sender, batches) = std::sync::mpsc::sync_channel(64);
        std::thread::Builder::new()
            .name("deq-sample-read".into())
            .spawn_scoped(threads, move || read_instructions(stream, &sender))
            .expect("cannot start the program reader");
        let schedule = &schedule;
        let (queued, finished) = (&queued, &finished);
        let planner = std::thread::Builder::new()
            .name("deq-sample-plan".into())
            .spawn_scoped(threads, move || {
                let mut dispatcher = Dispatcher {
                    outputs: HashMap::new(),
                    retained: HashMap::new(),
                    position: 0,
                    readouts: 0,
                    prerequisites: vec![],
                    remote_readouts: vec![],
                    ready: vec![],
                };
                pool.in_place_scope_fifo(|scope| {
                    'read: for batch in batches {
                        let batch = match batch {
                            Ok(batch) => batch,
                            Err(error) => {
                                schedule.fail(error);
                                break;
                            }
                        };
                        let indices: Vec<usize> = (0..batch.ends.len()).collect();
                        for group in indices.chunks(READY_GROUP) {
                            for &index in group {
                                match dispatcher.dispatch(schedule, scope, &batch, index) {
                                    Ok(true) => {}
                                    Ok(false) => break 'read,
                                    Err(error) => {
                                        schedule.fail(error);
                                        break 'read;
                                    }
                                }
                            }
                            dispatcher.flush(schedule, scope);
                        }
                        queued.store(dispatcher.position, std::sync::atomic::Ordering::Release);
                    }
                    dispatcher.flush(schedule, scope);
                });
                queued.store(dispatcher.position, std::sync::atomic::Ordering::Release);
                finished.store(true, std::sync::atomic::Ordering::Release);
                schedule.writer.unpark();
                dispatcher.readouts
            })
            .expect("cannot start the sample dispatcher");
        let dispatcher = planner.thread().clone();
        let mut next = 0;
        loop {
            let written = {
                let mut slot = schedule.slot(next).state.lock().unwrap();
                if slot.position == next && slot.ready {
                    slot.ready = false;
                    let result = writer.write_words(&slot.words, slot.bits).and_then(|()| {
                        if let Some(lw) = loss_writer.as_deref_mut() {
                            lw.write_words(&slot.loss_words, slot.bits)
                        } else {
                            Ok(())
                        }
                    });
                    Some(result.map(|()| slot.bits))
                } else {
                    None
                }
            };
            match written {
                Some(Ok(bits)) => {
                    counts.measurements += bits as u64;
                    next += 1;
                    schedule.record_written(next, &dispatcher);
                    continue;
                }
                Some(Err(error)) => {
                    schedule.fail(error);
                    break;
                }
                None => {}
            }
            if schedule.failed() {
                break;
            }
            let finished = || finished.load(std::sync::atomic::Ordering::Acquire);
            if finished() && next == queued.load(std::sync::atomic::Ordering::Acquire) {
                break;
            }
            schedule.wait_ready(next, || finished() || schedule.failed());
        }
        dispatcher.unpark();
        counts.gadgets = next;
        counts.readouts = planner.join().expect("the sample dispatcher panicked");
    });
    if let Some(error) = schedule.error.into_inner().unwrap() {
        return Err(error);
    }
    Ok(counts)
}

/// Whether a sample path selects gzip compression (a `.gz` extension).
#[must_use]
pub fn is_compressed_sample_path(path: &Path) -> bool {
    path.extension().is_some_and(|extension| extension == "gz")
}

/// The error for gzip input or output in a build without the `simulator` feature.
#[cfg(not(feature = "simulator"))]
const GZIP_UNSUPPORTED: &str = "gzip-compressed files require deq-runtime's `simulator` feature";

/// Bytes handed to the compression thread at a time.
#[cfg(feature = "simulator")]
const COMPRESSION_BLOCK: usize = 4 << 20;

/// A writer that gzip-compresses blocks on background threads, so compression
/// overlaps sampling. Each block becomes one gzip member, written in order;
/// concatenated members form one gzip stream, independent of the thread count.
#[cfg(feature = "simulator")]
struct CompressingWriter {
    buffer: Vec<u8>,
    sender: Option<std::sync::mpsc::SyncSender<(u64, Vec<u8>)>>,
    sent: u64,
    workers: Vec<std::thread::JoinHandle<std::io::Result<()>>>,
    file_writer: Option<std::thread::JoinHandle<std::io::Result<()>>>,
}

#[cfg(feature = "simulator")]
impl CompressingWriter {
    fn new(file: std::fs::File, threads: usize) -> std::io::Result<Self> {
        let threads = threads.max(1);
        let (sender, blocks) = std::sync::mpsc::sync_channel::<(u64, Vec<u8>)>(2 * threads);
        let blocks = std::sync::Arc::new(std::sync::Mutex::new(blocks));
        let (compressed_sender, compressed) = std::sync::mpsc::sync_channel::<(u64, Vec<u8>)>(2 * threads);
        let file_writer = std::thread::Builder::new().name("deq-sample-file".into()).spawn(move || {
            let mut file = BufWriter::with_capacity(1 << 20, file);
            let mut pending = std::collections::BTreeMap::new();
            let mut next = 0;
            for (index, block) in compressed {
                pending.insert(index, block);
                while let Some(block) = pending.remove(&next) {
                    file.write_all(&block)?;
                    next += 1;
                }
            }
            if !pending.is_empty() {
                return Err(std::io::Error::other("a compression thread stopped"));
            }
            file.flush()
        })?;
        let workers = (0..threads)
            .map(|index| {
                let blocks = std::sync::Arc::clone(&blocks);
                let compressed_sender = compressed_sender.clone();
                std::thread::Builder::new()
                    .name(format!("deq-sample-gzip-{index}"))
                    .spawn(move || {
                        loop {
                            let Ok((index, block)) = blocks.lock().unwrap().recv() else {
                                return Ok(());
                            };
                            let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::new(6));
                            encoder.write_all(&block)?;
                            if compressed_sender.send((index, encoder.finish()?)).is_err() {
                                return Err(std::io::Error::other("the sample file writer stopped"));
                            }
                        }
                    })
            })
            .collect::<std::io::Result<_>>()?;
        Ok(Self {
            buffer: Vec::with_capacity(COMPRESSION_BLOCK),
            sender: Some(sender),
            sent: 0,
            workers,
            file_writer: Some(file_writer),
        })
    }

    fn send_block(&mut self) -> std::io::Result<()> {
        if self.buffer.is_empty() {
            return Ok(());
        }
        let block = std::mem::replace(&mut self.buffer, Vec::with_capacity(COMPRESSION_BLOCK));
        if self
            .sender
            .as_ref()
            .is_some_and(|sender| sender.send((self.sent, block)).is_ok())
        {
            self.sent += 1;
            Ok(())
        } else {
            self.join().and(Err(std::io::Error::other("the compression threads stopped")))
        }
    }

    fn join(&mut self) -> std::io::Result<()> {
        self.sender = None;
        let mut result = Ok(());
        for worker in self.workers.drain(..) {
            let joined = worker
                .join()
                .unwrap_or_else(|_| Err(std::io::Error::other("a compression thread panicked")));
            result = result.and(joined);
        }
        if let Some(file_writer) = self.file_writer.take() {
            let joined = file_writer
                .join()
                .unwrap_or_else(|_| Err(std::io::Error::other("the sample file writer panicked")));
            result = result.and(joined);
        }
        result
    }
}

#[cfg(feature = "simulator")]
impl Write for CompressingWriter {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        self.buffer.extend_from_slice(data);
        if self.buffer.len() >= COMPRESSION_BLOCK {
            self.send_block()?;
        }
        Ok(data.len())
    }

    /// Compress everything written so far and wait until it reaches the file.
    fn flush(&mut self) -> std::io::Result<()> {
        self.send_block()?;
        self.join()
    }
}

#[cfg(feature = "simulator")]
impl Drop for CompressingWriter {
    /// Compress and write what is buffered, like [`BufWriter`], ignoring errors.
    fn drop(&mut self) {
        let _ = self.flush();
    }
}

/// Create a sample file, gzip-compressed when its name ends in `.gz`.
///
/// # Errors
/// Returns an error if the file or the compression thread cannot be created,
/// or for a `.gz` name without the `simulator` feature.
pub fn create_sample_file(path: &Path) -> std::io::Result<Box<dyn Write + Send>> {
    create_sample_file_with_threads(path, 1)
}

/// Create a sample file like [`create_sample_file`], compressing on `threads` threads.
///
/// # Errors
/// Returns an error if the file cannot be created, or for a `.gz` name without
/// the `simulator` feature.
pub fn create_sample_file_with_threads(path: &Path, threads: usize) -> std::io::Result<Box<dyn Write + Send>> {
    #[cfg(not(feature = "simulator"))]
    let _ = threads;
    if is_compressed_sample_path(path) {
        #[cfg(feature = "simulator")]
        return Ok(Box::new(CompressingWriter::new(std::fs::File::create(path)?, threads)?));
        #[cfg(not(feature = "simulator"))]
        return Err(std::io::Error::new(std::io::ErrorKind::Unsupported, GZIP_UNSUPPORTED));
    }
    Ok(Box::new(BufWriter::with_capacity(1 << 20, std::fs::File::create(path)?)))
}

/// Open a sample file (or FIFO) for sequential reading, decompressing when its
/// name ends in `.gz`.
///
/// # Errors
/// Returns an error if the file cannot be opened, or for a `.gz` name without
/// the `simulator` feature.
pub fn open_sample_file(path: &Path) -> std::io::Result<Box<dyn Read + Send>> {
    if is_compressed_sample_path(path) {
        #[cfg(feature = "simulator")]
        return Ok(Box::new(flate2::read::MultiGzDecoder::new(
            std::io::BufReader::with_capacity(1 << 20, std::fs::File::open(path)?),
        )));
        #[cfg(not(feature = "simulator"))]
        return Err(std::io::Error::new(std::io::ErrorKind::Unsupported, GZIP_UNSUPPORTED));
    }
    Ok(Box::new(std::fs::File::open(path)?))
}

// ---------------------------------------------------------------------------
// Streaming reader
// ---------------------------------------------------------------------------

/// Open a `.deq.jit` file for sequential reading, plain or gzip-compressed
/// (see [`crate::misc::program_stream::open_library_file`]).
///
/// # Errors
///
/// Returns an error when the file cannot be opened or read, or for gzip input
/// without the `simulator` feature.
pub fn open_jit_file(path: impl AsRef<Path>) -> Result<Box<dyn Read + Send>> {
    Ok(crate::misc::program_stream::open_library_file(path)?)
}

/// Read and decode a whole `.deq.jit` file, plain or gzip-compressed.
///
/// # Errors
///
/// Returns an error for unreadable or malformed files.
pub fn read_jit_library(path: impl AsRef<Path>) -> Result<jit::JitLibrary> {
    let mut bytes = vec![];
    open_jit_file(path)?.read_to_end(&mut bytes)?;
    Ok(jit::JitLibrary::decode(bytes.as_slice())?)
}

/// Read only the gadget and port types of a `.deq.jit` file, leaving the program unread.
///
/// # Errors
///
/// Returns an error for unreadable or malformed files.
pub fn read_library_types(path: impl AsRef<Path>) -> Result<jit::JitLibrary> {
    let stream = JitProgramStream::new(open_jit_file(path)?)?;
    Ok(jit::JitLibrary {
        gadget_types: stream.gadget_types,
        port_types: stream.port_types,
        ..Default::default()
    })
}

/// Read a serialized `JitLibrary` one program entry at a time.
///
/// Gadget and port types must precede the program, as in every protobuf
/// encoder's field-number order; library metadata is skipped.
pub struct JitProgramStream<R: Read> {
    reader: R,
    pub gadget_types: Vec<jit::JitGadgetType>,
    pub port_types: Vec<jit::JitPortType>,
    buffer: Vec<u8>,
    pending: bool,
}

impl<R: Read> JitProgramStream<R> {
    /// Read the library header up to the first program entry.
    ///
    /// # Errors
    ///
    /// Returns an error when the input is not a valid `JitLibrary` encoding.
    pub fn new(reader: R) -> Result<Self> {
        let mut stream = Self {
            reader,
            gadget_types: vec![],
            port_types: vec![],
            buffer: vec![],
            pending: false,
        };
        while let Some(field) = read_field(&mut stream.reader, &mut stream.buffer)? {
            match field {
                JitLibrary::GADGET_TYPES_FIELD => stream
                    .gadget_types
                    .push(jit::JitGadgetType::decode(stream.buffer.as_slice())?),
                JitLibrary::PORT_TYPES_FIELD => stream.port_types.push(jit::JitPortType::decode(stream.buffer.as_slice())?),
                JitLibrary::PROGRAM_FIELD => {
                    stream.pending = true;
                    break;
                }
                _ => {}
            }
        }
        Ok(stream)
    }

    /// Return the next serialized `JitInstruction`, or `None` at the end of the library.
    ///
    /// # Errors
    ///
    /// Returns an error for malformed input or types that follow program entries.
    pub fn next_instruction(&mut self) -> Result<Option<&[u8]>> {
        if std::mem::take(&mut self.pending) {
            return Ok(Some(&self.buffer));
        }
        while let Some(field) = read_field(&mut self.reader, &mut self.buffer)? {
            match field {
                JitLibrary::PROGRAM_FIELD => return Ok(Some(&self.buffer)),
                JitLibrary::GADGET_TYPES_FIELD | JitLibrary::PORT_TYPES_FIELD => {
                    return invalid("JitLibrary gadget or port types must precede the program for streaming");
                }
                _ => {}
            }
        }
        Ok(None)
    }
}

fn truncated() -> JitSampleError {
    JitSampleError::Io(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "truncated .deq.jit"))
}

/// The fields of `deq.jit.JitInstruction` needed for sampling; others are skipped.
#[derive(Clone, PartialEq, ::prost::Message)]
pub struct StreamedInstruction {
    #[prost(message, optional, tag = "1")]
    pub gadget: Option<StreamedGadget>,
    #[prost(message, optional, tag = "2")]
    pub probability_modifier: Option<bin::ProbabilityModifier>,
}

/// The fields of `deq.bin.Gadget` needed for sampling; metadata stays encoded.
#[derive(Clone, PartialEq, ::prost::Message)]
pub struct StreamedGadget {
    #[prost(uint64, tag = "1")]
    pub gtype: u64,
    #[prost(message, repeated, tag = "3")]
    pub connectors: Vec<bin::gadget::Connector>,
    #[prost(uint64, tag = "5")]
    pub gid: u64,
    #[prost(message, optional, tag = "6")]
    pub modifier: Option<bin::GadgetModifier>,
    #[prost(uint64, tag = "7")]
    pub expected_remote_references: u64,
    #[prost(bytes = "vec", tag = "8")]
    pub metadata: Vec<u8>,
}

// ---------------------------------------------------------------------------
// Library preprocessing
// ---------------------------------------------------------------------------

/// Rows of a GF(2) matrix as sorted column lists.
#[derive(Clone, Debug, Default)]
struct SparseRows {
    rows: Vec<Vec<u32>>,
    columns: usize,
}

impl SparseRows {
    fn new(matrix: Option<&util::BitMatrix>, rows: usize, columns: usize, name: &str) -> Result<Self> {
        let mut result = Self {
            rows: vec![vec![]; rows],
            columns,
        };
        if let Some(matrix) = matrix {
            if matrix.i.is_empty() && matrix.rows == 0 && matrix.cols == 0 {
                return Ok(result);
            }
            if matrix.rows as usize != rows || matrix.cols as usize != columns {
                return invalid(format!(
                    "{name} is {}x{}, expected {rows}x{columns}",
                    matrix.rows, matrix.cols
                ));
            }
            result.toggle(matrix)?;
        }
        Ok(result)
    }

    fn toggle(&mut self, matrix: &util::BitMatrix) -> Result<()> {
        if matrix.i.len() != matrix.j.len() {
            return invalid("sparse bit matrix has mismatched coordinates");
        }
        for (&row, &column) in matrix.i.iter().zip(&matrix.j) {
            let (row, column) = (row as usize, column as usize);
            if row >= self.rows.len() || column >= self.columns {
                return invalid("sparse bit matrix entry is out of range");
            }
            let entries = &mut self.rows[row];
            match entries.binary_search(&(column as u32)) {
                Ok(position) => {
                    entries.remove(position);
                }
                Err(position) => entries.insert(position, column as u32),
            }
        }
        Ok(())
    }

    fn modified(&self, modifier: Option<&bin::BitMatrixModifier>) -> Result<Option<Self>> {
        let Some(modifier) = modifier else {
            return Ok(None);
        };
        let mut result = self.clone();
        if let Some(toggle) = &modifier.toggle {
            result.toggle(toggle)?;
        }
        if let Some(overwrite) = &modifier.overwrite {
            result = Self::new(Some(overwrite), self.rows.len(), self.columns, "overwritten matrix")?;
        }
        Ok(Some(result))
    }

    /// The map from the columns to the rows, at packed positions.
    fn compile(&self, row: impl Fn(usize) -> usize, column: impl Fn(usize) -> usize) -> linear::BitMap {
        let mut terms = vec![];
        for (index, columns) in self.rows.iter().enumerate() {
            terms.extend(columns.iter().map(|&other| (row(index), column(other as usize))));
        }
        linear::BitMap::new(terms)
    }

    fn row_parity(&self, row: usize, value: impl Fn(usize) -> u8) -> u8 {
        self.rows[row]
            .iter()
            .fold(0, |parity, &column| parity ^ value(column as usize))
    }
}

#[derive(Clone, Debug, Default)]
struct CheckTerms {
    local: Vec<u32>,
    inputs: Vec<u32>,
    flipped: u8,
}

#[derive(Clone, Debug, Default)]
struct ErrorEffect {
    finished: Vec<u32>,
    unfinished: Vec<u32>,
    readouts: Vec<u32>,
    residual: Vec<u32>,
}

impl ErrorEffect {
    /// Visit the bits of [`WordPlan`]'s state that this effect toggles.
    fn toggles(&self, layout: &Layout, visit: impl FnMut(usize)) {
        let checks = self.finished.iter().map(|&check| check as usize);
        let readouts = self.readouts.iter().map(|&readout| layout.finished + readout as usize);
        let outputs = self.unfinished.iter().map(|&check| layout.outputs[check as usize]);
        let residual = self.residual.iter().map(|&row| layout.observables[row as usize]);
        checks.chain(readouts).chain(outputs).chain(residual).for_each(visit);
    }
}

/// One fault: a single independent row, or mutually exclusive linked rows.
#[derive(Clone, Debug)]
struct Event {
    members: Vec<u32>,
    cumulative: Vec<f64>,
    total: f64,
}

/// How to pick the error of an event that fires, without a visit to the [`Event`].
#[derive(Clone, Copy)]
enum Choice {
    Single(u32),
    /// Consecutive errors from `first` on, with the cumulative probabilities of a [`TypePlan::shapes`].
    Consecutive {
        first: u32,
        shape: u32,
    },
    /// The members of an event.
    Event(u32),
}

/// Back-substitution program for local measurements.
///
/// Constraint `k < finished.len()` is finished check `k`; the rest are
/// readouts. Measurement `j` is either random or the pivot of one reduced
/// constraint, `m[j] = rhs(combination) ^ m[others]`, where every other
/// measurement precedes `j`.
#[derive(Clone, Debug, Default)]
struct SolvePlan {
    pivot: Vec<bool>,
    others_end: Vec<u32>,
    combination_end: Vec<u32>,
    others: Vec<u32>,
    combinations: Vec<u32>,
    /// Constraint combinations that must have even parity.
    dependencies: Vec<Vec<u32>>,
}

/// Where [`WordPlan`] keeps each bit. Every port starts at a new word.
///
/// The state holds the right-hand sides of the constraints (finished checks, then readouts), then every
/// output port's stabilizer values, then every output port's observables.
struct Layout {
    finished: usize,
    words: usize,
    /// The first word of output stabilizer values, and of output observables.
    outputs_start: usize,
    observables_start: usize,
    outputs: Vec<usize>,
    observables: Vec<usize>,
    /// Positions among the packed input stabilizer values.
    inputs: Vec<usize>,
    /// Positions among the packed input observables, followed by the position of the constant 1.
    input_observables: Vec<usize>,
}

impl Layout {
    /// The layout for `finished` checks, `readouts`, and the `(stabilizers, observables)` of every port.
    fn new(finished: usize, readouts: usize, inputs: &[(usize, usize)], outputs: &[(usize, usize)]) -> Self {
        /// The position of every bit of consecutive ports, from `word` on, and the first word after them.
        fn aligned(sizes: impl Iterator<Item = usize>, mut word: usize) -> (Vec<usize>, usize) {
            let mut bits = vec![];
            for size in sizes {
                bits.extend((0..size).map(|bit| word * 64 + bit));
                word += size.div_ceil(64);
            }
            (bits, word)
        }
        let outputs_start = (finished + readouts).div_ceil(64);
        let (output_bits, observables_start) = aligned(outputs.iter().map(|port| port.0), outputs_start);
        let (observables, words) = aligned(outputs.iter().map(|port| port.1), observables_start);
        let (mut input_observables, one) = aligned(inputs.iter().map(|port| port.1), 0);
        input_observables.push(one * 64);
        Self {
            finished,
            words,
            outputs_start,
            observables_start,
            outputs: output_bits,
            observables,
            inputs: aligned(inputs.iter().map(|port| port.0), 0).0,
            input_observables,
        }
    }
}

/// A gadget type's sampling rule on packed bits.
///
/// The state starts from `constants`, errors toggle single bits of it, and the maps add everything else.
struct WordPlan {
    layout: Layout,
    constants: Vec<u64>,
    /// Input stabilizer values to finished checks, and to output stabilizer values.
    inputs_to_state: linear::BitMap,
    /// Constraints to the measurements they determine.
    state_to_measured: linear::BitMap,
    /// Free bits, in measurement order, to measurements.
    free_to_measured: linear::BitMap,
    free_bits: usize,
    /// Measurements to later measurements.
    measured_to_measured: linear::BitMap,
    /// Measurements to output stabilizer values.
    measured_to_state: linear::BitMap,
    /// The gadget type's matrices, when no modifier changes them.
    correction_propagation: linear::BitMap,
    readout_propagation: linear::BitMap,
    logical_correction: linear::BitMap,
    physical_correction: linear::BitMap,
    /// Distinct error footprints: a length, then the bits of `state` to toggle.
    footprints: Vec<u32>,
    /// Where each error's footprint starts in `footprints`.
    footprint_of_error: Vec<u32>,
}

impl WordPlan {
    #[allow(clippy::cast_possible_truncation, reason = "indices are stored as u32 throughout the plan")]
    fn new(
        layout: Layout,
        finished: &[CheckTerms],
        unfinished: &[CheckTerms],
        solve: &SolvePlan,
        errors: &[ErrorEffect],
        [
            correction_propagation,
            readout_propagation,
            logical_correction,
            physical_correction,
        ]: [&SparseRows; 4],
    ) -> Self {
        let mut constants = vec![0; layout.words];
        let checks = finished
            .iter()
            .enumerate()
            .chain(layout.outputs.iter().copied().zip(unfinished));
        let mut input_terms = vec![];
        for (position, check) in checks {
            if check.flipped != 0 {
                linear::toggle(&mut constants, position);
            }
            input_terms.extend(check.inputs.iter().map(|&input| (position, layout.inputs[input as usize])));
        }
        let (mut constraint_terms, mut free_terms) = (vec![], vec![]);
        // Measurements grouped by the length of the longest chain of measurements they depend on.
        let mut depths = vec![0_usize; solve.pivot.len()];
        let mut stages: Vec<Vec<(usize, usize)>> = vec![];
        let (mut others_start, mut combination_start) = (0, 0);
        for measurement in 0..solve.pivot.len() {
            let others = &solve.others[others_start..solve.others_end[measurement] as usize];
            let combination = &solve.combinations[combination_start..solve.combination_end[measurement] as usize];
            others_start += others.len();
            combination_start += combination.len();
            if !solve.pivot[measurement] {
                free_terms.push((measurement, free_terms.len()));
                continue;
            }
            constraint_terms.extend(combination.iter().map(|&constraint| (measurement, constraint as usize)));
            let depth = others.iter().map(|&other| depths[other as usize] + 1).max().unwrap_or(0);
            depths[measurement] = depth;
            if depth > stages.len() {
                stages.resize(depth, vec![]);
            }
            if depth > 0 {
                stages[depth - 1].extend(others.iter().map(|&other| (measurement, other as usize)));
            }
        }
        let mut measured_to_measured = linear::BitMap::default();
        for stage in stages {
            measured_to_measured.then(linear::BitMap::new(stage));
        }
        let mut plan = Self {
            constants,
            inputs_to_state: linear::BitMap::new(input_terms),
            state_to_measured: linear::BitMap::new(constraint_terms),
            free_bits: free_terms.len(),
            free_to_measured: linear::BitMap::new(free_terms),
            measured_to_measured,
            measured_to_state: linear::BitMap::new(
                layout
                    .outputs
                    .iter()
                    .zip(unfinished)
                    .flat_map(|(&position, check)| check.local.iter().map(move |&local| (position, local as usize))),
            ),
            correction_propagation: correction_propagation
                .compile(|row| layout.observables[row], |column| layout.input_observables[column]),
            readout_propagation: readout_propagation
                .compile(|readout| layout.finished + readout, |column| layout.input_observables[column]),
            logical_correction: logical_correction.compile(|row| layout.observables[row], |readout| readout),
            physical_correction: physical_correction.compile(|row| layout.observables[row], |measurement| measurement),
            footprints: vec![],
            footprint_of_error: Vec::with_capacity(errors.len()),
            layout,
        };
        // Most errors of a noisy circuit share their footprint with others.
        let mut known: HashMap<Vec<u32>, u32> = HashMap::new();
        for effect in errors {
            let mut bits = vec![];
            effect.toggles(&plan.layout, |bit| bits.push(bit as u32));
            let start = *known.entry(bits).or_insert_with_key(|bits| {
                let start = plan.footprints.len() as u32;
                plan.footprints.push(bits.len() as u32);
                plan.footprints.extend(bits);
                start
            });
            plan.footprint_of_error.push(start);
        }
        plan
    }

    /// Toggle the bits that errors flip. `ranges` is a buffer.
    fn apply_errors(&self, errors: &[u32], ranges: &mut Vec<(u32, u32)>, state: &mut [u64]) {
        // Most footprints are not in the cache; finding all of them first lets their loads overlap.
        ranges.clear();
        ranges.extend(errors.iter().map(|&error| {
            let start = self.footprint_of_error[error as usize];
            (start + 1, start + 1 + self.footprints[start as usize])
        }));
        for &(start, end) in &*ranges {
            for &bit in &self.footprints[start as usize..end as usize] {
                linear::toggle(state, bit as usize);
            }
        }
    }

    /// Whether errors flipped any finished check, before the maps are applied.
    fn flips_a_check(&self, state: &[u64]) -> bool {
        let finished = self.layout.finished;
        let flips = |word: usize| state[word] ^ self.constants[word];
        let rest = finished % 64;
        (0..finished / 64).any(|word| flips(word) != 0) || (rest > 0 && flips(finished / 64) & ((1 << rest) - 1) != 0)
    }
}

struct BitRow(Vec<u64>);

impl BitRow {
    fn new(bits: usize) -> Self {
        Self(vec![0; bits.div_ceil(64)])
    }
    fn set(&mut self, index: usize) {
        self.0[index / 64] |= 1 << (index & 63);
    }
    fn get(&self, index: usize) -> bool {
        self.0[index / 64] >> (index & 63) & 1 != 0
    }
    fn xor(&mut self, other: &Self) {
        for (word, other) in self.0.iter_mut().zip(&other.0) {
            *word ^= other;
        }
    }
    fn count(&self) -> u32 {
        self.0.iter().map(|word| word.count_ones()).sum()
    }
    fn ones(&self) -> impl Iterator<Item = usize> + '_ {
        self.0.iter().enumerate().flat_map(|(index, &word)| {
            (0..64)
                .filter(move |bit| word >> bit & 1 != 0)
                .map(move |bit| index * 64 + bit)
        })
    }
}

impl SolvePlan {
    fn new(measurements: usize, constraints: &[Vec<u32>]) -> Self {
        let mut rows: Vec<(BitRow, BitRow)> = constraints
            .iter()
            .enumerate()
            .map(|(index, local)| {
                let mut variables = BitRow::new(measurements);
                for &column in local {
                    variables.set(column as usize);
                }
                let mut combination = BitRow::new(constraints.len());
                combination.set(index);
                (variables, combination)
            })
            .collect();
        let mut used = vec![false; rows.len()];
        let mut pivot_row = vec![usize::MAX; measurements];
        for column in (0..measurements).rev() {
            let Some(chosen) = (0..rows.len())
                .filter(|&row| !used[row] && rows[row].0.get(column))
                .min_by_key(|&row| rows[row].0.count())
            else {
                continue;
            };
            used[chosen] = true;
            pivot_row[column] = chosen;
            let (pivot_variables, pivot_combination) = {
                let (variables, combination) = &rows[chosen];
                (BitRow(variables.0.clone()), BitRow(combination.0.clone()))
            };
            for row in 0..rows.len() {
                if !used[row] && rows[row].0.get(column) {
                    rows[row].0.xor(&pivot_variables);
                    rows[row].1.xor(&pivot_combination);
                }
            }
        }
        let mut plan = Self::default();
        for (column, &row) in pivot_row.iter().enumerate() {
            plan.pivot.push(row != usize::MAX);
            if row != usize::MAX {
                let (variables, combination) = &rows[row];
                plan.others
                    .extend(variables.ones().filter(|&other| other != column).map(|other| other as u32));
                plan.combinations.extend(combination.ones().map(|index| index as u32));
            }
            plan.others_end.push(plan.others.len() as u32);
            plan.combination_end.push(plan.combinations.len() as u32);
        }
        for (row, (_, combination)) in rows.iter().enumerate() {
            if !used[row] {
                plan.dependencies.push(combination.ones().map(|index| index as u32).collect());
            }
        }
        plan
    }
}

struct LossNodePlan {
    probability: f64,
    source_errors: Vec<u32>,
    continuation_errors: Vec<u32>,
    child_losses: Vec<u32>,
    child_output_qubits: Vec<u32>,
    loss_measurements: Vec<u32>,
}

struct InputLossPlan {
    continuation_errors: Vec<u32>,
    child_losses: Vec<u32>,
    child_output_qubits: Vec<u32>,
    loss_measurements: Vec<u32>,
}

#[derive(Clone, Copy, Debug)]
enum LossEventMember {
    Error(u32),
    Loss { loss_index: u32, co_pauli: Option<u32> },
}

/// One loss-bearing fault: an independent loss node, a mixed Pauli+loss branch,
/// or a mutually exclusive chain spanning loss nodes and/or Pauli error rows.
#[derive(Clone, Debug)]
struct LossEvent {
    members: Vec<LossEventMember>,
    cumulative: Vec<f64>,
    total: f64,
}

struct LossPlan {
    nodes: Vec<LossNodePlan>,
    inputs: Vec<InputLossPlan>,
    events: Vec<LossEvent>,
    /// Whether any `LossEvent` contains a `LossEventMember::Error` branch.
    has_pauli_members: bool,
    /// `(global probability class, loss event indices)` pairs.
    classes: Vec<(usize, Vec<u32>)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChainNode {
    Error(usize),
    Loss(usize),
}

impl fmt::Display for ChainNode {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Error(index) => write!(formatter, "error {index}"),
            Self::Loss(index) => write!(formatter, "loss {index}"),
        }
    }
}

fn parse_metadata_index(
    value: &prost_types::Value,
    limit: usize,
    description: &str,
    context: &impl Fn(String) -> JitSampleError,
) -> Result<usize> {
    let Some(prost_types::value::Kind::NumberValue(number)) = value.kind else {
        return Err(context(format!("{description} must be a non-negative integer")));
    };
    if number.fract() != 0.0 || number < 0.0 || number >= limit as f64 {
        return Err(context(format!("{description} out of range 0..{limit}")));
    }
    Ok(number as usize)
}

fn parse_co_link(
    metadata: Option<&prost_types::Struct>,
    source: ChainNode,
    num_errors: usize,
    num_losses: usize,
    context: &impl Fn(String) -> JitSampleError,
) -> Result<Option<ChainNode>> {
    let Some(link) = metadata.and_then(|m| m.fields.get(EXCLUSIVE_LINK_KEY)) else {
        return Ok(None);
    };
    let (ChainNode::Error(src_idx) | ChainNode::Loss(src_idx)) = source;
    let target = match &link.kind {
        Some(prost_types::value::Kind::NumberValue(number)) => {
            let limit = match source {
                ChainNode::Error(_) => num_errors,
                ChainNode::Loss(_) => num_losses,
            };
            if number.fract() != 0.0 || *number <= src_idx as f64 || *number >= limit as f64 {
                return Err(context(format!("{source} must link forward to an existing entry")));
            }
            let target = *number as usize;
            match source {
                ChainNode::Error(_) => ChainNode::Error(target),
                ChainNode::Loss(_) => ChainNode::Loss(target),
            }
        }
        Some(prost_types::value::Kind::StringValue(text)) => {
            let mut chars = text.chars();
            let prefix = chars.next();
            let rest = chars.as_str();
            let parsed = rest
                .parse::<usize>()
                .ok()
                .filter(|_| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()));
            match (prefix, parsed) {
                (Some('E'), Some(target)) if target < num_errors => {
                    if matches!(source, ChainNode::Error(i) if target <= i) {
                        return Err(context(format!("{source} must link forward")));
                    }
                    ChainNode::Error(target)
                }
                (Some('L'), Some(target)) if target < num_losses => {
                    if matches!(source, ChainNode::Loss(i) if target <= i) {
                        return Err(context(format!("{source} must link forward")));
                    }
                    ChainNode::Loss(target)
                }
                _ => {
                    return Err(context(format!("{source} has an invalid \"co\" link {text:?}")));
                }
            }
        }
        _ => {
            return Err(context(format!(
                "{source} has a \"co\" link that is neither a number nor a string"
            )));
        }
    };
    Ok(Some(target))
}

struct TypePlan {
    name: String,
    num_measurements: usize,
    num_readouts: usize,
    /// `(stabilizers, observables)` of every input and output port.
    inputs: Vec<(usize, usize)>,
    outputs: Vec<(usize, usize)>,
    num_input_qubits: usize,
    output_qubits: Vec<usize>,
    num_output_observables: usize,
    num_output_qubits: usize,
    finished: Vec<CheckTerms>,
    unfinished: Vec<CheckTerms>,
    /// Constraint combinations that must have even parity.
    dependencies: Vec<Vec<u32>>,
    words: WordPlan,
    correction_propagation: SparseRows,
    readout_propagation: SparseRows,
    logical_correction: SparseRows,
    physical_correction: SparseRows,
    errors: Vec<ErrorEffect>,
    clifford_proxy: Option<clifford_proxy::CliffordProxy>,
    error_probabilities: Vec<f64>,
    events: Vec<Event>,
    /// `(global class, choices)` pairs, one choice for each event of the class.
    classes: Vec<(usize, Vec<Choice>)>,
    /// The distinct cumulative probabilities of events with consecutive members.
    shapes: Vec<Vec<f64>>,
    /// Optional compiled Pauli-envelope loss model for approximate loss sampling.
    loss: Option<LossPlan>,
}

struct SamplerLibrary {
    types: HashMap<u64, TypePlan>,
    /// `ln(1 - p)` for each probability class.
    class_log_complements: Vec<f64>,
    /// Whether any gadget type in the library carries a `LossModel`.
    has_loss: bool,
}

struct PortShape {
    stabilizers: usize,
    observables: usize,
    qubits: usize,
}

impl SamplerLibrary {
    fn new(gadget_types: &[jit::JitGadgetType], port_types: &[jit::JitPortType]) -> Result<Self> {
        let ports: HashMap<u64, PortShape> = port_types
            .iter()
            .map(|port| {
                let base = port
                    .base
                    .as_ref()
                    .ok_or_else(|| JitSampleError::Invalid("port type without base".into()))?;
                Ok((
                    base.ptype,
                    PortShape {
                        stabilizers: port.stabilizers.len(),
                        observables: base.observables.len(),
                        qubits: usize::try_from(base.n)
                            .map_err(|_| JitSampleError::Invalid("port qubit count exceeds usize".into()))?,
                    },
                ))
            })
            .collect::<Result<_>>()?;
        let mut classes: HashMap<u64, usize> = HashMap::new();
        let mut class_log_complements = vec![];
        let mut types = HashMap::new();
        let mut has_loss = false;
        for gadget_type in gadget_types {
            let mut plan = TypePlan::new(gadget_type, &ports)?;
            let mut by_class: HashMap<usize, Vec<Choice>> = HashMap::new();
            let mut shapes: HashMap<Vec<u64>, u32> = HashMap::new();
            for (index, event) in plan.events.iter().enumerate() {
                let class = *classes.entry(event.total.to_bits()).or_insert_with(|| {
                    class_log_complements.push((-event.total).ln_1p());
                    class_log_complements.len() - 1
                });
                let first = event.members[0];
                let is_consecutive = event.members.iter().zip(first..).all(|(&member, next)| member == next);
                let choice = if event.members.len() == 1 {
                    Choice::Single(first)
                } else if is_consecutive {
                    let bits = event.cumulative.iter().map(|cumulative| cumulative.to_bits());
                    let shape = *shapes.entry(bits.collect()).or_insert_with(|| {
                        plan.shapes.push(event.cumulative.clone());
                        plan.shapes.len() as u32 - 1
                    });
                    Choice::Consecutive { first, shape }
                } else {
                    Choice::Event(index as u32)
                };
                by_class.entry(class).or_default().push(choice);
            }
            plan.classes = by_class.into_iter().collect();
            plan.classes.sort_unstable_by_key(|(class, _)| *class);
            if let Some(loss_plan) = plan.loss.as_mut() {
                has_loss = true;
                let mut loss_by_class: HashMap<usize, Vec<u32>> = HashMap::new();
                for (index, event) in loss_plan.events.iter().enumerate() {
                    let class = *classes.entry(event.total.to_bits()).or_insert_with(|| {
                        class_log_complements.push((-event.total).ln_1p());
                        class_log_complements.len() - 1
                    });
                    loss_by_class.entry(class).or_default().push(index as u32);
                }
                loss_plan.classes = loss_by_class.into_iter().collect();
                loss_plan.classes.sort_unstable_by_key(|(class, _)| *class);
            }
            let gtype = gadget_type.base.as_ref().unwrap().gtype;
            if types.insert(gtype, plan).is_some() {
                return invalid(format!("duplicate gadget type {gtype}"));
            }
        }
        Ok(Self {
            types,
            class_log_complements,
            has_loss,
        })
    }
}

impl TypePlan {
    fn new(gadget_type: &jit::JitGadgetType, ports: &HashMap<u64, PortShape>) -> Result<Self> {
        let base = gadget_type
            .base
            .as_ref()
            .ok_or_else(|| JitSampleError::Invalid("gadget type without base".into()))?;
        let context =
            |message: String| JitSampleError::Invalid(format!("gadget type {} ({}): {message}", base.gtype, base.name));
        let shape = |port: &bin::gadget_type::Port| {
            ports
                .get(&port.ptype)
                .ok_or_else(|| context(format!("unknown port type {}", port.ptype)))
        };
        let mut inputs = vec![];
        let mut input_virtual_offsets = vec![];
        let (mut num_input_virtual, mut num_input_observables, mut num_input_qubits) = (0, 0, 0);
        for port in &base.inputs {
            let port = shape(port)?;
            inputs.push((port.stabilizers, port.observables));
            input_virtual_offsets.push(num_input_virtual);
            num_input_virtual += port.stabilizers;
            num_input_observables += port.observables;
            num_input_qubits += port.qubits;
        }
        let mut outputs = vec![];
        let mut output_qubits = vec![];
        for port in &base.outputs {
            let port = shape(port)?;
            outputs.push((port.stabilizers, port.observables));
            output_qubits.push(port.qubits);
        }
        let num_output_observables: usize = outputs.iter().map(|port| port.1).sum();
        let num_output_qubits: usize = output_qubits.iter().sum();
        let num_measurements = base.measurements.len();
        let num_readouts = base.readouts.len();
        let terms = |check: &jit::jit_gadget_type::Check| -> Result<CheckTerms> {
            let mut terms = CheckTerms {
                flipped: u8::from(check.base.as_ref().is_some_and(|base| base.naturally_flipped)),
                ..CheckTerms::default()
            };
            for measurement in &check.measurements {
                let index = measurement.measurement_index as usize;
                if let Some(port) = measurement.input_port {
                    let port = port as usize;
                    let Some(&offset) = input_virtual_offsets.get(port) else {
                        return Err(context(format!("check refers to missing input port {port}")));
                    };
                    let end = input_virtual_offsets.get(port + 1).copied().unwrap_or(num_input_virtual);
                    if offset + index >= end {
                        return Err(context("check refers to a missing input stabilizer".into()));
                    }
                    toggle_term(&mut terms.inputs, (offset + index) as u32);
                } else {
                    if index >= num_measurements {
                        return Err(context("check refers to a missing measurement".into()));
                    }
                    toggle_term(&mut terms.local, index as u32);
                }
            }
            Ok(terms)
        };
        let finished: Vec<CheckTerms> = gadget_type.finished_checks.iter().map(terms).collect::<Result<_>>()?;
        let unfinished: Vec<CheckTerms> = gadget_type.unfinished_checks.iter().map(terms).collect::<Result<_>>()?;
        if unfinished.len() != outputs.iter().map(|port| port.0).sum::<usize>() {
            return Err(context("unfinished checks do not match output stabilizers".into()));
        }
        let mut constraints: Vec<Vec<u32>> = finished.iter().map(|check| check.local.clone()).collect();
        for readout in &base.readouts {
            let mut local = vec![];
            for &index in &readout.measurement_indices {
                if index as usize >= num_measurements {
                    return Err(context("readout refers to a missing measurement".into()));
                }
                toggle_term(&mut local, index as u32);
            }
            constraints.push(local);
        }
        let solve = SolvePlan::new(num_measurements, &constraints);
        let matrix = |matrix: &Option<util::BitMatrix>, rows: usize, columns: usize, name: &str| {
            SparseRows::new(matrix.as_ref(), rows, columns, name).map_err(|error| context(error.to_string()))
        };
        let correction_propagation = matrix(
            &base.correction_propagation,
            num_output_observables,
            num_input_observables + 1,
            "correction_propagation",
        )?;
        let readout_propagation = matrix(
            &base.readout_propagation,
            num_readouts,
            num_input_observables + 1,
            "readout_propagation",
        )?;
        let logical_correction = matrix(
            &base.logical_correction,
            num_output_observables,
            num_readouts,
            "logical_correction",
        )?;
        let physical_correction = matrix(
            &base.physical_correction,
            num_output_observables,
            num_measurements,
            "physical_correction",
        )?;

        let num_losses = base.loss_model.as_ref().map_or(0, |model| model.losses.len());
        let is_in_range = |effect: &ErrorEffect| {
            let below = |indices: &[u32], count: usize| indices.iter().all(|&index| (index as usize) < count);
            below(&effect.finished, finished.len())
                && below(&effect.unfinished, unfinished.len())
                && below(&effect.readouts, num_readouts)
                && below(&effect.residual, num_output_observables)
        };
        let clifford_proxy = clifford_proxy::CliffordProxy::parse(gadget_type, is_in_range).map_err(&context)?;
        let mut errors = vec![];
        let mut error_probabilities = vec![];
        let mut next_error: Vec<Option<ChainNode>> = vec![None; gadget_type.errors.len()];
        let mut linked_error = vec![false; gadget_type.errors.len()];
        let mut linked_loss = vec![false; num_losses];
        for (index, error) in gadget_type.errors.iter().enumerate() {
            let error_base = error.base.as_ref();
            let effect = ErrorEffect {
                finished: error.finished_checks.iter().map(|&check| check as u32).collect(),
                unfinished: error.unfinished_checks.iter().map(|&check| check as u32).collect(),
                readouts: error_base
                    .map(|base| base.readout_flips.iter().map(|&r| r as u32).collect())
                    .unwrap_or_default(),
                residual: error_base
                    .map(|base| base.residual.iter().map(|&r| r as u32).collect())
                    .unwrap_or_default(),
            };
            if !is_in_range(&effect) {
                return Err(context(format!(
                    "error {index} refers to a missing check, readout, or observable"
                )));
            }
            errors.push(effect);
            let probability = error_base.map_or(0.0, |base| base.probability);
            if !(0.0..=1.0).contains(&probability) {
                return Err(context(format!("error {index} has probability {probability} outside [0, 1]")));
            }
            error_probabilities.push(probability);
            if let Some(target) = parse_co_link(
                error_base.and_then(|base| base.metadata.as_ref()),
                ChainNode::Error(index),
                gadget_type.errors.len(),
                num_losses,
                &context,
            )? {
                let already = match target {
                    ChainNode::Error(t) => std::mem::replace(&mut linked_error[t], true),
                    ChainNode::Loss(t) => std::mem::replace(&mut linked_loss[t], true),
                };
                if already {
                    return Err(context(format!("{target} is linked from more than one entry")));
                }
                next_error[index] = Some(target);
            }
        }

        let mut next_loss: Vec<Option<ChainNode>> = vec![None; num_losses];
        let mut loss_companion: Vec<Option<u32>> = vec![None; num_losses];
        let mut claimed_by_loss = vec![false; errors.len()];
        let mut loss = if let Some(loss_model) = base.loss_model.as_ref() {
            let num_nodes = loss_model.losses.len();
            if loss_model.input_losses.len() > num_input_qubits {
                return Err(context(format!(
                    "loss model has {} input_losses for {num_input_qubits} input qubits",
                    loss_model.input_losses.len()
                )));
            }
            let checked = |indices: &[u64], limit: usize, what: &str| -> Result<Vec<u32>> {
                indices
                    .iter()
                    .map(|&value| {
                        let value =
                            usize::try_from(value).map_err(|_| context(format!("{what} index {value} exceeds usize")))?;
                        if value >= limit {
                            return Err(context(format!("{what} index {value} out of range 0..{limit}")));
                        }
                        Ok(value as u32)
                    })
                    .collect()
            };
            let mut nodes = Vec::with_capacity(num_nodes);
            for (k, node) in loss_model.losses.iter().enumerate() {
                if !(0.0..=1.0).contains(&node.probability) {
                    return Err(context(format!(
                        "loss node {k} has probability {} outside [0, 1]",
                        node.probability
                    )));
                }
                let child_losses = checked(&node.child_losses, num_nodes, "child_loss")?;
                if child_losses.iter().any(|&child| (child as usize) <= k) {
                    return Err(context(format!("loss node {k} has non-forward child_loss")));
                }
                let metadata = node.metadata.as_ref();
                if let Some(target) = parse_co_link(metadata, ChainNode::Loss(k), errors.len(), num_nodes, &context)? {
                    let already = match target {
                        ChainNode::Error(t) => std::mem::replace(&mut linked_error[t], true),
                        ChainNode::Loss(t) => std::mem::replace(&mut linked_loss[t], true),
                    };
                    if already {
                        return Err(context(format!("{target} is linked from more than one entry")));
                    }
                    next_loss[k] = Some(target);
                }
                if let Some(pauli_value) = metadata.and_then(|m| m.fields.get(EXCLUSIVE_COMPANION_PAULI_KEY)) {
                    let pauli_index =
                        parse_metadata_index(pauli_value, errors.len(), &format!("loss node {k} \"co_pauli\""), &context)?;
                    if std::mem::replace(&mut claimed_by_loss[pauli_index], true) {
                        return Err(context(format!(
                            "error {pauli_index} is claimed as \"co_pauli\" by more than one loss node"
                        )));
                    }
                    loss_companion[k] = Some(pauli_index as u32);
                }
                let mut skip_sources = Vec::new();
                if let Some(skip_value) = metadata.and_then(|m| m.fields.get(EXCLUSIVE_SKIP_SOURCES_KEY)) {
                    let Some(prost_types::value::Kind::ListValue(list)) = &skip_value.kind else {
                        return Err(context(format!("loss node {k} \"co_skip\" must be a list")));
                    };
                    for item in &list.values {
                        let skip_index =
                            parse_metadata_index(item, errors.len(), &format!("loss node {k} \"co_skip\" entry"), &context)?;
                        skip_sources.push(skip_index as u32);
                    }
                }
                let mut source_errors = checked(&node.source_errors, errors.len(), "source_error")?;
                if !skip_sources.is_empty() {
                    source_errors.retain(|index| !skip_sources.contains(index));
                }
                nodes.push(LossNodePlan {
                    probability: node.probability,
                    source_errors,
                    continuation_errors: checked(&node.continuation_errors, errors.len(), "continuation_error")?,
                    child_losses,
                    child_output_qubits: checked(&node.child_output_qubits, num_output_qubits, "child_output_qubit")?,
                    loss_measurements: checked(&node.loss_measurements, num_measurements, "loss_measurement")?,
                });
            }
            let mut inputs = Vec::with_capacity(loss_model.input_losses.len());
            for input_loss in &loss_model.input_losses {
                inputs.push(InputLossPlan {
                    continuation_errors: checked(&input_loss.continuation_errors, errors.len(), "input continuation_error")?,
                    child_losses: checked(&input_loss.child_losses, num_nodes, "input child_loss")?,
                    child_output_qubits: checked(
                        &input_loss.child_output_qubits,
                        num_output_qubits,
                        "input child_output_qubit",
                    )?,
                    loss_measurements: checked(&input_loss.loss_measurements, num_measurements, "input loss_measurement")?,
                });
            }
            Some(LossPlan {
                nodes,
                inputs,
                events: vec![],
                has_pauli_members: false,
                classes: vec![],
            })
        } else {
            None
        };

        for (index, &claimed) in claimed_by_loss.iter().enumerate() {
            if claimed && (linked_error[index] || next_error[index].is_some()) {
                return Err(context(format!(
                    "error {index} cannot both be \"co_pauli\" and participate in a \"co\" chain"
                )));
            }
        }

        let mut events = vec![];
        let mut loss_events = vec![];
        let mut loss_has_pauli_members = false;
        let mut visited_error = claimed_by_loss.clone();
        let mut visited_loss = vec![false; num_losses];
        let heads = (0..errors.len())
            .filter(|&index| !claimed_by_loss[index] && !linked_error[index])
            .map(ChainNode::Error)
            .chain((0..num_losses).filter(|&index| !linked_loss[index]).map(ChainNode::Loss));
        for head in heads {
            let mut chain = vec![];
            let mut has_loss_node = false;
            let mut total = 0.0;
            let mut current = Some(head);
            while let Some(node) = current {
                match node {
                    ChainNode::Error(index) => {
                        if std::mem::replace(&mut visited_error[index], true) {
                            return Err(context(format!("exclusive chain containing error {index} has a cycle")));
                        }
                        total += error_probabilities[index];
                        chain.push((node, total));
                        current = next_error[index];
                    }
                    ChainNode::Loss(index) => {
                        if std::mem::replace(&mut visited_loss[index], true) {
                            return Err(context(format!("exclusive chain containing loss {index} has a cycle")));
                        }
                        has_loss_node = true;
                        total += loss.as_ref().unwrap().nodes[index].probability;
                        chain.push((node, total));
                        current = next_loss[index];
                    }
                }
            }
            if total > 1.0 + 1e-9 {
                return Err(context(format!(
                    "exclusive chain starting at {head} has total probability {total}"
                )));
            }
            if total <= 0.0 {
                continue;
            }
            let total = total.min(1.0);
            if has_loss_node {
                let mut members = Vec::with_capacity(chain.len());
                let mut cumulative = Vec::with_capacity(chain.len());
                for (node, cum) in chain {
                    match node {
                        ChainNode::Error(index) => {
                            loss_has_pauli_members = true;
                            members.push(LossEventMember::Error(index as u32));
                        }
                        ChainNode::Loss(index) => {
                            members.push(LossEventMember::Loss {
                                loss_index: index as u32,
                                co_pauli: loss_companion[index],
                            });
                        }
                    }
                    cumulative.push(cum);
                }
                loss_events.push(LossEvent {
                    members,
                    cumulative,
                    total,
                });
            } else {
                let members = chain
                    .iter()
                    .map(|&(node, _)| match node {
                        ChainNode::Error(index) => index as u32,
                        ChainNode::Loss(_) => unreachable!(),
                    })
                    .collect();
                let cumulative = chain.into_iter().map(|(_, cum)| cum).collect();
                events.push(Event {
                    members,
                    cumulative,
                    total,
                });
            }
        }
        if visited_error.iter().any(|&v| !v) || visited_loss.iter().any(|&v| !v) {
            return Err(context("exclusive \"co\" links contain a cycle".into()));
        }
        if let Some(loss_plan) = loss.as_mut() {
            loss_plan.events = loss_events;
            loss_plan.has_pauli_members = loss_has_pauli_members;
        }
        let words = WordPlan::new(
            Layout::new(finished.len(), num_readouts, &inputs, &outputs),
            &finished,
            &unfinished,
            &solve,
            &errors,
            [
                &correction_propagation,
                &readout_propagation,
                &logical_correction,
                &physical_correction,
            ],
        );
        Ok(Self {
            name: base.name.clone(),
            num_measurements,
            num_readouts,
            inputs,
            outputs,
            num_input_qubits,
            output_qubits,
            num_output_observables,
            num_output_qubits,
            finished,
            unfinished,
            dependencies: solve.dependencies,
            words,
            correction_propagation,
            readout_propagation,
            logical_correction,
            physical_correction,
            errors,
            clifford_proxy,
            error_probabilities,
            events,
            classes: vec![],
            shapes: vec![],
            loss,
        })
    }
}

fn toggle_term(terms: &mut Vec<u32>, index: u32) {
    if let Some(position) = terms.iter().position(|&term| term == index) {
        terms.swap_remove(position);
    } else {
        terms.push(index);
    }
}

// ---------------------------------------------------------------------------
// Sampling
// ---------------------------------------------------------------------------

struct PortState {
    virtual_values: PackedBits,
    observables: PackedBits,
    /// Present when the library has a loss model; boxed to keep the common case small.
    lost_qubits: Option<Box<PackedBits>>,
}

/// 0/1 values packed into bits, inline when short, so that handing a port
/// between workers does not allocate.
enum PackedBits {
    Inline { words: [u64; Self::INLINE_WORDS], len: usize },
    Heap { words: Vec<u64>, len: usize },
}

impl PackedBits {
    /// Enough for a surface-code patch of distance 15.
    const INLINE_WORDS: usize = 4;

    fn from_words(source: &[u64], len: usize) -> Self {
        if source.len() <= Self::INLINE_WORDS {
            let mut words = [0; Self::INLINE_WORDS];
            words[..source.len()].copy_from_slice(source);
            Self::Inline { words, len }
        } else {
            Self::Heap {
                words: source.to_vec(),
                len,
            }
        }
    }

    fn zeros(len: usize) -> Self {
        if len <= 64 * Self::INLINE_WORDS {
            Self::Inline {
                words: [0; Self::INLINE_WORDS],
                len,
            }
        } else {
            Self::Heap {
                words: vec![0; len.div_ceil(64)],
                len,
            }
        }
    }

    fn pack(values: impl ExactSizeIterator<Item = u8>) -> Self {
        let len = values.len();
        let mut inline = [0; Self::INLINE_WORDS];
        let mut heap = vec![];
        let words = if len <= 64 * Self::INLINE_WORDS {
            &mut inline[..len.div_ceil(64)]
        } else {
            heap.resize(len.div_ceil(64), 0);
            &mut heap[..]
        };
        for (index, value) in values.enumerate() {
            words[index / 64] |= u64::from(value) << (index & 63);
        }
        if heap.is_empty() {
            Self::Inline { words: inline, len }
        } else {
            Self::Heap { words: heap, len }
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Inline { len, .. } | Self::Heap { len, .. } => *len,
        }
    }

    fn words(&self) -> &[u64] {
        match self {
            Self::Inline { words, len } => &words[..len.div_ceil(64)],
            Self::Heap { words, .. } => words,
        }
    }

    fn unpack_into(&self, values: &mut Vec<u8>) {
        let words = self.words();
        if words.iter().all(|&word| word == 0) {
            values.resize(values.len() + self.len(), 0);
        } else {
            values.extend((0..self.len()).map(|index| linear::bit(words, index)));
        }
    }
}

/// Readouts a later remote conditional correction still reads.
struct RetainedReadouts {
    remaining: u64,
    first_readout: u64,
    count: u64,
    position: u64,
}

/// Mix `value` into a well-distributed 64-bit seed (the `SplitMix64` finalizer).
fn mix(value: u64) -> u64 {
    let mut z = value.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The seed of shot `shot` of a program sampled with `seed`.
fn shot_seed(seed: u64, shot: u64) -> u64 {
    mix(seed ^ mix(shot))
}

/// The independent error and free-bit streams of one gadget instance.
///
/// Each gadget draws from its own streams, keyed by the shot seed and its
/// program position, so a shot does not depend on how gadgets are scheduled
/// across threads. Errors are independent Bernoulli trials, so restarting each
/// geometric countdown at every gadget leaves their distribution unchanged.
fn gadget_seed(shot_seed: u64, position: u64) -> u64 {
    mix(shot_seed ^ mix(position))
}

/// Port states waiting for their consumer, sharded to keep workers apart.
struct PortStore {
    shards: Vec<std::sync::Mutex<HashMap<(u64, u64), PortState>>>,
}

impl PortStore {
    const SHARDS: usize = 64;

    fn new() -> Self {
        Self {
            shards: (0..Self::SHARDS).map(|_| std::sync::Mutex::default()).collect(),
        }
    }

    #[allow(clippy::cast_possible_truncation, reason = "the remainder is below SHARDS")]
    fn shard(&self, gid: u64) -> &std::sync::Mutex<HashMap<(u64, u64), PortState>> {
        &self.shards[(mix(gid) % Self::SHARDS as u64) as usize]
    }

    fn take(&self, key: (u64, u64)) -> Option<PortState> {
        self.shard(key.0).lock().unwrap().remove(&key)
    }

    fn contains(&self, key: (u64, u64)) -> bool {
        self.shard(key.0).lock().unwrap().contains_key(&key)
    }

    fn insert(&self, key: (u64, u64), state: PortState) {
        self.shard(key.0).lock().unwrap().insert(key, state);
    }
}

/// Every logical readout value of a shot, indexed over the whole program.
struct ReadoutStore {
    segments: Vec<std::sync::OnceLock<Box<[std::sync::atomic::AtomicU64]>>>,
    /// Segments allocated so far; only the dispatcher reserves.
    reserved: std::sync::atomic::AtomicUsize,
}

impl ReadoutStore {
    /// Words of a segment, `SEGMENT_BITS / 64`.
    const SEGMENT_WORDS: usize = 4096;
    const SEGMENT_BITS: u64 = 262_144;
    const SEGMENTS: usize = 1 << 20;

    fn new() -> Self {
        Self {
            segments: (0..Self::SEGMENTS).map(|_| std::sync::OnceLock::new()).collect(),
            reserved: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    /// Clear readouts `0..end` for the next shot.
    #[allow(clippy::cast_possible_truncation, reason = "reserved segment counts fit in usize")]
    fn clear(&self, end: u64) {
        for segment in self.segments[..end.div_ceil(Self::SEGMENT_BITS) as usize]
            .iter()
            .filter_map(std::sync::OnceLock::get)
        {
            segment
                .iter()
                .for_each(|word| word.store(0, std::sync::atomic::Ordering::Relaxed));
        }
    }

    /// Allocate storage for readouts `0..end`.
    #[allow(clippy::cast_possible_truncation, reason = "checked against SEGMENTS before use")]
    fn reserve(&self, end: u64) -> Result<()> {
        let segments = end.div_ceil(Self::SEGMENT_BITS) as usize;
        let reserved = self.reserved.load(std::sync::atomic::Ordering::Relaxed);
        if segments <= reserved {
            return Ok(());
        }
        let Some(added) = self.segments.get(reserved..segments) else {
            return invalid("the program has too many logical readouts");
        };
        self.reserved.store(segments, std::sync::atomic::Ordering::Relaxed);
        for segment in added {
            segment.get_or_init(|| {
                (0..Self::SEGMENT_WORDS)
                    .map(|_| std::sync::atomic::AtomicU64::new(0))
                    .collect()
            });
        }
        Ok(())
    }

    fn word(&self, index: u64) -> &std::sync::atomic::AtomicU64 {
        let segment = self.segments[(index / Self::SEGMENT_BITS) as usize]
            .get()
            .expect("readout storage is reserved before its gadget runs");
        &segment[(index % Self::SEGMENT_BITS / 64) as usize]
    }

    fn get(&self, index: u64) -> u8 {
        (self.word(index).load(std::sync::atomic::Ordering::Relaxed) >> (index & 63) & 1) as u8
    }

    fn set(&self, index: u64) {
        self.word(index)
            .fetch_or(1 << (index & 63), std::sync::atomic::Ordering::Relaxed);
    }
}

/// Serialized instructions read together, with the fields that order them.
struct Batch {
    data: Vec<u8>,
    ends: Vec<usize>,
    headers: Vec<Header>,
    /// `(gid, port)` of every connector, indexed by [`Header::connectors`].
    connectors: Vec<(u64, u64)>,
    /// `(gid, readout index)` of every remote readout, indexed by [`Header::remote_readouts`].
    remote_readouts: Vec<(u64, u64)>,
}

/// The fields of one instruction that the dispatcher needs.
struct Header {
    gtype: u64,
    gid: u64,
    connectors: std::ops::Range<usize>,
    remote_readouts: std::ops::Range<usize>,
    expected_remote_references: u64,
    asserts: bool,
}

impl Batch {
    fn instruction(&self, index: usize) -> &[u8] {
        let start = index.checked_sub(1).map_or(0, |previous| self.ends[previous]);
        &self.data[start..self.ends[index]]
    }
}

/// One gadget instance, resolved by the dispatcher.
#[derive(Default)]
struct GadgetJob {
    /// The serialized instruction; its buffer is reused by later gadgets.
    bytes: Vec<u8>,
    position: u64,
    gid: u64,
    first_readout: u64,
    /// Global indices of the remote readouts its conditional correction reads.
    remote_readouts: Vec<u64>,
    /// Values for its first logical readouts that a live session's caller fixed.
    assumed_readouts: Vec<Option<bool>>,
}

/// Buffers a worker reuses across gadgets.
#[derive(Default)]
struct Scratch {
    state: Vec<u64>,
    input_virtual: Vec<u64>,
    input_observables: Vec<u64>,
    free: Vec<u64>,
    input_lost: Vec<u8>,
    output_lost: Vec<u8>,
    loss_source: Vec<u8>,
    loss_cont: Vec<u8>,
    loss_mask: Vec<u8>,
    loss_generators: Vec<u32>,
    readout_values: Vec<u64>,
    measured: Vec<u64>,
    fired: Vec<u32>,
    footprints: Vec<(u32, u32)>,
    words: Vec<u64>,
    loss_words: Vec<u64>,
}

thread_local! {
    static SCRATCH: std::cell::RefCell<Scratch> = std::cell::RefCell::default();
}

/// Free bits of one gadget: 0 with a fixed gauge, else uniform coins.
struct Coins {
    rng: Option<Xoshiro256PlusPlus>,
    seed: u64,
    fixed_gauge: bool,
    word: u64,
    remaining: u32,
}

impl Coins {
    fn flip(&mut self) -> u8 {
        if self.fixed_gauge {
            return 0;
        }
        if self.remaining == 0 {
            self.refill();
        }
        let bit = (self.word & 1) as u8;
        self.word >>= 1;
        self.remaining -= 1;
        bit
    }

    /// The next `count` flips, packed.
    fn fill(&mut self, count: usize, words: &mut Vec<u64>) {
        words.clear();
        words.resize(count.div_ceil(64), 0);
        if self.fixed_gauge {
            return;
        }
        let mut filled = 0;
        while filled < count {
            if self.remaining == 0 {
                self.refill();
            }
            let taken = (count - filled).min(64 - filled % 64).min(self.remaining as usize);
            words[filled / 64] |= (self.word & (u64::MAX >> (64 - taken))) << (filled % 64);
            self.word = self.word.checked_shr(taken as u32).unwrap_or(0);
            self.remaining -= taken as u32;
            filled += taken;
        }
    }

    fn refill(&mut self) {
        let seed = self.seed;
        self.word = self
            .rng
            .get_or_insert_with(|| Xoshiro256PlusPlus::seed_from_u64(mix(seed ^ 0xC01C_C01C_C01C_C01C)))
            .next_u64();
        self.remaining = 64;
    }
}

fn uniform(rng: &mut Xoshiro256PlusPlus) -> f64 {
    (rng.next_u64() >> 11) as f64 * (1.0 / (1_u64 << 53) as f64)
}

/// Failures before the next success of a Bernoulli(p) sequence with `ln(1 - p)`.
fn geometric(rng: &mut Xoshiro256PlusPlus, log_complement: f64) -> u64 {
    if log_complement == f64::NEG_INFINITY {
        return 0;
    }
    let draw = ((1.0 - uniform(rng)).ln() / log_complement).floor();
    if draw >= 4.0e18 { u64::MAX / 2 } else { draw as u64 }
}

/// What [`ShotState::sample`] did.
struct Sampled {
    measurements: usize,
    attempts: u64,
}

/// State shared by every gadget of one shot.
struct ShotState<'a> {
    library: &'a SamplerLibrary,
    shot_seed: u64,
    fixed_gauge: bool,
    emit_loss_mask: bool,
    ports: &'a PortStore,
    readouts: &'a ReadoutStore,
    errors: std::sync::atomic::AtomicU64,
    losses: std::sync::atomic::AtomicU64,
    loss_measurements: std::sync::atomic::AtomicU64,
}

fn modified_error_probabilities(plan: &TypePlan, modifier: &bin::ProbabilityModifier) -> Result<Vec<f64>> {
    let mut probabilities = plan.error_probabilities.clone();
    if !modifier.probabilities.is_empty() {
        if modifier.probabilities.len() != probabilities.len() {
            return invalid(format!("probability modifier for {} has the wrong length", plan.name));
        }
        probabilities.clone_from(&modifier.probabilities);
    }
    for (&index, &probability) in modifier.sparse_indices.iter().zip(&modifier.sparse_probabilities) {
        *probabilities
            .get_mut(index as usize)
            .ok_or_else(|| JitSampleError::Invalid("sparse probability index out of range".into()))? = probability;
    }
    Ok(probabilities)
}

impl ShotState<'_> {
    fn sample_errors(
        &self,
        plan: &TypePlan,
        modifier: Option<&bin::ProbabilityModifier>,
        rng: &mut Xoshiro256PlusPlus,
        fired: &mut Vec<u32>,
    ) -> Result<()> {
        fired.clear();
        if let Some(modifier) = modifier {
            let probabilities = modified_error_probabilities(plan, modifier)?;
            for event in &plan.events {
                let total: f64 = event.members.iter().map(|&member| probabilities[member as usize]).sum();
                let draw = uniform(rng);
                // A NaN total, from an invalid modifier, never fires.
                if total <= draw || total.is_nan() {
                    continue;
                }
                let mut cumulative = 0.0;
                let mut chosen = *event.members.last().unwrap();
                for &member in &event.members {
                    cumulative += probabilities[member as usize];
                    if cumulative <= draw {
                        continue;
                    }
                    chosen = member;
                    break;
                }
                fired.push(chosen);
            }
            return Ok(());
        }
        for (class, choices) in &plan.classes {
            let log_complement = self.library.class_log_complements[*class];
            let mut remaining = choices.iter();
            let mut skip = geometric(rng, log_complement);
            while let Some(&choice) = remaining.nth(usize::try_from(skip).unwrap_or(usize::MAX)) {
                let mut pick = |cumulative: &[f64], total: f64| {
                    let draw = uniform(rng) * total;
                    // Without a branch, unlike a binary search, whose branches nobody can predict.
                    let chosen: usize = cumulative.iter().map(|&cumulative| usize::from(cumulative <= draw)).sum();
                    chosen.min(cumulative.len() - 1)
                };
                let member = match choice {
                    Choice::Single(error) => error,
                    Choice::Consecutive { first, shape } => {
                        let cumulative = &plan.shapes[shape as usize];
                        first + pick(cumulative, cumulative[cumulative.len() - 1].min(1.0)) as u32
                    }
                    Choice::Event(event) => {
                        let event = &plan.events[event as usize];
                        event.members[pick(&event.cumulative, event.total)]
                    }
                };
                fired.push(member);
                skip = geometric(rng, log_complement);
            }
        }
        Ok(())
    }

    /// Propagate incoming physical qubit losses, sample fresh loss and
    /// correlated Pauli+loss events via probability-class geometric skips, and
    /// sample activated Pauli-envelope generators uniformly over GF(2) into
    /// `fired`.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    fn sample_losses(
        &self,
        plan: &TypePlan,
        modifier: Option<&bin::ProbabilityModifier>,
        seed: u64,
        input_lost: &[u8],
        output_lost: &mut Vec<u8>,
        loss_source: &mut Vec<u8>,
        loss_cont: &mut Vec<u8>,
        loss_mask: &mut Vec<u8>,
        loss_generators: &mut Vec<u32>,
        fired: &mut Vec<u32>,
    ) -> Result<(u64, u64)> {
        reset(output_lost, plan.num_output_qubits);
        reset(loss_mask, plan.num_measurements);
        let Some(loss_plan) = plan.loss.as_ref() else {
            return Ok((0, 0));
        };
        let mut loss_rng = Xoshiro256PlusPlus::seed_from_u64(mix(seed ^ 0x1055_1055_1055_1055));
        reset(loss_source, loss_plan.nodes.len());
        reset(loss_cont, loss_plan.nodes.len());
        loss_generators.clear();

        // 1. Entering losses on input physical qubits.
        for (slot, inp) in loss_plan.inputs.iter().enumerate() {
            if slot < input_lost.len() && input_lost[slot] != 0 {
                loss_generators.extend_from_slice(&inp.continuation_errors);
                for &m in &inp.loss_measurements {
                    loss_mask[m as usize] = 1;
                }
                for &q in &inp.child_output_qubits {
                    output_lost[q as usize] = 1;
                }
                for &child in &inp.child_losses {
                    loss_cont[child as usize] = 1;
                }
            }
        }

        // 2. Fresh loss and correlated Pauli+loss events.
        let mut activate = |member: LossEventMember| match member {
            LossEventMember::Error(error_index) => fired.push(error_index),
            LossEventMember::Loss { loss_index, co_pauli } => {
                loss_source[loss_index as usize] = 1;
                if let Some(error_index) = co_pauli {
                    fired.push(error_index);
                }
            }
        };
        if let Some(modifier) = modifier.filter(|_| loss_plan.has_pauli_members) {
            let probabilities = modified_error_probabilities(plan, modifier)?;
            let member_prob = |member: LossEventMember| match member {
                LossEventMember::Error(index) => probabilities[index as usize],
                LossEventMember::Loss { loss_index, .. } => loss_plan.nodes[loss_index as usize].probability,
            };
            for event in &loss_plan.events {
                let total: f64 = event.members.iter().copied().map(member_prob).sum();
                let draw = uniform(&mut loss_rng);
                if draw < total {
                    let mut cumulative = 0.0;
                    let chosen = event.members.iter().copied().find(|&member| {
                        cumulative += member_prob(member);
                        draw < cumulative
                    });
                    activate(chosen.unwrap_or(*event.members.last().unwrap()));
                }
            }
        } else {
            for (class, events) in &loss_plan.classes {
                let log_complement = self.library.class_log_complements[*class];
                let count = events.len() as u64;
                let mut position = geometric(&mut loss_rng, log_complement);
                while position < count {
                    let event = &loss_plan.events[events[position as usize] as usize];
                    let member = if event.members.len() == 1 {
                        event.members[0]
                    } else {
                        let draw = uniform(&mut loss_rng) * event.total;
                        let chosen = event.cumulative.iter().position(|&cumulative| draw < cumulative);
                        event.members[chosen.unwrap_or(event.members.len() - 1)]
                    };
                    activate(member);
                    position += 1 + geometric(&mut loss_rng, log_complement);
                }
            }
        }

        // 3. Topological propagation (proto guarantees child > k).
        let mut originated = 0_u64;
        for (k, node) in loss_plan.nodes.iter().enumerate() {
            let cont = loss_cont[k] != 0;
            let fresh = !cont && loss_source[k] != 0;
            if fresh {
                originated += 1;
                loss_generators.extend_from_slice(&node.source_errors);
            }
            if fresh || cont {
                loss_generators.extend_from_slice(&node.continuation_errors);
                for &m in &node.loss_measurements {
                    loss_mask[m as usize] = 1;
                }
                for &q in &node.child_output_qubits {
                    output_lost[q as usize] = 1;
                }
                for &child in &node.child_losses {
                    loss_cont[child as usize] = 1;
                }
            }
        }

        // 4. Sample uniformly from the GF(2) span of activated Pauli-envelope generators.
        if !loss_generators.is_empty() {
            loss_generators.sort_unstable();
            loss_generators.dedup();
            let mut coin_word = 0_u64;
            let mut coin_rem = 0_u32;
            for &error_index in loss_generators.iter() {
                if coin_rem == 0 {
                    coin_word = loss_rng.next_u64();
                    coin_rem = 64;
                }
                if coin_word & 1 != 0 {
                    fired.push(error_index);
                }
                coin_word >>= 1;
                coin_rem -= 1;
            }
        }

        let heralded = loss_mask.iter().map(|&bit| u64::from(bit)).sum();
        Ok((originated, heralded))
    }

    /// Sample a serialized gadget instruction; see [`Self::sample`].
    fn process(&self, job: &GadgetJob, scratch: &mut Scratch) -> Result<usize> {
        let instruction = StreamedInstruction::decode(job.bytes.as_slice())?;
        self.sample(&instruction, job, None, scratch)
            .map(|sampled| sampled.measurements)
    }

    /// Sample one gadget once its input ports and the readouts it reads are available.
    ///
    /// Packs its measurements into `scratch.words`. With `max_attempts`, the gadget, which must
    /// have no inputs, is attempted until its errors flip no finished check.
    #[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
    fn sample(
        &self,
        instruction: &StreamedInstruction,
        job: &GadgetJob,
        max_attempts: Option<u64>,
        scratch: &mut Scratch,
    ) -> Result<Sampled> {
        let gadget = instruction
            .gadget
            .as_ref()
            .ok_or_else(|| JitSampleError::Invalid("JIT instruction without gadget".into()))?;
        let gid = job.gid;
        let library = self.library;
        let plan = library
            .types
            .get(&gadget.gtype)
            .ok_or_else(|| JitSampleError::Invalid(format!("gid {gid} uses unknown gadget type {}", gadget.gtype)))?;
        let fail = |message: String| JitSampleError::Invalid(format!("gid {gid} ({}): {message}", plan.name));
        let seed = gadget_seed(self.shot_seed, job.position);
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let mut coins = Coins {
            rng: None,
            seed,
            fixed_gauge: self.fixed_gauge,
            word: 0,
            remaining: 0,
        };
        let Scratch {
            state,
            input_virtual,
            input_observables,
            free,
            input_lost,
            output_lost,
            loss_source,
            loss_cont,
            loss_mask,
            loss_generators,
            readout_values,
            measured,
            fired,
            footprints,
            words,
            loss_words,
        } = scratch;

        input_virtual.clear();
        input_observables.clear();
        input_lost.clear();
        let mut ports_match = gadget.connectors.len() == plan.inputs.len();
        for (connector, shape) in gadget.connectors.iter().zip(&plan.inputs) {
            let state = self.ports.take((connector.gid, connector.port)).ok_or_else(|| {
                fail(format!(
                    "input gid {} port {} is unknown or already consumed",
                    connector.gid, connector.port
                ))
            })?;
            ports_match &= *shape == (state.virtual_values.len(), state.observables.len());
            input_virtual.extend_from_slice(state.virtual_values.words());
            input_observables.extend_from_slice(state.observables.words());
            if let Some(lost_qubits) = &state.lost_qubits {
                lost_qubits.unpack_into(input_lost);
            }
        }
        if !ports_match || (library.has_loss && input_lost.len() != plan.num_input_qubits) {
            return Err(fail("connected port types differ from the gadget's input ports".into()));
        }
        input_observables.push(1);

        if max_attempts.is_some() && !plan.inputs.is_empty() {
            return Err(fail("a gadget with input ports cannot be attempted repeatedly".into()));
        }
        if max_attempts.is_some() && plan.loss.is_some() {
            return Err(fail("a gadget with a loss model cannot be post-selected".into()));
        }
        let compiled = &plan.words;
        let layout = &compiled.layout;
        let mut has_heralded_loss = false;
        let mut attempts = 0;
        loop {
            attempts += 1;
            self.sample_errors(plan, instruction.probability_modifier.as_ref(), &mut rng, fired)?;
            if library.has_loss {
                let (originated, heralded) = self.sample_losses(
                    plan,
                    instruction.probability_modifier.as_ref(),
                    seed,
                    input_lost,
                    output_lost,
                    loss_source,
                    loss_cont,
                    loss_mask,
                    loss_generators,
                    fired,
                )?;
                self.losses.fetch_add(originated, std::sync::atomic::Ordering::Relaxed);
                self.loss_measurements
                    .fetch_add(heralded, std::sync::atomic::Ordering::Relaxed);
                has_heralded_loss = heralded > 0;
            }
            if !fired.is_empty() {
                self.errors
                    .fetch_add(fired.len() as u64, std::sync::atomic::Ordering::Relaxed);
            }
            state.clear();
            state.extend_from_slice(&compiled.constants);
            compiled.apply_errors(fired, footprints, state);
            let rotation_effects = plan
                .clifford_proxy
                .as_ref()
                .map_or_else(Vec::new, |clifford_proxy| clifford_proxy.sample(fired, &mut rng));
            for effect in rotation_effects {
                effect.toggles(layout, |bit| linear::toggle(state, bit));
            }
            match max_attempts {
                Some(_) if !compiled.flips_a_check(state) => break,
                Some(max_attempts) if attempts >= max_attempts => {
                    return Err(fail(format!("a check failed in each of {attempts} attempts")));
                }
                Some(_) => {}
                None => break,
            }
        }

        let modifier = gadget.modifier.as_ref();
        let modified = |matrix: &SparseRows, field: Option<&bin::BitMatrixModifier>| matrix.modified(field);
        let correction_propagation = modified(
            &plan.correction_propagation,
            modifier.and_then(|modifier| modifier.correction_propagation_mod.as_ref()),
        )?;
        let readout_propagation = modified(
            &plan.readout_propagation,
            modifier.and_then(|modifier| modifier.readout_propagation_mod.as_ref()),
        )?;
        let logical_correction = modified(
            &plan.logical_correction,
            modifier.and_then(|modifier| modifier.logical_correction_mod.as_ref()),
        )?;
        let physical_correction = modified(
            &plan.physical_correction,
            modifier.and_then(|modifier| modifier.physical_correction_mod.as_ref()),
        )?;
        let first_readout = job.first_readout;
        let assertions = parse_assertions(&gadget.metadata, first_readout, plan.num_readouts as u64).map_err(fail)?;
        readout_values.clear();
        readout_values.resize(plan.num_readouts.div_ceil(64), 0);
        for readout in 0..plan.num_readouts {
            let global = first_readout + readout as u64;
            let value = if let Some((_, others, expected)) = assertions.iter().find(|(pivot, ..)| *pivot == global) {
                others.iter().fold(u8::from(*expected), |parity, &other| {
                    parity
                        ^ match other.checked_sub(first_readout) {
                            Some(local) => linear::bit(readout_values, local as usize),
                            None => self.readouts.get(other),
                        }
                })
            } else if let Some(&Some(assumed)) = job.assumed_readouts.get(readout) {
                u8::from(assumed)
            } else {
                coins.flip()
            };
            if value != 0 {
                linear::toggle(readout_values, readout);
                linear::toggle(state, layout.finished + readout);
                self.readouts.set(global);
            }
        }

        // Adds a matrix of the gadget type to the state, or the matrix a modifier replaced it with.
        let add = |modified: Option<SparseRows>,
                   map: &linear::BitMap,
                   source: &[u64],
                   column: &dyn Fn(usize) -> usize,
                   row: &dyn Fn(usize) -> usize,
                   state: &mut [u64]| {
            let Some(matrix) = modified else {
                map.apply(source, state);
                return;
            };
            for index in 0..matrix.rows.len() {
                if matrix.row_parity(index, |other| linear::bit(source, column(other))) != 0 {
                    linear::toggle(state, row(index));
                }
            }
        };
        let input_column = |column: usize| layout.input_observables[column];
        let output_row = |row: usize| layout.observables[row];
        compiled.inputs_to_state.apply(input_virtual, state);
        add(
            readout_propagation,
            &compiled.readout_propagation,
            input_observables,
            &input_column,
            &|readout| layout.finished + readout,
            state,
        );
        for dependency in &plan.dependencies {
            if dependency
                .iter()
                .fold(0, |parity, &index| parity ^ linear::bit(state, index as usize))
                != 0
            {
                return Err(fail(
                    "redundant checks or readouts cannot satisfy the sampled errors and assertions".into(),
                ));
            }
        }

        coins.fill(compiled.free_bits, free);
        measured.clear();
        measured.resize(plan.num_measurements.div_ceil(64), 0);
        compiled.free_to_measured.apply(free, measured);
        compiled.state_to_measured.apply(state, measured);
        compiled.measured_to_measured.apply_within(measured);
        compiled.measured_to_state.apply(measured, state);
        add(
            correction_propagation,
            &compiled.correction_propagation,
            input_observables,
            &input_column,
            &output_row,
            state,
        );
        add(
            physical_correction,
            &compiled.physical_correction,
            measured,
            &|measurement| measurement,
            &output_row,
            state,
        );
        add(
            logical_correction,
            &compiled.logical_correction,
            readout_values,
            &|readout| readout,
            &output_row,
            state,
        );
        words.clone_from(measured);
        if has_heralded_loss {
            // Report 0 for lost measurements, like QDK's placeholder, but keep `measured` intact for
            // the outgoing virtual checks and physical corrections below.
            loss_words.clear();
            loss_words.extend(loss_mask.chunks(64).map(|chunk| {
                chunk
                    .iter()
                    .enumerate()
                    .fold(0, |word, (bit, &lost)| word | u64::from(lost) << bit)
            }));
            words
                .iter_mut()
                .zip(loss_words.iter())
                .for_each(|(word, lost)| *word &= !lost);
        } else if self.emit_loss_mask {
            loss_words.clear();
            loss_words.resize(words.len(), 0);
        }

        if let Some(remote) = modifier.and_then(|modifier| modifier.remote_conditional_correction.as_ref()) {
            let correction = SparseRows::new(
                remote.correction.as_ref(),
                plan.num_output_observables,
                job.remote_readouts.len(),
                "remote correction",
            )
            .map_err(|error| fail(error.to_string()))?;
            for (row, &position) in layout.observables.iter().enumerate() {
                if correction.row_parity(row, |readout| self.readouts.get(job.remote_readouts[readout])) != 0 {
                    linear::toggle(state, position);
                }
            }
        }

        let mut virtual_start = layout.outputs_start;
        let mut observable_start = layout.observables_start;
        let mut qubit_start = 0;
        for (port, (&(stabilizers, observable_count), &qubit_count)) in
            plan.outputs.iter().zip(&plan.output_qubits).enumerate()
        {
            let virtual_end = virtual_start + stabilizers.div_ceil(64);
            let observable_end = observable_start + observable_count.div_ceil(64);
            let virtual_values = PackedBits::from_words(&state[virtual_start..virtual_end], stabilizers);
            let observables = PackedBits::from_words(&state[observable_start..observable_end], observable_count);
            (virtual_start, observable_start) = (virtual_end, observable_end);
            let lost_qubits = library.has_loss.then(|| {
                let lost = &output_lost[qubit_start..qubit_start + qubit_count];
                Box::new(if lost.contains(&1) {
                    PackedBits::pack(lost.iter().copied())
                } else {
                    PackedBits::zeros(qubit_count)
                })
            });
            self.ports.insert(
                (gid, port as u64),
                PortState {
                    virtual_values,
                    observables,
                    lost_qubits,
                },
            );
            qubit_start += qubit_count;
        }
        Ok(Sampled {
            measurements: plan.num_measurements,
            attempts,
        })
    }
}

fn reset(buffer: &mut Vec<u8>, length: usize) {
    buffer.clear();
    buffer.resize(length, 0);
}

/// Read the `ASSERT_EQ` rows `(readouts, value)` stored in gadget metadata.
///
/// # Errors
///
/// Returns an error when the `assertions` entry is malformed.
pub fn assertion_rows(metadata: &prost_types::Struct) -> std::result::Result<Vec<(Vec<u64>, bool)>, String> {
    use prost_types::value::Kind;
    let Some(value) = metadata.fields.get(ASSERTIONS_KEY) else {
        return Ok(vec![]);
    };
    let Some(Kind::ListValue(rows)) = &value.kind else {
        return Err("\"assertions\" metadata must be a list".into());
    };
    rows.values
        .iter()
        .map(|row| {
            let Some(Kind::StructValue(row)) = &row.kind else {
                return Err("each assertion must be an object".to_string());
            };
            let Some(Kind::BoolValue(expected)) = row.fields.get("value").and_then(|value| value.kind.clone()) else {
                return Err("assertion \"value\" must be a boolean".into());
            };
            let Some(Kind::ListValue(indices)) = row.fields.get("readouts").and_then(|value| value.kind.clone()) else {
                return Err("assertion \"readouts\" must be a list".into());
            };
            let indices = indices
                .values
                .iter()
                .map(|index| match index.kind {
                    Some(Kind::NumberValue(number)) if number >= 0.0 && number.fract() == 0.0 => Ok(number as u64),
                    _ => Err("assertion readouts must be nonnegative integers".to_string()),
                })
                .collect::<std::result::Result<_, _>>()?;
            Ok((indices, expected))
        })
        .collect()
}

/// Parse `(pivot, other readouts, value)` rows whose pivot lies in this gadget.
fn parse_assertions(
    metadata: &[u8],
    first_readout: u64,
    readouts: u64,
) -> std::result::Result<Vec<(u64, Vec<u64>, bool)>, String> {
    if metadata.is_empty()
        || !metadata
            .windows(ASSERTIONS_KEY.len())
            .any(|window| window == ASSERTIONS_KEY.as_bytes())
    {
        return Ok(vec![]);
    }
    let metadata = prost_types::Struct::decode(metadata).map_err(|error| format!("invalid gadget metadata: {error}"))?;
    let mut result: Vec<(u64, Vec<u64>, bool)> = vec![];
    for (mut indices, expected) in assertion_rows(&metadata)? {
        indices.sort_unstable();
        let Some(pivot) = indices.pop() else {
            if expected {
                return Err("the PROGRAM assertions contradict each other".into());
            }
            continue;
        };
        if pivot < first_readout || pivot >= first_readout + readouts {
            return Err(format!("assertion pivot readout {pivot} is not produced by this gadget"));
        }
        if indices.windows(2).any(|pair| pair[0] == pair[1]) || indices.last() == Some(&pivot) {
            return Err("assertion readouts must be distinct".into());
        }
        if result.iter().any(|(other, ..)| *other == pivot) {
            return Err(format!("readout {pivot} is the pivot of more than one assertion"));
        }
        result.push((pivot, indices, expected));
    }
    Ok(result)
}

/// Write bits in Stim's `b8` order: LSB-first within each byte.
struct BitWriter<W: Write> {
    writer: W,
    /// Whole words waiting for one large write.
    buffer: Vec<u8>,
    accumulator: u64,
    bits: u32,
    bytes: u64,
}

impl<W: Write> BitWriter<W> {
    /// One mebibyte.
    const BUFFER: usize = 1_048_576;

    #[inline]
    fn emit(&mut self, bytes: &[u8]) -> Result<()> {
        self.buffer.extend_from_slice(bytes);
        if self.buffer.len() >= Self::BUFFER {
            self.writer.write_all(&self.buffer)?;
            self.buffer.clear();
        }
        Ok(())
    }

    fn new(writer: W) -> Self {
        Self {
            writer,
            buffer: Vec::with_capacity(Self::BUFFER),
            accumulator: 0,
            bits: 0,
            bytes: 0,
        }
    }

    /// Append the first `bits` bits of `words`, LSB-first.
    fn write_words(&mut self, words: &[u64], bits: usize) -> Result<()> {
        let full = bits / 64;
        for &word in &words[..full] {
            if self.bits == 0 {
                self.emit(&word.to_le_bytes())?;
            } else {
                self.accumulator |= word << self.bits;
                self.emit(&self.accumulator.to_le_bytes())?;
                self.accumulator = word >> (64 - self.bits);
            }
            self.bytes += 8;
        }
        let rest = u32::try_from(bits % 64).expect("a remainder below 64");
        if rest > 0 {
            let word = words[full] & ((1_u64 << rest) - 1);
            self.accumulator |= word << self.bits;
            let total = self.bits + rest;
            if total >= 64 {
                self.emit(&self.accumulator.to_le_bytes())?;
                self.bytes += 8;
                self.accumulator = if self.bits == 0 { 0 } else { word >> (64 - self.bits) };
                self.bits = total - 64;
            } else {
                self.bits = total;
            }
        }
        Ok(())
    }

    #[cfg(test)]
    fn write_bits(&mut self, values: &[u8]) -> Result<()> {
        let mut words = vec![0_u64; values.len().div_ceil(64)];
        for (index, &value) in values.iter().enumerate() {
            words[index / 64] |= u64::from(value) << (index % 64);
        }
        self.write_words(&words, values.len())
    }

    fn pad_to_byte(&mut self) -> Result<()> {
        let bytes = self.bits.div_ceil(8) as usize;
        self.emit(&self.accumulator.to_le_bytes()[..bytes])?;
        self.bytes += bytes as u64;
        self.accumulator = 0;
        self.bits = 0;
        Ok(())
    }

    fn finish(mut self) -> Result<u64> {
        self.pad_to_byte()?;
        self.writer.write_all(&self.buffer)?;
        self.writer.flush()?;
        Ok(self.bytes)
    }
}

impl JitSampleSummary {
    #[must_use]
    pub fn to_json(&self, seed: u64) -> serde_json::Value {
        serde_json::json!({
            "seed": seed,
            "shots": self.shots,
            "gadgets_per_shot": self.gadgets_per_shot,
            "measurements_per_shot": self.measurements_per_shot,
            "readouts_per_shot": self.readouts_per_shot,
            "errors": self.errors,
            "losses": self.losses,
            "loss_measurements": self.loss_measurements,
            "bytes_written": self.bytes_written,
            "stored_bytes": self.stored_bytes,
        })
    }
}

/// Sample a `.deq.jit` program to a Stim `b8` file; see [`sample_jit_file`].
///
/// Returns a dict with the seed and the counts in [`JitSampleSummary`].
#[cfg(feature = "python_binding")]
#[pyo3::pyfunction]
#[pyo3(name = "sample_jit", signature = (jit_path, output_path, *, seed = None, shots = 1, fixed_gauge = false, threads = 0, loss_output = None))]
#[allow(clippy::too_many_arguments)]
pub fn py_sample_jit(
    py: pyo3::Python<'_>,
    jit_path: std::path::PathBuf,
    output_path: std::path::PathBuf,
    seed: Option<u64>,
    shots: u64,
    fixed_gauge: bool,
    threads: usize,
    loss_output: Option<std::path::PathBuf>,
) -> pyo3::PyResult<std::collections::BTreeMap<&'static str, u64>> {
    let seed = seed.unwrap_or_else(|| rand::rng().next_u64());
    let options = JitSampleOptions {
        seed,
        shots,
        fixed_gauge,
        threads,
        loss_output,
    };
    let summary = py
        .detach(|| sample_jit_file(&jit_path, &output_path, &options))
        .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))?;
    Ok([
        ("seed", seed),
        ("shots", summary.shots),
        ("gadgets_per_shot", summary.gadgets_per_shot),
        ("measurements_per_shot", summary.measurements_per_shot),
        ("readouts_per_shot", summary.readouts_per_shot),
        ("errors", summary.errors),
        ("losses", summary.losses),
        ("loss_measurements", summary.loss_measurements),
        ("bytes_written", summary.bytes_written),
        ("stored_bytes", summary.stored_bytes),
    ]
    .into_iter()
    .collect())
}

#[cfg(test)]
#[path = "../../tests/unit/jit_sampler_test.rs"]
mod tests;
