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
use hashbrown::{HashMap, HashSet};
use prost::Message;
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use std::collections::BTreeMap;
use std::fmt;
use std::io::{BufWriter, Read, Write};
use std::ops::Range;
use std::path::Path;

pub mod checks;
mod clifford_proxy;
mod draws;
mod linear;
mod loss;
#[cfg(feature = "live")]
pub(crate) mod ports;
pub mod session;
pub mod survivors;
mod word_plan;

use draws::{Draws, Rate};
use loss::{Limits, Links, LossPlan, Losses, Row};
use word_plan::{Assumed, Footprint, WordPlan};

/// Metadata key linking an error or loss row to the next mutually exclusive alternative.
pub const EXCLUSIVE_LINK_KEY: &str = "co";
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
    /// Stim `b8` file (or `.gz`) receiving the heralded `loss_mask`
    /// bitstream (1 where a measurement was heralded lost, 0 otherwise).
    /// A program that can lose qubits needs it, since lost measurements read 0.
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
/// assertions, or measurement constraints that no sample can satisfy, and for
/// a program that can lose qubits without `options.loss_output`.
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
    let open = || JitProgramStream::new(open_jit_file(input.as_ref())?);
    let mut unread = None;
    if options.loss_output.is_none() && options.shots > 0 {
        let mut stream = open()?;
        if let Some(name) = stream.lossy_gadget()? {
            return invalid(format!(
                "gadget {name} can lose qubits, and a lost measurement reads 0: add a file for the loss mask \
                 (--loss-b8, or loss_output in Python)"
            ));
        }
        unread = (!stream.has_lossy_types()).then_some(stream);
    }
    if let Some(loss_output) = &options.loss_output
        && is_same_path(output.as_ref(), loss_output)
    {
        return invalid("the samples and the loss mask need different files");
    }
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
        let stream = unread.take().map_or_else(open, Ok)?;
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

/// Whether two paths, of files that may not exist, name the same file.
fn is_same_path(a: &Path, b: &Path) -> bool {
    let resolved = |path: &Path| {
        path.canonicalize().or_else(|_| {
            let parent = path.parent().filter(|parent| !parent.as_os_str().is_empty());
            let parent = parent.unwrap_or(Path::new(".")).canonicalize()?;
            Ok::<_, std::io::Error>(parent.join(path.file_name().unwrap_or_default()))
        })
    };
    a == b || matches!((resolved(a), resolved(b)), (Ok(a), Ok(b)) if a == b)
}

/// The first gadget of the program in the `.deq.jit` file `path` in which a qubit can get lost, if any.
///
/// # Errors
/// Returns an error for unreadable or malformed files.
pub fn lossy_gadget(path: impl AsRef<Path>) -> Result<Option<String>> {
    JitProgramStream::new(open_jit_file(path)?)?.lossy_gadget()
}

/// Whether a qubit can get lost in gadgets of this type.
pub(crate) fn can_lose_qubits(gadget_type: &bin::GadgetType) -> bool {
    let losses = gadget_type.loss_model.iter().flat_map(|model| &model.losses);
    losses.into_iter().any(|loss| loss.probability > 0.0)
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
                    state.words.extend_from_slice(&scratch.state[..bits.div_ceil(64)]);
                    if self.state.emit_loss_mask {
                        state.loss_words.clear();
                        state.loss_words.extend_from_slice(&scratch.losses.measurements);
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

    fn has_lossy_types(&self) -> bool {
        let mut types = self.gadget_types.iter().filter_map(|gadget_type| gadget_type.base.as_ref());
        types.any(can_lose_qubits)
    }

    /// The name of the next gadget in which a qubit can get lost. Reads the program only if there is such a type.
    fn lossy_gadget(&mut self) -> Result<Option<String>> {
        if !self.has_lossy_types() {
            return Ok(None);
        }
        let types = self.gadget_types.iter().filter_map(|gadget_type| gadget_type.base.as_ref());
        let lossy: HashMap<u64, String> = types
            .filter(|base| can_lose_qubits(base))
            .map(|base| (base.gtype, base.name.clone()))
            .collect();
        while let Some(bytes) = self.next_instruction()? {
            let gadget = StreamedInstruction::decode(bytes)?.gadget;
            if let Some(name) = gadget.and_then(|gadget| lossy.get(&gadget.gtype)) {
                return Ok(Some(name.clone()));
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

    /// The positions of the entries, for a [`linear::BitMap`] from the columns to the rows.
    fn terms(&self, rows: &[usize], columns: &[usize]) -> Vec<(usize, usize)> {
        let entries = self.rows.iter().zip(rows);
        entries
            .flat_map(|(entries, &row)| entries.iter().map(move |&column| (row, columns[column as usize])))
            .collect()
    }

    /// The rows whose parity `modifier` changes. Column `k` has the value of bit `columns[k]` of `words`.
    fn changed_rows(
        &self,
        modifier: Option<&bin::BitMatrixModifier>,
        words: &[u64],
        columns: &[usize],
    ) -> Result<Vec<usize>> {
        let Some(modified) = self.modified(modifier)? else {
            return Ok(vec![]);
        };
        let value = |column: usize| linear::bit(words, columns[column]);
        let changes = |&row: &usize| self.row_parity(row, value) != modified.row_parity(row, value);
        Ok((0..self.rows.len()).filter(changes).collect())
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

/// Events with the same total probability, which are drawn together.
struct Class {
    rate: Rate,
    events: ClassEvents,
}

/// For each event its first error and its shape, a place in [`TypePlan::shapes`].
enum ClassEvents {
    /// All have the same shape, so their errors are at equal distances. In a circuit, this is so for most classes, and
    /// it saves a look at a table for every event that happens.
    Equal {
        first: u32,
        errors: u32,
        count: u32,
        shape: u32,
    },
    Mixed(Vec<(u32, u32)>),
}

impl ClassEvents {
    /// The events `(first error, shape)`, which have consecutive errors, for the cumulative probabilities `shapes`.
    fn new(events: Vec<(u32, u32)>, shapes: &[Vec<f64>]) -> Self {
        let (first, shape) = events[0];
        if events.iter().any(|event| event.1 != shape) {
            return Self::Mixed(events);
        }
        Self::Equal {
            first,
            errors: shapes[shape as usize].len() as u32,
            count: events.len() as u32,
            shape,
        }
    }

    fn get(&self, index: u64) -> Option<(u32, u32)> {
        match *self {
            Self::Equal {
                first,
                errors,
                count,
                shape,
            } => (index < u64::from(count)).then(|| (first + index as u32 * errors, shape)),
            Self::Mixed(ref events) => events.get(usize::try_from(index).ok()?).copied(),
        }
    }
}

/// Group events by their total probability, in the order in which the library's gadget types first have one.
fn classify(totals: impl Iterator<Item = f64>, class_numbers: &mut HashMap<u64, usize>) -> Vec<(Rate, Vec<usize>)> {
    let mut classes: BTreeMap<usize, (Rate, Vec<usize>)> = BTreeMap::new();
    for (event, total) in totals.enumerate() {
        let next = class_numbers.len();
        let number = *class_numbers.entry(total.to_bits()).or_insert(next);
        let (_, events) = classes.entry(number).or_insert_with(|| (Rate::new(total), vec![]));
        events.push(event);
    }
    classes.into_values().collect()
}

/// The value of a measurement: the parity of `constraints` and of `others`, which are earlier measurements.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Rule {
    constraints: Vec<u32>,
    others: Vec<u32>,
}

/// Back-substitution program for local measurements.
///
/// Constraint `k < finished.len()` is finished check `k`; the rest are readouts.
#[derive(Clone, Debug, Default)]
struct SolvePlan {
    /// One for each measurement, or `None` if it is random.
    rules: Vec<Option<Rule>>,
    /// Constraint combinations that must have even parity.
    dependencies: Vec<Vec<u32>>,
}

#[derive(Default)]
struct BitRow(Vec<u64>);

impl BitRow {
    fn new(bits: usize) -> Self {
        Self(vec![0; bits.div_ceil(64)])
    }
    fn set(&mut self, index: usize) {
        self.0[index / 64] |= 1 << (index & 63);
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
        linear::ones(&self.0)
    }
    fn last(&self) -> Option<usize> {
        let index = self.0.iter().rposition(|&word| word != 0)?;
        Some(index * 64 + 63 - self.0[index].leading_zeros() as usize)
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
        // The unused rows by their last measurement. None of them has a measurement after the current column.
        let mut by_last = vec![vec![]; measurements];
        for (row, (variables, _)) in rows.iter().enumerate() {
            if let Some(last) = variables.last() {
                by_last[last].push(row);
            }
        }
        for column in (0..measurements).rev() {
            let candidates = std::mem::take(&mut by_last[column]);
            let Some(&chosen) = candidates.iter().min_by_key(|&&row| (rows[row].0.count(), row)) else {
                continue;
            };
            used[chosen] = true;
            pivot_row[column] = chosen;
            let pivot = std::mem::take(&mut rows[chosen]);
            for row in candidates.into_iter().filter(|&row| row != chosen) {
                rows[row].0.xor(&pivot.0);
                rows[row].1.xor(&pivot.1);
                if let Some(last) = rows[row].0.last() {
                    by_last[last].push(row);
                }
            }
            rows[chosen] = pivot;
        }
        let indices = |row: &BitRow| row.ones().map(|index| index as u32).collect::<Vec<_>>();
        let rules = pivot_row.iter().enumerate().map(|(column, &row)| {
            let (variables, combination) = rows.get(row)?;
            let mut others = indices(variables);
            others.retain(|&other| other as usize != column);
            Some(Rule {
                constraints: indices(combination),
                others,
            })
        });
        let unused = rows.iter().zip(&used).filter(|(_, used)| !**used);
        Self {
            rules: rules.collect(),
            dependencies: unused.map(|((_, combination), _)| indices(combination)).collect(),
        }
    }
}

struct TypePlan {
    name: String,
    num_measurements: usize,
    num_readouts: usize,
    inputs: Vec<PortShape>,
    outputs: Vec<PortShape>,
    num_output_observables: usize,
    finished: Vec<CheckTerms>,
    unfinished: Vec<CheckTerms>,
    words: WordPlan,
    correction_propagation: SparseRows,
    readout_propagation: SparseRows,
    logical_correction: SparseRows,
    physical_correction: SparseRows,
    /// The errors, in the order in which [`Self::classes`] have them.
    errors: Vec<ErrorEffect>,
    error_probabilities: Vec<f64>,
    /// The place in `errors` of every error of the gadget type.
    numbers: Vec<u32>,
    clifford_proxy: Option<clifford_proxy::CliffordProxy>,
    /// The errors of each event, in the order of the gadget type.
    events: Vec<Range<u32>>,
    classes: Vec<Class>,
    /// The distinct cumulative probabilities of an event's errors.
    shapes: Vec<Vec<f64>>,
    /// Optional compiled Pauli-envelope loss model for approximate loss sampling.
    loss: Option<LossPlan>,
}

struct SamplerLibrary {
    types: HashMap<u64, TypePlan>,
}

#[derive(Clone, Copy)]
struct PortShape {
    ptype: u64,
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
                        ptype: base.ptype,
                        stabilizers: port.stabilizers.len(),
                        observables: base.observables.len(),
                        qubits: usize::try_from(base.n)
                            .map_err(|_| JitSampleError::Invalid("port qubit count exceeds usize".into()))?,
                    },
                ))
            })
            .collect::<Result<_>>()?;
        // Losses have classes of their own, so that they do not change the errors of other gadgets for a seed.
        let (mut error_classes, mut loss_classes) = (HashMap::new(), HashMap::new());
        let mut types = HashMap::new();
        for gadget_type in gadget_types {
            let plan = TypePlan::new(gadget_type, &ports, &mut error_classes, &mut loss_classes)?;
            let gtype = gadget_type.base.as_ref().unwrap().gtype;
            if types.insert(gtype, plan).is_some() {
                return invalid(format!("duplicate gadget type {gtype}"));
            }
        }
        Ok(Self { types })
    }
}

impl TypePlan {
    fn new(
        gadget_type: &jit::JitGadgetType,
        ports: &HashMap<u64, PortShape>,
        error_classes: &mut HashMap<u64, usize>,
        loss_classes: &mut HashMap<u64, usize>,
    ) -> Result<Self> {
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
            inputs.push(*port);
            input_virtual_offsets.push(num_input_virtual);
            num_input_virtual += port.stabilizers;
            num_input_observables += port.observables;
            num_input_qubits += port.qubits;
        }
        let mut outputs = vec![];
        let mut num_output_qubits = 0;
        for port in &base.outputs {
            let port = shape(port)?;
            outputs.push(*port);
            num_output_qubits += port.qubits;
        }
        let num_output_observables: usize = outputs.iter().map(|port| port.observables).sum();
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
        if unfinished.len() != outputs.iter().map(|port| port.stabilizers).sum::<usize>() {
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

        let is_in_range = |effect: &ErrorEffect| {
            let below = |indices: &[u32], count: usize| indices.iter().all(|&index| (index as usize) < count);
            below(&effect.finished, finished.len())
                && below(&effect.unfinished, unfinished.len())
                && below(&effect.readouts, num_readouts)
                && below(&effect.residual, num_output_observables)
        };
        let mut clifford_proxy = clifford_proxy::CliffordProxy::parse(gadget_type, is_in_range).map_err(&context)?;
        let mut errors = vec![];
        let mut error_probabilities = vec![];
        let num_losses = base.loss_model.as_ref().map_or(0, |model| model.losses.len());
        let mut links = Links::new(gadget_type.errors.len(), num_losses);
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
            let metadata = error_base.and_then(|base| base.metadata.as_ref());
            links.add(Row::Error(index), metadata).map_err(&context)?;
        }
        let limits = Limits {
            errors: errors.len(),
            input_qubits: num_input_qubits,
            output_qubits: num_output_qubits,
            measurements: num_measurements,
        };
        let loss_model = base.loss_model.as_ref();
        let loss = loss_model.map(|model| LossPlan::new(model, limits, &mut links)).transpose();
        let mut loss = loss.map_err(&context)?;
        let nodes = loss.as_ref().map_or(&[][..], |loss| &loss.nodes);
        let probability = |row: Row| match row {
            Row::Error(index) => error_probabilities[index],
            Row::Loss(index) => nodes[index].probability,
        };
        let events = links.events(nodes, probability).map_err(&context)?;
        let (loss_events, events): (Vec<_>, Vec<_>) = events.into_iter().partition(loss::Event::has_loss);
        // Number the errors as they are drawn, so that those of an event are consecutive.
        let (mut order, mut ranges) = (vec![], vec![0..0; events.len()]);
        let (mut shapes, mut shape_numbers) = (vec![], HashMap::new());
        let by_class = classify(events.iter().map(|event| event.total), error_classes);
        let classes = by_class.into_iter().map(|(rate, numbers)| {
            let events = numbers.into_iter().map(|number| {
                let event = &events[number];
                let first = order.len() as u32;
                order.extend(event.rows.iter().filter_map(|row| match row {
                    Row::Error(error) => Some(*error as u32),
                    Row::Loss(_) => None,
                }));
                ranges[number] = first..order.len() as u32;
                let bits: Vec<u64> = event.cumulative.iter().map(|cumulative| cumulative.to_bits()).collect();
                let shape = *shape_numbers.entry(bits).or_insert_with(|| {
                    shapes.push(event.cumulative.clone());
                    shapes.len() as u32 - 1
                });
                (first, shape)
            });
            let events = events.collect();
            Class {
                rate,
                events: ClassEvents::new(events, &shapes),
            }
        });
        let classes = classes.collect();
        let is_drawn: HashSet<u32> = order.iter().copied().collect();
        order.extend((0..errors.len() as u32).filter(|error| !is_drawn.contains(error)));
        let mut numbers = vec![0; errors.len()];
        for (number, &error) in (0..).zip(&order) {
            numbers[error as usize] = number;
        }
        let errors: Vec<ErrorEffect> = order
            .iter()
            .map(|&error| std::mem::take(&mut errors[error as usize]))
            .collect();
        let error_probabilities: Vec<f64> = order.iter().map(|&error| error_probabilities[error as usize]).collect();
        if let Some(clifford_proxy) = &mut clifford_proxy {
            clifford_proxy.reorder_errors(&order);
        }
        if let Some(loss_plan) = loss.as_mut() {
            loss_plan.classes = classify(loss_events.iter().map(|event| event.total), loss_classes);
            loss_plan.events = loss_events;
        }
        let words = WordPlan::new(
            (&inputs, &outputs),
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
            num_output_observables,
            finished,
            unfinished,
            words,
            correction_propagation,
            readout_propagation,
            logical_correction,
            physical_correction,
            errors,
            error_probabilities,
            numbers,
            clifford_proxy,
            events: ranges,
            classes,
            shapes,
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

#[derive(Debug)]
struct PortState {
    ptype: u64,
    /// The stabilizer values, then the observables of the Pauli frame, packed.
    bits: Vec<u64>,
    lost_qubits: Vec<u32>,
}

/// Readouts a later remote conditional correction still reads.
struct RetainedReadouts {
    remaining: u64,
    first_readout: u64,
    count: u64,
    position: u64,
}

/// Mix `value` into a well-distributed 64-bit seed (the `SplitMix64` finalizer).
pub(crate) fn mix(value: u64) -> u64 {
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
    connectors: Range<usize>,
    remote_readouts: Range<usize>,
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
}

/// Buffers a worker reuses across gadgets.
#[derive(Default)]
struct Scratch {
    state: Vec<u64>,
    losses: Losses,
    fired: Vec<u32>,
    footprints: Vec<Footprint>,
    outputs: Vec<PortState>,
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

    /// Set the first `count` bits of `words`, which are 0, to the next flips.
    fn fill(&mut self, count: usize, words: &mut [u64]) {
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

/// Attempts of a gadget between two calls of [`Call::is_interrupted`].
const INTERRUPT_INTERVAL: u64 = 1 << 8;

/// What one instance of a gadget adds to its type, apart from its input ports.
#[derive(Default)]
struct Call<'a> {
    /// Selects the random numbers; see [`gadget_seed`].
    seed: u64,
    fixed_gauge: bool,
    modifier: Option<&'a bin::GadgetModifier>,
    probability_modifier: Option<&'a bin::ProbabilityModifier>,
    /// The values that the remote conditional correction of `modifier` reads.
    remote_readouts: &'a [u8],
    /// Attempt the gadget, which must have no inputs, until its errors flip no finished check.
    max_attempts: Option<u64>,
    /// Asked now and then between attempts whether to give up.
    is_interrupted: Option<&'a dyn Fn() -> bool>,
}

/// What [`TypePlan::sample`] did.
#[derive(Default)]
struct Sampled {
    attempts: u64,
    errors: u64,
    losses: u64,
    loss_measurements: u64,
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

impl ShotState<'_> {
    /// Sample a serialized gadget instruction once its input ports and the readouts it reads are available.
    ///
    /// Returns the number of measurements, whose values are the first bits of `scratch.state`.
    fn process(&self, job: &GadgetJob, scratch: &mut Scratch) -> Result<usize> {
        let instruction = StreamedInstruction::decode(job.bytes.as_slice())?;
        let gadget = instruction
            .gadget
            .as_ref()
            .ok_or_else(|| JitSampleError::Invalid("JIT instruction without gadget".into()))?;
        let gid = job.gid;
        let plan = self
            .library
            .types
            .get(&gadget.gtype)
            .ok_or_else(|| JitSampleError::Invalid(format!("gid {gid} uses unknown gadget type {}", gadget.gtype)))?;
        let fail = |message: String| JitSampleError::Invalid(format!("gid {gid} ({}): {message}", plan.name));
        let inputs: Vec<PortState> = gadget
            .connectors
            .iter()
            .map(|connector| {
                self.ports.take((connector.gid, connector.port)).ok_or_else(|| {
                    fail(format!(
                        "input gid {} port {} is unknown or already consumed",
                        connector.gid, connector.port
                    ))
                })
            })
            .collect::<Result<_>>()?;
        let first_readout = job.first_readout;
        let assertions = parse_assertions(&gadget.metadata, first_readout, plan.num_readouts as u64).map_err(fail)?;
        let mut asserted: Vec<Assumed> = assertions
            .iter()
            .map(|(pivot, others, expected)| {
                let (local, earlier): (Vec<u64>, Vec<u64>) = others.iter().partition(|&&other| other >= first_readout);
                Assumed {
                    readout: (pivot - first_readout) as usize,
                    others: local.iter().map(|other| (other - first_readout) as usize).collect(),
                    value: earlier
                        .iter()
                        .fold(*expected, |sum, &other| sum ^ (self.readouts.get(other) != 0)),
                }
            })
            .collect();
        asserted.sort_by_key(|assumed| assumed.readout);
        let remote_readouts: Vec<u8> = job.remote_readouts.iter().map(|&index| self.readouts.get(index)).collect();
        let call = Call {
            seed: gadget_seed(self.shot_seed, job.position),
            fixed_gauge: self.fixed_gauge,
            modifier: gadget.modifier.as_ref(),
            probability_modifier: instruction.probability_modifier.as_ref(),
            remote_readouts: &remote_readouts,
            max_attempts: None,
            is_interrupted: None,
        };
        let sampled = plan
            .sample(&call, inputs.iter(), &asserted, scratch)
            .map_err(|error| fail(error.to_string()))?;
        for (sum, count) in [
            (&self.errors, sampled.errors),
            (&self.losses, sampled.losses),
            (&self.loss_measurements, sampled.loss_measurements),
        ] {
            sum.fetch_add(count, std::sync::atomic::Ordering::Relaxed);
        }
        let readouts = plan.readouts(scratch);
        for readout in (0..plan.num_readouts).filter(|&readout| linear::bit(readouts, readout) != 0) {
            self.readouts.set(first_readout + readout as u64);
        }
        for (port, state) in (0..).zip(scratch.outputs.drain(..)) {
            self.ports.insert((gid, port), state);
        }
        Ok(plan.num_measurements)
    }
}

impl TypePlan {
    /// The probabilities of [`Self::errors`] with the changes of `modifier`.
    fn modified_error_probabilities(&self, modifier: &bin::ProbabilityModifier) -> Result<Vec<f64>> {
        let mut probabilities = self.error_probabilities.clone();
        if !modifier.probabilities.is_empty() {
            if modifier.probabilities.len() != probabilities.len() {
                return invalid(format!("probability modifier for {} has the wrong length", self.name));
            }
            for (&number, &probability) in self.numbers.iter().zip(&modifier.probabilities) {
                probabilities[number as usize] = probability;
            }
        }
        for (&index, &probability) in modifier.sparse_indices.iter().zip(&modifier.sparse_probabilities) {
            let Some(&number) = self.numbers.get(index as usize) else {
                return invalid("sparse probability index out of range");
            };
            probabilities[number as usize] = probability;
        }
        Ok(probabilities)
    }

    /// Collect the places of the errors that happen in `fired`.
    fn sample_errors(
        &self,
        modifier: Option<&bin::ProbabilityModifier>,
        draws: &mut Draws,
        fired: &mut Vec<u32>,
    ) -> Result<()> {
        fired.clear();
        if let Some(modifier) = modifier {
            let probabilities = self.modified_error_probabilities(modifier)?;
            for event in &self.events {
                let probabilities = event.clone().map(|error| probabilities[error as usize]);
                let chosen = draws::happening(probabilities, draws.uniform());
                fired.extend(chosen.map(|chosen| event.start + chosen as u32));
            }
            return Ok(());
        }
        for class in &self.classes {
            let mut next = draws.failures(class.rate);
            while let Some((first, shape)) = class.events.get(next) {
                let cumulative = &self.shapes[shape as usize];
                let mut chosen = 0;
                if cumulative.len() > 1 {
                    let total = cumulative[cumulative.len() - 1].min(1.0);
                    chosen = draws::choose(cumulative, draws.uniform() * total) as u32;
                }
                fired.push(first + chosen);
                next += 1 + draws.failures(class.rate);
            }
        }
        Ok(())
    }

    /// Sample one instance of the gadget.
    ///
    /// Leaves its [`Self::measurements`], [`Self::readouts`], losses and output ports in `scratch`.
    /// `assumed` has the values of some readouts, in order. Of the others, those that the checks determine get the only
    /// value that agrees with these, and the rest are random.
    #[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
    fn sample<'a>(
        &self,
        call: &Call,
        inputs: impl ExactSizeIterator<Item = &'a PortState>,
        assumed: &[Assumed],
        scratch: &mut Scratch,
    ) -> Result<Sampled> {
        let mut draws = Draws::new(Xoshiro256PlusPlus::seed_from_u64(call.seed));
        let mut coins = Coins {
            rng: None,
            seed: call.seed,
            fixed_gauge: call.fixed_gauge,
            word: 0,
            remaining: 0,
        };
        let Scratch {
            state,
            losses,
            fired,
            footprints,
            outputs,
        } = scratch;
        let layout = &self.words.layout;

        if inputs.len() != self.inputs.len() {
            return invalid("connected port types differ from the gadget's input ports");
        }
        if call.max_attempts == Some(0) {
            return invalid("max_attempts must be positive");
        }
        if call.max_attempts.is_some() && !self.inputs.is_empty() {
            return invalid("a gadget with input ports cannot be attempted repeatedly");
        }
        if call.max_attempts.is_some() && self.loss.is_some() {
            return invalid("a gadget with a loss model cannot be post-selected");
        }
        self.words.start(state);
        losses.clear(self.num_measurements);
        let mut num_qubits = 0;
        for ((port, shape), words) in inputs.zip(&self.inputs).zip(&layout.inputs) {
            if shape.ptype != port.ptype {
                return invalid("connected port types differ from the gadget's input ports");
            }
            state[words.clone()].copy_from_slice(&port.bits);
            losses.inputs.extend(port.lost_qubits.iter().map(|qubit| num_qubits + qubit));
            num_qubits += shape.qubits as u32;
        }

        let mut sampled = Sampled::default();
        let rotation_effects = loop {
            sampled.attempts += 1;
            self.sample_errors(call.probability_modifier, &mut draws, fired)?;
            if let Some(loss_plan) = &self.loss {
                sampled.losses = losses.sample(self, loss_plan, call.probability_modifier, call.seed, fired)?;
                let lost = losses.measurements.iter().map(|word| u64::from(word.count_ones()));
                sampled.loss_measurements = lost.sum();
            }
            sampled.errors += fired.len() as u64;
            let rotation_effects = self
                .clifford_proxy
                .as_ref()
                .map_or_else(Vec::new, |clifford_proxy| clifford_proxy.sample(fired, || draws.word()));
            let Some(max_attempts) = call.max_attempts else {
                break rotation_effects;
            };
            if !self.flips_a_check(fired, &rotation_effects) {
                break rotation_effects;
            }
            if sampled.attempts >= max_attempts {
                return invalid(format!("a check failed in each of {} attempts", sampled.attempts));
            }
            if sampled.attempts % INTERRUPT_INTERVAL == 0
                && call.is_interrupted.is_some_and(|is_interrupted| is_interrupted())
            {
                return invalid(format!("interrupted after {} attempts", sampled.attempts));
            }
        };
        self.words.apply_errors(fired, footprints, state);
        for effect in rotation_effects {
            self.words.apply_effect(effect, state);
        }

        if let Some(modifier) = call.modifier {
            let change = modifier.readout_propagation_mod.as_ref();
            for readout in self
                .readout_propagation
                .changed_rows(change, state, &layout.input_observables)?
            {
                self.words.toggle_readout(readout, state);
            }
        }
        self.words
            .choose_readouts(self.num_readouts, assumed, || coins.flip() != 0, state);
        coins.fill(layout.free_bits, &mut state[layout.free.clone()]);
        self.words.finish(state);
        if state[layout.dependencies.clone()].iter().any(|&word| word != 0) {
            let given: Vec<String> = assumed.iter().map(|assumed| assumed.readout.to_string()).collect();
            return invalid(if given.is_empty() {
                "redundant checks or readouts cannot satisfy the sampled errors".into()
            } else {
                format!(
                    "redundant checks or readouts cannot satisfy the sampled errors and the given values of logical \
                     readouts {}",
                    given.join(", ")
                )
            });
        }

        if let Some(modifier) = call.modifier {
            let readouts: Vec<usize> = (layout.readouts.start * 64..).take(self.num_readouts).collect();
            let measurements: Vec<usize> = (0..self.num_measurements).collect();
            let mut changed = vec![];
            for (matrix, change, columns) in [
                (
                    &self.correction_propagation,
                    &modifier.correction_propagation_mod,
                    &layout.input_observables,
                ),
                (&self.physical_correction, &modifier.physical_correction_mod, &measurements),
                (&self.logical_correction, &modifier.logical_correction_mod, &readouts),
            ] {
                changed.extend(matrix.changed_rows(change.as_ref(), state, columns)?);
            }
            if let Some(remote) = &modifier.remote_conditional_correction {
                let (rows, columns) = (self.num_output_observables, call.remote_readouts.len());
                let correction = SparseRows::new(remote.correction.as_ref(), rows, columns, "remote correction")?;
                let value = |readout: usize| call.remote_readouts[readout];
                changed.extend((0..rows).filter(|&row| correction.row_parity(row, value) != 0));
            }
            for row in changed {
                linear::toggle(state, layout.output_observables[row]);
            }
        }

        outputs.clear();
        let mut qubit_start = 0;
        for (shape, words) in self.outputs.iter().zip(&layout.outputs) {
            let qubits = qubit_start..qubit_start + shape.qubits as u32;
            qubit_start = qubits.end;
            let own = losses.outputs.iter().filter(|qubit| qubits.contains(*qubit));
            outputs.push(PortState {
                ptype: shape.ptype,
                bits: state[words.clone()].to_vec(),
                lost_qubits: own.map(|qubit| qubit - qubits.start).collect(),
            });
        }
        // Report 0 for lost measurements, like QDK's placeholder. The output ports have the true values.
        for (word, lost) in state.iter_mut().zip(&losses.measurements) {
            *word &= !lost;
        }
        Ok(sampled)
    }

    /// The packed measurements of the gadget that [`Self::sample`] sampled last with `scratch`.
    fn measurements<'a>(&self, scratch: &'a Scratch) -> &'a [u64] {
        &scratch.state[..self.num_measurements.div_ceil(64)]
    }

    /// The packed logical readouts, without any error, of the gadget that [`Self::sample`] sampled last with `scratch`.
    fn readouts<'a>(&self, scratch: &'a Scratch) -> &'a [u64] {
        &scratch.state[self.words.layout.readouts.clone()]
    }

    /// Whether `errors` and `effects` together flip a finished check.
    fn flips_a_check(&self, errors: &[u32], effects: &[&ErrorEffect]) -> bool {
        let errors = errors.iter().map(|&error| &self.errors[error as usize]);
        let checks = errors.chain(effects.iter().copied()).flat_map(|effect| &effect.finished);
        !linear::cancel_pairs(checks.copied().collect()).is_empty()
    }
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
