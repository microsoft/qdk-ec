//! The static simulator's replay of offline samples, for static programs too
//! large for memory; selected by its `samples_filepath`, as for the JIT
//! simulator.
//!
//! It drives the local static controller, which streams the same program to
//! its coordinator (`stream_program` in its configuration) and returns each
//! gadget's readouts as the coordinator decodes them. Each shot:
//!
//! - a schedule thread reads the program for each gadget's measurement count,
//!   PROGRAM completion time, readout range, and `ASSERT_EQ` rows;
//! - a delivery thread takes the shot's measurements from a Stim `b8` stream
//!   (see [`SampleStream`]), executes each gadget its registration lead before
//!   its scheduled completion, and delivers each group of equally timed
//!   gadgets at that completion;
//! - a readout thread receives the readouts as the coordinator finishes them
//!   and times each from the scheduled completion of its own gadget to its
//!   arrival here, so latency is measured as a client of the decoding system
//!   perceives it. A readout waiting for later gadgets' measurements, as most
//!   intermediate readouts do, includes that wait. When the coordinator
//!   reports the latest gadget a readout depended on (`latest_input_gid`), it
//!   is also timed from that gadget's scheduled completion: the latency the
//!   decoding system adds.
//!
//! Memory depends on the coordinator's live gadgets and backlog, not the program
//! length. A shot is a logical error when a decoded readout parity differs from
//! its `ASSERT_EQ` value. Each shot prints one JSON line; the aggregate of the
//! measured shots is printed last and written to `output`.

use super::latency_series::LatencySeries;
use crate::controller::static_controller::{StaticController, static_controller_server};
use crate::misc::bit_vector;
use crate::misc::log_histogram::LogHistogram;
use crate::misc::program_stream::ProgramStream;
use crate::misc::sample_stream::{DEFAULT_READ_AHEAD, SampleStream};
use crate::simulator::program_timing::gadget_timing;
use crate::util::BitVector;
use hashbrown::{HashMap, HashSet};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};
use tokio::sync::oneshot::Sender;

/// Words of a [`DecodedReadouts`] chunk: 2^22 readouts in 512 KiB.
const DECODED_CHUNK_WORDS: usize = 1 << 16;
/// Chunks a [`DecodedReadouts`] holds in memory at once, 2 GiB at its chunk
/// size: a readout arriving further ahead of the earliest one still awaited
/// fails the shot instead of exhausting memory.
const MAX_RESIDENT_CHUNKS: usize = 1 << 12;

/// A chunk of decoded readout bits and how many of its readouts arrived.
struct DecodedChunk {
    words: Box<[u64]>,
    received: usize,
}

/// A shot's decoded readout bits, which its assertions read once it ends.
///
/// Memory stays bounded however long the shot: once every readout of a chunk
/// has arrived, a writer thread stores it in an unlinked temporary file, which
/// the page cache holds rather than this process, and returns the buffer for
/// reuse. Only chunks still receiving readouts stay in memory. The readout
/// thread, which times every readout, never waits for the disk.
pub(super) struct DecodedReadouts {
    chunk_words: usize,
    /// Chunks from `first_chunk` on; `None` once stored.
    resident: VecDeque<Option<DecodedChunk>>,
    first_chunk: usize,
    stored: Option<mpsc::Sender<(usize, Box<[u64]>)>>,
    recycled: mpsc::Receiver<Box<[u64]>>,
    writer: Option<std::thread::JoinHandle<std::io::Result<std::fs::File>>>,
}

impl DecodedReadouts {
    /// A store whose writer thread runs on `cpus` (the creating thread's when `None`).
    pub(super) fn new(cpus: Option<Vec<usize>>) -> std::io::Result<Self> {
        Self::with_chunk_words(DECODED_CHUNK_WORDS, cpus)
    }

    fn with_chunk_words(chunk_words: usize, cpus: Option<Vec<usize>>) -> std::io::Result<Self> {
        use self::positional_io::FileExt as _;
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "deq-readouts-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)?;
        std::fs::remove_file(&path)?;
        let (stored, chunks) = mpsc::channel::<(usize, Box<[u64]>)>();
        let (recycle, recycled) = mpsc::channel();
        let writer = std::thread::Builder::new().name("deq-readout-store".into()).spawn(move || {
            if let Some(cpus) = cpus {
                crate::misc::topology::bind_current_thread(&cpus)?;
            }
            let mut bytes = Vec::new();
            for (chunk, mut words) in chunks {
                bytes.clear();
                bytes.extend(words.iter().flat_map(|word| word.to_le_bytes()));
                file.write_all_at(&bytes, u64::try_from(chunk * bytes.len()).unwrap())?;
                words.fill(0);
                let _ = recycle.send(words);
            }
            Ok(file)
        })?;
        Ok(Self {
            chunk_words,
            resident: VecDeque::new(),
            first_chunk: 0,
            stored: Some(stored),
            recycled,
            writer: Some(writer),
        })
    }

    fn chunk_bits(&self) -> usize {
        64 * self.chunk_words
    }

    /// Record the `count` readouts from `start` on, whose values are `bits`.
    pub(super) fn record(&mut self, start: usize, count: usize, bits: &BitVector) -> Result<(), String> {
        let chunk_bits = self.chunk_bits();
        let mut index = start;
        while index < start + count {
            let chunk = index / chunk_bits;
            let end = (start + count).min((chunk + 1) * chunk_bits);
            let position = chunk
                .checked_sub(self.first_chunk)
                .ok_or_else(|| format!("readout {index} arrived after its chunk was stored"))?;
            while self.resident.len() <= position {
                if self.resident.len() == MAX_RESIDENT_CHUNKS {
                    return Err(format!(
                        "readout {index} arrived {MAX_RESIDENT_CHUNKS} chunks or more after an earlier readout still awaited"
                    ));
                }
                let words = self
                    .recycled
                    .try_recv()
                    .unwrap_or_else(|_| vec![0; self.chunk_words].into_boxed_slice());
                self.resident.push_back(Some(DecodedChunk { words, received: 0 }));
            }
            let resident = self.resident[position]
                .as_mut()
                .ok_or_else(|| format!("readout {index} arrived after its chunk was stored"))?;
            for readout in index..end {
                if bit_vector::get_bit(bits, u64::try_from(readout - start).unwrap()) {
                    let local = readout - chunk * chunk_bits;
                    // Each readout is recorded once into zeroed words, so adding sets its bit.
                    resident.words[local / 64] += 1 << (local & 63);
                }
            }
            resident.received += end - index;
            if resident.received == chunk_bits {
                let words = self.resident[position].take().unwrap().words;
                self.stored
                    .as_ref()
                    .unwrap()
                    .send((chunk, words))
                    .map_err(|_| "the readout store stopped".to_string())?;
                while matches!(self.resident.front(), Some(None)) {
                    self.resident.pop_front();
                    self.first_chunk += 1;
                }
            }
            index = end;
        }
        Ok(())
    }

    /// Wait for the stored chunks, for reading the shot's readouts.
    pub(super) fn finish(mut self) -> Result<FinishedReadouts, String> {
        drop(self.stored.take());
        let file = self
            .writer
            .take()
            .unwrap()
            .join()
            .map_err(|_| "the readout store panicked".to_string())?
            .map_err(|error| format!("cannot store readouts: {error}"))?;
        Ok(FinishedReadouts {
            chunk_bits: self.chunk_bits(),
            resident: std::mem::take(&mut self.resident),
            first_chunk: self.first_chunk,
            file,
        })
    }
}

/// A finished shot's decoded readouts, partly in memory and partly stored.
pub(super) struct FinishedReadouts {
    chunk_bits: usize,
    resident: VecDeque<Option<DecodedChunk>>,
    first_chunk: usize,
    file: std::fs::File,
}

impl FinishedReadouts {
    pub(super) fn get(&self, index: usize) -> Result<bool, String> {
        use self::positional_io::FileExt as _;
        let chunk = index / self.chunk_bits;
        let local = index % self.chunk_bits;
        let resident = chunk
            .checked_sub(self.first_chunk)
            .and_then(|position| self.resident.get(position));
        match resident {
            Some(Some(resident)) => Ok(resident.words[local / 64] >> (local & 63) & 1 != 0),
            Some(None) | None if chunk < self.first_chunk + self.resident.len() => {
                let mut word = [0; 8];
                let offset = u64::try_from(chunk * self.chunk_bits / 8 + local / 64 * 8).unwrap();
                self.file
                    .read_exact_at(&mut word, offset)
                    .map_err(|error| format!("cannot read stored readout {index}: {error}"))?;
                Ok(u64::from_le_bytes(word) >> (local & 63) & 1 != 0)
            }
            _ => Ok(false),
        }
    }
}

/// A replay, resolved from the static simulator's configuration.
pub struct ReplayConfig {
    /// The timed static program; `None` reads the static controller's.
    pub program: Option<PathBuf>,
    pub samples: PathBuf,
    /// Maximum shots; 0 replays every shot of the samples.
    pub shots: usize,
    /// Stop after this many shots with a logical error; 0 never stops early.
    pub errors: usize,
    /// Leading shots excluded from the aggregate latency.
    pub warmup_shots: usize,
    /// How long before its completion each gadget is executed.
    pub lead: Duration,
    pub cpus: Option<Vec<usize>>,
    pub output: Option<PathBuf>,
    /// Where to write the latency of every so many readouts, and how many.
    pub latency_series: Option<(PathBuf, u64)>,
    /// Recent gadgets whose completion times are kept (a power of two), to time
    /// readouts from the latest input they depended on.
    pub schedule_window: usize,
}

/// The outcome of one shot, as measured by the simulator.
#[derive(Clone, Debug, Default)]
pub struct ShotSummary {
    pub gadgets: usize,
    pub measurements: usize,
    pub readouts: u64,
    pub assertions: usize,
    pub failed_assertions: usize,
    /// Gadgets on whose window the decoder gave up. Their readouts may be early, but are not decoded.
    pub uncorrected_gadgets: u64,
    pub intermediate: LogHistogram,
    pub final_readouts: LogHistogram,
    /// Every readout, timed from the scheduled completion of the latest gadget
    /// whose measurements it depended on, when the coordinator reports it.
    pub from_latest_input: LogHistogram,
    pub scheduled_seconds: f64,
    pub max_late_input_us: f64,
}

impl ShotSummary {
    #[must_use]
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "gadgets": self.gadgets,
            "measurements": self.measurements,
            "readouts": self.readouts,
            "assertions": self.assertions,
            "failed_assertions": self.failed_assertions,
            "logical_error": self.failed_assertions > 0,
            "uncorrected_gadgets": self.uncorrected_gadgets,
            "intermediate": self.intermediate.to_json(),
            "final": self.final_readouts.to_json(),
            "from_latest_input": self.from_latest_input.to_json(),
            "scheduled_seconds": self.scheduled_seconds,
            "max_late_input_us": self.max_late_input_us,
        })
    }
}

/// Peak resident memory of this process, from `/proc/self/status` on Linux.
fn peak_rss_gib() -> Option<f64> {
    peak_rss_gib_in(&std::fs::read_to_string("/proc/self/status").ok()?)
}

/// The peak resident memory (`VmHWM`) in a `/proc/<pid>/status` text.
fn peak_rss_gib_in(status: &str) -> Option<f64> {
    let kib: f64 = status
        .lines()
        .find_map(|line| line.strip_prefix("VmHWM:"))?
        .trim()
        .trim_end_matches("kB")
        .trim()
        .parse()
        .ok()?;
    Some(kib / f64::from(1 << 20))
}

// ---------------------------------------------------------------------------
// Shots

/// What the delivery thread needs for each gadget, in program order.
struct Delivery {
    completion_ns: u64,
    measurements: usize,
}

/// A scheduled gadget whose readouts have not arrived: its completion and
/// readout range.
struct Outstanding {
    completion_ns: u64,
    readout_start: u64,
    readout_count: u32,
}

/// The scheduled gadgets for the readout thread, and the shot's shared state.
struct Schedule {
    /// Recent gadgets' completions, by gid.
    completion_ns: Box<[AtomicU64]>,
    mask: usize,
    /// Gadgets whose readouts have not arrived, however long they wait.
    outstanding: Mutex<HashMap<usize, Outstanding>>,
    scheduled: AtomicUsize,
    total_readouts: AtomicU64,
    final_completion_ns: AtomicU64,
    assertions: Mutex<Vec<(Vec<u64>, bool)>>,
    failed: AtomicBool,
    error: Mutex<Option<String>>,
}

impl Schedule {
    fn new(slots: usize) -> Self {
        Self {
            completion_ns: (0..slots).map(|_| AtomicU64::new(0)).collect(),
            mask: slots - 1,
            outstanding: Mutex::new(HashMap::new()),
            scheduled: AtomicUsize::new(0),
            total_readouts: AtomicU64::new(u64::MAX),
            final_completion_ns: AtomicU64::new(u64::MAX),
            assertions: Mutex::new(Vec::new()),
            failed: AtomicBool::new(false),
            error: Mutex::new(None),
        }
    }

    fn fail(&self, error: String) {
        self.error.lock().unwrap().get_or_insert(error);
        self.failed.store(true, Ordering::Release);
    }

    /// The completion of a recently scheduled gadget.
    fn completion_ns(&self, gid: usize) -> Result<u64, String> {
        let scheduled = self.scheduled.load(Ordering::Acquire);
        if gid >= scheduled || gid + self.mask < scheduled {
            return Err(format!(
                "a readout depended on gadget {}, outside the last {} gadgets scheduled",
                gid + 1,
                self.mask + 1
            ));
        }
        Ok(self.completion_ns[gid & self.mask].load(Ordering::Relaxed))
    }
}

fn absolute(id: u64) -> Result<usize, String> {
    usize::try_from(id)
        .ok()
        .and_then(|id| id.checked_sub(1))
        .ok_or_else(|| format!("invalid gadget ID {id}"))
}

/// The simulator's CPUs by thread role; see [`StaticStreamSimulatorConfig::cpus`].
struct Placement {
    delivery: Option<Vec<usize>>,
    readout: Option<Vec<usize>>,
    readers: Option<Vec<usize>>,
    /// Whether the delivery and readout threads have CPUs of their own.
    dedicated: bool,
}

impl Placement {
    fn new(cpus: Option<Vec<usize>>) -> Self {
        match cpus {
            Some(cpus) if cpus.len() >= 3 => Self {
                delivery: Some(vec![cpus[0]]),
                readout: Some(vec![cpus[1]]),
                readers: Some(cpus[2..].to_vec()),
                dedicated: true,
            },
            cpus => Self {
                delivery: cpus.clone(),
                readout: cpus.clone(),
                readers: cpus,
                dedicated: false,
            },
        }
    }
}

fn bind(cpus: Option<&[usize]>) -> Result<(), String> {
    cpus.map_or(Ok(()), crate::misc::topology::bind_current_thread)
        .map_err(|error| error.to_string())
}

fn schedule_shot(
    program: &std::path::Path,
    schedule: &Schedule,
    deliveries: &mpsc::SyncSender<Delivery>,
) -> Result<(), String> {
    let mut stream = ProgramStream::open(program)?;
    let lossy: HashSet<u64> = (stream.gadget_types.iter())
        .filter(|kind| crate::jit::sampler::can_lose_qubits(kind))
        .map(|kind| kind.gtype)
        .collect();
    let kinds: HashMap<u64, (usize, u32)> = stream
        .gadget_types
        .iter()
        .map(|kind| Ok((kind.gtype, (kind.measurements.len(), u32::try_from(kind.readouts.len())?))))
        .collect::<Result<_, std::num::TryFromIntError>>()
        .map_err(|error| error.to_string())?;
    let mut gid = 0;
    let mut readout_start = 0;
    while let Some(instruction) = stream.next_instruction()? {
        if schedule.failed.load(Ordering::Acquire) {
            return Ok(());
        }
        let crate::bin::instruction::Create::Gadget(gadget) = instruction else {
            continue;
        };
        if absolute(gadget.gid)? != gid {
            return Err("gadget instructions must have ascending dense IDs".into());
        }
        let &(measurements, readouts) = kinds
            .get(&gadget.gtype)
            .ok_or_else(|| format!("unknown gadget type {}", gadget.gtype))?;
        if lossy.contains(&gadget.gtype) {
            return Err("the program can lose qubits, whose measurements read 0 in the samples; \
                        use deq simulate timing --loss-b8 to decode them with their loss mask"
                .into());
        }
        let (start, duration) = gadget_timing(&gadget)?.ok_or("replaying samples needs PROGRAM timing on every gadget")?;
        let completion_ns = start.checked_add(duration).ok_or("gadget completion overflows")?;
        schedule.completion_ns[gid & schedule.mask].store(completion_ns, Ordering::Relaxed);
        schedule.outstanding.lock().unwrap().insert(
            gid,
            Outstanding {
                completion_ns,
                readout_start,
                readout_count: readouts,
            },
        );
        gid += 1;
        schedule.scheduled.store(gid, Ordering::Release);
        if let Some(metadata) = &gadget.metadata {
            let rows = crate::jit::sampler::assertion_rows(metadata)?;
            if !rows.is_empty() {
                schedule.assertions.lock().unwrap().extend(rows);
            }
        }
        readout_start += u64::from(readouts);
        deliveries
            .send(Delivery {
                completion_ns,
                measurements,
            })
            .map_err(|_| "delivery stopped before the end of the program".to_string())?;
    }
    schedule.total_readouts.store(readout_start, Ordering::Release);
    Ok(())
}

/// When a shot's gadgets are executed and delivered, and how the delivery
/// thread waits for them.
#[derive(Clone, Copy)]
struct Pace {
    /// The instant program time zero maps to.
    origin: Instant,
    /// How long before its completion each gadget is executed.
    lead: Duration,
    /// Whether the delivery thread polls on a CPU of its own instead of
    /// sleeping: a sleeping thread wakes late by the OS wakeup and, on an
    /// otherwise idle CPU, its idle-state exit latency.
    spin: bool,
}

/// Execute every gadget `pace.lead` before its completion and deliver its
/// measurements at its completion, receiving each scheduled gadget from
/// `next_delivery` as it is needed; returns the gadget and measurement counts
/// and the latest delivery's lateness.
///
/// `execute_through(gadgets)` executes the program through its first `gadgets`
/// gadgets, and `decode_through(measurements, gadgets)` delivers the
/// measurements completing them.
fn deliver_shot(
    samples: &mut SampleStream,
    mut next_delivery: impl FnMut() -> Option<Delivery>,
    schedule: &Schedule,
    pace: Pace,
    mut execute_through: impl FnMut(usize) -> Result<(), String>,
    mut decode_through: impl FnMut(BitVector, usize) -> Result<(), String>,
) -> Result<(usize, usize, u64), String> {
    let Pace { origin, lead, spin } = pace;
    let wait = |deadline: Instant| {
        if spin {
            while Instant::now().cmp(&deadline).is_lt() {
                std::hint::spin_loop();
            }
        } else {
            crate::misc::deadline::DeadlineTimer::wait_until_blocking(deadline);
        }
    };
    // Scheduled gadgets not yet delivered, from gadget `through` on; the first
    // `executed - through` of them were executed. Without a lead, none is
    // executed ahead, so `executed` stays `through`.
    let mut pending: VecDeque<Delivery> = VecDeque::new();
    let mut scheduled_all = false;
    let mut through = 0;
    let mut executed = 0;
    let mut measurements = 0;
    let mut max_late_ns = 0;
    let lead_ns = u64::try_from(lead.as_nanos()).unwrap_or(u64::MAX);
    let mut receive = |pending: &mut VecDeque<Delivery>, scheduled_all: &mut bool| match next_delivery() {
        Some(delivery) => pending.push_back(delivery),
        None => *scheduled_all = true,
    };
    loop {
        if schedule.failed.load(Ordering::Acquire) {
            return Ok((through, measurements, max_late_ns));
        }
        while pending.len() <= executed - through && !scheduled_all {
            receive(&mut pending, &mut scheduled_all);
        }
        let Some(first) = pending.front() else {
            break;
        };
        let completion = first.completion_ns;
        // Without a lead, this is the first gadget, whose deadline is its completion.
        let execute = pending
            .get(executed - through)
            .map(|delivery| delivery.completion_ns.saturating_sub(lead_ns))
            .filter(|&deadline| deadline < completion);
        if let Some(deadline) = execute {
            wait(origin + Duration::from_nanos(deadline));
            while pending
                .get(executed - through)
                .is_some_and(|delivery| delivery.completion_ns.saturating_sub(lead_ns) <= deadline)
            {
                executed += 1;
                // Only the gadget after those executed is ever pending unexecuted.
                if !scheduled_all {
                    receive(&mut pending, &mut scheduled_all);
                }
            }
            execute_through(executed)?;
            continue;
        }
        while !scheduled_all && pending.back().is_some_and(|delivery| delivery.completion_ns == completion) {
            receive(&mut pending, &mut scheduled_all);
        }
        let mut batch = BitVector::default();
        while pending.front().is_some_and(|delivery| delivery.completion_ns == completion) {
            let delivery = pending.pop_front().unwrap();
            bit_vector::append(&mut batch, &samples.take(delivery.measurements)?);
            measurements += delivery.measurements;
            through += 1;
        }
        executed = executed.max(through);
        // Every gadget completing with this batch was taken, so the next completes at another time.
        if pending.front().is_some_and(|next| next.completion_ns <= completion) {
            return Err("gadget completion times must be nondecreasing".into());
        }
        if pending.is_empty() && scheduled_all {
            // Readouts of the last batch are final readouts.
            schedule.final_completion_ns.store(completion, Ordering::Release);
        }
        let deadline = origin + Duration::from_nanos(completion);
        wait(deadline);
        let late = u64::try_from(Instant::now().saturating_duration_since(deadline).as_nanos()).unwrap_or(u64::MAX);
        max_late_ns = max_late_ns.max(late);
        decode_through(batch, through)?;
    }
    samples.end_shot();
    Ok((through, measurements, max_late_ns))
}

/// Time and record each readout as it arrives, then judge the assertions.
/// Wakes the readout thread when it parks between polls, by calling its unpark.
struct Unpark<F>(F);

impl<F: Fn() + Send + Sync + 'static> std::task::Wake for Unpark<F> {
    fn wake(self: Arc<Self>) {
        (self.0)();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        (self.0)();
    }
}

/// Time and record each readout as it arrives, polling the shot's
/// `DecodeBatch` responses directly, then judge the assertions.
fn consume_shot(
    responses: &mpsc::Receiver<crate::coordinator::ReadoutStream>,
    schedule: &Schedule,
    origin: Instant,
    spin: bool,
    mut series: Option<(&mut LatencySeries, usize)>,
    store_cpus: Option<&[usize]>,
) -> Result<ShotSummary, String> {
    use futures_util::Stream as _;
    let mut summary = ShotSummary::default();
    let mut decoded = DecodedReadouts::new(store_cpus.map(<[usize]>::to_vec))
        .map_err(|error| format!("cannot store readouts: {error}"))?;
    let mut streams = futures_util::stream::SelectAll::new();
    let mut subscribed = true;
    let thread = std::thread::current();
    let waker = std::task::Waker::from(Arc::new(Unpark(move || thread.unpark())));
    let mut context = std::task::Context::from_waker(&waker);
    loop {
        while subscribed {
            match responses.try_recv() {
                Ok(stream) => streams.push(stream),
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => subscribed = false,
            }
        }
        let message = match std::pin::Pin::new(&mut streams).poll_next(&mut context) {
            std::task::Poll::Ready(Some(message)) => message,
            std::task::Poll::Ready(None) if !subscribed => break,
            std::task::Poll::Ready(None) | std::task::Poll::Pending => {
                if schedule.failed.load(Ordering::Acquire) {
                    return Err("the shot failed".into());
                }
                if spin {
                    std::hint::spin_loop();
                } else {
                    std::thread::park_timeout(Duration::from_millis(1));
                }
                continue;
            }
        };
        let arrived = Instant::now();
        let message = message.map_err(|status| format!("decoding failed: {}", status.message()))?;
        let gid = absolute(message.gid)?;
        let Outstanding {
            completion_ns,
            readout_start: start,
            readout_count: count,
        } = schedule
            .outstanding
            .lock()
            .unwrap()
            .remove(&gid)
            .ok_or_else(|| format!("readouts of gadget {} arrived twice or before it was scheduled", gid + 1))?;
        summary.uncorrected_gadgets += u64::from(message.uncorrected);
        let bits = message.readouts.ok_or("readouts without bits")?;
        if bits.size != u64::from(count) {
            return Err(format!(
                "gadget {} returned {} readouts instead of {count}",
                gid + 1,
                bits.size
            ));
        }
        if count == 0 {
            continue;
        }
        decoded.record(
            usize::try_from(start).map_err(|error| error.to_string())?,
            count as usize,
            &bits,
        )?;
        summary.readouts += u64::from(count);
        let scheduled = origin + Duration::from_nanos(completion_ns);
        let latency = u64::try_from(arrived.saturating_duration_since(scheduled).as_nanos()).unwrap_or(u64::MAX);
        let histogram = if completion_ns == schedule.final_completion_ns.load(Ordering::Acquire) {
            &mut summary.final_readouts
        } else {
            &mut summary.intermediate
        };
        histogram.add(latency, u64::from(count));
        if let Some(input) = message.latest_input_gid.checked_sub(1) {
            let input = usize::try_from(input).map_err(|error| error.to_string())?;
            let scheduled = origin + Duration::from_nanos(schedule.completion_ns(input)?);
            let latency = u64::try_from(arrived.saturating_duration_since(scheduled).as_nanos()).unwrap_or(u64::MAX);
            summary.from_latest_input.add(latency, u64::from(count));
            if let Some((series, shot)) = series.as_mut() {
                series.add(
                    *shot,
                    latency,
                    u64::from(count),
                    summary.readouts,
                    arrived.saturating_duration_since(origin),
                );
            }
        }
    }
    if let Some((series, shot)) = series.as_mut() {
        series.end_run(*shot, summary.readouts, origin.elapsed());
    }
    let expected = schedule.total_readouts.load(Ordering::Acquire);
    if summary.readouts != expected {
        return Err(if expected == u64::MAX {
            "the readouts ended before the program was read".into()
        } else {
            format!("the coordinator stopped after {} of {expected} readouts", summary.readouts)
        });
    }
    let decoded = decoded.finish()?;
    let assertions = schedule.assertions.lock().unwrap();
    summary.assertions = assertions.len();
    for (readouts, value) in assertions.iter() {
        let mut parity = false;
        for &index in readouts {
            parity ^= decoded.get(usize::try_from(index).map_err(|error| error.to_string())?)?;
        }
        summary.failed_assertions += usize::from(parity != *value);
    }
    Ok(summary)
}

/// Replay the configured shots through `controller`, then shut the server down.
///
/// # Panics
/// Panics without the local static controller, which alone sends readouts as
/// they arrive and delivers through gadget boundaries, or if a shot fails.
pub async fn run(config: ReplayConfig, controller: crate::controller::ControllerClient, shutdown: Sender<()>) {
    let client = controller
        .static_controller()
        .await
        .expect("cannot reach the static controller");
    let controller = Arc::clone(
        client
            .local()
            .expect("replaying samples needs the local static controller, not --simulator-use-remote-client"),
    );
    let runtime = tokio::runtime::Handle::current();
    let result = tokio::task::spawn_blocking(move || replay(&config, &controller, &runtime, |line| println!("{line}")))
        .await
        .map_err(|error| error.to_string())
        .and_then(|result| result);
    let _ = shutdown.send(());
    match result {
        Ok(summary) => println!("{summary}"),
        Err(error) => panic!("static sample replay failed: {error}"),
    }
}

/// Scheduled gadgets the delivery thread may fall behind the schedule thread.
const DELIVERY_BACKLOG: usize = 65_536;
/// How long after its start a shot's program time begins.
const SHOT_START_DELAY: Duration = Duration::from_millis(20);

/// The instant a shot starting now begins its program time.
fn shot_origin() -> Instant {
    Instant::now() + SHOT_START_DELAY
}

/// `nanoseconds` in units of `unit` nanoseconds.
#[allow(clippy::cast_precision_loss)]
fn nanoseconds_in(nanoseconds: u64, unit: f64) -> f64 {
    nanoseconds as f64 / unit
}

/// Replay the configured shots, passing each shot's JSON line to `report`;
/// returns the aggregate of the measured shots.
fn replay(
    config: &ReplayConfig,
    controller: &Arc<StaticController>,
    runtime: &tokio::runtime::Handle,
    mut report: impl FnMut(&serde_json::Value),
) -> Result<serde_json::Value, String> {
    let program = config
        .program
        .clone()
        .unwrap_or_else(|| PathBuf::from(&controller.config.filepath));
    let placement = Placement::new(config.cpus.clone());
    // This thread stays unpinned: threads the controller starts while it
    // resets a shot inherit its affinity.
    let mut samples = SampleStream::open(&config.samples, DEFAULT_READ_AHEAD, placement.readers.clone())?;
    let lead = config.lead;
    let started = Instant::now();
    let mut series = config
        .latency_series
        .as_ref()
        .map(|(path, readouts)| LatencySeries::create(path, *readouts))
        .transpose()?;
    let mut summaries: Vec<ShotSummary> = Vec::new();
    let mut failed = 0;
    for shot in 0.. {
        if (config.shots != 0 && shot == config.shots)
            || (config.errors != 0 && failed == config.errors)
            || samples.finished()?
        {
            break;
        }
        runtime
            .block_on(static_controller_server::StaticController::reset(
                &**controller,
                tonic::Request::new(()),
            ))
            .map_err(|status| format!("shot {shot} could not start: {}", status.message()))?;
        let readouts = runtime
            .block_on(controller.subscribe_readouts())
            .map_err(|status| status.message().to_string())?;
        let schedule = Schedule::new(config.schedule_window);
        let (delivery_sender, deliveries) = mpsc::sync_channel(DELIVERY_BACKLOG);
        let origin = shot_origin();
        let (summary, delivered) = std::thread::scope(|scope| {
            let (schedule, samples, placement) = (&schedule, &mut samples, &placement);
            let series = series.as_mut().map(|series| (series, shot));
            let program = &program;
            let scheduler = scope.spawn(move || {
                let result =
                    bind(placement.readers.as_deref()).and_then(|()| schedule_shot(program, schedule, &delivery_sender));
                if let Err(error) = &result {
                    schedule.fail(error.clone());
                }
            });
            let delivery = scope.spawn(move || {
                let pace = Pace {
                    origin,
                    lead,
                    spin: placement.dedicated,
                };
                let execute_through = |gadgets| {
                    runtime
                        .block_on(controller.execute_through(gadgets))
                        .map_err(|status| format!("executing through gadget {gadgets} failed: {}", status.message()))
                };
                let decode_through = |batch, through| {
                    let request = crate::coordinator::Outcomes {
                        outcomes: Some(batch),
                        ..Default::default()
                    };
                    runtime
                        .block_on(controller.decode_gadgets_through(tonic::Request::new(request), Some(through)))
                        .map(drop)
                        .map_err(|status| format!("delivery through gadget {through} failed: {}", status.message()))
                };
                let result = bind(placement.delivery.as_deref()).and_then(|()| {
                    deliver_shot(
                        samples,
                        || deliveries.recv().ok(),
                        schedule,
                        pace,
                        execute_through,
                        decode_through,
                    )
                });
                if let Err(error) = &result {
                    schedule.fail(error.clone());
                }
                result
            });
            let consumer = scope.spawn(move || {
                let readout = placement.readout.as_deref();
                let result = bind(readout).and_then(|()| {
                    // The readout store's writer shares the readers' CPUs, not the readout thread's.
                    consume_shot(
                        &readouts,
                        schedule,
                        origin,
                        readout.is_some(),
                        series,
                        placement.readers.as_deref(),
                    )
                });
                if let Err(error) = &result {
                    schedule.fail(error.clone());
                }
                result
            });
            let summary = consumer.join().map_err(|_| "the readout thread panicked".to_string());
            let delivered = delivery.join().map_err(|_| "the delivery thread panicked".to_string());
            let _ = scheduler.join();
            (summary, delivered)
        });
        if let Some(error) = schedule.error.lock().unwrap().clone() {
            return Err(format!("shot {shot}: {error}"));
        }
        let mut summary = summary??;
        let (gadgets, measurements, max_late_ns) = delivered??;
        summary.gadgets = gadgets;
        summary.measurements = measurements;
        summary.max_late_input_us = nanoseconds_in(max_late_ns, 1e3);
        summary.scheduled_seconds = nanoseconds_in(schedule.final_completion_ns.load(Ordering::Acquire), 1e9);
        let mut line = summary.to_json();
        line["shot"] = serde_json::json!(shot);
        line["warmup"] = serde_json::json!(shot < config.warmup_shots);
        line["peak_rss_gib"] = serde_json::json!(peak_rss_gib());
        report(&line);
        failed += usize::from(summary.failed_assertions > 0);
        summaries.push(summary);
    }
    if let Some(series) = series {
        series.finish()?;
    }
    let measured = &summaries[config.warmup_shots.min(summaries.len())..];
    let mut intermediate = LogHistogram::default();
    let mut from_latest_input = LogHistogram::default();
    let mut last = LogHistogram::default();
    for summary in measured {
        intermediate.merge(&summary.intermediate);
        from_latest_input.merge(&summary.from_latest_input);
        last.merge(&summary.final_readouts);
    }
    let aggregate = serde_json::json!({
        "shots": summaries.len(),
        "warmup_shots": config.warmup_shots,
        "logical_error_shots": measured.iter().filter(|summary| summary.failed_assertions > 0).count(),
        "uncorrected_gadgets": measured.iter().map(|summary| summary.uncorrected_gadgets).sum::<u64>(),
        "intermediate": intermediate.to_json(),
        "final": last.to_json(),
        "from_latest_input": from_latest_input.to_json(),
        "wall_seconds": started.elapsed().as_secs_f64(),
        "peak_rss_gib": peak_rss_gib(),
    });
    if let Some(output) = &config.output {
        std::fs::write(output, format!("{aggregate:#}\n")).map_err(|error| format!("{}: {error}", output.display()))?;
    }
    Ok(aggregate)
}

#[cfg(all(test, feature = "mwpm"))]
#[path = "../../../tests/unit/static_replay_test.rs"]
mod tests;

/// Positional access to the readout store: `pwrite`/`pread` on Unix; on
/// Windows, a seek before each access, as only one thread uses the file at a
/// time (the writer, then the finished shot).
mod positional_io {
    use std::io::Result;

    pub(super) trait FileExt {
        fn write_all_at(&self, buffer: &[u8], offset: u64) -> Result<()>;
        fn read_exact_at(&self, buffer: &mut [u8], offset: u64) -> Result<()>;
    }

    impl FileExt for std::fs::File {
        fn write_all_at(&self, buffer: &[u8], offset: u64) -> Result<()> {
            #[cfg(unix)]
            {
                std::os::unix::fs::FileExt::write_all_at(self, buffer, offset)
            }
            #[cfg(windows)]
            {
                use std::io::{Seek as _, Write as _};
                let mut file = self;
                file.seek(std::io::SeekFrom::Start(offset))?;
                file.write_all(buffer)
            }
        }

        fn read_exact_at(&self, buffer: &mut [u8], offset: u64) -> Result<()> {
            #[cfg(unix)]
            {
                std::os::unix::fs::FileExt::read_exact_at(self, buffer, offset)
            }
            #[cfg(windows)]
            {
                use std::io::{Read as _, Seek as _};
                let mut file = self;
                file.seek(std::io::SeekFrom::Start(offset))?;
                file.read_exact(buffer)
            }
        }
    }
}
