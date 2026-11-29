//! A simulator that replays offline samples of a static program too large for memory.
//!
//! It drives the local static controller in pass-through mode, in front of a
//! compiled-window coordinator that reads the same program (`program` in its
//! configuration). Each shot:
//!
//! - a schedule thread reads the program for each gadget's measurement count,
//!   PROGRAM completion time, readout range, and `ASSERT_EQ` rows;
//! - a delivery thread reads the shot's measurements from a Stim `b8` stream
//!   (a file or FIFO, for example `deq sample --fast-dem --b8` output) and
//!   delivers each group of equally timed gadgets at its scheduled completion;
//! - a readout thread receives the readouts as the coordinator finishes them
//!   and times each from the scheduled completion of the latest input it
//!   depends on to its arrival here, so latency is measured as a client of
//!   the decoding system perceives it.
//!
//! Memory depends on the coordinator's lookahead and backlog, not the program
//! length. A shot is a logical error when a decoded readout parity differs from
//! its `ASSERT_EQ` value. Each shot prints one JSON line; the aggregate of the
//! measured shots is printed last and written to `output`.

use super::program_timing::gadget_timing;
use crate::controller::static_controller::{StaticController, static_controller_server};
use crate::coordinator::compiled_window::StreamedReadouts;
use crate::misc::bit_vector;
use crate::misc::program_stream::ProgramStream;
use crate::util::BitVector;
use hashbrown::HashMap;
use serde::{Deserialize, Serialize};
use std::io::Read;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};
use structdoc::StructDoc;
use tokio::sync::oneshot::Sender;

#[derive(Debug, Clone, Serialize, Deserialize, StructDoc)]
#[serde(deny_unknown_fields, default)]
pub struct StaticStreamSimulatorConfig {
    /// timed static program (`.deq.bin`, optionally gzip-compressed); defaults
    /// to the coordinator's `program`
    pub program_filepath: Option<String>,
    /// Stim `b8` measurements of consecutive shots (a file or FIFO), for
    /// example from `deq sample --fast-dem --b8`; a `.gz` name is decompressed
    pub samples_filepath: String,
    /// number of shots
    pub shots: usize,
    /// leading shots excluded from the aggregate latency
    pub warmup_shots: usize,
    /// MiB of the sample stream read ahead of delivery
    pub sample_buffer_mib: usize,
    /// gadgets whose schedule is kept to time late readouts (a power of two)
    pub schedule_slots: usize,
    /// CPUs of the simulator threads: `"auto"` (those the coordinator leaves
    /// free), `"inherit"`, or a CPU list; the readout thread spins on a list
    pub cpus: String,
    /// file receiving the aggregate JSON summary
    pub output: Option<String>,
}

impl Default for StaticStreamSimulatorConfig {
    fn default() -> Self {
        Self {
            program_filepath: None,
            samples_filepath: String::new(),
            shots: 1,
            warmup_shots: 0,
            sample_buffer_mib: 1024,
            schedule_slots: 1 << 20,
            cpus: "auto".into(),
            output: None,
        }
    }
}

/// A latency histogram with one-microsecond buckets.
#[derive(Clone, Debug, Default)]
pub struct Histogram {
    buckets: Vec<u64>,
    count: u64,
    total_ns: u128,
    max_ns: u64,
}

impl Histogram {
    const RESOLUTION_NS: u64 = 1_000;
    const BUCKETS: usize = 1_000_000;

    fn add(&mut self, nanoseconds: u64, weight: u64) {
        if self.buckets.is_empty() {
            self.buckets = vec![0; Self::BUCKETS + 1];
        }
        let bucket = usize::try_from(nanoseconds / Self::RESOLUTION_NS).map_or(Self::BUCKETS, |b| b.min(Self::BUCKETS));
        self.buckets[bucket] += weight;
        self.count += weight;
        self.total_ns += u128::from(nanoseconds) * u128::from(weight);
        self.max_ns = self.max_ns.max(nanoseconds);
    }

    pub fn merge(&mut self, other: &Self) {
        if other.count == 0 {
            return;
        }
        if self.buckets.is_empty() {
            self.buckets = vec![0; Self::BUCKETS + 1];
        }
        for (target, &value) in self.buckets.iter_mut().zip(&other.buckets) {
            *target += value;
        }
        self.count += other.count;
        self.total_ns += other.total_ns;
        self.max_ns = self.max_ns.max(other.max_ns);
    }

    /// Upper bound, in microseconds, of the bucket holding quantile `q`.
    #[must_use]
    pub fn quantile_us(&self, quantile: f64) -> f64 {
        if self.count == 0 {
            return f64::NAN;
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_precision_loss)]
        let rank = ((quantile * self.count as f64).ceil() as u64).clamp(1, self.count);
        let mut seen = 0;
        for (bucket, &value) in self.buckets.iter().enumerate() {
            seen += value;
            if seen >= rank {
                #[allow(clippy::cast_precision_loss)]
                return (bucket + 1) as f64 * (Self::RESOLUTION_NS as f64 / 1e3);
            }
        }
        f64::INFINITY
    }

    #[must_use]
    pub fn to_json(&self) -> serde_json::Value {
        #[allow(clippy::cast_precision_loss)]
        let mean = if self.count == 0 {
            f64::NAN
        } else {
            self.total_ns as f64 / self.count as f64 / 1e3
        };
        #[allow(clippy::cast_precision_loss)]
        let maximum = self.max_ns as f64 / 1e3;
        serde_json::json!({
            "samples": self.count,
            "mean_us": mean,
            "median_us": self.quantile_us(0.5),
            "p90_us": self.quantile_us(0.9),
            "p99_us": self.quantile_us(0.99),
            "p999_us": self.quantile_us(0.999),
            "max_us": maximum,
        })
    }
}

/// The outcome of one shot, as measured by the simulator.
#[derive(Clone, Debug, Default)]
pub struct ShotSummary {
    pub gadgets: usize,
    pub measurements: usize,
    pub readouts: u64,
    pub assertions: usize,
    pub failed_assertions: usize,
    pub intermediate: Histogram,
    pub final_readouts: Histogram,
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
            "intermediate": self.intermediate.to_json(),
            "final": self.final_readouts.to_json(),
            "scheduled_seconds": self.scheduled_seconds,
            "max_late_input_us": self.max_late_input_us,
        })
    }
}

/// Peak resident memory of this process, from `/proc/self/status` on Linux.
fn peak_rss_gib() -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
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
// Samples

/// Consecutive shots of a `b8` stream, read ahead by a background thread and
/// repacked most-significant-bit first like runtime bit vectors.
struct SampleReader {
    chunks: mpsc::Receiver<Result<Vec<u8>, String>>,
    buffer: Vec<u8>,
    bit: usize,
}

impl SampleReader {
    const CHUNK: usize = 8 << 20;

    fn open(path: PathBuf, buffer_bytes: usize) -> Result<Self, String> {
        let mut file =
            crate::jit::sampler::open_sample_file(&path).map_err(|error| format!("{}: {error}", path.display()))?;
        let (sender, chunks) = mpsc::sync_channel((buffer_bytes / Self::CHUNK).max(2));
        std::thread::Builder::new()
            .name("deq-samples".into())
            .spawn(move || {
                loop {
                    let mut chunk = vec![0; Self::CHUNK];
                    let mut filled = 0;
                    while filled < chunk.len() {
                        match file.read(&mut chunk[filled..]) {
                            Ok(0) => break,
                            Ok(read) => filled += read,
                            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                            Err(error) => {
                                let _ = sender.send(Err(error.to_string()));
                                return;
                            }
                        }
                    }
                    chunk.truncate(filled);
                    // b8 stores the first measurement of each byte in its least significant bit.
                    for byte in &mut chunk {
                        *byte = byte.reverse_bits();
                    }
                    let ended = filled == 0;
                    if sender.send(Ok(chunk)).is_err() || ended {
                        return;
                    }
                }
            })
            .map_err(|error| error.to_string())?;
        Ok(Self {
            chunks,
            buffer: Vec::new(),
            bit: 0,
        })
    }

    /// The next `length` measurements.
    fn take(&mut self, length: usize) -> Result<BitVector, String> {
        while self.buffer.len() < (self.bit + length).div_ceil(8) {
            let consumed = self.bit / 8;
            if consumed > Self::CHUNK {
                self.buffer.drain(..consumed);
                self.bit -= consumed * 8;
                continue;
            }
            let chunk = self
                .chunks
                .recv()
                .map_err(|_| "the sample stream ended early".to_string())??;
            if chunk.is_empty() {
                return Err("the sample stream ended before the program".into());
            }
            self.buffer.extend_from_slice(&chunk);
        }
        let bits = bit_vector::slice_bytes(&self.buffer, self.bit, length);
        self.bit += length;
        Ok(bits)
    }

    /// Skip a shot's padding to the next byte.
    fn end_shot(&mut self) {
        self.bit = self.bit.div_ceil(8) * 8;
    }
}

// ---------------------------------------------------------------------------
// Shots

/// What the delivery thread needs for each gadget, in program order.
struct Delivery {
    completion_ns: u64,
    measurements: usize,
}

/// Each scheduled gadget's completion and readout range, kept in a ring for
/// the readout thread, and the shot's shared state.
struct Schedule {
    completion_ns: Box<[AtomicU64]>,
    readout_start: Box<[AtomicU64]>,
    readout_count: Box<[AtomicU32]>,
    mask: usize,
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
            readout_start: (0..slots).map(|_| AtomicU64::new(0)).collect(),
            readout_count: (0..slots).map(|_| AtomicU32::new(0)).collect(),
            mask: slots - 1,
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

    /// The ring slot of a scheduled gadget, if its entry is still held.
    fn slot(&self, gid: usize) -> Result<usize, String> {
        let scheduled = self.scheduled.load(Ordering::Acquire);
        if gid >= scheduled || gid + self.mask < scheduled {
            return Err(format!(
                "a readout of gadget {} arrived outside the schedule window of {} gadgets; increase schedule_slots",
                gid + 1,
                self.mask + 1
            ));
        }
        Ok(gid & self.mask)
    }
}

fn absolute(id: u64) -> Result<usize, String> {
    usize::try_from(id)
        .ok()
        .and_then(|id| id.checked_sub(1))
        .ok_or_else(|| format!("invalid gadget ID {id}"))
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
        let (start, duration) = gadget_timing(&gadget)?.ok_or("static-stream needs PROGRAM timing on every gadget")?;
        let completion_ns = start.checked_add(duration).ok_or("gadget completion overflows")?;
        let slot = gid & schedule.mask;
        schedule.completion_ns[slot].store(completion_ns, Ordering::Relaxed);
        schedule.readout_start[slot].store(readout_start, Ordering::Relaxed);
        schedule.readout_count[slot].store(readouts, Ordering::Relaxed);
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

/// Deliver every gadget's measurements at its completion; returns the
/// gadget and measurement counts and the latest delivery's lateness.
fn deliver_shot(
    controller: &StaticController,
    runtime: &tokio::runtime::Handle,
    samples: &mut SampleReader,
    deliveries: &mpsc::Receiver<Delivery>,
    schedule: &Schedule,
    origin: Instant,
) -> Result<(usize, usize, u64), String> {
    let mut through = 0;
    let mut measurements = 0;
    let mut max_late_ns = 0;
    let mut batch = BitVector::default();
    let mut batch_completion = None;
    let mut send = |batch: &mut BitVector, through: usize, completion_ns: u64| -> Result<(), String> {
        let deadline = origin + Duration::from_nanos(completion_ns);
        crate::misc::deadline::DeadlineTimer::wait_until_blocking(deadline);
        let late = u64::try_from(Instant::now().saturating_duration_since(deadline).as_nanos()).unwrap_or(u64::MAX);
        max_late_ns = max_late_ns.max(late);
        let request = crate::coordinator::Outcomes {
            outcomes: Some(std::mem::take(batch)),
            ..Default::default()
        };
        runtime
            .block_on(controller.decode_gadgets_through(tonic::Request::new(request), Some(through)))
            .map(drop)
            .map_err(|status| format!("delivery through gadget {through} failed: {}", status.message()))
    };
    while let Ok(delivery) = deliveries.recv() {
        if schedule.failed.load(Ordering::Acquire) {
            return Ok((through, measurements, max_late_ns));
        }
        if let Some(completion) = batch_completion
            && delivery.completion_ns != completion
        {
            if delivery.completion_ns < completion {
                return Err("gadget completion times must be nondecreasing".into());
            }
            send(&mut batch, through, completion)?;
        }
        batch_completion = Some(delivery.completion_ns);
        bit_vector::append(&mut batch, &samples.take(delivery.measurements)?);
        measurements += delivery.measurements;
        through += 1;
    }
    if let Some(completion) = batch_completion {
        // Readouts of the last batch are final readouts.
        schedule.final_completion_ns.store(completion, Ordering::Release);
        send(&mut batch, through, completion)?;
    }
    samples.end_shot();
    Ok((through, measurements, max_late_ns))
}

/// Time and record each readout as it arrives, then judge the assertions.
fn consume_shot(
    readouts: &mpsc::Receiver<StreamedReadouts>,
    schedule: &Schedule,
    origin: Instant,
    spin: bool,
) -> Result<ShotSummary, String> {
    let mut summary = ShotSummary::default();
    let mut decoded: Vec<u64> = Vec::new();
    loop {
        let message = if spin {
            match readouts.try_recv() {
                Ok(message) => message,
                Err(mpsc::TryRecvError::Empty) => {
                    if schedule.failed.load(Ordering::Acquire) {
                        return Err("the shot failed".into());
                    }
                    std::hint::spin_loop();
                    continue;
                }
                Err(mpsc::TryRecvError::Disconnected) => break,
            }
        } else {
            match readouts.recv_timeout(Duration::from_millis(10)) {
                Ok(message) => message,
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if schedule.failed.load(Ordering::Acquire) {
                        return Err("the shot failed".into());
                    }
                    continue;
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        };
        let arrived = Instant::now();
        let message = message.map_err(|error| format!("decoding failed: {error}"))?;
        let gid = absolute(message.gid)?;
        let latest = if message.latest_input_gid == 0 {
            gid
        } else {
            absolute(message.latest_input_gid)?
        };
        let slot = schedule.slot(gid)?;
        let latest_slot = schedule.slot(latest)?;
        let count = schedule.readout_count[slot].load(Ordering::Relaxed);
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
        let start = schedule.readout_start[slot].load(Ordering::Relaxed);
        for bit in 0..u64::from(count) {
            if bit_vector::get_bit(&bits, bit) {
                let index = usize::try_from(start + bit).map_err(|error| error.to_string())?;
                if decoded.len() <= index / 64 {
                    decoded.resize(index / 64 + 1, 0);
                }
                decoded[index / 64] ^= 1 << (index % 64);
            }
        }
        summary.readouts += u64::from(count);
        let scheduled = origin + Duration::from_nanos(schedule.completion_ns[latest_slot].load(Ordering::Relaxed));
        let latency = u64::try_from(arrived.saturating_duration_since(scheduled).as_nanos()).unwrap_or(u64::MAX);
        let histogram = if schedule.completion_ns[slot].load(Ordering::Relaxed)
            == schedule.final_completion_ns.load(Ordering::Acquire)
        {
            &mut summary.final_readouts
        } else {
            &mut summary.intermediate
        };
        histogram.add(latency, u64::from(count));
    }
    let expected = schedule.total_readouts.load(Ordering::Acquire);
    if summary.readouts != expected {
        return Err(if expected == u64::MAX {
            "the readouts ended before the program was read".into()
        } else {
            format!("the coordinator stopped after {} of {expected} readouts", summary.readouts)
        });
    }
    let bit = |index: u64| {
        decoded
            .get(usize::try_from(index / 64).unwrap())
            .is_some_and(|word| word >> (index % 64) & 1 != 0)
    };
    let assertions = schedule.assertions.lock().unwrap();
    summary.assertions = assertions.len();
    summary.failed_assertions = assertions
        .iter()
        .filter(|(readouts, value)| readouts.iter().fold(false, |parity, &index| parity ^ bit(index)) != *value)
        .count();
    Ok(summary)
}

pub struct StaticStreamSimulator {
    config: StaticStreamSimulatorConfig,
}

impl StaticStreamSimulator {
    /// # Panics
    /// Panics for invalid configuration.
    #[must_use]
    pub fn new(config: serde_json::Value) -> Self {
        let config: StaticStreamSimulatorConfig =
            serde_json::from_value(config).expect("invalid static-stream simulator configuration");
        assert!(!config.samples_filepath.is_empty(), "static-stream needs samples_filepath");
        assert!(
            config.schedule_slots.is_power_of_two(),
            "schedule_slots must be a power of two"
        );
        Self { config }
    }

    /// Replay the configured shots through `controller`, then shut the server down.
    ///
    /// # Panics
    /// Panics if a shot fails.
    pub async fn start_with_controller(
        self,
        endpoint: tonic::transport::Endpoint,
        shutdown: Sender<()>,
        controller: Arc<StaticController>,
    ) {
        let _ = endpoint;
        let runtime = tokio::runtime::Handle::current();
        let result = tokio::task::spawn_blocking(move || self.run(&controller, &runtime))
            .await
            .map_err(|error| error.to_string())
            .and_then(|result| result);
        let _ = shutdown.send(());
        match result {
            Ok(summary) => println!("{summary}"),
            Err(error) => panic!("static-stream simulation failed: {error}"),
        }
    }

    fn run(
        &self,
        controller: &Arc<StaticController>,
        runtime: &tokio::runtime::Handle,
    ) -> Result<serde_json::Value, String> {
        let config = &self.config;
        let program: PathBuf = config
            .program_filepath
            .clone()
            .map(PathBuf::from)
            .or_else(|| controller.streamed_program())
            .ok_or("static-stream needs program_filepath or a coordinator `program`")?;
        let cpus = match config.cpus.as_str() {
            "auto" => controller.spare_cpus(),
            "inherit" => None,
            list => Some(crate::misc::topology::parse_cpus(list).map_err(|error| error.to_string())?),
        };
        bind(cpus.as_deref())?;
        let mut samples = SampleReader::open(PathBuf::from(&config.samples_filepath), config.sample_buffer_mib << 20)?;
        let started = Instant::now();
        let mut summaries = Vec::new();
        for shot in 0..config.shots {
            runtime
                .block_on(static_controller_server::StaticController::reset(
                    &**controller,
                    tonic::Request::new(()),
                ))
                .map_err(|status| format!("shot {shot} could not start: {}", status.message()))?;
            let readouts = controller
                .subscribe_readouts()
                .map_err(|status| status.message().to_string())?;
            let schedule = Schedule::new(config.schedule_slots);
            let (delivery_sender, deliveries) = mpsc::sync_channel(1 << 16);
            let origin = Instant::now() + Duration::from_millis(20);
            let (summary, delivered) = std::thread::scope(|scope| {
                let (schedule, samples, cpus) = (&schedule, &mut samples, cpus.as_deref());
                let program = &program;
                let scheduler = scope.spawn(move || {
                    let result = bind(cpus).and_then(|()| schedule_shot(program, schedule, &delivery_sender));
                    if let Err(error) = &result {
                        schedule.fail(error.clone());
                    }
                });
                let delivery = scope.spawn(move || {
                    let result =
                        bind(cpus).and_then(|()| deliver_shot(controller, runtime, samples, &deliveries, schedule, origin));
                    if let Err(error) = &result {
                        schedule.fail(error.clone());
                    }
                    result
                });
                let consumer = scope.spawn(move || {
                    let result = bind(cpus).and_then(|()| consume_shot(&readouts, schedule, origin, cpus.is_some()));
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
            #[allow(clippy::cast_precision_loss)]
            {
                summary.max_late_input_us = max_late_ns as f64 / 1e3;
                summary.scheduled_seconds = schedule.final_completion_ns.load(Ordering::Acquire) as f64 / 1e9;
            }
            let mut line = summary.to_json();
            line["shot"] = serde_json::json!(shot);
            line["warmup"] = serde_json::json!(shot < config.warmup_shots);
            line["peak_rss_gib"] = serde_json::json!(peak_rss_gib());
            println!("{line}");
            summaries.push(summary);
        }
        let measured = &summaries[config.warmup_shots.min(summaries.len())..];
        let mut intermediate = Histogram::default();
        let mut last = Histogram::default();
        for summary in measured {
            intermediate.merge(&summary.intermediate);
            last.merge(&summary.final_readouts);
        }
        let aggregate = serde_json::json!({
            "shots": summaries.len(),
            "warmup_shots": config.warmup_shots,
            "logical_error_shots": measured.iter().filter(|summary| summary.failed_assertions > 0).count(),
            "intermediate": intermediate.to_json(),
            "final": last.to_json(),
            "wall_seconds": started.elapsed().as_secs_f64(),
            "peak_rss_gib": peak_rss_gib(),
        });
        if let Some(output) = &config.output {
            std::fs::write(output, format!("{aggregate:#}\n")).map_err(|error| format!("{output}: {error}"))?;
        }
        Ok(aggregate)
    }
}

#[cfg(all(test, feature = "mwpm"))]
#[path = "../../tests/unit/static_stream_simulator_test.rs"]
mod tests;
