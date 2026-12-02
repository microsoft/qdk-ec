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

use crate::controller::static_controller::{StaticController, static_controller_server};
use crate::misc::bit_vector;
use crate::misc::program_stream::ProgramStream;
use crate::misc::sample_stream::{DEFAULT_READ_AHEAD_MIB, SampleStream};
use crate::simulator::program_timing::gadget_timing;
use crate::util::BitVector;
use hashbrown::HashMap;
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};
use tokio::sync::oneshot::Sender;

/// Recent gadgets whose completion times are kept, to time readouts from the
/// latest input they depended on, which was just delivered.
const SCHEDULE_SLOTS: usize = 1 << 20;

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
    /// Every readout, timed from the scheduled completion of the latest gadget
    /// whose measurements it depended on, when the coordinator reports it.
    pub from_latest_input: Histogram,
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
            "from_latest_input": self.from_latest_input.to_json(),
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
/// measurements at its completion; returns the gadget and measurement counts
/// and the latest delivery's lateness.
fn deliver_shot(
    controller: &StaticController,
    runtime: &tokio::runtime::Handle,
    samples: &mut SampleStream,
    deliveries: &mpsc::Receiver<Delivery>,
    schedule: &Schedule,
    pace: Pace,
) -> Result<(usize, usize, u64), String> {
    let Pace { origin, lead, spin } = pace;
    let wait = |deadline: Instant| {
        if spin {
            while Instant::now() < deadline {
                std::hint::spin_loop();
            }
        } else {
            crate::misc::deadline::DeadlineTimer::wait_until_blocking(deadline);
        }
    };
    // Scheduled gadgets not yet delivered, from gadget `through` on; the first
    // `executed - through` of them were executed.
    let mut pending: VecDeque<Delivery> = VecDeque::new();
    let mut scheduled_all = false;
    let mut through = 0;
    let mut executed = 0;
    let mut measurements = 0;
    let mut max_late_ns = 0;
    let lead_ns = u64::try_from(lead.as_nanos()).unwrap_or(u64::MAX);
    let receive = |pending: &mut VecDeque<Delivery>, scheduled_all: &mut bool| match deliveries.recv() {
        Ok(delivery) => pending.push_back(delivery),
        Err(_) => *scheduled_all = true,
    };
    loop {
        if schedule.failed.load(Ordering::Acquire) {
            return Ok((through, measurements, max_late_ns));
        }
        while pending.len() <= executed - through && !scheduled_all && lead_ns > 0 {
            receive(&mut pending, &mut scheduled_all);
        }
        if pending.is_empty() && !scheduled_all {
            receive(&mut pending, &mut scheduled_all);
        }
        let Some(first) = pending.front() else {
            break;
        };
        let completion = first.completion_ns;
        let execute = pending
            .get(executed - through)
            .map(|delivery| delivery.completion_ns.saturating_sub(lead_ns))
            .filter(|&deadline| lead_ns > 0 && deadline < completion);
        if let Some(deadline) = execute {
            wait(origin + Duration::from_nanos(deadline));
            while pending
                .get(executed - through)
                .is_some_and(|delivery| delivery.completion_ns.saturating_sub(lead_ns) <= deadline)
            {
                executed += 1;
                if pending.len() <= executed - through && !scheduled_all {
                    receive(&mut pending, &mut scheduled_all);
                }
            }
            runtime
                .block_on(controller.execute_through(executed))
                .map_err(|status| format!("executing through gadget {executed} failed: {}", status.message()))?;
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
        if let Some(next) = pending.front()
            && next.completion_ns < completion
        {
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
        let request = crate::coordinator::Outcomes {
            outcomes: Some(batch),
            ..Default::default()
        };
        runtime
            .block_on(controller.decode_gadgets_through(tonic::Request::new(request), Some(through)))
            .map_err(|status| format!("delivery through gadget {through} failed: {}", status.message()))?;
    }
    samples.end_shot();
    Ok((through, measurements, max_late_ns))
}

/// Time and record each readout as it arrives, then judge the assertions.
/// Wakes the readout thread when it parks between polls.
struct Unpark(std::thread::Thread);

impl std::task::Wake for Unpark {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}

/// Time and record each readout as it arrives, polling the shot's
/// `DecodeBatch` responses directly, then judge the assertions.
fn consume_shot(
    responses: &mpsc::Receiver<crate::coordinator::ReadoutStream>,
    schedule: &Schedule,
    origin: Instant,
    spin: bool,
) -> Result<ShotSummary, String> {
    use futures_util::Stream as _;
    let mut summary = ShotSummary::default();
    let mut decoded: Vec<u64> = Vec::new();
    let mut streams = futures_util::stream::SelectAll::new();
    let mut subscribed = true;
    let waker = std::task::Waker::from(Arc::new(Unpark(std::thread::current())));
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
        }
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
    let result = tokio::task::spawn_blocking(move || replay(&config, &controller, &runtime))
        .await
        .map_err(|error| error.to_string())
        .and_then(|result| result);
    let _ = shutdown.send(());
    match result {
        Ok(summary) => println!("{summary}"),
        Err(error) => panic!("static sample replay failed: {error}"),
    }
}

fn replay(
    config: &ReplayConfig,
    controller: &Arc<StaticController>,
    runtime: &tokio::runtime::Handle,
) -> Result<serde_json::Value, String> {
    let program = config
        .program
        .clone()
        .unwrap_or_else(|| PathBuf::from(&controller.config.filepath));
    let placement = Placement::new(config.cpus.clone());
    // This thread stays unpinned: threads the controller starts while it
    // resets a shot inherit its affinity.
    let mut samples = SampleStream::open(&config.samples, DEFAULT_READ_AHEAD_MIB << 20, placement.readers.clone())?;
    let lead = config.lead;
    let started = Instant::now();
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
        let schedule = Schedule::new(SCHEDULE_SLOTS);
        let (delivery_sender, deliveries) = mpsc::sync_channel(1 << 16);
        let origin = Instant::now() + Duration::from_millis(20);
        let (summary, delivered) = std::thread::scope(|scope| {
            let (schedule, samples, placement) = (&schedule, &mut samples, &placement);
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
                let result = bind(placement.delivery.as_deref())
                    .and_then(|()| deliver_shot(controller, runtime, samples, &deliveries, schedule, pace));
                if let Err(error) = &result {
                    schedule.fail(error.clone());
                }
                result
            });
            let consumer = scope.spawn(move || {
                let readout = placement.readout.as_deref();
                let result = bind(readout).and_then(|()| consume_shot(&readouts, schedule, origin, readout.is_some()));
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
        failed += usize::from(summary.failed_assertions > 0);
        summaries.push(summary);
    }
    let measured = &summaries[config.warmup_shots.min(summaries.len())..];
    let mut intermediate = Histogram::default();
    let mut from_latest_input = Histogram::default();
    let mut last = Histogram::default();
    for summary in measured {
        intermediate.merge(&summary.intermediate);
        from_latest_input.merge(&summary.from_latest_input);
        last.merge(&summary.final_readouts);
    }
    let aggregate = serde_json::json!({
        "shots": summaries.len(),
        "warmup_shots": config.warmup_shots,
        "logical_error_shots": measured.iter().filter(|summary| summary.failed_assertions > 0).count(),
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
