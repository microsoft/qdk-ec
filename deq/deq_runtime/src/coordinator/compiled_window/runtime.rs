use super::CompiledWindowConfig;
use super::plan::{CheckPlan, ErrorPlan, FRAME, GadgetPlan, Plan, SYNDROME, WINDOW, WindowPlan};
use super::tasks::{GadgetView, Store};
use crate::coordinator::{self, Readouts};
use crate::decoder::DynDecoder;
use crate::misc::bit_vector;
use crate::misc::sync::TaskCounter;
use crate::util::BitVector;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use tokio::sync::{mpsc, oneshot};
use tonic::Status;

pub(super) struct Syndrome {
    pub bits: Vec<u8>,
    pub count: u64,
}

#[derive(Default)]
pub(super) struct Correction {
    pub residual: u128,
    pub readouts: u128,
    pub flips: Vec<(usize, usize)>,
    pub count: u64,
    pub weight: f64,
    pub required_input: usize,
}

pub(super) struct Frame {
    pub residual: u128,
    pub readouts: u128,
    pub required_input: usize,
    /// When the frame was published.
    #[cfg(feature = "cli")]
    pub ready: std::time::Instant,
}

/// The first `count` bits of a frame's packed `readouts` as a bit vector.
pub(super) fn readout_bits(count: usize, readouts: u128) -> BitVector {
    let mut bits = BitVector {
        size: u64::try_from(count).unwrap(),
        data: vec![0; count.div_ceil(8)],
    };
    for bit in 0..count {
        bit_vector::set_bit(&mut bits, u64::try_from(bit).unwrap(), readouts & (1_u128 << bit) != 0);
    }
    bits
}

/// Store MSB-first `outcomes` into `raw` from bit `start` on.
///
/// Bits from `start` on must still be zero; earlier bits sharing its byte are kept.
fn diagnostics_enabled() -> bool {
    #[cfg(feature = "cli")]
    return crate::misc::fastrace::system_diagnostics_enabled();
    #[cfg(not(feature = "cli"))]
    false
}

pub(super) fn publish_bits(raw: &[AtomicU8], start: usize, outcomes: &BitVector) {
    let length = usize::try_from(outcomes.size).unwrap();
    if length == 0 {
        return;
    }
    let source = &outcomes.data[..length.div_ceil(8)];
    let last = source.len() - 1;
    let tail = if length.is_multiple_of(8) {
        source[last]
    } else {
        source[last] & (u8::MAX << (8 - length % 8))
    };
    let target = &raw[start / 8..];
    let shift = start % 8;
    if shift == 0 {
        for (byte, &value) in target.iter().zip(&source[..last]) {
            byte.store(value, Ordering::Relaxed);
        }
        target[last].store(tail, Ordering::Relaxed);
        return;
    }
    let head = if last == 0 { tail } else { source[0] };
    target[0].fetch_or(head >> shift, Ordering::Relaxed);
    if last > 0 {
        for (byte, pair) in target[1..last].iter().zip(source[..last].windows(2)) {
            byte.store((pair[0] << (8 - shift)) | (pair[1] >> shift), Ordering::Relaxed);
        }
        target[last].store((source[last - 1] << (8 - shift)) | (tail >> shift), Ordering::Relaxed);
    }
    if (start + length).div_ceil(8) - start / 8 > source.len() {
        target[source.len()].store(tail << (8 - shift), Ordering::Relaxed);
    }
}

pub(super) struct Epoch {
    pub cancelled: AtomicBool,
    pub plan: Arc<Plan>,
    raw: Vec<AtomicU8>,
    syndromes: Vec<OnceLock<Syndrome>>,
    corrections: Vec<OnceLock<Correction>>,
    frames: Vec<OnceLock<Frame>>,
    jobs: Arc<TaskCounter>,
    /// Per task kind: total worker nanoseconds and task count, when diagnosing.
    task_time: Option<[(AtomicU64, AtomicU64); 3]>,
}

impl Drop for Epoch {
    fn drop(&mut self) {
        if let Some(times) = &self.task_time {
            let summary: Vec<String> = ["syndrome", "window", "frame"]
                .iter()
                .zip(times)
                .map(|(name, (nanoseconds, count))| {
                    let count = count.load(Ordering::Relaxed);
                    let total = nanoseconds.load(Ordering::Relaxed);
                    format!(
                        "{name}: {count} tasks, {:?} total, {:?}/task",
                        std::time::Duration::from_nanos(total),
                        std::time::Duration::from_nanos(total / count.max(1))
                    )
                })
                .collect();
            if times.iter().any(|(_, count)| count.load(Ordering::Relaxed) > 0) {
                eprintln!("compiled epoch worker time: {}", summary.join("; "));
            }
        }
    }
}

impl Epoch {
    fn new(plan: Arc<Plan>) -> Self {
        let count = plan.gadgets.len();
        let raw: Vec<AtomicU8> = (0..plan.total_measurements.div_ceil(8)).map(|_| AtomicU8::new(0)).collect();
        // Fault every page in now rather than during timed input publication.
        for byte in raw.iter().step_by(4096) {
            byte.store(0, Ordering::Relaxed);
        }
        Self {
            raw,
            syndromes: (0..count).map(|_| OnceLock::new()).collect(),
            corrections: (0..count).map(|_| OnceLock::new()).collect(),
            frames: (0..count).map(|_| OnceLock::new()).collect(),
            jobs: TaskCounter::new(),
            cancelled: AtomicBool::new(false),
            plan,
            task_time: diagnostics_enabled().then(Default::default),
        }
    }

    fn publish(&self, start: usize, outcomes: &BitVector) {
        publish_bits(&self.raw, start, outcomes);
    }

    fn run(
        &self,
        task: usize,
        decoder: &DynDecoder,
        runtime: &tokio::runtime::Handle,
        seed: Option<u64>,
    ) -> Result<(), Status> {
        if self.cancelled.load(Ordering::Acquire) {
            return Err(Status::cancelled("compiled decoding cancelled"));
        }
        let started = self.task_time.as_ref().map(|_| std::time::Instant::now());
        let result = super::tasks::run(self, task, decoder, runtime, seed);
        if let (Some(times), Some(started)) = (&self.task_time, started) {
            let (nanoseconds, count) = &times[task % 3];
            nanoseconds.fetch_add(
                u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX),
                Ordering::Relaxed,
            );
            count.fetch_add(1, Ordering::Relaxed);
        }
        result
    }

    pub fn readout_bits(&self, gid: u64) -> Result<Option<BitVector>, Status> {
        if self.cancelled.load(Ordering::Acquire) {
            return Err(Status::cancelled("compiled epoch is cancelled; reset required"));
        }
        let index = gid
            .checked_sub(1)
            .and_then(|index| usize::try_from(index).ok())
            .filter(|&index| index < self.frames.len())
            .ok_or_else(|| Status::invalid_argument("gadget ID outside the compiled program"))?;
        Ok(self.frames[index].get().map(|frame| self.frame_bits(index, frame)))
    }

    fn frame_bits(&self, gid: usize, frame: &Frame) -> BitVector {
        readout_bits(self.plan.gadgets[gid].frame.readouts.len(), frame.readouts)
    }

    fn readouts(&self) -> Result<Vec<Readouts>, Status> {
        self.plan
            .gadgets
            .iter()
            .enumerate()
            .map(|(gid, _)| {
                let frame = self.frames[gid]
                    .get()
                    .ok_or_else(|| Status::internal("compiled frame missing"))?;
                let correction = self.corrections[gid].get();
                Ok(Readouts {
                    gid: u64::try_from(gid + 1).unwrap(),
                    readouts: Some(self.frame_bits(gid, frame)),
                    syndrome_count: self.syndromes[gid].get().map_or(0, |value| value.count),
                    correction_count: correction.map_or(0, |value| value.count),
                    correction_weight: correction.map_or(0.0, |value| value.weight),
                    latest_input_gid: u64::try_from(frame.required_input + 1).unwrap(),
                    ..Default::default()
                })
            })
            .collect()
    }
}

pub(super) struct EpochView<'a> {
    epoch: &'a Epoch,
    gid: usize,
}

impl GadgetView for EpochView<'_> {
    fn gadget(&self) -> &GadgetPlan {
        &self.epoch.plan.gadgets[self.gid]
    }

    fn check(&self) -> &CheckPlan {
        &self.epoch.plan.checks[self.gid]
    }

    fn error(&self) -> &ErrorPlan {
        &self.epoch.plan.errors[self.gid]
    }

    fn window(&self) -> Option<&WindowPlan> {
        self.epoch.plan.windows[self.gid].as_ref()
    }

    fn syndrome(&self) -> &OnceLock<Syndrome> {
        &self.epoch.syndromes[self.gid]
    }

    fn correction(&self) -> &OnceLock<Correction> {
        &self.epoch.corrections[self.gid]
    }

    fn frame(&self) -> &OnceLock<Frame> {
        &self.epoch.frames[self.gid]
    }
}

impl Store for Epoch {
    type View<'a> = EpochView<'a>;

    fn view(&self, gid: usize) -> Result<EpochView<'_>, Status> {
        if gid >= self.frames.len() {
            return Err(Status::internal("gadget outside the compiled program"));
        }
        Ok(EpochView { epoch: self, gid })
    }

    fn raw_bit(&self, index: usize) -> bool {
        self.raw[index / 8].load(Ordering::Relaxed) & (0x80 >> (index % 8)) != 0
    }

    #[cfg_attr(not(feature = "cli"), allow(unused_variables))]
    fn frame_ready(&self, gid: usize, frame: &Frame, readout_count: usize) {
        #[cfg(feature = "cli")]
        if let Some(mut trace) = crate::misc::fastrace::LatencySpan::new("compiled_readout") {
            trace.property("gid", (gid + 1).to_string());
            trace.property("input_gid", (frame.required_input + 1).to_string());
            trace.property("readout_count", readout_count.to_string());
            trace.event_at("ready", frame.ready);
        }
    }
}

enum Command {
    Input {
        outcomes: BitVector,
        through: Option<usize>,
        seed: Option<u64>,
        reply: oneshot::Sender<Result<Vec<Readouts>, Status>>,
        sent: std::time::Instant,
    },
    Completed(Vec<(usize, Result<(), Status>)>),
    Cancel,
    Stop(oneshot::Sender<()>),
}

struct InputGuard<'a> {
    session: &'a Session,
    armed: bool,
}

impl Drop for InputGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.session.epoch.cancelled.store(true, Ordering::Release);
            let _ = self.session.sender.try_send(Command::Cancel);
        }
    }
}

pub(super) struct Session {
    pub epoch: Arc<Epoch>,
    sender: mpsc::Sender<Command>,
}

impl Drop for Session {
    fn drop(&mut self) {
        self.epoch.cancelled.store(true, Ordering::Release);
    }
}

impl Session {
    #[allow(
        clippy::too_many_lines,
        reason = "A single owner handles admission, dependency release, and draining without cross-lock state."
    )]
    pub fn new(
        plan: Arc<Plan>,
        decoder: DynDecoder,
        pool: Arc<super::executor::Executor>,
        config: &CompiledWindowConfig,
    ) -> Result<Arc<Self>, Status> {
        let epoch = Arc::new(Epoch::new(plan));
        let (sender, mut receiver) = mpsc::channel(128);
        let completion = sender.downgrade();
        let runtime = tokio::runtime::Handle::current();
        let worker_threads = config.worker_threads;
        let batch_size = config.batch_size;
        let owner_cpus = match config.cpus.as_str() {
            "inherit" => None,
            list => {
                Some(crate::misc::topology::parse_cpus(list).map_err(|error| Status::invalid_argument(error.to_string()))?)
            }
        };
        let session = Arc::new(Self {
            epoch: Arc::clone(&epoch),
            sender,
        });
        std::thread::Builder::new()
            .name("deq-compiled".into())
            .spawn(move || {
                if let Some(cpus) = &owner_cpus
                    && let Err(error) = crate::misc::topology::bind_current_thread(cpus)
                {
                    eprintln!("compiled coordinator owner keeps its inherited affinity: {error}");
                }
                let mut remaining = epoch.plan.remaining.clone();
                let mut ready: [VecDeque<usize>; 3] = std::array::from_fn(|_| VecDeque::new());
                let mut published_bits: u64 = 0;
                let mut published = 0;
                let mut seed = None;
                let mut running = 0;
                let mut finished = 0;
                let total = epoch.plan.gadgets.len()
                    + epoch.plan.checks.iter().filter(|check| !check.kind.rows.is_empty()).count()
                    + epoch.plan.windows.iter().flatten().count();
                let mut pending_reply = None;
                let mut stopping = None;
                let mut failure: Option<Status> = None;
                let spin = pool.spins();
                let mut next = || {
                    if !spin {
                        return receiver.blocking_recv();
                    }
                    loop {
                        match receiver.try_recv() {
                            Ok(command) => return Some(command),
                            Err(mpsc::error::TryRecvError::Empty) => std::hint::spin_loop(),
                            Err(mpsc::error::TryRecvError::Disconnected) => return None,
                        }
                    }
                };
                while let Some(command) = next() {
                    match command {
                        Command::Input {
                            outcomes,
                            through,
                            seed: requested_seed,
                            reply,
                            sent,
                        } => {
                            #[cfg(feature = "cli")]
                            let mut trace = crate::misc::fastrace::system_diagnostics_enabled()
                                .then(|| crate::misc::fastrace::LatencySpan::new("compiled_input"))
                                .flatten();
                            #[cfg(feature = "cli")]
                            if let Some(trace) = trace.as_mut() {
                                trace.property("queued_ns", sent.elapsed().as_nanos().to_string());
                                trace.property("measurements", outcomes.size.to_string());
                            }
                            #[cfg(not(feature = "cli"))]
                            let _ = sent;
                            let result = (|| {
                                if epoch.cancelled.load(Ordering::Acquire) || failure.is_some() {
                                    return Err(Status::cancelled("compiled epoch is cancelled; reset required"));
                                }
                                if published == epoch.plan.gadgets.len() {
                                    return Err(Status::already_exists("compiled shot already submitted; reset required"));
                                }
                                let new_size = published_bits
                                    .checked_add(outcomes.size)
                                    .ok_or_else(|| Status::invalid_argument("measurement count overflow"))?;
                                if new_size > u64::try_from(epoch.plan.total_measurements).unwrap() {
                                    return Err(Status::invalid_argument("too many measurements"));
                                }
                                let through = through.unwrap_or_else(|| {
                                    epoch.plan.gadgets.partition_point(|gadget| {
                                        u64::try_from(gadget.measurement_start + gadget.measurements).unwrap() <= new_size
                                    })
                                });
                                if through < published || through > epoch.plan.gadgets.len() {
                                    return Err(Status::invalid_argument("invalid gadget completion boundary"));
                                }
                                let expected = through.checked_sub(1).map_or(0, |gid| {
                                    epoch.plan.gadgets[gid].measurement_start + epoch.plan.gadgets[gid].measurements
                                });
                                if new_size != u64::try_from(expected).unwrap() {
                                    return Err(Status::invalid_argument(
                                        "outcomes do not match the compiled completion boundary",
                                    ));
                                }
                                coordinator::accept_decoder_seed(&mut seed, requested_seed)?;
                                epoch.publish(usize::try_from(published_bits).unwrap(), &outcomes);
                                published_bits = new_size;
                                for gid in published..through {
                                    for &task in epoch.plan.input_dependents.get(gid) {
                                        remaining[task] -= 1;
                                        if remaining[task] == 0 {
                                            ready[task % 3].push_back(task);
                                        }
                                    }
                                }
                                published = through;
                                Ok(through == epoch.plan.gadgets.len())
                            })();
                            #[cfg(feature = "cli")]
                            if let Some(trace) = trace.as_mut() {
                                trace.event_at("released", std::time::Instant::now());
                                trace.property("published", published.to_string());
                            }
                            match result {
                                Ok(true) if pending_reply.is_none() => pending_reply = Some(reply),
                                Ok(false) => {
                                    let _ = reply.send(Ok(Vec::new()));
                                }
                                Ok(true) => {
                                    let _ = reply.send(Err(Status::already_exists("compiled shot was already submitted")));
                                }
                                Err(error) => {
                                    let _ = reply.send(Err(error));
                                }
                            }
                        }
                        Command::Completed(completed) => {
                            running -= 1;
                            for (task, result) in completed {
                                match result {
                                    Ok(()) => {
                                        finished += 1;
                                        for &dependent in epoch.plan.dependents.get(task) {
                                            remaining[dependent] -= 1;
                                            if remaining[dependent] == 0 {
                                                ready[dependent % 3].push_back(dependent);
                                            }
                                        }
                                    }
                                    Err(error) => {
                                        failure.get_or_insert(error);
                                        epoch.cancelled.store(true, Ordering::Release);
                                    }
                                }
                            }
                        }
                        Command::Stop(stopped) => {
                            epoch.cancelled.store(true, Ordering::Release);
                            stopping = Some(stopped);
                        }
                        Command::Cancel => epoch.cancelled.store(true, Ordering::Release),
                    }
                    if epoch.cancelled.load(Ordering::Acquire) {
                        if let Some(reply) = pending_reply.take() {
                            let _ = reply.send(Err(failure
                                .clone()
                                .unwrap_or_else(|| Status::cancelled("compiled epoch cancelled"))));
                        }
                        if running == 0 {
                            if let Some(stopped) = stopping.take() {
                                let _ = stopped.send(());
                            }
                            break;
                        }
                        continue;
                    }
                    if finished == total
                        && let Some(reply) = pending_reply.take()
                    {
                        let _ = reply.send(epoch.readouts());
                    }
                    while running < worker_threads * 2 && !epoch.cancelled.load(Ordering::Acquire) {
                        let mut tasks = Vec::with_capacity(batch_size);
                        for kind in [FRAME, WINDOW, SYNDROME] {
                            while tasks.len() < batch_size {
                                let Some(task) = ready[kind].pop_front() else { break };
                                tasks.push(task);
                            }
                        }
                        if tasks.is_empty() {
                            break;
                        }
                        let Some(sender) = completion.upgrade() else { break };
                        let epoch = Arc::clone(&epoch);
                        let decoder = decoder.clone();
                        let runtime = runtime.clone();
                        let seed = seed.flatten();
                        let tracked = epoch.jobs.guard();
                        running += 1;
                        pool.spawn(move || {
                            let _tracked = tracked;
                            let results = tasks
                                .into_iter()
                                .map(|task| {
                                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                        epoch.run(task, &decoder, &runtime, seed)
                                    }))
                                    .unwrap_or_else(|_| Err(Status::internal("compiled worker panicked")));
                                    (task, result)
                                })
                                .collect();
                            let _ = sender.blocking_send(Command::Completed(results));
                        });
                    }
                }
            })
            .map_err(|error| Status::internal(format!("cannot start compiled coordinator: {error}")))?;
        Ok(session)
    }

    pub async fn ingest(
        &self,
        outcomes: BitVector,
        through: Option<usize>,
        seed: Option<u64>,
    ) -> Result<Vec<Readouts>, Status> {
        let mut guard = InputGuard {
            session: self,
            armed: true,
        };
        let (reply, received) = oneshot::channel();
        self.sender
            .send(Command::Input {
                outcomes,
                through,
                seed,
                reply,
                sent: std::time::Instant::now(),
            })
            .await
            .map_err(|_| Status::unavailable("compiled coordinator stopped"))?;
        let result = received
            .await
            .map_err(|_| Status::internal("compiled input request abandoned"))?;
        guard.armed = false;
        result
    }

    pub async fn stop(&self) {
        self.epoch.cancelled.store(true, Ordering::Release);
        let (stopped, received) = oneshot::channel();
        if self.sender.send(Command::Stop(stopped)).await.is_ok() {
            let _ = received.await;
        }
        self.epoch.jobs.wait_for_zero().await;
    }
}
