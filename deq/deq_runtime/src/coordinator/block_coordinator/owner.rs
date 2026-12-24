//! The owner thread of a shot.
//!
//! The owner is the only thread that changes the shot's structure. It gives each
//! planned block a slot and registers its tasks, attaches each planned window,
//! writes the measurements of decoded gadgets into their slots in program order
//! and satisfies the tasks waiting for them, hands the windows that need the
//! decoder to it, and reuses the slots nothing keeps any more.

use super::constants::{ENTRIES_PER_PASS, ENTRY_GROUP, FRAME, NO_SOURCE, SYNDROME, WINDOW, task};
use super::dataflow::Dataflow;
use super::executor::Executor;
use super::planner::{BlockEntry, Entry, Prerequisite, WindowEntry};
use super::shot::{Reply, ShotConfig, ShotState};
use super::slots::{LiveGadget, ResolvedWindow, Slots};
use super::tasks;
use crate::decoder::DynDecoder;
use crate::util::BitVector;
use hashbrown::HashMap;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, OnceLock};
use tonic::Status;

/// The measurements and decode reply of each of the consecutive gadgets from
/// `first` on.
pub(super) struct MeasurementBatch {
    pub first: usize,
    pub gadgets: Vec<(BitVector, Reply)>,
    pub seed: Option<u64>,
    #[cfg_attr(not(feature = "cli"), allow(dead_code))]
    pub sent: std::time::Instant,
}

/// A window's decoding, finished by the owner once the decoder answers: the
/// window task, its result, and how long the decoder took.
type DecodeFuture =
    std::pin::Pin<Box<dyn std::future::Future<Output = (usize, Result<(), Status>, std::time::Duration)> + Send>>;

/// Wakes the owner when a decoding it polls can make progress.
struct DecodeWake {
    woken: AtomicBool,
    owner: std::thread::Thread,
}

impl std::task::Wake for DecodeWake {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.woken.store(true, Ordering::Release);
        self.owner.unpark();
    }
}

/// The measurements and decode reply of each of consecutive gadgets, until
/// each is written. Each gadget keeps the buffer it arrived in: copying them
/// into one would cost the submitter more than the owner saves freeing one.
struct PendingBatch {
    gadgets: VecDeque<(BitVector, Reply)>,
}

struct Owner<'a> {
    config: &'a ShotConfig,
    state: &'a ShotState,
    slots: Arc<Slots>,
    decoder: &'a DynDecoder,
    runtime: &'a tokio::runtime::Handle,
    dataflow: Arc<Dataflow>,
    /// Windows that need the decoder, handed over by the workers.
    decode_requests: mpsc::Receiver<tasks::PendingDecode>,
    /// The slot of each gadget registered and not yet freed.
    slot_of_gid: HashMap<usize, usize>,
    /// Slots free for new gadgets.
    free_slots: Vec<usize>,
    /// The tasks waiting for each slot's measurements.
    input_dependents: Vec<Vec<usize>>,
    /// Windows whose decoding problems are with the decoder, polled by the owner.
    decodes_in_flight: futures_util::stream::FuturesUnordered<DecodeFuture>,
    decode_wake: Arc<DecodeWake>,
    /// Gadgets whose blocks are registered.
    registered: usize,
    /// Gadgets whose measurements are written to their slots.
    published: usize,
    /// Gadgets whose measurements were received.
    received: usize,
    /// Received batches whose measurements are not all written yet.
    pending_batches: VecDeque<PendingBatch>,
    /// The slot and measurement count of each registered gadget awaiting its measurements, in program order.
    awaiting_measurements: VecDeque<(usize, usize)>,
    /// The most gadgets live at once.
    peak_live: usize,
}

impl Owner<'_> {
    /// The slot of a gadget a task reads.
    fn slot_of(&self, gid: usize) -> Result<usize, String> {
        self.slot_of_gid
            .get(&gid)
            .copied()
            .ok_or_else(|| format!("gadget {} was freed before a task reading it was registered", gid + 1))
    }

    /// Reuse the slots nothing keeps any more. Dropping a burst of gadgets
    /// takes a while, so decodes the workers hand over meanwhile start in between.
    fn reuse_freed_slots(&mut self) {
        for slot in self.slots.take_freed() {
            if let Some(live) = self.slots.vacate(slot) {
                self.slot_of_gid.remove(&live.gid);
            }
            self.input_dependents[slot].clear();
            self.free_slots.push(slot);
            self.service_decodes();
        }
    }

    /// Give a gadget's block a slot and register its syndrome task.
    fn register_block(&mut self, entry: BlockEntry) -> Result<(), String> {
        let gid = entry.gid;
        if gid != self.registered {
            return Err("planned blocks arrived out of order".into());
        }
        let slot = self.free_slots.pop().ok_or_else(|| {
            format!(
                "more than {} gadgets are live at gadget {}; increase slots, or execute gadgets closer to their measurements",
                self.config.slots,
                gid + 1
            )
        })?;
        let mut source_starts = Vec::with_capacity(entry.check_plan.sources.len());
        for source in &entry.check_plan.sources {
            source_starts.push(match *source {
                Some((source, bias)) if source == gid => self.slots.measurement_start(slot) + bias,
                Some((source, bias)) => {
                    let source = self.slot_of(source)?;
                    // The syndrome task reads it.
                    if entry.syndrome_prerequisites.is_some() {
                        self.slots.hold(source, 1);
                    }
                    self.slots.measurement_start(source) + bias
                }
                None => NO_SOURCE,
            });
        }
        let input_slots = entry
            .plan
            .inputs
            .iter()
            .map(|input| self.slot_of(input.gid))
            .collect::<Result<Vec<_>, _>>()?;
        if let Some(profile) = &self.dataflow.profile {
            profile.lock().unwrap().register(slot);
        }
        // The planner's hold, and its syndrome task's.
        self.slots.hold(slot, 1 + usize::from(entry.syndrome_prerequisites.is_some()));
        self.awaiting_measurements.push_back((slot, entry.plan.measurement_count));
        self.slots.place(
            slot,
            LiveGadget {
                gid,
                measurement_start: self.slots.measurement_start(slot),
                plan: entry.plan,
                check_plan: entry.check_plan,
                source_starts,
                input_slots,
                window: OnceLock::new(),
                syndrome: OnceLock::new(),
                correction: OnceLock::new(),
                frame: OnceLock::new(),
            },
        );
        self.slot_of_gid.insert(gid, slot);
        self.peak_live = self.peak_live.max(self.slot_of_gid.len());
        self.registered += 1;
        if let Some(prerequisites) = entry.syndrome_prerequisites {
            self.add_task(task(slot, SYNDROME), prerequisites, false)?;
        }
        Ok(())
    }

    /// Attach a gadget's planned window and register its window and frame tasks.
    fn register_window(&mut self, entry: WindowEntry) -> Result<(), String> {
        let slot = self.slot_of(entry.gid)?;
        let live = self.slots.gadget(slot).map_err(|status| status.message().to_string())?;
        let (check_slots, predecessor_slots) = match &entry.plans.window {
            Some(window) => (
                window
                    .checks
                    .iter()
                    .map(|&gid| self.slot_of(gid))
                    .collect::<Result<Vec<_>, _>>()?,
                window
                    .predecessors
                    .iter()
                    .map(|&gid| self.slot_of(gid))
                    .collect::<Result<Vec<_>, _>>()?,
            ),
            None => (Vec::new(), Vec::new()),
        };
        // The frame task's hold, the window task's, and those of the other gadgets they read.
        self.slots.hold(slot, 1 + usize::from(entry.window_prerequisites.is_some()));
        for &read in check_slots.iter().chain(&predecessor_slots).chain(&live.input_slots) {
            if read != slot {
                self.slots.hold(read, 1);
            }
        }
        let resolved = ResolvedWindow {
            plans: entry.plans,
            check_slots,
            predecessor_slots,
        };
        if live.window.set(resolved).is_err() {
            return Err("a window was planned twice".into());
        }
        // A gadget with readouts is waited for: its window and frame, and what
        // the window waits for, run before other ready work.
        let urgent = !live.plan.frame.readouts.is_empty();
        if let Some(prerequisites) = entry.window_prerequisites {
            self.add_task(task(slot, WINDOW), prerequisites, urgent)?;
        }
        self.add_task(task(slot, FRAME), entry.frame_prerequisites, urgent)
    }

    fn add_task(&mut self, task: usize, prerequisites: Vec<Prerequisite>, urgent: bool) -> Result<(), String> {
        self.dataflow.start_registration(task);
        if urgent {
            self.dataflow.mark_urgent(task);
        }
        for prerequisite in prerequisites {
            match prerequisite {
                Prerequisite::Input(gid) => {
                    if gid >= self.published {
                        let source = self.slot_of(gid)?;
                        self.input_dependents[source].push(task);
                        self.dataflow.wait_for_input(task);
                    }
                }
                Prerequisite::Task(source) => {
                    let source = 3 * self.slot_of(source / 3)? + source % 3;
                    if urgent && task % 3 == WINDOW {
                        self.dataflow.mark_urgent(source);
                    }
                    self.dataflow.wait_for_task(task, source);
                }
                // A freed gadget's frame has finished.
                Prerequisite::Readouts(gid) => {
                    if let Some(&source) = self.slot_of_gid.get(&gid) {
                        self.dataflow.wait_for_task(task, super::constants::task(source, FRAME));
                    }
                }
            }
        }
        self.dataflow.finish_registration(task);
        Ok(())
    }

    fn accept_batch(&mut self, input: MeasurementBatch) -> Result<(), String> {
        if input.first != self.received {
            let error = "decoded gadgets must arrive in program order";
            // Answer the requests here: dropped unanswered, they would not carry the error.
            for (_, reply) in input.gadgets {
                reply.send(Err(Status::aborted(error)));
            }
            return Err(error.into());
        }
        self.dataflow.set_seed(input.seed);
        self.received += input.gadgets.len();
        #[cfg(feature = "cli")]
        let mut trace = crate::misc::fastrace::system_diagnostics_enabled()
            .then(|| crate::misc::fastrace::LatencySpan::new("block_input"))
            .flatten();
        #[cfg(feature = "cli")]
        if let Some(trace) = trace.as_mut() {
            trace.property("queued_ns", input.sent.elapsed().as_nanos().to_string());
            trace.property(
                "measurements",
                input.gadgets.iter().map(|(bits, _)| bits.size).sum::<u64>().to_string(),
            );
        }
        self.pending_batches.push_back(PendingBatch {
            gadgets: input.gadgets.into(),
        });
        self.write_received()?;
        #[cfg(feature = "cli")]
        if let Some(trace) = trace.as_mut() {
            trace.event_at("released", std::time::Instant::now());
            trace.property("published", self.published.to_string());
        }
        Ok(())
    }

    /// Write the received measurements of registered gadgets into their slots,
    /// in program order, and satisfy the tasks waiting for them.
    fn write_received(&mut self) -> Result<(), String> {
        let mut released = Vec::new();
        while self.published < self.registered {
            let Some(received) = self.pending_batches.front() else { break };
            if received.gadgets.is_empty() {
                self.pending_batches.pop_front();
                continue;
            }
            let gid = self.published;
            let (slot, measurements) = self
                .awaiting_measurements
                .pop_front()
                .ok_or("a registered gadget has no slot")?;
            let received = self.pending_batches.front_mut().unwrap();
            let (bits, reply) = received.gadgets.pop_front().unwrap();
            let size = usize::try_from(bits.size).unwrap();
            if size != measurements {
                let error = format!(
                    "gadget {} carries {size} measurements, but its type has {measurements}",
                    gid + 1
                );
                reply.send(Err(Status::invalid_argument(error.clone())));
                return Err(error);
            }
            self.slots.write_measurements(slot, &bits);
            *self.slots.replies[slot].lock().unwrap() = Some(reply);
            if let Some(profile) = &self.dataflow.profile {
                profile.lock().unwrap().arrive(gid);
            }
            released.append(&mut self.input_dependents[slot]);
            self.published += 1;
        }
        if !released.is_empty() {
            self.dataflow.satisfy_inputs(released);
        }
        Ok(())
    }

    /// Answer every decode request still waiting with `error`.
    fn abort_replies(&mut self, error: &str) {
        for &slot in self.slot_of_gid.values() {
            if let Some(reply) = self.slots.replies[slot].lock().unwrap().take() {
                reply.send(Err(Status::aborted(error.to_string())));
            }
        }
        for received in self.pending_batches.drain(..) {
            for (_, reply) in received.gadgets {
                reply.send(Err(Status::aborted(error.to_string())));
            }
        }
    }
}

impl Owner<'_> {
    /// Hand a window's decoding problem to the decoder; the owner polls it.
    fn start_decode(&mut self, decode: tasks::PendingDecode) {
        let slots = Arc::clone(&self.slots);
        let decoder = self.decoder.clone();
        self.decodes_in_flight.push(Box::pin(async move {
            let task = decode.task();
            let started = std::time::Instant::now();
            let answer = decoder.decode_loaded(decode.problem()).await;
            let solve = started.elapsed();
            let result = match answer {
                Ok(answer) => std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    tasks::finish_window(slots.as_ref(), decode, &answer)
                }))
                .unwrap_or_else(|_| Err(Status::internal("block window completion panicked"))),
                Err(status) => Err(status),
            };
            (task, result, solve)
        }));
        self.decode_wake.woken.store(true, Ordering::Release);
    }

    /// Start the decodes the workers handed over and finish those that completed.
    fn service_decodes(&mut self) -> bool {
        let mut progressed = false;
        while let Ok(Some(decode)) = try_receive(&self.decode_requests) {
            progressed = true;
            self.start_decode(decode);
        }
        progressed | self.poll_decodes()
    }

    /// Poll the decodings that were woken, completing each that finished.
    fn poll_decodes(&mut self) -> bool {
        use futures_util::Stream as _;
        if !self.decode_wake.woken.swap(false, Ordering::AcqRel) {
            return false;
        }
        let _runtime = self.runtime.enter();
        let waker = std::task::Waker::from(Arc::clone(&self.decode_wake));
        let mut context = std::task::Context::from_waker(&waker);
        let mut progressed = false;
        while let std::task::Poll::Ready(Some((task, result, solve))) =
            std::pin::Pin::new(&mut self.decodes_in_flight).poll_next(&mut context)
        {
            progressed = true;
            if let Some(profile) = &self.dataflow.profile {
                profile.lock().unwrap().solved(task, solve);
            }
            if let Err(error) = result
                .map_err(|status| format!("{} failed: {}", self.slots.describe_task(task), status.message()))
                .and_then(|()| self.dataflow.complete(task))
            {
                self.state.fail(error);
                break;
            }
        }
        progressed
    }
}

fn try_receive<T>(receiver: &mpsc::Receiver<T>) -> Result<Option<T>, ()> {
    match receiver.try_recv() {
        Ok(value) => Ok(Some(value)),
        Err(mpsc::TryRecvError::Empty) => Ok(None),
        Err(mpsc::TryRecvError::Disconnected) => Err(()),
    }
}

/// The owner's planned gadgets and inputs.
pub(super) struct OwnerChannels {
    pub entries: mpsc::Receiver<Vec<Entry>>,
    pub inputs: mpsc::Receiver<MeasurementBatch>,
}

impl Owner<'_> {
    /// Run the shot until a reset stops it or it fails.
    fn run(
        &mut self,
        entries: &mpsc::Receiver<Vec<Entry>>,
        inputs: &mpsc::Receiver<MeasurementBatch>,
    ) -> Result<(), String> {
        let mut received = VecDeque::new();
        let mut idle_since = None;
        loop {
            if self.state.cancelled.load(Ordering::Acquire) {
                while !self.dataflow.idle() {
                    std::thread::yield_now();
                }
                self.decodes_in_flight.clear();
                return self.state.error().map_or(Ok(()), Err);
            }
            let mut phase = self.dataflow.profile.as_ref().map(|_| std::time::Instant::now());
            let pass_started = phase;
            let mut progressed = self.service_decodes();
            if let (Some(profile), Some(started)) = (&self.dataflow.profile, phase.as_mut()) {
                profile.lock().unwrap().phase(0, started);
            }
            loop {
                match try_receive(inputs) {
                    Ok(Some(input)) => {
                        progressed = true;
                        if let Err(error) = self.accept_batch(input) {
                            self.state.fail(error);
                            break;
                        }
                        // Start the decodes this input readied before taking the next.
                        self.service_decodes();
                    }
                    Ok(None) => break,
                    Err(()) => {
                        self.state
                            .fail("the input stream closed before the end of the program".into());
                        break;
                    }
                }
            }
            if let (Some(profile), Some(started)) = (&self.dataflow.profile, phase.as_mut()) {
                profile.lock().unwrap().phase(1, started);
            }
            // Reuse freed slots as they free up, rather than many at once.
            self.reuse_freed_slots();
            // Register in bounded steps, so that inputs and decodes are not held
            // back, unless received measurements wait for their gadgets' blocks.
            let limit = registration_limit(&self.pending_batches);
            let mut blocks = false;
            for _ in 0..limit {
                if received.is_empty()
                    && let Ok(Some(group)) = try_receive(entries)
                {
                    received = VecDeque::from(group);
                }
                let Some(entry) = received.pop_front() else { break };
                progressed = true;
                let registered = match entry {
                    Entry::Block(block) => {
                        blocks = true;
                        self.register_block(block)
                    }
                    Entry::Window(window) => self.register_window(window),
                    Entry::Release(gid) => self.slot_of(gid).map(|slot| self.slots.release(slot)),
                };
                if let Err(error) = registered {
                    self.state.fail(error);
                    break;
                }
            }
            // Publish the measurements that waited for the new blocks together.
            if blocks && let Err(error) = self.write_received() {
                self.state.fail(error);
            }
            if let (Some(profile), Some(started)) = (&self.dataflow.profile, phase.as_mut()) {
                profile.lock().unwrap().phase(2, started);
            }
            if let (Some(profile), Some(started)) = (&self.dataflow.profile, pass_started) {
                profile.lock().unwrap().pass(progressed, started);
            }
            if progressed {
                idle_since = None;
            } else if self
                .config
                .idle_spin
                .saturating_sub(idle_since.get_or_insert_with(std::time::Instant::now).elapsed())
                .is_zero()
            {
                std::thread::park_timeout(std::time::Duration::from_millis(1));
            } else {
                std::hint::spin_loop();
            }
        }
    }
}

pub(super) fn run_owner(
    config: &ShotConfig,
    state: &Arc<ShotState>,
    executor: &Arc<Executor>,
    decoder: &DynDecoder,
    runtime: &tokio::runtime::Handle,
    slots: Arc<Slots>,
    channels: &OwnerChannels,
) -> Result<(), String> {
    let count = config.slots;
    // Diagnostics (`DEQ_TRACE_DIAGNOSTICS=1`) record a profile of the shot.
    #[cfg(feature = "cli")]
    let profile = crate::misc::fastrace::system_diagnostics_enabled();
    #[cfg(not(feature = "cli"))]
    let profile = false;
    let (decode_sender, decode_requests) = mpsc::channel();
    let mut owner = Owner {
        config,
        state,
        slots: Arc::clone(&slots),
        decoder,
        runtime,
        dataflow: Arc::new(Dataflow::new(
            Arc::clone(&slots),
            Arc::clone(state),
            Arc::clone(executor),
            config.worker_threads,
            decode_sender,
            profile.then(|| super::profile::Profile::new(count)),
        )),
        decode_requests,
        slot_of_gid: HashMap::new(),
        free_slots: (0..count).rev().collect(),
        input_dependents: vec![Vec::new(); count],
        decodes_in_flight: futures_util::stream::FuturesUnordered::new(),
        decode_wake: Arc::new(DecodeWake {
            woken: AtomicBool::new(false),
            owner: std::thread::current(),
        }),
        registered: 0,
        published: 0,
        received: 0,
        pending_batches: VecDeque::new(),
        awaiting_measurements: VecDeque::new(),
        peak_live: 0,
    };
    let result = owner.run(&channels.entries, &channels.inputs);
    owner.abort_replies(
        result
            .as_ref()
            .err()
            .map_or("the shot was reset before this gadget was decoded", String::as_str),
    );
    owner.slots.clear();
    result?;
    let most_live = owner.peak_live;
    if let Some(profile) = &owner.dataflow.profile {
        eprintln!("{}", profile.lock().unwrap().report(most_live));
    }
    Ok(())
}

/// Entries registered per pass: whole groups while received measurements wait
/// for their gadgets' blocks, otherwise a few, so inputs and decodes go first.
#[inline]
fn registration_limit(pending: &VecDeque<PendingBatch>) -> usize {
    if pending.iter().any(|batch| !batch.gadgets.is_empty()) {
        ENTRY_GROUP
    } else {
        ENTRIES_PER_PASS
    }
}

#[cfg(test)]
mod tests {
    use super::super::executor::Placement;
    use super::super::types::LibraryTypes;
    use super::*;
    use std::time::Duration;

    #[test]
    fn passes_register_whole_groups_only_while_measurements_wait() {
        let batch = |waiting: bool| PendingBatch {
            gadgets: waiting
                .then(|| (BitVector::default(), Reply::One(tokio::sync::oneshot::channel().0)))
                .into_iter()
                .collect(),
        };
        assert_eq!(registration_limit(&VecDeque::new()), ENTRIES_PER_PASS);
        assert_eq!(registration_limit(&VecDeque::from([batch(false)])), ENTRIES_PER_PASS);
        assert_eq!(registration_limit(&VecDeque::from([batch(false), batch(true)])), ENTRY_GROUP);
    }

    #[test]
    fn serviced_decodes_report_progress_when_they_start_or_finish() {
        let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        let config = ShotConfig {
            types: Arc::new(LibraryTypes::new(&crate::bin::Library::default()).unwrap()),
            slots: 1,
            stride: 1,
            readout_history: 64,
            worker_threads: 1,
            max_templates: 1,
            owner_cpus: None,
            planner_cpus: None,
            idle_spin: Duration::ZERO,
        };
        let state = Arc::new(ShotState::default());
        let slots = Arc::new(Slots::new(1, 1, 64));
        let executor = Arc::new(Executor::new(1, Placement::Inherit, Duration::ZERO).unwrap());
        let decoder = DynDecoder::Mock(Arc::new(crate::decoder::mock_decoder::MockDecoder::new()));
        let (decode_sender, decode_requests) = mpsc::channel();
        let dataflow = Dataflow::new(
            Arc::clone(&slots),
            Arc::clone(&state),
            executor,
            1,
            decode_sender.clone(),
            None,
        );
        let mut owner = Owner {
            config: &config,
            state: &state,
            slots,
            decoder: &decoder,
            runtime: runtime.handle(),
            dataflow: Arc::new(dataflow),
            decode_requests,
            slot_of_gid: HashMap::new(),
            free_slots: vec![0],
            input_dependents: vec![Vec::new()],
            decodes_in_flight: futures_util::stream::FuturesUnordered::new(),
            decode_wake: Arc::new(DecodeWake {
                woken: AtomicBool::new(false),
                owner: std::thread::current(),
            }),
            registered: 0,
            published: 0,
            received: 0,
            pending_batches: VecDeque::new(),
            awaiting_measurements: VecDeque::new(),
            peak_live: 0,
        };
        let finish_one = |owner: &mut Owner<'_>| {
            owner.decodes_in_flight.push(Box::pin(async {
                (task(0, WINDOW), Err(Status::internal("no solution")), Duration::ZERO)
            }));
            owner.decode_wake.woken.store(true, Ordering::Release);
        };
        assert!(!owner.service_decodes(), "no decode started or finished");
        finish_one(&mut owner);
        assert!(owner.service_decodes(), "a decode finished");
        assert_eq!(state.error().unwrap(), "task 1 of slot 0 failed: no solution");
        finish_one(&mut owner);
        decode_sender.send(tasks::PendingDecode::for_slot(0)).unwrap();
        assert!(owner.service_decodes(), "a decode started and another finished");
    }
}
