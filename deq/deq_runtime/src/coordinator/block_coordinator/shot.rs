//! One shot of the block coordinator, and the threads that decode it.
//!
//! The client sends the program through `ExecuteBatch` and the measurements
//! through `Decode` and `DecodeBatch`. Three kinds of threads cooperate:
//!
//! - the [planner](super::planner) turns the program into each gadget's block,
//!   as soon as its check model arrives, and its window, as soon as every error
//!   touching the window's checks is known, and releases each gadget once no
//!   later entry refers to it;
//! - the [owner](super::owner) gives each block a [slot](super::slots), registers
//!   its tasks, writes each gadget's measurements into its slot, calls the
//!   decoder for the windows that need it, and reuses freed slots;
//! - CPU workers run the ready [tasks](super::tasks), satisfy the tasks waiting
//!   for them (see [`super::dataflow`]), and answer each gadget's decode request
//!   once its frame is set. Tasks a readout waits for run first.
//!
//! Memory therefore depends on `slots`, the gadgets live at once, not on the
//! program's length. `ExecuteBatch` never waits: a program with more live
//! gadgets than slots fails the shot.

use super::constants::ENTRY_GROUP;
use super::executor::Executor;
use super::owner::{MeasurementBatch, OwnerChannels, run_owner};
use super::planner::{Entry, Planner, zero_based};
use super::plans::TemplateCache;
use super::slots::Slots;
use super::types::LibraryTypes;
use crate::decoder::DynDecoder;
use crate::util::BitVector;
use crate::{bin, coordinator};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, OnceLock};
use tonic::Status;

/// Where one gadget's readouts go once its frame finishes.
pub(super) enum Reply {
    One(tokio::sync::oneshot::Sender<Result<coordinator::Readouts, Status>>),
    Batch(tokio::sync::mpsc::UnboundedSender<Result<coordinator::Readouts, Status>>),
}

impl Reply {
    pub fn send(self, result: Result<coordinator::Readouts, Status>) {
        match self {
            Self::One(sender) => {
                let _ = sender.send(result);
            }
            Self::Batch(sender) => {
                let _ = sender.send(result);
            }
        }
    }
}

/// Limits and placement of a shot.
#[derive(Clone)]
pub(super) struct ShotConfig {
    pub types: Arc<LibraryTypes>,
    /// Gadgets live at once.
    pub slots: usize,
    /// Measurement bytes of each slot, enough for the library's largest type.
    pub stride: usize,
    /// Readouts the history for conditional corrections holds (a power of two).
    pub readout_history: usize,
    pub worker_threads: usize,
    pub max_templates: usize,
    /// CPUs of the owner.
    pub owner_cpus: Option<Vec<usize>>,
    /// CPUs of the planner thread.
    pub planner_cpus: Option<Vec<usize>>,
    /// How long the idle owner polls before parking.
    pub idle_spin: std::time::Duration,
}

/// State shared by one shot's threads.
#[derive(Default)]
pub(super) struct ShotState {
    pub cancelled: AtomicBool,
    error: Mutex<Option<String>>,
    /// Gadgets whose instructions were accepted.
    executed: AtomicUsize,
    /// Set when the owner has stopped, after its last readout.
    finished: AtomicBool,
    /// The owner, woken by every event it waits for once it parks.
    owner: OnceLock<std::thread::Thread>,
}

impl ShotState {
    /// The error that stopped the shot, if one did.
    pub fn error(&self) -> Option<String> {
        self.error.lock().unwrap().clone()
    }

    pub fn fail(&self, error: String) {
        self.error.lock().unwrap().get_or_insert(error);
        self.cancelled.store(true, Ordering::Release);
        self.wake();
    }

    /// Unpark the owner; cheap while it is polling.
    pub fn wake(&self) {
        if let Some(owner) = self.owner.get() {
            owner.unpark();
        }
    }
}

/// Plan each program batch as it arrives, until the shot stops.
fn run_planner(
    config: &ShotConfig,
    state: &ShotState,
    templates: &TemplateCache,
    decoder: &DynDecoder,
    runtime: &tokio::runtime::Handle,
    program: &mpsc::Receiver<Vec<bin::instruction::Create>>,
    entries: &mpsc::Sender<Vec<Entry>>,
) -> Result<(), String> {
    let mut planner = Planner::new(Arc::clone(&config.types), config.max_templates, Arc::clone(templates));
    // Entries go to the owner in groups, sparing it a channel operation per entry.
    let flush = |pending: &mut Vec<Entry>| {
        if pending.is_empty() {
            return Ok(());
        }
        entries
            .send(std::mem::replace(pending, Vec::with_capacity(ENTRY_GROUP)))
            .map_err(|_| "the decoder stopped before planning finished".to_string())?;
        state.wake();
        Ok::<(), String>(())
    };
    let emit = |entry: Entry, pending: &mut Vec<Entry>| {
        // Load each new decoding graph here rather than in the owner, which
        // polls the decodings a load may wait for. The entries before it go
        // first, so that they do not wait for the load.
        if let Entry::Window(window) = &entry
            && let Some(window) = &window.plans.window
            && window.template.hypergraph_id.get().is_none()
        {
            flush(pending)?;
            let loaded = runtime
                .block_on(decoder.load_hypergraph(window.template.graph.graph().clone()))
                .map_err(|status| status.message().to_string())?;
            let _ = window.template.hypergraph_id.set(loaded.hid);
        }
        pending.push(entry);
        if pending.len() == ENTRY_GROUP {
            flush(pending)?;
        }
        Ok(())
    };
    let mut pending = Vec::with_capacity(ENTRY_GROUP);
    loop {
        if state.cancelled.load(Ordering::Acquire) {
            return Ok(());
        }
        let batch = match program.recv_timeout(std::time::Duration::from_millis(10)) {
            Ok(batch) => batch,
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => return Ok(()),
        };
        for create in batch {
            planner.add(create)?;
            planner.advance(&mut |entry| emit(entry, &mut pending))?;
        }
        flush(&mut pending)?;
    }
}

fn pin_current_thread(cpus: Option<&[usize]>, role: &str) {
    if let Some(cpus) = cpus
        && let Err(error) = crate::misc::topology::bind_current_thread(cpus)
    {
        eprintln!("block coordinator {role} keeps its inherited affinity: {error}");
    }
}

/// The program received so far.
struct ProgramFeed {
    sender: mpsc::Sender<Vec<bin::instruction::Create>>,
    gadgets: usize,
}

/// Decode requests waiting for every earlier gadget's, so that the owner
/// receives measurements in program order.
#[derive(Default)]
struct MeasurementFeed {
    sender: Option<mpsc::Sender<MeasurementBatch>>,
    /// The next gadget the owner expects.
    next: usize,
    waiting: BTreeMap<usize, (BitVector, Reply)>,
    seed: Option<Option<u64>>,
}

impl MeasurementFeed {
    /// Stop accepting requests and answer every waiting one with `error`.
    fn close(feed: &Mutex<Self>, error: &str) {
        let waiting = {
            let mut feed = feed.lock().unwrap();
            feed.sender.take();
            std::mem::take(&mut feed.waiting)
        };
        for (_, reply) in waiting.into_values() {
            reply.send(Err(Status::aborted(error.to_string())));
        }
    }
}

/// One shot: its planner and owner threads and the queues feeding them.
pub(super) struct Shot {
    state: Arc<ShotState>,
    program: Mutex<ProgramFeed>,
    measurements: Arc<Mutex<MeasurementFeed>>,
    threads: Mutex<Vec<std::thread::JoinHandle<()>>>,
}

impl Shot {
    /// Start the planner and owner of a new shot on clean `slots`.
    ///
    /// # Errors
    /// Fails if a thread cannot start.
    pub fn start(
        config: &Arc<ShotConfig>,
        executor: &Arc<Executor>,
        decoder: &DynDecoder,
        templates: &TemplateCache,
        slots: Arc<Slots>,
    ) -> Result<Self, String> {
        let runtime = tokio::runtime::Handle::current();
        let state = Arc::new(ShotState::default());
        let (entry_sender, entries) = mpsc::channel();
        let (program_sender, program) = mpsc::channel();
        let (input_sender, inputs) = mpsc::channel();
        let measurements = Arc::new(Mutex::new(MeasurementFeed {
            sender: Some(input_sender),
            ..MeasurementFeed::default()
        }));
        let planner = {
            let (config, state, templates, decoder, runtime) = (
                Arc::clone(config),
                Arc::clone(&state),
                Arc::clone(templates),
                decoder.clone(),
                runtime.clone(),
            );
            std::thread::Builder::new().name("deq-block-plan".into()).spawn(move || {
                pin_current_thread(config.planner_cpus.as_deref(), "planner");
                if let Err(error) = run_planner(&config, &state, &templates, &decoder, &runtime, &program, &entry_sender) {
                    state.fail(error);
                }
            })
        }
        .map_err(|error| error.to_string())?;
        let owner = {
            let (config, state, executor, decoder, measurements) = (
                Arc::clone(config),
                Arc::clone(&state),
                Arc::clone(executor),
                decoder.clone(),
                Arc::clone(&measurements),
            );
            std::thread::Builder::new().name("deq-block".into()).spawn(move || {
                let _ = state.owner.set(std::thread::current());
                pin_current_thread(config.owner_cpus.as_deref(), "owner");
                let channels = OwnerChannels { entries, inputs };
                if let Err(error) = run_owner(&config, &state, &executor, &decoder, &runtime, slots, &channels) {
                    state.fail(error);
                }
                state.finished.store(true, Ordering::Release);
                MeasurementFeed::close(
                    &measurements,
                    &state
                        .error
                        .lock()
                        .unwrap()
                        .clone()
                        .unwrap_or_else(|| "the shot has ended; reset starts the next".into()),
                );
            })
        };
        let owner = match owner {
            Ok(owner) => owner,
            Err(error) => {
                state.fail(error.to_string());
                let _ = planner.join();
                return Err(error.to_string());
            }
        };
        Ok(Self {
            state,
            program: Mutex::new(ProgramFeed {
                sender: program_sender,
                gadgets: 0,
            }),
            measurements,
            threads: Mutex::new(vec![planner, owner]),
        })
    }

    /// The shot's error, or that it has ended.
    pub fn error(&self) -> String {
        self.state
            .error
            .lock()
            .unwrap()
            .clone()
            .unwrap_or_else(|| "the shot has ended; reset starts the next".into())
    }

    fn ended(&self) -> bool {
        self.state.finished.load(Ordering::Acquire) || self.state.cancelled.load(Ordering::Acquire)
    }

    /// Gadgets whose instructions were accepted.
    pub fn executed(&self) -> usize {
        self.state.executed.load(Ordering::Acquire)
    }

    /// Queue program instructions for planning and return their IDs. Gadgets must be numbered in program order;
    /// zero IDs are assigned, check models taking their gadget's ID and error
    /// models their check model's.
    ///
    /// # Errors
    /// Rejects instructions out of program order, leaving the program
    /// unchanged, and fails once the shot has stopped.
    pub fn execute(&self, instructions: Vec<bin::Instruction>) -> Result<Vec<u64>, Status> {
        use bin::instruction::Create;
        let mut feed = self.program.lock().unwrap();
        let mut gadgets = feed.gadgets;
        let mut ids = Vec::with_capacity(instructions.len());
        let mut creates = Vec::with_capacity(instructions.len());
        for instruction in instructions {
            let create = instruction
                .create
                .ok_or_else(|| Status::invalid_argument("empty program instruction"))?;
            let create = match create {
                Create::Gadget(mut gadget) => {
                    gadgets += 1;
                    let next = u64::try_from(gadgets).unwrap();
                    if gadget.gid == 0 {
                        gadget.gid = next;
                    } else if gadget.gid != next {
                        return Err(Status::invalid_argument(format!(
                            "block coordinator numbers gadgets in program order: expected gadget {next}, not {}",
                            gadget.gid
                        )));
                    }
                    ids.push(gadget.gid);
                    Create::Gadget(gadget)
                }
                Create::CheckModel(mut model) => {
                    if model.cid == 0 {
                        model.cid = model.gid;
                    }
                    ids.push(model.cid);
                    Create::CheckModel(model)
                }
                Create::ErrorModel(mut model) => {
                    if model.eid == 0 {
                        model.eid = model.cid;
                    }
                    ids.push(model.eid);
                    Create::ErrorModel(model)
                }
            };
            creates.push(create);
        }
        feed.sender.send(creates).map_err(|_| Status::aborted(self.error()))?;
        feed.gadgets = gadgets;
        self.state.executed.store(gadgets, Ordering::Release);
        Ok(ids)
    }

    /// Queue the measurements of executed gadgets; each reply receives its
    /// gadget's readouts once its frame finishes.
    ///
    /// Gadgets may arrive in any order, each once; the owner receives them in
    /// program order.
    ///
    /// # Errors
    /// Rejects unsupported features, malformed or repeated outcomes, gadgets
    /// not yet executed, and a changing decoder seed, without queuing any of
    /// the requests; fails once the shot has stopped.
    pub fn submit(&self, requests: Vec<(coordinator::Outcomes, Reply)>) -> Result<(), Status> {
        if self.ended() {
            return Err(Status::aborted(self.error()));
        }
        let executed = self.executed();
        let mut checked = Vec::with_capacity(requests.len());
        for (request, reply) in requests {
            if request.loss_mask.is_some() || !request.modifiers.is_empty() {
                return Err(Status::invalid_argument(
                    "block coordinator does not support losses or probability updates",
                ));
            }
            let outcomes: BitVector = request.outcomes.ok_or_else(|| Status::invalid_argument("missing outcomes"))?;
            crate::misc::validation::validate_outcomes(&outcomes, None, outcomes.size).map_err(Status::invalid_argument)?;
            let gid = zero_based(request.gid).map_err(Status::invalid_argument)?;
            if gid >= executed {
                return Err(Status::failed_precondition(format!(
                    "gadget {} must be executed before it is decoded",
                    gid + 1
                )));
            }
            checked.push((gid, request.decoder_seed, outcomes, reply));
        }
        let mut feed = self.measurements.lock().unwrap();
        if feed.sender.is_none() {
            return Err(Status::aborted(self.error()));
        }
        let mut seed = feed.seed;
        for &(_, decoder_seed, ..) in &checked {
            coordinator::accept_decoder_seed(&mut seed, decoder_seed)?;
        }
        let first = feed.next;
        let in_order = feed.waiting.is_empty() && checked.iter().zip(first..).all(|(&(gid, ..), next)| gid == next);
        let gadgets = if in_order {
            checked.into_iter().map(|(_, _, outcomes, reply)| (outcomes, reply)).collect()
        } else {
            let mut gids: Vec<usize> = checked.iter().map(|&(gid, ..)| gid).collect();
            gids.sort_unstable();
            if gids.windows(2).any(|pair| pair[0] == pair[1]) {
                return Err(Status::invalid_argument("a batch decodes each gadget at most once"));
            }
            if let Some(&gid) = gids.iter().find(|&&gid| gid < first || feed.waiting.contains_key(&gid)) {
                return Err(Status::already_exists(format!("gadget {} was already decoded", gid + 1)));
            }
            for (gid, _, outcomes, reply) in checked {
                feed.waiting.insert(gid, (outcomes, reply));
            }
            let mut gadgets = Vec::new();
            while let Some(gadget) = {
                let next = first + gadgets.len();
                feed.waiting.remove(&next)
            } {
                gadgets.push(gadget);
            }
            gadgets
        };
        feed.seed = seed;
        if gadgets.is_empty() {
            return Ok(());
        }
        feed.next += gadgets.len();
        let input = MeasurementBatch {
            first,
            gadgets,
            seed: seed.flatten(),
            sent: std::time::Instant::now(),
        };
        let sent = feed.sender.as_ref().is_some_and(|sender| sender.send(input).is_ok());
        drop(feed);
        if !sent {
            return Err(Status::aborted(self.error()));
        }
        self.state.wake();
        Ok(())
    }

    /// Cancel the shot and wait for its threads.
    pub fn stop(&self) {
        if !self.state.finished.load(Ordering::Acquire) {
            self.state.cancelled.store(true, Ordering::Release);
            self.state.wake();
        }
        for thread in std::mem::take(&mut *self.threads.lock().unwrap()) {
            let _ = thread.join();
        }
        MeasurementFeed::close(&self.measurements, &self.error());
    }
}

impl Drop for Shot {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    /// A shot without threads, that has executed one gadget, and the receiver
    /// of the measurements it would hand to its owner.
    fn shot(state: ShotState) -> (Shot, mpsc::Receiver<MeasurementBatch>) {
        let (program, _) = mpsc::channel();
        let (inputs, received) = mpsc::channel();
        state.executed.store(1, Ordering::Release);
        let shot = Shot {
            state: Arc::new(state),
            program: Mutex::new(ProgramFeed {
                sender: program,
                gadgets: 1,
            }),
            measurements: Arc::new(Mutex::new(MeasurementFeed {
                sender: Some(inputs),
                ..MeasurementFeed::default()
            })),
            threads: Mutex::new(Vec::new()),
        };
        (shot, received)
    }

    fn first_gadget() -> Vec<(coordinator::Outcomes, Reply)> {
        let (reply, _) = tokio::sync::oneshot::channel();
        let outcomes = coordinator::Outcomes {
            gid: 1,
            outcomes: Some(BitVector::default()),
            ..Default::default()
        };
        vec![(outcomes, Reply::One(reply))]
    }

    #[test]
    fn stopped_shots_reject_measurements_with_their_error() {
        let (running, received) = shot(ShotState::default());
        running.submit(first_gadget()).unwrap();
        assert_eq!(received.try_recv().unwrap().first, 0);
        let failed = ShotState::default();
        failed.fail("the decoder failed".into());
        let finished = ShotState::default();
        finished.finished.store(true, Ordering::Release);
        for (state, message) in [
            (failed, "the decoder failed"),
            (finished, "the shot has ended; reset starts the next"),
        ] {
            let (stopped, received) = shot(state);
            let status = stopped.submit(first_gadget()).unwrap_err();
            assert_eq!((status.code(), status.message()), (tonic::Code::Aborted, message));
            assert!(received.try_recv().is_err());
        }
    }

    #[test]
    fn waking_unparks_the_owner() {
        let state = ShotState::default();
        state.wake();
        state.owner.set(std::thread::current()).unwrap();
        state.wake();
        let parked = std::time::Instant::now();
        std::thread::park_timeout(Duration::from_secs(10));
        assert!(parked.elapsed() < Duration::from_secs(5));
    }

    #[cfg(feature = "mwpm")]
    #[test]
    fn planned_entries_reach_the_owner_in_groups() {
        let library = super::super::tests::chain(200);
        let config = ShotConfig {
            types: Arc::new(LibraryTypes::new(&super::super::tests::types(&library)).unwrap()),
            slots: 1,
            stride: 1,
            readout_history: 64,
            worker_threads: 1,
            max_templates: 16,
            owner_cpus: None,
            planner_cpus: None,
            idle_spin: Duration::ZERO,
        };
        let decoder = DynDecoder::Mock(Arc::new(crate::decoder::mock_decoder::MockDecoder::new()));
        let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        let (program_sender, program) = mpsc::channel();
        let (entry_sender, entries) = mpsc::channel();
        program_sender
            .send(
                library
                    .program
                    .into_iter()
                    .map(|instruction| instruction.create.unwrap())
                    .collect(),
            )
            .unwrap();
        drop(program_sender);
        run_planner(
            &config,
            &ShotState::default(),
            &TemplateCache::default(),
            &decoder,
            runtime.handle(),
            &program,
            &entry_sender,
        )
        .unwrap();
        drop(entry_sender);
        let groups: Vec<usize> = entries.iter().map(|group| group.len()).collect();
        assert!(groups.iter().all(|&length| length <= ENTRY_GROUP), "{groups:?}");
        assert!(
            groups.iter().filter(|&&length| length == ENTRY_GROUP).count() >= 5,
            "{groups:?}"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn pinned_threads_run_only_on_their_cpus() {
        std::thread::spawn(|| {
            let cpu = usize::try_from(unsafe { libc::sched_getcpu() }).unwrap();
            pin_current_thread(Some(&[cpu][..]), "test");
            let mut mask: libc::cpu_set_t = unsafe { std::mem::zeroed() };
            let result = unsafe { libc::sched_getaffinity(0, std::mem::size_of_val(&mask), &raw mut mask) };
            assert_eq!(result, 0);
            assert_eq!(unsafe { libc::CPU_COUNT(&mask) }, 1);
            assert!(unsafe { libc::CPU_ISSET(cpu, &mask) });
        })
        .join()
        .unwrap();
    }
}
