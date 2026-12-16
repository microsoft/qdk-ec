//! The controller of a static program: it executes the program in every shot
//! and splits each batch of measurements into its gadgets' decode requests.
//!
//! Static programs are prepared offline, as the static compiler writes them,
//! and executed as they are:
//! - in file order, each gadget followed by its check model, then that check
//!   model's error model, the order the coordinators expect;
//! - with every instruction ID, gadgets numbered by their position in the
//!   program: decode requests address the n-th gadget as `gid = n`.
//!
//! Only the gadget IDs, which decoding relies on, and the presence of the
//! others are checked at runtime; programs relying on the format's automatic
//! ID assignment are rejected, and the coordinator must keep the IDs. A
//! misordered program fails in the coordinator.
//!
//! The program reaches the coordinator through `ExecuteBatch` only as far as
//! the client asks. A timed client calls [`StaticController::execute_through`]
//! a lead time before each gadget's completion; otherwise each batch of
//! measurements executes the gadgets it completes, so without a lead a gadget
//! is executed together with its measurements. Measurements are decoded
//! through `DecodeBatch`, and the readouts of a shot are returned with its last
//! batch or, for a local subscriber, handed over as `DecodeBatch` responses.

use crate::bin;
use crate::coordinator::{self, CoordinatorClient, ResetRequest};
#[cfg(feature = "cli")]
use crate::misc::bit_vector;
use crate::misc::fastrace::{Span, SpanContext};
use crate::util::BitVector;
use hashbrown::HashMap;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;
#[cfg(feature = "cli")]
use structdoc::StructDoc;
use tokio::sync::{Mutex, RwLock};
use tokio::task::JoinSet;
use tonic::Status;
#[cfg(feature = "cli")]
use tonic::transport::server::Router;
#[cfg(feature = "cli")]
use tonic::{Request, Response};

include!("../proto/deq.controller.static_controller.rs");
include!("../proto/deq.controller.static_controller.fields.rs");

const DECODE_TASK_BATCH_SIZE: usize = 16;

/// Maximum program instructions per `ExecuteBatch` call.
const EXECUTE_BATCH_SIZE: usize = 1024;

/// `ExecuteBatch` calls a streamed program is read ahead of its execution:
/// tens of blocks of a wide brickwall, so that a reader paused for a few
/// milliseconds does not delay a timed client executing a few blocks ahead.
const READ_AHEAD_BATCHES: usize = 64;

fn default_decode_task_batch_size() -> usize {
    DECODE_TASK_BATCH_SIZE
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "cli", derive(StructDoc))]
#[serde(deny_unknown_fields)]
pub struct StaticControllerConfig {
    /// the static library (`.deq.bin`, optionally gzip-compressed), see `proto/deq_bin.proto`
    pub filepath: String,
    /// Read the program from `filepath` in every shot rather than holding it in
    /// memory, for programs too large for it.
    #[serde(default)]
    pub stream_program: bool,
    #[serde(default)]
    pub reset_library: bool,
    #[serde(default)]
    pub reset_decoder_service: bool,
    /// Maximum gadgets per `DecodeBatch` call and its Tokio task (default 16);
    /// must be positive. One gives each gadget its own task.
    ///
    /// Each completed gadget's readouts are awaited through an in-process
    /// coordinator call that mostly waits for its window to commit; a wide
    /// program creates hundreds of these per delivery. Grouping them amortizes
    /// Tokio task creation and scheduling, at the cost of polling a group
    /// together. 16 was the best size measured with the window coordinator on a
    /// 120-core host; larger groups were slower, partly because `try_join_all`
    /// added a scheduling layer above 30 children.
    #[serde(default = "default_decode_task_batch_size")]
    pub decode_task_batch_size: usize,
}

pub struct StaticController {
    pub config: StaticControllerConfig,
    /// The library: its types, and unless the program is streamed, its program
    /// in execution order, each gadget followed by its check and error models.
    pub library: Arc<bin::Library>,
    /// Measurements of each gadget type.
    #[cfg_attr(not(feature = "cli"), allow(dead_code))]
    measurements: Arc<HashMap<u64, u32>>,
    coordinator: RwLock<Option<CoordinatorClient>>,
    #[cfg_attr(not(feature = "cli"), allow(dead_code))]
    state: Arc<Mutex<Shot>>,
}

/// The decoding state of one shot.
#[cfg_attr(not(feature = "cli"), allow(dead_code))]
struct Shot {
    feed: Feed,
    /// The next gadget, in program order, to decode once its measurements arrive.
    next_index: usize,
    /// Measurement-free gadgets below this were decoded ahead of their turn.
    released: usize,
    /// Received measurements of the gadgets from `next_index` on.
    outcomes: BitVector,
    /// Loss flags in lockstep with `outcomes`, if the shot's first batch had them.
    loss_mask: Option<BitVector>,
    /// Measurements before `outcomes`, all decoded.
    decoded_measurements: usize,
    /// Seed selected by the first request in a shot. The outer option records whether
    /// that request arrived; the inner option preserves an absent seed.
    decoder_seed: Option<Option<u64>>,
    /// Background readout collection, by gadget group.
    pending_decodes: JoinSet<Result<Vec<coordinator::Readouts>, Status>>,
    /// Readouts collected for the shot's last batch, by gadget.
    readouts: Vec<Option<coordinator::Readouts>>,
    #[cfg(feature = "cli")]
    subscriber: Option<std::sync::mpsc::Sender<coordinator::ReadoutStream>>,
}

impl Shot {
    fn new(feed: Feed) -> Self {
        Self {
            feed,
            next_index: 0,
            released: 0,
            outcomes: BitVector::default(),
            loss_mask: None,
            decoded_measurements: 0,
            decoder_seed: None,
            pending_decodes: JoinSet::new(),
            readouts: Vec::new(),
            #[cfg(feature = "cli")]
            subscriber: None,
        }
    }
}

/// Where each shot reads its program from.
enum ProgramSource {
    Memory(Arc<bin::Library>),
    File(PathBuf),
}

/// A shot's program, in `ExecuteBatch` calls of at most [`EXECUTE_BATCH_SIZE`]
/// instructions; the last one is flagged.
#[cfg_attr(not(feature = "cli"), allow(dead_code))]
enum Batches {
    Memory { library: Arc<bin::Library>, next: usize },
    File(tokio::sync::mpsc::Receiver<Result<(Vec<bin::Instruction>, bool), String>>),
}

#[cfg_attr(not(feature = "cli"), allow(dead_code))]
impl Batches {
    fn open(source: ProgramSource) -> Self {
        match source {
            ProgramSource::Memory(library) => Self::Memory { library, next: 0 },
            ProgramSource::File(path) => {
                let (sender, receiver) = tokio::sync::mpsc::channel(READ_AHEAD_BATCHES);
                tokio::task::spawn_blocking(move || {
                    let read = || -> Result<(), String> {
                        let mut stream = crate::misc::program_stream::ProgramStream::open(&path)?;
                        loop {
                            let mut batch = Vec::with_capacity(EXECUTE_BATCH_SIZE);
                            let mut last = false;
                            while batch.len() < EXECUTE_BATCH_SIZE {
                                let Some(create) = stream.next_instruction_without_metadata()? else {
                                    last = true;
                                    break;
                                };
                                batch.push(bin::Instruction { create: Some(create) });
                            }
                            if sender.blocking_send(Ok((batch, last))).is_err() || last {
                                return Ok(());
                            }
                        }
                    };
                    if let Err(error) = read() {
                        let _ = sender.blocking_send(Err(error));
                    }
                });
                Self::File(receiver)
            }
        }
    }

    async fn next(&mut self) -> Result<(Vec<bin::Instruction>, bool), Status> {
        match self {
            Self::Memory { library, next } => {
                let end = (*next + EXECUTE_BATCH_SIZE).min(library.program.len());
                let batch = library.program[*next..end].to_vec();
                *next = end;
                Ok((batch, end == library.program.len()))
            }
            Self::File(receiver) => receiver
                .recv()
                .await
                .ok_or_else(|| Status::internal("the program reader stopped"))?
                .map_err(Status::invalid_argument),
        }
    }
}

/// The ID of a static program instruction, counting gadgets in `gadgets`.
///
/// Static programs carry every ID, and gadget IDs count gadgets in program
/// order, which decode requests rely on.
fn instruction_id(instruction: &bin::Instruction, gadgets: &mut u64) -> Result<u64, Status> {
    use bin::instruction::Create;
    let id = match instruction
        .create
        .as_ref()
        .ok_or_else(|| Status::invalid_argument("empty program instruction"))?
    {
        Create::Gadget(gadget) => {
            *gadgets += 1;
            if gadget.gid != *gadgets {
                return Err(Status::invalid_argument(format!(
                    "static programs number gadgets in program order, but gadget {} is at position {gadgets}",
                    gadget.gid
                )));
            }
            gadget.gid
        }
        Create::CheckModel(model) => model.cid,
        Create::ErrorModel(model) => model.eid,
    };
    if id == 0 {
        return Err(Status::invalid_argument("static program instructions must carry their IDs"));
    }
    Ok(id)
}

/// The program of a shot, executed only as far as its client asks: through a
/// gadget boundary, or through the gadgets the received measurements complete.
#[cfg_attr(not(feature = "cli"), allow(dead_code))]
struct Feed {
    batches: Batches,
    /// Instructions read but not yet executed.
    read: VecDeque<bin::Instruction>,
    /// Whether `read` holds the rest of the program.
    exhausted: bool,
    /// Gadgets read so far, numbering them.
    numbered: u64,
    /// Executed gadgets.
    gadgets: usize,
    /// Measurement counts of the executed gadgets not yet decoded, in program order.
    measurements: VecDeque<u32>,
    /// Measurements of every executed gadget.
    total_measurements: usize,
    /// Executed measurement-free gadgets not yet seen by the decoding path.
    free: Vec<usize>,
}

#[cfg_attr(not(feature = "cli"), allow(dead_code))]
impl Feed {
    fn open(source: ProgramSource) -> Self {
        Self {
            batches: Batches::open(source),
            read: VecDeque::new(),
            exhausted: false,
            numbered: 0,
            gadgets: 0,
            measurements: VecDeque::new(),
            total_measurements: 0,
            free: Vec::new(),
        }
    }

    /// Whether the whole program was executed.
    fn ended(&self) -> bool {
        self.exhausted && self.read.is_empty()
    }

    /// The next instruction to execute, reading more of the program if needed.
    async fn peek(&mut self) -> Result<Option<&bin::Instruction>, Status> {
        while self.read.is_empty() && !self.exhausted {
            let (instructions, last) = self.batches.next().await?;
            self.read.extend(instructions);
            self.exhausted = last;
        }
        Ok(self.read.front())
    }

    /// Execute gadgets, each with the models following it, while `take`
    /// accepts the next gadget's measurement count.
    async fn execute_while(
        &mut self,
        coordinator: &CoordinatorClient,
        measurements: &HashMap<u64, u32>,
        mut take: impl FnMut(u32) -> bool,
    ) -> Result<(), Status> {
        let mut instructions = Vec::new();
        let mut ids = Vec::new();
        let mut counts = Vec::new();
        while let Some(instruction) = self.peek().await? {
            if let Some(bin::instruction::Create::Gadget(gadget)) = &instruction.create {
                let count = *measurements
                    .get(&gadget.gtype)
                    .ok_or_else(|| Status::invalid_argument(format!("unknown gadget type {}", gadget.gtype)))?;
                if !take(count) {
                    break;
                }
                counts.push(count);
            }
            let instruction = self.read.pop_front().unwrap();
            ids.push(instruction_id(&instruction, &mut self.numbered)?);
            instructions.push(instruction);
            if instructions.len() == EXECUTE_BATCH_SIZE {
                self.execute(coordinator, &mut instructions, &mut ids, &mut counts).await?;
            }
        }
        self.execute(coordinator, &mut instructions, &mut ids, &mut counts).await
    }

    async fn execute(
        &mut self,
        coordinator: &CoordinatorClient,
        instructions: &mut Vec<bin::Instruction>,
        ids: &mut Vec<u64>,
        counts: &mut Vec<u32>,
    ) -> Result<(), Status> {
        if instructions.is_empty() {
            return Ok(());
        }
        let accepted = coordinator.execute_batch(std::mem::take(instructions)).await?;
        if accepted != *ids {
            return Err(Status::failed_precondition(
                "the coordinator changed the program's IDs; static programs keep the IDs of their instructions",
            ));
        }
        ids.clear();
        for count in counts.drain(..) {
            if count == 0 {
                self.free.push(self.gadgets);
            }
            self.gadgets += 1;
            self.total_measurements += count as usize;
            self.measurements.push_back(count);
        }
        Ok(())
    }
}

impl StaticController {
    /// Load the configured library.
    ///
    /// # Panics
    /// Panics on an invalid configuration, including a zero
    /// `decode_task_batch_size`, or a library that cannot be read.
    pub fn new(config: serde_json::Value) -> Self {
        let _span = Span::root("static_library_load", SpanContext::random());
        let config: StaticControllerConfig = serde_json::from_value(config).unwrap();
        assert!(config.decode_task_batch_size > 0, "decode_task_batch_size must be positive");
        let path = PathBuf::from(&config.filepath);
        let library = if config.stream_program {
            let stream = crate::misc::program_stream::ProgramStream::open(&path).unwrap();
            bin::Library {
                gadget_types: stream.gadget_types,
                port_types: stream.port_types,
                check_model_types: stream.check_types,
                error_model_types: stream.error_types,
                ..Default::default()
            }
        } else {
            let mut data = Vec::new();
            std::io::Read::read_to_end(&mut crate::misc::program_stream::open_library_file(&path).unwrap(), &mut data)
                .unwrap();
            prost::Message::decode(data.as_slice()).unwrap()
        };
        let measurements = library
            .gadget_types
            .iter()
            .map(|kind| (kind.gtype, u32::try_from(kind.measurements.len()).unwrap()))
            .collect();
        Self {
            config,
            library: Arc::new(library),
            measurements: Arc::new(measurements),
            coordinator: RwLock::new(None),
            state: Arc::new(Mutex::new(Shot::new(Feed::open(ProgramSource::Memory(Arc::new(
                bin::Library::default(),
            )))))),
        }
    }

    #[cfg(feature = "cli")]
    pub fn add_service(self: &Arc<Self>, router: Router) -> Router {
        let service =
            static_controller_server::StaticControllerServer::from_arc(self.clone()).max_decoding_message_size(usize::MAX);
        router.add_service(service)
    }

    /// Load the library's types into the coordinator and start the first shot.
    ///
    /// # Panics
    /// Panics if the coordinator rejects the library or the program.
    pub async fn start(self: &Arc<Self>, client: CoordinatorClient) {
        let mut coordinator = self.coordinator.write().await;
        let library = &self.library;
        client
            .load_library(bin::Library {
                description: library.description.clone(),
                gadget_types: library.gadget_types.clone(),
                port_types: library.port_types.clone(),
                check_model_types: library.check_model_types.clone(),
                error_model_types: library.error_model_types.clone(),
                ..Default::default()
            })
            .await
            .unwrap();
        self.start_shot(&client).await.unwrap();
        coordinator.replace(client);
    }

    #[cfg(feature = "cli")]
    async fn wait_until_library_loaded(&self) -> CoordinatorClient {
        // tokio::sync::RwLock is a fair lock, so looping is fine
        while self.coordinator.read().await.is_none() {
            tokio::task::yield_now().await;
        }
        self.coordinator.read().await.clone().unwrap()
    }

    /// Reset the coordinator and start the shot's program from its beginning;
    /// nothing is executed before the client asks.
    async fn start_shot(&self, coordinator: &CoordinatorClient) -> Result<(), Status> {
        let _span = Span::root("static_program_load", SpanContext::random());
        let mut shot = self.state.lock().await;
        shot.pending_decodes.shutdown().await;
        // since a static program should never change, we reset the coordinator to a minimum extent
        coordinator
            .reset(ResetRequest {
                reset_library: self.config.reset_library,
                reset_decoder_service: self.config.reset_decoder_service,
                ..Default::default()
            })
            .await?;
        let source = if self.config.stream_program {
            ProgramSource::File(PathBuf::from(&self.config.filepath))
        } else {
            ProgramSource::Memory(Arc::clone(&self.library))
        };
        *shot = Shot::new(Feed::open(source));
        Ok(())
    }

    /// Execute the program through its first `gadgets` gadgets, each with the
    /// models following it, unless already executed.
    ///
    /// Timed clients call this ahead of the gadgets' measurements; decoding
    /// executes the gadgets it needs otherwise.
    ///
    /// # Errors
    /// Fails if the coordinator rejects the program.
    #[cfg(feature = "cli")]
    pub async fn execute_through(&self, gadgets: usize) -> Result<(), Status> {
        let coordinator = self.wait_until_library_loaded().await;
        let mut shot = self.state.lock().await;
        let executed = shot.feed.gadgets;
        let mut index = executed;
        shot.feed
            .execute_while(&coordinator, &self.measurements, |_| {
                index += 1;
                index <= gadgets
            })
            .await
    }
}

#[cfg(feature = "cli")]
#[tonic::async_trait]
impl static_controller_server::StaticController for StaticController {
    async fn decode(
        &self,
        request: Request<coordinator::Outcomes>,
    ) -> std::result::Result<Response<coordinator::Readouts>, Status> {
        let batch = self.decode_gadgets(request).await?.into_inner();
        Ok(Response::new(coordinator::Readouts::gather(&batch.readouts)?))
    }

    async fn decode_gadgets(
        &self,
        request: Request<coordinator::Outcomes>,
    ) -> std::result::Result<Response<BatchReadouts>, Status> {
        self.decode_gadgets_through(request, None).await
    }

    async fn reset(&self, _request: Request<()>) -> std::result::Result<Response<()>, Status> {
        let coordinator = self.wait_until_library_loaded().await;
        self.start_shot(&coordinator).await?;
        Ok(Response::new(()))
    }
}

/// Collect a group's readouts.
#[cfg(feature = "cli")]
async fn collect_readouts(
    readouts: impl futures_util::Stream<Item = Result<coordinator::Readouts, Status>>,
) -> Result<Vec<coordinator::Readouts>, Status> {
    use futures_util::TryStreamExt as _;
    readouts.try_collect().await
}

#[cfg(feature = "cli")]
impl Shot {
    /// Keep a gadget's readouts for the shot's last batch.
    fn deliver(&mut self, readouts: Result<coordinator::Readouts, Status>) -> Result<(), Status> {
        let readouts = readouts?;
        let index = usize::try_from(readouts.gid)
            .ok()
            .and_then(|gid| gid.checked_sub(1))
            .ok_or_else(|| Status::internal("the coordinator returned readouts of gadget 0"))?;
        if self.readouts.len() <= index {
            self.readouts.resize(index + 1, None);
        }
        self.readouts[index] = Some(readouts);
        Ok(())
    }

    fn collect(
        &mut self,
        joined: Result<Result<Vec<coordinator::Readouts>, Status>, tokio::task::JoinError>,
    ) -> Result<(), Status> {
        for readouts in joined.map_err(|error| Status::internal(format!("join error: {error}")))?? {
            self.deliver(Ok(readouts))?;
        }
        Ok(())
    }

    /// Split the received measurements into the decode requests of every
    /// executed gadget they complete, up to `limit` gadgets, after each
    /// executed measurement-free gadget. Each request is sliced as it is
    /// taken, so the first go out before the last are sliced.
    fn ready_gadgets(&mut self, limit: Option<usize>) -> ReadyGadgets {
        let mut ready = Vec::new();
        let mut offset = 0;
        let available = usize::try_from(self.outcomes.size).unwrap();
        for index in std::mem::take(&mut self.feed.free) {
            if index >= self.next_index {
                ready.push((index, 0, 0));
            }
            self.released = self.released.max(index + 1);
        }
        while self.next_index < limit.unwrap_or(usize::MAX) {
            let Some(&count) = self.feed.measurements.front() else {
                break;
            };
            let count = count as usize;
            if count > available - offset {
                break;
            }
            self.feed.measurements.pop_front();
            if count > 0 || self.next_index >= self.released {
                ready.push((self.next_index, offset, count));
            }
            offset += count;
            self.next_index += 1;
        }
        self.decoded_measurements += offset;
        // Keep the measurements after the last complete gadget for the next batch.
        let split = |bits: &mut BitVector| {
            let rest = window(bits, offset, available - offset);
            std::mem::replace(bits, rest)
        };
        ReadyGadgets {
            ready: ready.into_iter(),
            outcomes: split(&mut self.outcomes),
            loss_mask: self.loss_mask.as_mut().map(split),
            seed: self.decoder_seed.flatten(),
        }
    }
}

/// `length` bits of `source` from bit `start` on.
#[cfg(feature = "cli")]
fn window(source: &BitVector, start: usize, length: usize) -> BitVector {
    if length == 0 {
        BitVector::default()
    } else {
        bit_vector::slice(source, start, length)
    }
}

/// The decode requests of gadgets whose measurements were received, each
/// `(index, start, length)` in the measurements received.
#[cfg(feature = "cli")]
struct ReadyGadgets {
    ready: std::vec::IntoIter<(usize, usize, usize)>,
    outcomes: BitVector,
    loss_mask: Option<BitVector>,
    seed: Option<u64>,
}

#[cfg(feature = "cli")]
impl Iterator for ReadyGadgets {
    type Item = coordinator::Outcomes;

    fn next(&mut self) -> Option<Self::Item> {
        let (index, start, length) = self.ready.next()?;
        Some(coordinator::Outcomes {
            gid: u64::try_from(index + 1).unwrap(),
            outcomes: Some(window(&self.outcomes, start, length)),
            modifiers: vec![],
            loss_mask: self.loss_mask.as_ref().map(|mask| window(mask, start, length)),
            decoder_seed: self.seed,
        })
    }
}

#[cfg(feature = "cli")]
impl StaticController {
    /// Receive the current shot's `DecodeBatch` responses instead of
    /// collecting their readouts for the shot's last batch; the receiver ends
    /// once every gadget was decoded.
    ///
    /// A subscriber polling the streams itself receives each readout as the
    /// coordinator sends it, without a task in between.
    ///
    /// # Errors
    /// Fails after the shot's first batch, or if the shot already has a subscriber.
    pub async fn subscribe_readouts(&self) -> Result<std::sync::mpsc::Receiver<coordinator::ReadoutStream>, Status> {
        let mut shot = self.state.lock().await;
        if shot.subscriber.is_some() || shot.decoder_seed.is_some() {
            return Err(Status::failed_precondition(
                "subscribe once per shot, after reset and before its first batch",
            ));
        }
        let (sender, receiver) = std::sync::mpsc::channel();
        shot.subscriber = Some(sender);
        Ok(receiver)
    }

    /// Decode `requests`, collecting their readouts in background tasks.
    ///
    /// Requests start one at a time without a waiter-task handoff until one is
    /// pending; the rest are grouped into background tasks so bulk overflow
    /// does not serialize ingress.
    async fn dispatch(
        &self,
        coordinator: &CoordinatorClient,
        shot: &mut Shot,
        requests: ReadyGadgets,
    ) -> Result<(), Status> {
        use futures_util::StreamExt as _;
        let batch_size = self.config.decode_task_batch_size;
        let mut eager = true;
        let mut group: Vec<coordinator::ReadoutStream> = Vec::new();
        let mut grouped = Vec::new();
        let mut group_gid = None;
        let spawn = |shot: &mut Shot, group: &mut Vec<coordinator::ReadoutStream>, gid: u64| {
            let readouts = futures_util::stream::select_all(std::mem::take(group));
            let collecting = Box::pin(collect_readouts(readouts));
            shot.pending_decodes
                .spawn(crate::misc::poll_trace::TracedPolls::new(collecting, gid));
        };
        for request in requests {
            if eager {
                let gid = request.gid;
                let mut readouts = coordinator.decode_batch(vec![request]).await;
                match futures_util::future::poll_immediate(readouts.next()).await {
                    Some(Some(result)) => {
                        shot.deliver(result)?;
                        continue;
                    }
                    Some(None) => return Err(Status::internal("the coordinator returned no readouts")),
                    None => {
                        eager = false;
                        group_gid = Some(gid);
                        group.push(readouts);
                    }
                }
            } else {
                group_gid.get_or_insert(request.gid);
                grouped.push(request);
            }
            if group.len() + grouped.len() == batch_size {
                group.push(coordinator.decode_batch(std::mem::take(&mut grouped)).await);
                spawn(shot, &mut group, group_gid.take().unwrap_or_default());
            }
        }
        if !grouped.is_empty() {
            group.push(coordinator.decode_batch(grouped).await);
        }
        if !group.is_empty() {
            spawn(shot, &mut group, group_gid.take().unwrap_or_default());
        }
        Ok(())
    }

    /// Deliver a batch through an explicit cumulative gadget boundary.
    ///
    /// Timed local callers use this boundary to decode the gadgets completed
    /// by their own deadlines. `None` decodes every gadget the measurements
    /// complete. Each gadget is decoded once the coordinator accepted it.
    #[allow(
        clippy::too_many_lines,
        reason = "One batch validates its input, then splits and dispatches it under the shot lock."
    )]
    pub async fn decode_gadgets_through(
        &self,
        request: Request<coordinator::Outcomes>,
        completed_gadgets: Option<usize>,
    ) -> Result<Response<BatchReadouts>, Status> {
        let mut phases = crate::decoder::worker_trace::WorkerTrace::root(
            "static_batch",
            crate::misc::fastrace::system_diagnostics_enabled(),
        );
        phases.property("completed_gadgets", || format!("{completed_gadgets:?}"));
        let request = request.into_inner();
        let coordinator = self.wait_until_library_loaded().await;
        phases.event("controller_ready");
        let outcomes = request
            .outcomes
            .ok_or_else(|| Status::invalid_argument("Outcomes.outcomes is required"))?;
        crate::misc::validation::validate_outcomes(&outcomes, request.loss_mask.as_ref(), outcomes.size)
            .map_err(Status::invalid_argument)?;
        let loss_bits = request.loss_mask;
        phases.event("input_validated");

        let mut shot = self.state.lock().await;
        phases.event("state_acquired");
        phases.resources("batch_start");
        phases.property("first_gadget", || shot.next_index.to_string());
        phases.property("pending_before", || shot.pending_decodes.len().to_string());
        let received = shot.decoded_measurements + usize::try_from(shot.outcomes.size + outcomes.size).unwrap();
        if let Some(limit) = completed_gadgets {
            let mut index = shot.feed.gadgets;
            shot.feed
                .execute_while(&coordinator, &self.measurements, |_| {
                    index += 1;
                    index <= limit
                })
                .await?;
        } else {
            let mut total = shot.feed.total_measurements;
            shot.feed
                .execute_while(&coordinator, &self.measurements, |count| {
                    total += count as usize;
                    total <= received
                })
                .await?;
        }
        phases.event("program_executed");
        if shot.feed.ended() && received > shot.feed.total_measurements {
            return Err(Status::invalid_argument("too many outcomes"));
        }
        if let Some(limit) = completed_gadgets {
            if limit < shot.next_index || limit > shot.feed.gadgets {
                return Err(Status::invalid_argument("invalid cumulative gadget boundary"));
            }
            let through = shot.decoded_measurements
                + shot
                    .feed
                    .measurements
                    .range(..limit - shot.next_index)
                    .map(|&count| count as usize)
                    .sum::<usize>();
            if through != received {
                return Err(Status::invalid_argument(
                    "outcomes do not match the cumulative gadget boundary",
                ));
            }
        }
        let first_call = shot.decoder_seed.is_none();
        let mut seed = shot.decoder_seed;
        coordinator::accept_decoder_seed(&mut seed, request.decoder_seed)?;
        // The Some/None choice for `loss_mask` is locked in by the first
        // decode call of each shot.  Later calls must match that choice.
        match (first_call, shot.loss_mask.is_some(), loss_bits.is_some()) {
            (true, ..) | (false, true, true) | (false, false, false) => {}
            (false, true, false) => {
                return Err(Status::invalid_argument(
                    "loss_mask was supplied earlier in this shot; subsequent decode \
                     calls of the same shot must also supply it",
                ));
            }
            (false, false, true) => {
                return Err(Status::invalid_argument(
                    "loss_mask was not supplied in the first decode call of this shot; \
                     subsequent calls must not supply it either",
                ));
            }
        }
        shot.decoder_seed = seed;
        let carried = shot.outcomes.size != 0;
        if carried {
            bit_vector::append(&mut shot.outcomes, &outcomes);
        } else {
            shot.outcomes = outcomes;
        }
        if let Some(bits) = loss_bits {
            if carried {
                let mask = shot
                    .loss_mask
                    .as_mut()
                    .ok_or_else(|| Status::internal("carried outcomes lack their loss flags"))?;
                bit_vector::append(mask, &bits);
            } else {
                shot.loss_mask = Some(bits);
            }
        }
        phases.event("outcomes_buffered");

        let requests = shot.ready_gadgets(completed_gadgets);
        if let Some(subscriber) = &shot.subscriber {
            let mut requests = requests.peekable();
            while requests.peek().is_some() {
                let group = requests.by_ref().take(self.config.decode_task_batch_size).collect();
                subscriber
                    .send(coordinator.decode_batch(group).await)
                    .map_err(|_| Status::cancelled("the readout subscriber stopped before the shot ended"))?;
            }
        } else {
            self.dispatch(&coordinator, &mut shot, requests).await?;
        }
        let is_complete = shot.feed.ended() && shot.next_index == shot.feed.gadgets;
        phases.event("dispatched");

        // Drain already-completed tasks so the final call has less to join
        while let Some(joined) = shot.pending_decodes.try_join_next() {
            shot.collect(joined)?;
        }
        phases.event("drained");
        phases.resources("batch_end");
        phases.property("pending_after", || shot.pending_decodes.len().to_string());

        if !is_complete {
            // Partial measurement batch: return empty readouts (tasks are running in background)
            return Ok(Response::new(BatchReadouts::default()));
        }
        while let Some(joined) = shot.pending_decodes.join_next().await {
            shot.collect(joined)?;
        }
        if shot.subscriber.take().is_some() {
            return Ok(Response::new(BatchReadouts::default()));
        }
        let readouts = std::mem::take(&mut shot.readouts);
        if readouts.len() != shot.next_index {
            return Err(Status::internal("missing readouts"));
        }
        let readouts = readouts
            .into_iter()
            .map(|readouts| readouts.ok_or_else(|| Status::internal("missing readouts")))
            .collect::<Result<_, _>>()?;
        Ok(Response::new(BatchReadouts { readouts }))
    }
}

#[cfg(all(test, feature = "cli"))]
#[path = "../../tests/unit/static_controller_test.rs"]
mod tests;
