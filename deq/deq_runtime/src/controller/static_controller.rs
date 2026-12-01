//! The controller of a static program: it executes the program in every shot
//! and splits each batch of measurements into its gadgets' decode requests.
//!
//! The program streams to the coordinator through `ExecuteBatch` ahead of the
//! measurements, as far as the coordinator accepts it; each gadget is decoded
//! only after its instructions were accepted. Measurements are decoded through
//! `DecodeBatch`, and the readouts of a shot are returned with its last batch
//! or, for a local subscriber, handed over as `DecodeBatch` responses.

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
    /// memory, for programs too large for it. Instructions are then executed in
    /// file order, so each gadget's check and error models must follow it as
    /// closely as the coordinator requires, as `generate_large_jit.py --static`
    /// writes them; a library held in memory is reordered that way.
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
    measurements: Arc<HashMap<u64, u32>>,
    coordinator: RwLock<Option<CoordinatorClient>>,
    #[cfg_attr(not(feature = "cli"), allow(dead_code))]
    state: Arc<Mutex<Shot>>,
}

/// The program instructions the coordinator has accepted in this shot.
#[derive(Default)]
struct Executed {
    state: std::sync::Mutex<ExecutedState>,
    progress: tokio::sync::Notify,
}

#[derive(Default)]
#[cfg_attr(not(feature = "cli"), allow(dead_code))]
struct ExecutedState {
    /// Measurement counts of the accepted gadgets not yet decoded, in program order.
    measurements: VecDeque<u32>,
    gadgets: usize,
    total_measurements: usize,
    /// Accepted measurement-free gadgets not yet seen by the decoding path.
    free: Vec<usize>,
    /// `Ok` once the whole program was accepted, or the error that stopped it.
    end: Option<Result<(), Status>>,
}

impl Executed {
    fn accept(&self, counts: &[u32]) {
        let mut state = self.state.lock().unwrap();
        for &count in counts {
            if count == 0 {
                let index = state.gadgets;
                state.free.push(index);
            }
            state.gadgets += 1;
            state.total_measurements += count as usize;
            state.measurements.push_back(count);
        }
        drop(state);
        self.progress.notify_waiters();
    }

    fn end(&self, result: Result<(), Status>) {
        self.state.lock().unwrap().end.get_or_insert(result);
        self.progress.notify_waiters();
    }

    fn error(&self) -> Option<Status> {
        match &self.state.lock().unwrap().end {
            Some(Err(status)) => Some(status.clone()),
            _ => None,
        }
    }

    /// Wait until `ready` holds or the whole program was accepted.
    ///
    /// # Errors
    /// Returns the error that stopped the program first.
    #[cfg_attr(not(feature = "cli"), allow(dead_code))]
    async fn wait(&self, ready: impl Fn(&ExecutedState) -> bool) -> Result<(), Status> {
        loop {
            let notified = self.progress.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            {
                let state = self.state.lock().unwrap();
                if ready(&state) {
                    return Ok(());
                }
                match &state.end {
                    Some(Ok(())) => return Ok(()),
                    Some(Err(status)) => return Err(status.clone()),
                    None => {}
                }
            }
            notified.await;
        }
    }
}

/// The decoding state of one shot.
#[cfg_attr(not(feature = "cli"), allow(dead_code))]
struct Shot {
    executed: Arc<Executed>,
    streamer: Option<tokio::task::JoinHandle<()>>,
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
    fn new(executed: Arc<Executed>, streamer: Option<tokio::task::JoinHandle<()>>) -> Self {
        Self {
            executed,
            streamer,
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
enum Batches {
    Memory { library: Arc<bin::Library>, next: usize },
    File(tokio::sync::mpsc::Receiver<Result<(Vec<bin::Instruction>, bool), String>>),
}

impl Batches {
    fn open(source: ProgramSource) -> Self {
        match source {
            ProgramSource::Memory(library) => Self::Memory { library, next: 0 },
            ProgramSource::File(path) => {
                let (sender, receiver) = tokio::sync::mpsc::channel(4);
                tokio::task::spawn_blocking(move || {
                    let read = || -> Result<(), String> {
                        let mut stream = crate::misc::program_stream::ProgramStream::open(&path)?;
                        loop {
                            let mut batch = Vec::with_capacity(EXECUTE_BATCH_SIZE);
                            let mut last = false;
                            while batch.len() < EXECUTE_BATCH_SIZE {
                                let Some(create) = stream.next_instruction()? else {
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

        }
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
            std::io::Read::read_to_end(&mut crate::jit::sampler::open_jit_file(&path).unwrap(), &mut data).unwrap();
            let mut library: bin::Library = prost::Message::decode(data.as_slice()).unwrap();
            library.program = execution_order(std::mem::take(&mut library.program)).unwrap();
            library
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
            state: Arc::new(Mutex::new(Shot::new(Arc::default(), None))),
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

    /// Reset the coordinator and stream the program into it again.
    ///
    /// Returns once the whole program was accepted or the coordinator holds
    /// back a batch; the rest streams while the shot is decoded.
    async fn start_shot(&self, coordinator: &CoordinatorClient) -> Result<(), Status> {
        let _span = Span::root("static_program_load", SpanContext::random());
        let mut shot = self.state.lock().await;
        if let Some(streamer) = shot.streamer.take() {
            streamer.abort();
            let _ = streamer.await;
        }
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
        let executed = Arc::new(Executed::default());
        let (ready, started) = tokio::sync::oneshot::channel();
        let streamer = tokio::spawn(stream_program(
            coordinator.clone(),
            source,
            Arc::clone(&self.measurements),
            Arc::clone(&executed),
            ready,
        ));
        *shot = Shot::new(Arc::clone(&executed), Some(streamer));
        let _ = started.await;
        executed.error().map_or(Ok(()), Err)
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

        let request = request.into_inner();
        let coordinator = self.wait_until_library_loaded().await;

        let outcomes_bv = request
            .outcomes
            .ok_or_else(|| Status::invalid_argument("Outcomes.outcomes is required"))?;
        crate::misc::validation::validate_outcomes(&outcomes_bv, request.loss_mask.as_ref(), outcomes_bv.size)
            .map_err(Status::invalid_argument)?;
        let outcomes = crate::misc::bit_vector::unpack_bits(&outcomes_bv.data, outcomes_bv.size);
        let loss_bits = request
            .loss_mask
            .as_ref()
            .map(|bv| crate::misc::bit_vector::unpack_bits(&bv.data, bv.size));

        let is_complete;
        {
            // getting the lock to compute the decode requests and spawn tasks
            let mut state = self.state.lock().await;

            if state
                .outcomes
                .len()
                .checked_add(outcomes.len())
                .is_none_or(|size| size > self.info.total_measurements)
            {
                return Err(Status::invalid_argument("too many outcomes"));
            }
            let is_first_call_of_shot = state.decoder_seed.is_none();
            crate::coordinator::accept_decoder_seed(&mut state.decoder_seed, request.decoder_seed)?;

            // The Some/None choice for `loss_mask` is locked in by the first
            // decode call of each shot.  Later calls must match that choice.
            if is_first_call_of_shot {
                state.loss_mask = loss_bits.clone();
            } else {
                match (state.loss_mask.as_mut(), loss_bits.as_ref()) {
                    (Some(acc), Some(new)) => acc.extend_from_slice(new),
                    (None, None) => {}
                    (Some(_), None) => {
                        return Err(Status::invalid_argument(
                            "loss_mask was supplied earlier in this shot; subsequent decode \
                             calls of the same shot must also supply it",
                        ));
                    }
                    (None, Some(_)) => {
                        return Err(Status::invalid_argument(
                            "loss_mask was not supplied in the first decode call of this shot; \
                             subsequent calls must not supply it either",
                        ));
                    }
                }
            }
            state.outcomes.extend_from_slice(&outcomes);

            let mut ready = if is_first_call_of_shot {
                self.info.measurement_free_indices.clone()
            } else {
                vec![]
            };
            while state.next_index < self.info.accumulated_measurements.len() {
                if state.outcomes.len() < self.info.accumulated_measurements[state.next_index] {
                    break; // insufficient outcomes
                }
                let previous = state
                    .next_index
                    .checked_sub(1)
                    .map_or(0, |index| self.info.accumulated_measurements[index]);
                if self.info.accumulated_measurements[state.next_index] > previous {
                    ready.push(state.next_index);
                }
                state.next_index += 1;
            }
            let mut eager = true;
            for dispatch_idx in ready {
                let gid = state.gid_vec[dispatch_idx];
                let start = if dispatch_idx == 0 {
                    0
                } else {
                    self.info.accumulated_measurements[dispatch_idx - 1]
                };
                let end = self.info.accumulated_measurements[dispatch_idx];
                let slice: Vec<bool> = if start == end {
                    vec![]
                } else {
                    state.outcomes[start..end].into()
                };
                let bit_vector = BitVector {
                    size: slice.len() as u64,
                    data: crate::misc::bit_vector::pack_bits(&slice),
                };
                let loss_mask_bv = state.loss_mask.as_ref().map(|m| {
                    let loss_slice: Vec<bool> = if start == end { vec![] } else { m[start..end].into() };
                    BitVector {
                        size: loss_slice.len() as u64,
                        data: crate::misc::bit_vector::pack_bits(&loss_slice),
                    }
                });
                let decoder_seed = state.decoder_seed.flatten();

                let coordinator_clone = coordinator.clone();
                let mut decoding = Box::pin(async move {
                    coordinator_clone
                        .decode(coordinator::Outcomes {
                            gid,
                            outcomes: Some(bit_vector),
                            modifiers: vec![],
                            loss_mask: loss_mask_bv,
                            decoder_seed,
                        })
                        .await
                        .map(|readouts| (dispatch_idx, readouts))
                });
                // Start one pending request without a waiter-task handoff.
                // Bulk overflow stays asynchronous instead of serializing ingress.
                if let Some(result) = if eager {
                    futures_util::future::poll_immediate(&mut decoding).await
                } else {
                    None
                } {
                    let (index, readouts) = result?;
                    state.pending_readouts[index] = Some(readouts);
                } else {
                    eager = false;
                    state.pending_decodes.spawn(decoding);
                }
            }
            is_complete = state.next_index == self.info.accumulated_measurements.len();

            // Drain already-completed tasks so the final call has less to join
            while let Some(res) = state.pending_decodes.try_join_next() {
                let (idx, readouts) = res.map_err(|e| Status::internal(format!("join error: {}", e)))??;
                state.pending_readouts[idx] = Some(readouts);
            }
        }

        if !is_complete {
            // Partial measurement batch: return empty readouts (tasks are running in background)
            return Ok(Response::new(BatchReadouts::default()));
        }

        // All measurements received: wait for remaining pending decode tasks to complete
        {
            let mut state = self.state.lock().await;
            // First, drain all already-completed tasks without blocking
            while let Some(res) = state.pending_decodes.try_join_next() {
                let (idx, readouts) = res.map_err(|e| Status::internal(format!("join error: {}", e)))??;
                state.pending_readouts[idx] = Some(readouts);
            }
            // Then await any still-running tasks (typically just the last spawned one)
            while let Some(res) = state.pending_decodes.join_next().await {
                let (idx, readouts) = res.map_err(|e| Status::internal(format!("join error: {}", e)))??;
                state.pending_readouts[idx] = Some(readouts);
            }
        }

        // Gather all readouts in order
        let state = self.state.lock().await;
        let readouts = state
            .pending_readouts
            .iter()
            .cloned()
            .map(|readouts| readouts.ok_or_else(|| Status::internal("missing readouts")))
            .collect::<Result<_, _>>()?;
        Ok(Response::new(BatchReadouts { readouts }))
    }

    async fn reset(&self, _request: Request<()>) -> std::result::Result<Response<()>, Status> {
        let mut coordinator = self.wait_until_library_loaded().await;
        self.reset_and_instantiate_all(&mut coordinator).await;
        Ok(Response::new(()))
    }
}

#[cfg(all(test, feature = "cli"))]
#[path = "../../tests/unit/static_controller_test.rs"]
mod tests;
