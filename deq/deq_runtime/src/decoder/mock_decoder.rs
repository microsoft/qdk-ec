//! Mock decoders for testing
//!
//! [`MockDecoder`] stands in for a whole decoding service: it records every
//! protocol request so tests can inspect what coordinators send. The `mock`
//! decoder type is instead a backend, [`MockDecoderInstance`], that returns
//! empty corrections after a configurable delay on any executor.

use crate::decoder::backend::{DecodeError, DecodeRequest, DecoderInstance, ExecutorConfig};
use crate::decoder::blackbox_decoder::{self, ParityFactor, black_box_decoder_server};
use crate::decoder::decoder_features::DecoderFeatures;
use crate::util::BitVector;
use hashbrown::HashMap;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
#[cfg(feature = "cli")]
use structdoc::StructDoc;
use tokio::sync::{Notify, RwLock};
#[cfg(feature = "cli")]
use tonic::transport::server::Router;
use tonic::{Request, Response, Status};

/// Configuration of the `mock` decoder type.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "cli", derive(StructDoc))]
#[serde(deny_unknown_fields)]
pub struct MockDecoderConfig {
    /// Simulated decode latency in milliseconds, spent on the solving worker.
    #[serde(default)]
    pub decode_delay_ms: u64,
    /// Where its solvers run.
    #[serde(flatten)]
    pub executor: ExecutorConfig,
}

const MOCK_FEATURES: DecoderFeatures = DecoderFeatures::REWEIGHTS
    .union(DecoderFeatures::LOSS)
    .union(DecoderFeatures::SEED);

/// A mock decoder that records all operations for testing.
pub struct MockDecoder {
    pub state: RwLock<MockDecoderState>,
    /// Optional delay to simulate decoder latency (applied per decode call).
    pub decode_delay: std::sync::Mutex<Option<std::time::Duration>>,
    decode_blocker: std::sync::Mutex<Option<Arc<MockDecoderDecodeBlocker>>>,
    features: DecoderFeatures,
}

pub struct MockDecoderDecodeBlocker {
    started: Notify,
    release: Notify,
}

impl MockDecoderDecodeBlocker {
    pub async fn wait_until_started(&self) {
        self.started.notified().await;
    }

    pub fn release(&self) {
        self.release.notify_one();
    }
}

#[derive(Default)]
pub struct MockDecoderState {
    /// All decode calls with hypergraph and syndrome
    pub decode_calls: Vec<DecodeProblem>,
    /// All loaded hypergraphs by hid
    pub loaded_hypergraphs: HashMap<u64, blackbox_decoder::DecodingHypergraph>,
    /// All decode_loaded calls
    pub decode_loaded_calls: Vec<LoadedDecodeProblem>,
    /// Next hid to assign
    pub next_hid: u64,
    /// Number of reset calls
    pub reset_count: usize,
    pub load_error: Option<Status>,
    pub decode_error: Option<Status>,
    /// Custom response provider: if set, returns this subgraph for decode/decode_loaded
    /// Key is the syndrome data, value is the subgraph to return
    pub custom_responses: HashMap<Vec<u8>, Result<ParityFactor, Status>>,
}

/// Captured decode problem
#[derive(Clone, Debug)]
pub struct DecodeProblem {
    pub hypergraph: blackbox_decoder::DecodingHypergraph,
    pub syndrome: BitVector,
    pub loss: Option<blackbox_decoder::LossInfo>,
    pub decoder_seed: Option<u64>,
}

/// Captured loaded decode problem
#[derive(Clone, Debug)]
pub struct LoadedDecodeProblem {
    pub hid: u64,
    pub syndrome: BitVector,
    pub reweights: Vec<blackbox_decoder::EdgeReweight>,
    pub loss: Option<blackbox_decoder::LossInfo>,
    pub decoder_seed: Option<u64>,
}

impl MockDecoder {
    pub(crate) async fn unload_hypergraphs(&self, hids: &[u64]) {
        let mut state = self.state.write().await;
        for hid in hids {
            state.loaded_hypergraphs.remove(hid);
        }
    }

    pub fn new() -> Self {
        Self::with_features(MOCK_FEATURES)
    }

    pub fn with_features(features: DecoderFeatures) -> Self {
        Self {
            state: RwLock::new(MockDecoderState {
                next_hid: 1,
                ..Default::default()
            }),
            decode_delay: std::sync::Mutex::new(None),
            decode_blocker: std::sync::Mutex::new(None),
            features,
        }
    }

    pub fn supported_features(&self) -> DecoderFeatures {
        self.features
    }

    #[cfg(feature = "cli")]
    pub fn add_service(self: &Arc<Self>, router: Router) -> Router {
        let service =
            black_box_decoder_server::BlackBoxDecoderServer::from_arc(self.clone()).max_decoding_message_size(usize::MAX);
        router.add_service(service)
    }

    /// Clear all recorded state
    pub async fn clear(&self) {
        let mut state = self.state.write().await;
        state.decode_calls.clear();
        state.loaded_hypergraphs.clear();
        state.decode_loaded_calls.clear();
        state.next_hid = 1;
        state.reset_count = 0;
        state.load_error = None;
        state.decode_error = None;
        state.custom_responses.clear();
    }

    /// Set a custom response for a specific syndrome
    pub async fn set_response(&self, syndrome_data: Vec<u8>, subgraph: Vec<u64>) {
        self.set_result(syndrome_data, Ok(subgraph.into())).await;
    }

    /// Answer this syndrome with a correction that may say that the decoder gave up, or with an error.
    pub async fn set_result(&self, syndrome_data: Vec<u8>, result: Result<ParityFactor, Status>) {
        let mut state = self.state.write().await;
        state.custom_responses.insert(syndrome_data, result);
    }

    /// Set the decode delay for simulating decoder latency.
    pub fn set_decode_delay(&self, delay: std::time::Duration) {
        *self.decode_delay.lock().unwrap() = Some(delay);
    }

    /// Block the next decode call until the returned notifier receives a permit.
    pub fn block_next_decode(&self) -> Arc<MockDecoderDecodeBlocker> {
        let blocker = Arc::new(MockDecoderDecodeBlocker {
            started: Notify::new(),
            release: Notify::new(),
        });
        *self.decode_blocker.lock().unwrap() = Some(Arc::clone(&blocker));
        blocker
    }

    /// Get the subgraph response for a syndrome, or empty if not set
    fn get_response(state: &MockDecoderState, syndrome: &BitVector) -> Result<ParityFactor, Status> {
        let response = state.custom_responses.get(&syndrome.data).cloned();
        response.unwrap_or_else(|| Ok(ParityFactor::default()))
    }

    /// Apply decode delay if configured.
    async fn apply_delay(&self) {
        let blocker = self.decode_blocker.lock().unwrap().take();
        if let Some(blocker) = blocker {
            blocker.started.notify_one();
            blocker.release.notified().await;
        }
        let delay = *self.decode_delay.lock().unwrap();
        if let Some(delay) = delay {
            tokio::time::sleep(delay).await;
        }
    }
}

impl Default for MockDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for MockDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MockDecoder").finish()
    }
}

#[tonic::async_trait]
impl black_box_decoder_server::BlackBoxDecoder for MockDecoder {
    async fn get_capabilities(
        &self,
        _request: Request<()>,
    ) -> Result<Response<blackbox_decoder::DecoderCapabilities>, Status> {
        Ok(Response::new(self.features.to_proto()))
    }

    async fn decode(
        &self,
        request: Request<blackbox_decoder::DecodingProblem>,
    ) -> Result<Response<blackbox_decoder::ParityFactor>, Status> {
        let problem = request.into_inner();
        DecoderFeatures::required(problem.decoder_seed.is_some(), false, problem.loss.is_some())
            .require_supported_by(self.features)
            .map_err(|unsupported| Status::failed_precondition(format!("unsupported decoder features: {unsupported}")))?;
        let hypergraph = problem
            .hypergraph
            .ok_or_else(|| Status::invalid_argument("missing hypergraph"))?;
        let syndrome = problem.syndrome.ok_or_else(|| Status::invalid_argument("missing syndrome"))?;

        let mut state = self.state.write().await;
        state.decode_calls.push(DecodeProblem {
            hypergraph: hypergraph.clone(),
            syndrome: syndrome.clone(),
            loss: problem.loss,
            decoder_seed: problem.decoder_seed,
        });

        let response = Self::get_response(&state, &syndrome);
        let error = state.decode_error.clone();
        drop(state);
        self.apply_delay().await;
        if let Some(error) = error {
            return Err(error);
        }
        response.map(Response::new)
    }

    async fn load_hypergraph(
        &self,
        request: Request<blackbox_decoder::DecodingHypergraph>,
    ) -> Result<Response<blackbox_decoder::LoadHypergraphResponse>, Status> {
        let hypergraph = request.into_inner();

        let mut state = self.state.write().await;
        if let Some(error) = &state.load_error {
            return Err(error.clone());
        }
        let hid = state.next_hid;
        state.next_hid += 1;
        state.loaded_hypergraphs.insert(hid, hypergraph);

        Ok(Response::new(blackbox_decoder::LoadHypergraphResponse { hid }))
    }

    async fn decode_loaded(
        &self,
        request: Request<blackbox_decoder::LoadedDecodingProblem>,
    ) -> Result<Response<blackbox_decoder::ParityFactor>, Status> {
        let problem = request.into_inner();
        DecoderFeatures::required(
            problem.decoder_seed.is_some(),
            !problem.reweights.is_empty(),
            problem.loss.is_some(),
        )
        .require_supported_by(self.features)
        .map_err(|unsupported| Status::failed_precondition(format!("unsupported decoder features: {unsupported}")))?;
        let syndrome = problem.syndrome.ok_or_else(|| Status::invalid_argument("missing syndrome"))?;

        let mut state = self.state.write().await;
        if !state.loaded_hypergraphs.contains_key(&problem.hid) {
            return Err(Status::not_found(format!("hid={}", problem.hid)));
        }

        state.decode_loaded_calls.push(LoadedDecodeProblem {
            hid: problem.hid,
            syndrome: syndrome.clone(),
            reweights: problem.reweights,
            loss: problem.loss,
            decoder_seed: problem.decoder_seed,
        });

        let response = Self::get_response(&state, &syndrome);
        let error = state.decode_error.clone();
        drop(state);
        self.apply_delay().await;
        if let Some(error) = error {
            return Err(error);
        }
        response.map(Response::new)
    }

    async fn reset(&self, request: Request<blackbox_decoder::ResetRequest>) -> Result<Response<()>, Status> {
        let flags = request.into_inner();
        let mut state = self.state.write().await;
        state.reset_count += 1;
        if flags.reset_hypergraphs {
            state.loaded_hypergraphs.clear();
            state.next_hid = 1;
        }
        Ok(().into())
    }
}

/// The `mock` decoder type's solver: it occupies its worker for
/// `decode_delay_ms` and returns an empty correction, recording nothing.
pub struct MockDecoderInstance {
    delay: std::time::Duration,
}

impl DecoderInstance for MockDecoderInstance {
    fn supported_features(_config: &serde_json::Value) -> DecoderFeatures {
        MOCK_FEATURES
    }

    fn can_skip_zero_syndrome(_config: &serde_json::Value) -> bool {
        false
    }

    fn validate_hypergraph(
        _hypergraph: &blackbox_decoder::DecodingHypergraph,
        config: &serde_json::Value,
    ) -> Result<(), String> {
        serde_json::from_value::<MockDecoderConfig>(config.clone())
            .map(drop)
            .map_err(|error| error.to_string())
    }

    fn new(_hypergraph: &blackbox_decoder::DecodingHypergraph, config: &serde_json::Value) -> Self {
        let config: MockDecoderConfig = serde_json::from_value(config.clone()).unwrap();
        Self {
            delay: std::time::Duration::from_millis(config.decode_delay_ms),
        }
    }

    fn decode(&mut self, _request: DecodeRequest<'_>) -> Result<ParityFactor, DecodeError> {
        std::thread::sleep(self.delay);
        Ok(ParityFactor::default())
    }

    fn reset(&mut self) {}
}
