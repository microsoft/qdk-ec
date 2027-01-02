//! A decoding backend served on an executor.

use super::backend::{DecodeError, DecodeRequest, DecoderBackend, DecoderFeatures, decode_error_status};
use super::blackbox_decoder::{self, DecodingHypergraph, ParityFactor, black_box_decoder_server::BlackBoxDecoder};
use super::executor::{DecoderExecutor, GraphRef, InFlight, SolveJob, next_identity};
use crate::misc::{bit_vector, validation};
use crate::util::BitVector;
use hashbrown::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use tokio::sync::{RwLock, watch};
use tonic::{Request, Response, Status};

/// An immutable graph that one decoder validates on first use and prepares lazily.
pub(crate) struct SharedDecodingHypergraph {
    identity: u64,
    hypergraph: Arc<DecodingHypergraph>,
    binding: OnceLock<Result<Binding, Status>>,
}

struct Binding {
    decoder: u64,
    prepared: OnceLock<Result<Arc<dyn super::backend::PreparedSolver>, String>>,
}

impl SharedDecodingHypergraph {
    pub(crate) fn new(hypergraph: DecodingHypergraph) -> Self {
        Self {
            identity: next_identity(),
            hypergraph: Arc::new(hypergraph),
            binding: OnceLock::new(),
        }
    }

    pub(crate) fn graph(&self) -> &DecodingHypergraph {
        &self.hypergraph
    }

    pub(crate) fn identity(&self) -> u64 {
        self.identity
    }

    /// Validate the graph for `decoder` once; a graph serves only that decoder.
    fn bind(&self, decoder: u64, backend: &dyn DecoderBackend) -> Result<(), Status> {
        let binding = self
            .binding
            .get_or_init(|| {
                backend.validate(&self.hypergraph).map_err(Status::invalid_argument)?;
                validation::validate_hypergraph(&self.hypergraph).map_err(Status::invalid_argument)?;
                Ok(Binding {
                    decoder,
                    prepared: OnceLock::new(),
                })
            })
            .as_ref()
            .map_err(Clone::clone)?;
        if binding.decoder != decoder {
            return Err(Status::invalid_argument("shared graph is bound to another decoder"));
        }
        Ok(())
    }

    /// The bound backend's setup, prepared on first use and shared by every solver.
    pub(crate) fn prepared(
        &self,
        backend: &dyn DecoderBackend,
    ) -> Result<Arc<dyn super::backend::PreparedSolver>, DecodeError> {
        let binding = self
            .binding
            .get()
            .and_then(|binding| binding.as_ref().ok())
            .ok_or_else(|| DecodeError::InvalidInput("graph was not validated for this decoder".into()))?;
        binding
            .prepared
            .get_or_init(|| backend.prepare(Arc::clone(&self.hypergraph)))
            .clone()
            .map_err(DecodeError::InvalidInput)
    }
}

impl std::ops::Deref for SharedDecodingHypergraph {
    type Target = DecodingHypergraph;

    fn deref(&self) -> &Self::Target {
        self.graph()
    }
}

/// A [`DecoderBackend`] served on a [`DecoderExecutor`]: it validates requests,
/// registers loaded graphs, and lets the executor run their solvers.
pub struct Decoder {
    identity: u64,
    backend: Arc<dyn DecoderBackend>,
    features: DecoderFeatures,
    executor: Arc<DecoderExecutor>,
    pub(crate) loaded: RwLock<HashMap<u64, GraphRef>>,
    next_handle: AtomicU64,
    in_flight: watch::Sender<usize>,
    built: Arc<AtomicU64>,
    /// Requests hold it shared; reset holds it exclusively.
    lifecycle: RwLock<()>,
}

impl Drop for Decoder {
    fn drop(&mut self) {
        for graph in self.loaded.get_mut().values() {
            graph.retired.store(true, Ordering::Release);
        }
        self.executor.release(self.identity, None);
    }
}

/// Retire an unpublished load if its caller leaves after the solver was cached.
struct PendingLoad<'a> {
    decoder: &'a Decoder,
    graph: Option<GraphRef>,
}

impl Drop for PendingLoad<'_> {
    fn drop(&mut self) {
        if let Some(graph) = &self.graph {
            graph.retired.store(true, Ordering::Release);
            self.decoder
                .executor
                .release(self.decoder.identity, Some(&HashSet::from([graph.source.identity()])));
        }
    }
}

impl Decoder {
    #[must_use]
    pub fn new(backend: Arc<dyn DecoderBackend>, executor: Arc<DecoderExecutor>) -> Self {
        Self {
            identity: next_identity(),
            features: backend.features(),
            built: Arc::default(),
            backend,
            executor,
            loaded: RwLock::new(HashMap::new()),
            next_handle: AtomicU64::new(1),
            in_flight: watch::channel(0).0,
            lifecycle: RwLock::new(()),
        }
    }

    /// A [`super::DecoderInstance`] backend on the executor its configuration selects.
    ///
    /// # Panics
    /// Panics on an invalid executor configuration.
    #[must_use]
    pub fn with_instance<T: super::DecoderInstance + Send + 'static>(configuration: serde_json::Value) -> Self {
        let executor = super::executor_from(&configuration).unwrap_or_else(|error| panic!("{error}"));
        Self::new(
            Arc::new(super::backend::InstanceBackend::<T>::new(configuration)),
            Arc::new(executor),
        )
    }

    #[must_use]
    pub fn features(&self) -> DecoderFeatures {
        self.features
    }

    /// How many solvers were built so far. A request for which this grows had to wait for it.
    #[must_use]
    pub fn solvers_built(&self) -> u64 {
        self.built.load(Ordering::Relaxed)
    }

    #[must_use]
    pub fn executor(&self) -> &Arc<DecoderExecutor> {
        &self.executor
    }

    #[must_use]
    pub fn backend(&self) -> &Arc<dyn DecoderBackend> {
        &self.backend
    }

    /// Requests admitted but not yet finished by the executor.
    #[cfg(test)]
    pub(crate) fn in_flight(&self) -> watch::Receiver<usize> {
        self.in_flight.subscribe()
    }

    #[cfg(feature = "cli")]
    #[must_use]
    pub fn add_service(self: &Arc<Self>, router: tonic::transport::server::Router) -> tonic::transport::server::Router {
        router.add_service(
            blackbox_decoder::black_box_decoder_server::BlackBoxDecoderServer::from_arc(Arc::clone(self))
                .max_decoding_message_size(usize::MAX),
        )
    }

    fn job(&self, graph: GraphRef, name: &'static str, reset: bool) -> SolveJob {
        SolveJob {
            decoder: self.identity,
            graph,
            backend: Arc::clone(&self.backend),
            name,
            reset,
            in_flight: InFlight::new(&self.in_flight),
            built: Arc::clone(&self.built),
        }
    }

    /// Validate a request; `true` when it needs no solver (a plain zero syndrome).
    fn validate_request(&self, graph: &GraphRef, request: &DecodeRequest<'_>) -> Result<bool, Status> {
        request
            .require_supported(self.features)
            .map_err(|error| decode_error_status(&error))?;
        validation::validate_syndrome(request.syndrome, graph.source.vertex_num).map_err(Status::invalid_argument)?;
        validation::validate_reweights(request.reweights, graph.source.hyperedges.len())
            .map_err(Status::invalid_argument)?;
        validation::validate_loss(request.loss, graph.source.hyperedges.len()).map_err(Status::invalid_argument)?;
        // Observable metadata and optional request fields can affect a zero-syndrome correction.
        Ok(bit_vector::is_zero(request.syndrome)
            && request.required_features().is_empty()
            && !self.features.contains(DecoderFeatures::OBSERVABLES)
            && self.backend.can_skip_zero_syndrome())
    }

    async fn solve(
        &self,
        graph: GraphRef,
        syndrome: BitVector,
        reweights: Vec<(u64, f64)>,
        loss: Option<blackbox_decoder::LossInfo>,
        seed: Option<u64>,
    ) -> Result<ParityFactor, Status> {
        let request = DecodeRequest {
            syndrome: &syndrome,
            decoder_seed: seed,
            reweights: &reweights,
            loss: loss.as_ref(),
        };
        if self.validate_request(&graph, &request)? {
            #[cfg(feature = "cli")]
            let _span = crate::misc::fastrace::Span::enter_with_local_parent("decoder_zero_syndrome");
            return Ok(ParityFactor { subgraph: vec![] });
        }
        let edges = graph.source.hyperedges.len();
        let job = self.job(graph, "decoder_job", true);
        self.executor
            .run(job, move |solver, trace| {
                let result = trace.measure_solver(|| {
                    solver.decode(DecodeRequest {
                        syndrome: &syndrome,
                        decoder_seed: seed,
                        reweights: &reweights,
                        loss: loss.as_ref(),
                    })
                });
                let result = result
                    .and_then(|result| validation::validate_parity_factor(result, edges).map_err(DecodeError::Backend));
                trace.solved(result.is_ok());
                result
            })
            .await
    }

    /// Decode on a graph the caller keeps; executors may keep solvers for it while it lives.
    pub(crate) async fn decode_shared(
        &self,
        source: Arc<SharedDecodingHypergraph>,
        syndrome: BitVector,
        loss: Option<blackbox_decoder::LossInfo>,
        seed: Option<u64>,
    ) -> Result<ParityFactor, Status> {
        let _lifecycle = self.lifecycle.read().await;
        source.bind(self.identity, self.backend.as_ref())?;
        let graph = GraphRef {
            source,
            retired: Arc::new(AtomicBool::new(false)),
            loaded: false,
        };
        self.solve(graph, syndrome, vec![], loss, seed).await
    }

    /// Forget loaded graphs and drop their solvers.
    ///
    /// # Errors
    /// Fails when an executor worker stops before releasing them.
    pub async fn unload_hypergraphs(&self, handles: &[u64]) -> Result<(), Status> {
        let mut retired = HashSet::new();
        {
            let mut loaded = self.loaded.write().await;
            for handle in handles {
                if let Some(graph) = loaded.remove(handle) {
                    graph.retired.store(true, Ordering::Release);
                    retired.insert(graph.source.identity());
                }
            }
        }
        if !retired.is_empty() {
            self.executor.evict(self.identity, Some(Arc::new(retired))).await?;
        }
        Ok(())
    }
}

#[tonic::async_trait]
impl BlackBoxDecoder for Decoder {
    async fn get_capabilities(
        &self,
        _request: Request<()>,
    ) -> Result<Response<blackbox_decoder::DecoderCapabilities>, Status> {
        Ok(Response::new(self.features.to_proto()))
    }

    async fn decode(&self, request: Request<blackbox_decoder::DecodingProblem>) -> Result<Response<ParityFactor>, Status> {
        let problem = request.into_inner();
        let graph = problem
            .hypergraph
            .ok_or_else(|| Status::invalid_argument("missing hypergraph"))?;
        let syndrome = problem.syndrome.ok_or_else(|| Status::invalid_argument("missing syndrome"))?;
        self.decode_shared(
            Arc::new(SharedDecodingHypergraph::new(graph)),
            syndrome,
            problem.loss,
            problem.decoder_seed,
        )
        .await
        .map(Response::new)
    }

    async fn load_hypergraph(
        &self,
        request: Request<DecodingHypergraph>,
    ) -> Result<Response<blackbox_decoder::LoadHypergraphResponse>, Status> {
        let _lifecycle = self.lifecycle.read().await;
        let source = Arc::new(SharedDecodingHypergraph::new(request.into_inner()));
        source.bind(self.identity, self.backend.as_ref())?;
        let graph = GraphRef {
            source,
            retired: Arc::new(AtomicBool::new(false)),
            loaded: true,
        };
        let mut pending = PendingLoad {
            decoder: self,
            graph: Some(graph.clone()),
        };
        // Build the first solver now, so construction errors surface at load.
        let job = self.job(graph.clone(), "decoder_load_job", false);
        self.executor.run(job, |_, _| Ok(())).await?;
        self.executor
            .prebuild(|| self.job(graph.clone(), "decoder_load_job", false))
            .await?;
        let handle = self.next_handle.fetch_add(1, Ordering::Relaxed);
        self.loaded.write().await.insert(handle, graph);
        pending.graph = None;
        Ok(Response::new(blackbox_decoder::LoadHypergraphResponse { hid: handle }))
    }

    async fn decode_loaded(
        &self,
        request: Request<blackbox_decoder::LoadedDecodingProblem>,
    ) -> Result<Response<ParityFactor>, Status> {
        let _lifecycle = self.lifecycle.read().await;
        let problem = request.into_inner();
        let graph = self
            .loaded
            .read()
            .await
            .get(&problem.hid)
            .cloned()
            .ok_or_else(|| Status::not_found(format!("hid={}", problem.hid)))?;
        let syndrome = problem.syndrome.ok_or_else(|| Status::invalid_argument("missing syndrome"))?;
        let reweights = problem
            .reweights
            .iter()
            .map(|value| (value.edge, value.probability))
            .collect();
        self.solve(graph, syndrome, reweights, problem.loss, problem.decoder_seed)
            .await
            .map(Response::new)
    }

    async fn reset(&self, request: Request<blackbox_decoder::ResetRequest>) -> Result<Response<()>, Status> {
        let _lifecycle = self.lifecycle.write().await;
        self.in_flight
            .subscribe()
            .wait_for(|count| *count == 0)
            .await
            .map_err(|_| Status::internal("decoder lifecycle closed"))?;
        if request.into_inner().reset_hypergraphs {
            let mut loaded = self.loaded.write().await;
            for graph in loaded.values() {
                graph.retired.store(true, Ordering::Release);
            }
            loaded.clear();
            drop(loaded);
            self.executor.evict(self.identity, None).await?;
        }
        Ok(Response::new(()))
    }
}

#[cfg(test)]
#[path = "../../tests/unit/decoder_rayon_test.rs"]
mod rayon_tests;

#[cfg(test)]
#[path = "../../tests/unit/decoder_pinned_pools_test.rs"]
mod pinned_pools_tests;
