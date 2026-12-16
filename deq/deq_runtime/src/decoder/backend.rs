//! Decoding algorithms, independent of where their solvers run.
//!
//! A backend implements [`DecoderInstance`]: a per-graph solver with mutable
//! state, built from immutable setup prepared once per graph. [`InstanceBackend`]
//! erases the solver type behind [`DecoderBackend`], [`PreparedSolver`], and
//! [`Solver`], so any [`super::executor::DecoderExecutor`] can run any backend.

use crate::decoder::blackbox_decoder::{self, DecodingHypergraph, ParityFactor};
pub use crate::decoder::decoder_features::DecoderFeatures;
use crate::util::BitVector;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;
#[cfg(feature = "cli")]
use structdoc::StructDoc;
use tonic::Status;

/// Where a decoder's solvers run, flattened into every backend configuration.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "cli", derive(StructDoc))]
pub struct ExecutorConfig {
    /// Threads of a Rayon pool; 0 uses one per logical core. Exclusive with `pools`.
    #[serde(default)]
    pub parallel: usize,
    /// CPU-pinned, NUMA-local worker pools instead of a Rayon pool.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pools: Vec<super::executor::DecoderPoolConfig>,
}

pub struct DecodeRequest<'a> {
    pub syndrome: &'a BitVector,
    /// Optional deterministic seed for decoder randomness. Zero is valid.
    pub decoder_seed: Option<u64>,
    /// Shot-scoped prior assignments. Implementations must not let these values
    /// affect a later request served by the same pooled instance.
    pub reweights: &'a [(u64, f64)],
    /// Structured loss observation for this shot. Independent of `reweights`;
    /// a decoder advertising both features must accept both together.
    pub loss: Option<&'a blackbox_decoder::LossInfo>,
}

impl DecodeRequest<'_> {
    pub(super) fn required_features(&self) -> DecoderFeatures {
        DecoderFeatures::required(self.decoder_seed.is_some(), !self.reweights.is_empty(), self.loss.is_some())
    }

    pub(super) fn require_supported(&self, supported: DecoderFeatures) -> Result<(), DecodeError> {
        self.required_features()
            .require_supported_by(supported)
            .map_err(DecodeError::Unsupported)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecodeError {
    Unsupported(DecoderFeatures),
    InvalidInput(String),
    Backend(String),
}

impl fmt::Display for DecodeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported(features) => write!(formatter, "unsupported decoder features: {features}"),
            Self::InvalidInput(message) => write!(formatter, "invalid decode request: {message}"),
            Self::Backend(message) => write!(formatter, "decoder backend failed: {message}"),
        }
    }
}

impl std::error::Error for DecodeError {}

pub(super) fn decode_error_status(error: &DecodeError) -> Status {
    match error {
        DecodeError::Unsupported(_) => Status::failed_precondition(error.to_string()),
        DecodeError::InvalidInput(_) => Status::invalid_argument(error.to_string()),
        DecodeError::Backend(_) => Status::internal(error.to_string()),
    }
}

/// Immutable backend setup that constructs a fresh, independent decoder on each call.
/// Factories receive the same graph and configuration that were prepared.
pub type DecoderFactory<T> = Arc<dyn Fn(&DecodingHypergraph, &serde_json::Value) -> T + Send + Sync>;

/// A decoding algorithm's per-graph solver, configured from JSON.
pub trait DecoderInstance {
    #[must_use]
    fn supported_features(_config: &serde_json::Value) -> DecoderFeatures {
        DecoderFeatures::empty()
    }

    /// Whether a plain zero syndrome can return without calling the solver.
    /// Backends with per-request behavior, such as a mock latency, may opt out.
    fn can_skip_zero_syndrome(_config: &serde_json::Value) -> bool {
        true
    }

    /// Validates constraints imposed by a specific decoder backend.
    /// Runs before common validation and must handle structurally invalid input.
    ///
    /// # Errors
    ///
    /// Returns an error when the hypergraph cannot be represented by the backend.
    fn validate_hypergraph(_hypergraph: &DecodingHypergraph, _config: &serde_json::Value) -> Result<(), String> {
        Ok(())
    }

    fn new(hypergraph: &DecodingHypergraph, config: &serde_json::Value) -> Self;

    /// Prepare reusable immutable setup for a validated graph and configuration.
    /// The factory must create independent mutable state for every instance.
    /// Backends without separate setup reuse their ordinary constructor.
    ///
    /// # Errors
    /// Returns an error when backend configuration or initialization data is invalid.
    fn prepare(_hypergraph: &DecodingHypergraph, _config: &serde_json::Value) -> Result<DecoderFactory<Self>, String>
    where
        Self: Sized + 'static,
    {
        Ok(Arc::new(Self::new))
    }

    fn decode(&mut self, request: DecodeRequest<'_>) -> Result<ParityFactor, DecodeError>;

    fn reset(&mut self);
}

/// A solver whose mutable state an executor owns between requests.
pub trait Solver: Send {
    /// # Errors
    /// Fails for unsupported or invalid requests and backend failures.
    fn decode(&mut self, request: DecodeRequest<'_>) -> Result<ParityFactor, DecodeError>;

    /// Clear request-scoped state so the solver can serve another request.
    fn reset(&mut self);
}

impl<T: DecoderInstance + Send> Solver for T {
    fn decode(&mut self, request: DecodeRequest<'_>) -> Result<ParityFactor, DecodeError> {
        DecoderInstance::decode(self, request)
    }

    fn reset(&mut self) {
        DecoderInstance::reset(self);
    }
}

/// Immutable setup for one graph that creates independent solvers.
pub trait PreparedSolver: Send + Sync {
    fn instantiate(&self) -> Box<dyn Solver>;
}

/// A decoding algorithm and its configuration.
pub trait DecoderBackend: Send + Sync {
    /// The algorithm's name, for diagnostics.
    fn name(&self) -> &'static str;

    /// The configuration the backend was created from.
    fn configuration(&self) -> &serde_json::Value;

    fn features(&self) -> DecoderFeatures;

    /// Whether the service may bypass the solver for a plain zero syndrome.
    fn can_skip_zero_syndrome(&self) -> bool {
        true
    }

    /// Check that the backend can represent the graph.
    /// Runs before common validation and must handle structurally invalid input.
    ///
    /// # Errors
    /// Describes why the backend rejects the graph.
    fn validate(&self, graph: &DecodingHypergraph) -> Result<(), String>;

    /// Prepare a validated graph. Executors call this where solvers will run,
    /// so the setup is allocated close to them.
    ///
    /// # Errors
    /// Describes an invalid configuration or initialization failure.
    fn prepare(&self, graph: Arc<DecodingHypergraph>) -> Result<Arc<dyn PreparedSolver>, String>;
}

/// The [`DecoderBackend`] of a [`DecoderInstance`] type.
pub struct InstanceBackend<T> {
    configuration: Arc<serde_json::Value>,
    features: DecoderFeatures,
    instance: PhantomData<fn() -> T>,
}

impl<T: DecoderInstance> InstanceBackend<T> {
    #[must_use]
    pub fn new(configuration: serde_json::Value) -> Self {
        Self {
            features: T::supported_features(&configuration),
            configuration: Arc::new(configuration),
            instance: PhantomData,
        }
    }
}

struct PreparedInstance<T> {
    graph: Arc<DecodingHypergraph>,
    configuration: Arc<serde_json::Value>,
    factory: DecoderFactory<T>,
}

impl<T: DecoderInstance + Send + 'static> PreparedSolver for PreparedInstance<T> {
    fn instantiate(&self) -> Box<dyn Solver> {
        Box::new((self.factory)(&self.graph, &self.configuration))
    }
}

impl<T: DecoderInstance + Send + 'static> DecoderBackend for InstanceBackend<T> {
    fn name(&self) -> &'static str {
        std::any::type_name::<T>()
    }

    fn configuration(&self) -> &serde_json::Value {
        &self.configuration
    }

    fn features(&self) -> DecoderFeatures {
        self.features
    }

    fn can_skip_zero_syndrome(&self) -> bool {
        T::can_skip_zero_syndrome(&self.configuration)
    }

    fn validate(&self, graph: &DecodingHypergraph) -> Result<(), String> {
        T::validate_hypergraph(graph, &self.configuration)
    }

    fn prepare(&self, graph: Arc<DecodingHypergraph>) -> Result<Arc<dyn PreparedSolver>, String> {
        let factory = T::prepare(&graph, &self.configuration)?;
        Ok(Arc::new(PreparedInstance {
            graph,
            configuration: Arc::clone(&self.configuration),
            factory,
        }))
    }
}
