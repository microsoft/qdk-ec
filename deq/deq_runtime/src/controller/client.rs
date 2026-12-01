//! How a simulator reaches the server's controller: in process, or through the
//! controller's gRPC service.
//!
//! Both kinds of client call the same service methods, so a simulator behaves
//! identically either way; in-process calls avoid the gRPC round trip.

use super::jit_controller::{JitControllerService, jit_controller_client::JitControllerClient};
use super::static_controller::static_controller_client::StaticControllerClient;
use super::{DynController, JitController, StaticController};
use crate::controller::jit_controller::{BatchOutcomes, BatchReadouts, jit_controller_server::JitController as _};
use crate::controller::static_controller::static_controller_server::StaticController as _;
use crate::coordinator::{ExecuteResponse, MemoryStats, Outcomes, Readouts, ResetRequest};
use crate::jit::JitInstruction;
use std::sync::Arc;
use tonic::transport::{Channel, Endpoint};
use tonic::{Request, Status};

type Error = Box<dyn std::error::Error + Send + Sync>;

/// The server's controller, as handed to its simulator.
#[derive(Clone)]
pub enum ControllerClient {
    /// The controller in this process.
    Local(DynController),
    /// The controller's gRPC service.
    Remote(Box<Endpoint>),
}

impl ControllerClient {
    /// A client of the controller's gRPC service at `endpoint`.
    #[must_use]
    pub fn remote(endpoint: Endpoint) -> Self {
        Self::Remote(Box::new(endpoint))
    }

    /// A client of the static controller.
    ///
    /// # Errors
    /// Fails if the local controller is not static or the service cannot be reached.
    pub async fn static_controller(&self) -> Result<StaticClient, Error> {
        match self {
            Self::Local(DynController::Static(controller)) => Ok(StaticClient::Local(Arc::clone(controller))),
            Self::Local(_) => Err("this simulator needs the static controller".into()),
            Self::Remote(endpoint) => Ok(StaticClient::Remote(
                StaticControllerClient::connect(Endpoint::clone(endpoint))
                    .await?
                    .max_decoding_message_size(usize::MAX),
            )),
        }
    }

    /// A client of the JIT controller.
    ///
    /// # Errors
    /// Fails if the local controller is not the JIT controller or the service cannot be reached.
    pub async fn jit_controller(&self) -> Result<JitClient, Error> {
        match self {
            Self::Local(DynController::Jit(controller)) => Ok(JitClient::Local(Arc::clone(controller))),
            Self::Local(_) => Err("this simulator needs the JIT controller".into()),
            Self::Remote(endpoint) => Ok(JitClient::Remote {
                client: JitControllerClient::connect(Endpoint::clone(endpoint))
                    .await?
                    .max_decoding_message_size(usize::MAX),
                endpoint: endpoint.clone(),
            }),
        }
    }
}

/// A client of the static controller's service.
#[derive(Clone)]
pub enum StaticClient {
    Local(Arc<StaticController>),
    Remote(StaticControllerClient<Channel>),
}

impl StaticClient {
    /// # Errors
    /// Returns the controller's error.
    pub async fn decode(&mut self, outcomes: Outcomes) -> Result<Readouts, Status> {
        match self {
            Self::Local(controller) => controller.decode(Request::new(outcomes)).await,
            Self::Remote(client) => client.decode(outcomes).await,
        }
        .map(tonic::Response::into_inner)
    }

    /// # Errors
    /// Returns the controller's error.
    pub async fn decode_gadgets(&mut self, outcomes: Outcomes) -> Result<Vec<Readouts>, Status> {
        match self {
            Self::Local(controller) => controller.decode_gadgets(Request::new(outcomes)).await,
            Self::Remote(client) => client.decode_gadgets(outcomes).await,
        }
        .map(|response| response.into_inner().readouts)
    }

    /// # Errors
    /// Returns the controller's error.
    pub async fn reset(&mut self) -> Result<(), Status> {
        match self {
            Self::Local(controller) => controller.reset(Request::new(())).await,
            Self::Remote(client) => client.reset(()).await,
        }
        .map(tonic::Response::into_inner)
    }

    /// The controller in this process, for what only it offers: timed delivery
    /// through a gadget boundary, its library, and streamed readouts.
    #[must_use]
    pub fn local(&self) -> Option<&Arc<StaticController>> {
        match self {
            Self::Local(controller) => Some(controller),
            Self::Remote(_) => None,
        }
    }
}

/// A client of the JIT controller's service.
#[derive(Clone)]
pub enum JitClient {
    Local(Arc<JitController>),
    Remote {
        client: JitControllerClient<Channel>,
        endpoint: Box<Endpoint>,
    },
}

impl JitClient {
    /// A client whose pending calls do not share a connection with this one.
    ///
    /// # Errors
    /// Fails if the service cannot be reached.
    pub async fn duplicate(&self) -> Result<Self, Error> {
        match self {
            Self::Local(controller) => Ok(Self::Local(Arc::clone(controller))),
            Self::Remote { endpoint, .. } => ControllerClient::Remote(endpoint.clone()).jit_controller().await,
        }
    }

    /// # Errors
    /// Returns the controller's error.
    pub async fn execute(&mut self, instruction: JitInstruction) -> Result<ExecuteResponse, Status> {
        match self {
            Self::Local(controller) => {
                JitControllerService(Arc::clone(controller))
                    .execute(Request::new(instruction))
                    .await
            }
            Self::Remote { client, .. } => client.execute(instruction).await,
        }
        .map(tonic::Response::into_inner)
    }

    /// # Errors
    /// Returns the controller's error.
    pub async fn decode(&mut self, outcomes: Outcomes) -> Result<Readouts, Status> {
        match self {
            Self::Local(controller) => {
                JitControllerService(Arc::clone(controller))
                    .decode(Request::new(outcomes))
                    .await
            }
            Self::Remote { client, .. } => client.decode(outcomes).await,
        }
        .map(tonic::Response::into_inner)
    }

    /// # Errors
    /// Returns the controller's error.
    pub async fn batch_decode(&mut self, outcomes: BatchOutcomes) -> Result<BatchReadouts, Status> {
        match self {
            Self::Local(controller) => {
                JitControllerService(Arc::clone(controller))
                    .batch_decode(Request::new(outcomes))
                    .await
            }
            Self::Remote { client, .. } => client.batch_decode(outcomes).await,
        }
        .map(tonic::Response::into_inner)
    }

    /// # Errors
    /// Returns the controller's error.
    pub async fn reset(&mut self, flags: ResetRequest) -> Result<(), Status> {
        match self {
            Self::Local(controller) => JitControllerService(Arc::clone(controller)).reset(Request::new(flags)).await,
            Self::Remote { client, .. } => client.reset(flags).await,
        }
        .map(tonic::Response::into_inner)
    }

    /// # Errors
    /// Returns the controller's error.
    pub async fn get_memory_stats(&mut self) -> Result<MemoryStats, Status> {
        match self {
            Self::Local(controller) => {
                JitControllerService(Arc::clone(controller))
                    .get_memory_stats(Request::new(()))
                    .await
            }
            Self::Remote { client, .. } => client.get_memory_stats(()).await,
        }
        .map(tonic::Response::into_inner)
    }
}
