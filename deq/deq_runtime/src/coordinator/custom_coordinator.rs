use crate::bin;
use crate::coordinator::{
    ExecuteResponse, MemoryStats, Outcomes, Readouts, ResetRequest, UnloadLibrary, coordinator_server,
};
use std::sync::Arc;
use tonic::{Request, Response, Status};

/// Adapts an `Arc<dyn coordinator_server::Coordinator>` to a plain, `Sized`
/// newtype so it can be registered with [`crate::coordinator::coordinator_server::CoordinatorServer::from_arc`]
/// (which requires a concrete `T`), without relying on trait object
/// upcasting.
///
/// Used only for [`crate::coordinator::DynCoordinator::Custom`]
#[derive(Clone)]
pub(crate) struct CustomCoordinatorHandle(pub(crate) Arc<dyn coordinator_server::Coordinator>);

#[tonic::async_trait]
impl coordinator_server::Coordinator for CustomCoordinatorHandle {
    async fn load_library(&self, request: Request<bin::Library>) -> Result<Response<()>, Status> {
        self.0.load_library(request).await
    }

    async fn unload(&self, request: Request<UnloadLibrary>) -> Result<Response<()>, Status> {
        self.0.unload(request).await
    }

    async fn execute(&self, request: Request<bin::Instruction>) -> Result<Response<ExecuteResponse>, Status> {
        self.0.execute(request).await
    }

    async fn decode(&self, request: Request<Outcomes>) -> Result<Response<Readouts>, Status> {
        self.0.decode(request).await
    }

    async fn get_memory_stats(&self, request: Request<()>) -> Result<Response<MemoryStats>, Status> {
        self.0.get_memory_stats(request).await
    }

    async fn reset(&self, request: Request<ResetRequest>) -> Result<Response<()>, Status> {
        self.0.reset(request).await
    }

    async fn cancel_pending(&self, request: Request<()>) -> Result<Response<()>, Status> {
        self.0.cancel_pending(request).await
    }
}

#[cfg(test)]
mod custom_coordinator_tests {
    use super::*;
    use crate::coordinator::{CoordinatorClient, DynCoordinator};
    use tokio_util::sync::CancellationToken;

    /// Minimal third-party-style coordinator: decodes immediately with empty
    /// readouts, but blocks forever until `cancel_pending` fires, exercising
    /// the same shutdown contract documented for
    /// [`coordinator_server::Coordinator::cancel_pending`].
    struct BlockingCustomCoordinator {
        cancellation: CancellationToken,
    }

    impl BlockingCustomCoordinator {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                cancellation: CancellationToken::new(),
            })
        }
    }

    #[tonic::async_trait]
    impl coordinator_server::Coordinator for BlockingCustomCoordinator {
        async fn load_library(&self, _request: Request<bin::Library>) -> Result<Response<()>, Status> {
            Ok(Response::new(()))
        }

        async fn unload(&self, _request: Request<UnloadLibrary>) -> Result<Response<()>, Status> {
            Ok(Response::new(()))
        }

        async fn execute(&self, _request: Request<bin::Instruction>) -> Result<Response<ExecuteResponse>, Status> {
            Ok(Response::new(ExecuteResponse { id: 1 }))
        }

        async fn decode(&self, _request: Request<Outcomes>) -> Result<Response<Readouts>, Status> {
            tokio::select! {
                () = self.cancellation.cancelled() => Err(Status::cancelled("coordinator is shutting down")),
                () = std::future::pending::<()>() => unreachable!(),
            }
        }

        async fn get_memory_stats(&self, _request: Request<()>) -> Result<Response<MemoryStats>, Status> {
            Ok(Response::new(MemoryStats::default()))
        }

        async fn reset(&self, _request: Request<ResetRequest>) -> Result<Response<()>, Status> {
            Ok(Response::new(()))
        }

        async fn cancel_pending(&self, _request: Request<()>) -> Result<Response<()>, Status> {
            self.cancellation.cancel();
            Ok(Response::new(()))
        }
    }

    #[tokio::test]
    async fn custom_coordinator_decode_unblocks_on_cancel_pending() {
        let custom = BlockingCustomCoordinator::new();
        let dyn_coordinator = DynCoordinator::Custom(custom);
        let client = CoordinatorClient::Local(dyn_coordinator.clone());

        let pending_decode = tokio::spawn(async move { client.decode(Outcomes::default()).await });
        // Give the spawned task a chance to actually reach the pending decode.
        tokio::task::yield_now().await;

        dyn_coordinator.cancel_pending().await;

        let result = pending_decode.await.unwrap();
        let error = result.expect_err("decode must resolve, not hang, once cancelled");
        assert_eq!(error.code(), tonic::Code::Cancelled);
    }

    #[tokio::test]
    async fn custom_coordinator_dispatches_other_rpcs_through_inner() {
        let custom = BlockingCustomCoordinator::new();
        let dyn_coordinator = DynCoordinator::Custom(custom);
        let client = CoordinatorClient::Local(dyn_coordinator.clone());

        let response = client.execute(bin::Instruction::default()).await.unwrap();
        assert_eq!(response.id, 1);

        client.reset(ResetRequest::default()).await.unwrap();
        dyn_coordinator.cancel_pending().await;
    }
}
