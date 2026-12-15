use crate::bin;
use crate::coordinator::{
    ExecuteBatchResponse, ExecuteResponse, InstructionBatch, MemoryStats, Outcomes, OutcomesBatch, ReadoutStream, Readouts,
    ResetRequest, UnloadLibrary, coordinator_server,
};
use std::sync::Arc;
use tonic::{Request, Response, Status};

/// Adapts an `Arc<dyn coordinator_server::Coordinator<DecodeBatchStream = ReadoutStream>>`
/// to a plain, `Sized` newtype so it can be registered with
/// [`crate::coordinator::coordinator_server::CoordinatorServer::from_arc`]
/// (which requires a concrete `T`), without relying on trait object
/// upcasting.
///
/// Used only for [`crate::coordinator::DynCoordinator::Custom`]
#[derive(Clone)]
pub(crate) struct CustomCoordinatorHandle(
    pub(crate) Arc<dyn coordinator_server::Coordinator<DecodeBatchStream = ReadoutStream>>,
);

#[tonic::async_trait]
impl coordinator_server::Coordinator for CustomCoordinatorHandle {
    type DecodeBatchStream = ReadoutStream;

    async fn load_library(&self, request: Request<bin::Library>) -> Result<Response<()>, Status> {
        self.0.load_library(request).await
    }

    async fn unload(&self, request: Request<UnloadLibrary>) -> Result<Response<()>, Status> {
        self.0.unload(request).await
    }

    async fn execute(&self, request: Request<bin::Instruction>) -> Result<Response<ExecuteResponse>, Status> {
        self.0.execute(request).await
    }

    async fn execute_batch(&self, request: Request<InstructionBatch>) -> Result<Response<ExecuteBatchResponse>, Status> {
        self.0.execute_batch(request).await
    }

    async fn decode(&self, request: Request<Outcomes>) -> Result<Response<Readouts>, Status> {
        self.0.decode(request).await
    }

    async fn decode_batch(&self, request: Request<OutcomesBatch>) -> Result<Response<Self::DecodeBatchStream>, Status> {
        self.0.decode_batch(request).await
    }

    async fn get_memory_stats(&self, request: Request<()>) -> Result<Response<MemoryStats>, Status> {
        self.0.get_memory_stats(request).await
    }

    async fn reset(&self, request: Request<ResetRequest>) -> Result<Response<()>, Status> {
        self.0.reset(request).await
    }
}

#[cfg(test)]
mod custom_coordinator_tests {
    use super::*;
    use crate::coordinator::{CoordinatorClient, DynCoordinator};
    use futures_util::TryStreamExt as _;
    use std::sync::Weak;
    use tokio_util::sync::CancellationToken;

    #[tokio::test]
    async fn grpc_handle_forwards_requests_responses_and_errors() {
        use coordinator_server::Coordinator;

        let mock = crate::coordinator::MockCoordinator::new();
        let handle = CustomCoordinatorHandle(mock.clone());
        handle
            .load_library(Request::new(bin::Library {
                gadget_types: vec![bin::GadgetType::default()],
                ..Default::default()
            }))
            .await
            .unwrap();
        let stats = handle.get_memory_stats(Request::new(())).await.unwrap().into_inner();
        assert_eq!(stats.gadget_types, 1);

        let instruction = bin::Instruction {
            create: Some(bin::instruction::Create::Gadget(bin::Gadget {
                gid: 42,
                ..Default::default()
            })),
        };
        let response = handle.execute(Request::new(instruction)).await.unwrap().into_inner();
        assert_eq!(response.id, 42);
        let outcomes = Outcomes {
            gid: response.id,
            ..Default::default()
        };
        assert_eq!(handle.decode(Request::new(outcomes)).await.unwrap().into_inner().gid, 42);

        let batch_ids = handle
            .execute_batch(Request::new(InstructionBatch {
                instructions: vec![
                    bin::Instruction {
                        create: Some(bin::instruction::Create::Gadget(bin::Gadget {
                            gid: 43,
                            ..Default::default()
                        })),
                    },
                    bin::Instruction {
                        create: Some(bin::instruction::Create::Gadget(bin::Gadget {
                            gid: 44,
                            ..Default::default()
                        })),
                    },
                ],
            }))
            .await
            .unwrap()
            .into_inner()
            .ids;
        assert_eq!(batch_ids, vec![43, 44]);

        let mut batch_gids: Vec<u64> = handle
            .decode_batch(Request::new(OutcomesBatch {
                outcomes: vec![
                    Outcomes {
                        gid: 43,
                        ..Default::default()
                    },
                    Outcomes {
                        gid: 44,
                        ..Default::default()
                    },
                ],
            }))
            .await
            .unwrap()
            .into_inner()
            .map_ok(|r| r.gid)
            .try_collect()
            .await
            .unwrap();
        batch_gids.sort_unstable();
        assert_eq!(batch_gids, vec![43, 44]);

        mock.state.write().await.unload_error = Some(Status::failed_precondition("in use"));
        let error = handle.unload(Request::new(UnloadLibrary::default())).await.unwrap_err();
        assert_eq!(error.code(), tonic::Code::FailedPrecondition);

        handle
            .reset(Request::new(ResetRequest {
                reset_library: true,
                ..Default::default()
            }))
            .await
            .unwrap();
        let state = mock.state.read().await;
        assert!(state.gadget_types.is_empty());
        assert!(state.gadgets.is_empty());
    }

    /// A decode stays pending until reset, as it would when waiting for missing context.
    struct BlockingCustomCoordinator {
        cancellation: CancellationToken,
        this: Weak<Self>,
    }

    impl BlockingCustomCoordinator {
        fn new() -> Arc<Self> {
            Arc::new_cyclic(|this| Self {
                cancellation: CancellationToken::new(),
                this: this.clone(),
            })
        }
    }

    #[tonic::async_trait]
    impl coordinator_server::Coordinator for BlockingCustomCoordinator {
        type DecodeBatchStream = ReadoutStream;

        async fn load_library(&self, _request: Request<bin::Library>) -> Result<Response<()>, Status> {
            Ok(Response::new(()))
        }

        async fn unload(&self, _request: Request<UnloadLibrary>) -> Result<Response<()>, Status> {
            Ok(Response::new(()))
        }

        async fn execute(&self, _request: Request<bin::Instruction>) -> Result<Response<ExecuteResponse>, Status> {
            Ok(Response::new(ExecuteResponse { id: 1 }))
        }

        async fn execute_batch(&self, request: Request<InstructionBatch>) -> Result<Response<ExecuteBatchResponse>, Status> {
            crate::coordinator::execute_each(self, request.into_inner()).await
        }

        async fn decode(&self, _request: Request<Outcomes>) -> Result<Response<Readouts>, Status> {
            tokio::select! {
                () = self.cancellation.cancelled() => Err(Status::cancelled("coordinator is shutting down")),
                () = std::future::pending::<()>() => unreachable!(),
            }
        }

        async fn decode_batch(&self, request: Request<OutcomesBatch>) -> Result<Response<Self::DecodeBatchStream>, Status> {
            crate::coordinator::decode_each(&self.this, request.into_inner(), |coordinator, outcomes| async move {
                coordinator_server::Coordinator::decode(coordinator.as_ref(), Request::new(outcomes)).await
            })
        }

        async fn get_memory_stats(&self, _request: Request<()>) -> Result<Response<MemoryStats>, Status> {
            Ok(Response::new(MemoryStats::default()))
        }

        async fn reset(&self, _request: Request<ResetRequest>) -> Result<Response<()>, Status> {
            self.cancellation.cancel();
            Ok(Response::new(()))
        }
    }

    #[tokio::test]
    async fn custom_coordinator_decode_unblocks_on_reset() {
        let custom = BlockingCustomCoordinator::new();
        let dyn_coordinator = DynCoordinator::Custom(custom);
        let client = CoordinatorClient::Local(dyn_coordinator.clone());

        let mut pending_decode = std::pin::pin!(client.decode(Outcomes::default()));
        assert!(futures_util::poll!(&mut pending_decode).is_pending());

        let client = CoordinatorClient::Local(dyn_coordinator);
        client.reset(ResetRequest::default()).await.unwrap();

        let result = tokio::time::timeout(std::time::Duration::from_secs(2), pending_decode)
            .await
            .expect("reset must unblock the pending decode");
        let error = result.expect_err("decode must resolve, not hang, once cancelled");
        assert_eq!(error.code(), tonic::Code::Cancelled);
    }

    #[tokio::test]
    async fn custom_coordinator_dispatches_other_rpcs_through_inner() {
        let custom = BlockingCustomCoordinator::new();
        let dyn_coordinator = DynCoordinator::Custom(custom);
        let client = CoordinatorClient::Local(dyn_coordinator);

        let response = client.execute(bin::Instruction::default()).await.unwrap();
        assert_eq!(response.id, 1);

        client.reset(ResetRequest::default()).await.unwrap();
    }
}
