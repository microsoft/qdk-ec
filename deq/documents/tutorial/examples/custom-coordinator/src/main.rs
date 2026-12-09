//! Minimal example of implementing [`coordinator_server::Coordinator`] in a
//! standalone crate that depends on `deq_runtime` as a library, and wiring it
//! into a [`JitController`].

use deq_runtime::bin;
use deq_runtime::controller::JitController;
use deq_runtime::coordinator::{
    CoordinatorClient, DynCoordinator, ExecuteResponse, MemoryStats, Outcomes, Readouts, ResetRequest, UnloadLibrary,
    coordinator_server,
};
use serde_json::json;
use std::sync::Arc;
use tokio_util::sync::CancellationToken;
use tonic::{Request, Response, Status};

pub struct DummyCoordinator {
    cancellation: CancellationToken,
}

impl DummyCoordinator {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            cancellation: CancellationToken::new(),
        })
    }
}

#[tonic::async_trait]
impl coordinator_server::Coordinator for DummyCoordinator {
    async fn load_library(&self, _req: Request<bin::Library>) -> Result<Response<()>, Status> {
        Ok(Response::new(()))
    }

    async fn unload(&self, _req: Request<UnloadLibrary>) -> Result<Response<()>, Status> {
        Ok(Response::new(()))
    }

    async fn execute(&self, req: Request<bin::Instruction>) -> Result<Response<ExecuteResponse>, Status> {
        let id = match req.into_inner().create {
            Some(bin::instruction::Create::Gadget(g)) => g.gid,
            Some(bin::instruction::Create::CheckModel(c)) => c.cid,
            Some(bin::instruction::Create::ErrorModel(e)) => e.eid,
            None => return Err(Status::invalid_argument("missing instruction payload")),
        };
        Ok(Response::new(ExecuteResponse { id }))
    }

    async fn decode(&self, req: Request<Outcomes>) -> Result<Response<Readouts>, Status> {
        let gid = req.into_inner().gid;
        tokio::select! {
            () = self.cancellation.cancelled() => Err(Status::cancelled("shutting down")),
            // Replace with your real decoding logic:
            res = async { Ok(Readouts { gid, ..Default::default() }) } => res.map(Response::new),
        }
    }

    async fn get_memory_stats(&self, _req: Request<()>) -> Result<Response<MemoryStats>, Status> {
        Ok(Response::new(MemoryStats::default()))
    }

    async fn reset(&self, _req: Request<ResetRequest>) -> Result<Response<()>, Status> {
        Ok(Response::new(()))
    }

    /// Unblock every `decode()` call that is pending right now, not just
    /// future ones, so a shutdown doesn't hang.
    async fn cancel_pending(&self, _req: Request<()>) -> Result<Response<()>, Status> {
        self.cancellation.cancel();
        Ok(Response::new(()))
    }
}

#[tokio::main]
async fn main() {
    let coordinator = DynCoordinator::Custom(DummyCoordinator::new());
    let client = CoordinatorClient::Local(coordinator.clone());

    let controller = JitController::new(json!({}));
    controller.start(client).await;

    let stats = controller.memory_stats().await.expect("memory_stats should succeed");
    println!("Started JitController with custom coordinator: {stats:?}");

    // Drive the controller normally (load_library, execute / batch_execute, decode_single / batch_decode)...

    controller.cancel_pending().await;
    coordinator.cancel_pending().await;
}
