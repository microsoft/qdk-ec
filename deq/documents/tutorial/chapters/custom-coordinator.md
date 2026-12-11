# Plug in your own coordinator in Rust

You can implement a custom coordinator in a Rust crate that depends on `deq_runtime` as a library, without modifying `deq_runtime`.

## I. tl;dr

1. Implement `deq_runtime::coordinator::coordinator_server::Coordinator` on your type (note: includes `get_memory_stats`).
2. Implement `deq_runtime::coordinator::CustomCoordinator` (`cancel_pending`) so in-flight `decode()` calls unblock on shutdown.
3. Wrap your coordinator in `DynCoordinator::Custom(...)` and `CoordinatorClient::Local(...)`.
4. Pass the client to `JitController::start(...)` (or `StaticController::start(...)`).
5. On shutdown, call `cancel_pending().await` on both controller and coordinator.

## II. Example dummy custom coordinator

```rust
use deq_runtime::bin;
use deq_runtime::coordinator::{
    coordinator_server, CustomCoordinator, ExecuteResponse, MemoryStats,
    Outcomes, Readouts, ResetRequest, UnloadLibrary,
};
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
}

#[tonic::async_trait]
impl CustomCoordinator for DummyCoordinator {
    async fn cancel_pending(&self) {
        self.cancellation.cancel();
    }
}
```

`cancel_pending()` must unblock any `decode()` already waiting (e.g. via `CancellationToken`), not just future calls, otherwise shutdown can hang.

## III. Using the custom coordinator in a controller

```rust
use deq_runtime::controller::JitController;
use deq_runtime::coordinator::{CoordinatorClient, DynCoordinator};
use serde_json::json;

let coordinator = DynCoordinator::Custom(DummyCoordinator::new());
let client = CoordinatorClient::Local(coordinator.clone());

let controller = JitController::new(json!({}));
controller.start(client).await;

// Drive the controller normally (load_library, execute / batch_execute, decode / batch_decode)...

// Clean shutdown:
controller.cancel_pending().await;
coordinator.cancel_pending().await;
```

See the runnable standalone crate in [`examples/custom-coordinator/`](../examples/custom-coordinator/) (`cargo run -p custom-coordinator-example`).
