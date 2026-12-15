# Plug in your own coordinator in Rust

You can implement a custom coordinator in a Rust crate that depends on `deq_runtime` as a library, without modifying `deq_runtime`.

## I. tl;dr

1. Implement `deq_runtime::coordinator::coordinator_server::Coordinator` on your type with `type DecodeBatchStream = ReadoutStream`: this includes `execute_batch`, `decode_batch`, `get_memory_stats`, and `reset`, in addition to the usual `load_library` / `unload` / `execute` / `decode` RPCs. You can delegate `execute_batch` and `decode_batch` to `deq_runtime::coordinator::{execute_each, decode_each}`.
2. `reset` must unblock any in-flight `decode()` calls immediately (not just future ones), so shutdown doesn't hang. (There is no separate cancellation RPC: a dedicated "cancel pending work" endpoint would let any remote client interrupt every other client's in-flight decoding and leave the coordinator stuck until a reset anyway, so that responsibility lives on `reset` instead, which already has to leave the coordinator usable afterward.)
3. Wrap your coordinator in `DynCoordinator::Custom(...)` and `CoordinatorClient::Local(...)`.
4. Pass the client to `JitController::start(...)` (or `StaticController::start(...)`).
5. On shutdown, call `controller.cancel_pending().await`, then issue a `Reset` through your `CoordinatorClient` (e.g. `client.reset(ResetRequest::default()).await`) to unblock any pending `decode()` calls on the coordinator side. `DynCoordinator` has no separate cancellation method — `Reset` is the only, and sufficient, mechanism.

## II. Example dummy custom coordinator

```rust
use deq_runtime::bin;
use deq_runtime::coordinator::{
    ExecuteBatchResponse, ExecuteResponse, InstructionBatch, MemoryStats,
    Outcomes, OutcomesBatch, ReadoutStream, Readouts, ResetRequest,
    UnloadLibrary, coordinator_server, decode_each, execute_each,
};
use std::collections::HashSet;
use std::sync::{Arc, Mutex, Weak};
use tokio_util::sync::CancellationToken;
use tonic::{Request, Response, Status};

pub struct DummyCoordinator {
    // This example tracks only gadget type IDs, not the full library.
    gadget_types: Mutex<HashSet<u64>>,
    cancellation: Mutex<CancellationToken>,
    this: Weak<Self>,
}

impl DummyCoordinator {
    #[must_use]
    pub fn new() -> Arc<Self> {
        Arc::new_cyclic(|this| Self {
            gadget_types: Mutex::default(),
            cancellation: Mutex::new(CancellationToken::new()),
            this: this.clone(),
        })
    }
}

#[tonic::async_trait]
impl coordinator_server::Coordinator for DummyCoordinator {
    type DecodeBatchStream = ReadoutStream;

    async fn load_library(&self, req: Request<bin::Library>) -> Result<Response<()>, Status> {
        let mut types = self.gadget_types.lock().unwrap();
        types.extend(req.into_inner().gadget_types.into_iter().map(|g| g.gtype));
        Ok(Response::new(()))
    }

    async fn unload(&self, req: Request<UnloadLibrary>) -> Result<Response<()>, Status> {
        let mut types = self.gadget_types.lock().unwrap();
        for id in req.into_inner().gtype {
            types.remove(&id);
        }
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

    async fn execute_batch(&self, req: Request<InstructionBatch>) -> Result<Response<ExecuteBatchResponse>, Status> {
        execute_each(self, req.into_inner()).await
    }

    async fn decode(&self, req: Request<Outcomes>) -> Result<Response<Readouts>, Status> {
        let gid = req.into_inner().gid;
        // Keep this shot's token without holding the lock across an await.
        let token = self.cancellation.lock().unwrap().clone();
        tokio::select! {
            biased;
            () = token.cancelled() => Err(Status::cancelled("coordinator reset")),
            // Replace with your real decoding logic:
            res = async { Ok(Readouts { gid, ..Default::default() }) } => res.map(Response::new),
        }
    }

    async fn decode_batch(&self, req: Request<OutcomesBatch>) -> Result<Response<Self::DecodeBatchStream>, Status> {
        decode_each(&self.this, req.into_inner(), |coordinator, outcomes| async move {
            coordinator_server::Coordinator::decode(coordinator.as_ref(), Request::new(outcomes)).await
        })
    }

    async fn get_memory_stats(&self, _req: Request<()>) -> Result<Response<MemoryStats>, Status> {
        Ok(Response::new(MemoryStats {
            gadget_types: self.gadget_types.lock().unwrap().len() as u64,
            ..Default::default()
        }))
    }

    async fn reset(&self, req: Request<ResetRequest>) -> Result<Response<()>, Status> {
        if req.into_inner().reset_library {
            self.gadget_types.lock().unwrap().clear();
        }
        // New decodes get a fresh token; only the previous shot is cancelled.
        let previous = std::mem::take(&mut *self.cancellation.lock().unwrap());
        previous.cancel();
        Ok(Response::new(()))
    }
}
```

`reset()` must unblock any `decode()` already waiting (e.g. via `CancellationToken`), not just future calls, otherwise shutdown can hang.

## III. Using the custom coordinator in a controller

```rust
use deq_runtime::controller::JitController;
use deq_runtime::coordinator::{CoordinatorClient, DynCoordinator, ResetRequest};
use serde_json::json;

let coordinator = DynCoordinator::Custom(DummyCoordinator::new());
let client = CoordinatorClient::Local(coordinator);

let controller = JitController::new(json!({}));
controller.start(client.clone()).await;

// Drive the controller normally (load_library, execute / batch_execute, decode / batch_decode)...

// Clean shutdown:
controller.cancel_pending().await;
client.reset(ResetRequest::default()).await.expect("reset should succeed");
```

See the runnable standalone crate in [`examples/custom-coordinator/`](../examples/custom-coordinator/) (`cargo run -p custom-coordinator-example`).
