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
use std::collections::HashSet;
use std::sync::{Arc, Mutex};
use tokio_util::sync::CancellationToken;
use tonic::{Request, Response, Status};

pub struct DummyCoordinator {
    // This example tracks only gadget type IDs, not the full library.
    gadget_types: Mutex<HashSet<u64>>,
    cancellation: Mutex<CancellationToken>,
}

impl DummyCoordinator {
    #[must_use]
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            gadget_types: Mutex::default(),
            cancellation: Mutex::new(CancellationToken::new()),
        })
    }
}

#[tonic::async_trait]
impl coordinator_server::Coordinator for DummyCoordinator {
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

#[tokio::main]
async fn main() {
    let coordinator = DynCoordinator::Custom(DummyCoordinator::new());
    let client = CoordinatorClient::Local(coordinator);

    let controller = JitController::new(json!({}));
    controller.start(client.clone()).await;

    let stats = controller.memory_stats().await.expect("memory_stats should succeed");
    println!("Started JitController with custom coordinator: {stats:?}");

    // Drive the controller normally (load_library, execute / batch_execute, decode_single / batch_decode)...

    controller.cancel_pending().await;
    // Unblocks any pending `decode()` calls: every coordinator must cancel
    // them as part of handling `Reset`, so there's no separate cancellation
    // RPC to call here.
    client
        .reset(ResetRequest::default())
        .await
        .expect("reset should succeed");
}

#[tokio::test]
async fn reset_cancels_only_the_previous_shot() {
    let coordinator = DummyCoordinator::new();
    let client = CoordinatorClient::Local(DynCoordinator::Custom(coordinator.clone()));
    for gid in 1..=2 {
        let previous = coordinator.cancellation.lock().unwrap().clone();
        assert!(!previous.is_cancelled());
        client.reset(ResetRequest::default()).await.unwrap();
        assert!(previous.is_cancelled());
        let readouts = client
            .decode(Outcomes {
                gid,
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(readouts.gid, gid);
    }
}

#[tokio::test]
async fn library_stats_follow_load_unload_and_reset() {
    let client = CoordinatorClient::Local(DynCoordinator::Custom(DummyCoordinator::new()));
    let library = bin::Library {
        gadget_types: vec![
            bin::GadgetType {
                gtype: 7,
                ..Default::default()
            },
            bin::GadgetType {
                gtype: 9,
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    client.load_library(library).await.unwrap();
    assert_eq!(client.memory_stats().await.unwrap().gadget_types, 2);
    client
        .unload(UnloadLibrary {
            gtype: vec![7],
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(client.memory_stats().await.unwrap().gadget_types, 1);
    client.reset(ResetRequest::default()).await.unwrap();
    assert_eq!(client.memory_stats().await.unwrap().gadget_types, 1);
    client
        .reset(ResetRequest {
            reset_library: true,
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(client.memory_stats().await.unwrap().gadget_types, 0);
}

#[tokio::test]
async fn execute_returns_the_requested_id_and_rejects_empty_instructions() {
    use bin::instruction::Create;
    let client = CoordinatorClient::Local(DynCoordinator::Custom(DummyCoordinator::new()));
    for (create, id) in [
        (
            Create::Gadget(bin::Gadget {
                gid: 1,
                ..Default::default()
            }),
            1,
        ),
        (
            Create::CheckModel(bin::CheckModel {
                cid: 2,
                ..Default::default()
            }),
            2,
        ),
        (
            Create::ErrorModel(bin::ErrorModel {
                eid: 3,
                ..Default::default()
            }),
            3,
        ),
    ] {
        let response = client.execute(bin::Instruction { create: Some(create) }).await.unwrap();
        assert_eq!(response.id, id);
    }
    let error = client.execute(bin::Instruction::default()).await.unwrap_err();
    assert_eq!(error.code(), tonic::Code::InvalidArgument);
}
