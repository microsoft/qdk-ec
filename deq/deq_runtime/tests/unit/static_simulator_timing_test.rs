use super::*;
use crate::bin;
use crate::server::{LocalServer, ServerConfigs};
use crate::util::BitVector;
use clap::Parser;
use prost::Message;
use std::sync::Arc;

async fn client(measured: bool, delay_ns: u64) -> (StaticDecoderClient, Arc<LocalServer>) {
    let library = bin::Library {
        gadget_types: vec![
            bin::GadgetType {
                gtype: 1,
                measurements: vec![bin::gadget_type::Measurement::default(); usize::from(measured)],
                ..Default::default()
            },
            bin::GadgetType {
                gtype: 2,
                ..Default::default()
            },
        ],
        program: (1..=2)
            .map(|gid| bin::Instruction {
                create: Some(bin::instruction::Create::Gadget(bin::Gadget {
                    gid,
                    gtype: gid,
                    metadata: crate::simulator::program_timing::timing_metadata(0, 3_600_000_000_000),
                    ..Default::default()
                })),
            })
            .collect(),
        ..Default::default()
    };
    let file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(file.path(), library.encode_to_vec()).unwrap();
    let config = serde_json::json!({"filepath": file.path()}).to_string();
    let server = ServerConfigs::try_parse_from([
        "server",
        "--coordinator",
        "naive",
        "--controller",
        "static",
        "--controller-config",
        &config,
    ])
    .unwrap()
    .build_local()
    .await;
    let endpoint =
        tonic::transport::Endpoint::from_shared(server.bind_grpc(([127, 0, 0, 1], 0).into()).await.unwrap()).unwrap();
    (
        StaticDecoderClient {
            client: None,
            endpoint,
            schedule: if measured {
                vec![DelayBatch {
                    cumulative_count: 1,
                    delay_ns,
                }]
            } else {
                vec![]
            },
            last_latency_secs: 0.0,
        },
        server,
    )
}

fn sample(measured: bool) -> ErrorSet {
    ErrorSet {
        measurements: if measured {
            BitVector { size: 1, data: vec![0] }
        } else {
            BitVector::default()
        },
        loss_mask: None,
        errors: vec![],
    }
}

#[tokio::test]
async fn timed_static_rpc_waits_only_for_measurements_on_each_shot() {
    for measured in [false, true] {
        let (mut client, server) = client(measured, 10_000_000).await;
        client.initialize().await.unwrap();
        for _ in 0..2 {
            let origin = Instant::now();
            let readouts = tokio::time::timeout(Duration::from_secs(2), client.decode_at(&sample(measured), origin))
                .await
                .unwrap()
                .unwrap();
            assert_eq!(readouts.iter().map(|readout| readout.gid).collect::<Vec<_>>(), vec![1, 2]);
            if measured {
                assert!(origin.elapsed() >= Duration::from_millis(10));
            }
            client.reset().await.unwrap();
        }
        server.shutdown().await.unwrap();
    }
}

#[tokio::test]
async fn timed_static_rpc_uses_shared_origin_without_extra_per_call_delays() {
    let (mut client, server) = client(true, 1_000_000_000).await;
    client.initialize().await.unwrap();
    let origin = Instant::now() - Duration::from_secs(3);
    let readouts = tokio::time::timeout(Duration::from_millis(500), client.decode_at(&sample(true), origin))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(readouts.len(), 2);
    server.shutdown().await.unwrap();
}

#[tokio::test]
async fn timed_static_rejects_truncated_samples_instead_of_clamping_schedule() {
    let (mut client, server) = client(true, 0).await;
    let error = client.decode(&sample(false)).await.unwrap_err();
    assert!(error.to_string().contains("invalid chronological measurement schedule"));
    server.shutdown().await.unwrap();
}

#[tokio::test]
async fn static_simulator_uses_only_standard_rpc_and_stim_measurement_deadlines() {
    for measured in [false, true] {
        let (client, server) = client(measured, 0).await;
        let circuit = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            circuit.path(),
            format!(
                "#!rhai\n# fn is_logical_error(shot, readouts, measurements) {{ false }}\n\n{}#!delay 3600\n",
                if measured { "#!delay 0.01\nM[tag] 0\n" } else { "" },
            ),
        )
        .unwrap();
        let simulator = StaticSimulator::new(serde_json::json!({
            "filepath": circuit.path(), "shots": 2, "errors": 0, "strict_timing": true, "seed": 42,
        }));
        let (shutdown, receiver) = tokio::sync::oneshot::channel();
        let origin = Instant::now();
        tokio::time::timeout(Duration::from_secs(2), simulator.start(client.endpoint, shutdown))
            .await
            .unwrap();
        receiver.await.unwrap();
        if measured {
            assert!(origin.elapsed() >= Duration::from_millis(20));
        }
        server.shutdown().await.unwrap();
    }
}

#[tokio::test]
async fn standard_rpc_accepts_readouts_larger_than_the_default_message_limit() {
    use crate::controller::static_controller::{BatchReadouts, static_controller_server};
    use tonic::{Request, Response, Status};

    const BYTES: usize = 4 * 1024 * 1024 + 1;
    struct LargeReadouts;

    #[tonic::async_trait]
    impl static_controller_server::StaticController for LargeReadouts {
        async fn decode(&self, _: Request<coordinator::Outcomes>) -> Result<Response<coordinator::Readouts>, Status> {
            Err(Status::unimplemented("test requires per-gadget readouts"))
        }

        async fn decode_gadgets(&self, _: Request<coordinator::Outcomes>) -> Result<Response<BatchReadouts>, Status> {
            Ok(Response::new(BatchReadouts {
                readouts: vec![coordinator::Readouts {
                    gid: 1,
                    readouts: Some(BitVector {
                        size: (BYTES * 8) as u64,
                        data: vec![0; BYTES],
                    }),
                    ..Default::default()
                }],
            }))
        }

        async fn reset(&self, _: Request<()>) -> Result<Response<()>, Status> {
            Ok(Response::new(()))
        }
    }

    let incoming = tonic::transport::server::TcpIncoming::bind(([127, 0, 0, 1], 0).into()).unwrap();
    let endpoint = tonic::transport::Endpoint::from_shared(format!("http://{}", incoming.local_addr().unwrap())).unwrap();
    let (stop, stopped) = tokio::sync::oneshot::channel();
    let server = tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(static_controller_server::StaticControllerServer::new(LargeReadouts))
            .serve_with_incoming_shutdown(incoming, async {
                let _ = stopped.await;
            })
            .await
            .unwrap();
    });
    let mut client = StaticDecoderClient {
        client: None,
        endpoint,
        schedule: vec![],
        last_latency_secs: 0.0,
    };
    client.initialize().await.unwrap();
    let readouts = client.decode(&sample(false)).await.unwrap();
    assert_eq!(readouts[0].readouts.as_ref().unwrap().data.len(), BYTES);
    stop.send(()).unwrap();
    server.await.unwrap();
}
