use super::*;
use crate::bin;
use crate::controller::ControllerClient;
use crate::controller::client::StaticClient;
use crate::controller::static_controller::StaticController;
use crate::coordinator::{CoordinatorClient, DynCoordinator, MockCoordinator};
use crate::server::{LocalServer, ServerConfigs};
use crate::util::BitVector;
use clap::Parser;
use prost::Message;
use std::sync::Arc;

async fn client(measured: bool, delay_ns: u64) -> (StaticDecoderClient, Arc<LocalServer>, tonic::transport::Endpoint) {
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
            client: ControllerClient::remote(endpoint.clone()).static_controller().await.unwrap(),
            schedule: if measured {
                vec![DeliveryBatch {
                    cumulative_count: 1,
                    completion: Duration::from_nanos(delay_ns),
                    completed_gadgets: None,
                }]
            } else {
                vec![]
            },
            lead: Duration::ZERO,
            last_latency_secs: 0.0,
        },
        server,
        endpoint,
    )
}

async fn local_client(measured: bool, completion: Duration) -> (StaticDecoderClient, Arc<MockCoordinator>) {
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
                    metadata: crate::simulator::program_timing::timing_metadata(
                        0,
                        u64::try_from((completion * u32::try_from(gid).unwrap()).as_nanos()).unwrap(),
                    ),
                    ..Default::default()
                })),
            })
            .collect(),
        ..Default::default()
    };
    let file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(file.path(), library.encode_to_vec()).unwrap();
    let controller = Arc::new(StaticController::new(serde_json::json!({"filepath": file.path()})));
    let mock = MockCoordinator::new();
    controller
        .start(CoordinatorClient::Local(DynCoordinator::Mock(Arc::clone(&mock))))
        .await;
    let client = StaticDecoderClient {
        client: StaticClient::Local(controller),
        schedule: (1..=2)
            .map(|index| DeliveryBatch {
                cumulative_count: usize::from(measured),
                completion: completion * u32::try_from(index).unwrap(),
                completed_gadgets: Some(index),
            })
            .collect(),
        lead: Duration::ZERO,
        last_latency_secs: 0.0,
    };
    (client, mock)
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
        shot: None,
    }
}

#[test]
fn equal_deadlines_share_delivery_without_losing_empty_gadget_boundaries() {
    let timing = crate::simulator::program_timing::ProgramTiming {
        cumulative_measurements: vec![0, 1, 1, 3],
        completions: vec![
            Duration::ZERO,
            Duration::from_nanos(10),
            Duration::from_nanos(10),
            Duration::from_nanos(20),
        ],
    };
    let batches = DeliveryBatch::from_program(&timing);
    assert_eq!(
        batches
            .iter()
            .map(|batch| (batch.cumulative_count, batch.completion, batch.completed_gadgets))
            .collect::<Vec<_>>(),
        vec![
            (0, Duration::ZERO, Some(1)),
            (1, Duration::from_nanos(10), Some(3)),
            (3, Duration::from_nanos(20), Some(4)),
        ],
    );
}

#[tokio::test]
async fn coalesced_delivery_returns_every_gadget_in_program_order() {
    let (mut client, _) = local_client(true, Duration::ZERO).await;
    client.schedule = DeliveryBatch::from_program(&crate::simulator::program_timing::ProgramTiming {
        cumulative_measurements: vec![1, 1],
        completions: vec![Duration::ZERO; 2],
    });
    client.initialize().await.unwrap();
    for _ in 0..2 {
        let readouts = client.decode(&sample(true)).await.unwrap();
        assert_eq!(readouts.iter().map(|readout| readout.gid).collect::<Vec<_>>(), vec![1, 2]);
        client.reset().await.unwrap();
    }
}

#[tokio::test]
async fn timed_static_rpc_waits_only_for_measurements_on_each_shot() {
    for measured in [false, true] {
        let (mut client, server, _) = client(measured, 10_000_000).await;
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
    let (mut client, server, _) = client(true, 1_000_000_000).await;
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
    let (mut client, server, _) = client(true, 0).await;
    let error = client.decode(&sample(false)).await.unwrap_err();
    assert!(error.to_string().contains("invalid chronological measurement schedule"));
    server.shutdown().await.unwrap();
}

#[cfg(feature = "stim")]
#[tokio::test]
async fn static_simulator_uses_only_standard_rpc_and_stim_measurement_deadlines() {
    for measured in [false, true] {
        let (_, server, endpoint) = client(measured, 0).await;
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
            "filepath": circuit.path(), "circuit_sampler": {"type": "stim"}, "shots": 2, "errors": 0, "strict_timing": true, "seed": 42,
        }));
        let (shutdown, receiver) = tokio::sync::oneshot::channel();
        let origin = Instant::now();
        tokio::time::timeout(
            Duration::from_secs(2),
            simulator.start(ControllerClient::remote(endpoint), shutdown),
        )
        .await
        .unwrap()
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
        client: ControllerClient::remote(endpoint).static_controller().await.unwrap(),
        schedule: vec![],
        lead: Duration::ZERO,
        last_latency_secs: 0.0,
    };
    client.initialize().await.unwrap();
    let readouts = client.decode(&sample(false)).await.unwrap();
    assert_eq!(readouts[0].readouts.as_ref().unwrap().data.len(), BYTES);
    stop.send(()).unwrap();
    server.await.unwrap();
}

#[tokio::test]
async fn timed_local_static_waits_for_terminal_gadgets_on_each_shot() {
    for measured in [false, true] {
        let (mut client, _) = local_client(measured, Duration::from_millis(10)).await;
        client.initialize().await.unwrap();
        for _ in 0..2 {
            let origin = Instant::now();
            let readouts = client.decode_at(&sample(measured), origin).await.unwrap();
            assert_eq!(readouts.len(), 2);
            assert!(origin.elapsed() >= Duration::from_millis(20));
            client.reset().await.unwrap();
        }
    }
}

#[cfg(feature = "stim")]
#[tokio::test]
async fn native_static_simulator_derives_timing_from_the_binary_program() {
    for measured in [false, true] {
        let (client, _) = local_client(measured, Duration::from_millis(10)).await;
        let controller = Arc::clone(client.client.local().unwrap());
        let circuit = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            circuit.path(),
            format!(
                "#!rhai\n# fn is_logical_error(shot, readouts, measurements) {{ false }}\n{}",
                if measured { "M[tag] 0\n" } else { "" }
            ),
        )
        .unwrap();
        let simulator = StaticSimulator::new(serde_json::json!({
            "filepath": circuit.path(), "circuit_sampler": {"type": "stim"}, "shots": 2, "errors": 0, "strict_timing": true, "seed": 42,
        }));
        let (shutdown, receiver) = tokio::sync::oneshot::channel();
        let origin = Instant::now();
        simulator
            .start(
                ControllerClient::Local(crate::controller::DynController::Static(controller)),
                shutdown,
            )
            .await
            .unwrap();
        receiver.await.unwrap();
        assert!(origin.elapsed() >= Duration::from_millis(40));
    }
}

#[tokio::test]
async fn a_registration_lead_executes_each_gadget_before_its_delivery() {
    let block = Duration::from_millis(200);
    for lead in [Duration::ZERO, block] {
        let (mut client, mock) = local_client(true, block).await;
        client.lead = lead;
        let start = Instant::now();
        let decoding = tokio::spawn(async move { client.decode_at(&sample(true), start).await });
        // Without a lead, the second gadget cannot execute before its delivery
        // at two blocks; with one, it executes a block earlier.
        let second_delivery = start + block * 2;
        let executed_before_delivery = loop {
            let executed = mock.state.read().await.gadgets.len();
            if Instant::now() >= second_delivery {
                break false;
            }
            if executed == 2 {
                break true;
            }
            tokio::time::sleep(block / 20).await;
        };
        assert_eq!(executed_before_delivery, lead > Duration::ZERO);
        decoding.await.unwrap().unwrap();
    }
}

#[tokio::test]
async fn registration_leads_execute_batches_at_their_due_times() {
    let block = Duration::from_millis(200);
    for (lead, executed_early) in [(Duration::ZERO, 0), (block, 1), (block * 2, 2)] {
        let (mut client, mock) = local_client(true, block).await;
        client.lead = lead;
        let start = Instant::now();
        let decoding = tokio::spawn(async move { client.decode_at(&sample(true), start).await });
        tokio::time::sleep_until((start + block / 2).into()).await;
        assert_eq!(mock.state.read().await.gadgets.len(), executed_early, "lead {lead:?}");
        decoding.await.unwrap().unwrap();
    }
}

#[tokio::test]
async fn remote_delivery_executes_leading_gadgets_without_measurements_when_the_shot_starts() {
    let library = bin::Library {
        gadget_types: vec![
            bin::GadgetType {
                gtype: 1,
                ..Default::default()
            },
            bin::GadgetType {
                gtype: 2,
                measurements: vec![bin::gadget_type::Measurement::default()],
                ..Default::default()
            },
        ],
        program: (1..=2)
            .map(|gid| bin::Instruction {
                create: Some(bin::instruction::Create::Gadget(bin::Gadget {
                    gid,
                    gtype: gid,
                    ..Default::default()
                })),
            })
            .collect(),
        ..Default::default()
    };
    let file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(file.path(), library.encode_to_vec()).unwrap();
    let controller = Arc::new(StaticController::new(serde_json::json!({"filepath": file.path()})));
    let mock = MockCoordinator::new();
    controller
        .start(CoordinatorClient::Local(DynCoordinator::Mock(Arc::clone(&mock))))
        .await;
    let incoming = tonic::transport::server::TcpIncoming::bind(([127, 0, 0, 1], 0).into()).unwrap();
    let endpoint = tonic::transport::Endpoint::from_shared(format!("http://{}", incoming.local_addr().unwrap())).unwrap();
    let (stop, stopped) = tokio::sync::oneshot::channel();
    let service =
        crate::controller::static_controller::static_controller_server::StaticControllerServer::from_arc(controller);
    let server = tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(service)
            .serve_with_incoming_shutdown(incoming, async {
                let _ = stopped.await;
            })
            .await
            .unwrap();
    });
    let delivery = Duration::from_millis(200);
    let mut client = StaticDecoderClient {
        client: ControllerClient::remote(endpoint).static_controller().await.unwrap(),
        schedule: vec![DeliveryBatch {
            cumulative_count: 1,
            completion: delivery,
            completed_gadgets: None,
        }],
        lead: Duration::ZERO,
        last_latency_secs: 0.0,
    };
    let start = Instant::now();
    let decoding = tokio::spawn(async move { client.decode_at(&sample(true), start).await });
    tokio::time::sleep_until((start + delivery / 2).into()).await;
    assert_eq!(mock.state.read().await.gadgets.len(), 1);
    decoding.await.unwrap().unwrap();
    stop.send(()).unwrap();
    server.await.unwrap();
}

#[tokio::test]
async fn timed_delivery_slices_measurements_and_loss_flags_per_batch() {
    use crate::controller::static_controller::{BatchReadouts, static_controller_server};
    use tonic::{Request, Response, Status};

    #[derive(Clone, Default)]
    struct Recorder(Arc<std::sync::Mutex<Vec<coordinator::Outcomes>>>);

    #[tonic::async_trait]
    impl static_controller_server::StaticController for Recorder {
        async fn decode(&self, _: Request<coordinator::Outcomes>) -> Result<Response<coordinator::Readouts>, Status> {
            Err(Status::unimplemented("test requires per-gadget readouts"))
        }

        async fn decode_gadgets(&self, request: Request<coordinator::Outcomes>) -> Result<Response<BatchReadouts>, Status> {
            self.0.lock().unwrap().push(request.into_inner());
            Ok(Response::new(BatchReadouts::default()))
        }

        async fn reset(&self, _: Request<()>) -> Result<Response<()>, Status> {
            Ok(Response::new(()))
        }
    }

    let recorder = Recorder::default();
    let incoming = tonic::transport::server::TcpIncoming::bind(([127, 0, 0, 1], 0).into()).unwrap();
    let endpoint = tonic::transport::Endpoint::from_shared(format!("http://{}", incoming.local_addr().unwrap())).unwrap();
    let (stop, stopped) = tokio::sync::oneshot::channel();
    let service = static_controller_server::StaticControllerServer::new(recorder.clone());
    let server = tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(service)
            .serve_with_incoming_shutdown(incoming, async {
                let _ = stopped.await;
            })
            .await
            .unwrap();
    });
    let mut client = StaticDecoderClient {
        client: ControllerClient::remote(endpoint).static_controller().await.unwrap(),
        schedule: [(1, Duration::ZERO), (3, Duration::from_millis(1))]
            .into_iter()
            .map(|(cumulative_count, completion)| DeliveryBatch {
                cumulative_count,
                completion,
                completed_gadgets: None,
            })
            .collect(),
        lead: Duration::ZERO,
        last_latency_secs: 0.0,
    };
    let measurements = BitVector {
        size: 3,
        data: vec![0b011],
    };
    let loss_mask = BitVector {
        size: 3,
        data: vec![0b110],
    };
    let lossy = ErrorSet {
        measurements: measurements.clone(),
        loss_mask: Some(loss_mask.clone()),
        errors: vec![],
        shot: None,
    };
    client.decode(&lossy).await.unwrap();
    let slice = crate::misc::bit_vector::slice;
    assert_eq!(
        recorder
            .0
            .lock()
            .unwrap()
            .iter()
            .map(|outcomes| (outcomes.outcomes.clone(), outcomes.loss_mask.clone()))
            .collect::<Vec<_>>(),
        vec![
            (Some(slice(&measurements, 0, 1)), Some(slice(&loss_mask, 0, 1))),
            (Some(slice(&measurements, 1, 2)), Some(slice(&loss_mask, 1, 2))),
        ],
    );
    stop.send(()).unwrap();
    server.await.unwrap();
}

#[test]
fn registration_leads_need_strict_timing_and_a_valid_duration() {
    let config = |lead: f64, strict_timing: bool| -> StaticSimulatorConfig {
        let mut config: StaticSimulatorConfig = serde_json::from_value(serde_json::json!({
            "filepath": "circuit.stim",
            "strict_timing": strict_timing,
        }))
        .unwrap();
        config.registration_lead_seconds = Some(lead);
        config
    };
    assert!(config(0.0, true).validate_registration_timing().is_ok());
    assert!(config(0.14, true).validate_registration_timing().is_ok());
    assert_eq!(
        config(0.14, false).validate_registration_timing(),
        Err("registration_lead_seconds requires strict_timing")
    );
    for invalid in [-1.0, f64::NAN, f64::INFINITY, 1e300] {
        assert_eq!(
            config(invalid, true).validate_registration_timing(),
            Err("registration_lead_seconds must be finite and nonnegative")
        );
    }
    let mut unset = config(0.0, false);
    unset.registration_lead_seconds = None;
    assert!(unset.validate_registration_timing().is_ok());
}

#[test]
fn replay_schedule_windows_must_be_powers_of_two() {
    let config = |window: usize| -> StaticSimulatorConfig {
        serde_json::from_value(serde_json::json!({
            "samples_filepath": "samples.b8",
            "strict_timing": true,
            "schedule_window": window,
        }))
        .unwrap()
    };
    assert!(config(1 << 28).validate_replay().is_ok());
    assert_eq!(
        config(3 << 20).validate_replay(),
        Err("schedule_window must be a power of two")
    );
    let default: StaticSimulatorConfig =
        serde_json::from_value(serde_json::json!({"samples_filepath": "samples.b8", "strict_timing": true})).unwrap();
    assert_eq!(default.schedule_window, 1 << 20);
}

#[test]
fn replay_settings_need_samples_and_strict_timing() {
    let validate = |config: serde_json::Value| {
        serde_json::from_value::<StaticSimulatorConfig>(config)
            .unwrap()
            .validate_replay()
    };
    let replay = serde_json::json!({"samples_filepath": "samples.b8", "strict_timing": true});
    let with = |key: &str, value: serde_json::Value| {
        let mut config = replay.clone();
        config[key] = value;
        config
    };
    assert_eq!(
        validate(with("latency_series_readouts", 0.into())),
        Err("latency_series_readouts must be positive")
    );
    assert_eq!(
        validate(with("filepath", "circuit.stim".into())),
        Err("set either filepath or samples_filepath, not both")
    );
    assert_eq!(
        validate(with("strict_timing", false.into())),
        Err("samples_filepath replays at the program's timing and requires strict_timing")
    );
    assert_eq!(
        validate(with("registration_lead_seconds", (-1.0).into())),
        Err("registration_lead_seconds must be finite and nonnegative")
    );
    assert_eq!(
        validate(with("circuit_sampler", serde_json::json!({"type": "stim"}))),
        Err("circuit_sampler applies only to sampling filepath")
    );
    assert!(
        serde_json::from_value::<StaticSimulatorConfig>(
            serde_json::json!({"filepath": "circuit.stim", "circuit_sampler": {"type": "stim", "batch_size": 8}})
        )
        .is_err()
    );
    #[cfg(feature = "python")]
    assert_eq!(
        validate(with("python_sampler", serde_json::json!({"sampler": "@b8_sampler"}))),
        Err("set either python_sampler or samples_filepath, not both")
    );
    for (key, value) in [
        ("warmup_shots", serde_json::json!(1)),
        ("output", serde_json::json!("summary.json")),
        ("latency_series", serde_json::json!("series.jsonl")),
    ] {
        assert!(validate(with(key, value.clone())).is_ok());
        assert_eq!(
            validate(serde_json::json!({"filepath": "circuit.stim", key: value})),
            Err("warmup_shots, output, and latency_series require samples_filepath")
        );
    }
    assert!(validate(serde_json::json!({"filepath": "circuit.stim"})).is_ok());
}
