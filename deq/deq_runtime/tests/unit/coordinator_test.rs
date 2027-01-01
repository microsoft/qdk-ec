//! Unit tests for the shared coordinator protocol helpers.

use super::*;
use futures_util::StreamExt as _;

#[tokio::test]
async fn batch_error_releases_pending_decodes_and_terminates_the_stream() {
    let coordinator = Arc::new(());
    let owner = Arc::downgrade(&coordinator);
    let mut replies = decode_each(
        &owner,
        OutcomesBatch {
            outcomes: (1..=3)
                .map(|gid| Outcomes {
                    gid,
                    ..Default::default()
                })
                .collect(),
        },
        |held, outcomes| async move {
            let _held = held;
            match outcomes.gid {
                1 => Ok(tonic::Response::new(Readouts {
                    gid: 1,
                    ..Default::default()
                })),
                2 => Err(Status::invalid_argument("bad gadget")),
                _ => std::future::pending().await,
            }
        },
    )
    .unwrap()
    .into_inner();
    drop(coordinator);
    assert_eq!(replies.next().await.unwrap().unwrap().gid, 1);
    assert_eq!(
        replies.next().await.unwrap().unwrap_err().code(),
        tonic::Code::InvalidArgument
    );
    assert!(owner.upgrade().is_none(), "error retained pending decodes");
    assert!(replies.next().await.is_none());
}

#[tokio::test]
async fn decode_batch_streams_each_gadget_as_it_finishes() {
    let coordinator = Arc::new(());
    let batch = OutcomesBatch {
        outcomes: vec![
            Outcomes {
                gid: 1,
                ..Default::default()
            },
            Outcomes {
                gid: 2,
                ..Default::default()
            },
        ],
    };
    let owner = Arc::downgrade(&coordinator);
    let mut readouts = decode_each(&owner, batch, |held, outcomes| async move {
        let _held = held;
        if outcomes.gid == 2 {
            std::future::pending::<()>().await;
        }
        Ok(tonic::Response::new(Readouts {
            gid: outcomes.gid,
            ..Default::default()
        }))
    })
    .unwrap()
    .into_inner();
    let first = tokio::time::timeout(std::time::Duration::from_secs(5), readouts.next())
        .await
        .expect("a finished gadget must not wait for the rest of its batch");
    assert_eq!(first.unwrap().unwrap().gid, 1);
    drop(coordinator);
    assert!(owner.upgrade().is_some());
    drop(readouts);
    assert!(owner.upgrade().is_none());
}

#[tokio::test]
async fn execute_batch_stops_at_the_first_error_without_rolling_back_earlier_instructions() {
    use coordinator_server::Coordinator as _;
    let mock = MockCoordinator::new();
    mock.load_library(Request::new(bin::Library {
        gadget_types: vec![bin::GadgetType {
            gtype: 1,
            ..Default::default()
        }],
        ..Default::default()
    }))
    .await
    .unwrap();
    mock.state.write().await.error_model_error = Some(Status::invalid_argument("rejected model"));
    let gadget = |gid| bin::Instruction {
        create: Some(bin::instruction::Create::Gadget(bin::Gadget {
            gid,
            gtype: 1,
            ..Default::default()
        })),
    };
    let error = CoordinatorClient::Local(DynCoordinator::Mock(Arc::clone(&mock)))
        .execute_batch(vec![
            gadget(1),
            bin::Instruction {
                create: Some(bin::instruction::Create::ErrorModel(bin::ErrorModel::default())),
            },
            gadget(2),
        ])
        .await
        .unwrap_err();
    assert_eq!(error.code(), tonic::Code::InvalidArgument);
    assert_eq!(mock.state.read().await.instructions, vec![gadget(1)]);
}

#[tokio::test]
async fn existing_coordinators_support_batched_execution_and_decoding() {
    let library = crate::jit::static_jit_compile(crate::jit::JitLibrary {
        gadget_types: vec![crate::jit::JitGadgetType {
            base: Some(bin::GadgetType {
                gtype: 1,
                measurements: vec![bin::gadget_type::Measurement::default()],
                correction_propagation: Some(crate::misc::bit_matrix::zeros(0, 1)),
                readout_propagation: Some(crate::misc::bit_matrix::zeros(0, 1)),
                logical_correction: Some(crate::misc::bit_matrix::zeros(0, 0)),
                physical_correction: Some(crate::misc::bit_matrix::zeros(0, 1)),
                ..Default::default()
            }),
            ..Default::default()
        }],
        program: vec![crate::jit::JitInstruction {
            gadget: Some(bin::Gadget {
                gtype: 1,
                gid: 1,
                ..Default::default()
            }),
            ..Default::default()
        }],
        ..Default::default()
    })
    .await;
    for kind in [CoordinatorType::Naive, CoordinatorType::Monolithic, CoordinatorType::Window] {
        let client = CoordinatorClient::Local(kind.create(
            serde_json::json!({}),
            crate::decoder::DynDecoder::Mock(Arc::new(crate::decoder::MockDecoder::new())),
        ));
        client.load_library(library.clone()).await.unwrap();
        let ids = client.execute_batch(library.program.clone()).await.unwrap();
        assert_eq!(ids.len(), library.program.len());
        let mut responses = client
            .decode_batch(vec![Outcomes {
                gid: ids[0],
                outcomes: Some(crate::util::BitVector { size: 1, data: vec![0] }),
                ..Default::default()
            }])
            .await;
        let reply = tokio::time::timeout(std::time::Duration::from_secs(5), responses.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(reply.gid, ids[0]);
        assert!(responses.next().await.is_none());
    }
}

#[cfg(feature = "cli")]
#[tokio::test]
async fn batch_protocol_round_trips_over_grpc() {
    use clap::Parser;
    let server = crate::server::ServerConfigs::try_parse_from([
        "server",
        "--coordinator",
        "naive",
        "--coordinator-config",
        "{\"disable_random_readouts\":true}",
    ])
    .unwrap()
    .build_local()
    .await;
    let endpoint = server.bind_grpc("127.0.0.1:0".parse().unwrap()).await.unwrap();
    let client = CoordinatorClient::from_endpoint(Endpoint::from_shared(endpoint).unwrap()).await;
    client
        .load_library(bin::Library {
            gadget_types: vec![bin::GadgetType {
                gtype: 1,
                ..Default::default()
            }],
            ..Default::default()
        })
        .await
        .unwrap();
    let ids = client
        .execute_batch(
            (1..=2)
                .map(|gid| bin::Instruction {
                    create: Some(bin::instruction::Create::Gadget(bin::Gadget {
                        gid,
                        gtype: 1,
                        ..Default::default()
                    })),
                })
                .collect(),
        )
        .await
        .unwrap();
    let mut replies = client
        .decode_batch(
            ids.iter()
                .map(|&gid| Outcomes {
                    gid,
                    outcomes: Some(crate::util::BitVector::default()),
                    ..Default::default()
                })
                .collect(),
        )
        .await;
    let mut received = Vec::new();
    while let Some(reply) = replies.next().await {
        let reply = reply.unwrap();
        assert_eq!(reply.latest_input_gid, 0);
        received.push(reply.gid);
    }
    received.sort_unstable();
    assert_eq!(received, ids);
    server.shutdown().await.unwrap();
}

#[cfg(feature = "cli")]
#[tokio::test]
async fn local_and_grpc_batch_errors_are_terminal() {
    use clap::Parser;
    let server = crate::server::ServerConfigs::try_parse_from(["server", "--coordinator", "naive"])
        .unwrap()
        .build_local()
        .await;
    let url = server.bind_grpc("127.0.0.1:0".parse().unwrap()).await.unwrap();
    let local = server.coordinator_client();
    local
        .load_library(bin::Library {
            gadget_types: vec![bin::GadgetType {
                gtype: 1,
                ..Default::default()
            }],
            ..Default::default()
        })
        .await
        .unwrap();
    let remote = CoordinatorClient::from_endpoint(Endpoint::from_shared(url).unwrap()).await;
    for client in [local, remote] {
        client.reset(ResetRequest::default()).await.unwrap();
        client
            .execute_batch(vec![bin::Instruction {
                create: Some(bin::instruction::Create::Gadget(bin::Gadget {
                    gid: 1,
                    gtype: 1,
                    ..Default::default()
                })),
            }])
            .await
            .unwrap();
        let mut replies = client
            .decode_batch(
                [999, 1]
                    .into_iter()
                    .map(|gid| Outcomes {
                        gid,
                        outcomes: Some(crate::util::BitVector::default()),
                        ..Default::default()
                    })
                    .collect(),
            )
            .await;
        assert_eq!(replies.next().await.unwrap().unwrap_err().code(), tonic::Code::NotFound);
        assert!(replies.next().await.is_none());
    }
    server.shutdown().await.unwrap();
}

#[test]
fn every_listed_coordinator_name_parses_to_a_distinct_type() {
    use crate::controller::ParseByName;
    let names = CoordinatorType::variant_names();
    assert_eq!(names, ["naive", "monolithic", "window", "block"]);
    let parsed: Vec<_> = names.iter().map(|name| CoordinatorType::from_name(name)).collect();
    assert_eq!(
        parsed,
        [
            Some(CoordinatorType::Naive),
            Some(CoordinatorType::Monolithic),
            Some(CoordinatorType::Window),
            Some(CoordinatorType::Block),
        ]
    );
    assert_eq!(CoordinatorType::from_name("blocks"), None);
}

#[cfg(feature = "cli")]
#[test]
fn configuration_help_describes_every_coordinator() {
    let help = CoordinatorType::config_help();
    for name in ["Naive", "Monolithic", "Window", "Block"] {
        assert!(help.contains(&format!("{name}CoordinatorConfig:")), "missing {name}");
    }
    assert!(help.contains("slots"));
}

#[cfg(any(feature = "cli", feature = "simulator"))]
#[test]
fn gathered_readouts_are_uncorrected_if_any_gadget_is() {
    let gadget = |uncorrected| Readouts {
        readouts: Some(crate::util::BitVector::default()),
        uncorrected,
        ..Default::default()
    };
    for (gadgets, expected) in [(vec![false, false], false), (vec![false, true, false], true)] {
        let gadgets: Vec<_> = gadgets.into_iter().map(gadget).collect();
        assert_eq!(Readouts::gather(&gadgets).unwrap().uncorrected, expected);
    }
}
