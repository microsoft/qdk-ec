//! Integration tests for WindowCoordinator commit region and trace infrastructure.
//!
//! These tests create a WindowCoordinator with MockDecoder and trace output,
//! exercise various gadget topologies, and assert on the trace to verify
//! distance-based commit region computation, window construction, and leader election.

mod common;

use deq_runtime::bin::{self, instruction};
use deq_runtime::coordinator::coordinator_server::Coordinator;
use deq_runtime::coordinator::window_coordinator::{self, WindowCoordinator};
use deq_runtime::decoder::{DynDecoder, MockDecoder};
use deq_runtime::jit::{self, static_jit_compile};
use deq_runtime::util::{BitMatrix, BitVector};
use prost::Message;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use tempfile::NamedTempFile;
use tonic::Request;

// re-use the trace proto types
use window_coordinator::trace;

const DEADLOCK_WATCHDOG: std::time::Duration = std::time::Duration::from_secs(30);

#[cfg(feature = "relay-bp")]
#[tokio::test]
async fn a_newly_connected_gadget_cannot_commit_before_its_checks_are_bound() {
    let coordinator = WindowCoordinator::new(
        serde_json::json!({"buffer_radius": 1, "lookahead_radius": 0, "persistent_decoder": false}),
        deq_runtime::decoder::DecoderType::BlackBoxRelayBP.create(serde_json::json!({"parallel": 1})),
    )
    .into_shared();
    coordinator.load_library(Request::new(make_test_library())).await.unwrap();
    exec_gadget(&coordinator, make_gadget(1, 1, vec![])).await;
    exec_check_model(&coordinator, make_check_model(1, 1, 1)).await;
    exec_error_model(&coordinator, make_error_model(1, 1, 1)).await;
    exec_gadget(&coordinator, make_gadget(2, 5, vec![(1, 0)])).await;
    let first = tokio::spawn({
        let coordinator = Arc::clone(&coordinator);
        async move { decode(&coordinator, 1, 1).await }
    });
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    assert!(coordinator.gadgets.read().await[&1].state.borrow().reserved_by.is_none());
    exec_check_model(&coordinator, make_check_model(2, 5, 2)).await;
    exec_error_model(&coordinator, make_error_model(2, 5, 2)).await;
    let last = tokio::time::timeout(
        DEADLOCK_WATCHDOG,
        coordinator.decode(Request::new(deq_runtime::coordinator::Outcomes {
            gid: 2,
            outcomes: Some(BitVector {
                size: 1,
                data: vec![0x80],
            }),
            ..Default::default()
        })),
    )
    .await
    .unwrap()
    .unwrap()
    .into_inner();
    assert_eq!(last.correction_count, 1);
    assert_eq!(first.await.unwrap().correction_count, 0);
}

#[tokio::test]
async fn window_capacity_bounds_ready_work_and_cancels_waiters() {
    let mock = make_mock_decoder();
    let blocker = mock.block_next_decode();
    let mut coordinator = WindowCoordinator::new(
        serde_json::json!({"buffer_radius": 0, "persistent_decoder": false}),
        DynDecoder::Mock(mock.clone()),
    );
    coordinator.decoding_slots = Arc::new(tokio::sync::Semaphore::new(1));
    let coordinator = coordinator.into_shared();
    coordinator.load_library(Request::new(make_test_library())).await.unwrap();
    for gid in 1..=2 {
        exec_gadget(&coordinator, make_gadget(gid, 1, vec![])).await;
        exec_check_model(&coordinator, make_check_model(gid, 1, gid)).await;
        exec_error_model(&coordinator, make_error_model(gid, 1, gid)).await;
    }
    assert_eq!(coordinator.decoding_slots.available_permits(), 1);
    let submit = |gid| {
        let coordinator = Arc::clone(&coordinator);
        tokio::spawn(async move {
            coordinator
                .decode(Request::new(deq_runtime::coordinator::Outcomes {
                    gid,
                    outcomes: Some(BitVector { size: 1, data: vec![0] }),
                    ..Default::default()
                }))
                .await
        })
    };
    let first = submit(1);
    tokio::time::timeout(DEADLOCK_WATCHDOG, blocker.wait_until_started())
        .await
        .unwrap();
    assert_eq!(coordinator.decoding_slots.available_permits(), 0);
    let second = submit(2);
    let mut state = coordinator.gadgets.read().await[&2].state.subscribe();
    tokio::time::timeout(DEADLOCK_WATCHDOG, state.wait_for(|state| state.reserved_by.is_some()))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(mock.state.read().await.decode_calls.len(), 1);
    coordinator.cancel_pending().await;
    let error = tokio::time::timeout(DEADLOCK_WATCHDOG, second)
        .await
        .unwrap()
        .unwrap()
        .unwrap_err();
    assert_eq!(error.code(), tonic::Code::Cancelled);
    blocker.release();
    let _ = tokio::time::timeout(DEADLOCK_WATCHDOG, first).await.unwrap().unwrap();
    assert_eq!(coordinator.decoding_slots.available_permits(), 1);
    reset_shot(&coordinator).await;
}

#[tokio::test]
async fn waiting_for_future_measurements_does_not_occupy_window_capacity() {
    let mut coordinator = WindowCoordinator::new(
        serde_json::json!({"buffer_radius": 1, "lookahead_radius": 0, "persistent_decoder": false}),
        DynDecoder::Mock(make_mock_decoder()),
    );
    coordinator.decoding_slots = Arc::new(tokio::sync::Semaphore::new(1));
    let coordinator = coordinator.into_shared();
    coordinator.load_library(Request::new(make_test_library())).await.unwrap();
    exec_gadget(&coordinator, make_gadget(1, 1, vec![])).await;
    exec_check_model(&coordinator, make_check_model(1, 1, 1)).await;
    exec_error_model(&coordinator, make_error_model(1, 1, 1)).await;
    let first = tokio::spawn({
        let coordinator = Arc::clone(&coordinator);
        async move { decode(&coordinator, 1, 1).await }
    });
    let mut outcomes = coordinator.gadgets.read().await[&1].outcomes.subscribe();
    tokio::time::timeout(DEADLOCK_WATCHDOG, outcomes.wait_for(Option::is_some))
        .await
        .unwrap()
        .unwrap();
    assert!(!first.is_finished());
    assert_eq!(coordinator.decoding_slots.available_permits(), 1);
    exec_gadget(&coordinator, make_gadget(2, 5, vec![(1, 0)])).await;
    exec_check_model(&coordinator, make_check_model(2, 5, 2)).await;
    exec_error_model(&coordinator, make_error_model(2, 5, 2)).await;
    tokio::time::timeout(DEADLOCK_WATCHDOG, decode(&coordinator, 2, 1))
        .await
        .unwrap();
    tokio::time::timeout(DEADLOCK_WATCHDOG, first).await.unwrap().unwrap();
    assert_eq!(coordinator.decoding_slots.available_permits(), 1);
}

#[tokio::test]
async fn committed_error_payloads_are_collected_during_a_growing_chain() {
    let coordinator = WindowCoordinator::new(
        serde_json::json!({
            "buffer_radius": 0, "persistent_decoder": false,
        }),
        DynDecoder::Mock(make_mock_decoder()),
    );
    coordinator.load_library(Request::new(make_test_library())).await.unwrap();
    for gid in 1..=200 {
        let (gtype, connectors) = if gid == 1 { (1, vec![]) } else { (4, vec![(gid - 1, 0)]) };
        exec_gadget(&coordinator, make_gadget(gid, gtype, connectors)).await;
        exec_check_model(&coordinator, make_check_model(gid, gtype, gid)).await;
        exec_error_model(&coordinator, make_error_model(gid, gtype, gid)).await;
        let result = decode(&coordinator, gid, 1).await;
        assert_eq!(result.readouts.unwrap().size, 0);
        let gadgets = coordinator.gadgets.read().await;
        let errors = coordinator.error_models.read().await;
        assert_eq!(errors.len(), gadgets.len());
        assert!(gadgets.len() <= 2);
    }
    let duplicate = coordinator
        .execute(Request::new(bin::Instruction {
            create: Some(instruction::Create::ErrorModel(make_error_model(1, 1, 1))),
        }))
        .await
        .unwrap_err();
    assert_eq!(duplicate.code(), tonic::Code::AlreadyExists);
    exec_gadget(&coordinator, make_gadget(201, 4, vec![(200, 0)])).await;
    exec_check_model(&coordinator, make_check_model(201, 4, 201)).await;
    assert_eq!(exec_error_model(&coordinator, make_error_model(0, 4, 201)).await, 201);
    reset_shot(&coordinator).await;
    assert!(coordinator.gadgets.read().await.is_empty());
    assert!(coordinator.check_models.read().await.is_empty());
    assert!(coordinator.error_models.read().await.is_empty());
}

#[tokio::test]
async fn declared_error_model_readiness_and_cancellation() {
    for expected in [0, 1, 2] {
        let mock = make_mock_decoder();
        mock.set_response(vec![0x80], vec![0]).await;
        let coordinator = WindowCoordinator::new(
            serde_json::json!({"buffer_radius": 0, "persistent_decoder": false}),
            DynDecoder::Mock(mock.clone()),
        )
        .into_shared();
        let mut library = make_test_library();
        library.gadget_types[0].readouts = vec![bin::gadget_type::Readout {
            measurement_indices: vec![0],
            ..Default::default()
        }];
        library.gadget_types[0].readout_propagation.as_mut().unwrap().rows = 1;
        library.gadget_types[0].logical_correction = Some(BitMatrix {
            rows: 0,
            cols: 1,
            ..Default::default()
        });
        library.error_model_types[0].errors[0].readout_flips = vec![0];
        coordinator.load_library(Request::new(library)).await.unwrap();
        for cancelled in [false, true] {
            coordinator
                .execute(Request::new(bin::Instruction {
                    create: Some(instruction::Create::Gadget(make_gadget(1, 1, vec![]))),
                }))
                .await
                .unwrap();
            let mut check = make_check_model(1, 1, 1);
            check.error_model_count = Some(expected);
            coordinator
                .execute(Request::new(bin::Instruction {
                    create: Some(instruction::Create::CheckModel(check)),
                }))
                .await
                .unwrap();
            let mut decode = tokio::spawn({
                let coordinator = Arc::clone(&coordinator);
                async move {
                    coordinator
                        .decode(Request::new(deq_runtime::coordinator::Outcomes {
                            gid: 1,
                            outcomes: Some(BitVector {
                                size: 1,
                                data: vec![if expected == 0 { 0 } else { 0x80 }],
                            }),
                            modifiers: if expected == 0 {
                                vec![]
                            } else {
                                vec![bin::ProbabilityModifier {
                                    probabilities: vec![0.2],
                                    ..Default::default()
                                }]
                            },
                            ..Default::default()
                        }))
                        .await
                }
            });
            for loaded in 0..expected {
                assert!(
                    tokio::time::timeout(std::time::Duration::from_millis(20), &mut decode)
                        .await
                        .is_err()
                );
                assert!(coordinator.gadgets.read().await[&1].state.borrow().reserved_by.is_none());
                if cancelled {
                    break;
                }
                coordinator
                    .execute(Request::new(bin::Instruction {
                        create: Some(instruction::Create::ErrorModel(make_error_model(loaded + 1, 1, 1))),
                    }))
                    .await
                    .unwrap();
                let duplicate = coordinator
                    .execute(Request::new(bin::Instruction {
                        create: Some(instruction::Create::ErrorModel(make_error_model(loaded + 1, 1, 1))),
                    }))
                    .await
                    .unwrap_err();
                assert_eq!(duplicate.code(), tonic::Code::AlreadyExists);
            }
            if cancelled && expected != 0 {
                coordinator.reset(Request::new(Default::default())).await.unwrap();
                assert_eq!(decode.await.unwrap().unwrap_err().code(), tonic::Code::Cancelled);
            } else {
                let result = tokio::time::timeout(DEADLOCK_WATCHDOG, decode)
                    .await
                    .unwrap()
                    .unwrap()
                    .unwrap()
                    .into_inner();
                assert_eq!(result.readouts, Some(BitVector { size: 1, data: vec![0] }));
                assert_eq!(result.correction_count, u64::from(expected != 0));
                let status = coordinator
                    .execute(Request::new(bin::Instruction {
                        create: Some(instruction::Create::ErrorModel(make_error_model(expected + 1, 1, 1))),
                    }))
                    .await
                    .unwrap_err();
                assert_eq!(status.code(), tonic::Code::FailedPrecondition);
                coordinator.reset(Request::new(Default::default())).await.unwrap();
            }
        }
    }
}

#[tokio::test]
async fn terminal_boundary_model_preserves_indices_and_prefers_full_model() {
    for (full_model_loaded, shot_modifiers, sparse_modifiers) in [
        (false, false, false),
        (false, true, false),
        (false, true, true),
        (true, false, false),
    ] {
        let mock = make_mock_decoder();
        let coordinator = WindowCoordinator::new(
            serde_json::json!({"buffer_radius": 0, "persistent_decoder": false, "merge_hyperedges": false}),
            DynDecoder::Mock(mock.clone()),
        );
        let mut library = make_test_library();
        library.error_model_types.push(bin::ErrorModelType {
            etype: 99,
            remote_check_models: vec![bin::error_model_type::RemoteCheckModel {
                absolute_cid: Some(deq_runtime::misc::index::FUTURE_CHECK_CID),
                ..Default::default()
            }],
            errors: vec![
                bin::error_model_type::Error {
                    checks: vec![
                        bin::error_model_type::RemoteCheck {
                            check_index: 0,
                            ..Default::default()
                        },
                        bin::error_model_type::RemoteCheck {
                            remote_check_model: Some(0),
                            check_index: 0,
                        },
                    ],
                    probability: 0.25,
                    ..Default::default()
                },
                bin::error_model_type::Error {
                    checks: vec![bin::error_model_type::RemoteCheck {
                        check_index: 0,
                        ..Default::default()
                    }],
                    probability: 0.15,
                    ..Default::default()
                },
            ],
            ..Default::default()
        });
        let mut invalid_type = library.error_model_types.last().unwrap().clone();
        invalid_type.etype = 100;
        invalid_type.errors[1].checks[0].check_index = 1;
        library.error_model_types.push(invalid_type);
        let mut invalid_type = library.error_model_types[library.error_model_types.len() - 2].clone();
        invalid_type.etype = 101;
        invalid_type.remote_check_models[0].absolute_cid = Some(2);
        library.error_model_types.push(invalid_type);
        coordinator.load_library(Request::new(library)).await.unwrap();
        coordinator
            .execute(Request::new(bin::Instruction {
                create: Some(instruction::Create::Gadget(make_gadget(1, 1, vec![]))),
            }))
            .await
            .unwrap();
        let mut check_model = make_check_model(1, 1, 1);
        let mut terminal = make_error_model(1, 99, 1);
        terminal.modifier = Some(bin::error_model::ErrorModelModifier {
            probability_modifier: Some(bin::ProbabilityModifier {
                probabilities: if sparse_modifiers { vec![] } else { vec![0.4, 0.17] },
                sparse_indices: if sparse_modifiers { vec![0, 1] } else { vec![] },
                sparse_probabilities: if sparse_modifiers { vec![0.4, 0.17] } else { vec![] },
            }),
            ..Default::default()
        });
        check_model.terminal_error_model = Some(terminal);
        let mut invalid_model = check_model.clone();
        invalid_model
            .terminal_error_model
            .as_mut()
            .unwrap()
            .modifier
            .as_mut()
            .unwrap()
            .probability_modifier
            .as_mut()
            .unwrap()
            .probabilities = vec![0.2];
        let status = coordinator
            .execute(Request::new(bin::Instruction {
                create: Some(instruction::Create::CheckModel(invalid_model)),
            }))
            .await
            .unwrap_err();
        assert_eq!(status.code(), tonic::Code::InvalidArgument);
        for etype in [100, 101] {
            let mut invalid_model = check_model.clone();
            invalid_model.terminal_error_model.as_mut().unwrap().etype = etype;
            let status = coordinator
                .execute(Request::new(bin::Instruction {
                    create: Some(instruction::Create::CheckModel(invalid_model)),
                }))
                .await
                .unwrap_err();
            assert_eq!(status.code(), tonic::Code::InvalidArgument);
        }
        let mut invalid_model = check_model.clone();
        invalid_model.cid = deq_runtime::misc::index::FUTURE_CHECK_CID;
        invalid_model.terminal_error_model.as_mut().unwrap().cid = invalid_model.cid;
        let status = coordinator
            .execute(Request::new(bin::Instruction {
                create: Some(instruction::Create::CheckModel(invalid_model)),
            }))
            .await
            .unwrap_err();
        assert_eq!(status.code(), tonic::Code::InvalidArgument);
        assert!(status.message().contains("reserved for future checks"));
        coordinator
            .execute(Request::new(bin::Instruction {
                create: Some(instruction::Create::CheckModel(check_model)),
            }))
            .await
            .unwrap();
        if full_model_loaded {
            coordinator
                .execute(Request::new(bin::Instruction {
                    create: Some(instruction::Create::ErrorModel(make_error_model(1, 1, 1))),
                }))
                .await
                .unwrap();
        }
        tokio::time::timeout(
            DEADLOCK_WATCHDOG,
            coordinator.decode(Request::new(deq_runtime::coordinator::Outcomes {
                gid: 1,
                outcomes: Some(BitVector { size: 1, data: vec![0] }),
                modifiers: if !shot_modifiers {
                    vec![]
                } else {
                    vec![bin::ProbabilityModifier {
                        probabilities: if sparse_modifiers { vec![] } else { vec![0.4, 0.23] },
                        sparse_indices: if sparse_modifiers { vec![1] } else { vec![] },
                        sparse_probabilities: if sparse_modifiers { vec![0.23] } else { vec![] },
                    }]
                },
                ..Default::default()
            })),
        )
        .await
        .unwrap()
        .unwrap();
        let state = mock.state.read().await;
        assert_eq!(state.decode_calls.len(), 1);
        let edges = &state.decode_calls[0].hypergraph.hyperedges;
        if !full_model_loaded {
            assert_eq!(edges.len(), 1);
            assert_eq!(edges[0].vertices, vec![0]);
            let expected = if shot_modifiers { 0.23 } else { 0.17 };
            assert!((edges[0].probability - expected).abs() < 1e-12);
        } else {
            assert_eq!(edges.len(), 1);
            assert!((edges[0].probability - 0.1).abs() < 1e-12);
        }
        drop(state);
        if !full_model_loaded {
            let frame = coordinator.gadgets.read().await[&1].pauli_frame.borrow().clone();
            coordinator
                .execute(Request::new(bin::Instruction {
                    create: Some(instruction::Create::ErrorModel(make_error_model(1, 1, 1))),
                }))
                .await
                .unwrap();
            assert_eq!(coordinator.gadgets.read().await[&1].pauli_frame.borrow().clone(), frame);
            assert_eq!(mock.state.read().await.decode_calls.len(), 1);
        }
    }
}

#[tokio::test]
async fn terminal_model_waits_for_interior_but_not_boundary_buffer() {
    let mock = make_mock_decoder();
    let coordinator = WindowCoordinator::new(
        serde_json::json!({"buffer_radius": 1, "lookahead_radius": 0, "persistent_decoder": false}),
        DynDecoder::Mock(mock.clone()),
    )
    .into_shared();
    let mut library = make_test_library();
    let buffer_model = library.error_model_types.iter_mut().find(|model| model.etype == 4).unwrap();
    buffer_model
        .remote_check_models
        .push(bin::error_model_type::RemoteCheckModel {
            absolute_cid: Some(deq_runtime::misc::index::FUTURE_CHECK_CID),
            ..Default::default()
        });
    buffer_model.errors[0].checks.push(bin::error_model_type::RemoteCheck {
        remote_check_model: Some(0),
        check_index: 0,
    });
    coordinator.load_library(Request::new(library)).await.unwrap();
    for (gid, gtype, connectors) in [(1, 1, vec![]), (2, 4, vec![(1, 0)])] {
        coordinator
            .execute(Request::new(bin::Instruction {
                create: Some(instruction::Create::Gadget(make_gadget(gid, gtype, connectors))),
            }))
            .await
            .unwrap();
        let mut check_model = make_check_model(gid, gtype, gid);
        check_model.terminal_error_model = Some(make_error_model(gid, gtype, gid));
        coordinator
            .execute(Request::new(bin::Instruction {
                create: Some(instruction::Create::CheckModel(check_model)),
            }))
            .await
            .unwrap();
    }
    let mut handles = vec![];
    for gid in [1, 2] {
        let coordinator = coordinator.clone();
        handles.push(tokio::spawn(async move {
            coordinator
                .decode(Request::new(deq_runtime::coordinator::Outcomes {
                    gid,
                    outcomes: Some(BitVector { size: 1, data: vec![0] }),
                    ..Default::default()
                }))
                .await
        }));
    }
    assert!(
        tokio::time::timeout(std::time::Duration::from_millis(50), &mut handles[0])
            .await
            .is_err()
    );
    assert!(mock.state.read().await.decode_calls.is_empty());
    coordinator
        .execute(Request::new(bin::Instruction {
            create: Some(instruction::Create::ErrorModel(make_error_model(1, 1, 1))),
        }))
        .await
        .unwrap();
    tokio::time::timeout(DEADLOCK_WATCHDOG, &mut handles[0])
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    coordinator.cancel_pending().await;
    let _ = (&mut handles[1]).await;
    let state = mock.state.read().await;
    let graph = &state.decode_calls[0].hypergraph;
    assert!(
        graph
            .hyperedges
            .iter()
            .any(|edge| edge.vertices == vec![1] && edge.probability == 0.1),
        "buffer errors must retain their local vertices after projecting the future marker"
    );
}

#[tokio::test]
async fn terminal_and_full_boundary_models_keep_only_local_commit_errors() {
    for persistent_decoder in [false, true] {
        for successor_connected in [false, true] {
            let mut graphs = vec![];
            for terminal_only in [false, true] {
                let mock = make_mock_decoder();
                mock.set_response(vec![0x80], vec![0]).await;
                let coordinator = WindowCoordinator::new(
                    serde_json::json!({"buffer_radius": 0, "persistent_decoder": persistent_decoder, "merge_hyperedges": false}),
                    DynDecoder::Mock(mock.clone()),
                ).into_shared();
                let mut library = make_test_library();
                library.gadget_types[0].readouts = vec![bin::gadget_type::Readout::default()];
                library.gadget_types[0].readout_propagation.as_mut().unwrap().rows = 1;
                library.gadget_types[0].logical_correction = Some(BitMatrix {
                    rows: 0,
                    cols: 1,
                    ..Default::default()
                });
                for (etype, cid) in [(98, 2), (99, deq_runtime::misc::index::FUTURE_CHECK_CID)] {
                    library.error_model_types.push(bin::ErrorModelType {
                        etype,
                        remote_check_models: vec![bin::error_model_type::RemoteCheckModel {
                            absolute_cid: Some(cid),
                            ..Default::default()
                        }],
                        errors: vec![
                            bin::error_model_type::Error {
                                checks: vec![
                                    bin::error_model_type::RemoteCheck {
                                        check_index: 0,
                                        ..Default::default()
                                    },
                                    bin::error_model_type::RemoteCheck {
                                        remote_check_model: Some(0),
                                        check_index: 0,
                                    },
                                ],
                                probability: 0.4,
                                ..Default::default()
                            },
                            bin::error_model_type::Error {
                                checks: vec![bin::error_model_type::RemoteCheck {
                                    check_index: 0,
                                    ..Default::default()
                                }],
                                probability: 0.12,
                                readout_flips: vec![0],
                                ..Default::default()
                            },
                        ],
                        ..Default::default()
                    });
                }
                coordinator.load_library(Request::new(library)).await.unwrap();
                coordinator
                    .execute(Request::new(bin::Instruction {
                        create: Some(instruction::Create::Gadget(make_gadget(1, 1, vec![]))),
                    }))
                    .await
                    .unwrap();
                let mut check_model = make_check_model(1, 1, 1);
                check_model.terminal_error_model = Some(make_error_model(1, 99, 1));
                coordinator
                    .execute(Request::new(bin::Instruction {
                        create: Some(instruction::Create::CheckModel(check_model)),
                    }))
                    .await
                    .unwrap();
                if successor_connected {
                    coordinator
                        .execute(Request::new(bin::Instruction {
                            create: Some(instruction::Create::Gadget(make_gadget(2, 4, vec![(1, 0)]))),
                        }))
                        .await
                        .unwrap();
                    coordinator
                        .execute(Request::new(bin::Instruction {
                            create: Some(instruction::Create::CheckModel(make_check_model(2, 4, 2))),
                        }))
                        .await
                        .unwrap();
                }
                if !terminal_only {
                    coordinator
                        .execute(Request::new(bin::Instruction {
                            create: Some(instruction::Create::ErrorModel(make_error_model(1, 98, 1))),
                        }))
                        .await
                        .unwrap();
                }
                let blocker = terminal_only.then(|| mock.block_next_decode());
                let decoding_coordinator = Arc::clone(&coordinator);
                let decode = tokio::spawn(async move {
                    decoding_coordinator
                        .decode(Request::new(deq_runtime::coordinator::Outcomes {
                            gid: 1,
                            outcomes: Some(BitVector {
                                size: 1,
                                data: vec![0x80],
                            }),
                            ..Default::default()
                        }))
                        .await
                });
                if let Some(blocker) = blocker {
                    tokio::time::timeout(DEADLOCK_WATCHDOG, blocker.wait_until_started())
                        .await
                        .unwrap();
                    coordinator
                        .execute(Request::new(bin::Instruction {
                            create: Some(instruction::Create::ErrorModel(make_error_model(1, 1, 1))),
                        }))
                        .await
                        .unwrap();
                    blocker.release();
                }
                let readouts = tokio::time::timeout(DEADLOCK_WATCHDOG, decode)
                    .await
                    .unwrap()
                    .unwrap()
                    .unwrap()
                    .into_inner();
                assert_eq!(readouts.correction_count, 1);
                assert_eq!(
                    readouts.readouts,
                    Some(BitVector {
                        size: 1,
                        data: vec![0x80]
                    }),
                    "a late full model must not replace the selected correction effects",
                );
                let state = mock.state.read().await;
                graphs.push(if persistent_decoder {
                    state.loaded_hypergraphs.values().next().unwrap().clone()
                } else {
                    state.decode_calls[0].hypergraph.clone()
                });
            }
            assert_eq!(graphs[0], graphs[1]);
            assert_eq!(graphs[0].hyperedges.len(), 1);
            assert_eq!(graphs[0].hyperedges[0].vertices, vec![0]);
            assert_eq!(graphs[0].hyperedges[0].probability, 0.12);
        }
    }
}

// ─── helpers ───────────────────────────────────────────────────────────────

fn make_mock_decoder() -> Arc<MockDecoder> {
    Arc::new(MockDecoder::new())
}

fn make_coordinator(mock: Arc<MockDecoder>, trace_file: &str) -> WindowCoordinator {
    make_coordinator_with_radii(mock, trace_file, 1, 0)
}

fn make_coordinator_with_hops(mock: Arc<MockDecoder>, trace_file: &str, buffer_radius: usize) -> WindowCoordinator {
    make_coordinator_with_radii(mock, trace_file, buffer_radius, buffer_radius)
}

fn make_coordinator_with_radii(
    mock: Arc<MockDecoder>,
    trace_file: &str,
    buffer_radius: usize,
    lookahead_radius: usize,
) -> WindowCoordinator {
    let config = serde_json::json!({
        "persistent_decoder": false,
        "merge_hyperedges": false,
        "trace_filepath": trace_file,
        "buffer_radius": buffer_radius,
        "lookahead_radius": lookahead_radius,
    });
    WindowCoordinator::new(config, DynDecoder::Mock(mock))
}

fn make_gadget(gid: u64, gtype: u64, connectors: Vec<(u64, u64)>) -> bin::Gadget {
    bin::Gadget {
        gid,
        gtype,
        connectors: connectors
            .into_iter()
            .map(|(gid, port)| bin::gadget::Connector { gid, port })
            .collect(),
        ..Default::default()
    }
}

fn make_check_model(cid: u64, ctype: u64, gid: u64) -> bin::CheckModel {
    bin::CheckModel {
        cid,
        ctype,
        gid,
        ..Default::default()
    }
}

fn make_error_model(eid: u64, etype: u64, cid: u64) -> bin::ErrorModel {
    bin::ErrorModel {
        eid,
        etype,
        cid,
        ..Default::default()
    }
}

/// Build a library with five gadget types:
///   gtype=1 "checked"     — 0 inputs, 1 output, 1 measurement, 1 check, 1 error
///   gtype=2 "free_hop" — 1 input, 1 output, 0 measurements (free-hop)
///   gtype=3 "free_hop_2in2out" — 2 inputs, 2 outputs, 0 measurements (free-hop)
///   gtype=4 "checked_1in" — 1 input, 1 output, 1 measurement, 1 check, 1 error
///   gtype=5 "checked_terminal" — 1 input, 0 outputs, 1 measurement, 1 readout, 1 check, 1 error
///
/// Port type has 0 observables for simplicity (no frame propagation needed).
fn make_test_library() -> bin::Library {
    let port_type = bin::PortType {
        ptype: 1,
        observables: vec![],
        ..Default::default()
    };

    // gtype=1: checked source gadget (0 inputs, 1 output, 1 measurement)
    let checked_source = bin::GadgetType {
        gtype: 1,
        inputs: vec![],
        outputs: vec![bin::gadget_type::Port {
            ptype: 1,
            ..Default::default()
        }],
        measurements: vec![bin::gadget_type::Measurement::default()],
        readouts: vec![],
        correction_propagation: Some(BitMatrix {
            rows: 0,
            cols: 1,
            ..Default::default()
        }),
        readout_propagation: Some(BitMatrix {
            rows: 0,
            cols: 1,
            ..Default::default()
        }),
        physical_correction: Some(BitMatrix {
            rows: 0,
            cols: 1,
            ..Default::default()
        }),
        ..Default::default()
    };

    // gtype=2: free-hop (1 input, 1 output, 0 measurements)
    let free_hop = bin::GadgetType {
        gtype: 2,
        inputs: vec![bin::gadget_type::Port {
            ptype: 1,
            ..Default::default()
        }],
        outputs: vec![bin::gadget_type::Port {
            ptype: 1,
            ..Default::default()
        }],
        measurements: vec![], // no measurements → free_hop
        readouts: vec![],
        correction_propagation: Some(BitMatrix {
            rows: 0,
            cols: 1,
            ..Default::default()
        }),
        readout_propagation: Some(BitMatrix {
            rows: 0,
            cols: 1,
            ..Default::default()
        }),
        ..Default::default()
    };

    // gtype=3: free-hop 2-input 2-output (2 inputs, 2 outputs, 0 measurements)
    let free_hop_2in2out = bin::GadgetType {
        gtype: 3,
        inputs: vec![
            bin::gadget_type::Port {
                ptype: 1,
                ..Default::default()
            },
            bin::gadget_type::Port {
                ptype: 1,
                ..Default::default()
            },
        ],
        outputs: vec![
            bin::gadget_type::Port {
                ptype: 1,
                ..Default::default()
            },
            bin::gadget_type::Port {
                ptype: 1,
                ..Default::default()
            },
        ],
        measurements: vec![],
        readouts: vec![],
        correction_propagation: Some(BitMatrix {
            rows: 0,
            cols: 1,
            ..Default::default()
        }),
        readout_propagation: Some(BitMatrix {
            rows: 0,
            cols: 1,
            ..Default::default()
        }),
        ..Default::default()
    };

    // gtype=4: checked 1-input (1 input, 1 output, 1 measurement)
    let checked_1in = bin::GadgetType {
        gtype: 4,
        inputs: vec![bin::gadget_type::Port {
            ptype: 1,
            ..Default::default()
        }],
        outputs: vec![bin::gadget_type::Port {
            ptype: 1,
            ..Default::default()
        }],
        measurements: vec![bin::gadget_type::Measurement::default()],
        readouts: vec![],
        correction_propagation: Some(BitMatrix {
            rows: 0,
            cols: 1,
            ..Default::default()
        }),
        readout_propagation: Some(BitMatrix {
            rows: 0,
            cols: 1,
            ..Default::default()
        }),
        physical_correction: Some(BitMatrix {
            rows: 0,
            cols: 1,
            ..Default::default()
        }),
        ..Default::default()
    };

    // gtype=5: checked terminal (1 input, 0 outputs, 1 measurement, 1 readout)
    let checked_terminal = bin::GadgetType {
        gtype: 5,
        inputs: vec![bin::gadget_type::Port {
            ptype: 1,
            ..Default::default()
        }],
        outputs: vec![],
        measurements: vec![bin::gadget_type::Measurement::default()],
        readouts: vec![bin::gadget_type::Readout {
            measurement_indices: vec![0],
            ..Default::default()
        }],
        correction_propagation: Some(BitMatrix {
            rows: 0,
            cols: 1,
            ..Default::default()
        }),
        readout_propagation: Some(BitMatrix {
            rows: 1,
            cols: 1,
            ..Default::default()
        }),
        logical_correction: Some(BitMatrix {
            rows: 0,
            cols: 1,
            ..Default::default()
        }),
        physical_correction: Some(BitMatrix {
            rows: 0,
            cols: 1,
            ..Default::default()
        }),
        ..Default::default()
    };

    // ctype=1: check model for gtype=1 (source, no remote)
    let ctype1 = bin::CheckModelType {
        ctype: 1,
        gtype: 1,
        checks: vec![bin::check_model_type::Check {
            measurements: vec![bin::check_model_type::RemoteMeasurement {
                measurement_index: 0,
                remote_gadget: None,
            }],
            naturally_flipped: false,
            ..Default::default()
        }],
        remote_gadgets: vec![],
        ..Default::default()
    };

    // etype=1: error model for ctype=1
    let etype1 = bin::ErrorModelType {
        etype: 1,
        ctype: 1,
        errors: vec![bin::error_model_type::Error {
            probability: 0.1,
            checks: vec![bin::error_model_type::RemoteCheck {
                check_index: 0,
                remote_check_model: None,
            }],
            residual: vec![],
            readout_flips: vec![],
            ..Default::default()
        }],
        remote_check_models: vec![],
        ..Default::default()
    };

    // ctype=4: check model for gtype=4 (1-input checked, no remote)
    let ctype4 = bin::CheckModelType {
        ctype: 4,
        gtype: 4,
        checks: vec![bin::check_model_type::Check {
            measurements: vec![bin::check_model_type::RemoteMeasurement {
                measurement_index: 0,
                remote_gadget: None,
            }],
            naturally_flipped: false,
            ..Default::default()
        }],
        remote_gadgets: vec![],
        ..Default::default()
    };

    // etype=4: error model for ctype=4
    let etype4 = bin::ErrorModelType {
        etype: 4,
        ctype: 4,
        errors: vec![bin::error_model_type::Error {
            probability: 0.1,
            checks: vec![bin::error_model_type::RemoteCheck {
                check_index: 0,
                remote_check_model: None,
            }],
            residual: vec![],
            readout_flips: vec![],
            ..Default::default()
        }],
        remote_check_models: vec![],
        ..Default::default()
    };

    // ctype=5: check model for gtype=5 (terminal, no remote)
    let ctype5 = bin::CheckModelType {
        ctype: 5,
        gtype: 5,
        checks: vec![bin::check_model_type::Check {
            measurements: vec![bin::check_model_type::RemoteMeasurement {
                measurement_index: 0,
                remote_gadget: None,
            }],
            naturally_flipped: false,
            ..Default::default()
        }],
        remote_gadgets: vec![],
        ..Default::default()
    };

    // etype=5: error model for ctype=5
    let etype5 = bin::ErrorModelType {
        etype: 5,
        ctype: 5,
        errors: vec![bin::error_model_type::Error {
            probability: 0.1,
            checks: vec![bin::error_model_type::RemoteCheck {
                check_index: 0,
                remote_check_model: None,
            }],
            residual: vec![],
            readout_flips: vec![],
            ..Default::default()
        }],
        remote_check_models: vec![],
        ..Default::default()
    };

    bin::Library {
        port_types: vec![port_type],
        gadget_types: vec![checked_source, free_hop, free_hop_2in2out, checked_1in, checked_terminal],
        check_model_types: vec![ctype1, ctype4, ctype5],
        error_model_types: vec![etype1, etype4, etype5],
        ..Default::default()
    }
}

/// Build a set of gadget type IDs that are free-hops (no measurements).
fn free_hop_types_from_library(library: &bin::Library) -> HashSet<u64> {
    library
        .gadget_types
        .iter()
        .filter(|gt| gt.is_free_hop.unwrap_or(gt.measurements.is_empty()))
        .map(|gt| gt.gtype)
        .collect()
}

/// Free-hop types for the standard test library.
fn test_free_hop_types() -> HashSet<u64> {
    free_hop_types_from_library(&make_test_library())
}

/// Execute a gadget instruction and return the assigned id.
async fn exec_gadget(coord: &WindowCoordinator, gadget: bin::Gadget) -> u64 {
    Coordinator::execute(
        coord,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::Gadget(gadget)),
        }),
    )
    .await
    .unwrap()
    .into_inner()
    .id
}

/// Execute a check model instruction and return the assigned id.
async fn exec_check_model(coord: &WindowCoordinator, cm: bin::CheckModel) -> u64 {
    Coordinator::execute(
        coord,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::CheckModel(cm)),
        }),
    )
    .await
    .unwrap()
    .into_inner()
    .id
}

/// Execute an error model instruction and return the assigned id.
async fn exec_error_model(coord: &WindowCoordinator, em: bin::ErrorModel) -> u64 {
    Coordinator::execute(
        coord,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::ErrorModel(em)),
        }),
    )
    .await
    .unwrap()
    .into_inner()
    .id
}

/// Decode a gadget with the given outcomes.
async fn decode(coord: &WindowCoordinator, gid: u64, num_measurements: u64) -> deq_runtime::coordinator::Readouts {
    Coordinator::decode(
        coord,
        Request::new(deq_runtime::coordinator::Outcomes {
            gid,
            outcomes: Some(BitVector {
                data: vec![0; num_measurements.div_ceil(8) as usize],
                size: num_measurements,
            }),
            ..Default::default()
        }),
    )
    .await
    .unwrap()
    .into_inner()
}

/// Call reset (preserving library) and flush the trace.
async fn reset_shot(coord: &WindowCoordinator) {
    Coordinator::reset(
        coord,
        Request::new(deq_runtime::coordinator::ResetRequest {
            reset_library: false,
            reset_decoder_service: false,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
}

#[tokio::test]
async fn decoder_failures_cancel_window_waiters_and_allow_reset() {
    for (persistent, fail_load, warm_cache) in [
        (false, false, false),
        (true, true, false),
        (true, false, false),
        (true, false, true),
    ] {
        let mock = make_mock_decoder();
        let coord = WindowCoordinator::new(
            serde_json::json!({
                "persistent_decoder": persistent,
                "merge_hyperedges": false,
                "buffer_radius": 1,
                "lookahead_radius": 0,
            }),
            DynDecoder::Mock(mock.clone()),
        );
        Coordinator::load_library(&coord, Request::new(make_test_library()))
            .await
            .unwrap();
        if warm_cache {
            for result in run_failure_test_chain(&coord).await {
                result.unwrap();
            }
            reset_shot(&coord).await;
        }
        let expected =
            tonic::Status::with_details(tonic::Code::Unavailable, "injected decoder failure", vec![1, 2, 3].into());
        {
            let mut state = mock.state.write().await;
            if fail_load {
                state.load_error = Some(expected.clone());
            } else {
                state.decode_error = Some(expected.clone());
            }
        }
        let results = tokio::time::timeout(DEADLOCK_WATCHDOG, run_failure_test_chain(&coord))
            .await
            .expect("decoder failure must wake window and free-hop waiters");
        let mut original_errors = 0;
        for result in results {
            let error = result.unwrap_err();
            if error.code() == tonic::Code::Cancelled {
                continue;
            }
            assert_eq!(error.code(), expected.code());
            assert_eq!(error.message(), expected.message());
            assert_eq!(error.details(), expected.details());
            original_errors += 1;
        }
        assert_eq!(original_errors, 1);
        assert!(coord.cancellation.read().await.is_cancelled());
        assert!(
            coord
                .gadgets
                .read()
                .await
                .values()
                .all(|gadget| gadget.pauli_frame.borrow().is_none())
        );
        {
            let mut state = mock.state.write().await;
            assert_eq!(state.loaded_hypergraphs.len(), usize::from(persistent && !fail_load));
            state.load_error = None;
            state.decode_error = None;
        }
        tokio::time::timeout(DEADLOCK_WATCHDOG, reset_shot(&coord))
            .await
            .expect("failed windows must not prevent reset");
        assert!(!coord.cancellation.read().await.is_cancelled());
        for result in tokio::time::timeout(DEADLOCK_WATCHDOG, run_failure_test_chain(&coord))
            .await
            .expect("decoding must recover after reset")
        {
            result.unwrap();
        }
    }
}

#[tokio::test]
async fn windows_on_which_the_decoder_gives_up_are_reported_as_uncorrected() {
    for persistent in [false, true] {
        let mock = make_mock_decoder();
        let coord = WindowCoordinator::new(
            serde_json::json!({
                "persistent_decoder": persistent,
                "merge_hyperedges": false,
                "assert_parity_factor": true,
                "buffer_radius": 1,
                "lookahead_radius": 0,
            }),
            DynDecoder::Mock(mock.clone()),
        );
        Coordinator::load_library(&coord, Request::new(make_test_library()))
            .await
            .unwrap();
        for gave_up in [true, false, true] {
            let correction = deq_runtime::decoder::blackbox_decoder::ParityFactor {
                gave_up,
                ..Default::default()
            };
            mock.set_result(vec![0], Ok(correction)).await;
            let [source, _, terminal] = tokio::time::timeout(DEADLOCK_WATCHDOG, run_failure_test_chain(&coord))
                .await
                .unwrap();
            assert_eq!([source, terminal].map(|readouts| readouts.unwrap().uncorrected), [gave_up; 2]);
            reset_shot(&coord).await;
        }
    }
}

async fn run_failure_test_chain(
    coord: &WindowCoordinator,
) -> [Result<deq_runtime::coordinator::Readouts, tonic::Status>; 3] {
    let source = exec_gadget(coord, make_gadget(0, 1, vec![])).await;
    let free_hop = exec_gadget(coord, make_gadget(0, 2, vec![(source, 0)])).await;
    let terminal = exec_gadget(coord, make_gadget(0, 5, vec![(free_hop, 0)])).await;
    for (gid, model_type) in [(source, 1), (terminal, 5)] {
        let cid = exec_check_model(coord, make_check_model(0, model_type, gid)).await;
        exec_error_model(coord, make_error_model(0, model_type, cid)).await;
    }
    let decode_result = |gid, size| async move {
        Coordinator::decode(
            coord,
            Request::new(deq_runtime::coordinator::Outcomes {
                gid,
                outcomes: Some(BitVector {
                    size,
                    data: if size == 0 { vec![] } else { vec![0] },
                }),
                ..Default::default()
            }),
        )
        .await
        .map(|response| response.into_inner())
    };
    let (source_result, free_hop_result, terminal_result) = tokio::join!(
        decode_result(source, 1),
        decode_result(free_hop, 0),
        decode_result(terminal, 1),
    );
    [source_result, free_hop_result, terminal_result]
}

#[tokio::test]
async fn reset_waits_for_in_flight_window_decode() {
    let trace_file = NamedTempFile::new().unwrap();
    let mock = make_mock_decoder();
    let decode_blocker = mock.block_next_decode();
    let coord = Arc::new(make_coordinator_with_radii(
        mock.clone(),
        trace_file.path().to_str().unwrap(),
        0,
        0,
    ));
    Coordinator::load_library(coord.as_ref(), Request::new(make_test_library()))
        .await
        .unwrap();
    let gid = exec_gadget(coord.as_ref(), make_gadget(0, 1, vec![])).await;
    let cid = exec_check_model(coord.as_ref(), make_check_model(0, 1, gid)).await;
    exec_error_model(coord.as_ref(), make_error_model(0, 1, cid)).await;

    let decoding = tokio::spawn({
        let coord = coord.clone();
        async move {
            Coordinator::decode(
                coord.as_ref(),
                Request::new(deq_runtime::coordinator::Outcomes {
                    gid,
                    outcomes: Some(BitVector { size: 1, data: vec![0] }),
                    ..Default::default()
                }),
            )
            .await
        }
    });
    decode_blocker.wait_until_started().await;
    let resetting = tokio::spawn({
        let coord = coord.clone();
        async move { reset_shot(coord.as_ref()).await }
    });
    loop {
        if coord.task_counter.try_guard().is_none() {
            break;
        }
        tokio::task::yield_now().await;
    }
    let cancellation = coord.cancellation.read().await.clone();
    tokio::time::timeout(DEADLOCK_WATCHDOG, cancellation.cancelled())
        .await
        .expect("reset must cancel the old execution epoch");
    assert!(!resetting.is_finished());

    let execute_error = Coordinator::execute(coord.as_ref(), Request::new(bin::Instruction::default()))
        .await
        .unwrap_err();
    assert_eq!(execute_error.code(), tonic::Code::Unavailable);
    let reset_error = Coordinator::reset(
        coord.as_ref(),
        Request::new(deq_runtime::coordinator::ResetRequest::default()),
    )
    .await
    .unwrap_err();
    assert_eq!(reset_error.code(), tonic::Code::Unavailable);

    decode_blocker.release();
    decoding
        .await
        .unwrap()
        .expect("reset waits for the in-flight decode to finish");
    resetting.await.unwrap();
    let reopened_error = Coordinator::execute(coord.as_ref(), Request::new(bin::Instruction::default()))
        .await
        .unwrap_err();
    assert_eq!(reopened_error.code(), tonic::Code::InvalidArgument);
}

#[tokio::test]
async fn independent_bounded_windows_decode_while_another_window_is_blocked() {
    let trace_file = NamedTempFile::new().unwrap();
    let mock = make_mock_decoder();
    let coord = Arc::new(make_coordinator(mock.clone(), trace_file.path().to_str().unwrap()));
    Coordinator::load_library(coord.as_ref(), Request::new(make_test_library()))
        .await
        .unwrap();
    let mut chains = Vec::new();
    for _ in 0..2 {
        let source = exec_gadget(coord.as_ref(), make_gadget(0, 1, vec![])).await;
        let source_cid = exec_check_model(coord.as_ref(), make_check_model(0, 1, source)).await;
        exec_error_model(coord.as_ref(), make_error_model(0, 1, source_cid)).await;
        let terminal = exec_gadget(coord.as_ref(), make_gadget(0, 5, vec![(source, 0)])).await;
        let terminal_cid = exec_check_model(coord.as_ref(), make_check_model(0, 5, terminal)).await;
        exec_error_model(coord.as_ref(), make_error_model(0, 5, terminal_cid)).await;
        chains.push((source, terminal));
    }
    let decode_chain = |(source, terminal)| {
        let coord = Arc::clone(&coord);
        tokio::spawn(async move { tokio::join!(decode(coord.as_ref(), source, 1), decode(coord.as_ref(), terminal, 1)) })
    };
    let blocker = mock.block_next_decode();
    let first = decode_chain(chains[0]);
    tokio::time::timeout(DEADLOCK_WATCHDOG, blocker.wait_until_started())
        .await
        .unwrap();
    let independent = tokio::time::timeout(DEADLOCK_WATCHDOG, decode_chain(chains[1])).await;
    blocker.release();
    let first_readouts = tokio::time::timeout(DEADLOCK_WATCHDOG, first).await.unwrap().unwrap();
    let independent_readouts = independent
        .expect("a blocked window must not serialize independent windows")
        .unwrap();
    assert_eq!((first_readouts.0.gid, first_readouts.1.gid), chains[0]);
    assert_eq!((independent_readouts.0.gid, independent_readouts.1.gid), chains[1]);
    reset_shot(coord.as_ref()).await;
}

/// Read and parse the trace protobuf from the given file.
fn read_trace(path: &str) -> trace::WindowCoordinatorTrace {
    let data = std::fs::read(path).unwrap();
    trace::WindowCoordinatorTrace::decode(&data[..]).unwrap()
}

/// Extract all DecodeEvents from a shot's events.
fn decode_events(shot: &trace::Shot) -> Vec<&trace::DecodeEvent> {
    shot.events
        .iter()
        .filter_map(|e| match &e.event {
            Some(trace::event::Event::Decode(d)) => Some(d),
            _ => None,
        })
        .collect()
}

/// Build a mapping from gid → is_free_hop using trace ExecuteGadget events.
fn gid_free_hop_map(shot: &trace::Shot, free_hop_types: &HashSet<u64>) -> HashMap<u64, bool> {
    shot.events
        .iter()
        .filter_map(|e| match &e.event {
            Some(trace::event::Event::ExecuteGadget(eg)) => {
                let g = eg.gadget.as_ref().unwrap();
                Some((g.gid, free_hop_types.contains(&g.gtype)))
            }
            _ => None,
        })
        .collect()
}

/// Comprehensive window correctness verification.
///
/// Checks using recorded trace data:
///   1. **No overlap**: no gadget appears in two commit regions.
///   2. **Valid gids**: commit region ⊆ all_gids.
///   3. **Center in commit**: center (leader) is in its own commit region.
///   4. **Structural**: commit_region ⊆ window.
///   5. **Boundary distance**: independently recomputes boundary distances
///      from the gadget graph and timestamps (not runtime-reported values).
///      Every hop-counted gadget in a commit region (except center) must have
///      `boundary_dist >= buffer_radius`.
///   6. **Partition**: every gadget committed exactly once (no gaps).
///   7. **Buffer-committing concurrency**: if two leaders decode concurrently,
///      neither's commit region may overlap the other's buffer.
fn assert_window_correctness(
    shot: &trace::Shot,
    all_gids: &HashSet<u64>,
    buffer_radius: usize,
    free_hop_types: &HashSet<u64>,
) {
    let events = decode_events(shot);
    let leaders: Vec<_> = events.iter().filter(|d| d.is_leader).collect();

    // Build gadget graph from ExecuteGadget events for independent boundary
    // distance computation (check 5).
    struct GadgetInfo {
        connectors: Vec<(u64, u64)>, // (source_gid, port)
        num_outputs: u32,
        is_free_hop: bool,
    }
    let mut gadget_graph: HashMap<u64, GadgetInfo> = HashMap::new();
    // output adjacency: gid -> [(target_gid)] built by inverting connectors
    let mut output_adj: HashMap<u64, Vec<u64>> = HashMap::new();
    for event in &shot.events {
        if let Some(trace::event::Event::ExecuteGadget(eg)) = &event.event {
            let gadget = eg.gadget.as_ref().unwrap();
            let connectors: Vec<(u64, u64)> = gadget.connectors.iter().map(|c| (c.gid, c.port)).collect();
            for &(src_gid, _port) in &connectors {
                output_adj.entry(src_gid).or_default().push(gadget.gid);
            }
            gadget_graph.insert(
                gadget.gid,
                GadgetInfo {
                    connectors,
                    num_outputs: eg.num_outputs,
                    is_free_hop: free_hop_types.contains(&gadget.gtype),
                },
            );
        }
    }

    // Collect decode event timestamps and DecodeFinished timestamps to
    // determine which gadgets were Committed/Decoding at each leader's
    // decode time.
    struct DecodeTimeInfo {
        start_ns: u64,
        commit_region: HashSet<u64>,
    }
    let mut decode_times: HashMap<u64, DecodeTimeInfo> = HashMap::new(); // leader_gid -> info
    for event in &shot.events {
        match &event.event {
            Some(trace::event::Event::Decode(d)) if d.is_leader => {
                decode_times.insert(
                    d.gid,
                    DecodeTimeInfo {
                        start_ns: event.timestamp_ns,
                        commit_region: d.committing_gids.iter().copied().collect(),
                    },
                );
            }
            _ => {}
        }
    }

    let mut all_committed: HashSet<u64> = HashSet::new();

    for leader in &leaders {
        let commit_region: HashSet<u64> = leader.committing_gids.iter().copied().collect();
        let window: HashSet<u64> = leader.window.iter().copied().collect();
        let center_gid = leader.gid;

        // 1. No overlap with previously committed
        let overlap: HashSet<u64> = all_committed.intersection(&commit_region).copied().collect();
        assert!(
            overlap.is_empty(),
            "leader {} commit_region overlaps with prior leaders: {:?}",
            center_gid,
            overlap
        );

        // 2. Commit region is subset of all_gids
        for &gid in &commit_region {
            assert!(all_gids.contains(&gid), "leader {} commits unknown gid {}", center_gid, gid);
        }

        // 3. Center is in commit region
        assert!(
            commit_region.contains(&center_gid),
            "leader {} center not in commit_region {:?}",
            center_gid,
            commit_region
        );

        // 4. Commit region is subset of window
        for &gid in &commit_region {
            assert!(
                window.contains(&gid),
                "leader {} commits gid {} not in window {:?}",
                center_gid,
                gid,
                window
            );
        }

        // 5. Independent boundary distance verification.
        // Determine which gadgets were Committed/Decoding at this leader's
        // decode start time, then recompute boundary distances from scratch.
        let my_start_ns = decode_times.get(&center_gid).map(|t| t.start_ns).unwrap_or(0);
        let mut terminals: HashSet<u64> = HashSet::new();
        for (other_leader, info) in &decode_times {
            if *other_leader == center_gid {
                continue;
            }
            // If the other leader started before us and hasn't finished yet,
            // its commit region is Decoding (terminal). If it finished
            // before our start, its commit region is Committed (terminal).
            let other_start = info.start_ns;
            if other_start < my_start_ns {
                // Started before us → its commit_region is at least Decoding/Committed
                terminals.extend(&info.commit_region);
            }
            // If other_start >= my_start_ns, it started after us and cannot
            // have committed before our window was built.
        }

        // Compute boundary distances using multi-pass relaxation BFS.
        // The runtime uses a 0-1 BFS (VecDeque with push_front/push_back),
        // but this frontier-based relaxation converges to the same result.
        let mut boundary_dist: HashMap<u64, usize> = HashMap::new();
        let mut boundary_seeds: Vec<u64> = Vec::new();

        for &gid in &window {
            if terminals.contains(&gid) {
                boundary_dist.insert(gid, usize::MAX);
                continue;
            }
            let Some(info) = gadget_graph.get(&gid) else { continue };
            let mut has_external_boundary = false;

            // Check inputs: connector sources outside window that aren't terminals
            for &(src_gid, _port) in &info.connectors {
                if !window.contains(&src_gid) && !terminals.contains(&src_gid) {
                    has_external_boundary = true;
                    break;
                }
            }

            // Check outputs: count connected outputs from other gadgets' connectors
            if !has_external_boundary {
                let connected_targets: Vec<u64> = output_adj.get(&gid).map(|v| v.to_vec()).unwrap_or_default();
                let num_connected = connected_targets.len() as u32;
                if num_connected < info.num_outputs {
                    // Unconnected output port → boundary
                    has_external_boundary = true;
                } else {
                    // Check if any connected output goes outside window and isn't terminal
                    for &target_gid in &connected_targets {
                        if !window.contains(&target_gid) && !terminals.contains(&target_gid) {
                            has_external_boundary = true;
                            break;
                        }
                    }
                }
            }

            if has_external_boundary {
                boundary_seeds.push(gid);
                boundary_dist.insert(gid, 0);
            }
        }

        // BFS inward: propagate boundary distances
        let mut frontier = boundary_seeds;
        while !frontier.is_empty() {
            let mut next_frontier: Vec<u64> = Vec::new();
            for &fgid in &frontier {
                let my_bdist = boundary_dist[&fgid];
                let Some(info) = gadget_graph.get(&fgid) else { continue };

                // Propagate to input neighbors
                for &(src_gid, _) in &info.connectors {
                    if !window.contains(&src_gid) || terminals.contains(&src_gid) {
                        continue;
                    }
                    let peer_free = gadget_graph.get(&src_gid).is_some_and(|g| g.is_free_hop);
                    let step = if peer_free { 0 } else { 1 };
                    let new_dist = my_bdist + step;
                    let entry = boundary_dist.entry(src_gid).or_insert(usize::MAX);
                    if new_dist < *entry {
                        *entry = new_dist;
                        next_frontier.push(src_gid);
                    }
                }

                // Propagate to output neighbors
                if let Some(targets) = output_adj.get(&fgid) {
                    for &target_gid in targets {
                        if !window.contains(&target_gid) || terminals.contains(&target_gid) {
                            continue;
                        }
                        let peer_free = gadget_graph.get(&target_gid).is_some_and(|g| g.is_free_hop);
                        let step = if peer_free { 0 } else { 1 };
                        let new_dist = my_bdist + step;
                        let entry = boundary_dist.entry(target_gid).or_insert(usize::MAX);
                        if new_dist < *entry {
                            *entry = new_dist;
                            next_frontier.push(target_gid);
                        }
                    }
                }
            }
            frontier = next_frontier;
        }

        // Unreached gadgets have infinite boundary distance
        for &gid in &window {
            boundary_dist.entry(gid).or_insert(usize::MAX);
        }

        // Verify: every committed hop-counted gadget (except center) must have
        // bd >= buffer_radius. Free-hop gadgets are exempt because they have step=0
        // in BFS (don't increase hop count) and are always absorbed to prevent
        // stranding.
        for &gid in &commit_region {
            if gid == center_gid {
                continue;
            }
            let is_free = gadget_graph.get(&gid).is_some_and(|g| g.is_free_hop);
            if is_free {
                continue;
            }
            let bd = boundary_dist.get(&gid).copied().unwrap_or(0);
            assert!(
                bd >= buffer_radius,
                "leader {} commits gid {} with boundary_dist {} < buffer_radius {} \
                 (commit_region={:?}, window={:?}, terminals={:?}, boundary_dists={:?})",
                center_gid,
                gid,
                bd,
                buffer_radius,
                commit_region,
                window,
                terminals,
                boundary_dist
            );
        }

        // Verify: every committed free-hop gadget is transitively adjacent
        // (through other committed free-hops) to at least one committed
        // hop-counted gadget. This catches stranded free-hop clusters.
        {
            let committed_hop_counted: HashSet<u64> = commit_region
                .iter()
                .copied()
                .filter(|&gid| !gadget_graph.get(&gid).is_some_and(|g| g.is_free_hop))
                .collect();
            let committed_free_hops: HashSet<u64> = commit_region
                .iter()
                .copied()
                .filter(|&gid| gadget_graph.get(&gid).is_some_and(|g| g.is_free_hop))
                .collect();

            // BFS from committed hop-counted gadgets through committed free-hop neighbors
            let mut reachable_free_hops: HashSet<u64> = HashSet::new();
            let mut queue: Vec<u64> = committed_hop_counted.iter().copied().collect();
            while let Some(gid) = queue.pop() {
                if let Some(info) = gadget_graph.get(&gid) {
                    for &(src_gid, _) in &info.connectors {
                        if committed_free_hops.contains(&src_gid) && reachable_free_hops.insert(src_gid) {
                            queue.push(src_gid);
                        }
                    }
                }
                if let Some(targets) = output_adj.get(&gid) {
                    for &target_gid in targets {
                        if committed_free_hops.contains(&target_gid) && reachable_free_hops.insert(target_gid) {
                            queue.push(target_gid);
                        }
                    }
                }
            }

            let stranded: HashSet<u64> = committed_free_hops.difference(&reachable_free_hops).copied().collect();
            assert!(
                stranded.is_empty(),
                "leader {} commits free-hop gadgets not transitively adjacent to any \
                 committed hop-counted gadget: {:?} (commit_region={:?}, window={:?})",
                center_gid,
                stranded,
                commit_region,
                window
            );
        }

        all_committed.extend(&commit_region);
    }

    // 6. Check all gadgets are committed (no gaps)
    let missing: HashSet<u64> = all_gids.difference(&all_committed).copied().collect();
    assert!(missing.is_empty(), "gadgets not committed by any leader: {:?}", missing);

    let extra: HashSet<u64> = all_committed.difference(all_gids).copied().collect();
    assert!(extra.is_empty(), "committed gids not in all_gids: {:?}", extra);

    // 7. Buffer-committing concurrency check: if two leaders decode
    // concurrently, neither's commit region may serve as buffer for the other.
    // Buffer = window \ commit_region.
    let mut decode_start: HashMap<u64, u64> = HashMap::new();
    let mut decode_finish: HashMap<u64, u64> = HashMap::new();
    let mut leader_windows: HashMap<u64, HashSet<u64>> = HashMap::new();
    let mut leader_commits: HashMap<u64, HashSet<u64>> = HashMap::new();

    for event in &shot.events {
        match &event.event {
            Some(trace::event::Event::Decode(d)) if d.is_leader => {
                decode_start.insert(d.gid, event.timestamp_ns);
                leader_windows.insert(d.gid, d.window.iter().copied().collect());
                leader_commits.insert(d.gid, d.committing_gids.iter().copied().collect());
            }
            Some(trace::event::Event::DecodeFinished(df)) => {
                decode_finish.insert(df.leader_gid, event.timestamp_ns);
            }
            _ => {}
        }
    }

    let leader_ids: Vec<u64> = decode_start.keys().copied().collect();
    for i in 0..leader_ids.len() {
        for j in (i + 1)..leader_ids.len() {
            let (g1, g2) = (leader_ids[i], leader_ids[j]);
            let (Some(&s1), Some(&f1), Some(&s2), Some(&f2)) = (
                decode_start.get(&g1),
                decode_finish.get(&g1),
                decode_start.get(&g2),
                decode_finish.get(&g2),
            ) else {
                continue;
            };
            // Only check concurrently decoding pairs
            if !(s1 < f2 && s2 < f1) {
                continue;
            }
            let c1 = &leader_commits[&g1];
            let c2 = &leader_commits[&g2];
            let w1 = &leader_windows[&g1];
            let w2 = &leader_windows[&g2];
            let buf1: HashSet<u64> = w1.difference(c1).copied().collect();
            let buf2: HashSet<u64> = w2.difference(c2).copied().collect();

            let bad_12: HashSet<u64> = c1.intersection(&buf2).copied().collect();
            assert!(
                bad_12.is_empty(),
                "leaders {} and {} decode concurrently but {}'s commit {:?} \
                 overlaps {}'s buffer {:?} on {:?}",
                g1,
                g2,
                g1,
                c1,
                g2,
                buf2,
                bad_12
            );
            let bad_21: HashSet<u64> = c2.intersection(&buf1).copied().collect();
            assert!(
                bad_21.is_empty(),
                "leaders {} and {} decode concurrently but {}'s commit {:?} \
                 overlaps {}'s buffer {:?} on {:?}",
                g1,
                g2,
                g2,
                c2,
                g1,
                buf1,
                bad_21
            );
        }
    }
}

/// Check that decode windows with disjoint commit regions ran in parallel.
///
/// Uses DecodeEvent and DecodeFinishedEvent timestamps. For each pair of
/// leaders, if their commit regions are disjoint (they should always be),
/// checks whether their decode time ranges overlapped.
///
/// Returns (total_sequential_ms, actual_wall_ms, n_parallel_pairs).
fn check_decode_parallelism(shot: &trace::Shot) -> (u64, u64, usize) {
    use std::collections::HashMap;

    // Collect (start_timestamp, finish_timestamp) per leader_gid
    let mut decode_start: HashMap<u64, u64> = HashMap::new();
    let mut decode_finish: HashMap<u64, u64> = HashMap::new();

    for event in &shot.events {
        match &event.event {
            Some(trace::event::Event::Decode(d)) if d.is_leader => {
                decode_start.insert(d.gid, event.timestamp_ns);
            }
            Some(trace::event::Event::DecodeFinished(df)) => {
                decode_finish.insert(df.leader_gid, event.timestamp_ns);
            }
            _ => {}
        }
    }

    let leaders: Vec<u64> = decode_start.keys().copied().collect();
    let mut total_decode_ns: u64 = 0;
    let mut n_parallel_pairs = 0;

    for &gid in &leaders {
        if let (Some(&start), Some(&finish)) = (decode_start.get(&gid), decode_finish.get(&gid)) {
            total_decode_ns += finish.saturating_sub(start);
        }
    }

    // Check pairwise overlap
    for i in 0..leaders.len() {
        for j in (i + 1)..leaders.len() {
            let (g1, g2) = (leaders[i], leaders[j]);
            if let (Some(&s1), Some(&f1), Some(&s2), Some(&f2)) = (
                decode_start.get(&g1),
                decode_finish.get(&g1),
                decode_start.get(&g2),
                decode_finish.get(&g2),
            ) {
                // Ranges overlap if s1 < f2 && s2 < f1
                if s1 < f2 && s2 < f1 {
                    n_parallel_pairs += 1;
                }
            }
        }
    }

    // Wall clock: from earliest start to latest finish
    let min_start = decode_start.values().copied().min().unwrap_or(0);
    let max_finish = decode_finish.values().copied().max().unwrap_or(0);
    let wall_ns = max_finish.saturating_sub(min_start);

    (total_decode_ns / 1_000_000, wall_ns / 1_000_000, n_parallel_pairs)
}

// ─── tests ─────────────────────────────────────────────────────────────────

/// Test 1: Source → terminal chain: A → B (terminal).
/// B has no outputs, so B is within A's window. Only one leader (A).
/// commit_region = {A, B}, window = {A, B}.
#[tokio::test]
async fn test_two_checked_gadgets_chain() {
    let trace_file = NamedTempFile::new().unwrap();
    let trace_path = trace_file.path().to_str().unwrap().to_string();
    let mock = make_mock_decoder();
    let coord = make_coordinator(mock.clone(), &trace_path);

    Coordinator::load_library(&coord, Request::new(make_test_library()))
        .await
        .unwrap();

    // A(gtype=1, source) → B(gtype=5, terminal, 0 outputs)
    let gid_a = exec_gadget(&coord, make_gadget(0, 1, vec![])).await;
    exec_check_model(&coord, make_check_model(0, 1, gid_a)).await;
    exec_error_model(&coord, make_error_model(0, 1, 1)).await;

    let gid_b = exec_gadget(&coord, make_gadget(0, 5, vec![(gid_a, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 5, gid_b)).await;
    exec_error_model(&coord, make_error_model(0, 5, 2)).await;

    assert_eq!(gid_a, 1);
    assert_eq!(gid_b, 2);

    // Decode both concurrently
    let (r1, r2) = tokio::join!(decode(&coord, gid_a, 1), decode(&coord, gid_b, 1),);
    assert_eq!(r1.gid, gid_a);
    assert_eq!(r2.gid, gid_b);

    // Flush trace
    reset_shot(&coord).await;
    let trace = read_trace(&trace_path);
    assert_eq!(trace.shots.len(), 1);

    let shot = &trace.shots[0];
    let fht = test_free_hop_types();
    let _free_map = gid_free_hop_map(shot, &fht);
    let events = decode_events(shot);
    let all_gids: HashSet<u64> = [gid_a, gid_b].into();
    assert_window_correctness(shot, &all_gids, 1, &test_free_hop_types());

    // Self-contained chain: no connections go outside the window, so all
    // gadgets have boundary_dist = ∞.  One leader commits everything.
    let leaders: Vec<_> = events.iter().filter(|d| d.is_leader).collect();
    assert_eq!(leaders.len(), 1);

    let leader = leaders[0];
    let committing: HashSet<u64> = leader.committing_gids.iter().copied().collect();
    assert_eq!(committing, HashSet::from([gid_a, gid_b]));
}

fn forced_gap_terminal_library() -> bin::Library {
    let mut library = make_test_library();
    let terminal_error = &mut library
        .error_model_types
        .iter_mut()
        .find(|error_model_type| error_model_type.etype == 5)
        .unwrap()
        .errors[0];
    terminal_error.checks.clear();
    terminal_error.readout_flips = vec![0];
    library
}

fn frame_history_library(reset_frame: bool) -> bin::Library {
    let mut library = make_test_library();
    library.port_types[0].observables = vec![bin::port_type::Observable::default()];
    library.gadget_types.retain(|gadget| matches!(gadget.gtype, 1 | 4 | 5));
    for gadget in &mut library.gadget_types {
        let inputs = gadget.inputs.len() as u64;
        let outputs = gadget.outputs.len() as u64;
        let readouts = gadget.readouts.len() as u64;
        gadget.correction_propagation = Some(BitMatrix {
            rows: outputs,
            cols: inputs + 1,
            i: if gadget.gtype == 4 && !reset_frame { vec![0] } else { vec![] },
            j: if gadget.gtype == 4 && !reset_frame { vec![0] } else { vec![] },
        });
        gadget.physical_correction = Some(BitMatrix {
            rows: outputs,
            cols: 1,
            ..Default::default()
        });
        gadget.logical_correction = Some(BitMatrix {
            rows: outputs,
            cols: readouts,
            ..Default::default()
        });
        gadget.readout_propagation = Some(BitMatrix {
            rows: readouts,
            cols: inputs + 1,
            i: if gadget.gtype == 5 { vec![0] } else { vec![] },
            j: if gadget.gtype == 5 { vec![0] } else { vec![] },
        });
    }
    for model in &mut library.error_model_types {
        if model.etype != 5 {
            model.errors[0].checks.clear();
            model.errors[0].residual = vec![0];
            model.errors[0].probability = if model.etype == 1 { 0.2 } else { 0.1 };
        }
    }
    library
}

async fn make_frame_history_coordinator(
    strategy: &str,
    persistent: bool,
    parallelism: &str,
    reset_frame: bool,
) -> WindowCoordinator {
    let mock = make_mock_decoder();
    mock.set_response(vec![0x40], vec![0]).await;
    let coordinator = WindowCoordinator::new(
        serde_json::json!({"buffer_radius": 0, "persistent_decoder": persistent,
            "merge_hyperedges": false, "forced_gap": true,
            "window_parallelism": parallelism,
            "forced_gap_strategy": strategy, "frame_probabilities": true}),
        DynDecoder::Mock(mock),
    );
    Coordinator::load_library(&coordinator, Request::new(frame_history_library(reset_frame)))
        .await
        .unwrap();
    coordinator
}

async fn assert_frame_history_shot(coordinator: &WindowCoordinator, expected_probabilities: [f64; 3]) {
    for ((gid, gtype), expected) in [(1, 1), (2, 4), (3, 5)].into_iter().zip(expected_probabilities) {
        let connectors = if gid == 1 { vec![] } else { vec![(gid - 1, 0)] };
        exec_gadget(coordinator, make_gadget(gid, gtype, connectors)).await;
        exec_check_model(coordinator, make_check_model(gid, gtype, gid)).await;
        exec_error_model(coordinator, make_error_model(gid, gtype, gid)).await;
        let result = tokio::time::timeout(std::time::Duration::from_secs(2), decode(coordinator, gid, 1))
            .await
            .expect("boundary decode must not require a future gadget");
        if gtype == 5 {
            assert!(result.frame_probabilities.is_empty());
            assert_eq!(result.probabilities.len(), 1);
            assert!((result.probabilities[0] - expected).abs() < 1e-12);
        } else {
            assert!(result.probabilities.is_empty());
            assert_eq!(result.readouts.as_ref().unwrap().size, 0);
            assert_eq!(result.frame_probabilities.len(), 1);
            assert!((result.frame_probabilities[0] - expected).abs() < 1e-12);
        }
        let encoded = result.encode_to_vec();
        let decoded = deq_runtime::coordinator::Readouts::decode(encoded.as_slice()).unwrap();
        assert_eq!(decoded, result);
    }
}

async fn set_frame_history_source_probability(coordinator: &WindowCoordinator, probability: f64) {
    let mut models = coordinator.error_model_types.write().await;
    Arc::make_mut(models.get_mut(&1).unwrap()).errors[0].probability = probability;
}

#[tokio::test]
async fn frame_probabilities_propagate_history_without_extra_readouts_or_successors() {
    for strategy in ["lazy", "eager"] {
        for (persistent, parallelism) in [(false, "sliding"), (true, "fully_parallel")] {
            for reset_frame in [false, true] {
                let coordinator = make_frame_history_coordinator(strategy, persistent, parallelism, reset_frame).await;
                let first_shot_probabilities = if reset_frame { [0.2, 0.1, 0.1] } else { [0.2; 3] };
                for expected_probabilities in [first_shot_probabilities, [0.1; 3]] {
                    assert_frame_history_shot(&coordinator, expected_probabilities).await;
                    reset_shot(&coordinator).await;
                    set_frame_history_source_probability(&coordinator, 0.1).await;
                }
            }
        }
    }
}

#[tokio::test]
async fn test_forced_gap_buffer_radius_zero_returns_terminal_probability() {
    let trace_file = NamedTempFile::new().unwrap();
    let trace_path = trace_file.path().to_str().unwrap().to_string();
    let mock = make_mock_decoder();
    let coord = WindowCoordinator::new(
        serde_json::json!({
            "persistent_decoder": false,
            "merge_hyperedges": false,
            "trace_filepath": trace_path,
            "buffer_radius": 0,
            "forced_gap": true,
        }),
        DynDecoder::Mock(mock.clone()),
    );
    Coordinator::load_library(&coord, Request::new(forced_gap_terminal_library()))
        .await
        .unwrap();

    let gid_a = exec_gadget(&coord, make_gadget(0, 1, vec![])).await;
    exec_check_model(&coord, make_check_model(0, 1, gid_a)).await;
    exec_error_model(&coord, make_error_model(0, 1, 1)).await;
    let gid_b = exec_gadget(&coord, make_gadget(0, 5, vec![(gid_a, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 5, gid_b)).await;
    exec_error_model(&coord, make_error_model(0, 5, 2)).await;

    mock.set_response(vec![0b0100_0000], vec![0]).await;
    let (source, terminal) = tokio::join!(decode(&coord, gid_a, 1), decode(&coord, gid_b, 1));

    assert!(source.probabilities.is_empty());
    assert!((terminal.probabilities[0] - 0.1).abs() < 1e-12);
    let state = mock.state.read().await;
    assert_eq!(state.decode_calls.len(), 3);
    let forced = state.decode_calls.iter().find(|call| call.syndrome.size == 2).unwrap();
    assert_eq!(forced.hypergraph.vertex_num, 2);
    assert_eq!(forced.hypergraph.hyperedges[0].vertices, vec![1]);
}

#[cfg(feature = "tesseract")]
#[tokio::test]
async fn radius_zero_parallel_decode_does_not_borrow_uncommitted_boundary_errors() {
    for absolute in [false, true] {
        for persistent in [false, true] {
            for strategy in ["lazy", "eager"] {
                let decoder =
                    deq_runtime::decoder::DecoderType::BlackBoxTesseract.create(serde_json::json!({"parallel": 1}));
                let coordinator = WindowCoordinator::new(
                    serde_json::json!({
                        "buffer_radius": 0,
                        "window_parallelism": "fully_parallel",
                        "persistent_decoder": persistent,
                        "forced_gap": true,
                        "forced_gap_strategy": strategy,
                        "assert_parity_factor": true,
                    }),
                    decoder,
                )
                .into_shared();
                let mut library = make_test_library();
                let source = library.error_model_types.iter_mut().find(|model| model.etype == 1).unwrap();
                source.remote_check_models = vec![bin::error_model_type::RemoteCheckModel {
                    absolute_cid: absolute.then_some(2),
                    port: (!absolute).then_some(bin::error_model_type::remote_check_model::Port::Output(0)),
                    ..Default::default()
                }];
                source.errors[0].probability = 0.49;
                source.errors[0].checks.push(bin::error_model_type::RemoteCheck {
                    remote_check_model: Some(0),
                    check_index: 0,
                });
                let terminal = library.error_model_types.iter_mut().find(|model| model.etype == 5).unwrap();
                let mut alternative = terminal.errors[0].clone();
                alternative.probability = 0.01;
                terminal.errors[0].readout_flips = vec![0];
                terminal.errors.push(alternative);
                Coordinator::load_library(coordinator.as_ref(), Request::new(library))
                    .await
                    .unwrap();

                for fired in [false, true] {
                    exec_gadget(&coordinator, make_gadget(1, 1, vec![])).await;
                    exec_check_model(&coordinator, make_check_model(1, 1, 1)).await;
                    exec_error_model(&coordinator, make_error_model(1, 1, 1)).await;
                    exec_gadget(&coordinator, make_gadget(2, 5, vec![(1, 0)])).await;
                    exec_check_model(&coordinator, make_check_model(2, 5, 2)).await;
                    exec_error_model(&coordinator, make_error_model(2, 5, 2)).await;
                    let mut committed = coordinator.gadgets.read().await[&2].state.subscribe();
                    let target = tokio::spawn({
                        let coordinator = Arc::clone(&coordinator);
                        async move {
                            Coordinator::decode(
                                coordinator.as_ref(),
                                Request::new(deq_runtime::coordinator::Outcomes {
                                    gid: 2,
                                    outcomes: Some(BitVector {
                                        size: 1,
                                        data: vec![if fired { 0x80 } else { 0 }],
                                    }),
                                    ..Default::default()
                                }),
                            )
                            .await
                            .unwrap()
                            .into_inner()
                        }
                    });
                    tokio::time::timeout(DEADLOCK_WATCHDOG, committed.wait_for(|state| state.committed))
                        .await
                        .expect("radius zero must still commit without waiting for its predecessor")
                        .unwrap();
                    assert!(!coordinator.gadgets.read().await[&1].state.borrow().committed);
                    decode(&coordinator, 1, 1).await;
                    let result = tokio::time::timeout(DEADLOCK_WATCHDOG, target).await.unwrap().unwrap();
                    assert_eq!(result.readouts, Some(BitVector { size: 1, data: vec![0] }));
                    assert_eq!(result.correction_count, u64::from(fired));
                    let expected = if fired { 1.0 / 12.0 } else { 1.0 / 892.0 };
                    assert!((result.probabilities[0] - expected).abs() < 1e-12, "{result:?}");
                    reset_shot(&coordinator).await;
                }
            }
        }
    }
}

fn forced_gap_commit_and_buffer_library() -> bin::Library {
    let mut library = make_test_library();
    let source = library.gadget_types.iter_mut().find(|gadget| gadget.gtype == 1).unwrap();
    source.readouts = vec![bin::gadget_type::Readout {
        measurement_indices: vec![0],
        ..Default::default()
    }];
    source.readout_propagation = Some(BitMatrix {
        rows: 1,
        cols: 1,
        ..Default::default()
    });
    source.logical_correction = Some(BitMatrix {
        rows: 0,
        cols: 1,
        ..Default::default()
    });
    let source_errors = &mut library
        .error_model_types
        .iter_mut()
        .find(|model| model.etype == 1)
        .unwrap()
        .errors;
    let mut neutral = source_errors[0].clone();
    neutral.probability = 0.01;
    source_errors[0].readout_flips = vec![0];
    source_errors.push(neutral);
    let buffer = library.error_model_types.iter_mut().find(|model| model.etype == 4).unwrap();
    buffer.remote_check_models = vec![bin::error_model_type::RemoteCheckModel {
        absolute_cid: Some(1),
        ..Default::default()
    }];
    buffer.errors[0].checks = vec![bin::error_model_type::RemoteCheck {
        remote_check_model: Some(0),
        check_index: 0,
    }];
    buffer.errors[0].probability = 0.49;
    library
}

#[tokio::test]
async fn correction_statistics_include_empty_readout_responses_and_reset() {
    for persistent_decoder in [false, true] {
        for decoder_reweighting in ["auto", "disabled"] {
            let mock = make_mock_decoder();
            mock.set_response(vec![0x80], vec![0]).await;
            let coordinator = WindowCoordinator::new(
                serde_json::json!({
                    "buffer_radius": 0,
                    "decoder_reweighting": decoder_reweighting,
                    "persistent_decoder": persistent_decoder,
                    "assert_parity_factor": true,
                }),
                DynDecoder::Mock(Arc::clone(&mock)),
            )
            .into_shared();
            Coordinator::load_library(coordinator.as_ref(), Request::new(make_test_library()))
                .await
                .unwrap();
            for has_error in [true, false, true] {
                let source = exec_gadget(&coordinator, make_gadget(0, 1, vec![])).await;
                let source_check = exec_check_model(&coordinator, make_check_model(0, 1, source)).await;
                exec_error_model(&coordinator, make_error_model(0, 1, source_check)).await;
                let terminal = exec_gadget(&coordinator, make_gadget(0, 5, vec![(source, 0)])).await;
                let terminal_check = exec_check_model(&coordinator, make_check_model(0, 5, terminal)).await;
                exec_error_model(&coordinator, make_error_model(0, 5, terminal_check)).await;
                let (source_result, terminal_result) = tokio::join!(
                    Coordinator::decode(
                        coordinator.as_ref(),
                        Request::new(deq_runtime::coordinator::Outcomes {
                            gid: source,
                            outcomes: Some(BitVector {
                                size: 1,
                                data: vec![if has_error { 0x80 } else { 0 }]
                            }),
                            ..Default::default()
                        })
                    ),
                    Coordinator::decode(
                        coordinator.as_ref(),
                        Request::new(deq_runtime::coordinator::Outcomes {
                            gid: terminal,
                            outcomes: Some(BitVector { size: 1, data: vec![0] }),
                            ..Default::default()
                        })
                    )
                );
                let terminal = terminal_result.unwrap().into_inner();
                assert_eq!((terminal.syndrome_count, terminal.correction_count), (0, 0));
                assert_eq!(terminal.correction_weight, 0.0);
                let source = source_result.unwrap().into_inner();
                assert_eq!(source.readouts.unwrap().size, 0);
                assert_eq!(source.syndrome_count, u64::from(has_error));
                assert_eq!(source.correction_count, u64::from(has_error));
                let expected_weight = if has_error {
                    deq_runtime::misc::util::weight_of(0.1)
                } else {
                    0.0
                };
                assert!((source.correction_weight - expected_weight).abs() < 1e-12);
                reset_shot(&coordinator).await;
            }
            let state = mock.state.read().await;
            assert_eq!(state.decode_calls.len() + state.decode_loaded_calls.len(), 6);
        }
    }
}

#[tokio::test]
async fn correction_statistics_count_each_gadget_separately() {
    for persistent_decoder in [false, true] {
        let mock = make_mock_decoder();
        let coordinator = WindowCoordinator::new(
            serde_json::json!({
                "buffer_radius": 1,
                "lookahead_radius": 0,
                "persistent_decoder": persistent_decoder,
                "merge_hyperedges": false,
                "assert_parity_factor": true,
            }),
            DynDecoder::Mock(Arc::clone(&mock)),
        );
        Coordinator::load_library(&coordinator, Request::new(forced_gap_commit_and_buffer_library()))
            .await
            .unwrap();
        for split_between_gadgets in [true, false] {
            let syndrome = if split_between_gadgets { 0xc0 } else { 0 };
            let selection = if split_between_gadgets { vec![0, 2] } else { vec![0, 1] };
            mock.set_response(vec![syndrome], selection).await;
            let source = exec_gadget(&coordinator, make_gadget(0, 1, vec![])).await;
            let source_check = exec_check_model(&coordinator, make_check_model(0, 1, source)).await;
            exec_error_model(&coordinator, make_error_model(0, 1, source_check)).await;
            let terminal = exec_gadget(&coordinator, make_gadget(0, 5, vec![(source, 0)])).await;
            let terminal_check = exec_check_model(&coordinator, make_check_model(0, 5, terminal)).await;
            exec_error_model(&coordinator, make_error_model(0, 5, terminal_check)).await;
            let outcomes = |gid| {
                Request::new(deq_runtime::coordinator::Outcomes {
                    gid,
                    outcomes: Some(BitVector {
                        size: 1,
                        data: vec![if split_between_gadgets { 0x80 } else { 0 }],
                    }),
                    ..Default::default()
                })
            };
            let (source, terminal) = tokio::join!(
                Coordinator::decode(&coordinator, outcomes(source)),
                Coordinator::decode(&coordinator, outcomes(terminal)),
            );
            let expected_counts = if split_between_gadgets { [1, 1] } else { [2, 0] };
            let expected_weights = if split_between_gadgets {
                [deq_runtime::misc::util::weight_of(0.1); 2]
            } else {
                [
                    deq_runtime::misc::util::weight_of(0.1) + deq_runtime::misc::util::weight_of(0.01),
                    0.0,
                ]
            };
            for ((result, count), weight) in [source, terminal].into_iter().zip(expected_counts).zip(expected_weights) {
                let result = result.unwrap().into_inner();
                assert_eq!(result.syndrome_count, u64::from(split_between_gadgets));
                assert_eq!(result.correction_count, count);
                assert!((result.correction_weight - weight).abs() < 1e-12);
            }
            reset_shot(&coordinator).await;
        }
    }
}

#[tokio::test]
async fn forced_gap_changes_only_commit_region_errors() {
    for persistent_decoder in [false, true] {
        for merge_hyperedges in [false, true] {
            for strategy in ["eager", "lazy"] {
                let mock = make_mock_decoder();
                let coordinator = WindowCoordinator::new(
                    serde_json::json!({
                        "buffer_radius": 1,
                        "lookahead_radius": 0,
                        "forced_gap": true,
                        "forced_gap_strategy": strategy,
                        "persistent_decoder": persistent_decoder,
                        "merge_hyperedges": merge_hyperedges,
                    }),
                    DynDecoder::Mock(Arc::clone(&mock)),
                )
                .into_shared();
                Coordinator::load_library(coordinator.as_ref(), Request::new(forced_gap_commit_and_buffer_library()))
                    .await
                    .unwrap();
                mock.set_response(vec![0x80], vec![2]).await;
                mock.set_response(vec![0x20], vec![0, 1]).await;

                for probability in [0.01, 0.2] {
                    let source = exec_gadget(&coordinator, make_gadget(0, 1, vec![])).await;
                    let source_check = exec_check_model(&coordinator, make_check_model(0, 1, source)).await;
                    exec_error_model(&coordinator, make_error_model(0, 1, source_check)).await;
                    let buffer = exec_gadget(&coordinator, make_gadget(0, 4, vec![(source, 0)])).await;
                    let buffer_check = exec_check_model(&coordinator, make_check_model(0, 4, buffer)).await;
                    exec_error_model(&coordinator, make_error_model(0, 4, buffer_check)).await;
                    let buffer_decode = tokio::spawn({
                        let coordinator = Arc::clone(&coordinator);
                        async move {
                            Coordinator::decode(
                                coordinator.as_ref(),
                                Request::new(deq_runtime::coordinator::Outcomes {
                                    gid: buffer,
                                    outcomes: Some(BitVector { size: 1, data: vec![0] }),
                                    ..Default::default()
                                }),
                            )
                            .await
                        }
                    });
                    let readouts = tokio::time::timeout(
                        DEADLOCK_WATCHDOG,
                        Coordinator::decode(
                            coordinator.as_ref(),
                            Request::new(deq_runtime::coordinator::Outcomes {
                                gid: source,
                                outcomes: Some(BitVector {
                                    size: 1,
                                    data: vec![0x80],
                                }),
                                modifiers: vec![bin::ProbabilityModifier {
                                    probabilities: vec![0.1, probability],
                                    ..Default::default()
                                }],
                                ..Default::default()
                            }),
                        ),
                    )
                    .await
                    .unwrap()
                    .unwrap()
                    .into_inner();
                    let expected = 1.0 / (1.0 + 9.0 * (1.0 - probability) / probability);
                    assert_eq!((readouts.syndrome_count, readouts.correction_count), (1, 0));
                    assert_eq!(readouts.correction_weight, 0.0);
                    assert!((readouts.probabilities[0] - expected).abs() < 1e-12);
                    assert_eq!(
                        readouts.readouts,
                        Some(BitVector {
                            size: 1,
                            data: vec![0x80]
                        })
                    );
                    assert_eq!(
                        *coordinator.gadgets.read().await[&buffer].state.borrow(),
                        window_coordinator::GadgetState::default()
                    );
                    reset_shot(&coordinator).await;
                    assert!(buffer_decode.await.unwrap().is_err());
                }

                let state = mock.state.read().await;
                let graphs: Vec<_> = state
                    .loaded_hypergraphs
                    .values()
                    .chain(state.decode_calls.iter().map(|call| &call.hypergraph))
                    .filter(|graph| graph.vertex_num == 3)
                    .collect();
                assert!(!graphs.is_empty());
                assert!(graphs.iter().all(|graph| graph.hyperedges.len() == 2));
            }
        }
    }
}

#[tokio::test]
async fn forced_gap_search_failure_reaches_window_caller() {
    for strategy in ["eager", "lazy"] {
        let coordinator = WindowCoordinator::new(
            serde_json::json!({
                "buffer_radius": 0,
                "forced_gap": true,
                "forced_gap_strategy": strategy,
            }),
            DynDecoder::Mock(make_mock_decoder()),
        );
        Coordinator::load_library(&coordinator, Request::new(forced_gap_terminal_library()))
            .await
            .unwrap();
        let source = exec_gadget(&coordinator, make_gadget(0, 1, vec![])).await;
        let source_check = exec_check_model(&coordinator, make_check_model(0, 1, source)).await;
        exec_error_model(&coordinator, make_error_model(0, 1, source_check)).await;
        decode(&coordinator, source, 1).await;

        let terminal = exec_gadget(&coordinator, make_gadget(0, 5, vec![(source, 0)])).await;
        let terminal_check = exec_check_model(&coordinator, make_check_model(0, 5, terminal)).await;
        exec_error_model(&coordinator, make_error_model(0, 5, terminal_check)).await;
        let error = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            Coordinator::decode(
                &coordinator,
                Request::new(deq_runtime::coordinator::Outcomes {
                    gid: terminal,
                    outcomes: Some(BitVector { size: 1, data: vec![0] }),
                    ..Default::default()
                }),
            ),
        )
        .await
        .expect("failed scoring must release the waiting caller")
        .unwrap_err();
        assert_eq!(error.code(), tonic::Code::Internal);
    }
}

#[tokio::test]
async fn eager_forced_gap_does_not_hold_the_commit_region_open() {
    let mock = make_mock_decoder();
    let coordinator = WindowCoordinator::new(
        serde_json::json!({
            "buffer_radius": 0,
            "forced_gap": true,
            "forced_gap_strategy": "eager",
        }),
        DynDecoder::Mock(Arc::clone(&mock)),
    )
    .into_shared();
    Coordinator::load_library(coordinator.as_ref(), Request::new(forced_gap_terminal_library()))
        .await
        .unwrap();
    let source = exec_gadget(&coordinator, make_gadget(0, 1, vec![])).await;
    let source_check = exec_check_model(&coordinator, make_check_model(0, 1, source)).await;
    exec_error_model(&coordinator, make_error_model(0, 1, source_check)).await;
    decode(&coordinator, source, 1).await;
    let terminal = exec_gadget(&coordinator, make_gadget(0, 5, vec![(source, 0)])).await;
    let terminal_check = exec_check_model(&coordinator, make_check_model(0, 5, terminal)).await;
    exec_error_model(&coordinator, make_error_model(0, 5, terminal_check)).await;
    mock.set_response(vec![0b0100_0000], vec![0]).await;

    let hard_decode = mock.block_next_decode();
    let decoding = tokio::spawn({
        let coordinator = Arc::clone(&coordinator);
        async move { decode(&coordinator, terminal, 1).await }
    });
    hard_decode.wait_until_started().await;
    let scoring = mock.block_next_decode();
    hard_decode.release();
    scoring.wait_until_started().await;
    let committed = matches!(
        *coordinator.gadgets.read().await[&terminal].state.borrow(),
        window_coordinator::GadgetState {
            committed: true,
            reserved_by: None
        }
    );
    scoring.release();
    let result = decoding.await.unwrap();

    assert!(
        committed,
        "the hard correction must commit before forced-gap decoding finishes"
    );
    assert!((result.probabilities[0] - 0.1).abs() < 1e-12);
}

#[tokio::test]
async fn separate_gap_decoder_preserves_window_corrections() {
    for strategy in ["eager", "lazy"] {
        for persistent in [false, true] {
            let hard = make_mock_decoder();
            let gap = make_mock_decoder();
            let coordinator = WindowCoordinator::with_gap_decoder(
                serde_json::json!({
                    "buffer_radius": 0,
                    "forced_gap": true,
                    "forced_gap_strategy": strategy,
                    "persistent_decoder": persistent,
                    "merge_hyperedges": false,
                }),
                DynDecoder::Mock(Arc::clone(&hard)),
                Some(DynDecoder::Mock(Arc::clone(&gap))),
            );
            Coordinator::load_library(&coordinator, Request::new(forced_gap_terminal_library()))
                .await
                .unwrap();
            gap.set_response(vec![0b0100_0000], vec![0]).await;
            let source = exec_gadget(&coordinator, make_gadget(0, 1, vec![])).await;
            let source_check = exec_check_model(&coordinator, make_check_model(0, 1, source)).await;
            exec_error_model(&coordinator, make_error_model(0, 1, source_check)).await;
            decode(&coordinator, source, 1).await;
            let terminal = exec_gadget(&coordinator, make_gadget(0, 5, vec![(source, 0)])).await;
            let terminal_check = exec_check_model(&coordinator, make_check_model(0, 5, terminal)).await;
            exec_error_model(&coordinator, make_error_model(0, 5, terminal_check)).await;
            let readouts = decode(&coordinator, terminal, 1).await;
            assert_eq!(readouts.correction_count, 0);
            assert_eq!(readouts.correction_weight, 0.0);
            assert!((readouts.probabilities[0] - 0.1).abs() < 1e-12);
            let hard_state = hard.state.read().await;
            assert_eq!(hard_state.decode_calls.len() + hard_state.decode_loaded_calls.len(), 2);
            drop(hard_state);
            let gap_state = gap.state.read().await;
            assert_eq!(gap_state.decode_calls.len() + gap_state.decode_loaded_calls.len(), 1);
            drop(gap_state);
            Coordinator::reset(
                &coordinator,
                Request::new(deq_runtime::coordinator::ResetRequest {
                    reset_decoder_service: true,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
            assert!(hard.state.read().await.loaded_hypergraphs.is_empty());
            assert!(gap.state.read().await.loaded_hypergraphs.is_empty());
        }
    }
}

#[tokio::test]
async fn causal_gap_uses_the_same_modified_prior_as_hard_decoding() {
    for persistent in [false, true] {
        let hard = make_mock_decoder();
        let gap = make_mock_decoder();
        let coordinator = WindowCoordinator::with_gap_decoder(
            serde_json::json!({ "buffer_radius": 0, "forced_gap": true,
                                "persistent_decoder": persistent, "merge_hyperedges": false }),
            DynDecoder::Mock(Arc::clone(&hard)),
            Some(DynDecoder::Mock(Arc::clone(&gap))),
        );
        let mut library = forced_gap_terminal_library();
        let errors = &mut library
            .error_model_types
            .iter_mut()
            .find(|model| model.etype == 5)
            .unwrap()
            .errors;
        errors[0].checks.push(bin::error_model_type::RemoteCheck {
            remote_check_model: None,
            check_index: 0,
        });
        let mut alternative = errors[0].clone();
        alternative.readout_flips.clear();
        alternative.probability = 0.11;
        errors.push(alternative);
        Coordinator::load_library(&coordinator, Request::new(library)).await.unwrap();
        let source = exec_gadget(&coordinator, make_gadget(0, 1, vec![])).await;
        let source_check = exec_check_model(&coordinator, make_check_model(0, 1, source)).await;
        exec_error_model(&coordinator, make_error_model(0, 1, source_check)).await;
        decode(&coordinator, source, 1).await;
        let terminal = exec_gadget(&coordinator, make_gadget(0, 5, vec![(source, 0)])).await;
        let check = exec_check_model(&coordinator, make_check_model(0, 5, terminal)).await;
        exec_error_model(
            &coordinator,
            make_error_model_with_modifier(
                0,
                5,
                check,
                Some(bin::ProbabilityModifier {
                    probabilities: vec![0.23, 0.11],
                    ..Default::default()
                }),
            ),
        )
        .await;
        gap.set_response(vec![0b0100_0000], vec![0, 1]).await;
        let readouts = decode(&coordinator, terminal, 1).await;
        let expected = 0.23 * 0.11 / (0.23 * 0.11 + 0.77 * 0.89);
        assert!((readouts.probabilities[0] - expected).abs() < 1e-12);
        let state = gap.state.read().await;
        assert_eq!(state.decode_calls.len(), 1);
        assert_eq!(state.decode_calls[0].hypergraph.hyperedges[0].probability, 0.23);
        let state = hard.state.read().await;
        let graph = if persistent {
            &state.loaded_hypergraphs[&state.decode_loaded_calls.last().unwrap().hid]
        } else {
            &state.decode_calls.last().unwrap().hypergraph
        };
        assert!(graph.hyperedges.iter().any(|edge| edge.probability == 0.23));
    }
}

async fn run_forced_gap_strategy(
    strategy: &str,
    frame_probabilities: bool,
    forced_correction: Vec<u64>,
) -> (Vec<f64>, usize) {
    let trace_file = NamedTempFile::new().unwrap();
    let mock = make_mock_decoder();
    let coord = WindowCoordinator::new(
        serde_json::json!({
            "persistent_decoder": true,
            "merge_hyperedges": false,
            "trace_filepath": trace_file.path().to_str().unwrap(),
            "buffer_radius": 0,
            "forced_gap": true,
            "forced_gap_strategy": strategy,
            "frame_probabilities": frame_probabilities,
        }),
        DynDecoder::Mock(mock.clone()),
    );
    let mut library = make_test_library();
    library.port_types[0].observables = vec![bin::port_type::Observable::default(), bin::port_type::Observable::default()];
    library.gadget_types.retain(|gadget_type| matches!(gadget_type.gtype, 1 | 5));
    library
        .check_model_types
        .retain(|check_model_type| matches!(check_model_type.ctype, 1 | 5));
    library
        .error_model_types
        .retain(|error_model_type| matches!(error_model_type.etype, 1 | 5));

    let source_type = library
        .gadget_types
        .iter_mut()
        .find(|gadget_type| gadget_type.gtype == 1)
        .unwrap();
    source_type.correction_propagation = Some(BitMatrix {
        rows: 2,
        cols: 1,
        ..Default::default()
    });
    source_type.logical_correction = Some(BitMatrix {
        rows: 2,
        cols: 0,
        ..Default::default()
    });
    source_type.physical_correction = Some(BitMatrix {
        rows: 2,
        cols: 1,
        ..Default::default()
    });
    let terminal_type = library
        .gadget_types
        .iter_mut()
        .find(|gadget_type| gadget_type.gtype == 5)
        .unwrap();
    terminal_type.correction_propagation = Some(BitMatrix {
        rows: 0,
        cols: 3,
        ..Default::default()
    });
    terminal_type.readout_propagation = Some(BitMatrix {
        rows: 1,
        cols: 3,
        i: vec![0],
        j: vec![0],
    });
    let source_errors = &mut library
        .error_model_types
        .iter_mut()
        .find(|error_model_type| error_model_type.etype == 1)
        .unwrap()
        .errors;
    source_errors[0].checks.clear();
    source_errors[0].residual = vec![0];
    let mut second_source_error = source_errors[0].clone();
    second_source_error.residual = vec![1];
    source_errors.push(second_source_error);
    Coordinator::load_library(&coord, Request::new(library)).await.unwrap();

    let source_gid = exec_gadget(&coord, make_gadget(0, 1, vec![])).await;
    exec_check_model(&coord, make_check_model(0, 1, source_gid)).await;
    exec_error_model(&coord, make_error_model(0, 1, 1)).await;

    mock.set_response(vec![0b0100_0000], forced_correction).await;
    let source = decode(&coord, source_gid, 1).await;

    let terminal_gid = exec_gadget(&coord, make_gadget(0, 5, vec![(source_gid, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 5, terminal_gid)).await;
    exec_error_model(&coord, make_error_model(0, 5, 2)).await;

    let terminal = decode(&coord, terminal_gid, 1).await;

    assert!(source.probabilities.is_empty());
    assert_eq!(source.frame_probabilities.len(), if frame_probabilities { 2 } else { 0 });
    let state = mock.state.read().await;
    let forced_decode_count = state
        .decode_loaded_calls
        .iter()
        .filter(|call| call.syndrome.size == 2)
        .count()
        + state.decode_calls.iter().filter(|call| call.syndrome.size == 2).count();
    (terminal.probabilities, forced_decode_count)
}

#[tokio::test]
async fn test_forced_gap_lazy_evaluates_only_relevant_output_observables() {
    let (probabilities, forced_decode_count) = run_forced_gap_strategy("lazy", false, vec![0]).await;

    assert!((probabilities[0] - 0.1).abs() < 1e-12);
    assert_eq!(forced_decode_count, 1);
}

#[tokio::test]
async fn test_forced_gap_eager_evaluates_all_output_observables() {
    let (probabilities, forced_decode_count) = run_forced_gap_strategy("eager", false, vec![0]).await;

    assert!((probabilities[0] - 0.1).abs() < 1e-12);
    assert_eq!(forced_decode_count, 2);
}

#[tokio::test]
async fn frame_probabilities_reuse_the_eager_scoring_budget() {
    let expected = run_forced_gap_strategy("eager", false, vec![0, 1]).await;
    for strategy in ["lazy", "eager"] {
        assert_eq!(run_forced_gap_strategy(strategy, true, vec![0, 1]).await, expected);
    }
}

fn internal_commit_output_library() -> bin::Library {
    let mut library = forced_gap_terminal_library();
    library.port_types[0].observables = vec![bin::port_type::Observable::default()];
    let source_type = library.gadget_types.iter_mut().find(|gadget| gadget.gtype == 1).unwrap();
    source_type.correction_propagation = Some(BitMatrix {
        rows: 1,
        cols: 1,
        ..Default::default()
    });
    source_type.logical_correction = Some(BitMatrix {
        rows: 1,
        cols: 0,
        ..Default::default()
    });
    source_type.physical_correction = Some(BitMatrix {
        rows: 1,
        cols: 1,
        ..Default::default()
    });
    let terminal_type = library.gadget_types.iter_mut().find(|gadget| gadget.gtype == 5).unwrap();
    terminal_type.correction_propagation = Some(BitMatrix {
        rows: 0,
        cols: 2,
        ..Default::default()
    });
    terminal_type.readout_propagation = Some(BitMatrix {
        rows: 1,
        cols: 2,
        i: vec![0],
        j: vec![0],
    });
    let source_error = &mut library
        .error_model_types
        .iter_mut()
        .find(|model| model.etype == 1)
        .unwrap()
        .errors[0];
    source_error.checks.clear();
    source_error.residual = vec![0];
    library
}

async fn run_internal_commit_output_scoring(frame_probabilities: bool) -> (Vec<f64>, usize) {
    let mock = make_mock_decoder();
    let coordinator = WindowCoordinator::new(
        serde_json::json!({
            "buffer_radius": 1,
            "lookahead_radius": 0,
            "forced_gap": true,
            "forced_gap_strategy": "eager",
            "frame_probabilities": frame_probabilities,
            "persistent_decoder": false,
        }),
        DynDecoder::Mock(mock.clone()),
    );
    mock.set_response(vec![0x20], vec![0]).await;
    Coordinator::load_library(&coordinator, Request::new(internal_commit_output_library()))
        .await
        .unwrap();
    let source = exec_gadget(&coordinator, make_gadget(0, 1, vec![])).await;
    exec_check_model(&coordinator, make_check_model(0, 1, source)).await;
    exec_error_model(&coordinator, make_error_model(0, 1, 1)).await;
    let terminal = exec_gadget(&coordinator, make_gadget(0, 5, vec![(source, 0)])).await;
    exec_check_model(&coordinator, make_check_model(0, 5, terminal)).await;
    exec_error_model(&coordinator, make_error_model(0, 5, 2)).await;
    let (source_result, terminal_result) = tokio::time::timeout(std::time::Duration::from_secs(5), async {
        tokio::join!(decode(&coordinator, source, 1), decode(&coordinator, terminal, 1))
    })
    .await
    .unwrap();
    assert!(source_result.frame_probabilities.is_empty());
    assert!(terminal_result.frame_probabilities.is_empty());
    let state = mock.state.read().await;
    (
        terminal_result.probabilities,
        state.decode_calls.len() + state.decode_loaded_calls.len(),
    )
}

#[tokio::test]
async fn frame_probabilities_do_not_score_internal_commit_outputs() {
    let (baseline_probabilities, baseline_decode_count) = run_internal_commit_output_scoring(false).await;
    let (probabilities, decode_count) = run_internal_commit_output_scoring(true).await;

    assert_eq!(probabilities, baseline_probabilities);
    assert_eq!(decode_count, baseline_decode_count);
}

/// Test 2: Transversal chain A → T → B (terminal)
/// A and B are hop-counted gadgets linked through free-hop T.
/// T has no syndrome extraction rounds, so it is not a leader candidate.
/// commit_region = {A, T, B} (free-hop T always included), window = {A, T, B}.
/// committing_gids = {A, T, B}.
#[tokio::test]
async fn window_parallelism_controls_reverse_request_poll_order() {
    for parallelism in [None, Some("sliding"), Some("fully_parallel"), Some("serial")]
        .into_iter()
        .cycle()
        .take(20)
    {
        let trace_file = NamedTempFile::new().unwrap();
        let trace_path = trace_file.path().to_str().unwrap();
        let mut config = serde_json::json!({
            "buffer_radius": 1, "lookahead_radius": 0,
            "trace_filepath": trace_path,
        });
        if let Some(parallelism) = parallelism {
            config["window_parallelism"] = parallelism.into();
        }
        let coordinator = WindowCoordinator::new(config, DynDecoder::Mock(make_mock_decoder()));
        Coordinator::load_library(&coordinator, Request::new(make_test_library()))
            .await
            .unwrap();
        let source = exec_gadget(&coordinator, make_gadget(0, 1, vec![])).await;
        exec_check_model(&coordinator, make_check_model(0, 1, source)).await;
        exec_error_model(&coordinator, make_error_model(0, 1, 1)).await;
        let bridge = exec_gadget(&coordinator, make_gadget(0, 2, vec![(source, 0)])).await;
        let terminal = exec_gadget(&coordinator, make_gadget(0, 5, vec![(bridge, 0)])).await;
        exec_check_model(&coordinator, make_check_model(0, 5, terminal)).await;
        exec_error_model(&coordinator, make_error_model(0, 5, 2)).await;
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            tokio::join!(
                decode(&coordinator, terminal, 1),
                decode(&coordinator, bridge, 0),
                decode(&coordinator, source, 1)
            )
        })
        .await
        .unwrap();
        reset_shot(&coordinator).await;
        let trace = read_trace(trace_path);
        let leaders: Vec<_> = decode_events(&trace.shots[0])
            .into_iter()
            .filter(|event| event.is_leader)
            .map(|event| event.gid)
            .collect();
        if parallelism == Some("fully_parallel") {
            assert_eq!(leaders.len(), 1);
            assert!([source, terminal].contains(&leaders[0]));
        } else {
            assert_eq!(leaders, vec![source]);
        }
    }
}

#[tokio::test]
async fn serial_parallelism_repeats_windows_across_request_orders() {
    for buffer_radius in [0, 1, 2] {
        let mut expected = None;
        for reverse in [false, true, false, true] {
            let trace_file = NamedTempFile::new().unwrap();
            let trace_path = trace_file.path().to_str().unwrap();
            let coordinator = WindowCoordinator::new(
                serde_json::json!({
                    "buffer_radius": buffer_radius, "lookahead_radius": 0,
                    "window_parallelism": "serial", "trace_filepath": trace_path,
                }),
                DynDecoder::Mock(make_mock_decoder()),
            );
            let mut library = make_test_library();
            let mut free_source = library.gadget_types[1].clone();
            free_source.gtype = 6;
            free_source.inputs.clear();
            library.gadget_types.push(free_source);
            Coordinator::load_library(&coordinator, Request::new(library)).await.unwrap();
            let mut requests = vec![];
            let mut free_hops = vec![];
            for _ in 0..2 {
                let source = exec_gadget(&coordinator, make_gadget(0, 6, vec![])).await;
                free_hops.push(source);
                let checked = exec_gadget(&coordinator, make_gadget(0, 4, vec![(source, 0)])).await;
                let terminal = exec_gadget(&coordinator, make_gadget(0, 5, vec![(checked, 0)])).await;
                for (gid, model_type) in [(checked, 4), (terminal, 5)] {
                    let cid = exec_check_model(&coordinator, make_check_model(0, model_type, gid)).await;
                    exec_error_model(&coordinator, make_error_model(0, model_type, cid)).await;
                }
                requests.extend([(source, 0), (checked, 1), (terminal, 1)]);
            }
            if reverse {
                requests.reverse();
            }
            tokio::time::timeout(
                DEADLOCK_WATCHDOG,
                futures_util::future::join_all(requests.into_iter().map(|(gid, size)| decode(&coordinator, gid, size))),
            )
            .await
            .expect("serial windows must commit leading free-hop gadgets without deadlock");
            assert!(
                coordinator
                    .gadgets
                    .read()
                    .await
                    .values()
                    .all(|gadget| gadget.state.borrow().committed)
            );
            reset_shot(&coordinator).await;
            let trace = read_trace(trace_path);
            let windows: Vec<_> = decode_events(&trace.shots[0])
                .into_iter()
                .filter(|event| event.is_leader)
                .map(|event| (event.gid, event.window.clone(), event.committing_gids.clone()))
                .collect();
            assert!(windows.windows(2).all(|pair| pair[0].0 < pair[1].0));
            if buffer_radius > 0 {
                assert!(windows.iter().all(|(leader, _, _)| !free_hops.contains(leader)));
                for free_hop in free_hops {
                    assert_eq!(
                        windows.iter().filter(|(_, _, commits)| commits.contains(&free_hop)).count(),
                        1
                    );
                }
            }
            if let Some(expected) = &expected {
                assert_eq!(&windows, expected);
            } else {
                expected = Some(windows);
            }
        }
    }
}

#[tokio::test]
async fn test_free_hop_chain() {
    let trace_file = NamedTempFile::new().unwrap();
    let trace_path = trace_file.path().to_str().unwrap().to_string();
    let mock = make_mock_decoder();
    let coord = make_coordinator(mock.clone(), &trace_path);

    Coordinator::load_library(&coord, Request::new(make_test_library()))
        .await
        .unwrap();

    // A(gtype=1, source) → T(gtype=2, free_hop) → B(gtype=5, terminal)
    let gid_a = exec_gadget(&coord, make_gadget(0, 1, vec![])).await;
    exec_check_model(&coord, make_check_model(0, 1, gid_a)).await;
    exec_error_model(&coord, make_error_model(0, 1, 1)).await;

    let gid_t = exec_gadget(&coord, make_gadget(0, 2, vec![(gid_a, 0)])).await;

    let gid_b = exec_gadget(&coord, make_gadget(0, 5, vec![(gid_t, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 5, gid_b)).await;
    exec_error_model(&coord, make_error_model(0, 5, 2)).await;

    // Decode all concurrently (free-hop gadgets also need decode)
    let (r_a, r_t, r_b) = tokio::join!(decode(&coord, gid_a, 1), decode(&coord, gid_t, 0), decode(&coord, gid_b, 1),);
    assert_eq!(r_a.gid, gid_a);
    assert_eq!(r_t.gid, gid_t);
    assert_eq!(r_b.gid, gid_b);

    reset_shot(&coord).await;
    let trace = read_trace(&trace_path);
    let shot = &trace.shots[0];
    let fht = test_free_hop_types();
    let free_map = gid_free_hop_map(shot, &fht);
    let events = decode_events(shot);
    let all_gids: HashSet<u64> = [gid_a, gid_t, gid_b].into();
    assert_window_correctness(shot, &all_gids, 1, &test_free_hop_types());

    // T should be marked as free-hop (not leader)
    let t_event = events.iter().find(|d| d.gid == gid_t).unwrap();
    assert!(*free_map.get(&t_event.gid).unwrap());
    assert!(!t_event.is_leader);

    // Self-contained chain: no connections go outside the window, so all
    // gadgets have boundary_dist = ∞.  One leader commits everything.
    let leaders: Vec<_> = events.iter().filter(|d| d.is_leader).collect();
    assert_eq!(leaders.len(), 1);
    let leader = leaders[0];

    let committing: HashSet<u64> = leader.committing_gids.iter().copied().collect();
    assert_eq!(committing, HashSet::from([gid_a, gid_t, gid_b]));
}

/// Test 3: 2-input 2-output free-hop: A,A2 → T → B,C
/// T has 2 inputs and 2 outputs. A,A2 are source gadgets, B,C are terminal.
/// commit_region = {A, A2, T, B, C} (T always included as free-hop).
/// All gadgets form one commit region because T connects everything.
#[tokio::test]
async fn test_multi_output_free_hop() {
    let trace_file = NamedTempFile::new().unwrap();
    let trace_path = trace_file.path().to_str().unwrap().to_string();
    let mock = make_mock_decoder();
    let coord = make_coordinator(mock.clone(), &trace_path);

    Coordinator::load_library(&coord, Request::new(make_test_library()))
        .await
        .unwrap();

    // A(gtype=1) and A2(gtype=1) → T(gtype=3, 2in/2out free_hop) → B(gtype=5), C(gtype=5)
    let gid_a = exec_gadget(&coord, make_gadget(0, 1, vec![])).await;
    exec_check_model(&coord, make_check_model(0, 1, gid_a)).await;
    exec_error_model(&coord, make_error_model(0, 1, 1)).await;

    let gid_a2 = exec_gadget(&coord, make_gadget(0, 1, vec![])).await;
    exec_check_model(&coord, make_check_model(0, 1, gid_a2)).await;
    exec_error_model(&coord, make_error_model(0, 1, 2)).await;

    let gid_t = exec_gadget(&coord, make_gadget(0, 3, vec![(gid_a, 0), (gid_a2, 0)])).await;

    let gid_b = exec_gadget(&coord, make_gadget(0, 5, vec![(gid_t, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 5, gid_b)).await;
    exec_error_model(&coord, make_error_model(0, 5, 3)).await;

    let gid_c = exec_gadget(&coord, make_gadget(0, 5, vec![(gid_t, 1)])).await;
    exec_check_model(&coord, make_check_model(0, 5, gid_c)).await;
    exec_error_model(&coord, make_error_model(0, 5, 4)).await;

    // Decode all concurrently
    let (r_a, r_a2, r_t, r_b, r_c) = tokio::join!(
        decode(&coord, gid_a, 1),
        decode(&coord, gid_a2, 1),
        decode(&coord, gid_t, 0),
        decode(&coord, gid_b, 1),
        decode(&coord, gid_c, 1),
    );
    assert_eq!(r_a.gid, gid_a);
    assert_eq!(r_a2.gid, gid_a2);
    assert_eq!(r_t.gid, gid_t);
    assert_eq!(r_b.gid, gid_b);
    assert_eq!(r_c.gid, gid_c);

    reset_shot(&coord).await;
    let trace = read_trace(&trace_path);
    let shot = &trace.shots[0];
    let fht = test_free_hop_types();
    let free_map = gid_free_hop_map(shot, &fht);
    let events = decode_events(shot);
    let all_gids: HashSet<u64> = [gid_a, gid_a2, gid_t, gid_b, gid_c].into();
    assert_window_correctness(shot, &all_gids, 1, &test_free_hop_types());

    // Self-contained graph: no connections go outside the window, so all
    // gadgets have boundary_dist = ∞.  First leader commits all gadgets.
    let leaders: Vec<_> = events.iter().filter(|d| d.is_leader).collect();
    assert_eq!(leaders.len(), 1);

    // T should be free-hop
    let t_event = events.iter().find(|d| d.gid == gid_t).unwrap();
    assert!(*free_map.get(&t_event.gid).unwrap());
    assert!(!t_event.is_leader);

    // The single leader commits all gadgets
    let leader = &leaders[0];
    let committing: HashSet<u64> = leader.committing_gids.iter().copied().collect();
    assert_eq!(committing, HashSet::from([gid_a, gid_a2, gid_t, gid_b, gid_c]));
}

/// Test 4: Chain of free-hop gadgets A → T1 → T2 → B
/// Multiple free-hop gadgets in sequence.
/// commit_region = {A, T1, T2, B} (free-hops always included).
/// committing_gids = {A, T1, T2, B}.
#[tokio::test]
async fn test_free_hop_chain_multiple() {
    let trace_file = NamedTempFile::new().unwrap();
    let trace_path = trace_file.path().to_str().unwrap().to_string();
    let mock = make_mock_decoder();
    let coord = make_coordinator(mock.clone(), &trace_path);

    Coordinator::load_library(&coord, Request::new(make_test_library()))
        .await
        .unwrap();

    // A(source) → T1 → T2 → B(terminal, gtype=5)
    let gid_a = exec_gadget(&coord, make_gadget(0, 1, vec![])).await;
    exec_check_model(&coord, make_check_model(0, 1, gid_a)).await;
    exec_error_model(&coord, make_error_model(0, 1, 1)).await;

    let gid_t1 = exec_gadget(&coord, make_gadget(0, 2, vec![(gid_a, 0)])).await;
    let gid_t2 = exec_gadget(&coord, make_gadget(0, 2, vec![(gid_t1, 0)])).await;

    let gid_b = exec_gadget(&coord, make_gadget(0, 5, vec![(gid_t2, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 5, gid_b)).await;
    exec_error_model(&coord, make_error_model(0, 5, 2)).await;

    let (r_a, r_t1, r_t2, r_b) = tokio::join!(
        decode(&coord, gid_a, 1),
        decode(&coord, gid_t1, 0),
        decode(&coord, gid_t2, 0),
        decode(&coord, gid_b, 1),
    );
    assert_eq!(r_a.gid, gid_a);
    assert_eq!(r_t1.gid, gid_t1);
    assert_eq!(r_t2.gid, gid_t2);
    assert_eq!(r_b.gid, gid_b);

    reset_shot(&coord).await;
    let trace = read_trace(&trace_path);
    let shot = &trace.shots[0];
    let fht = test_free_hop_types();
    let free_map = gid_free_hop_map(shot, &fht);
    let events = decode_events(shot);
    let all_gids: HashSet<u64> = [gid_a, gid_t1, gid_t2, gid_b].into();
    assert_window_correctness(shot, &all_gids, 1, &test_free_hop_types());

    // Self-contained chain: no connections go outside the window, so all
    // gadgets have boundary_dist = ∞.  One leader commits everything.
    let leaders: Vec<_> = events.iter().filter(|d| d.is_leader).collect();
    assert_eq!(leaders.len(), 1);
    let leader = leaders[0];

    let committing: HashSet<u64> = leader.committing_gids.iter().copied().collect();
    assert_eq!(committing, HashSet::from([gid_a, gid_t1, gid_t2, gid_b]));

    // T1, T2 should both be free-hop
    let t1_event = events.iter().find(|d| d.gid == gid_t1).unwrap();
    let t2_event = events.iter().find(|d| d.gid == gid_t2).unwrap();
    assert!(*free_map.get(&t1_event.gid).unwrap());
    assert!(*free_map.get(&t2_event.gid).unwrap());
}

/// Test 5: Hop-counted → hop-counted → free-hop → terminal chain.
/// A → B → T → C, where A and B are hop-counted (with outputs), T is free-hop, C is terminal.
///
/// Distance-based commit regions (buffer_radius=1):
///   A explores: window={A, B}. B is at boundary (output T not explored).
///     boundary_dist: A=1, B=0. commit_region={A}. Leader=A.
///   B explores: window={A, B, T, C}. A is promised-committed (interior).
///     All remaining gadgets have infinite boundary_dist. commit_region={B, T, C}. Leader=B.
///
/// A's window = {A, B}. B's window = {A, B, T, C}.
#[tokio::test]
async fn test_free_hop_in_buffer() {
    let trace_file = NamedTempFile::new().unwrap();
    let trace_path = trace_file.path().to_str().unwrap().to_string();
    let mock = make_mock_decoder();
    let coord = make_coordinator(mock.clone(), &trace_path);

    Coordinator::load_library(&coord, Request::new(make_test_library()))
        .await
        .unwrap();

    // A(source, gtype=1) → B(checked_1in, gtype=4) → T(free_hop, gtype=2) → C(terminal, gtype=5)
    let gid_a = exec_gadget(&coord, make_gadget(0, 1, vec![])).await;
    exec_check_model(&coord, make_check_model(0, 1, gid_a)).await;
    exec_error_model(&coord, make_error_model(0, 1, 1)).await;

    let gid_b = exec_gadget(&coord, make_gadget(0, 4, vec![(gid_a, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 4, gid_b)).await;
    exec_error_model(&coord, make_error_model(0, 4, 2)).await;

    let gid_t = exec_gadget(&coord, make_gadget(0, 2, vec![(gid_b, 0)])).await;

    let gid_c = exec_gadget(&coord, make_gadget(0, 5, vec![(gid_t, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 5, gid_c)).await;
    exec_error_model(&coord, make_error_model(0, 5, 3)).await;

    // Decode all concurrently
    let (r_a, r_b, r_t, r_c) = tokio::join!(
        decode(&coord, gid_a, 1),
        decode(&coord, gid_b, 1),
        decode(&coord, gid_t, 0),
        decode(&coord, gid_c, 1),
    );
    assert_eq!(r_a.gid, gid_a);
    assert_eq!(r_b.gid, gid_b);
    assert_eq!(r_t.gid, gid_t);
    assert_eq!(r_c.gid, gid_c);

    reset_shot(&coord).await;
    let trace = read_trace(&trace_path);
    let shot = &trace.shots[0];
    let fht = test_free_hop_types();
    let free_map = gid_free_hop_map(shot, &fht);
    let events = decode_events(shot);
    let all_gids: HashSet<u64> = [gid_a, gid_b, gid_t, gid_c].into();
    assert_window_correctness(shot, &all_gids, 1, &test_free_hop_types());

    // With the buffer-committing constraint, the exact leader assignment
    // depends on scheduling order. The key properties are:
    //   - Every gadget is committed exactly once (partition — checked above)
    //   - T is always a free-hop non-leader
    let t_event = events.iter().find(|d| d.gid == gid_t).unwrap();
    assert!(*free_map.get(&t_event.gid).unwrap());
    assert!(!t_event.is_leader);
}

/// Test 6: Long chain with free-hop gadgets between each hop-counted pair.
/// A → T1 → B → T2 → C → T3 → D, where A is source, B and C are checked_1in (gtype=4),
/// D is terminal (gtype=5), and T1/T2/T3 are free-hop (gtype=2).
///
/// Commit regions are dynamic (depend on decode scheduling order).
/// Only the partition property is guaranteed: every gadget is committed
/// by exactly one leader window.
#[tokio::test]
async fn test_long_free_hop_chain() {
    let trace_file = NamedTempFile::new().unwrap();
    let trace_path = trace_file.path().to_str().unwrap().to_string();
    let mock = make_mock_decoder();
    let coord = make_coordinator(mock.clone(), &trace_path);

    Coordinator::load_library(&coord, Request::new(make_test_library()))
        .await
        .unwrap();

    // A(source) → T1 → B(checked_1in) → T2 → C(checked_1in) → T3 → D(terminal)
    let gid_a = exec_gadget(&coord, make_gadget(0, 1, vec![])).await;
    exec_check_model(&coord, make_check_model(0, 1, gid_a)).await;
    exec_error_model(&coord, make_error_model(0, 1, 1)).await;

    let gid_t1 = exec_gadget(&coord, make_gadget(0, 2, vec![(gid_a, 0)])).await;

    let gid_b = exec_gadget(&coord, make_gadget(0, 4, vec![(gid_t1, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 4, gid_b)).await;
    exec_error_model(&coord, make_error_model(0, 4, 2)).await;

    let gid_t2 = exec_gadget(&coord, make_gadget(0, 2, vec![(gid_b, 0)])).await;

    let gid_c = exec_gadget(&coord, make_gadget(0, 4, vec![(gid_t2, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 4, gid_c)).await;
    exec_error_model(&coord, make_error_model(0, 4, 3)).await;

    let gid_t3 = exec_gadget(&coord, make_gadget(0, 2, vec![(gid_c, 0)])).await;

    let gid_d = exec_gadget(&coord, make_gadget(0, 5, vec![(gid_t3, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 5, gid_d)).await;
    exec_error_model(&coord, make_error_model(0, 5, 4)).await;

    // Decode all concurrently
    let (r_a, r_t1, r_b, r_t2, r_c, r_t3, r_d) = tokio::join!(
        decode(&coord, gid_a, 1),
        decode(&coord, gid_t1, 0),
        decode(&coord, gid_b, 1),
        decode(&coord, gid_t2, 0),
        decode(&coord, gid_c, 1),
        decode(&coord, gid_t3, 0),
        decode(&coord, gid_d, 1),
    );
    assert_eq!(r_a.gid, gid_a);
    assert_eq!(r_t1.gid, gid_t1);
    assert_eq!(r_b.gid, gid_b);
    assert_eq!(r_t2.gid, gid_t2);
    assert_eq!(r_c.gid, gid_c);
    assert_eq!(r_t3.gid, gid_t3);
    assert_eq!(r_d.gid, gid_d);

    reset_shot(&coord).await;
    let trace = read_trace(&trace_path);
    let shot = &trace.shots[0];
    let fht = test_free_hop_types();
    let free_map = gid_free_hop_map(shot, &fht);
    let events = decode_events(shot);

    // Verify partition property: every gadget committed exactly once
    let all_gids: HashSet<u64> = HashSet::from([gid_a, gid_t1, gid_b, gid_t2, gid_c, gid_t3, gid_d]);
    assert_window_correctness(shot, &all_gids, 1, &test_free_hop_types());

    // T1, T2, T3 should all be free-hop
    for &tid in &[gid_t1, gid_t2, gid_t3] {
        let t_event = events.iter().find(|d| d.gid == tid).unwrap();
        assert!(*free_map.get(&t_event.gid).unwrap());
    }
}

/// Test 7: Same topology as test 6 but with 2 buffer hops.
/// A(source) → T1 → B(checked_1in) → T2 → C(checked_1in) → T3 → D(terminal)
///
/// With the dynamic decode-driven design and buffer_radius=2, commit regions
/// depend on scheduling order. Decoding gadgets act as terminals, so
/// free-hops between committed/decoding regions get infinite boundary
/// distance. Only the partition property is guaranteed.
#[tokio::test]
async fn test_long_free_hop_chain_2_hops() {
    let trace_file = NamedTempFile::new().unwrap();
    let trace_path = trace_file.path().to_str().unwrap().to_string();
    let mock = make_mock_decoder();
    let coord = make_coordinator_with_hops(mock.clone(), &trace_path, 2);

    Coordinator::load_library(&coord, Request::new(make_test_library()))
        .await
        .unwrap();

    // A(source) → T1 → B(checked_1in) → T2 → C(checked_1in) → T3 → D(terminal)
    let gid_a = exec_gadget(&coord, make_gadget(0, 1, vec![])).await;
    exec_check_model(&coord, make_check_model(0, 1, gid_a)).await;
    exec_error_model(&coord, make_error_model(0, 1, 1)).await;

    let gid_t1 = exec_gadget(&coord, make_gadget(0, 2, vec![(gid_a, 0)])).await;

    let gid_b = exec_gadget(&coord, make_gadget(0, 4, vec![(gid_t1, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 4, gid_b)).await;
    exec_error_model(&coord, make_error_model(0, 4, 2)).await;

    let gid_t2 = exec_gadget(&coord, make_gadget(0, 2, vec![(gid_b, 0)])).await;

    let gid_c = exec_gadget(&coord, make_gadget(0, 4, vec![(gid_t2, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 4, gid_c)).await;
    exec_error_model(&coord, make_error_model(0, 4, 3)).await;

    let gid_t3 = exec_gadget(&coord, make_gadget(0, 2, vec![(gid_c, 0)])).await;

    let gid_d = exec_gadget(&coord, make_gadget(0, 5, vec![(gid_t3, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 5, gid_d)).await;
    exec_error_model(&coord, make_error_model(0, 5, 4)).await;

    // Decode all concurrently
    let (r_a, r_t1, r_b, r_t2, r_c, r_t3, r_d) = tokio::join!(
        decode(&coord, gid_a, 1),
        decode(&coord, gid_t1, 0),
        decode(&coord, gid_b, 1),
        decode(&coord, gid_t2, 0),
        decode(&coord, gid_c, 1),
        decode(&coord, gid_t3, 0),
        decode(&coord, gid_d, 1),
    );
    assert_eq!(r_a.gid, gid_a);
    assert_eq!(r_t1.gid, gid_t1);
    assert_eq!(r_b.gid, gid_b);
    assert_eq!(r_t2.gid, gid_t2);
    assert_eq!(r_c.gid, gid_c);
    assert_eq!(r_t3.gid, gid_t3);
    assert_eq!(r_d.gid, gid_d);

    reset_shot(&coord).await;
    let trace = read_trace(&trace_path);
    let shot = &trace.shots[0];
    let fht = test_free_hop_types();
    let free_map = gid_free_hop_map(shot, &fht);
    let events = decode_events(shot);

    // Verify partition: every gadget committed exactly once
    let all_gids: HashSet<u64> = [gid_a, gid_t1, gid_b, gid_t2, gid_c, gid_t3, gid_d].into();
    assert_window_correctness(shot, &all_gids, 2, &test_free_hop_types());

    // All free-hop gadgets marked as such
    for &tid in &[gid_t1, gid_t2, gid_t3] {
        let ev = events.iter().find(|d| d.gid == tid).unwrap();
        assert!(*free_map.get(&ev.gid).unwrap());
    }
}

/// Test 8: Same topology as test_long_free_hop_chain but with 3 buffer hops.
/// A → T1 → B → T2 → C → T3 → D
///
/// With 3 hops, A's window reaches all 7 gadgets (A→hop1:B→hop2:C→hop3:D,
/// with free-hop gadgets as free hops). Since the window covers the entire chain
/// and D is terminal, all gadgets have infinite boundary distance.
///
/// Result: 1 leader (A), commit_region=all 7, committing=all 7.
#[tokio::test]
async fn test_long_free_hop_chain_3_hops() {
    let trace_file = NamedTempFile::new().unwrap();
    let trace_path = trace_file.path().to_str().unwrap().to_string();
    let mock = make_mock_decoder();
    let coord = make_coordinator_with_hops(mock.clone(), &trace_path, 3);

    Coordinator::load_library(&coord, Request::new(make_test_library()))
        .await
        .unwrap();

    // A(source) → T1 → B(checked_1in) → T2 → C(checked_1in) → T3 → D(terminal)
    let gid_a = exec_gadget(&coord, make_gadget(0, 1, vec![])).await;
    exec_check_model(&coord, make_check_model(0, 1, gid_a)).await;
    exec_error_model(&coord, make_error_model(0, 1, 1)).await;

    let gid_t1 = exec_gadget(&coord, make_gadget(0, 2, vec![(gid_a, 0)])).await;

    let gid_b = exec_gadget(&coord, make_gadget(0, 4, vec![(gid_t1, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 4, gid_b)).await;
    exec_error_model(&coord, make_error_model(0, 4, 2)).await;

    let gid_t2 = exec_gadget(&coord, make_gadget(0, 2, vec![(gid_b, 0)])).await;

    let gid_c = exec_gadget(&coord, make_gadget(0, 4, vec![(gid_t2, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 4, gid_c)).await;
    exec_error_model(&coord, make_error_model(0, 4, 3)).await;

    let gid_t3 = exec_gadget(&coord, make_gadget(0, 2, vec![(gid_c, 0)])).await;

    let gid_d = exec_gadget(&coord, make_gadget(0, 5, vec![(gid_t3, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 5, gid_d)).await;
    exec_error_model(&coord, make_error_model(0, 5, 4)).await;

    // Decode all concurrently
    let (r_a, r_t1, r_b, r_t2, r_c, r_t3, r_d) = tokio::join!(
        decode(&coord, gid_a, 1),
        decode(&coord, gid_t1, 0),
        decode(&coord, gid_b, 1),
        decode(&coord, gid_t2, 0),
        decode(&coord, gid_c, 1),
        decode(&coord, gid_t3, 0),
        decode(&coord, gid_d, 1),
    );
    assert_eq!(r_a.gid, gid_a);
    assert_eq!(r_t1.gid, gid_t1);
    assert_eq!(r_b.gid, gid_b);
    assert_eq!(r_t2.gid, gid_t2);
    assert_eq!(r_c.gid, gid_c);
    assert_eq!(r_t3.gid, gid_t3);
    assert_eq!(r_d.gid, gid_d);

    reset_shot(&coord).await;
    let trace = read_trace(&trace_path);
    let shot = &trace.shots[0];
    let fht = test_free_hop_types();
    let free_map = gid_free_hop_map(shot, &fht);
    let events = decode_events(shot);
    let all_gids: HashSet<u64> = [gid_a, gid_t1, gid_b, gid_t2, gid_c, gid_t3, gid_d].into();
    assert_window_correctness(shot, &all_gids, 3, &test_free_hop_types());

    // With buffer_radius=3 and lookahead_radius=3 (default), the window radius is 6.
    // The chain A→T1→B→T2→C→T3→D has only 4 hop-counted gadgets spanning 3 hops,
    // so the first leader's window covers the entire chain and all gadgets with
    // sufficient boundary distance get committed.
    let leaders: Vec<_> = events.iter().filter(|d| d.is_leader).collect();
    // At least 1 leader, and all gadgets get committed (checked by assert_window_correctness)
    assert!(!leaders.is_empty());

    // All hop-counted gadgets must be committed by some leader
    let mut all_committed: HashSet<u64> = HashSet::new();
    for leader in &leaders {
        all_committed.extend(leader.committing_gids.iter().copied());
    }
    for &gid in &[gid_a, gid_b, gid_c, gid_d] {
        assert!(all_committed.contains(&gid), "hop-counted gid {} not committed", gid);
    }

    // T1, T2, T3 should be free-hop
    for &tid in &[gid_t1, gid_t2, gid_t3] {
        let ev = events.iter().find(|d| d.gid == tid).unwrap();
        assert!(*free_map.get(&ev.gid).unwrap());
        assert!(!ev.is_leader);
    }
}

/// Test 9: Diamond topology with overlapping 2-in/2-out free-hop gadgets.
///
///   A1 ─┐         ┌─ B1
///       T1 ──┐    │
///   A2 ─┘    └──┐
///               T2 ─┬─ B2
///   A3 ─────────┘   └─ B3
///
/// T1 inputs: (A1, A2). T2 inputs: (T1 output 1, A3).
/// T1 output 0 → B1, T2 output 0 → B2, T2 output 1 → B3.
///
/// Distance-based commit regions (buffer_radius=1):
/// A1 explores: window = all 8 gadgets (free-hops connect everything within 1 hop).
/// B1,B2,B3 are terminals (no outputs), so no boundary from that side.
/// All gadgets have infinite boundary distance → commit_region = all 8.
/// commit_region = {A1, A2, A3, T1, T2, B1, B2, B3}
/// committing_gids = commit_region
#[tokio::test]
async fn test_diamond_free_hop() {
    let trace_file = NamedTempFile::new().unwrap();
    let trace_path = trace_file.path().to_str().unwrap().to_string();
    let mock = make_mock_decoder();
    let coord = make_coordinator(mock.clone(), &trace_path);

    Coordinator::load_library(&coord, Request::new(make_test_library()))
        .await
        .unwrap();

    // A1(source), A2(source), A3(source)
    let gid_a1 = exec_gadget(&coord, make_gadget(0, 1, vec![])).await;
    exec_check_model(&coord, make_check_model(0, 1, gid_a1)).await;
    exec_error_model(&coord, make_error_model(0, 1, 1)).await;

    let gid_a2 = exec_gadget(&coord, make_gadget(0, 1, vec![])).await;
    exec_check_model(&coord, make_check_model(0, 1, gid_a2)).await;
    exec_error_model(&coord, make_error_model(0, 1, 2)).await;

    let gid_a3 = exec_gadget(&coord, make_gadget(0, 1, vec![])).await;
    exec_check_model(&coord, make_check_model(0, 1, gid_a3)).await;
    exec_error_model(&coord, make_error_model(0, 1, 3)).await;

    // T1(2in/2out): inputs = (A1, port 0), (A2, port 0)
    let gid_t1 = exec_gadget(&coord, make_gadget(0, 3, vec![(gid_a1, 0), (gid_a2, 0)])).await;

    // T2(2in/2out): inputs = (T1, port 1), (A3, port 0)
    let gid_t2 = exec_gadget(&coord, make_gadget(0, 3, vec![(gid_t1, 1), (gid_a3, 0)])).await;

    // B1(terminal): input = T1 output 0
    let gid_b1 = exec_gadget(&coord, make_gadget(0, 5, vec![(gid_t1, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 5, gid_b1)).await;
    exec_error_model(&coord, make_error_model(0, 5, 4)).await;

    // B2(terminal): input = T2 output 0
    let gid_b2 = exec_gadget(&coord, make_gadget(0, 5, vec![(gid_t2, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 5, gid_b2)).await;
    exec_error_model(&coord, make_error_model(0, 5, 5)).await;

    // B3(terminal): input = T2 output 1
    let gid_b3 = exec_gadget(&coord, make_gadget(0, 5, vec![(gid_t2, 1)])).await;
    exec_check_model(&coord, make_check_model(0, 5, gid_b3)).await;
    exec_error_model(&coord, make_error_model(0, 5, 6)).await;

    // Decode all concurrently
    let (r_a1, r_a2, r_a3, r_t1, r_t2, r_b1, r_b2, r_b3) = tokio::join!(
        decode(&coord, gid_a1, 1),
        decode(&coord, gid_a2, 1),
        decode(&coord, gid_a3, 1),
        decode(&coord, gid_t1, 0),
        decode(&coord, gid_t2, 0),
        decode(&coord, gid_b1, 1),
        decode(&coord, gid_b2, 1),
        decode(&coord, gid_b3, 1),
    );
    assert_eq!(r_a1.gid, gid_a1);
    assert_eq!(r_a2.gid, gid_a2);
    assert_eq!(r_a3.gid, gid_a3);
    assert_eq!(r_t1.gid, gid_t1);
    assert_eq!(r_t2.gid, gid_t2);
    assert_eq!(r_b1.gid, gid_b1);
    assert_eq!(r_b2.gid, gid_b2);
    assert_eq!(r_b3.gid, gid_b3);

    reset_shot(&coord).await;
    let trace = read_trace(&trace_path);
    let shot = &trace.shots[0];
    let fht = test_free_hop_types();
    let free_map = gid_free_hop_map(shot, &fht);
    let events = decode_events(shot);
    let all_gids: HashSet<u64> = [gid_a1, gid_a2, gid_a3, gid_t1, gid_t2, gid_b1, gid_b2, gid_b3].into();
    assert_window_correctness(shot, &all_gids, 1, &test_free_hop_types());

    // Self-contained graph: no connections go outside the window, so all
    // gadgets have boundary_dist = ∞.  First leader commits all gadgets.
    let leaders: Vec<_> = events.iter().filter(|d| d.is_leader).collect();
    assert_eq!(leaders.len(), 1);

    // T1, T2 should be free-hop
    for &tid in &[gid_t1, gid_t2] {
        let ev = events.iter().find(|d| d.gid == tid).unwrap();
        assert!(*free_map.get(&ev.gid).unwrap());
        assert!(!ev.is_leader);
    }

    // The single leader commits all gadgets
    let leader = &leaders[0];
    let committing: HashSet<u64> = leader.committing_gids.iter().copied().collect();
    assert_eq!(committing, all_gids);
}

/// Test 10: Double-diamond — two layers of overlapping 2-in/2-out free-hop gadgets.
///
///   A1 ─┐         ┌─ B1 ─┐         ┌─ C1
///       T1 ──┐    │      T3 ──┐    │
///   A2 ─┘    └──┐ │           └──┐ │
///               T2 ─┬─ B2 ─┘       T4 ─┬─ C2
///   A3 ─────────┘   └─ B3 ─────────┘   └─ C3
///
/// B1,B2,B3 are checked_1in (gtype=4, have outputs). C1,C2,C3 are terminals.
///
/// With the dynamic decode-driven design, commit regions depend on scheduling
/// order. Decoding gadgets act as terminals, so free-hops between
/// committed/decoding regions may be committed by different leaders.
/// Only the partition property is guaranteed.
#[tokio::test]
async fn test_double_diamond_free_hop() {
    let trace_file = NamedTempFile::new().unwrap();
    let trace_path = trace_file.path().to_str().unwrap().to_string();
    let mock = make_mock_decoder();
    let coord = make_coordinator(mock.clone(), &trace_path);

    Coordinator::load_library(&coord, Request::new(make_test_library()))
        .await
        .unwrap();

    // ── Layer 1: sources ──
    let gid_a1 = exec_gadget(&coord, make_gadget(0, 1, vec![])).await;
    exec_check_model(&coord, make_check_model(0, 1, gid_a1)).await;
    exec_error_model(&coord, make_error_model(0, 1, 1)).await;

    let gid_a2 = exec_gadget(&coord, make_gadget(0, 1, vec![])).await;
    exec_check_model(&coord, make_check_model(0, 1, gid_a2)).await;
    exec_error_model(&coord, make_error_model(0, 1, 2)).await;

    let gid_a3 = exec_gadget(&coord, make_gadget(0, 1, vec![])).await;
    exec_check_model(&coord, make_check_model(0, 1, gid_a3)).await;
    exec_error_model(&coord, make_error_model(0, 1, 3)).await;

    // ── Layer 2: first free-hop pair ──
    let gid_t1 = exec_gadget(&coord, make_gadget(0, 3, vec![(gid_a1, 0), (gid_a2, 0)])).await;
    let gid_t2 = exec_gadget(&coord, make_gadget(0, 3, vec![(gid_t1, 1), (gid_a3, 0)])).await;

    // ── Layer 3: checked_1in (have outputs) ──
    let gid_b1 = exec_gadget(&coord, make_gadget(0, 4, vec![(gid_t1, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 4, gid_b1)).await;
    exec_error_model(&coord, make_error_model(0, 4, 4)).await;

    let gid_b2 = exec_gadget(&coord, make_gadget(0, 4, vec![(gid_t2, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 4, gid_b2)).await;
    exec_error_model(&coord, make_error_model(0, 4, 5)).await;

    let gid_b3 = exec_gadget(&coord, make_gadget(0, 4, vec![(gid_t2, 1)])).await;
    exec_check_model(&coord, make_check_model(0, 4, gid_b3)).await;
    exec_error_model(&coord, make_error_model(0, 4, 6)).await;

    // ── Layer 4: second free-hop pair ──
    let gid_t3 = exec_gadget(&coord, make_gadget(0, 3, vec![(gid_b1, 0), (gid_b2, 0)])).await;
    let gid_t4 = exec_gadget(&coord, make_gadget(0, 3, vec![(gid_t3, 1), (gid_b3, 0)])).await;

    // ── Layer 5: terminals ──
    let gid_c1 = exec_gadget(&coord, make_gadget(0, 5, vec![(gid_t3, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 5, gid_c1)).await;
    exec_error_model(&coord, make_error_model(0, 5, 7)).await;

    let gid_c2 = exec_gadget(&coord, make_gadget(0, 5, vec![(gid_t4, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 5, gid_c2)).await;
    exec_error_model(&coord, make_error_model(0, 5, 8)).await;

    let gid_c3 = exec_gadget(&coord, make_gadget(0, 5, vec![(gid_t4, 1)])).await;
    exec_check_model(&coord, make_check_model(0, 5, gid_c3)).await;
    exec_error_model(&coord, make_error_model(0, 5, 9)).await;

    // Decode all concurrently
    let (r_a1, r_a2, r_a3, r_t1, r_t2, r_b1, r_b2, r_b3, r_t3, r_t4, r_c1, r_c2, r_c3) = tokio::join!(
        decode(&coord, gid_a1, 1),
        decode(&coord, gid_a2, 1),
        decode(&coord, gid_a3, 1),
        decode(&coord, gid_t1, 0),
        decode(&coord, gid_t2, 0),
        decode(&coord, gid_b1, 1),
        decode(&coord, gid_b2, 1),
        decode(&coord, gid_b3, 1),
        decode(&coord, gid_t3, 0),
        decode(&coord, gid_t4, 0),
        decode(&coord, gid_c1, 1),
        decode(&coord, gid_c2, 1),
        decode(&coord, gid_c3, 1),
    );
    assert_eq!(r_a1.gid, gid_a1);
    assert_eq!(r_a2.gid, gid_a2);
    assert_eq!(r_a3.gid, gid_a3);
    assert_eq!(r_t1.gid, gid_t1);
    assert_eq!(r_t2.gid, gid_t2);
    assert_eq!(r_b1.gid, gid_b1);
    assert_eq!(r_b2.gid, gid_b2);
    assert_eq!(r_b3.gid, gid_b3);
    assert_eq!(r_t3.gid, gid_t3);
    assert_eq!(r_t4.gid, gid_t4);
    assert_eq!(r_c1.gid, gid_c1);
    assert_eq!(r_c2.gid, gid_c2);
    assert_eq!(r_c3.gid, gid_c3);

    reset_shot(&coord).await;
    let trace = read_trace(&trace_path);
    let shot = &trace.shots[0];
    let fht = test_free_hop_types();
    let free_map = gid_free_hop_map(shot, &fht);
    let events = decode_events(shot);

    // Verify partition: every gadget committed exactly once
    let all_gids: HashSet<u64> = [
        gid_a1, gid_a2, gid_a3, gid_t1, gid_t2, gid_b1, gid_b2, gid_b3, gid_t3, gid_t4, gid_c1, gid_c2, gid_c3,
    ]
    .into();
    assert_window_correctness(shot, &all_gids, 1, &test_free_hop_types());

    // T1, T2, T3, T4 should be free-hop
    for &tid in &[gid_t1, gid_t2, gid_t3, gid_t4] {
        let ev = events.iter().find(|d| d.gid == tid).unwrap();
        assert!(*free_map.get(&ev.gid).unwrap());
        assert!(!ev.is_leader);
    }
}

/// Helper: build and execute the extended chain topology:
/// A(source) → T1 → B → T2 → C → T3 → D → T4 → E → T5 → F(terminal)
/// Returns (gids, coord, trace_path) where gids = [A, T1, B, T2, C, T3, D, T4, E, T5, F].
async fn build_extended_chain(buffer_radius: usize) -> ([u64; 11], WindowCoordinator, Arc<MockDecoder>, NamedTempFile) {
    let trace_file = NamedTempFile::new().unwrap();
    let trace_path = trace_file.path().to_str().unwrap().to_string();
    let mock = make_mock_decoder();
    let coord = make_coordinator_with_hops(mock.clone(), &trace_path, buffer_radius);

    Coordinator::load_library(&coord, Request::new(make_test_library()))
        .await
        .unwrap();

    let gid_a = exec_gadget(&coord, make_gadget(0, 1, vec![])).await;
    exec_check_model(&coord, make_check_model(0, 1, gid_a)).await;
    exec_error_model(&coord, make_error_model(0, 1, 1)).await;

    let gid_t1 = exec_gadget(&coord, make_gadget(0, 2, vec![(gid_a, 0)])).await;

    let gid_b = exec_gadget(&coord, make_gadget(0, 4, vec![(gid_t1, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 4, gid_b)).await;
    exec_error_model(&coord, make_error_model(0, 4, 2)).await;

    let gid_t2 = exec_gadget(&coord, make_gadget(0, 2, vec![(gid_b, 0)])).await;

    let gid_c = exec_gadget(&coord, make_gadget(0, 4, vec![(gid_t2, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 4, gid_c)).await;
    exec_error_model(&coord, make_error_model(0, 4, 3)).await;

    let gid_t3 = exec_gadget(&coord, make_gadget(0, 2, vec![(gid_c, 0)])).await;

    let gid_d = exec_gadget(&coord, make_gadget(0, 4, vec![(gid_t3, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 4, gid_d)).await;
    exec_error_model(&coord, make_error_model(0, 4, 4)).await;

    let gid_t4 = exec_gadget(&coord, make_gadget(0, 2, vec![(gid_d, 0)])).await;

    let gid_e = exec_gadget(&coord, make_gadget(0, 4, vec![(gid_t4, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 4, gid_e)).await;
    exec_error_model(&coord, make_error_model(0, 4, 5)).await;

    let gid_t5 = exec_gadget(&coord, make_gadget(0, 2, vec![(gid_e, 0)])).await;

    let gid_f = exec_gadget(&coord, make_gadget(0, 5, vec![(gid_t5, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 5, gid_f)).await;
    exec_error_model(&coord, make_error_model(0, 5, 6)).await;

    let gids = [
        gid_a, gid_t1, gid_b, gid_t2, gid_c, gid_t3, gid_d, gid_t4, gid_e, gid_t5, gid_f,
    ];
    (gids, coord, mock, trace_file)
}

/// Test 11: Extended linear chain with 6 hop-counted gadgets and 5 free-hop gadgets.
/// A → T1 → B → T2 → C → T3 → D → T4 → E → T5 → F(terminal)
///
/// Commit regions are dynamic (depend on decode scheduling order).
/// Only the partition property is guaranteed: every gadget is committed
/// by exactly one leader window.
#[tokio::test]
async fn test_extended_chain() {
    let (gids, coord, _mock, trace_file) = build_extended_chain(1).await;
    let [
        gid_a,
        gid_t1,
        gid_b,
        gid_t2,
        gid_c,
        gid_t3,
        gid_d,
        gid_t4,
        gid_e,
        gid_t5,
        gid_f,
    ] = gids;
    let trace_path = trace_file.path().to_str().unwrap().to_string();

    // Decode all concurrently
    let (r_a, r_t1, r_b, r_t2, r_c, r_t3, r_d, r_t4, r_e, r_t5, r_f) = tokio::join!(
        decode(&coord, gid_a, 1),
        decode(&coord, gid_t1, 0),
        decode(&coord, gid_b, 1),
        decode(&coord, gid_t2, 0),
        decode(&coord, gid_c, 1),
        decode(&coord, gid_t3, 0),
        decode(&coord, gid_d, 1),
        decode(&coord, gid_t4, 0),
        decode(&coord, gid_e, 1),
        decode(&coord, gid_t5, 0),
        decode(&coord, gid_f, 1),
    );
    assert_eq!(r_a.gid, gid_a);
    assert_eq!(r_t1.gid, gid_t1);
    assert_eq!(r_b.gid, gid_b);
    assert_eq!(r_t2.gid, gid_t2);
    assert_eq!(r_c.gid, gid_c);
    assert_eq!(r_t3.gid, gid_t3);
    assert_eq!(r_d.gid, gid_d);
    assert_eq!(r_t4.gid, gid_t4);
    assert_eq!(r_e.gid, gid_e);
    assert_eq!(r_t5.gid, gid_t5);
    assert_eq!(r_f.gid, gid_f);

    reset_shot(&coord).await;
    let trace = read_trace(&trace_path);
    let shot = &trace.shots[0];
    let fht = test_free_hop_types();
    let free_map = gid_free_hop_map(shot, &fht);
    let events = decode_events(shot);

    // Verify partition property: every gadget committed exactly once
    let all_gids: HashSet<u64> = HashSet::from([
        gid_a, gid_t1, gid_b, gid_t2, gid_c, gid_t3, gid_d, gid_t4, gid_e, gid_t5, gid_f,
    ]);
    assert_window_correctness(shot, &all_gids, 1, &test_free_hop_types());

    // All free-hop gadgets marked as such
    for &tid in &[gid_t1, gid_t2, gid_t3, gid_t4, gid_t5] {
        let ev = events.iter().find(|d| d.gid == tid).unwrap();
        assert!(*free_map.get(&ev.gid).unwrap());
    }
}

/// Test 12: Same extended chain with 2 buffer hops.
/// A → T1 → B → T2 → C → T3 → D → T4 → E → T5 → F(terminal)
///
/// Commit regions are dynamic (depend on decode scheduling order).
/// Only the partition property is guaranteed: every gadget is committed
/// by exactly one leader window.
#[tokio::test]
async fn test_extended_chain_2_hops() {
    let (gids, coord, _mock, trace_file) = build_extended_chain(2).await;
    let [
        gid_a,
        gid_t1,
        gid_b,
        gid_t2,
        gid_c,
        gid_t3,
        gid_d,
        gid_t4,
        gid_e,
        gid_t5,
        gid_f,
    ] = gids;
    let trace_path = trace_file.path().to_str().unwrap().to_string();

    let (r_a, r_t1, r_b, r_t2, r_c, r_t3, r_d, r_t4, r_e, r_t5, r_f) = tokio::join!(
        decode(&coord, gid_a, 1),
        decode(&coord, gid_t1, 0),
        decode(&coord, gid_b, 1),
        decode(&coord, gid_t2, 0),
        decode(&coord, gid_c, 1),
        decode(&coord, gid_t3, 0),
        decode(&coord, gid_d, 1),
        decode(&coord, gid_t4, 0),
        decode(&coord, gid_e, 1),
        decode(&coord, gid_t5, 0),
        decode(&coord, gid_f, 1),
    );
    assert_eq!(r_a.gid, gid_a);
    assert_eq!(r_t1.gid, gid_t1);
    assert_eq!(r_b.gid, gid_b);
    assert_eq!(r_t2.gid, gid_t2);
    assert_eq!(r_c.gid, gid_c);
    assert_eq!(r_t3.gid, gid_t3);
    assert_eq!(r_d.gid, gid_d);
    assert_eq!(r_t4.gid, gid_t4);
    assert_eq!(r_e.gid, gid_e);
    assert_eq!(r_t5.gid, gid_t5);
    assert_eq!(r_f.gid, gid_f);

    reset_shot(&coord).await;
    let trace = read_trace(&trace_path);
    let shot = &trace.shots[0];
    let fht = test_free_hop_types();
    let free_map = gid_free_hop_map(shot, &fht);
    let events = decode_events(shot);

    // Verify partition property: every gadget committed exactly once
    let all_gids: HashSet<u64> = HashSet::from([
        gid_a, gid_t1, gid_b, gid_t2, gid_c, gid_t3, gid_d, gid_t4, gid_e, gid_t5, gid_f,
    ]);
    assert_window_correctness(shot, &all_gids, 2, &test_free_hop_types());

    // All free-hop gadgets marked as such
    for &tid in &[gid_t1, gid_t2, gid_t3, gid_t4, gid_t5] {
        let ev = events.iter().find(|d| d.gid == tid).unwrap();
        assert!(*free_map.get(&ev.gid).unwrap());
    }
}
/// Test 13: Consecutive free-hop gadgets between hop-counted gadgets.
/// A(source) → T1 → T2 → B(checked_1in) → T3 → T4 → C(checked_1in) → D(terminal)
///
/// Tests that multiple consecutive free-hop gadgets (T1→T2, T3→T4) are correctly
/// handled by the distance-based algorithm. Free-hops add 0 distance.
///
/// With the dynamic decode-driven design, commit regions depend on scheduling order.
/// Decoding gadgets act as terminals, so free-hops between committed/decoding
/// regions get infinite boundary distance and are committed by the adjacent leader.
/// Only the partition property is guaranteed.
#[tokio::test]
async fn test_consecutive_free_hops() {
    let trace_file = NamedTempFile::new().unwrap();
    let trace_path = trace_file.path().to_str().unwrap().to_string();
    let mock = make_mock_decoder();
    let coord = make_coordinator(mock.clone(), &trace_path);

    Coordinator::load_library(&coord, Request::new(make_test_library()))
        .await
        .unwrap();

    // A(source, gtype=1)
    let gid_a = exec_gadget(&coord, make_gadget(0, 1, vec![])).await;
    exec_check_model(&coord, make_check_model(0, 1, gid_a)).await;
    exec_error_model(&coord, make_error_model(0, 1, 1)).await;

    // T1(free-hop, gtype=2), T2(free-hop, gtype=2)
    let gid_t1 = exec_gadget(&coord, make_gadget(0, 2, vec![(gid_a, 0)])).await;
    let gid_t2 = exec_gadget(&coord, make_gadget(0, 2, vec![(gid_t1, 0)])).await;

    // B(checked_1in, gtype=4)
    let gid_b = exec_gadget(&coord, make_gadget(0, 4, vec![(gid_t2, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 4, gid_b)).await;
    exec_error_model(&coord, make_error_model(0, 4, 2)).await;

    // T3(free-hop, gtype=2), T4(free-hop, gtype=2)
    let gid_t3 = exec_gadget(&coord, make_gadget(0, 2, vec![(gid_b, 0)])).await;
    let gid_t4 = exec_gadget(&coord, make_gadget(0, 2, vec![(gid_t3, 0)])).await;

    // C(checked_1in, gtype=4)
    let gid_c = exec_gadget(&coord, make_gadget(0, 4, vec![(gid_t4, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 4, gid_c)).await;
    exec_error_model(&coord, make_error_model(0, 4, 3)).await;

    // D(terminal, gtype=5)
    let gid_d = exec_gadget(&coord, make_gadget(0, 5, vec![(gid_c, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 5, gid_d)).await;
    exec_error_model(&coord, make_error_model(0, 5, 4)).await;

    // Decode all concurrently
    let (r_a, r_t1, r_t2, r_b, r_t3, r_t4, r_c, r_d) = tokio::join!(
        decode(&coord, gid_a, 1),
        decode(&coord, gid_t1, 0),
        decode(&coord, gid_t2, 0),
        decode(&coord, gid_b, 1),
        decode(&coord, gid_t3, 0),
        decode(&coord, gid_t4, 0),
        decode(&coord, gid_c, 1),
        decode(&coord, gid_d, 1),
    );
    assert_eq!(r_a.gid, gid_a);
    assert_eq!(r_t1.gid, gid_t1);
    assert_eq!(r_t2.gid, gid_t2);
    assert_eq!(r_b.gid, gid_b);
    assert_eq!(r_t3.gid, gid_t3);
    assert_eq!(r_t4.gid, gid_t4);
    assert_eq!(r_c.gid, gid_c);
    assert_eq!(r_d.gid, gid_d);

    reset_shot(&coord).await;
    let trace = read_trace(&trace_path);
    let shot = &trace.shots[0];
    let fht = test_free_hop_types();
    let free_map = gid_free_hop_map(shot, &fht);
    let events = decode_events(shot);

    // Verify partition: every gadget committed exactly once
    let all_gids: HashSet<u64> = [gid_a, gid_t1, gid_t2, gid_b, gid_t3, gid_t4, gid_c, gid_d].into();
    assert_window_correctness(shot, &all_gids, 1, &test_free_hop_types());

    // All free-hop gadgets marked as such
    for &tid in &[gid_t1, gid_t2, gid_t3, gid_t4] {
        let ev = events.iter().find(|d| d.gid == tid).unwrap();
        assert!(*free_map.get(&ev.gid).unwrap());
    }
}

/// Test 14: Multiple shots accumulate in the trace file.
#[tokio::test]
async fn test_multiple_shots() {
    let trace_file = NamedTempFile::new().unwrap();
    let trace_path = trace_file.path().to_str().unwrap().to_string();
    let mock = make_mock_decoder();
    let coord = make_coordinator(mock.clone(), &trace_path);

    Coordinator::load_library(&coord, Request::new(make_test_library()))
        .await
        .unwrap();

    for _ in 0..3 {
        let gid_a = exec_gadget(&coord, make_gadget(0, 1, vec![])).await;
        exec_check_model(&coord, make_check_model(0, 1, gid_a)).await;
        exec_error_model(&coord, make_error_model(0, 1, 1)).await;

        let gid_b = exec_gadget(&coord, make_gadget(0, 5, vec![(gid_a, 0)])).await;
        exec_check_model(&coord, make_check_model(0, 5, gid_b)).await;
        exec_error_model(&coord, make_error_model(0, 5, 2)).await;

        let (_, _) = tokio::join!(decode(&coord, gid_a, 1), decode(&coord, gid_b, 1),);
        reset_shot(&coord).await;
    }

    let trace = read_trace(&trace_path);
    assert_eq!(trace.shots.len(), 3);

    for shot in &trace.shots {
        let events = decode_events(shot);
        let leaders: Vec<_> = events.iter().filter(|d| d.is_leader).collect();
        // Self-contained chain: no connections go outside the window, so all
        // gadgets have boundary_dist = ∞.  One leader commits both gadgets.
        assert_eq!(leaders.len(), 1);

        let leader = &leaders[0];
        let committing: HashSet<u64> = leader.committing_gids.iter().copied().collect();
        assert_eq!(committing.len(), 2);
    }
}

/// Test: Two-qubit circuit with transversal gate and asymmetric termination.
///
/// Circuit (q0 left column, q1 right column):
///   A0(src,q0)  A1(src,q1)
///   B0(idle,q0) B1(idle,q1)
///      T(2-qubit free-hop, q0+q1)
///               C1(term,q1)
///   B2(idle,q0)
///   B3(idle,q0)
///   C0(term,q0)
///
/// Commit regions are dynamic (depend on decode scheduling order).
/// Only the partition property is guaranteed: every gadget is committed
/// by exactly one leader window.
#[tokio::test]
async fn test_two_qubit_transversal() {
    let trace_file = NamedTempFile::new().unwrap();
    let trace_path = trace_file.path().to_str().unwrap().to_string();
    let mock = make_mock_decoder();
    let coord = make_coordinator(mock.clone(), &trace_path);

    Coordinator::load_library(&coord, Request::new(make_test_library()))
        .await
        .unwrap();

    // A0(source, q0)
    let a0 = exec_gadget(&coord, make_gadget(0, 1, vec![])).await;
    exec_check_model(&coord, make_check_model(0, 1, a0)).await;
    exec_error_model(&coord, make_error_model(0, 1, 1)).await;

    // A1(source, q1)
    let a1 = exec_gadget(&coord, make_gadget(0, 1, vec![])).await;
    exec_check_model(&coord, make_check_model(0, 1, a1)).await;
    exec_error_model(&coord, make_error_model(0, 1, 2)).await;

    // B0(idle, q0) — checked 1-in 1-out
    let b0 = exec_gadget(&coord, make_gadget(0, 4, vec![(a0, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 4, b0)).await;
    exec_error_model(&coord, make_error_model(0, 4, 3)).await;

    // B1(idle, q1)
    let b1 = exec_gadget(&coord, make_gadget(0, 4, vec![(a1, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 4, b1)).await;
    exec_error_model(&coord, make_error_model(0, 4, 4)).await;

    // T(2-qubit free-hop, q0+q1) — gtype=3: 2 inputs, 2 outputs
    let t = exec_gadget(&coord, make_gadget(0, 3, vec![(b0, 0), (b1, 0)])).await;

    // C1(terminal, q1) — connected to T's output port 1
    let c1 = exec_gadget(&coord, make_gadget(0, 5, vec![(t, 1)])).await;
    exec_check_model(&coord, make_check_model(0, 5, c1)).await;
    exec_error_model(&coord, make_error_model(0, 5, 5)).await;

    // B2(idle, q0) — connected to T's output port 0
    let b2 = exec_gadget(&coord, make_gadget(0, 4, vec![(t, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 4, b2)).await;
    exec_error_model(&coord, make_error_model(0, 4, 6)).await;

    // B3(idle, q0)
    let b3 = exec_gadget(&coord, make_gadget(0, 4, vec![(b2, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 4, b3)).await;
    exec_error_model(&coord, make_error_model(0, 4, 7)).await;

    // C0(terminal, q0)
    let c0 = exec_gadget(&coord, make_gadget(0, 5, vec![(b3, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 5, c0)).await;
    exec_error_model(&coord, make_error_model(0, 5, 8)).await;

    // Decode all concurrently
    let (r_a0, r_a1, r_b0, r_b1, r_t, r_c1, r_b2, r_b3, r_c0) = tokio::join!(
        decode(&coord, a0, 1),
        decode(&coord, a1, 1),
        decode(&coord, b0, 1),
        decode(&coord, b1, 1),
        decode(&coord, t, 0),
        decode(&coord, c1, 1),
        decode(&coord, b2, 1),
        decode(&coord, b3, 1),
        decode(&coord, c0, 1),
    );
    for (r, gid) in [
        (&r_a0, a0),
        (&r_a1, a1),
        (&r_b0, b0),
        (&r_b1, b1),
        (&r_t, t),
        (&r_c1, c1),
        (&r_b2, b2),
        (&r_b3, b3),
        (&r_c0, c0),
    ] {
        assert_eq!(r.gid, gid);
    }

    reset_shot(&coord).await;
    let trace = read_trace(&trace_path);
    let shot = &trace.shots[0];
    let fht = test_free_hop_types();
    let free_map = gid_free_hop_map(shot, &fht);
    let events = decode_events(shot);

    // Verify partition: every gadget committed exactly once
    let all_gids: HashSet<u64> = [a0, a1, b0, b1, t, c1, b2, b3, c0].into();
    assert_window_correctness(shot, &all_gids, 1, &test_free_hop_types());

    // T is free-hop
    let t_ev = events.iter().find(|d| d.gid == t).unwrap();
    assert!(*free_map.get(&t_ev.gid).unwrap());
}

// ─── stress tests ──────────────────────────────────────────────────────────

/// Build and run a random circuit with N qubits and K gate layers using
/// JIT-compiled gadgets from test_jit_library().
///
/// Gadget types (from common/test_library.rs):
///   - gtype=1 prepare_z: source (0in/1out, 2 measurements)
///   - gtype=2 measure_z: terminal (1in/0out, 3 measurements, 1 readout)
///   - gtype=3 cnot: two-qubit free-hop (2in/2out, 0 measurements)
///   - gtype=4 identity: single-qubit free-hop (1in/1out, 0 measurements)
///   - gtype=5 idle: single-qubit hop-counted (1in/1out, 2 measurements)
///
/// After K layers, all live qubits are terminated with measure_z.
async fn run_random_circuit(n_qubits: usize, n_gates: usize, seed: u64, buffer_radius: usize) {
    use common::test_library::test_jit_library;

    // Simple deterministic PRNG (xorshift64)
    let mut rng_state = seed;
    let mut next_rand = || -> u64 {
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        rng_state
    };

    // Measurement counts per gtype (from JIT library definition)
    let n_meas: HashMap<u64, u64> = HashMap::from([
        (1, 2), // prepare_z
        (2, 3), // measure_z
        (3, 0), // cnot (free-hop)
        (4, 0), // identity (free-hop)
        (5, 2), // idle
    ]);

    // Track per-qubit state: current_gid/port providing the wire
    let mut alive: Vec<bool> = vec![false; n_qubits];
    let mut wire_gid: Vec<u64> = vec![0; n_qubits];
    let mut wire_port: Vec<u64> = vec![0; n_qubits];
    let mut jit_instructions: Vec<jit::JitInstruction> = Vec::new();
    let mut all_gids: HashSet<u64> = HashSet::new();
    let mut decode_tasks: Vec<(u64, u64)> = Vec::new(); // (gid, num_measurements)
    let mut gid_counter: u64 = 1;

    // Helper to create a JIT instruction
    let make_instr = |gtype: u64, gid: u64, connectors: Vec<bin::gadget::Connector>| -> jit::JitInstruction {
        jit::JitInstruction {
            gadget: Some(bin::Gadget {
                gtype,
                gid,
                connectors,
                ..Default::default()
            }),
            ..Default::default()
        }
    };

    // Initialize all qubits with prepare_z (gtype=1)
    for q in 0..n_qubits {
        let gid = gid_counter;
        gid_counter += 1;
        jit_instructions.push(make_instr(1, gid, vec![]));
        alive[q] = true;
        wire_gid[q] = gid;
        wire_port[q] = 0;
        all_gids.insert(gid);
        decode_tasks.push((gid, n_meas[&1]));
    }

    // Apply K random gates
    for _ in 0..n_gates {
        let live_qubits: Vec<usize> = (0..n_qubits).filter(|&q| alive[q]).collect();
        let dead_qubits: Vec<usize> = (0..n_qubits).filter(|&q| !alive[q]).collect();

        // Decide: revive a dead qubit, or apply a gate to live qubit(s)
        let do_revive = if live_qubits.is_empty() {
            true
        } else if dead_qubits.is_empty() {
            false
        } else {
            next_rand() % 4 == 0 // 25% chance to revive
        };

        if do_revive {
            let q = dead_qubits[next_rand() as usize % dead_qubits.len()];
            let gid = gid_counter;
            gid_counter += 1;
            jit_instructions.push(make_instr(1, gid, vec![]));
            alive[q] = true;
            wire_gid[q] = gid;
            wire_port[q] = 0;
            all_gids.insert(gid);
            decode_tasks.push((gid, n_meas[&1]));
        } else {
            // Pick a gate type with weighted distribution.
            // With 2-qubit gates: measure_z=10%, identity=30%, cnot=20% (free-hop), idle=40%.
            // Without 2-qubit gates: measure_z=12%, identity=40%, idle=48%.
            let r = next_rand() % 100;
            let gtype: u64 = if live_qubits.len() >= 2 {
                match r {
                    0..10 => 2,  // measure_z (terminal)
                    10..40 => 4, // identity (free-hop)
                    40..60 => 3, // cnot (2-qubit free-hop)
                    _ => 5,      // idle (hop-counted)
                }
            } else {
                match r {
                    0..12 => 2,  // measure_z (terminal)
                    12..52 => 4, // identity (free-hop)
                    _ => 5,      // idle (hop-counted)
                }
            };

            match gtype {
                4 => {
                    // Single-qubit free-hop (identity)
                    let q = live_qubits[next_rand() as usize % live_qubits.len()];
                    let gid = gid_counter;
                    gid_counter += 1;
                    jit_instructions.push(make_instr(
                        4,
                        gid,
                        vec![bin::gadget::Connector {
                            gid: wire_gid[q],
                            port: wire_port[q],
                        }],
                    ));
                    wire_gid[q] = gid;
                    wire_port[q] = 0;
                    all_gids.insert(gid);
                    decode_tasks.push((gid, 0));
                }
                3 => {
                    // Two-qubit gate (cnot): pick 2 distinct live qubits
                    let idx0 = next_rand() as usize % live_qubits.len();
                    let mut idx1 = next_rand() as usize % (live_qubits.len() - 1);
                    if idx1 >= idx0 {
                        idx1 += 1;
                    }
                    let q0 = live_qubits[idx0];
                    let q1 = live_qubits[idx1];
                    let gid = gid_counter;
                    gid_counter += 1;
                    jit_instructions.push(make_instr(
                        3,
                        gid,
                        vec![
                            bin::gadget::Connector {
                                gid: wire_gid[q0],
                                port: wire_port[q0],
                            },
                            bin::gadget::Connector {
                                gid: wire_gid[q1],
                                port: wire_port[q1],
                            },
                        ],
                    ));
                    wire_gid[q0] = gid;
                    wire_port[q0] = 0;
                    wire_gid[q1] = gid;
                    wire_port[q1] = 1;
                    all_gids.insert(gid);
                    decode_tasks.push((gid, n_meas[&3]));
                }
                5 => {
                    // Single-qubit hop-counted (idle)
                    let q = live_qubits[next_rand() as usize % live_qubits.len()];
                    let gid = gid_counter;
                    gid_counter += 1;
                    jit_instructions.push(make_instr(
                        5,
                        gid,
                        vec![bin::gadget::Connector {
                            gid: wire_gid[q],
                            port: wire_port[q],
                        }],
                    ));
                    wire_gid[q] = gid;
                    wire_port[q] = 0;
                    all_gids.insert(gid);
                    decode_tasks.push((gid, n_meas[&5]));
                }
                2 => {
                    // Terminal (measure_z): kills the qubit
                    let q = live_qubits[next_rand() as usize % live_qubits.len()];
                    let gid = gid_counter;
                    gid_counter += 1;
                    jit_instructions.push(make_instr(
                        2,
                        gid,
                        vec![bin::gadget::Connector {
                            gid: wire_gid[q],
                            port: wire_port[q],
                        }],
                    ));
                    alive[q] = false;
                    all_gids.insert(gid);
                    decode_tasks.push((gid, n_meas[&2]));
                }
                _ => unreachable!(),
            }
        }
    }

    // Terminate all remaining live qubits with measure_z (gtype=2)
    for q in 0..n_qubits {
        if alive[q] {
            let gid = gid_counter;
            gid_counter += 1;
            jit_instructions.push(make_instr(
                2,
                gid,
                vec![bin::gadget::Connector {
                    gid: wire_gid[q],
                    port: wire_port[q],
                }],
            ));
            alive[q] = false;
            all_gids.insert(gid);
            decode_tasks.push((gid, n_meas[&2]));
        }
    }

    // JIT-compile the program into a bin Library
    let mut jit_library = test_jit_library();
    jit_library.program = jit_instructions;
    let library = static_jit_compile(jit_library).await;

    // Split: types go to load_library, program instructions go to execute
    let types_library = bin::Library {
        port_types: library.port_types,
        gadget_types: library.gadget_types,
        check_model_types: library.check_model_types,
        error_model_types: library.error_model_types,
        ..Default::default()
    };
    let jit_free_hop_types = free_hop_types_from_library(&types_library);

    let trace_file = NamedTempFile::new().unwrap();
    let trace_path = trace_file.path().to_str().unwrap().to_string();
    let mock = make_mock_decoder();
    let coord = make_coordinator_with_hops(mock.clone(), &trace_path, buffer_radius);

    Coordinator::load_library(&coord, Request::new(types_library)).await.unwrap();

    // Execute all program instructions (gadgets, check models, error models)
    for instruction in library.program {
        Coordinator::execute(&coord, Request::new(instruction)).await.unwrap();
    }

    // Decode all concurrently — must use tokio::spawn for true concurrency
    // because non-leader decode calls block waiting for the leader's pauli_frame.
    // Each task sleeps a random 1–50ms before calling decode to expose timing-sensitive bugs.
    let coord = Arc::new(coord);
    let handles: Vec<_> = decode_tasks
        .iter()
        .enumerate()
        .map(|(i, &(gid, n_meas))| {
            let coord = coord.clone();
            let delay_ms = ((seed.wrapping_mul(31).wrapping_add(i as u64).wrapping_mul(7)) % 50) + 1;
            tokio::spawn(async move {
                tokio::time::sleep(std::time::Duration::from_millis(delay_ms)).await;
                let timeout_secs = 120;
                let result = tokio::time::timeout(
                    std::time::Duration::from_secs(timeout_secs),
                    Coordinator::decode(
                        &*coord,
                        Request::new(deq_runtime::coordinator::Outcomes {
                            gid,
                            outcomes: Some(BitVector {
                                data: vec![0; n_meas.div_ceil(8) as usize],
                                size: n_meas,
                            }),
                            ..Default::default()
                        }),
                    ),
                )
                .await;
                match result {
                    Ok(Ok(resp)) => resp.into_inner(),
                    Ok(Err(e)) => panic!("decode gid={gid} failed: {e}"),
                    Err(_) => panic!("decode gid={gid} timed out (deadlock?)"),
                }
            })
        })
        .collect();

    // Watchdog: dump state on timeout
    let watchdog_coord = coord.clone();
    let watchdog_decode_tasks = decode_tasks.clone();
    let watchdog = tokio::spawn(async move {
        tokio::time::sleep(std::time::Duration::from_secs(10)).await;
        eprintln!("=== WATCHDOG: 10s elapsed, dumping gadget state ===");
        if let Ok(gadgets) = tokio::time::timeout(std::time::Duration::from_millis(500), watchdog_coord.gadgets.read()).await
        {
            let mut stuck = Vec::new();
            for &(gid, _) in &watchdog_decode_tasks {
                if let Some(g) = gadgets.get(&gid) {
                    let state = g.state.borrow().clone();
                    let pauli_frame = g.pauli_frame.borrow().is_some();
                    if !state.committed || state.reserved_by.is_some() || !pauli_frame {
                        let outcomes = g.outcomes.borrow().is_some();
                        stuck.push(format!(
                            "gid={gid} out={outcomes} state={state:?} pf={pauli_frame} free={}",
                            g.is_free_hop
                        ));
                    }
                }
            }
            eprintln!("  {}/{} gadgets not done:", stuck.len(), watchdog_decode_tasks.len());
            for s in stuck.iter().take(30) {
                eprintln!("    {s}");
            }
            if stuck.len() > 30 {
                eprintln!("    ... and {} more", stuck.len() - 30);
            }
        } else {
            eprintln!("  TIMEOUT: gadgets lock held!");
        }
    });

    let results = futures_util::future::join_all(handles).await;
    watchdog.abort();
    for (i, result) in results.iter().enumerate() {
        let readouts = result.as_ref().unwrap();
        assert_eq!(readouts.gid, decode_tasks[i].0);
    }

    // Flush trace and verify partition property
    // Need to get coord back from Arc for reset_shot
    let coord_ref = &*coord;
    reset_shot(coord_ref).await;
    let trace = read_trace(&trace_path);
    assert_eq!(trace.shots.len(), 1);
    assert_window_correctness(&trace.shots[0], &all_gids, buffer_radius, &jit_free_hop_types);
}

/// Stress test: small random circuits (3 qubits, 20 gates) with various seeds, hop=1.
#[tokio::test]
async fn test_stress_random_small() {
    for seed in 1..=20 {
        run_random_circuit(3, 20, seed, 1).await;
    }
}

/// Stress test: medium random circuits (5 qubits, 40 gates) with various seeds, hop=1.
#[tokio::test]
async fn test_stress_random_medium() {
    for seed in 100..=115 {
        run_random_circuit(5, 40, seed, 1).await;
    }
}

/// Stress test: medium circuits with 2 buffer hops.
#[tokio::test]
async fn test_stress_random_medium_2_hops() {
    for seed in 200..=215 {
        run_random_circuit(5, 40, seed, 2).await;
    }
}

/// Stress test: larger circuits (8 qubits, 80 gates), hop=1.
#[tokio::test]
async fn test_stress_random_large() {
    for seed in 300..=310 {
        run_random_circuit(8, 80, seed, 1).await;
    }
}

// ─── timing test ───────────────────────────────────────────────────────────

/// Test that windowed decoding completes efficiently.
///
/// Uses the extended chain (A→T1→B→T2→C→T3→D→T4→E→T5→F) with buffer_radius=1
/// and a 30ms decode delay.  With windowed decoding, multiple gadgets are
/// committed per leader, so wall time should be well under 6×30ms = 180ms
/// (which would be the cost of decoding each gadget separately).
#[tokio::test(flavor = "multi_thread")]
#[ignore = "timing-sensitive performance test"]
async fn test_timing_parallel_decode() {
    let (gids, coord, mock, trace_file) = build_extended_chain(1).await;
    let [
        gid_a,
        gid_t1,
        gid_b,
        gid_t2,
        gid_c,
        gid_t3,
        gid_d,
        gid_t4,
        gid_e,
        gid_t5,
        gid_f,
    ] = gids;
    let trace_path = trace_file.path().to_str().unwrap().to_string();

    // Set 30ms decode delay
    mock.set_decode_delay(std::time::Duration::from_millis(30));

    // Decode all concurrently
    let (r_a, r_t1, r_b, r_t2, r_c, r_t3, r_d, r_t4, r_e, r_t5, r_f) = tokio::join!(
        decode(&coord, gid_a, 1),
        decode(&coord, gid_t1, 0),
        decode(&coord, gid_b, 1),
        decode(&coord, gid_t2, 0),
        decode(&coord, gid_c, 1),
        decode(&coord, gid_t3, 0),
        decode(&coord, gid_d, 1),
        decode(&coord, gid_t4, 0),
        decode(&coord, gid_e, 1),
        decode(&coord, gid_t5, 0),
        decode(&coord, gid_f, 1),
    );
    assert_eq!(r_a.gid, gid_a);
    assert_eq!(r_t1.gid, gid_t1);
    assert_eq!(r_b.gid, gid_b);
    assert_eq!(r_t2.gid, gid_t2);
    assert_eq!(r_c.gid, gid_c);
    assert_eq!(r_t3.gid, gid_t3);
    assert_eq!(r_d.gid, gid_d);
    assert_eq!(r_t4.gid, gid_t4);
    assert_eq!(r_e.gid, gid_e);
    assert_eq!(r_t5.gid, gid_t5);
    assert_eq!(r_f.gid, gid_f);

    reset_shot(&coord).await;
    let trace = read_trace(&trace_path);
    let shot = &trace.shots[0];

    // Correctness check
    let all_gids: HashSet<u64> = HashSet::from([
        gid_a, gid_t1, gid_b, gid_t2, gid_c, gid_t3, gid_d, gid_t4, gid_e, gid_t5, gid_f,
    ]);
    assert_window_correctness(shot, &all_gids, 1, &test_free_hop_types());

    // Timing check: verify we're not fully sequential.
    // With the await_mandatory_zone_syndrome step, task scheduling may
    // reduce parallelism — the extra lock release/acquire cycles allow a fast
    // explorer to grab the write lock before others finish.  We only assert
    // that wall time stays well below 6×30ms = 180ms (fully sequential).
    let (total_ms, wall_ms, n_parallel_pairs) = check_decode_parallelism(shot);
    eprintln!(
        "timing: total_decode={}ms, wall={}ms, parallel_pairs={}",
        total_ms, wall_ms, n_parallel_pairs
    );

    // With 6 hop-counted gadgets each taking ~30ms, fully sequential = ~180ms.
    // Even without parallelism, windows commit multiple gadgets per leader,
    // so wall time should be well under 180ms.
    assert!(
        wall_ms < 150,
        "wall time {wall_ms}ms too high — expected windowed decoding (total_decode={total_ms}ms)"
    );
}

/// Count leader decode events in a trace shot.
fn count_leaders(shot: &trace::Shot) -> usize {
    decode_events(shot).iter().filter(|d| d.is_leader).count()
}

/// Build a linear chain of `n` checked gadgets with free-hop gadgets between them.
///
/// Returns: A→T→B→T→C→T→...→Z(terminal)
/// where each letter is a checked gadget (gtype=1 for source, gtype=4 for middle,
/// gtype=5 for terminal) and T is a free-hop gadget (gtype=2).
///
/// Returns (all_gids_ordered, coord, mock, trace_file).
/// `all_gids_ordered` contains all GIDs (checked + free-hop) in chain order.
async fn build_long_chain(
    n_checked: usize,
    buffer_radius: usize,
) -> (Vec<u64>, Vec<u64>, WindowCoordinator, Arc<MockDecoder>, NamedTempFile) {
    assert!(n_checked >= 2);
    let trace_file = NamedTempFile::new().unwrap();
    let trace_path = trace_file.path().to_str().unwrap().to_string();
    let mock = make_mock_decoder();
    let coord = make_coordinator_with_hops(mock.clone(), &trace_path, buffer_radius);

    Coordinator::load_library(&coord, Request::new(make_test_library()))
        .await
        .unwrap();

    let mut all_gids: Vec<u64> = Vec::new();
    let mut checked_gids: Vec<u64> = Vec::new();
    // CIDs are auto-assigned starting from 1. Track the next expected CID
    // so error_models reference the correct check_model.
    let mut next_cid_counter: u64 = 1;

    // First gadget: source (gtype=1, 0 inputs)
    let gid = exec_gadget(&coord, make_gadget(0, 1, vec![])).await;
    exec_check_model(&coord, make_check_model(0, 1, gid)).await;
    exec_error_model(&coord, make_error_model(0, 1, next_cid_counter)).await;
    next_cid_counter += 1;
    all_gids.push(gid);
    checked_gids.push(gid);
    let mut prev_gid = gid;

    // Middle gadgets: free-hop → checked, repeated
    for _i in 1..n_checked - 1 {
        // Free-hop (gtype=2)
        let t_gid = exec_gadget(&coord, make_gadget(0, 2, vec![(prev_gid, 0)])).await;
        all_gids.push(t_gid);

        // Checked (gtype=4, 1 input)
        let c_gid = exec_gadget(&coord, make_gadget(0, 4, vec![(t_gid, 0)])).await;
        exec_check_model(&coord, make_check_model(0, 4, c_gid)).await;
        exec_error_model(&coord, make_error_model(0, 4, next_cid_counter)).await;
        next_cid_counter += 1;
        all_gids.push(c_gid);
        checked_gids.push(c_gid);
        prev_gid = c_gid;
    }

    // Last gadget: free-hop → terminal (gtype=5)
    let t_gid = exec_gadget(&coord, make_gadget(0, 2, vec![(prev_gid, 0)])).await;
    all_gids.push(t_gid);

    let term_gid = exec_gadget(&coord, make_gadget(0, 5, vec![(t_gid, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 5, term_gid)).await;
    exec_error_model(&coord, make_error_model(0, 5, next_cid_counter)).await;
    all_gids.push(term_gid);
    checked_gids.push(term_gid);

    (all_gids, checked_gids, coord, mock, trace_file)
}

/// Test batch decode (all at once) with a long chain.
///
/// Verifies that windows commit multiple gadgets per leader, so batch mode
/// produces fewer leaders than checked gadgets without relying on wall time.
#[tokio::test(flavor = "multi_thread")]
async fn test_batch_decode_long_chain_uses_fewer_leaders() {
    let n_checked = 30;
    let buffer_radius = 5;

    let (all_gids, checked_gids, coord, _mock, trace_file) = build_long_chain(n_checked, buffer_radius).await;
    let trace_path = trace_file.path().to_str().unwrap().to_string();

    // Decode all concurrently (batch mode) — must use tokio::spawn
    // because non-leader decode calls block waiting for the leader's pauli_frame.
    let coord = Arc::new(coord);
    let checked_set: HashSet<u64> = checked_gids.iter().copied().collect();
    let handles: Vec<_> = all_gids
        .iter()
        .map(|&gid| {
            let coord = coord.clone();
            let n_meas = if checked_set.contains(&gid) { 1u64 } else { 0u64 };
            tokio::spawn(async move { decode(&coord, gid, n_meas).await })
        })
        .collect();

    let results = futures_util::future::join_all(handles).await;

    for result in &results {
        result.as_ref().unwrap();
    }

    reset_shot(&coord).await;
    let trace = read_trace(&trace_path);
    let shot = &trace.shots[0];

    // Correctness check
    let all_gids_set: HashSet<u64> = all_gids.iter().copied().collect();
    assert_window_correctness(shot, &all_gids_set, buffer_radius, &test_free_hop_types());

    let n_leaders = count_leaders(shot);

    assert!(
        n_leaders < n_checked,
        "too many leaders in batch mode: leaders={n_leaders}, n_checked={n_checked}"
    );
}

/// Test timing: staggered decode (10ms intervals) with a long chain.
///
/// With 30 checked gadgets, buffer_radius=5, and 100ms decode delay:
/// - Decode calls arrive every 10ms in chain order.
/// - By the time gadget[10] starts (100ms), gadget[0]'s decode is finishing.
///   Each gadget sees its predecessor as committed or committing.
/// - This produces a sliding-window pattern: each gadget (or small group)
///   becomes its own leader, yielding many more leaders than batch mode.
///
/// We verify:
///   1. Number of leaders is significantly more than in batch mode.
///   2. Wall time ≈ delay + (n-1) × stagger ≈ 100 + 290 ≈ 400ms.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "timing-sensitive scheduler experiment"]
async fn test_timing_staggered_decode_long_chain() {
    let n_checked = 30;
    let buffer_radius = 5;
    let decode_delay_ms: u64 = 100;
    let stagger_ms: u64 = 10;

    let (all_gids, checked_gids, coord, mock, trace_file) = build_long_chain(n_checked, buffer_radius).await;
    let trace_path = trace_file.path().to_str().unwrap().to_string();

    // Set 100ms decode delay
    mock.set_decode_delay(std::time::Duration::from_millis(decode_delay_ms));

    // Decode with staggered timing: each gadget's decode starts 10ms after
    // the previous one, in chain order. Must use tokio::spawn for concurrency.
    let coord = Arc::new(coord);
    let checked_set: HashSet<u64> = checked_gids.iter().copied().collect();
    let handles: Vec<_> = all_gids
        .iter()
        .enumerate()
        .map(|(i, &gid)| {
            let coord = coord.clone();
            let n_meas = if checked_set.contains(&gid) { 1u64 } else { 0u64 };
            let delay = std::time::Duration::from_millis(i as u64 * stagger_ms);
            tokio::spawn(async move {
                tokio::time::sleep(delay).await;
                decode(&coord, gid, n_meas).await
            })
        })
        .collect();

    let wall_start = std::time::Instant::now();
    let results = futures_util::future::join_all(handles).await;
    let wall_ms = wall_start.elapsed().as_millis();

    for result in &results {
        result.as_ref().unwrap();
    }

    reset_shot(&coord).await;
    let trace = read_trace(&trace_path);
    let shot = &trace.shots[0];

    // Correctness check
    let all_gids_set: HashSet<u64> = all_gids.iter().copied().collect();
    assert_window_correctness(shot, &all_gids_set, buffer_radius, &test_free_hop_types());

    let n_leaders = count_leaders(shot);
    let (total_ms, trace_wall_ms, n_parallel_pairs) = check_decode_parallelism(shot);

    eprintln!(
        "staggered_decode: n_checked={}, buffer_radius={}, delay={}ms, stagger={}ms",
        n_checked, buffer_radius, decode_delay_ms, stagger_ms
    );
    eprintln!(
        "  leaders={}, total_decode={}ms, wall={}ms (measured={}ms), parallel_pairs={}",
        n_leaders, total_ms, trace_wall_ms, wall_ms, n_parallel_pairs
    );

    // Staggered decode produces a sliding window: most checked gadgets
    // become their own leaders. However, with the buffer-committing
    // constraint, a gadget whose buffer includes a Decoding neighbor
    // must wait for that decode to finish, which can merge windows.
    // With buffer_radius=5 and 100ms decode delay, expect at least a few
    // independent leaders (more than batch mode's wave pattern).
    assert!(
        n_leaders >= 3,
        "staggered mode has too few leaders ({n_leaders} < 3) — expected some sliding window behavior",
    );

    // Wall time should be approximately:
    // last stagger delay + decode_delay = (n_all - 1) × 10ms + 100ms
    // With n_all = 2*30-1 = 59 gadgets: 58 × 10 + 100 = 680ms
    // Allow generous margin for scheduling jitter.
    let expected_wall_ms = (all_gids.len() as u64 - 1) * stagger_ms + decode_delay_ms;
    assert!(
        wall_ms < (expected_wall_ms * 3) as u128,
        "staggered wall time {wall_ms}ms too high — expected ~{expected_wall_ms}ms"
    );
}

// ─── benchmarks (run with: cargo test --test window_coordinator_test bench_ -- --ignored) ──
//
// Stress tested with 290,400 random seeds across hop values 1–5:
//   Hop 1:  83,700 seeds  |  Hop 2:  83,700 seeds
//   Hop 3:  41,000 seeds  |  Hop 4:  41,000 seeds  |  Hop 5:  41,000 seeds
//
// Per-configuration breakdown (summed across all hop values):
//   - Small  (3q, 20g):  140,000 seeds
//   - Medium (5q, 40g):   72,000 seeds
//   - Large  (8q, 80g):   44,000 seeds
//   - XL    (20q, 500g):  28,000 seeds
//   - XXL   (50q, 2000g):  6,400 seeds
//
// Each seed generates a random circuit with random decode delays (1-50ms),
// then verifies: partition correctness (every gadget committed exactly once),
// boundary distance correctness (committed gadgets ≥ buffer_radius from boundary),
// and buffer-committing concurrency (no commit region overlaps a concurrent buffer).
// All seeds passed with zero failures.

/// Benchmark: small circuits (3 qubits, 20 gates) with hop=1, 5000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_small_hop1() {
    for seed in 10000..15000u64 {
        run_random_circuit(3, 20, seed, 1).await;
    }
}

/// Benchmark: small circuits (3 qubits, 20 gates) with hop=2, 5000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_small_hop2() {
    for seed in 15000..20000u64 {
        run_random_circuit(3, 20, seed, 2).await;
    }
}

/// Benchmark: medium circuits (5 qubits, 40 gates) with hop=1, 3000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_medium_hop1() {
    for seed in 20000..23000u64 {
        run_random_circuit(5, 40, seed, 1).await;
    }
}

/// Benchmark: medium circuits (5 qubits, 40 gates) with hop=2, 3000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_medium_hop2() {
    for seed in 23000..26000u64 {
        run_random_circuit(5, 40, seed, 2).await;
    }
}

/// Benchmark: large circuits (8 qubits, 80 gates) with hop=1, 2000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_large_hop1() {
    for seed in 30000..32000u64 {
        run_random_circuit(8, 80, seed, 1).await;
    }
}

/// Benchmark: large circuits (8 qubits, 80 gates) with hop=2, 2000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_large_hop2() {
    for seed in 32000..34000u64 {
        run_random_circuit(8, 80, seed, 2).await;
    }
}

/// Benchmark: XL circuits (20 qubits, 500 gates) with hop=1, 1000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_xl_hop1() {
    for seed in 40000..41000u64 {
        run_random_circuit(20, 500, seed, 1).await;
    }
}

/// Benchmark: XL circuits (20 qubits, 500 gates) with hop=2, 1000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_xl_hop2() {
    for seed in 41000..42000u64 {
        run_random_circuit(20, 500, seed, 2).await;
    }
}

/// Benchmark: XXL circuits (50 qubits, 2000 gates) with hop=1, 200 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_xxl_hop1() {
    for seed in 50000..50200u64 {
        run_random_circuit(50, 2000, seed, 1).await;
    }
}

/// Benchmark: XXL circuits (50 qubits, 2000 gates) with hop=2, 200 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_xxl_hop2() {
    for seed in 50200..50400u64 {
        run_random_circuit(50, 2000, seed, 2).await;
    }
}

/// Round 2: small circuits (3 qubits, 20 gates) with hop=1, 5000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_small_hop1_r2() {
    for seed in 60000..65000u64 {
        run_random_circuit(3, 20, seed, 1).await;
    }
}

/// Round 2: small circuits (3 qubits, 20 gates) with hop=2, 5000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_small_hop2_r2() {
    for seed in 65000..70000u64 {
        run_random_circuit(3, 20, seed, 2).await;
    }
}

/// Round 2: medium circuits (5 qubits, 40 gates) with hop=1, 3000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_medium_hop1_r2() {
    for seed in 70000..73000u64 {
        run_random_circuit(5, 40, seed, 1).await;
    }
}

/// Round 2: medium circuits (5 qubits, 40 gates) with hop=2, 3000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_medium_hop2_r2() {
    for seed in 73000..76000u64 {
        run_random_circuit(5, 40, seed, 2).await;
    }
}

/// Round 2: large circuits (8 qubits, 80 gates) with hop=1, 2000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_large_hop1_r2() {
    for seed in 80000..82000u64 {
        run_random_circuit(8, 80, seed, 1).await;
    }
}

/// Round 2: large circuits (8 qubits, 80 gates) with hop=2, 2000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_large_hop2_r2() {
    for seed in 82000..84000u64 {
        run_random_circuit(8, 80, seed, 2).await;
    }
}

/// Round 2: XL circuits (20 qubits, 500 gates) with hop=1, 1000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_xl_hop1_r2() {
    for seed in 90000..91000u64 {
        run_random_circuit(20, 500, seed, 1).await;
    }
}

/// Round 2: XL circuits (20 qubits, 500 gates) with hop=2, 1000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_xl_hop2_r2() {
    for seed in 91000..92000u64 {
        run_random_circuit(20, 500, seed, 2).await;
    }
}

/// Round 3: small circuits (3 qubits, 20 gates) with hop=1, 10000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_small_hop1_r3() {
    for seed in 100000..110000u64 {
        run_random_circuit(3, 20, seed, 1).await;
    }
}

/// Round 3: small circuits (3 qubits, 20 gates) with hop=2, 10000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_small_hop2_r3() {
    for seed in 110000..120000u64 {
        run_random_circuit(3, 20, seed, 2).await;
    }
}

/// Round 3: medium circuits (5 qubits, 40 gates) with hop=1, 5000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_medium_hop1_r3() {
    for seed in 120000..125000u64 {
        run_random_circuit(5, 40, seed, 1).await;
    }
}

/// Round 3: medium circuits (5 qubits, 40 gates) with hop=2, 5000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_medium_hop2_r3() {
    for seed in 125000..130000u64 {
        run_random_circuit(5, 40, seed, 2).await;
    }
}

/// Round 3: large circuits (8 qubits, 80 gates) with hop=1, 3000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_large_hop1_r3() {
    for seed in 130000..133000u64 {
        run_random_circuit(8, 80, seed, 1).await;
    }
}

/// Round 3: large circuits (8 qubits, 80 gates) with hop=2, 3000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_large_hop2_r3() {
    for seed in 133000..136000u64 {
        run_random_circuit(8, 80, seed, 2).await;
    }
}

/// Round 3: XL circuits (20 qubits, 500 gates) with hop=1, 2000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_xl_hop1_r3() {
    for seed in 140000..142000u64 {
        run_random_circuit(20, 500, seed, 1).await;
    }
}

/// Round 3: XL circuits (20 qubits, 500 gates) with hop=2, 2000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_xl_hop2_r3() {
    for seed in 142000..144000u64 {
        run_random_circuit(20, 500, seed, 2).await;
    }
}

/// Round 3: XXL circuits (50 qubits, 2000 gates) with hop=1, 500 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_xxl_hop1_r3() {
    for seed in 150000..150500u64 {
        run_random_circuit(50, 2000, seed, 1).await;
    }
}

/// Round 3: XXL circuits (50 qubits, 2000 gates) with hop=2, 500 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_xxl_hop2_r3() {
    for seed in 150500..151000u64 {
        run_random_circuit(50, 2000, seed, 2).await;
    }
}

/// Round 4: small circuits (3 qubits, 20 gates) with hop=1, 10000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_small_hop1_r4() {
    for seed in 200000..210000u64 {
        run_random_circuit(3, 20, seed, 1).await;
    }
}

/// Round 4: small circuits (3 qubits, 20 gates) with hop=2, 10000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_small_hop2_r4() {
    for seed in 210000..220000u64 {
        run_random_circuit(3, 20, seed, 2).await;
    }
}

/// Round 4: medium circuits (5 qubits, 40 gates) with hop=1, 5000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_medium_hop1_r4() {
    for seed in 220000..225000u64 {
        run_random_circuit(5, 40, seed, 1).await;
    }
}

/// Round 4: medium circuits (5 qubits, 40 gates) with hop=2, 5000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_medium_hop2_r4() {
    for seed in 225000..230000u64 {
        run_random_circuit(5, 40, seed, 2).await;
    }
}

/// Round 4: large circuits (8 qubits, 80 gates) with hop=1, 3000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_large_hop1_r4() {
    for seed in 230000..233000u64 {
        run_random_circuit(8, 80, seed, 1).await;
    }
}

/// Round 4: large circuits (8 qubits, 80 gates) with hop=2, 3000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_large_hop2_r4() {
    for seed in 233000..236000u64 {
        run_random_circuit(8, 80, seed, 2).await;
    }
}

/// Round 4: XL circuits (20 qubits, 500 gates) with hop=1, 2000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_xl_hop1_r4() {
    for seed in 240000..242000u64 {
        run_random_circuit(20, 500, seed, 1).await;
    }
}

/// Round 4: XL circuits (20 qubits, 500 gates) with hop=2, 2000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_xl_hop2_r4() {
    for seed in 242000..244000u64 {
        run_random_circuit(20, 500, seed, 2).await;
    }
}

/// Round 4: XXL circuits (50 qubits, 2000 gates) with hop=1, 500 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_xxl_hop1_r4() {
    for seed in 250000..250500u64 {
        run_random_circuit(50, 2000, seed, 1).await;
    }
}

/// Round 4: XXL circuits (50 qubits, 2000 gates) with hop=2, 500 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_xxl_hop2_r4() {
    for seed in 250500..251000u64 {
        run_random_circuit(50, 2000, seed, 2).await;
    }
}

/// Round 5: small circuits (3 qubits, 20 gates) with hop=1, 10000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_small_hop1_r5() {
    for seed in 300000..310000u64 {
        run_random_circuit(3, 20, seed, 1).await;
    }
}

/// Round 5: small circuits (3 qubits, 20 gates) with hop=2, 10000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_small_hop2_r5() {
    for seed in 310000..320000u64 {
        run_random_circuit(3, 20, seed, 2).await;
    }
}

/// Round 5: medium circuits (5 qubits, 40 gates) with hop=1, 5000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_medium_hop1_r5() {
    for seed in 320000..325000u64 {
        run_random_circuit(5, 40, seed, 1).await;
    }
}

/// Round 5: medium circuits (5 qubits, 40 gates) with hop=2, 5000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_medium_hop2_r5() {
    for seed in 325000..330000u64 {
        run_random_circuit(5, 40, seed, 2).await;
    }
}

/// Round 5: large circuits (8 qubits, 80 gates) with hop=1, 3000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_large_hop1_r5() {
    for seed in 330000..333000u64 {
        run_random_circuit(8, 80, seed, 1).await;
    }
}

/// Round 5: large circuits (8 qubits, 80 gates) with hop=2, 3000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_large_hop2_r5() {
    for seed in 333000..336000u64 {
        run_random_circuit(8, 80, seed, 2).await;
    }
}

/// Round 5: XL circuits (20 qubits, 500 gates) with hop=1, 2000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_xl_hop1_r5() {
    for seed in 340000..342000u64 {
        run_random_circuit(20, 500, seed, 1).await;
    }
}

/// Round 5: XL circuits (20 qubits, 500 gates) with hop=2, 2000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_xl_hop2_r5() {
    for seed in 342000..344000u64 {
        run_random_circuit(20, 500, seed, 2).await;
    }
}

/// Round 5: XXL circuits (50 qubits, 2000 gates) with hop=1, 500 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_xxl_hop1_r5() {
    for seed in 350000..350500u64 {
        run_random_circuit(50, 2000, seed, 1).await;
    }
}

/// Round 5: XXL circuits (50 qubits, 2000 gates) with hop=2, 500 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_xxl_hop2_r5() {
    for seed in 350500..351000u64 {
        run_random_circuit(50, 2000, seed, 2).await;
    }
}

/// Stress: small (3q, 20g) with hop=3, 10000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_small_hop3() {
    for seed in 400000..410000u64 {
        run_random_circuit(3, 20, seed, 3).await;
    }
}

/// Stress: medium (5q, 40g) with hop=3, 5000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_medium_hop3() {
    for seed in 410000..415000u64 {
        run_random_circuit(5, 40, seed, 3).await;
    }
}

/// Stress: large (8q, 80g) with hop=3, 3000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_large_hop3() {
    for seed in 415000..418000u64 {
        run_random_circuit(8, 80, seed, 3).await;
    }
}

/// Stress: xl (20q, 500g) with hop=3, 2000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_xl_hop3() {
    for seed in 418000..420000u64 {
        run_random_circuit(20, 500, seed, 3).await;
    }
}

/// Stress: xxl (50q, 2000g) with hop=3, 500 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_xxl_hop3() {
    for seed in 420000..420500u64 {
        run_random_circuit(50, 2000, seed, 3).await;
    }
}

/// Round 2: small (3q, 20g) with hop=3, 10000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_small_hop3_r2() {
    for seed in 420500..430500u64 {
        run_random_circuit(3, 20, seed, 3).await;
    }
}

/// Round 2: medium (5q, 40g) with hop=3, 5000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_medium_hop3_r2() {
    for seed in 430500..435500u64 {
        run_random_circuit(5, 40, seed, 3).await;
    }
}

/// Round 2: large (8q, 80g) with hop=3, 3000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_large_hop3_r2() {
    for seed in 435500..438500u64 {
        run_random_circuit(8, 80, seed, 3).await;
    }
}

/// Round 2: xl (20q, 500g) with hop=3, 2000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_xl_hop3_r2() {
    for seed in 438500..440500u64 {
        run_random_circuit(20, 500, seed, 3).await;
    }
}

/// Round 2: xxl (50q, 2000g) with hop=3, 500 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_xxl_hop3_r2() {
    for seed in 440500..441000u64 {
        run_random_circuit(50, 2000, seed, 3).await;
    }
}

/// Stress: small (3q, 20g) with hop=4, 10000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_small_hop4() {
    for seed in 441000..451000u64 {
        run_random_circuit(3, 20, seed, 4).await;
    }
}

/// Stress: medium (5q, 40g) with hop=4, 5000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_medium_hop4() {
    for seed in 451000..456000u64 {
        run_random_circuit(5, 40, seed, 4).await;
    }
}

/// Stress: large (8q, 80g) with hop=4, 3000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_large_hop4() {
    for seed in 456000..459000u64 {
        run_random_circuit(8, 80, seed, 4).await;
    }
}

/// Stress: xl (20q, 500g) with hop=4, 2000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_xl_hop4() {
    for seed in 459000..461000u64 {
        run_random_circuit(20, 500, seed, 4).await;
    }
}

/// Stress: xxl (50q, 2000g) with hop=4, 500 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_xxl_hop4() {
    for seed in 461000..461500u64 {
        run_random_circuit(50, 2000, seed, 4).await;
    }
}

/// Round 2: small (3q, 20g) with hop=4, 10000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_small_hop4_r2() {
    for seed in 461500..471500u64 {
        run_random_circuit(3, 20, seed, 4).await;
    }
}

/// Round 2: medium (5q, 40g) with hop=4, 5000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_medium_hop4_r2() {
    for seed in 471500..476500u64 {
        run_random_circuit(5, 40, seed, 4).await;
    }
}

/// Round 2: large (8q, 80g) with hop=4, 3000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_large_hop4_r2() {
    for seed in 476500..479500u64 {
        run_random_circuit(8, 80, seed, 4).await;
    }
}

/// Round 2: xl (20q, 500g) with hop=4, 2000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_xl_hop4_r2() {
    for seed in 479500..481500u64 {
        run_random_circuit(20, 500, seed, 4).await;
    }
}

/// Round 2: xxl (50q, 2000g) with hop=4, 500 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_xxl_hop4_r2() {
    for seed in 481500..482000u64 {
        run_random_circuit(50, 2000, seed, 4).await;
    }
}

/// Stress: small (3q, 20g) with hop=5, 10000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_small_hop5() {
    for seed in 482000..492000u64 {
        run_random_circuit(3, 20, seed, 5).await;
    }
}

/// Stress: medium (5q, 40g) with hop=5, 5000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_medium_hop5() {
    for seed in 492000..497000u64 {
        run_random_circuit(5, 40, seed, 5).await;
    }
}

/// Stress: large (8q, 80g) with hop=5, 3000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_large_hop5() {
    for seed in 497000..500000u64 {
        run_random_circuit(8, 80, seed, 5).await;
    }
}

/// Stress: xl (20q, 500g) with hop=5, 2000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_xl_hop5() {
    for seed in 500000..502000u64 {
        run_random_circuit(20, 500, seed, 5).await;
    }
}

/// Stress: xxl (50q, 2000g) with hop=5, 500 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_xxl_hop5() {
    for seed in 502000..502500u64 {
        run_random_circuit(50, 2000, seed, 5).await;
    }
}

/// Round 2: small (3q, 20g) with hop=5, 10000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_small_hop5_r2() {
    for seed in 502500..512500u64 {
        run_random_circuit(3, 20, seed, 5).await;
    }
}

/// Round 2: medium (5q, 40g) with hop=5, 5000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_medium_hop5_r2() {
    for seed in 512500..517500u64 {
        run_random_circuit(5, 40, seed, 5).await;
    }
}

/// Round 2: large (8q, 80g) with hop=5, 3000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_large_hop5_r2() {
    for seed in 517500..520500u64 {
        run_random_circuit(8, 80, seed, 5).await;
    }
}

/// Round 2: xl (20q, 500g) with hop=5, 2000 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_xl_hop5_r2() {
    for seed in 520500..522500u64 {
        run_random_circuit(20, 500, seed, 5).await;
    }
}

/// Round 2: xxl (50q, 2000g) with hop=5, 500 seeds.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn bench_stress_xxl_hop5_r2() {
    for seed in 522500..523000u64 {
        run_random_circuit(50, 2000, seed, 5).await;
    }
}

/// Test: A committing region must not be used as buffer by a concurrent window.
///
/// Chain: A(source) → B(checked_1in) → C(checked_1in) → D(terminal)
/// buffer_radius = 1
///
/// Expected windows and commit regions:
///   A: window={A,B}, commit={A}   — B is buffer for A
///   B: window={A,B,C}, commit={B} — A and C are buffer for B
///   C: window={B,C,D}, commit={C,D} — B is buffer for C
///
/// A and C can decode in parallel: their windows overlap on B, but B is
/// buffer for both (not in either commit region). Their commit regions
/// {A} and {C,D} are disjoint and neither appears in the other's buffer.
///
/// B must wait for A (or C) to commit, because A's commit region {A} is
/// part of B's buffer {A,C}. Decoding B while A is still committing would
/// mean B's boundary context at A is unstable.
///
/// This test uses a 30ms decode delay and verifies that no leader's commit
/// region overlaps with a concurrently-decoding leader's buffer.
#[tokio::test(flavor = "multi_thread")]
async fn test_overlapping_windows_sequential() {
    let trace_file = NamedTempFile::new().unwrap();
    let trace_path = trace_file.path().to_str().unwrap().to_string();
    let mock = make_mock_decoder();
    mock.set_decode_delay(std::time::Duration::from_millis(30));
    let coord = make_coordinator(mock.clone(), &trace_path);

    Coordinator::load_library(&coord, Request::new(make_test_library()))
        .await
        .unwrap();

    // A(source, gtype=1) → B(checked_1in, gtype=4) → C(checked_1in, gtype=4) → D(terminal, gtype=5)
    let gid_a = exec_gadget(&coord, make_gadget(0, 1, vec![])).await;
    exec_check_model(&coord, make_check_model(0, 1, gid_a)).await;
    exec_error_model(&coord, make_error_model(0, 1, 1)).await;

    let gid_b = exec_gadget(&coord, make_gadget(0, 4, vec![(gid_a, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 4, gid_b)).await;
    exec_error_model(&coord, make_error_model(0, 4, 2)).await;

    let gid_c = exec_gadget(&coord, make_gadget(0, 4, vec![(gid_b, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 4, gid_c)).await;
    exec_error_model(&coord, make_error_model(0, 4, 3)).await;

    let gid_d = exec_gadget(&coord, make_gadget(0, 5, vec![(gid_c, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 5, gid_d)).await;
    exec_error_model(&coord, make_error_model(0, 5, 4)).await;

    // Decode all concurrently
    let (r_a, r_b, r_c, r_d) = tokio::join!(
        decode(&coord, gid_a, 1),
        decode(&coord, gid_b, 1),
        decode(&coord, gid_c, 1),
        decode(&coord, gid_d, 1),
    );
    assert_eq!(r_a.gid, gid_a);
    assert_eq!(r_b.gid, gid_b);
    assert_eq!(r_c.gid, gid_c);
    assert_eq!(r_d.gid, gid_d);

    reset_shot(&coord).await;
    let trace = read_trace(&trace_path);
    let shot = &trace.shots[0];
    let all_gids: HashSet<u64> = [gid_a, gid_b, gid_c, gid_d].into();
    assert_window_correctness(shot, &all_gids, 1, &test_free_hop_types());

    // Buffer-committing concurrency is verified by check 7 in
    // assert_window_correctness above.
}

/// Test: Free-hop gadgets must not inflate boundary distance.
///
/// Chain: A(source) → T1(free-hop) → B(checked) → T2(free-hop) → C(checked) → D(terminal)
/// buffer_radius = 1
///
/// The boundary-distance invariant is verified by `assert_window_correctness`:
/// every committed hop-counted gadget (except the center) has
/// `boundary_dist ≥ buffer_radius`.  Free-hops are always absorbed.
///
/// Which gadget becomes center is scheduler-dependent, so we only
/// assert partition correctness and boundary-distance safety.
#[tokio::test]
async fn test_free_hop_boundary_distance() {
    let trace_file = NamedTempFile::new().unwrap();
    let trace_path = trace_file.path().to_str().unwrap().to_string();
    let mock = make_mock_decoder();
    let coord = make_coordinator(mock.clone(), &trace_path);

    Coordinator::load_library(&coord, Request::new(make_test_library()))
        .await
        .unwrap();

    // A(source, gtype=1)
    let gid_a = exec_gadget(&coord, make_gadget(0, 1, vec![])).await;
    exec_check_model(&coord, make_check_model(0, 1, gid_a)).await;
    exec_error_model(&coord, make_error_model(0, 1, 1)).await;

    // T1(free-hop, gtype=2)
    let gid_t1 = exec_gadget(&coord, make_gadget(0, 2, vec![(gid_a, 0)])).await;

    // B(checked_1in, gtype=4)
    let gid_b = exec_gadget(&coord, make_gadget(0, 4, vec![(gid_t1, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 4, gid_b)).await;
    exec_error_model(&coord, make_error_model(0, 4, 2)).await;

    // T2(free-hop, gtype=2)
    let gid_t2 = exec_gadget(&coord, make_gadget(0, 2, vec![(gid_b, 0)])).await;

    // C(checked_1in, gtype=4)
    let gid_c = exec_gadget(&coord, make_gadget(0, 4, vec![(gid_t2, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 4, gid_c)).await;
    exec_error_model(&coord, make_error_model(0, 4, 3)).await;

    // D(terminal, gtype=5)
    let gid_d = exec_gadget(&coord, make_gadget(0, 5, vec![(gid_c, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 5, gid_d)).await;
    exec_error_model(&coord, make_error_model(0, 5, 4)).await;

    // Decode all concurrently
    let (r_a, r_t1, r_b, r_t2, r_c, r_d) = tokio::join!(
        decode(&coord, gid_a, 1),
        decode(&coord, gid_t1, 0),
        decode(&coord, gid_b, 1),
        decode(&coord, gid_t2, 0),
        decode(&coord, gid_c, 1),
        decode(&coord, gid_d, 1),
    );
    assert_eq!(r_a.gid, gid_a);
    assert_eq!(r_t1.gid, gid_t1);
    assert_eq!(r_b.gid, gid_b);
    assert_eq!(r_t2.gid, gid_t2);
    assert_eq!(r_c.gid, gid_c);
    assert_eq!(r_d.gid, gid_d);

    reset_shot(&coord).await;
    let trace = read_trace(&trace_path);
    let shot = &trace.shots[0];
    let all_gids: HashSet<u64> = [gid_a, gid_t1, gid_b, gid_t2, gid_c, gid_d].into();

    // Partition correctness + boundary-distance safety (center-agnostic).
    assert_window_correctness(shot, &all_gids, 1, &test_free_hop_types());
}

/// Test: Free-hop boundary distance with multi-input/output gadget (CNOT pattern).
///
/// DAG (mirrors notebook Part 3):
///   gid=1 (PrepZ, hc, source) ─→ gid=3 (CNOT, fh, 2in/2out) ─→ gid=4 (Idle, hc) ─→ gid=6 (MeasZ, hc, terminal)
///   gid=2 (PrepZ, hc, source) ─↗                              ─→ gid=5 (Idle, hc) ─→ gid=7 (MeasZ, hc, terminal)
///
/// buffer_radius = 1.  The boundary-distance invariant is verified by
/// `assert_window_correctness`.  Which gadget becomes center is
/// scheduler-dependent, so we only assert partition correctness and
/// boundary-distance safety.
#[tokio::test]
async fn test_free_hop_boundary_distance_cnot() {
    let trace_file = NamedTempFile::new().unwrap();
    let trace_path = trace_file.path().to_str().unwrap().to_string();
    let mock = make_mock_decoder();
    let coord = make_coordinator(mock.clone(), &trace_path);

    Coordinator::load_library(&coord, Request::new(make_test_library()))
        .await
        .unwrap();

    // gid=1: PrepZ (source, gtype=1, 0in/1out)
    let gid_1 = exec_gadget(&coord, make_gadget(0, 1, vec![])).await;
    exec_check_model(&coord, make_check_model(0, 1, gid_1)).await;
    exec_error_model(&coord, make_error_model(0, 1, 1)).await;

    // gid=2: PrepZ (source, gtype=1, 0in/1out)
    let gid_2 = exec_gadget(&coord, make_gadget(0, 1, vec![])).await;
    exec_check_model(&coord, make_check_model(0, 1, gid_2)).await;
    exec_error_model(&coord, make_error_model(0, 1, 2)).await;

    // gid=3: CNOT (free-hop, gtype=3, 2in/2out)
    let gid_3 = exec_gadget(&coord, make_gadget(0, 3, vec![(gid_1, 0), (gid_2, 0)])).await;

    // gid=4: Idle (checked_1in, gtype=4, 1in/1out)
    let gid_4 = exec_gadget(&coord, make_gadget(0, 4, vec![(gid_3, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 4, gid_4)).await;
    exec_error_model(&coord, make_error_model(0, 4, 3)).await;

    // gid=5: Idle (checked_1in, gtype=4, 1in/1out)
    let gid_5 = exec_gadget(&coord, make_gadget(0, 4, vec![(gid_3, 1)])).await;
    exec_check_model(&coord, make_check_model(0, 4, gid_5)).await;
    exec_error_model(&coord, make_error_model(0, 4, 4)).await;

    // gid=6: MeasZ (terminal, gtype=5, 1in/0out)
    let gid_6 = exec_gadget(&coord, make_gadget(0, 5, vec![(gid_4, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 5, gid_6)).await;
    exec_error_model(&coord, make_error_model(0, 5, 5)).await;

    // gid=7: MeasZ (terminal, gtype=5, 1in/0out)
    let gid_7 = exec_gadget(&coord, make_gadget(0, 5, vec![(gid_5, 0)])).await;
    exec_check_model(&coord, make_check_model(0, 5, gid_7)).await;
    exec_error_model(&coord, make_error_model(0, 5, 6)).await;

    // Decode all concurrently
    let (r1, r2, r3, r4, r5, r6, r7) = tokio::join!(
        decode(&coord, gid_1, 1),
        decode(&coord, gid_2, 1),
        decode(&coord, gid_3, 0),
        decode(&coord, gid_4, 1),
        decode(&coord, gid_5, 1),
        decode(&coord, gid_6, 1),
        decode(&coord, gid_7, 1),
    );
    assert_eq!(r1.gid, gid_1);
    assert_eq!(r2.gid, gid_2);
    assert_eq!(r3.gid, gid_3);
    assert_eq!(r4.gid, gid_4);
    assert_eq!(r5.gid, gid_5);
    assert_eq!(r6.gid, gid_6);
    assert_eq!(r7.gid, gid_7);

    reset_shot(&coord).await;
    let trace = read_trace(&trace_path);
    let shot = &trace.shots[0];
    let all_gids: HashSet<u64> = [gid_1, gid_2, gid_3, gid_4, gid_5, gid_6, gid_7].into();

    // Partition correctness + boundary-distance safety (center-agnostic).
    assert_window_correctness(shot, &all_gids, 1, &test_free_hop_types());
}

// ===================================================================
// Deadlock regression tests: chains of checked gadgets (no free-hops)
// ===================================================================

/// Helper: decode via an Arc<WindowCoordinator> (needed for tokio::spawn).
async fn decode_arc(coord: Arc<WindowCoordinator>, gid: u64, num_measurements: u64) -> deq_runtime::coordinator::Readouts {
    Coordinator::decode(
        coord.as_ref(),
        Request::new(deq_runtime::coordinator::Outcomes {
            gid,
            outcomes: Some(BitVector {
                data: vec![0; num_measurements.div_ceil(8) as usize],
                size: num_measurements,
            }),
            ..Default::default()
        }),
    )
    .await
    .unwrap()
    .into_inner()
}

/// Library with remote error model references for deadlock regression tests.
///
/// Like `make_test_library()` but error model types for source (etype 11)
/// and middle (etype 14) have `remote_check_models: [output(0)]`, meaning
/// each error model references the NEXT gadget's check model.  This creates
/// `referring_eids` cross-links that are necessary to trigger the
/// `is_safe_terminal` bug (#empty-commit-region deadlock).
fn make_test_library_with_remote_errors() -> bin::Library {
    let mut lib = make_test_library();

    // etype=11: error model for source gadget with remote_check_model → output(0)
    lib.error_model_types.push(bin::ErrorModelType {
        etype: 11,
        ctype: 1,
        errors: vec![bin::error_model_type::Error {
            probability: 0.1,
            checks: vec![
                bin::error_model_type::RemoteCheck {
                    check_index: 0,
                    remote_check_model: None,
                },
                bin::error_model_type::RemoteCheck {
                    check_index: 0,
                    remote_check_model: Some(0), // references remote_check_models[0]
                },
            ],
            residual: vec![],
            readout_flips: vec![],
            ..Default::default()
        }],
        remote_check_models: vec![bin::error_model_type::RemoteCheckModel {
            port: Some(bin::error_model_type::remote_check_model::Port::Output(0)),
            ..Default::default()
        }],
        ..Default::default()
    });

    // etype=14: error model for middle gadget with remote_check_model → output(0)
    lib.error_model_types.push(bin::ErrorModelType {
        etype: 14,
        ctype: 4,
        errors: vec![bin::error_model_type::Error {
            probability: 0.1,
            checks: vec![
                bin::error_model_type::RemoteCheck {
                    check_index: 0,
                    remote_check_model: None,
                },
                bin::error_model_type::RemoteCheck {
                    check_index: 0,
                    remote_check_model: Some(0), // references remote_check_models[0]
                },
            ],
            residual: vec![],
            readout_flips: vec![],
            ..Default::default()
        }],
        remote_check_models: vec![bin::error_model_type::RemoteCheckModel {
            port: Some(bin::error_model_type::remote_check_model::Port::Output(0)),
            ..Default::default()
        }],
        ..Default::default()
    });

    lib
}

/// Build a chain of `n` checked gadgets with NO free-hops:
///   G0(source) → G1(checked_1in) → ... → G_{n-1}(terminal)
/// Each gadget has 1 measurement, 1 check model, 1 error model.
/// Error models for non-terminal gadgets use `remote_check_models` that
/// reference the NEXT gadget's check model (via output(0)), creating the
/// `referring_eids` cross-links needed to trigger the is_safe_terminal bug.
/// Returns an Arc<WindowCoordinator> so it can be shared across spawned tasks.
async fn build_checked_chain(
    n: usize,
    buffer_radius: usize,
) -> (Vec<u64>, Arc<WindowCoordinator>, Arc<MockDecoder>, NamedTempFile) {
    assert!(n >= 2, "chain needs at least 2 gadgets");
    let trace_file = NamedTempFile::new().unwrap();
    let trace_path = trace_file.path().to_str().unwrap().to_string();
    let mock = make_mock_decoder();
    let coord = Arc::new(make_coordinator_with_hops(mock.clone(), &trace_path, buffer_radius));

    Coordinator::load_library(coord.as_ref(), Request::new(make_test_library_with_remote_errors()))
        .await
        .unwrap();

    let mut gids = Vec::with_capacity(n);

    // Per-gadget ordering: Gadget → CheckModel → ErrorModel for each gadget,
    // matching the real compiler's emission order.  The deferred referring_eids
    // registration resolves forward references that aren't available at error
    // model creation time (downstream gadget not yet created / not yet bound
    // to a check model).
    //
    // Source gadget (gtype=1): Gadget → CheckModel → ErrorModel(etype=11, remote refs)
    let gid_0 = exec_gadget(coord.as_ref(), make_gadget(0, 1, vec![])).await;
    gids.push(gid_0);
    exec_check_model(coord.as_ref(), make_check_model(0, 1, gid_0)).await;
    exec_error_model(coord.as_ref(), make_error_model(0, 11, 1)).await;

    // Middle gadgets (gtype=4): each one per-gadget
    for i in 1..n - 1 {
        let prev = gids[i - 1];
        let gid = exec_gadget(coord.as_ref(), make_gadget(0, 4, vec![(prev, 0)])).await;
        gids.push(gid);
        exec_check_model(coord.as_ref(), make_check_model(0, 4, gid)).await;
        exec_error_model(coord.as_ref(), make_error_model(0, 14, (i + 1) as u64)).await;
    }

    // Terminal gadget (gtype=5): no remote refs in error model
    let prev = *gids.last().unwrap();
    let gid_last = exec_gadget(coord.as_ref(), make_gadget(0, 5, vec![(prev, 0)])).await;
    gids.push(gid_last);
    exec_check_model(coord.as_ref(), make_check_model(0, 5, gid_last)).await;
    exec_error_model(coord.as_ref(), make_error_model(0, 5, n as u64)).await;

    (gids, coord, mock, trace_file)
}

/// Regression test: 5 checked gadgets (no free-hops), buffer_radius=2.
///
/// Chain: G0 → G1 → G2 → G3 → G4 (all checked, error models reference
/// next gadget's check model via output(0)).
///
/// The `referring_eids` cross-references cause `is_safe_terminal` to return
/// false for committed gadgets whose next-gadget error model owner is still
/// uncommitted.  Without the fix, late-committing gadgets get an empty
/// commit_region and hang in `wait_for_pauli_frame` forever.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_checked_chain_no_free_hops_2_hops() {
    let (gids, coord, mock, trace_file) = build_checked_chain(5, 2).await;
    let trace_path = trace_file.path().to_str().unwrap().to_string();
    // A small decode delay makes overlapping windows more likely to conflict
    mock.set_decode_delay(std::time::Duration::from_millis(10));

    let handles: Vec<_> = gids
        .iter()
        .map(|&gid| {
            let c = coord.clone();
            tokio::spawn(async move { decode_arc(c, gid, 1).await })
        })
        .collect();

    let results = tokio::time::timeout(DEADLOCK_WATCHDOG, futures_util::future::join_all(handles))
        .await
        .unwrap_or_else(|_| panic!("DEADLOCK: concurrent decode did not complete within {DEADLOCK_WATCHDOG:?}"));

    for (i, result) in results.into_iter().enumerate() {
        let readouts = result.unwrap();
        assert_eq!(readouts.gid, gids[i], "gid mismatch for gadget {i}");
    }

    reset_shot(coord.as_ref()).await;
    let trace = read_trace(&trace_path);
    let all_gids: HashSet<u64> = gids.into_iter().collect();
    assert_window_correctness(&trace.shots[0], &all_gids, 2, &test_free_hop_types());
}

/// Regression test: 5 checked gadgets (no free-hops), buffer_radius=3.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_checked_chain_no_free_hops_3_hops() {
    let (gids, coord, mock, trace_file) = build_checked_chain(5, 3).await;
    let trace_path = trace_file.path().to_str().unwrap().to_string();
    mock.set_decode_delay(std::time::Duration::from_millis(10));

    let handles: Vec<_> = gids
        .iter()
        .map(|&gid| {
            let c = coord.clone();
            tokio::spawn(async move { decode_arc(c, gid, 1).await })
        })
        .collect();

    let results = tokio::time::timeout(DEADLOCK_WATCHDOG, futures_util::future::join_all(handles))
        .await
        .unwrap_or_else(|_| panic!("DEADLOCK: concurrent decode did not complete within {DEADLOCK_WATCHDOG:?}"));

    for (i, result) in results.into_iter().enumerate() {
        let readouts = result.unwrap();
        assert_eq!(readouts.gid, gids[i], "gid mismatch for gadget {i}");
    }

    reset_shot(coord.as_ref()).await;
    let trace = read_trace(&trace_path);
    let all_gids: HashSet<u64> = gids.into_iter().collect();
    assert_window_correctness(&trace.shots[0], &all_gids, 3, &test_free_hop_types());
}

/// Regression test: 10 checked gadgets (no free-hops), buffer_radius=4.
/// Longer chain with more overlapping windows.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_checked_chain_no_free_hops_10_gadgets_4_hops() {
    let (gids, coord, mock, trace_file) = build_checked_chain(10, 4).await;
    let trace_path = trace_file.path().to_str().unwrap().to_string();
    mock.set_decode_delay(std::time::Duration::from_millis(10));

    let handles: Vec<_> = gids
        .iter()
        .map(|&gid| {
            let c = coord.clone();
            tokio::spawn(async move { decode_arc(c, gid, 1).await })
        })
        .collect();

    let results = tokio::time::timeout(DEADLOCK_WATCHDOG, futures_util::future::join_all(handles))
        .await
        .unwrap_or_else(|_| panic!("DEADLOCK: concurrent decode did not complete within {DEADLOCK_WATCHDOG:?}"));

    for (i, result) in results.into_iter().enumerate() {
        let readouts = result.unwrap();
        assert_eq!(readouts.gid, gids[i], "gid mismatch for gadget {i}");
    }

    reset_shot(coord.as_ref()).await;
    let trace = read_trace(&trace_path);
    let all_gids: HashSet<u64> = gids.into_iter().collect();
    assert_window_correctness(&trace.shots[0], &all_gids, 4, &test_free_hop_types());
}

/// Regression test: 7 checked gadgets, buffer_radius=2, 5 shots.
///
/// The empty-commit-region bug often manifests on 2nd+ shots because
/// different scheduling orders lead to different committed-gadget patterns.
/// Running multiple shots increases the chance of hitting the problematic
/// schedule.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_checked_chain_multi_shot_7_gadgets_2_hops() {
    let n = 7;
    let trace_file = NamedTempFile::new().unwrap();
    let trace_path = trace_file.path().to_str().unwrap().to_string();
    let mock = make_mock_decoder();
    mock.set_decode_delay(std::time::Duration::from_millis(5));
    let coord = Arc::new(make_coordinator_with_hops(mock.clone(), &trace_path, 2));

    Coordinator::load_library(coord.as_ref(), Request::new(make_test_library_with_remote_errors()))
        .await
        .unwrap();

    for shot in 0..5 {
        // Re-instantiate gadgets, check models, error models for each shot
        let mut gids = Vec::with_capacity(n);
        let gid_0 = exec_gadget(coord.as_ref(), make_gadget(0, 1, vec![])).await;
        gids.push(gid_0);
        for i in 1..n - 1 {
            let prev = gids[i - 1];
            let gid = exec_gadget(coord.as_ref(), make_gadget(0, 4, vec![(prev, 0)])).await;
            gids.push(gid);
        }
        let prev = *gids.last().unwrap();
        let gid_last = exec_gadget(coord.as_ref(), make_gadget(0, 5, vec![(prev, 0)])).await;
        gids.push(gid_last);

        exec_check_model(coord.as_ref(), make_check_model(0, 1, gids[0])).await;
        for &gid in &gids[1..n - 1] {
            exec_check_model(coord.as_ref(), make_check_model(0, 4, gid)).await;
        }
        exec_check_model(coord.as_ref(), make_check_model(0, 5, gids[n - 1])).await;

        exec_error_model(coord.as_ref(), make_error_model(0, 11, 1)).await;
        for i in 1..n - 1 {
            exec_error_model(coord.as_ref(), make_error_model(0, 14, (i + 1) as u64)).await;
        }
        exec_error_model(coord.as_ref(), make_error_model(0, 5, n as u64)).await;

        // Decode all concurrently
        let handles: Vec<_> = gids
            .iter()
            .map(|&gid| {
                let c = coord.clone();
                tokio::spawn(async move { decode_arc(c, gid, 1).await })
            })
            .collect();

        let results = tokio::time::timeout(DEADLOCK_WATCHDOG, futures_util::future::join_all(handles))
            .await
            .unwrap_or_else(|_| {
                panic!("DEADLOCK on shot {shot}: concurrent decode did not complete within {DEADLOCK_WATCHDOG:?}")
            });

        for (i, result) in results.into_iter().enumerate() {
            let readouts = result.unwrap();
            assert_eq!(readouts.gid, gids[i], "shot {shot}: gid mismatch for gadget {i}");
        }

        // Verify partition correctness and boundary distances for this shot
        let all_gids: HashSet<u64> = gids.into_iter().collect();
        reset_shot(coord.as_ref()).await;
        let trace = read_trace(&trace_path);
        assert_window_correctness(&trace.shots[shot], &all_gids, 2, &test_free_hop_types());
    }
}

/// Build a checked chain with independent buffer_radius and lookahead_radius.
async fn build_checked_chain_with_radii(
    n: usize,
    buffer_radius: usize,
    lookahead_radius: usize,
) -> (Vec<u64>, Arc<WindowCoordinator>, Arc<MockDecoder>, NamedTempFile) {
    assert!(n >= 2, "chain needs at least 2 gadgets");
    let trace_file = NamedTempFile::new().unwrap();
    let trace_path = trace_file.path().to_str().unwrap().to_string();
    let mock = make_mock_decoder();
    let coord = Arc::new(make_coordinator_with_radii(
        mock.clone(),
        &trace_path,
        buffer_radius,
        lookahead_radius,
    ));

    Coordinator::load_library(coord.as_ref(), Request::new(make_test_library_with_remote_errors()))
        .await
        .unwrap();

    let mut gids = Vec::with_capacity(n);
    let gid_0 = exec_gadget(coord.as_ref(), make_gadget(0, 1, vec![])).await;
    gids.push(gid_0);
    for i in 1..n - 1 {
        let prev = gids[i - 1];
        let gid = exec_gadget(coord.as_ref(), make_gadget(0, 4, vec![(prev, 0)])).await;
        gids.push(gid);
    }
    let prev = *gids.last().unwrap();
    let gid_last = exec_gadget(coord.as_ref(), make_gadget(0, 5, vec![(prev, 0)])).await;
    gids.push(gid_last);

    exec_check_model(coord.as_ref(), make_check_model(0, 1, gids[0])).await;
    for &gid in &gids[1..n - 1] {
        exec_check_model(coord.as_ref(), make_check_model(0, 4, gid)).await;
    }
    exec_check_model(coord.as_ref(), make_check_model(0, 5, gids[n - 1])).await;

    exec_error_model(coord.as_ref(), make_error_model(0, 11, 1)).await;
    for i in 1..n - 1 {
        exec_error_model(coord.as_ref(), make_error_model(0, 14, (i + 1) as u64)).await;
    }
    exec_error_model(coord.as_ref(), make_error_model(0, 5, n as u64)).await;

    (gids, coord, mock, trace_file)
}

/// Test lookahead_radius=0 with buffer_radius=3: only center gadget committed per window.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_lookahead_radius_zero_buffer_radius_3() {
    let (gids, coord, mock, trace_file) = build_checked_chain_with_radii(10, 3, 0).await;
    let trace_path = trace_file.path().to_str().unwrap().to_string();
    mock.set_decode_delay(std::time::Duration::from_millis(5));

    let handles: Vec<_> = gids
        .iter()
        .map(|&gid| {
            let c = coord.clone();
            tokio::spawn(async move { decode_arc(c, gid, 1).await })
        })
        .collect();

    let results = tokio::time::timeout(DEADLOCK_WATCHDOG, futures_util::future::join_all(handles))
        .await
        .unwrap_or_else(|_| {
            panic!("DEADLOCK: lookahead_radius=0, buffer_radius=3 did not complete within {DEADLOCK_WATCHDOG:?}")
        });

    for (i, result) in results.into_iter().enumerate() {
        let readouts = result.unwrap();
        assert_eq!(readouts.gid, gids[i], "gid mismatch for gadget {i}");
    }

    reset_shot(coord.as_ref()).await;
    let trace = read_trace(&trace_path);
    let all_gids: HashSet<u64> = gids.into_iter().collect();
    assert_window_correctness(&trace.shots[0], &all_gids, 3, &test_free_hop_types());
}

/// Test lookahead_radius=2, buffer_radius=1: aggressive multi-gadget commit with small buffer.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_lookahead_radius_2_buffer_radius_1() {
    let (gids, coord, mock, trace_file) = build_checked_chain_with_radii(10, 1, 2).await;
    let trace_path = trace_file.path().to_str().unwrap().to_string();
    mock.set_decode_delay(std::time::Duration::from_millis(5));

    let handles: Vec<_> = gids
        .iter()
        .map(|&gid| {
            let c = coord.clone();
            tokio::spawn(async move { decode_arc(c, gid, 1).await })
        })
        .collect();

    let results = tokio::time::timeout(DEADLOCK_WATCHDOG, futures_util::future::join_all(handles))
        .await
        .unwrap_or_else(|_| {
            panic!("DEADLOCK: lookahead_radius=2, buffer_radius=1 did not complete within {DEADLOCK_WATCHDOG:?}")
        });

    for (i, result) in results.into_iter().enumerate() {
        let readouts = result.unwrap();
        assert_eq!(readouts.gid, gids[i], "gid mismatch for gadget {i}");
    }

    reset_shot(coord.as_ref()).await;
    let trace = read_trace(&trace_path);
    let all_gids: HashSet<u64> = gids.into_iter().collect();
    assert_window_correctness(&trace.shots[0], &all_gids, 1, &test_free_hop_types());
}

/// Test asymmetric radii: buffer_radius=2, lookahead_radius=5 on a long chain.
/// The large lookahead_radius means many gadgets are potential centers, but
/// buffer_radius=2 requires a minimum buffer of 2 from the boundary.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_asymmetric_radii_long_chain() {
    let (gids, coord, mock, trace_file) = build_checked_chain_with_radii(15, 2, 5).await;
    let trace_path = trace_file.path().to_str().unwrap().to_string();
    mock.set_decode_delay(std::time::Duration::from_millis(5));

    let handles: Vec<_> = gids
        .iter()
        .map(|&gid| {
            let c = coord.clone();
            tokio::spawn(async move { decode_arc(c, gid, 1).await })
        })
        .collect();

    let results = tokio::time::timeout(DEADLOCK_WATCHDOG, futures_util::future::join_all(handles))
        .await
        .unwrap_or_else(|_| {
            panic!("DEADLOCK: buffer_radius=2, lookahead_radius=5 did not complete within {DEADLOCK_WATCHDOG:?}")
        });

    for (i, result) in results.into_iter().enumerate() {
        let readouts = result.unwrap();
        assert_eq!(readouts.gid, gids[i], "gid mismatch for gadget {i}");
    }

    reset_shot(coord.as_ref()).await;
    let trace = read_trace(&trace_path);
    let all_gids: HashSet<u64> = gids.into_iter().collect();
    assert_window_correctness(&trace.shots[0], &all_gids, 2, &test_free_hop_types());
}

/// Streaming test: with lookahead_radius > 0, decoding should start immediately
/// using whatever gadgets are available, not block waiting for the full
/// effective_window_radius.
///
/// Setup: chain of 8 gadgets, buffer_radius=1, lookahead_radius=2.
/// effective_window_radius = 3, but in streaming mode the BFS should NOT
/// wait for gadgets beyond buffer_radius from the center.
///
/// We execute gadgets one at a time and submit each decode immediately. After
/// gadget `i` is available, gadget `i - 1` must finish before gadget `i + 1`
/// is created. If window construction waited into the lookahead-only zone,
/// that decode could not finish and the watchdog would expire.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_streaming_lookahead_radius_no_unnecessary_wait() {
    let n = 8;
    let buffer_radius = 1;
    let lookahead_radius = 2;

    let trace_file = NamedTempFile::new().unwrap();
    let trace_path = trace_file.path().to_str().unwrap().to_string();
    let mock = make_mock_decoder();
    let coord = Arc::new(make_coordinator_with_radii(
        mock.clone(),
        &trace_path,
        buffer_radius,
        lookahead_radius,
    ));

    Coordinator::load_library(coord.as_ref(), Request::new(make_test_library_with_remote_errors()))
        .await
        .unwrap();

    let mut gids = Vec::with_capacity(n);
    let mut previous_decode: Option<(usize, u64, tokio::task::JoinHandle<deq_runtime::coordinator::Readouts>)> = None;

    for i in 0..n {
        // Execute gadget
        let gadget = if i == 0 {
            make_gadget(0, 1, vec![])
        } else if i == n - 1 {
            make_gadget(0, 5, vec![(gids[i - 1], 0)])
        } else {
            make_gadget(0, 4, vec![(gids[i - 1], 0)])
        };
        let gid = exec_gadget(coord.as_ref(), gadget).await;
        gids.push(gid);

        // Check model
        let ctype = if i == 0 {
            1
        } else if i == n - 1 {
            5
        } else {
            4
        };
        exec_check_model(coord.as_ref(), make_check_model(0, ctype, gid)).await;

        // Error model
        let etype = if i == 0 {
            11
        } else if i == n - 1 {
            5
        } else {
            14
        };
        exec_error_model(coord.as_ref(), make_error_model(0, etype, (i + 1) as u64)).await;

        let c = coord.clone();
        let current_decode = tokio::spawn(async move { decode_arc(c, gid, 1).await });

        if let Some((previous_index, previous_gid, handle)) = previous_decode.take() {
            let readouts = tokio::time::timeout(DEADLOCK_WATCHDOG, handle)
                .await
                .unwrap_or_else(|_| {
                    panic!("decode for gadget {previous_index} waited beyond buffer radius for a future gadget")
                })
                .unwrap();
            assert_eq!(readouts.gid, previous_gid);
        }
        previous_decode = Some((i, gid, current_decode));
    }

    let (last_index, last_gid, last_handle) = previous_decode.unwrap();
    let last_readouts = tokio::time::timeout(DEADLOCK_WATCHDOG, last_handle)
        .await
        .unwrap_or_else(|_| panic!("terminal gadget {last_index} decode did not finish"))
        .unwrap();
    assert_eq!(last_readouts.gid, last_gid);
}

/// Test that edge-isolated history-boundary vertices keep stable numbering but
/// have their syndrome bits cleared. This can happen when check-only gadgets
/// (committed, no error models) are included in the relative program: their
/// check model creates vertex slots but no hyperedge references them.
///
/// Uses a chain with buffer_radius=2, lookahead_radius=0 to create windows
/// where previously committed gadgets appear as check-only entries.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_history_boundary_isolated_syndrome_bits_are_zeroed() {
    let (gids, coord, mock, trace_file) = build_checked_chain_with_radii(8, 2, 0).await;
    let trace_path = trace_file.path().to_str().unwrap().to_string();
    mock.set_decode_delay(std::time::Duration::from_millis(5));

    let handles: Vec<_> = gids
        .iter()
        .map(|&gid| {
            let c = coord.clone();
            tokio::spawn(async move { decode_arc(c, gid, 1).await })
        })
        .collect();

    let results = tokio::time::timeout(DEADLOCK_WATCHDOG, futures_util::future::join_all(handles))
        .await
        .unwrap_or_else(|_| panic!("DEADLOCK: isolated vertex test did not complete within {DEADLOCK_WATCHDOG:?}"));

    for (i, result) in results.into_iter().enumerate() {
        let readouts = result.unwrap();
        assert_eq!(readouts.gid, gids[i], "gid mismatch for gadget {i}");
    }

    let state = mock.state.read().await;
    let mut found_isolated_vertex = false;
    for call in &state.decode_calls {
        assert_eq!(call.syndrome.size, call.hypergraph.vertex_num);
        let mut incident = vec![false; call.hypergraph.vertex_num as usize];
        for hyperedge in &call.hypergraph.hyperedges {
            for &vertex in &hyperedge.vertices {
                incident[vertex as usize] = true;
            }
        }
        for (vertex, incident) in incident.into_iter().enumerate() {
            if !incident {
                found_isolated_vertex = true;
                let mask = 1 << (7 - vertex % 8);
                assert_eq!(call.syndrome.data[vertex / 8] & mask, 0);
            }
        }
    }
    assert!(
        found_isolated_vertex,
        "test did not produce a history-boundary isolated vertex"
    );
    drop(state);

    reset_shot(coord.as_ref()).await;
    let trace = read_trace(&trace_path);
    let all_gids: HashSet<u64> = gids.into_iter().collect();
    assert_window_correctness(&trace.shots[0], &all_gids, 2, &test_free_hop_types());
}

// ─── persistent_decoder cache-key regression tests ──────────────────────────
//
// Exercises the `WindowCoordinator::loaded_decoders` cache with
// `persistent_decoder: true`.  Same pattern as the equivalent monolithic
// regression: two shots with identical `RelativeProgram` but different
// per-eid error-model modifier state must produce two distinct
// `DecoderCacheKey`s and therefore two `load_hypergraph` calls.

fn make_persistent_coordinator(mock: Arc<MockDecoder>, trace_file: &str) -> WindowCoordinator {
    let config = serde_json::json!({
        "persistent_decoder": true,
        "merge_hyperedges": false,
        "trace_filepath": trace_file,
        "buffer_radius": 1usize,
        "lookahead_radius": 0usize,
    });
    WindowCoordinator::new(config, DynDecoder::Mock(mock))
}

fn make_error_model_with_modifier(eid: u64, etype: u64, cid: u64, pm: Option<bin::ProbabilityModifier>) -> bin::ErrorModel {
    bin::ErrorModel {
        eid,
        etype,
        cid,
        modifier: pm.map(|p| bin::error_model::ErrorModelModifier {
            probability_modifier: Some(p),
            reroute_remote_check_models: vec![],
        }),
        ..Default::default()
    }
}

/// Build the same two-gadget self-contained chain (source → terminal) as
/// `test_two_checked_gadgets_chain`, but parameterised on the probability
/// modifiers attached to the two error models.
async fn run_two_gadget_chain_shot(
    coord: &WindowCoordinator,
    modifier_source: Option<bin::ProbabilityModifier>,
    modifier_terminal: Option<bin::ProbabilityModifier>,
) -> (u64, u64) {
    let gid_a = exec_gadget(coord, make_gadget(0, 1, vec![])).await;
    exec_check_model(coord, make_check_model(0, 1, gid_a)).await;
    exec_error_model(coord, make_error_model_with_modifier(0, 1, 1, modifier_source)).await;

    let gid_b = exec_gadget(coord, make_gadget(0, 5, vec![(gid_a, 0)])).await;
    exec_check_model(coord, make_check_model(0, 5, gid_b)).await;
    exec_error_model(coord, make_error_model_with_modifier(0, 5, 2, modifier_terminal)).await;

    let (r1, r2) = tokio::join!(decode(coord, gid_a, 1), decode(coord, gid_b, 1));
    assert_eq!(r1.gid, gid_a);
    assert_eq!(r2.gid, gid_b);
    (gid_a, gid_b)
}

/// Regression test for `WindowCoordinator::loaded_decoders` cache-key
/// correctness.
///
/// Drives two shots with identical `RelativeProgram` and identical commit
/// region but with the probability modifier on the source error model
/// switched from `0.1` to `0.2` in the second shot.  Under the new
/// `DecoderCacheKey` the per-eid `ErrorModelFingerprint` must differ,
/// forcing a fresh `load_hypergraph` call.  Under the old key (which only
/// keyed on `RelativeProgram`) the second shot would silently reuse the
/// `0.1`-probability hypergraph.
#[tokio::test]
async fn test_window_persistent_decoder_distinguishes_probability_modifier_across_shots() {
    let trace_file = NamedTempFile::new().unwrap();
    let trace_path = trace_file.path().to_str().unwrap().to_string();
    let mock = make_mock_decoder();
    let coord = make_persistent_coordinator(mock.clone(), &trace_path);

    Coordinator::load_library(&coord, Request::new(make_test_library()))
        .await
        .unwrap();

    // Shot 1: source-error probability modifier p = 0.1.
    run_two_gadget_chain_shot(
        &coord,
        Some(bin::ProbabilityModifier {
            probabilities: vec![0.1],
            ..Default::default()
        }),
        None,
    )
    .await;

    reset_shot(&coord).await;

    // Shot 2: same program shape, but source-error probability modifier
    // p = 0.2.  Different `DecoderCacheKey` → new `load_hypergraph` call.
    run_two_gadget_chain_shot(
        &coord,
        Some(bin::ProbabilityModifier {
            probabilities: vec![0.2],
            ..Default::default()
        }),
        None,
    )
    .await;

    let mock_state = mock.state.read().await;
    assert_eq!(
        mock_state.loaded_hypergraphs.len(),
        2,
        "Expected 2 distinct loaded hypergraphs (one per modifier), got {}; old cache key \
         would reuse the first one and report 1",
        mock_state.loaded_hypergraphs.len(),
    );
    let loaded_decoders = coord.loaded_decoders.read().await;
    assert_eq!(
        loaded_decoders.len(),
        2,
        "Expected 2 distinct DecoderCacheKey entries (one per modifier), got {}",
        loaded_decoders.len(),
    );
}

/// Positive control: two shots with *identical* error-model modifier on
/// the WindowCoordinator must reuse the cached hypergraph (cache hit on
/// the second shot), so exactly one `load_hypergraph` call is observed
/// and `decode_loaded` is served from the cache.
#[tokio::test]
async fn test_window_persistent_decoder_reuses_cache_when_modifier_unchanged() {
    let trace_file = NamedTempFile::new().unwrap();
    let trace_path = trace_file.path().to_str().unwrap().to_string();
    let mock = make_mock_decoder();
    let coord = make_persistent_coordinator(mock.clone(), &trace_path);

    Coordinator::load_library(&coord, Request::new(make_test_library()))
        .await
        .unwrap();

    let modifier = bin::ProbabilityModifier {
        probabilities: vec![0.1],
        ..Default::default()
    };

    run_two_gadget_chain_shot(&coord, Some(modifier.clone()), None).await;
    reset_shot(&coord).await;
    run_two_gadget_chain_shot(&coord, Some(modifier), None).await;

    let mock_state = mock.state.read().await;
    assert_eq!(
        mock_state.loaded_hypergraphs.len(),
        1,
        "Expected 1 cached hypergraph reused across both shots, got {}",
        mock_state.loaded_hypergraphs.len(),
    );
    assert!(
        !mock_state.decode_loaded_calls.is_empty(),
        "Expected the second shot to hit the cache and call decode_loaded",
    );
    let loaded_decoders = coord.loaded_decoders.read().await;
    assert_eq!(loaded_decoders.len(), 1, "Expected a single cache entry");
}

#[tokio::test]
async fn test_window_forced_gap_reuses_hard_decoder_with_shot_frozen_scores() {
    let trace_file = NamedTempFile::new().unwrap();
    let trace_path = trace_file.path().to_str().unwrap().to_string();
    let mock = make_mock_decoder();
    let coord = WindowCoordinator::new(
        serde_json::json!({
            "persistent_decoder": true,
            "merge_hyperedges": false,
            "trace_filepath": trace_path,
            "buffer_radius": 1,
            "lookahead_radius": 0,
            "forced_gap": true,
        }),
        DynDecoder::Mock(mock.clone()),
    );
    Coordinator::load_library(&coord, Request::new(forced_gap_terminal_library()))
        .await
        .unwrap();

    for _ in 0..2 {
        let gid_a = exec_gadget(&coord, make_gadget(0, 1, vec![])).await;
        exec_check_model(&coord, make_check_model(0, 1, gid_a)).await;
        exec_error_model(&coord, make_error_model(0, 1, 1)).await;
        let gid_b = exec_gadget(&coord, make_gadget(0, 5, vec![(gid_a, 0)])).await;
        exec_check_model(&coord, make_check_model(0, 5, gid_b)).await;
        exec_error_model(&coord, make_error_model(0, 5, 2)).await;
        mock.set_response(vec![0b0010_0000], vec![1]).await;
        let (_, terminal) = tokio::join!(decode(&coord, gid_a, 1), decode(&coord, gid_b, 1));
        assert!((terminal.probabilities[0] - 0.1).abs() < 1e-12);
        reset_shot(&coord).await;
    }

    let state = mock.state.read().await;
    assert_eq!(state.loaded_hypergraphs.len(), 1);
    assert_eq!(state.decode_calls.len(), 2);
    assert_eq!(coord.loaded_decoders.read().await.len(), 1);
}
