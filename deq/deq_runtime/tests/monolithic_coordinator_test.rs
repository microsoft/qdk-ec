//! Tests for MonolithicCoordinator using MockDecoder

use deq_runtime::bin::{self, instruction};
use deq_runtime::coordinator::coordinator_server::Coordinator;
use deq_runtime::coordinator::monolithic_coordinator::MonolithicCoordinator;
use deq_runtime::decoder::blackbox_decoder::ParityFactor;
use deq_runtime::decoder::{DecoderFeatures, DynDecoder, MockDecoder};
use deq_runtime::util::{BitMatrix, BitVector};
use std::sync::Arc;
use tonic::Request;

fn make_mock_decoder() -> Arc<MockDecoder> {
    Arc::new(MockDecoder::new())
}

fn make_coordinator(mock: Arc<MockDecoder>) -> MonolithicCoordinator {
    let config = serde_json::json!({
        "persistent_decoder": false,
        "merge_hyperedges": false
    });
    MonolithicCoordinator::new(config, DynDecoder::Mock(mock))
}

#[test]
#[should_panic(expected = "forced_gap does not support loss_strategy \"handoff\"")]
fn forced_gap_rejects_structured_loss_handoff() {
    MonolithicCoordinator::new(
        serde_json::json!({
            "forced_gap": true,
            "loss_strategy": "handoff"
        }),
        DynDecoder::Mock(make_mock_decoder()),
    );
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

/// Creates a canonical-style library similar to the Python test's default_library_canonical.
/// This uses a port type with NO observables, which simplifies the pauli frame tracker.
///
/// Matrix dimensions for gadget type with:
/// - 0 input observables (no input ports)
/// - 0 output observables (port type has no observables)
/// - 1 readout
///
/// correction_propagation: rows=0 (output obs), cols=1 (input obs + 1)
/// readout_propagation: rows=1 (readouts), cols=1 (input obs + 1)
/// logical_correction: rows=0 (output obs), cols=1 (readouts)
fn make_canonical_library() -> bin::Library {
    // Port type with NO observables - this is key for simplifying tests
    let port_type = bin::PortType {
        ptype: 1,
        observables: vec![], // No observables!
        ..Default::default()
    };

    // Gadget type similar to the canonical form
    let gadget_type = bin::GadgetType {
        gtype: 1,
        inputs: vec![],
        outputs: vec![bin::gadget_type::Port {
            ptype: 1,
            ..Default::default()
        }],
        measurements: vec![bin::gadget_type::Measurement::default()],
        readouts: vec![bin::gadget_type::Readout {
            measurement_indices: vec![0],
            ..Default::default()
        }],
        // rows=0 (output obs), cols=1 (input obs + 1)
        correction_propagation: Some(BitMatrix {
            rows: 0,
            cols: 1,
            ..Default::default()
        }),
        // rows=1 (readouts), cols=1 (input obs + 1)
        readout_propagation: Some(BitMatrix {
            rows: 1,
            cols: 1,
            ..Default::default()
        }),
        // rows=0 (output obs), cols=1 (readouts)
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

    // Check model type with one check
    let check_model_type = bin::CheckModelType {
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

    // Error model type with one error
    let error_model_type = bin::ErrorModelType {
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

    bin::Library {
        port_types: vec![port_type],
        gadget_types: vec![gadget_type],
        check_model_types: vec![check_model_type],
        error_model_types: vec![error_model_type],
        ..Default::default()
    }
}

fn forced_gap_library() -> bin::Library {
    let mut library = make_canonical_library();
    library.gadget_types[0].outputs.clear();
    let mut alternative = library.error_model_types[0].errors[0].clone();
    alternative.probability = 0.02;
    library.error_model_types[0].errors[0].readout_flips = vec![0];
    library.error_model_types[0].errors.push(alternative);
    library
}

fn observable_library() -> bin::Library {
    let mut library = make_canonical_library();
    library.port_types[0].observables = vec![bin::port_type::Observable::default()];
    let source = &mut library.gadget_types[0];
    source.correction_propagation.as_mut().unwrap().rows = 1;
    source.logical_correction = Some(BitMatrix {
        rows: 1,
        cols: 1,
        i: vec![0],
        j: vec![0],
    });
    source.physical_correction.as_mut().unwrap().rows = 1;

    let mut middle = source.clone();
    middle.gtype = 2;
    middle.inputs.clone_from(&middle.outputs);
    middle.measurements.clear();
    middle.readouts.clear();
    middle.correction_propagation = Some(BitMatrix {
        rows: 1,
        cols: 2,
        i: vec![0],
        j: vec![0],
    });
    middle.readout_propagation = Some(BitMatrix {
        rows: 0,
        cols: 2,
        ..Default::default()
    });
    middle.logical_correction = Some(BitMatrix {
        rows: 1,
        cols: 0,
        ..Default::default()
    });
    middle.physical_correction = Some(BitMatrix {
        rows: 1,
        cols: 0,
        ..Default::default()
    });

    let mut terminal = source.clone();
    terminal.gtype = 3;
    terminal.inputs.clone_from(&terminal.outputs);
    terminal.outputs.clear();
    terminal.correction_propagation = Some(BitMatrix {
        rows: 0,
        cols: 2,
        ..Default::default()
    });
    terminal.readout_propagation = Some(BitMatrix {
        rows: 1,
        cols: 2,
        i: vec![0],
        j: vec![0],
    });
    terminal.logical_correction = Some(BitMatrix {
        rows: 0,
        cols: 1,
        ..Default::default()
    });
    terminal.physical_correction = Some(BitMatrix {
        rows: 0,
        cols: 1,
        ..Default::default()
    });
    library.gadget_types.extend([middle, terminal]);

    let base = library.error_model_types[0].errors[0].clone();
    library.error_model_types[0].errors = vec![
        bin::error_model_type::Error {
            readout_flips: vec![0],
            ..base.clone()
        },
        bin::error_model_type::Error {
            probability: 0.2,
            residual: vec![0],
            ..base.clone()
        },
        bin::error_model_type::Error {
            probability: 0.3,
            ..base.clone()
        },
        bin::error_model_type::Error {
            probability: 0.0,
            readout_flips: vec![0],
            ..Default::default()
        },
        bin::error_model_type::Error {
            probability: 0.05,
            readout_flips: vec![0],
            ..base
        },
    ];
    library
}

async fn run_observable_shot(
    coordinator: &MonolithicCoordinator,
    gids: [u64; 3],
    modifiers: [Option<bin::GadgetModifier>; 2],
    probability: Option<f64>,
) -> Result<Vec<deq_runtime::coordinator::Readouts>, tonic::Status> {
    let [source, middle, terminal] = gids;
    let [source_modifier, middle_modifier] = modifiers;
    let mut gadget = make_gadget(source, 1, vec![]);
    gadget.modifier = source_modifier;
    let mut middle_gadget = make_gadget(middle, 2, vec![(source, 0)]);
    middle_gadget.modifier = middle_modifier;
    for create in [
        instruction::Create::Gadget(gadget),
        instruction::Create::CheckModel(make_check_model(source, 1, source)),
        instruction::Create::ErrorModel(make_error_model(source, 1, source)),
        instruction::Create::Gadget(middle_gadget),
        instruction::Create::Gadget(make_gadget(terminal, 3, vec![(middle, 0)])),
    ] {
        coordinator
            .execute(Request::new(bin::Instruction { create: Some(create) }))
            .await?;
    }
    let outcomes = |gid, size| {
        Request::new(deq_runtime::coordinator::Outcomes {
            gid,
            outcomes: Some(BitVector {
                size,
                data: if size == 0 { vec![] } else { vec![0] },
            }),
            modifiers: probability
                .filter(|_| gid == source)
                .map(|probability| bin::ProbabilityModifier {
                    sparse_indices: vec![0],
                    sparse_probabilities: vec![probability],
                    ..Default::default()
                })
                .into_iter()
                .collect(),
            ..Default::default()
        })
    };
    let results = tokio::time::timeout(std::time::Duration::from_secs(2), async {
        tokio::join!(
            coordinator.decode(outcomes(source, 1)),
            coordinator.decode(outcomes(middle, 0)),
            coordinator.decode(outcomes(terminal, 1)),
        )
    })
    .await
    .unwrap();
    [results.0, results.1, results.2]
        .into_iter()
        .map(|result| result.map(tonic::Response::into_inner))
        .collect()
}

#[tokio::test]
async fn observable_effects_propagate_without_enabling_scoring() {
    for persistent_decoder in [false, true] {
        for merge_hyperedges in [false, true] {
            for decoder_reweighting in ["auto", "disabled"] {
                let mock = Arc::new(MockDecoder::with_features(
                    DecoderFeatures::OBSERVABLES | DecoderFeatures::REWEIGHTS,
                ));
                mock.set_response(vec![0], vec![0, 1]).await;
                let gap = make_mock_decoder();
                let coordinator = MonolithicCoordinator::with_gap_decoder(
                    serde_json::json!({ "persistent_decoder": persistent_decoder, "merge_hyperedges": merge_hyperedges,
                        "decoder_reweighting": decoder_reweighting, "assert_parity_factor": !persistent_decoder }),
                    DynDecoder::Mock(Arc::clone(&mock)),
                    Some(DynDecoder::Mock(Arc::clone(&gap))),
                );
                coordinator.load_library(Request::new(observable_library())).await.unwrap();
                for (gids, probability) in [([10, 20, 30], None), ([100, 200, 300], Some(0.4))] {
                    let readouts = run_observable_shot(&coordinator, gids, [None, None], probability)
                        .await
                        .unwrap();
                    assert_eq!(
                        readouts[0].readouts,
                        Some(BitVector {
                            size: 1,
                            data: vec![0x80]
                        })
                    );
                    assert_eq!(readouts[2].readouts, Some(BitVector { size: 1, data: vec![0] }));
                    assert!(
                        readouts
                            .iter()
                            .all(|result| result.probabilities.is_empty() && result.frame_probabilities.is_empty())
                    );
                    reset_keeping_library_and_decoder(&coordinator).await;
                }
                let state = mock.state.read().await;
                assert_eq!(state.decode_calls.len() + state.decode_loaded_calls.len(), 2);
                assert_eq!(state.loaded_hypergraphs.len(), usize::from(persistent_decoder));
                for graph in state
                    .loaded_hypergraphs
                    .values()
                    .chain(state.decode_calls.iter().map(|call| &call.hypergraph))
                {
                    let mut expected = vec![vec![0, 1], vec![1], vec![], vec![0, 1]];
                    if !merge_hyperedges {
                        expected.push(vec![0, 1]);
                    }
                    let actual: Vec<_> = graph
                        .hyperedges
                        .iter()
                        .map(|edge| edge.observable_flips.as_ref().unwrap().indices.clone())
                        .collect();
                    assert_eq!(actual, expected);
                    assert!(graph.hyperedges[3].vertices.is_empty());
                    assert_eq!(graph.hyperedges[3].probability, 0.0);
                }
                let gap = gap.state.read().await;
                assert!(
                    gap.loaded_hypergraphs.is_empty() && gap.decode_calls.is_empty() && gap.decode_loaded_calls.is_empty()
                );
            }
        }
    }
}

#[tokio::test]
async fn observable_effects_respect_modifiers_without_reusing_stale_cache_entries() {
    let mock = Arc::new(MockDecoder::with_features(DecoderFeatures::OBSERVABLES));
    mock.set_response(vec![0], vec![0, 1]).await;
    let coordinator = MonolithicCoordinator::new(
        serde_json::json!({"merge_hyperedges": false}),
        DynDecoder::Mock(Arc::clone(&mock)),
    );
    coordinator.load_library(Request::new(observable_library())).await.unwrap();
    for modified in [false, true, false] {
        let modifier = modified.then(|| bin::GadgetModifier {
            logical_correction_mod: Some(bin::BitMatrixModifier {
                overwrite: Some(BitMatrix {
                    rows: 1,
                    cols: 1,
                    ..Default::default()
                }),
                ..Default::default()
            }),
            ..Default::default()
        });
        let readouts = run_observable_shot(&coordinator, [10, 20, 30], [modifier, None], None)
            .await
            .unwrap();
        assert_eq!(
            readouts[2].readouts.as_ref().unwrap().data,
            vec![if modified { 0x80 } else { 0 }]
        );
        reset_keeping_library_and_decoder(&coordinator).await;
    }
    let state = mock.state.read().await;
    assert_eq!(state.loaded_hypergraphs.len(), 1);
    assert_eq!(state.decode_loaded_calls.len(), 2);
    assert_eq!(state.decode_calls.len(), 1);
    assert_eq!(
        state.decode_calls[0].hypergraph.hyperedges[0]
            .observable_flips
            .as_ref()
            .unwrap()
            .indices,
        vec![0]
    );
    assert_eq!(coordinator.loaded_decoders.read().await.len(), 1);
}

#[tokio::test]
async fn observable_capability_is_optional_and_no_readouts_means_known_empty() {
    for persistent_decoder in [false, true] {
        for requested in [false, true] {
            let mock = Arc::new(MockDecoder::with_features(if requested {
                DecoderFeatures::OBSERVABLES
            } else {
                DecoderFeatures::empty()
            }));
            let coordinator = MonolithicCoordinator::new(
                serde_json::json!({"persistent_decoder": persistent_decoder, "merge_hyperedges": false}),
                DynDecoder::Mock(Arc::clone(&mock)),
            );
            let mut library = forced_gap_library();
            if requested {
                library.gadget_types[0].readouts.clear();
                library.gadget_types[0].readout_propagation.as_mut().unwrap().rows = 0;
                library.gadget_types[0].logical_correction.as_mut().unwrap().cols = 0;
                for error in &mut library.error_model_types[0].errors {
                    error.readout_flips.clear();
                }
            }
            coordinator.load_library(Request::new(library)).await.unwrap();
            let readouts = run_forced_gap_shot(&coordinator, None).await.unwrap();
            assert!(readouts.probabilities.is_empty());
            let state = mock.state.read().await;
            let graph = if persistent_decoder {
                state.loaded_hypergraphs.values().next().unwrap()
            } else {
                &state.decode_calls[0].hypergraph
            };
            assert_eq!(graph.hyperedges.len(), 2);
            for edge in &graph.hyperedges {
                assert_eq!(
                    edge.observable_flips.as_ref().map(|flips| flips.indices.as_slice()),
                    requested.then_some([].as_slice())
                );
            }
        }
    }
}

#[tokio::test]
async fn observable_metadata_can_be_combined_with_forced_gap_scoring() {
    for persistent_decoder in [false, true] {
        let mock = Arc::new(MockDecoder::with_features(
            DecoderFeatures::OBSERVABLES | DecoderFeatures::REWEIGHTS,
        ));
        mock.set_response(vec![0b0100_0000], vec![0, 1]).await;
        let coordinator = MonolithicCoordinator::new(
            serde_json::json!({"forced_gap": true, "persistent_decoder": persistent_decoder}),
            DynDecoder::Mock(mock),
        );
        coordinator.load_library(Request::new(forced_gap_library())).await.unwrap();
        for probability in [None, Some(0.4)] {
            let readouts = run_forced_gap_shot(&coordinator, probability).await.unwrap();
            let prior = probability.unwrap_or(0.1);
            let odds = prior * 0.02 / ((1.0 - prior) * 0.98);
            assert_eq!(readouts.probabilities.len(), 1);
            assert!((readouts.probabilities[0] - odds / (1.0 + odds)).abs() < 1e-12);
            reset_keeping_library_and_decoder(&coordinator).await;
        }
    }
}

#[tokio::test]
async fn observable_effects_include_remote_feedback_within_the_component() {
    for external_source in [false, true] {
        let mock = Arc::new(MockDecoder::with_features(DecoderFeatures::OBSERVABLES));
        mock.set_response(vec![0], vec![0, 1]).await;
        let coordinator = MonolithicCoordinator::new(
            serde_json::json!({"merge_hyperedges": false}),
            DynDecoder::Mock(Arc::clone(&mock)),
        );
        let mut library = observable_library();
        let mut separate_source = forced_gap_library().gadget_types.remove(0);
        separate_source.gtype = 4;
        library.gadget_types.push(separate_source);
        coordinator.load_library(Request::new(library)).await.unwrap();
        if external_source {
            coordinator
                .execute(Request::new(bin::Instruction {
                    create: Some(instruction::Create::Gadget(make_gadget(5, 4, vec![]))),
                }))
                .await
                .unwrap();
        }
        let modifier = bin::GadgetModifier {
            remote_conditional_correction: Some(bin::RemoteConditionalCorrection {
                remote_readouts: vec![bin::remote_conditional_correction::RemoteReadout {
                    gid: if external_source { 5 } else { 10 },
                    readout_index: 0,
                }],
                correction: Some(BitMatrix {
                    rows: 1,
                    cols: 1,
                    i: vec![0],
                    j: vec![0],
                }),
            }),
            ..Default::default()
        };
        let result = run_observable_shot(&coordinator, [10, 20, 30], [None, Some(modifier)], None).await;
        let state = mock.state.read().await;
        if external_source {
            let error = result.unwrap_err();
            assert_eq!(error.code(), tonic::Code::FailedPrecondition);
            assert!(error.message().contains("remote conditional corrections"));
            assert!(state.decode_calls.is_empty() && state.loaded_hypergraphs.is_empty());
        } else {
            assert_eq!(result.unwrap()[2].readouts.as_ref().unwrap().data, vec![0x80]);
            assert_eq!(
                state.decode_calls[0].hypergraph.hyperedges[0]
                    .observable_flips
                    .as_ref()
                    .unwrap()
                    .indices,
                vec![0]
            );
        }
    }
}

#[tokio::test]
async fn observable_effects_keep_zero_prior_loss_generators_in_handoff_requests() {
    for persistent_decoder in [false, true] {
        let mock = Arc::new(MockDecoder::with_features(
            DecoderFeatures::OBSERVABLES | DecoderFeatures::LOSS,
        ));
        let coordinator = MonolithicCoordinator::new(
            serde_json::json!({"persistent_decoder": persistent_decoder, "loss_strategy": "handoff", "loss_random_imputation": false}),
            DynDecoder::Mock(Arc::clone(&mock)),
        );
        let mut library = forced_gap_library();
        library.error_model_types[0].errors.push(bin::error_model_type::Error {
            readout_flips: vec![0],
            ..Default::default()
        });
        library.gadget_types[0].loss_model = Some(bin::gadget_type::LossModel {
            losses: vec![bin::gadget_type::loss_model::Loss {
                probability: 0.2,
                source_errors: vec![2],
                loss_measurements: vec![0],
                ..Default::default()
            }],
            ..Default::default()
        });
        coordinator.load_library(Request::new(library)).await.unwrap();
        for create in [
            instruction::Create::Gadget(make_gadget(1, 1, vec![])),
            instruction::Create::CheckModel(make_check_model(1, 1, 1)),
            instruction::Create::ErrorModel(make_error_model(1, 1, 1)),
        ] {
            coordinator
                .execute(Request::new(bin::Instruction { create: Some(create) }))
                .await
                .unwrap();
        }
        let result = coordinator
            .decode(Request::new(deq_runtime::coordinator::Outcomes {
                gid: 1,
                outcomes: Some(BitVector { size: 1, data: vec![0] }),
                loss_mask: Some(BitVector {
                    size: 1,
                    data: vec![0x80],
                }),
                ..Default::default()
            }))
            .await
            .unwrap()
            .into_inner();
        assert!(result.probabilities.is_empty());
        let state = mock.state.read().await;
        let (graph, loss) = if persistent_decoder {
            (
                state.loaded_hypergraphs.values().next().unwrap(),
                state.decode_loaded_calls[0].loss.as_ref().unwrap(),
            )
        } else {
            (
                &state.decode_calls[0].hypergraph,
                state.decode_calls[0].loss.as_ref().unwrap(),
            )
        };
        assert_eq!(graph.hyperedges.len(), 3);
        assert_eq!(graph.hyperedges[2].observable_flips.as_ref().unwrap().indices, vec![0]);
        assert_eq!(graph.hyperedges[2].probability, 0.0);
        assert_eq!(loss.sites[0].source_edges, vec![2]);
    }
}

#[tokio::test]
async fn declared_error_model_readiness_waits_for_delayed_models() {
    for expected in [None, Some(0), Some(1), Some(2)] {
        for async_expand in [false, true] {
            let mock = make_mock_decoder();
            let has_errors = expected.unwrap_or(1) != 0;
            if has_errors {
                mock.set_response(vec![0x80], vec![0]).await;
            }
            let coordinator = MonolithicCoordinator::new(
                serde_json::json!({"persistent_decoder": false, "merge_hyperedges": false, "async_expand": async_expand}),
                DynDecoder::Mock(Arc::clone(&mock)),
            );
            let mut library = make_canonical_library();
            library.gadget_types[0].outputs.clear();
            library.error_model_types[0].errors[0].readout_flips = vec![0];
            coordinator.load_library(Request::new(library)).await.unwrap();
            let mut check_model = make_check_model(1, 1, 1);
            check_model.error_model_count = expected;
            for create in [
                instruction::Create::Gadget(make_gadget(1, 1, vec![])),
                instruction::Create::CheckModel(check_model),
            ] {
                coordinator
                    .execute(Request::new(bin::Instruction { create: Some(create) }))
                    .await
                    .unwrap();
            }
            let decode = coordinator.decode(Request::new(deq_runtime::coordinator::Outcomes {
                gid: 1,
                outcomes: Some(BitVector {
                    size: 1,
                    data: vec![if has_errors { 0x80 } else { 0 }],
                }),
                modifiers: if has_errors {
                    vec![bin::ProbabilityModifier {
                        probabilities: vec![0.25],
                        ..Default::default()
                    }]
                } else {
                    vec![]
                },
                ..Default::default()
            }));
            tokio::pin!(decode);
            for eid in 1..=expected.unwrap_or(1) {
                assert!(futures_util::poll!(&mut decode).is_pending());
                assert!(mock.state.read().await.decode_calls.is_empty());
                coordinator
                    .execute(Request::new(bin::Instruction {
                        create: Some(instruction::Create::ErrorModel(make_error_model(eid, 1, 1))),
                    }))
                    .await
                    .unwrap();
                let duplicate = coordinator
                    .execute(Request::new(bin::Instruction {
                        create: Some(instruction::Create::ErrorModel(make_error_model(eid, 1, 1))),
                    }))
                    .await
                    .unwrap_err();
                assert_eq!(duplicate.code(), tonic::Code::AlreadyExists);
            }
            let extra = coordinator
                .execute(Request::new(bin::Instruction {
                    create: Some(instruction::Create::ErrorModel(make_error_model(99, 1, 1))),
                }))
                .await
                .unwrap_err();
            assert_eq!(extra.code(), tonic::Code::FailedPrecondition);
            let readouts = tokio::time::timeout(std::time::Duration::from_secs(2), decode)
                .await
                .unwrap()
                .unwrap()
                .into_inner();
            assert_eq!(readouts.readouts.unwrap(), BitVector { size: 1, data: vec![0] });
            assert_eq!(readouts.correction_count, u64::from(has_errors));
            let state = mock.state.read().await;
            assert_eq!(state.decode_calls.len(), 1);
            if has_errors {
                assert_eq!(state.decode_calls[0].hypergraph.hyperedges[0].probability, 0.25);
            }
        }
    }
}

#[tokio::test]
async fn declared_error_model_readiness_reset_cancels_model_and_result_waits() {
    for async_expand in [false, true] {
        let mock = make_mock_decoder();
        let coordinator = MonolithicCoordinator::new(
            serde_json::json!({"async_expand": async_expand}),
            DynDecoder::Mock(Arc::clone(&mock)),
        );
        let mut library = make_canonical_library();
        let mut terminal = library.gadget_types[0].clone();
        terminal.gtype = 2;
        terminal.inputs = std::mem::take(&mut terminal.outputs);
        library.gadget_types.push(terminal);
        library.check_model_types[0].gtype = deq_runtime::misc::index::WILDCARD;
        coordinator.load_library(Request::new(library)).await.unwrap();
        for gid in [1, 2] {
            let mut check_model = make_check_model(gid, 1, gid);
            check_model.error_model_count = Some(if gid == 1 { 0 } else { 2 });
            for create in [
                instruction::Create::Gadget(make_gadget(gid, gid, if gid == 1 { vec![] } else { vec![(1, 0)] })),
                instruction::Create::CheckModel(check_model),
            ] {
                coordinator
                    .execute(Request::new(bin::Instruction { create: Some(create) }))
                    .await
                    .unwrap();
            }
        }
        coordinator
            .execute(Request::new(bin::Instruction {
                create: Some(instruction::Create::ErrorModel(make_error_model(1, 1, 2))),
            }))
            .await
            .unwrap();
        let decode = |gid| {
            coordinator.decode(Request::new(deq_runtime::coordinator::Outcomes {
                gid,
                outcomes: Some(BitVector { size: 1, data: vec![0] }),
                ..Default::default()
            }))
        };
        let first = decode(1);
        let second = decode(2);
        tokio::pin!(first, second);
        assert!(futures_util::poll!(&mut first).is_pending());
        assert!(futures_util::poll!(&mut second).is_pending());
        assert!(coordinator.gadgets.read().await[&1].outcomes.is_some());
        assert!(coordinator.gadgets.read().await[&2].outcomes.is_none());
        assert!(mock.state.read().await.decode_calls.is_empty());
        let (reset, first, second) = tokio::time::timeout(std::time::Duration::from_secs(2), async {
            tokio::join!(
                coordinator.reset(Request::new(deq_runtime::coordinator::ResetRequest::default())),
                first,
                second,
            )
        })
        .await
        .unwrap();
        reset.unwrap();
        assert_eq!(first.unwrap_err().code(), tonic::Code::Cancelled);
        assert_eq!(second.unwrap_err().code(), tonic::Code::Cancelled);
        assert!(coordinator.gadgets.read().await.is_empty());
        assert!(coordinator.check_models.read().await.is_empty());
        assert!(coordinator.error_models.read().await.is_empty());
    }
}

async fn run_forced_gap_shot(
    coordinator: &MonolithicCoordinator,
    probability: Option<f64>,
) -> Result<deq_runtime::coordinator::Readouts, tonic::Status> {
    for create in [
        instruction::Create::Gadget(make_gadget(1, 1, vec![])),
        instruction::Create::CheckModel(make_check_model(1, 1, 1)),
        instruction::Create::ErrorModel(make_error_model(1, 1, 1)),
    ] {
        Coordinator::execute(coordinator, Request::new(bin::Instruction { create: Some(create) })).await?;
    }
    Coordinator::decode(
        coordinator,
        Request::new(deq_runtime::coordinator::Outcomes {
            gid: 1,
            outcomes: Some(BitVector { size: 1, data: vec![0] }),
            modifiers: probability
                .map(|probability| bin::ProbabilityModifier {
                    probabilities: vec![probability, 0.02],
                    ..Default::default()
                })
                .into_iter()
                .collect(),
            ..Default::default()
        }),
    )
    .await
    .map(tonic::Response::into_inner)
}

#[tokio::test]
async fn correction_statistics_are_reported_and_reset() {
    for persistent_decoder in [false, true] {
        for probability in [None, Some(0.4)] {
            let mock = make_mock_decoder();
            let coordinator = MonolithicCoordinator::new(
                serde_json::json!({
                    "persistent_decoder": persistent_decoder,
                    "merge_hyperedges": false,
                    "assert_parity_factor": true,
                }),
                DynDecoder::Mock(Arc::clone(&mock)),
            );
            Coordinator::load_library(&coordinator, Request::new(forced_gap_library()))
                .await
                .unwrap();
            for selection in [vec![0, 1], vec![], vec![0, 1]] {
                let count = selection.len();
                mock.set_response(vec![0], selection).await;
                let result = run_forced_gap_shot(&coordinator, probability).await.unwrap();
                assert!(result.probabilities.is_empty());
                assert_eq!(result.syndrome_count, 0);
                assert_eq!(result.correction_count, count as u64);
                let expected_weight = if count == 0 {
                    0.0
                } else {
                    deq_runtime::misc::util::weight_of(probability.unwrap_or(0.1)) + deq_runtime::misc::util::weight_of(0.02)
                };
                assert!((result.correction_weight - expected_weight).abs() < 1e-12);
                reset_keeping_library_and_decoder(&coordinator).await;
            }
            let state = mock.state.read().await;
            assert_eq!(state.decode_calls.len() + state.decode_loaded_calls.len(), 3);
        }
    }
}

#[tokio::test]
async fn correction_statistics_count_each_gadget_separately() {
    for persistent_decoder in [false, true] {
        let mut library = make_canonical_library();
        let mut terminal = library.gadget_types[0].clone();
        terminal.gtype = 2;
        terminal.inputs = terminal.outputs.clone();
        terminal.outputs.clear();
        let mut terminal_check = library.check_model_types[0].clone();
        terminal_check.ctype = 2;
        terminal_check.gtype = 2;
        let mut terminal_errors = library.error_model_types[0].clone();
        terminal_errors.etype = 2;
        terminal_errors.ctype = 2;
        let second_error = library.error_model_types[0].errors[0].clone();
        library.error_model_types[0].errors.push(second_error);
        library.gadget_types.push(terminal);
        library.check_model_types.push(terminal_check);
        library.error_model_types.push(terminal_errors);
        let mock = make_mock_decoder();
        let coordinator = MonolithicCoordinator::new(
            serde_json::json!({
                "persistent_decoder": persistent_decoder,
                "merge_hyperedges": false,
                "assert_parity_factor": true,
            }),
            DynDecoder::Mock(Arc::clone(&mock)),
        );
        Coordinator::load_library(&coordinator, Request::new(library)).await.unwrap();
        for split_between_gadgets in [true, false] {
            let syndrome = if split_between_gadgets { 0xc0 } else { 0 };
            let selection = if split_between_gadgets { vec![0, 2] } else { vec![0, 1] };
            mock.set_response(vec![syndrome], selection).await;
            for create in [
                instruction::Create::Gadget(make_gadget(1, 1, vec![])),
                instruction::Create::CheckModel(make_check_model(1, 1, 1)),
                instruction::Create::ErrorModel(make_error_model(1, 1, 1)),
                instruction::Create::Gadget(make_gadget(2, 2, vec![(1, 0)])),
                instruction::Create::CheckModel(make_check_model(2, 2, 2)),
                instruction::Create::ErrorModel(make_error_model(2, 2, 2)),
            ] {
                Coordinator::execute(&coordinator, Request::new(bin::Instruction { create: Some(create) }))
                    .await
                    .unwrap();
            }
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
                Coordinator::decode(&coordinator, outcomes(1)),
                Coordinator::decode(&coordinator, outcomes(2)),
            );
            let expected_counts = if split_between_gadgets { [1, 1] } else { [2, 0] };
            for (result, count) in [source, terminal].into_iter().zip(expected_counts) {
                let result = result.unwrap().into_inner();
                assert_eq!(result.syndrome_count, u64::from(split_between_gadgets));
                assert_eq!(result.correction_count, count);
                assert!((result.correction_weight - count as f64 * deq_runtime::misc::util::weight_of(0.1)).abs() < 1e-12);
            }
            reset_keeping_library_and_decoder(&coordinator).await;
        }
    }
}

#[tokio::test]
async fn forced_gap_scores_match_across_cache_merge_and_reweight_modes() {
    for persistent_decoder in [false, true] {
        for merge_hyperedges in [false, true] {
            for decoder_reweighting in ["auto", "disabled"] {
                let mock = make_mock_decoder();
                mock.set_response(vec![0b0100_0000], vec![0, 1]).await;
                let coordinator = MonolithicCoordinator::new(
                    serde_json::json!({
                        "forced_gap": true,
                        "persistent_decoder": persistent_decoder,
                        "merge_hyperedges": merge_hyperedges,
                        "decoder_reweighting": decoder_reweighting
                    }),
                    DynDecoder::Mock(Arc::clone(&mock)),
                );
                Coordinator::load_library(&coordinator, Request::new(forced_gap_library()))
                    .await
                    .unwrap();

                for probability in [None, Some(0.4), None] {
                    let readouts = run_forced_gap_shot(&coordinator, probability).await.unwrap();
                    assert_eq!(readouts.readouts, Some(BitVector { size: 1, data: vec![0] }));
                    assert_eq!(readouts.probabilities.len(), 1);
                    let prior = probability.unwrap_or(0.1);
                    let relative_weight = prior * 0.02 / ((1.0 - prior) * 0.98);
                    let expected = relative_weight / (1.0 + relative_weight);
                    assert!((readouts.probabilities[0] - expected).abs() < 1e-12);
                    reset_keeping_library_and_decoder(&coordinator).await;
                }
                let state = mock.state.read().await;
                assert_eq!(state.loaded_hypergraphs.len(), if persistent_decoder { 2 } else { 0 });
            }
        }
    }
}

#[tokio::test]
async fn forced_gap_search_failure_reaches_monolithic_caller() {
    for persistent_decoder in [false, true] {
        for separate_gap_decoder in [false, true] {
            let hard = make_mock_decoder();
            if separate_gap_decoder {
                hard.set_response(vec![0b0100_0000], vec![0, 1]).await;
            }
            let coordinator = MonolithicCoordinator::with_gap_decoder(
                serde_json::json!({ "forced_gap": true, "persistent_decoder": persistent_decoder }),
                DynDecoder::Mock(hard),
                separate_gap_decoder.then(|| DynDecoder::Mock(make_mock_decoder())),
            );
            Coordinator::load_library(&coordinator, Request::new(forced_gap_library()))
                .await
                .unwrap();
            let error = tokio::time::timeout(std::time::Duration::from_secs(2), run_forced_gap_shot(&coordinator, None))
                .await
                .expect("failed scoring must release every waiting caller")
                .unwrap_err();
            assert_eq!(error.code(), tonic::Code::Internal);
            assert!(error.message().contains("reachable forced-gap constraint"));
        }
    }
}

#[tokio::test]
async fn separate_gap_decoder_preserves_hard_corrections() {
    use deq_runtime::decoder::DecoderFeatures;

    for persistent_decoder in [false, true] {
        for (hard_features, gap_features) in [
            (DecoderFeatures::REWEIGHTS, DecoderFeatures::REWEIGHTS),
            (DecoderFeatures::REWEIGHTS, DecoderFeatures::empty()),
            (DecoderFeatures::empty(), DecoderFeatures::REWEIGHTS),
        ] {
            let hard = Arc::new(MockDecoder::with_features(hard_features));
            let gap = Arc::new(MockDecoder::with_features(gap_features));
            gap.set_response(vec![0b0100_0000], vec![0, 1]).await;
            let coordinator = MonolithicCoordinator::with_gap_decoder(
                serde_json::json!({
                    "forced_gap": true,
                    "persistent_decoder": persistent_decoder,
                    "merge_hyperedges": false,
                }),
                DynDecoder::Mock(Arc::clone(&hard)),
                Some(DynDecoder::Mock(Arc::clone(&gap))),
            );
            Coordinator::load_library(&coordinator, Request::new(forced_gap_library()))
                .await
                .unwrap();
            for probability in [None, Some(0.4), None] {
                let readouts = run_forced_gap_shot(&coordinator, probability).await.unwrap();
                assert_eq!(readouts.readouts, Some(BitVector { size: 1, data: vec![0] }));
                assert_eq!(readouts.correction_count, 0);
                assert_eq!(readouts.correction_weight, 0.0);
                let prior = probability.unwrap_or(0.1);
                let odds = prior * 0.02 / ((1.0 - prior) * 0.98);
                assert!((readouts.probabilities[0] - odds / (1.0 + odds)).abs() < 1e-12);
                reset_keeping_library_and_decoder(&coordinator).await;
            }
            for decoder in [&hard, &gap] {
                let state = decoder.state.read().await;
                assert_eq!(state.decode_calls.len() + state.decode_loaded_calls.len(), 3);
                assert_eq!(state.loaded_hypergraphs.len(), usize::from(persistent_decoder));
                assert_eq!(state.reset_count, 3);
                assert_eq!(
                    state.decode_loaded_calls.iter().any(|call| !call.reweights.is_empty()),
                    persistent_decoder && decoder.supported_features().contains(DecoderFeatures::REWEIGHTS),
                );
            }
        }
    }
}

#[tokio::test]
async fn test_monolithic_coordinator_load_library() {
    let mock = make_mock_decoder();
    let coordinator = make_coordinator(mock.clone());

    Coordinator::load_library(&coordinator, Request::new(make_canonical_library()))
        .await
        .unwrap();

    // Verify types were loaded
    let gadget_types = coordinator.gadget_types.read().await;
    assert!(gadget_types.contains_key(&1));

    let check_model_types = coordinator.check_model_types.read().await;
    assert!(check_model_types.contains_key(&1));

    let error_model_types = coordinator.error_model_types.read().await;
    assert!(error_model_types.contains_key(&1));
}

#[tokio::test]
async fn test_decode_rejects_malformed_outcomes() {
    let coordinator = make_coordinator(make_mock_decoder());
    Coordinator::load_library(&coordinator, Request::new(make_canonical_library()))
        .await
        .unwrap();
    let gid = Coordinator::execute(
        &coordinator,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::Gadget(make_gadget(0, 1, vec![]))),
        }),
    )
    .await
    .unwrap()
    .into_inner()
    .id;

    let wrong_outcome_size = Coordinator::decode(
        &coordinator,
        Request::new(deq_runtime::coordinator::Outcomes {
            gid,
            outcomes: Some(BitVector { size: 2, data: vec![0] }),
            ..Default::default()
        }),
    )
    .await
    .unwrap_err();
    assert_eq!(wrong_outcome_size.code(), tonic::Code::InvalidArgument);
    assert!(
        wrong_outcome_size
            .message()
            .contains("outcomes size 2 does not match gadget measurement count 1")
    );

    let wrong_loss_mask_size = Coordinator::decode(
        &coordinator,
        Request::new(deq_runtime::coordinator::Outcomes {
            gid,
            outcomes: Some(BitVector { size: 1, data: vec![0] }),
            loss_mask: Some(BitVector { size: 2, data: vec![0] }),
            ..Default::default()
        }),
    )
    .await
    .unwrap_err();

    assert_eq!(wrong_loss_mask_size.code(), tonic::Code::InvalidArgument);
    assert!(
        wrong_loss_mask_size
            .message()
            .contains("loss_mask size 2 does not match outcomes size 1")
    );
}

#[tokio::test]
async fn test_gadgets_decoded_together_share_one_decoder_seed() {
    let mock = make_mock_decoder();
    let coordinator = make_coordinator(mock.clone());
    Coordinator::load_library(&coordinator, Request::new(make_default_library()))
        .await
        .unwrap();

    for result in run_canonical_shot_results(&coordinator, None, None, None, [Some(42); 3]).await {
        result.unwrap();
    }
    assert_eq!(mock.state.read().await.decode_calls.last().unwrap().decoder_seed, Some(42));

    // One gadget disagrees. Every request must receive the error without waiting indefinitely.
    reset_keeping_library_and_decoder(&coordinator).await;
    let decode_calls_before = mock.state.read().await.decode_calls.len();
    let results = tokio::time::timeout(
        std::time::Duration::from_secs(30),
        run_canonical_shot_results(&coordinator, None, None, None, [Some(42), Some(23), Some(42)]),
    )
    .await
    .expect("a seed mismatch must not strand any request");
    for result in results {
        let error = result.unwrap_err();
        assert_eq!(error.code(), tonic::Code::InvalidArgument);
        assert!(error.message().contains("decoder_seed must match"), "{}", error.message());
    }
    assert_eq!(mock.state.read().await.decode_calls.len(), decode_calls_before);

    reset_keeping_library_and_decoder(&coordinator).await;
    for result in run_canonical_shot_results(&coordinator, None, None, None, [Some(23); 3]).await {
        result.unwrap();
    }
    assert_eq!(mock.state.read().await.decode_calls.last().unwrap().decoder_seed, Some(23));
}

#[tokio::test]
async fn test_monolithic_coordinator_reset() {
    let mock = make_mock_decoder();
    let coordinator = make_coordinator(mock.clone());

    Coordinator::load_library(&coordinator, Request::new(make_canonical_library()))
        .await
        .unwrap();

    // Reset with library
    Coordinator::reset(
        &coordinator,
        Request::new(deq_runtime::coordinator::ResetRequest {
            reset_library: true,
            reset_decoder_service: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // Verify library was cleared
    let gadget_types = coordinator.gadget_types.read().await;
    assert!(gadget_types.is_empty());

    // Verify ID counters were reset
    let next_gid = *coordinator.next_gid.lock().await;
    assert_eq!(next_gid, 1);

    // Verify decoder was reset
    let state = mock.state.read().await;
    assert_eq!(state.reset_count, 1);
}

#[tokio::test]
async fn test_monolithic_coordinator_auto_assigned_gid() {
    let mock = make_mock_decoder();
    let coordinator = make_coordinator(mock.clone());

    Coordinator::load_library(&coordinator, Request::new(make_canonical_library()))
        .await
        .unwrap();

    // Auto-assign (gid=0)
    let gadget = make_gadget(0, 1, vec![]);
    let response = Coordinator::execute(
        &coordinator,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::Gadget(gadget)),
        }),
    )
    .await
    .unwrap();

    let gid = response.into_inner().id;
    assert_eq!(gid, 1);

    // Verify gadget exists
    let gadgets = coordinator.gadgets.read().await;
    assert!(gadgets.contains_key(&1));
}

#[tokio::test]
async fn test_monolithic_coordinator_user_provided_gid() {
    let mock = make_mock_decoder();
    let coordinator = make_coordinator(mock.clone());

    Coordinator::load_library(&coordinator, Request::new(make_canonical_library()))
        .await
        .unwrap();

    // User provides gid=100
    let gadget = make_gadget(100, 1, vec![]);
    let response = Coordinator::execute(
        &coordinator,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::Gadget(gadget)),
        }),
    )
    .await
    .unwrap();

    assert_eq!(response.into_inner().id, 100);

    // Verify gadget exists with correct id
    let gadgets = coordinator.gadgets.read().await;
    assert!(gadgets.contains_key(&100));
}

#[tokio::test]
async fn test_monolithic_coordinator_mixed_gid_assignment() {
    let mock = make_mock_decoder();
    let coordinator = make_coordinator(mock.clone());

    Coordinator::load_library(&coordinator, Request::new(make_canonical_library()))
        .await
        .unwrap();

    // User provides gid=1 (would conflict with first auto-assignment)
    let gadget1 = make_gadget(1, 1, vec![]);
    let response = Coordinator::execute(
        &coordinator,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::Gadget(gadget1)),
        }),
    )
    .await
    .unwrap();
    assert_eq!(response.into_inner().id, 1);

    // Auto-assign should skip 1 and use 2
    let gadget2 = make_gadget(0, 1, vec![]);
    let response = Coordinator::execute(
        &coordinator,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::Gadget(gadget2)),
        }),
    )
    .await
    .unwrap();
    assert_eq!(response.into_inner().id, 2);

    // Verify both gadgets exist
    let gadgets = coordinator.gadgets.read().await;
    assert!(gadgets.contains_key(&1));
    assert!(gadgets.contains_key(&2));
}

#[tokio::test]
async fn test_monolithic_coordinator_cid_assignment() {
    let mock = make_mock_decoder();
    let coordinator = make_coordinator(mock.clone());

    Coordinator::load_library(&coordinator, Request::new(make_canonical_library()))
        .await
        .unwrap();

    // Create gadget first
    let gadget = make_gadget(0, 1, vec![]);
    let gid_response = Coordinator::execute(
        &coordinator,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::Gadget(gadget)),
        }),
    )
    .await
    .unwrap();
    let gid = gid_response.into_inner().id;

    // User provides cid=50
    let check_model = make_check_model(50, 1, gid);
    let response = Coordinator::execute(
        &coordinator,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::CheckModel(check_model)),
        }),
    )
    .await
    .unwrap();

    assert_eq!(response.into_inner().id, 50);

    // Verify check model exists
    let check_models = coordinator.check_models.read().await;
    assert!(check_models.contains_key(&50));
}

#[tokio::test]
async fn test_monolithic_coordinator_eid_assignment() {
    let mock = make_mock_decoder();
    let coordinator = make_coordinator(mock.clone());

    Coordinator::load_library(&coordinator, Request::new(make_canonical_library()))
        .await
        .unwrap();

    // Create gadget
    let gadget = make_gadget(0, 1, vec![]);
    let gid = Coordinator::execute(
        &coordinator,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::Gadget(gadget)),
        }),
    )
    .await
    .unwrap()
    .into_inner()
    .id;

    // Create check model
    let check_model = make_check_model(0, 1, gid);
    let cid = Coordinator::execute(
        &coordinator,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::CheckModel(check_model)),
        }),
    )
    .await
    .unwrap()
    .into_inner()
    .id;

    // User provides eid=99
    let error_model = make_error_model(99, 1, cid);
    let response = Coordinator::execute(
        &coordinator,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::ErrorModel(error_model)),
        }),
    )
    .await
    .unwrap();

    assert_eq!(response.into_inner().id, 99);

    // Verify error model exists
    let error_models = coordinator.error_models.read().await;
    assert!(error_models.contains_key(&99));
}

#[tokio::test]
async fn test_invalid_error_model_probability_modifier_is_atomic() {
    let coordinator = make_coordinator(make_mock_decoder());
    Coordinator::load_library(&coordinator, Request::new(make_canonical_library()))
        .await
        .unwrap();
    let gid = Coordinator::execute(
        &coordinator,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::Gadget(make_gadget(0, 1, vec![]))),
        }),
    )
    .await
    .unwrap()
    .into_inner()
    .id;
    let cid = Coordinator::execute(
        &coordinator,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::CheckModel(make_check_model(0, 1, gid))),
        }),
    )
    .await
    .unwrap()
    .into_inner()
    .id;
    let mut error_model = make_error_model(0, 1, cid);
    error_model.modifier = Some(bin::error_model::ErrorModelModifier {
        probability_modifier: Some(bin::ProbabilityModifier {
            probabilities: vec![0.1, 0.2],
            ..Default::default()
        }),
        ..Default::default()
    });

    let error = Coordinator::execute(
        &coordinator,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::ErrorModel(error_model)),
        }),
    )
    .await
    .unwrap_err();

    assert_eq!(error.code(), tonic::Code::InvalidArgument);
    assert!(coordinator.error_models.read().await.is_empty());
    assert!(coordinator.check_models.read().await[&cid].attaching_eid_vec.is_empty());
    assert_eq!(*coordinator.next_eid.lock().await, 1);
}

#[tokio::test]
async fn test_oversized_remote_reroute_is_atomic() {
    let coordinator = make_coordinator(make_mock_decoder());
    Coordinator::load_library(&coordinator, Request::new(make_canonical_library()))
        .await
        .unwrap();
    let gid = Coordinator::execute(
        &coordinator,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::Gadget(make_gadget(0, 1, vec![]))),
        }),
    )
    .await
    .unwrap()
    .into_inner()
    .id;
    let mut check_model = make_check_model(0, 1, gid);
    check_model.modifier = Some(bin::check_model::CheckModelModifier {
        reroute_remote_gadgets: vec![bin::check_model::check_model_modifier::RerouteRemoteGadget {
            remote_gadget_index: 65_536,
            value: None,
        }],
    });

    let error = Coordinator::execute(
        &coordinator,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::CheckModel(check_model)),
        }),
    )
    .await
    .unwrap_err();

    assert_eq!(error.code(), tonic::Code::InvalidArgument);
    assert!(coordinator.check_models.read().await.is_empty());
    assert!(coordinator.gadgets.read().await[&gid].binding_cid.borrow().is_none());
    assert_eq!(*coordinator.next_cid.lock().await, 1);
}

/// Creates the default_library from the Python test suite (library_validator_test.py).
/// This is a complete library with:
/// - 2 port types (rep-code with 1 observable, surface-code with 2 observables)
/// - 3 gadget types (initialize, cnot, measure)
/// - 2 check model types
/// - 2 error model types
fn make_default_library() -> bin::Library {
    // Port types
    let port_type_rep = bin::PortType {
        ptype: 1,
        name: "rep-code".to_string(),
        observables: vec![bin::port_type::Observable {
            tag: "logical_z".to_string(),
            ..Default::default()
        }],
        ..Default::default()
    };

    let port_type_surface = bin::PortType {
        ptype: 2,
        name: "surface-code".to_string(),
        observables: vec![
            bin::port_type::Observable {
                tag: "logical_x".to_string(),
                ..Default::default()
            },
            bin::port_type::Observable {
                tag: "logical_z".to_string(),
                ..Default::default()
            },
        ],
        ..Default::default()
    };

    // Gadget type 1: initialize (no inputs, 1 output of ptype=1)
    // correction_propagation: rows=1 (output obs), cols=1 (0 input obs + 1)
    let gadget_type_initialize = bin::GadgetType {
        gtype: 1,
        name: "initialize".to_string(),
        inputs: vec![],
        outputs: vec![bin::gadget_type::Port {
            ptype: 1,
            ..Default::default()
        }],
        measurements: vec![
            bin::gadget_type::Measurement {
                tag: "m1".to_string(),
                ..Default::default()
            },
            bin::gadget_type::Measurement {
                tag: "m2".to_string(),
                ..Default::default()
            },
        ],
        // correction_propagation: rows=1 (output obs), cols=1 (0 input obs + 1)
        correction_propagation: Some(BitMatrix {
            rows: 1,
            cols: 1,
            ..Default::default()
        }),
        // logical_correction: rows=1 (output obs), cols=0 (0 readouts)
        logical_correction: Some(BitMatrix {
            rows: 1,
            cols: 0,
            ..Default::default()
        }),
        // readout_propagation: rows=0 (0 readouts), cols=1 (0 input obs + 1)
        readout_propagation: Some(BitMatrix {
            rows: 0,
            cols: 1,
            ..Default::default()
        }),
        physical_correction: Some(BitMatrix {
            rows: 1,
            cols: 2,
            ..Default::default()
        }),
        ..Default::default()
    };

    // Gadget type 2: cnot (1 input of ptype=1, 1 output of ptype=2)
    // input has 1 observable, output has 2 observables
    // 2 measurements, 0 readouts
    let gadget_type_cnot = bin::GadgetType {
        gtype: 2,
        name: "cnot".to_string(),
        inputs: vec![bin::gadget_type::Port {
            ptype: 1,
            ..Default::default()
        }],
        outputs: vec![bin::gadget_type::Port {
            ptype: 2,
            ..Default::default()
        }],
        measurements: vec![
            bin::gadget_type::Measurement {
                tag: "m3".to_string(),
                ..Default::default()
            },
            bin::gadget_type::Measurement {
                tag: "m4".to_string(),
                ..Default::default()
            },
        ],
        // correction_propagation: rows=2 (output obs), cols=2 (1 input obs + 1)
        // bits set at (0,0) and (0,1)
        correction_propagation: Some(BitMatrix {
            rows: 2,
            cols: 2,
            i: vec![0, 0],
            j: vec![0, 1],
        }),
        // logical_correction: rows=2 (output obs), cols=0 (0 readouts)
        logical_correction: Some(BitMatrix {
            rows: 2,
            cols: 0,
            ..Default::default()
        }),
        // readout_propagation: rows=0 (0 readouts), cols=2 (1 input obs + 1)
        readout_propagation: Some(BitMatrix {
            rows: 0,
            cols: 2,
            ..Default::default()
        }),
        physical_correction: Some(BitMatrix {
            rows: 2,
            cols: 2,
            ..Default::default()
        }),
        ..Default::default()
    };

    // Gadget type 3: measure (1 input of ptype=2, no outputs)
    // input has 2 observables
    // readout_propagation: rows=1 (readouts), cols=3 (2 input obs + 1)
    let gadget_type_measure = bin::GadgetType {
        gtype: 3,
        name: "measure".to_string(),
        inputs: vec![bin::gadget_type::Port {
            ptype: 2,
            ..Default::default()
        }],
        outputs: vec![],
        measurements: vec![
            bin::gadget_type::Measurement {
                tag: "m5".to_string(),
                ..Default::default()
            },
            bin::gadget_type::Measurement {
                tag: "m6".to_string(),
                ..Default::default()
            },
            bin::gadget_type::Measurement {
                tag: "m7".to_string(),
                ..Default::default()
            },
        ],
        readouts: vec![bin::gadget_type::Readout {
            tag: "r1".to_string(),
            measurement_indices: vec![0, 2],
            ..Default::default()
        }],
        // rows=1, cols=3, bits set at (0,0) and (0,2)
        readout_propagation: Some(BitMatrix {
            rows: 1,
            cols: 3,
            i: vec![0, 0],
            j: vec![0, 2],
        }),
        // correction_propagation: rows=0, cols=3 (no outputs)
        correction_propagation: Some(BitMatrix {
            rows: 0,
            cols: 3,
            ..Default::default()
        }),
        // logical_correction: rows=0, cols=1
        logical_correction: Some(BitMatrix {
            rows: 0,
            cols: 1,
            ..Default::default()
        }),
        physical_correction: Some(BitMatrix {
            rows: 0,
            cols: 3,
            ..Default::default()
        }),
        ..Default::default()
    };

    // Check model type 1: attached to gtype=2
    let check_model_type_1 = bin::CheckModelType {
        ctype: 1,
        gtype: 2,
        remote_gadgets: vec![
            bin::check_model_type::RemoteGadget {
                port: Some(bin::check_model_type::remote_gadget::Port::Input(0)),
                expecting_gtype: 1,
                measurement_bias: 1,
                ..Default::default()
            },
            bin::check_model_type::RemoteGadget {
                port: Some(bin::check_model_type::remote_gadget::Port::Output(0)),
                previous_remote_gadget: Some(0),
                expecting_gtype: 2,
                ..Default::default()
            },
            bin::check_model_type::RemoteGadget {
                port: Some(bin::check_model_type::remote_gadget::Port::Output(0)),
                previous_remote_gadget: None,
                expecting_gtype: 3,
                ..Default::default()
            },
        ],
        checks: vec![
            bin::check_model_type::Check {
                tag: "c1".to_string(),
                measurements: vec![
                    bin::check_model_type::RemoteMeasurement {
                        measurement_index: 1,
                        remote_gadget: None,
                    },
                    bin::check_model_type::RemoteMeasurement {
                        measurement_index: 0,
                        remote_gadget: Some(0),
                    },
                    bin::check_model_type::RemoteMeasurement {
                        measurement_index: 0,
                        remote_gadget: Some(1),
                    },
                    bin::check_model_type::RemoteMeasurement {
                        measurement_index: 1,
                        remote_gadget: Some(2),
                    },
                ],
                ..Default::default()
            },
            bin::check_model_type::Check {
                tag: "c2".to_string(),
                ..Default::default()
            },
            bin::check_model_type::Check {
                tag: "c3".to_string(),
                ..Default::default()
            },
        ],
        ..Default::default()
    };

    // Check model type 2: attached to gtype=3
    let check_model_type_2 = bin::CheckModelType {
        ctype: 2,
        gtype: 3,
        remote_gadgets: vec![bin::check_model_type::RemoteGadget {
            port: Some(bin::check_model_type::remote_gadget::Port::Input(0)),
            expecting_gtype: 2,
            ..Default::default()
        }],
        checks: vec![
            bin::check_model_type::Check {
                tag: "c4".to_string(),
                measurements: vec![
                    bin::check_model_type::RemoteMeasurement {
                        measurement_index: 0,
                        remote_gadget: None,
                    },
                    bin::check_model_type::RemoteMeasurement {
                        measurement_index: 1,
                        remote_gadget: None,
                    },
                    bin::check_model_type::RemoteMeasurement {
                        measurement_index: 2,
                        remote_gadget: None,
                    },
                    bin::check_model_type::RemoteMeasurement {
                        measurement_index: 0,
                        remote_gadget: Some(0),
                    },
                ],
                ..Default::default()
            },
            bin::check_model_type::Check {
                tag: "c5".to_string(),
                ..Default::default()
            },
            bin::check_model_type::Check {
                tag: "c6".to_string(),
                ..Default::default()
            },
        ],
        ..Default::default()
    };

    // Error model type 1: attached to ctype=1
    let error_model_type_1 = bin::ErrorModelType {
        etype: 1,
        ctype: 1,
        remote_check_models: vec![
            bin::error_model_type::RemoteCheckModel {
                port: Some(bin::error_model_type::remote_check_model::Port::Output(0)),
                expecting_ctype: 2,
                ..Default::default()
            },
            bin::error_model_type::RemoteCheckModel {
                port: Some(bin::error_model_type::remote_check_model::Port::Input(0)),
                previous_remote_check_model: Some(0),
                expecting_ctype: 1,
                ..Default::default()
            },
            bin::error_model_type::RemoteCheckModel {
                port: Some(bin::error_model_type::remote_check_model::Port::Output(0)),
                expecting_ctype: 2,
                ..Default::default()
            },
        ],
        errors: vec![bin::error_model_type::Error {
            probability: 0.1,
            residual: vec![0],
            checks: vec![
                bin::error_model_type::RemoteCheck {
                    check_index: 0,
                    remote_check_model: None,
                },
                bin::error_model_type::RemoteCheck {
                    check_index: 1,
                    remote_check_model: Some(1),
                },
                bin::error_model_type::RemoteCheck {
                    check_index: 1,
                    remote_check_model: Some(2),
                },
            ],
            ..Default::default()
        }],
        ..Default::default()
    };

    // Error model type 2: attached to ctype=2
    let error_model_type_2 = bin::ErrorModelType {
        etype: 2,
        ctype: 2,
        remote_check_models: vec![bin::error_model_type::RemoteCheckModel {
            port: Some(bin::error_model_type::remote_check_model::Port::Input(0)),
            expecting_ctype: 1,
            ..Default::default()
        }],
        errors: vec![bin::error_model_type::Error {
            probability: 0.1,
            readout_flips: vec![0],
            ..Default::default()
        }],
        ..Default::default()
    };

    bin::Library {
        port_types: vec![port_type_rep, port_type_surface],
        gadget_types: vec![gadget_type_initialize, gadget_type_cnot, gadget_type_measure],
        check_model_types: vec![check_model_type_1, check_model_type_2],
        error_model_types: vec![error_model_type_1, error_model_type_2],
        ..Default::default()
    }
}

/// Test that executing the default_library program produces the correct internal state.
/// This mirrors the structure from Python test library_validator_test.py.
///
/// The program creates:
/// - 3 gadgets (initialize, cnot, measure)
/// - 2 check models (ctype=1 attached to gid=2, ctype=2 attached to gid=3)
/// - 2 error models (etype=1 attached to cid=1, etype=2 attached to cid=2)
///
/// The check model types have:
/// - ctype=1: 3 checks (c1, c2, c3)
/// - ctype=2: 3 checks (c4, c5, c6)
/// Total: 6 checks
///
/// The error model types have:
/// - etype=1: 1 error touching 3 checks
/// - etype=2: 1 error with readout flip
/// Total: 2 errors
#[tokio::test]
async fn test_hypergraph_construction_with_default_library() {
    let mock = make_mock_decoder();
    let coordinator = make_coordinator(mock.clone());

    // Load the library
    Coordinator::load_library(&coordinator, Request::new(make_default_library()))
        .await
        .unwrap();

    // Execute the program as in default_library:
    // 1. gadget(gtype=1, tag="initialize")
    let gid1 = Coordinator::execute(
        &coordinator,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::Gadget(bin::Gadget {
                gid: 0,
                gtype: 1,
                tag: "initialize".to_string(),
                ..Default::default()
            })),
        }),
    )
    .await
    .unwrap()
    .into_inner()
    .id;
    assert_eq!(gid1, 1);

    // 2. gadget(gtype=2, tag="idle", connector to gid=1 port=0)
    let gid2 = Coordinator::execute(
        &coordinator,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::Gadget(bin::Gadget {
                gid: 0,
                gtype: 2,
                tag: "idle".to_string(),
                connectors: vec![bin::gadget::Connector { gid: 1, port: 0 }],
                ..Default::default()
            })),
        }),
    )
    .await
    .unwrap()
    .into_inner()
    .id;
    assert_eq!(gid2, 2);

    // 3. check_model(ctype=1, gid=2)
    let cid1 = Coordinator::execute(
        &coordinator,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::CheckModel(bin::CheckModel {
                cid: 0,
                ctype: 1,
                gid: 2,
                ..Default::default()
            })),
        }),
    )
    .await
    .unwrap()
    .into_inner()
    .id;
    assert_eq!(cid1, 1);

    // 4. error_model(etype=1, cid=1)
    let eid1 = Coordinator::execute(
        &coordinator,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::ErrorModel(bin::ErrorModel {
                eid: 0,
                etype: 1,
                cid: 1,
                ..Default::default()
            })),
        }),
    )
    .await
    .unwrap()
    .into_inner()
    .id;
    assert_eq!(eid1, 1);

    // 5. gadget(gtype=3, tag="measure", connector to gid=2 port=0)
    let gid3 = Coordinator::execute(
        &coordinator,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::Gadget(bin::Gadget {
                gid: 0,
                gtype: 3,
                tag: "measure".to_string(),
                connectors: vec![bin::gadget::Connector { gid: 2, port: 0 }],
                ..Default::default()
            })),
        }),
    )
    .await
    .unwrap()
    .into_inner()
    .id;
    assert_eq!(gid3, 3);

    // 6. check_model(ctype=2, gid=3)
    let cid2 = Coordinator::execute(
        &coordinator,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::CheckModel(bin::CheckModel {
                cid: 0,
                ctype: 2,
                gid: 3,
                ..Default::default()
            })),
        }),
    )
    .await
    .unwrap()
    .into_inner()
    .id;
    assert_eq!(cid2, 2);

    // 7. error_model(etype=2, cid=2)
    let eid2 = Coordinator::execute(
        &coordinator,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::ErrorModel(bin::ErrorModel {
                eid: 0,
                etype: 2,
                cid: 2,
                ..Default::default()
            })),
        }),
    )
    .await
    .unwrap()
    .into_inner()
    .id;
    assert_eq!(eid2, 2);

    // Verify the internal state was correctly constructed
    // 3 gadgets
    let gadgets = coordinator.gadgets.read().await;
    assert_eq!(gadgets.len(), 3, "Expected 3 gadgets");
    assert!(gadgets.contains_key(&1), "gid=1 should exist");
    assert!(gadgets.contains_key(&2), "gid=2 should exist");
    assert!(gadgets.contains_key(&3), "gid=3 should exist");

    // Verify gadget types
    assert_eq!(gadgets.get(&1).unwrap().instance.gtype, 1);
    assert_eq!(gadgets.get(&2).unwrap().instance.gtype, 2);
    assert_eq!(gadgets.get(&3).unwrap().instance.gtype, 3);

    // Verify connectors
    assert!(gadgets.get(&1).unwrap().instance.connectors.is_empty());
    assert_eq!(gadgets.get(&2).unwrap().instance.connectors.len(), 1);
    assert_eq!(gadgets.get(&2).unwrap().instance.connectors[0].gid, 1);
    assert_eq!(gadgets.get(&3).unwrap().instance.connectors.len(), 1);
    assert_eq!(gadgets.get(&3).unwrap().instance.connectors[0].gid, 2);
    drop(gadgets);

    // 2 check models
    let check_models = coordinator.check_models.read().await;
    assert_eq!(check_models.len(), 2, "Expected 2 check models");
    assert!(check_models.contains_key(&1), "cid=1 should exist");
    assert!(check_models.contains_key(&2), "cid=2 should exist");

    // Verify check model bindings
    assert_eq!(check_models.get(&1).unwrap().instance.gid, 2);
    assert_eq!(check_models.get(&1).unwrap().instance.ctype, 1);
    assert_eq!(check_models.get(&2).unwrap().instance.gid, 3);
    assert_eq!(check_models.get(&2).unwrap().instance.ctype, 2);
    drop(check_models);

    // 2 error models
    let error_models = coordinator.error_models.read().await;
    assert_eq!(error_models.len(), 2, "Expected 2 error models");
    assert!(error_models.contains_key(&1), "eid=1 should exist");
    assert!(error_models.contains_key(&2), "eid=2 should exist");

    // Verify error model bindings
    assert_eq!(error_models.get(&1).unwrap().instance.cid, 1);
    assert_eq!(error_models.get(&1).unwrap().instance.etype, 1);
    assert_eq!(error_models.get(&2).unwrap().instance.cid, 2);
    assert_eq!(error_models.get(&2).unwrap().instance.etype, 2);
    drop(error_models);

    // Verify the check model types have the expected number of checks
    let check_model_types = coordinator.check_model_types.read().await;
    let cmt1 = check_model_types.get(&1).unwrap();
    let cmt2 = check_model_types.get(&2).unwrap();
    assert_eq!(cmt1.checks.len(), 3, "ctype=1 should have 3 checks");
    assert_eq!(cmt2.checks.len(), 3, "ctype=2 should have 3 checks");
    drop(check_model_types);

    // Verify the error model types have the expected number of errors
    let error_model_types = coordinator.error_model_types.read().await;
    let emt1 = error_model_types.get(&1).unwrap();
    let emt2 = error_model_types.get(&2).unwrap();
    assert_eq!(emt1.errors.len(), 1, "etype=1 should have 1 error");
    assert_eq!(emt2.errors.len(), 1, "etype=2 should have 1 error");

    // Verify error details
    assert!(
        (emt1.errors[0].probability - 0.1).abs() < 1e-9,
        "etype=1 error probability should be 0.1"
    );
    assert!(
        (emt2.errors[0].probability - 0.1).abs() < 1e-9,
        "etype=2 error probability should be 0.1"
    );

    // etype=1 error should touch 3 checks
    assert_eq!(emt1.errors[0].checks.len(), 3, "etype=1 error should reference 3 checks");

    // etype=2 error should have 1 readout flip
    assert_eq!(
        emt2.errors[0].readout_flips.len(),
        1,
        "etype=2 error should have 1 readout flip"
    );
}

/// Test that invoking decode triggers hypergraph construction and sends it to the decoder.
/// Uses the default_library and provides measurement outcomes to trigger the decode flow.
#[tokio::test]
async fn test_decode_triggers_hypergraph_construction() {
    let mock = make_mock_decoder();
    let coordinator = make_coordinator(mock.clone());

    // Load the library
    Coordinator::load_library(&coordinator, Request::new(make_default_library()))
        .await
        .unwrap();

    // Execute the full program
    // 1. gadget(gtype=1)
    Coordinator::execute(
        &coordinator,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::Gadget(bin::Gadget {
                gid: 0,
                gtype: 1,
                ..Default::default()
            })),
        }),
    )
    .await
    .unwrap();

    // 2. gadget(gtype=2, connector to gid=1)
    Coordinator::execute(
        &coordinator,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::Gadget(bin::Gadget {
                gid: 0,
                gtype: 2,
                connectors: vec![bin::gadget::Connector { gid: 1, port: 0 }],
                ..Default::default()
            })),
        }),
    )
    .await
    .unwrap();

    // 3. check_model(ctype=1, gid=2)
    Coordinator::execute(
        &coordinator,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::CheckModel(bin::CheckModel {
                cid: 0,
                ctype: 1,
                gid: 2,
                ..Default::default()
            })),
        }),
    )
    .await
    .unwrap();

    // 4. error_model(etype=1, cid=1)
    Coordinator::execute(
        &coordinator,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::ErrorModel(bin::ErrorModel {
                eid: 0,
                etype: 1,
                cid: 1,
                ..Default::default()
            })),
        }),
    )
    .await
    .unwrap();

    // 5. gadget(gtype=3, connector to gid=2)
    Coordinator::execute(
        &coordinator,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::Gadget(bin::Gadget {
                gid: 0,
                gtype: 3,
                connectors: vec![bin::gadget::Connector { gid: 2, port: 0 }],
                ..Default::default()
            })),
        }),
    )
    .await
    .unwrap();

    // 6. check_model(ctype=2, gid=3)
    Coordinator::execute(
        &coordinator,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::CheckModel(bin::CheckModel {
                cid: 0,
                ctype: 2,
                gid: 3,
                ..Default::default()
            })),
        }),
    )
    .await
    .unwrap();

    // 7. error_model(etype=2, cid=2)
    Coordinator::execute(
        &coordinator,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::ErrorModel(bin::ErrorModel {
                eid: 0,
                etype: 2,
                cid: 2,
                ..Default::default()
            })),
        }),
    )
    .await
    .unwrap();

    // Now load outcomes for all gadgets to trigger decode
    // gid=1 has 2 measurements, gid=2 has 2 measurements, gid=3 has 3 measurements
    // Note: decode() awaits until the final gadget completes decoding.
    // We must call all decodes concurrently, otherwise non-final gadgets block forever.

    let coordinator_clone1 = &coordinator;
    let coordinator_clone2 = &coordinator;
    let coordinator_clone3 = &coordinator;

    // Spawn all decode calls concurrently using tokio::join!
    let (result1, result2, result3) = tokio::join!(
        async {
            Coordinator::decode(
                coordinator_clone1,
                Request::new(deq_runtime::coordinator::Outcomes {
                    gid: 1,
                    outcomes: Some(BitVector { data: vec![0], size: 2 }),
                    ..Default::default()
                }),
            )
            .await
        },
        async {
            Coordinator::decode(
                coordinator_clone2,
                Request::new(deq_runtime::coordinator::Outcomes {
                    gid: 2,
                    outcomes: Some(BitVector { data: vec![0], size: 2 }),
                    ..Default::default()
                }),
            )
            .await
        },
        async {
            Coordinator::decode(
                coordinator_clone3,
                Request::new(deq_runtime::coordinator::Outcomes {
                    gid: 3,
                    outcomes: Some(BitVector { data: vec![0], size: 3 }),
                    ..Default::default()
                }),
            )
            .await
        }
    );

    result1.unwrap();
    result2.unwrap();
    result3.unwrap();

    // Verify the hypergraph was sent to the decoder
    let state = mock.state.read().await;

    // With persistent_decoder=false, decode_calls should have been made
    // (not load_hypergraph + decode_loaded)
    assert!(
        !state.decode_calls.is_empty() || !state.loaded_hypergraphs.is_empty(),
        "Expected either decode_calls or loaded_hypergraphs"
    );

    // Check the hypergraph structure
    if !state.decode_calls.is_empty() {
        let hypergraph = &state.decode_calls[0].hypergraph;

        // The canonical form has 6 checks (vertices)
        assert_eq!(hypergraph.vertex_num, 6, "Expected 6 vertices (checks) in the hypergraph");

        // Only errors with non-trivial syndrome (checks) are included in hypergraph.
        // etype=2 only has readout_flips and no checks, so it's not included.
        // Thus we expect 1 hyperedge (from etype=1).
        assert_eq!(
            hypergraph.hyperedges.len(),
            1,
            "Expected 1 hyperedge (error with checks) in the hypergraph"
        );

        // Verify error probability
        let first_error = &hypergraph.hyperedges[0];
        assert!(
            (first_error.probability - 0.1).abs() < 1e-9,
            "Expected probability 0.1, got {}",
            first_error.probability
        );

        // First error should touch 3 checks (c1, c2, c5 = indices 0, 1, 4)
        assert_eq!(first_error.vertices.len(), 3, "First error should touch 3 checks");
        assert!(first_error.vertices.contains(&0), "Error should touch check 0");
        assert!(first_error.vertices.contains(&1), "Error should touch check 1");
        assert!(first_error.vertices.contains(&4), "Error should touch check 4");
    }
}

/// Test remote_conditional_correction with a chain of gadgets where the correction actually affects
/// the output observable.
///
/// Setup:
/// - Three gadgets: gid=1 -> gid=2 -> gid=3
/// - Gadget 2 has remote_conditional_correction referencing gadget 1's readout
/// - This tests that the remote correction is correctly applied across multiple gadgets
#[tokio::test]
async fn test_remote_conditional_correction_affects_residual() {
    let mock = make_mock_decoder();
    let coordinator = make_coordinator(mock.clone());

    // Port type with 1 observable
    let port_type = bin::PortType {
        ptype: 1,
        observables: vec![bin::port_type::Observable {
            tag: "Z".to_string(),
            ..Default::default()
        }],
        ..Default::default()
    };

    // Gadget type 1: source gadget with 1 output, 1 readout
    let gadget_type_1 = bin::GadgetType {
        gtype: 1,
        inputs: vec![],
        outputs: vec![bin::gadget_type::Port {
            ptype: 1,
            ..Default::default()
        }],
        measurements: vec![bin::gadget_type::Measurement::default()],
        readouts: vec![bin::gadget_type::Readout {
            measurement_indices: vec![0],
            ..Default::default()
        }],
        correction_propagation: Some(BitMatrix {
            rows: 1,
            cols: 1,
            ..Default::default()
        }),
        readout_propagation: Some(BitMatrix {
            rows: 1,
            cols: 1,
            ..Default::default()
        }),
        logical_correction: Some(BitMatrix {
            rows: 1,
            cols: 1,
            ..Default::default()
        }),
        physical_correction: Some(BitMatrix {
            rows: 1,
            cols: 1,
            ..Default::default()
        }),
        ..Default::default()
    };

    // Gadget type 2: middle gadget with 1 input, 1 output, 1 readout
    let gadget_type_2 = bin::GadgetType {
        gtype: 2,
        inputs: vec![bin::gadget_type::Port {
            ptype: 1,
            ..Default::default()
        }],
        outputs: vec![bin::gadget_type::Port {
            ptype: 1,
            ..Default::default()
        }],
        measurements: vec![bin::gadget_type::Measurement::default()],
        readouts: vec![bin::gadget_type::Readout {
            measurement_indices: vec![0],
            ..Default::default()
        }],
        // correction_propagation: pass through the input observable
        // rows=1 (output obs), cols=2 (1 input obs + 1)
        // Set bit at (0, 0) for output[0] = input[0]
        correction_propagation: Some(BitMatrix {
            rows: 1,
            cols: 2,
            i: vec![0],
            j: vec![0],
        }),
        readout_propagation: Some(BitMatrix {
            rows: 1,
            cols: 2,
            ..Default::default()
        }),
        logical_correction: Some(BitMatrix {
            rows: 1,
            cols: 1,
            ..Default::default()
        }),
        physical_correction: Some(BitMatrix {
            rows: 1,
            cols: 1,
            ..Default::default()
        }),
        ..Default::default()
    };

    // Gadget type 3: sink gadget with 1 input, no outputs, 1 readout
    let gadget_type_3 = bin::GadgetType {
        gtype: 3,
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
            cols: 2,
            ..Default::default()
        }),
        // Readout XORs with input observable
        // Set bit at (0, 0) for readout[0] XOR= input_observable[0]
        readout_propagation: Some(BitMatrix {
            rows: 1,
            cols: 2,
            i: vec![0],
            j: vec![0],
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

    let check_model_type = bin::CheckModelType {
        ctype: 1,
        gtype: 0, // WILDCARD
        checks: vec![],
        ..Default::default()
    };

    let error_model_type = bin::ErrorModelType {
        etype: 1,
        ctype: 0, // WILDCARD
        errors: vec![],
        ..Default::default()
    };

    let library = bin::Library {
        port_types: vec![port_type],
        gadget_types: vec![gadget_type_1, gadget_type_2, gadget_type_3],
        check_model_types: vec![check_model_type],
        error_model_types: vec![error_model_type],
        ..Default::default()
    };

    Coordinator::load_library(&coordinator, Request::new(library)).await.unwrap();

    // Create gadget 1
    Coordinator::execute(
        &coordinator,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::Gadget(bin::Gadget {
                gid: 1,
                gtype: 1,
                ..Default::default()
            })),
        }),
    )
    .await
    .unwrap();

    // Check model and error model for gadget 1
    Coordinator::execute(
        &coordinator,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::CheckModel(bin::CheckModel {
                cid: 1,
                ctype: 1,
                gid: 1,
                ..Default::default()
            })),
        }),
    )
    .await
    .unwrap();

    Coordinator::execute(
        &coordinator,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::ErrorModel(bin::ErrorModel {
                eid: 1,
                etype: 1,
                cid: 1,
                ..Default::default()
            })),
        }),
    )
    .await
    .unwrap();

    // Create gadget 2 (middle, with remote_conditional_correction from gadget 1)
    // The remote_conditional_correction XORs gadget 1's readout[0] into gadget 2's output observable
    Coordinator::execute(
        &coordinator,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::Gadget(bin::Gadget {
                gid: 2,
                gtype: 2,
                connectors: vec![bin::gadget::Connector { gid: 1, port: 0 }],
                modifier: Some(bin::GadgetModifier {
                    remote_conditional_correction: Some(bin::RemoteConditionalCorrection {
                        remote_readouts: vec![bin::remote_conditional_correction::RemoteReadout {
                            gid: 1,
                            readout_index: 0,
                        }],
                        // Correction matrix: 1 row (1 output observable), 1 col (1 remote readout)
                        // output[0] XOR= remote_readout[0]
                        // Set bit at (0, 0)
                        correction: Some(BitMatrix {
                            rows: 1,
                            cols: 1,
                            i: vec![0],
                            j: vec![0],
                        }),
                    }),
                    ..Default::default()
                }),
                ..Default::default()
            })),
        }),
    )
    .await
    .unwrap();

    Coordinator::execute(
        &coordinator,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::CheckModel(bin::CheckModel {
                cid: 2,
                ctype: 1,
                gid: 2,
                ..Default::default()
            })),
        }),
    )
    .await
    .unwrap();

    Coordinator::execute(
        &coordinator,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::ErrorModel(bin::ErrorModel {
                eid: 2,
                etype: 1,
                cid: 2,
                ..Default::default()
            })),
        }),
    )
    .await
    .unwrap();

    // Create gadget 3 (sink)
    Coordinator::execute(
        &coordinator,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::Gadget(bin::Gadget {
                gid: 3,
                gtype: 3,
                connectors: vec![bin::gadget::Connector { gid: 2, port: 0 }],
                ..Default::default()
            })),
        }),
    )
    .await
    .unwrap();

    Coordinator::execute(
        &coordinator,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::CheckModel(bin::CheckModel {
                cid: 3,
                ctype: 1,
                gid: 3,
                ..Default::default()
            })),
        }),
    )
    .await
    .unwrap();

    Coordinator::execute(
        &coordinator,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::ErrorModel(bin::ErrorModel {
                eid: 3,
                etype: 1,
                cid: 3,
                ..Default::default()
            })),
        }),
    )
    .await
    .unwrap();

    // Test case 1: gadget 1 readout = 1
    // Expected flow:
    // - Gadget 1: measurement=1, readout=1, residual=0 (no logical_correction effect)
    // - Gadget 2: has remote_conditional_correction that XORs gadget 1's readout (=1) into output observable
    //   So gadget 2's residual (output observable) = 1 XOR 0 = 1
    // - Gadget 3: readout XORs with input observable (from gadget 2 = 1)
    //   So gadget 3's readout = measurement[0] XOR input_observable[0] = 0 XOR 1 = 1
    //
    // Note: BitVector uses MSB-first encoding: bit 0 is at position 7 in the first byte.
    // So to set bit 0 = 1, use 0x80 (0b10000000), not 0x01.
    let (result1, result2, result3) = tokio::join!(
        async {
            Coordinator::decode(
                &coordinator,
                Request::new(deq_runtime::coordinator::Outcomes {
                    gid: 1,
                    outcomes: Some(BitVector {
                        data: vec![0x80], // measurement 0 = 1 (MSB-first: bit 0 at position 7)
                        size: 1,
                    }),
                    ..Default::default()
                }),
            )
            .await
        },
        async {
            Coordinator::decode(
                &coordinator,
                Request::new(deq_runtime::coordinator::Outcomes {
                    gid: 2,
                    outcomes: Some(BitVector {
                        data: vec![0x00], // measurement 0 = 0
                        size: 1,
                    }),
                    ..Default::default()
                }),
            )
            .await
        },
        async {
            Coordinator::decode(
                &coordinator,
                Request::new(deq_runtime::coordinator::Outcomes {
                    gid: 3,
                    outcomes: Some(BitVector {
                        data: vec![0x00], // measurement 0 = 0
                        size: 1,
                    }),
                    ..Default::default()
                }),
            )
            .await
        }
    );

    let readouts1 = result1.unwrap().into_inner().readouts.unwrap();
    let readouts2 = result2.unwrap().into_inner().readouts.unwrap();
    let readouts3 = result3.unwrap().into_inner().readouts.unwrap();

    // Verify decode completes successfully with expected sizes
    assert_eq!(readouts1.size, 1, "Gadget 1 should have 1 readout");
    assert_eq!(readouts2.size, 1, "Gadget 2 should have 1 readout");
    assert_eq!(readouts3.size, 1, "Gadget 3 should have 1 readout");

    // The remote_conditional_correction XORs gadget 1's readout into gadget 2's output observable.
    // This affects gadget 3's readout via readout_propagation (which XORs with input observable).
    //
    // Trace through the computation:
    // - Gadget 1: measurement=1, readout = raw XOR readout_propagation(input) = 1 XOR 0 = 1
    // - Gadget 2: residual = correction_propagation(input) XOR remote_cc(gadget1.readout)
    //             = 0 XOR 1 = 1 (the remote_conditional_correction applies gadget 1's readout)
    // - Gadget 3: readout = raw XOR readout_propagation(input) = 0 XOR gadget2.residual[0] = 0 XOR 1 = 1
    //
    // Note: Readout BitVector uses MSB-first: bit 0 is at position 7 in the first byte (0x80).
    // Verify actual readout values:
    assert_eq!(
        readouts1.data[0] & 0x80,
        0x80,
        "Gadget 1 readout should be 1 (from measurement)"
    );
    assert_eq!(
        readouts2.data[0] & 0x80,
        0,
        "Gadget 2 readout should be 0 (measurement=0, no readout_propagation)"
    );
    assert_eq!(
        readouts3.data[0] & 0x80,
        0x80,
        "Gadget 3 readout should be 1 (0 XOR input_observable from gadget 2's residual)"
    );
}

// ─── persistent_decoder cache-key regression tests ──────────────────────────
//
// These tests exercise the `MonolithicCoordinator::loaded_decoders` cache
// with `persistent_decoder: true`.  The cache is keyed by `DecoderCacheKey`,
// which (after the `fix/window-coordinator-cache-key` fix) must distinguish
// shots that share a `RelativeProgram` but differ in their resolved
// error-model state.  Under the previous key (which keyed only on
// `RelativeProgram`), the second shot below would incorrectly reuse the
// first shot's loaded hypergraph despite using a different probability
// modifier.

fn make_persistent_coordinator(mock: Arc<MockDecoder>) -> MonolithicCoordinator {
    let config = serde_json::json!({
        "persistent_decoder": true,
        "merge_hyperedges": false
    });
    MonolithicCoordinator::new(config, DynDecoder::Mock(mock))
}

#[tokio::test]
async fn a_shot_on_which_the_decoder_gives_up_is_reported_as_uncorrected() {
    for persistent_decoder in [false, true] {
        let mock = make_mock_decoder();
        let coordinator = MonolithicCoordinator::new(
            serde_json::json!({
                "persistent_decoder": persistent_decoder,
                "merge_hyperedges": false,
                "assert_parity_factor": true,
            }),
            DynDecoder::Mock(Arc::clone(&mock)),
        );
        let mut library = make_canonical_library();
        library.gadget_types[0].outputs.clear();
        Coordinator::load_library(&coordinator, Request::new(library)).await.unwrap();
        for gives_up in [true, false, true] {
            let correction = ParityFactor {
                subgraph: if gives_up { vec![] } else { vec![0] },
                gave_up: gives_up,
            };
            mock.set_result(vec![0x80], Ok(correction)).await;
            for create in [
                instruction::Create::Gadget(make_gadget(1, 1, vec![])),
                instruction::Create::CheckModel(make_check_model(1, 1, 1)),
                instruction::Create::ErrorModel(make_error_model(1, 1, 1)),
            ] {
                Coordinator::execute(&coordinator, Request::new(bin::Instruction { create: Some(create) }))
                    .await
                    .unwrap();
            }
            let outcomes = deq_runtime::coordinator::Outcomes {
                gid: 1,
                outcomes: Some(BitVector {
                    size: 1,
                    data: vec![0x80],
                }),
                ..Default::default()
            };
            let readouts = Coordinator::decode(&coordinator, Request::new(outcomes))
                .await
                .unwrap()
                .into_inner();
            assert_eq!(
                (readouts.uncorrected, readouts.correction_count),
                (gives_up, u64::from(!gives_up))
            );
            reset_keeping_library_and_decoder(&coordinator).await;
        }
    }
}

#[tokio::test]
#[should_panic(expected = "the provided parity factor does not match the syndrome")]
async fn test_first_persistent_decode_checks_the_parity_factor() {
    let mock = make_mock_decoder();
    mock.set_response(vec![0], vec![0]).await;
    let coordinator = MonolithicCoordinator::new(
        serde_json::json!({
            "persistent_decoder": true,
            "merge_hyperedges": false,
            "assert_parity_factor": true,
        }),
        DynDecoder::Mock(mock),
    );
    Coordinator::load_library(&coordinator, Request::new(make_default_library()))
        .await
        .unwrap();

    run_canonical_shot(&coordinator, None, None, None).await;
}

/// Build the canonical three-gadget program (initialize → cnot → measure) and
/// attach error models with the supplied probability modifiers, then trigger
/// the decode pipeline by submitting outcomes concurrently for all gadgets.
async fn run_canonical_shot(
    coordinator: &MonolithicCoordinator,
    modifier_for_etype_1: Option<bin::ProbabilityModifier>,
    modifier_for_etype_2: Option<bin::ProbabilityModifier>,
    runtime_modifier_for_etype_1: Option<bin::ProbabilityModifier>,
) {
    for result in run_canonical_shot_results(
        coordinator,
        modifier_for_etype_1,
        modifier_for_etype_2,
        runtime_modifier_for_etype_1,
        [None; 3],
    )
    .await
    {
        result.unwrap();
    }
}

async fn run_canonical_shot_results(
    coordinator: &MonolithicCoordinator,
    modifier_for_etype_1: Option<bin::ProbabilityModifier>,
    modifier_for_etype_2: Option<bin::ProbabilityModifier>,
    runtime_modifier_for_etype_1: Option<bin::ProbabilityModifier>,
    decoder_seeds: [Option<u64>; 3],
) -> [Result<deq_runtime::coordinator::Readouts, tonic::Status>; 3] {
    let wrap_modifier = |pm: Option<bin::ProbabilityModifier>| {
        pm.map(|p| bin::error_model::ErrorModelModifier {
            probability_modifier: Some(p),
            reroute_remote_check_models: vec![],
        })
    };

    Coordinator::execute(
        coordinator,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::Gadget(bin::Gadget {
                gid: 0,
                gtype: 1,
                ..Default::default()
            })),
        }),
    )
    .await
    .unwrap();

    Coordinator::execute(
        coordinator,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::Gadget(bin::Gadget {
                gid: 0,
                gtype: 2,
                connectors: vec![bin::gadget::Connector { gid: 1, port: 0 }],
                ..Default::default()
            })),
        }),
    )
    .await
    .unwrap();

    Coordinator::execute(
        coordinator,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::CheckModel(bin::CheckModel {
                cid: 0,
                ctype: 1,
                gid: 2,
                ..Default::default()
            })),
        }),
    )
    .await
    .unwrap();

    Coordinator::execute(
        coordinator,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::ErrorModel(bin::ErrorModel {
                eid: 0,
                etype: 1,
                cid: 1,
                modifier: wrap_modifier(modifier_for_etype_1),
                ..Default::default()
            })),
        }),
    )
    .await
    .unwrap();

    Coordinator::execute(
        coordinator,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::Gadget(bin::Gadget {
                gid: 0,
                gtype: 3,
                connectors: vec![bin::gadget::Connector { gid: 2, port: 0 }],
                ..Default::default()
            })),
        }),
    )
    .await
    .unwrap();

    Coordinator::execute(
        coordinator,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::CheckModel(bin::CheckModel {
                cid: 0,
                ctype: 2,
                gid: 3,
                ..Default::default()
            })),
        }),
    )
    .await
    .unwrap();

    Coordinator::execute(
        coordinator,
        Request::new(bin::Instruction {
            create: Some(instruction::Create::ErrorModel(bin::ErrorModel {
                eid: 0,
                etype: 2,
                cid: 2,
                modifier: wrap_modifier(modifier_for_etype_2),
                ..Default::default()
            })),
        }),
    )
    .await
    .unwrap();

    // All three decode calls must be submitted concurrently — see the note
    // in `test_decode_triggers_hypergraph_construction`.
    let (r1, r2, r3) = tokio::join!(
        async {
            Coordinator::decode(
                coordinator,
                Request::new(deq_runtime::coordinator::Outcomes {
                    gid: 1,
                    outcomes: Some(BitVector { data: vec![0], size: 2 }),
                    decoder_seed: decoder_seeds[0],
                    ..Default::default()
                }),
            )
            .await
        },
        async {
            Coordinator::decode(
                coordinator,
                Request::new(deq_runtime::coordinator::Outcomes {
                    gid: 2,
                    outcomes: Some(BitVector { data: vec![0], size: 2 }),
                    modifiers: runtime_modifier_for_etype_1.into_iter().collect(),
                    decoder_seed: decoder_seeds[1],
                    ..Default::default()
                }),
            )
            .await
        },
        async {
            Coordinator::decode(
                coordinator,
                Request::new(deq_runtime::coordinator::Outcomes {
                    gid: 3,
                    outcomes: Some(BitVector { data: vec![0], size: 3 }),
                    decoder_seed: decoder_seeds[2],
                    ..Default::default()
                }),
            )
            .await
        }
    );
    [r1, r2, r3].map(|result| result.map(|response| response.into_inner()))
}

#[tokio::test]
async fn decoder_failures_reach_all_monolithic_requests() {
    for (persistent, fail_load, warm_cache) in [
        (false, false, false),
        (true, true, false),
        (true, false, false),
        (true, false, true),
    ] {
        let mock = make_mock_decoder();
        let coordinator = MonolithicCoordinator::new(
            serde_json::json!({"persistent_decoder": persistent, "merge_hyperedges": false}),
            DynDecoder::Mock(mock.clone()),
        );
        Coordinator::load_library(&coordinator, Request::new(make_default_library()))
            .await
            .unwrap();
        if warm_cache {
            run_canonical_shot(&coordinator, None, None, None).await;
            reset_keeping_library_and_decoder(&coordinator).await;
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
        let results = tokio::time::timeout(
            std::time::Duration::from_secs(30),
            run_canonical_shot_results(&coordinator, None, None, None, [None; 3]),
        )
        .await
        .expect("decoder failure must not strand subgraph requests");
        for result in results {
            let error = result.unwrap_err();
            assert_eq!(error.code(), expected.code());
            assert_eq!(error.message(), expected.message());
            assert_eq!(error.details(), expected.details());
        }
        {
            let mut state = mock.state.write().await;
            assert_eq!(state.loaded_hypergraphs.len(), usize::from(persistent && !fail_load));
            state.load_error = None;
            state.decode_error = None;
        }
        reset_keeping_library_and_decoder(&coordinator).await;
        tokio::time::timeout(
            std::time::Duration::from_secs(30),
            run_canonical_shot(&coordinator, None, None, None),
        )
        .await
        .expect("decoding must recover after reset");
    }
}

/// Reset between shots, keeping the library and the persisted decoder cache.
async fn reset_keeping_library_and_decoder(coordinator: &MonolithicCoordinator) {
    Coordinator::reset(
        coordinator,
        Request::new(deq_runtime::coordinator::ResetRequest {
            reset_library: false,
            reset_decoder_service: false,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
}

/// Regression test for `loaded_decoders` cache-key correctness.
///
/// Drives two shots with identical `RelativeProgram` but with the
/// probability modifier on `etype=1` switched from `0.1` to `0.2` in the
/// second shot.  Under the new `DecoderCacheKey` the
/// `ErrorModelFingerprint` for that slot must differ, forcing a second
/// `load_hypergraph` call.  Under the old key (which keyed only on
/// `RelativeProgram`) the second shot would incorrectly reuse the cached
/// hypergraph built with the `0.1` probability.
#[tokio::test]
async fn test_persistent_decoder_distinguishes_probability_modifier_across_shots() {
    let mock = make_mock_decoder();
    let coordinator = make_persistent_coordinator(mock.clone());

    Coordinator::load_library(&coordinator, Request::new(make_default_library()))
        .await
        .unwrap();

    // Shot 1: probability modifier p = 0.1 on etype=1.
    run_canonical_shot(
        &coordinator,
        Some(bin::ProbabilityModifier {
            probabilities: vec![0.1],
            ..Default::default()
        }),
        None,
        None,
    )
    .await;

    reset_keeping_library_and_decoder(&coordinator).await;

    // Shot 2: same program shape, but probability modifier p = 0.2 on
    // etype=1.  Different `DecoderCacheKey` → new `load_hypergraph` call.
    run_canonical_shot(
        &coordinator,
        Some(bin::ProbabilityModifier {
            probabilities: vec![0.2],
            ..Default::default()
        }),
        None,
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
    let loaded_decoders = coordinator.loaded_decoders.read().await;
    assert_eq!(
        loaded_decoders.len(),
        2,
        "Expected 2 distinct DecoderCacheKey entries (one per modifier), got {}",
        loaded_decoders.len(),
    );
}

/// Positive control: two shots with *identical* error-model modifier must
/// reuse the cached hypergraph (cache hit on the second shot), so exactly
/// one `load_hypergraph` call is observed and a `decode_loaded` call is
/// served from the cache.  This guards the other direction — the new key
/// must not be over-strict.
#[tokio::test]
async fn test_persistent_decoder_reuses_cache_when_modifier_unchanged() {
    let mock = make_mock_decoder();
    let coordinator = make_persistent_coordinator(mock.clone());

    Coordinator::load_library(&coordinator, Request::new(make_default_library()))
        .await
        .unwrap();

    let modifier = bin::ProbabilityModifier {
        probabilities: vec![0.1],
        ..Default::default()
    };

    run_canonical_shot(&coordinator, Some(modifier.clone()), None, None).await;
    reset_keeping_library_and_decoder(&coordinator).await;
    run_canonical_shot(&coordinator, Some(modifier), None, None).await;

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
    let loaded_decoders = coordinator.loaded_decoders.read().await;
    assert_eq!(loaded_decoders.len(), 1, "Expected a single cache entry");
}

#[tokio::test]
async fn test_library_reset_invalidates_coordinator_decoder_cache() {
    let mock = make_mock_decoder();
    let coordinator = make_persistent_coordinator(mock.clone());
    Coordinator::load_library(&coordinator, Request::new(make_default_library()))
        .await
        .unwrap();
    run_canonical_shot(&coordinator, None, None, None).await;
    assert_eq!(coordinator.loaded_decoders.read().await.len(), 1);

    Coordinator::reset(
        &coordinator,
        Request::new(deq_runtime::coordinator::ResetRequest {
            reset_library: true,
            reset_decoder_service: false,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    assert!(coordinator.loaded_decoders.read().await.is_empty());
    assert_eq!(
        mock.state.read().await.loaded_hypergraphs.len(),
        1,
        "reset_decoder_service=false must leave the remote decoder service intact"
    );
}

#[tokio::test]
async fn test_outcomes_modifier_is_sent_as_loaded_reweight() {
    let mock = make_mock_decoder();
    let coordinator = make_persistent_coordinator(mock.clone());
    Coordinator::load_library(&coordinator, Request::new(make_default_library()))
        .await
        .unwrap();

    run_canonical_shot(
        &coordinator,
        None,
        None,
        Some(bin::ProbabilityModifier {
            probabilities: vec![0.27],
            ..Default::default()
        }),
    )
    .await;

    let state = mock.state.read().await;
    assert_eq!(state.loaded_hypergraphs.len(), 1);
    assert_eq!(state.decode_loaded_calls.len(), 1);
    assert_eq!(state.decode_loaded_calls[0].reweights.len(), 1);
    assert!((state.decode_loaded_calls[0].reweights[0].probability - 0.27).abs() < 1e-12);
    let loaded_probability = state.loaded_hypergraphs[&1].hyperedges[0].probability;
    assert!(
        (loaded_probability - 0.27).abs() > 1e-12,
        "runtime update must not mutate the loaded graph"
    );
}
