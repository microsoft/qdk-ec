//! Integration tests for JitController with MockCoordinator
//!
//! Tests verify that JIT controller correctly compiles instructions and sends
//! appropriate types/instances to the coordinator, with and without caching.
//! Also tests timing (error models blocked until outputs connected) and
//! correctness (comparing against static_jit_compile output).

mod common;

use deq_runtime::bin::{self, check_model_type, error_model_type, gadget_type};
use deq_runtime::controller::jit_controller::JitController;
use deq_runtime::coordinator::{CoordinatorClient, MockCoordinator, ResetRequest};
use deq_runtime::jit::{self, jit_gadget_type};
use std::sync::Arc;
use tokio::time::{Duration, timeout};

#[tokio::test]
async fn compact_static_export_preserves_remote_bindings_across_reused_types() {
    for count in [4, 70, 600] {
        let mut library = basic_jit_library();
        library.program = (1..=count)
            .map(|gid| jit::JitInstruction {
                gadget: Some(bin::Gadget {
                    gid,
                    gtype: if gid % 2 == 1 { 1 } else { 2 },
                    connectors: if gid % 2 == 1 {
                        vec![]
                    } else {
                        vec![bin::gadget::Connector { gid: gid - 1, port: 0 }]
                    },
                    ..Default::default()
                }),
                ..Default::default()
            })
            .collect();
        if count == 600 {
            library
                .program
                .sort_by_key(|instruction| instruction.gadget.as_ref().unwrap().gtype);
        }
        let expected = jit::static_jit_compile(library.clone()).await;
        let compact = timeout(Duration::from_secs(10), jit::static_jit_compile_compact(library))
            .await
            .expect("compact export must make progress with unresolved earlier outputs");
        assert_eq!(compact.check_model_types.len(), 2);
        assert_eq!(compact.error_model_types.len(), 2);
        let mock = MockCoordinator::new();
        let client = CoordinatorClient::Local(deq_runtime::coordinator::DynCoordinator::Mock(Arc::clone(&mock)));
        client.load_library(compact.clone()).await.unwrap();
        for instruction in compact.program {
            client.execute(instruction).await.unwrap();
        }
        assert_effective_types_equivalent(&mock, &expected).await;
    }
}

/// Create a basic JIT library for testing with prepare_z and measure_z gadgets.
fn basic_jit_library() -> jit::JitLibrary {
    jit::JitLibrary {
        description: String::new(),
        port_types: vec![jit::JitPortType {
            base: Some(bin::PortType {
                ptype: 1,
                observables: vec![bin::port_type::Observable::default(); 2],
                ..Default::default()
            }),
            stabilizers: vec![jit::jit_port_type::Stabilizer::default(); 2],
            k: 1,
            ..Default::default()
        }],
        gadget_types: vec![
            // Gadget type 1: prepare_z (no inputs, one output)
            jit::JitGadgetType {
                base: Some(bin::GadgetType {
                    gtype: 1,
                    name: "prepare_z".to_string(),
                    measurements: vec![gadget_type::Measurement::default(); 2],
                    outputs: vec![gadget_type::Port {
                        ptype: 1,
                        ..Default::default()
                    }],
                    correction_propagation: Some(deq_runtime::util::BitMatrix {
                        rows: 2,
                        cols: 1,
                        i: vec![],
                        j: vec![],
                    }),
                    readout_propagation: Some(deq_runtime::util::BitMatrix {
                        rows: 0,
                        cols: 1,
                        i: vec![],
                        j: vec![],
                    }),
                    physical_correction: Some(deq_runtime::util::BitMatrix {
                        rows: 2,
                        cols: 2,
                        i: vec![],
                        j: vec![],
                    }),
                    ..Default::default()
                }),
                finished_checks: vec![
                    jit_gadget_type::Check {
                        base: Some(check_model_type::Check {
                            tag: "check_a".to_string(),
                            ..Default::default()
                        }),
                        measurements: vec![jit_gadget_type::PresentMeasurement {
                            measurement_index: 0,
                            ..Default::default()
                        }],
                    },
                    jit_gadget_type::Check {
                        base: Some(check_model_type::Check {
                            tag: "check_b".to_string(),
                            ..Default::default()
                        }),
                        measurements: vec![jit_gadget_type::PresentMeasurement {
                            measurement_index: 1,
                            ..Default::default()
                        }],
                    },
                ],
                unfinished_checks: vec![
                    jit_gadget_type::Check {
                        base: Some(check_model_type::Check::default()),
                        measurements: vec![jit_gadget_type::PresentMeasurement {
                            measurement_index: 0,
                            ..Default::default()
                        }],
                    },
                    jit_gadget_type::Check {
                        base: Some(check_model_type::Check::default()),
                        measurements: vec![jit_gadget_type::PresentMeasurement {
                            measurement_index: 1,
                            ..Default::default()
                        }],
                    },
                ],
                errors: vec![jit_gadget_type::Error {
                    base: Some(error_model_type::Error {
                        residual: vec![1],
                        readout_flips: vec![],
                        probability: 0.01,
                        ..Default::default()
                    }),
                    finished_checks: vec![1],
                    unfinished_checks: vec![1],
                }],
            },
            // Gadget type 2: measure_z (one input, no outputs)
            jit::JitGadgetType {
                base: Some(bin::GadgetType {
                    gtype: 2,
                    name: "measure_z".to_string(),
                    measurements: vec![gadget_type::Measurement::default(); 3],
                    inputs: vec![gadget_type::Port {
                        ptype: 1,
                        ..Default::default()
                    }],
                    correction_propagation: Some(deq_runtime::util::BitMatrix {
                        rows: 0,
                        cols: 3,
                        i: vec![],
                        j: vec![],
                    }),
                    readout_propagation: Some(deq_runtime::util::BitMatrix {
                        rows: 1,
                        cols: 3,
                        i: vec![0],
                        j: vec![0],
                    }),
                    logical_correction: Some(deq_runtime::util::BitMatrix {
                        rows: 0,
                        cols: 1,
                        i: vec![],
                        j: vec![],
                    }),
                    readouts: vec![gadget_type::Readout {
                        measurement_indices: vec![0, 1, 2],
                        ..Default::default()
                    }],
                    physical_correction: Some(deq_runtime::util::BitMatrix {
                        rows: 0,
                        cols: 3,
                        i: vec![],
                        j: vec![],
                    }),
                    ..Default::default()
                }),
                finished_checks: vec![
                    jit_gadget_type::Check {
                        base: Some(check_model_type::Check::default()),
                        measurements: vec![
                            jit_gadget_type::PresentMeasurement {
                                input_port: Some(0),
                                measurement_index: 0,
                            },
                            jit_gadget_type::PresentMeasurement {
                                measurement_index: 0,
                                ..Default::default()
                            },
                            jit_gadget_type::PresentMeasurement {
                                measurement_index: 1,
                                ..Default::default()
                            },
                        ],
                    },
                    jit_gadget_type::Check {
                        base: Some(check_model_type::Check::default()),
                        measurements: vec![
                            jit_gadget_type::PresentMeasurement {
                                input_port: Some(0),
                                measurement_index: 1,
                            },
                            jit_gadget_type::PresentMeasurement {
                                measurement_index: 1,
                                ..Default::default()
                            },
                            jit_gadget_type::PresentMeasurement {
                                measurement_index: 2,
                                ..Default::default()
                            },
                        ],
                    },
                ],
                ..Default::default()
            },
        ],
        program: vec![],
        metadata: None,
    }
}

/// Create a JIT instruction for instantiating a gadget.
fn make_jit_instruction(gtype: u64, gid: u64, connectors: Vec<bin::gadget::Connector>) -> jit::JitInstruction {
    jit::JitInstruction {
        gadget: Some(bin::Gadget {
            gtype,
            gid,
            connectors,
            ..Default::default()
        }),
        ..Default::default()
    }
}

/// Helper to set up JitController with MockCoordinator.
async fn setup_controller(library: jit::JitLibrary) -> (Arc<JitController>, Arc<MockCoordinator>) {
    let mock = MockCoordinator::new();
    let client = CoordinatorClient::from_mock(mock.clone());
    let controller = JitController::new_from_library(library);
    controller.start(client).await;
    (controller, mock)
}

async fn wait_for_error_models(mock: &MockCoordinator, count: usize) {
    timeout(Duration::from_secs(30), mock.wait_for_error_models(count))
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for {count} error models"));
}

#[tokio::test]
async fn full_reset_allows_reloading_jit_type_ids() {
    let (controller, mock) = setup_controller(jit::JitLibrary::default()).await;
    let mut library = basic_jit_library();
    controller.load_library(library.clone()).await.unwrap();

    for reset_decoder_service in [true, false] {
        controller
            .reset(ResetRequest {
                reset_library: true,
                reset_decoder_service,
                ..Default::default()
            })
            .await
            .unwrap();
        assert!(controller.compiler.jit_port_types.read().await.is_empty());
        assert!(controller.compiler.jit_gadget_types.read().await.is_empty());
        controller.load_library(library.clone()).await.unwrap();

        assert_eq!(
            controller.compiler.jit_port_types.read().await[&1].as_ref(),
            &library.port_types[0]
        );
        assert_eq!(
            controller.compiler.jit_gadget_types.read().await[&1].as_ref(),
            &library.gadget_types[0]
        );
        let mut forwarded = mock.state.read().await.gadget_types[&1].clone();
        assert!(forwarded.digest.take().is_some());
        assert_eq!(&forwarded, library.gadget_types[0].base.as_ref().unwrap());

        library.port_types[0].base.as_mut().unwrap().name = "replacement".to_string();
        library.gadget_types[0].errors[0].base.as_mut().unwrap().probability = 0.3;
    }
}

#[tokio::test]
async fn test_basic_compilation() {
    let library = basic_jit_library();
    let (controller, mock) = setup_controller(library).await;

    let instruction = make_jit_instruction(1, 1, vec![]);
    controller.execute(instruction).await;

    let state = mock.state.read().await;

    // All gadget types are loaded upfront in start()
    assert_eq!(state.gadget_types.len(), 2, "all gadget types should be loaded upfront");
    assert!(state.gadget_types.contains_key(&1));
    assert!(state.gadget_types.contains_key(&2));

    assert_eq!(state.gadgets.len(), 1, "should have 1 gadget instance");
    assert!(state.gadgets.contains_key(&1));

    assert_eq!(state.check_model_types.len(), 1, "should have 1 check model type");

    assert_eq!(state.check_models.len(), 1, "should have 1 check model instance");
    assert!(state.check_models.contains_key(&1));

    assert_eq!(state.error_model_types.len(), 2);
    assert!(state.error_models.is_empty());
    let terminal = state.check_models[&1].terminal_error_model.as_ref().unwrap();
    let terminal_type = &state.error_model_types[&terminal.etype];
    assert_eq!(terminal_type.errors.len(), 1);
    assert_eq!(terminal_type.errors[0].probability, 0.01);
    assert_eq!(
        terminal_type.remote_check_models[0].absolute_cid,
        Some(deq_runtime::misc::index::FUTURE_CHECK_CID)
    );
    let terminal_etype = terminal.etype;
    drop(state);
    controller.execute(make_jit_instruction(1, 2, vec![])).await;
    let state = mock.state.read().await;
    assert_eq!(state.error_model_types.len(), 2);
    assert_eq!(
        state.check_models[&2].terminal_error_model.as_ref().unwrap().etype,
        terminal_etype
    );
}

#[tokio::test]
async fn native_window_decodes_open_jit_frontier_without_future_gadget() {
    use deq_runtime::coordinator::{DynCoordinator, Outcomes, window_coordinator::WindowCoordinator};
    use deq_runtime::decoder::{DynDecoder, MockDecoder};
    let window = WindowCoordinator::new(
        serde_json::json!({"buffer_radius": 0, "lookahead_radius": 0}),
        DynDecoder::Mock(Arc::new(MockDecoder::new())),
    )
    .into_shared();
    let mut library = basic_jit_library();
    library.gadget_types[0].base.as_mut().unwrap().logical_correction = Some(deq_runtime::util::BitMatrix {
        rows: 2,
        cols: 0,
        ..Default::default()
    });
    let controller = JitController::new_from_library(library);
    controller
        .start(CoordinatorClient::Local(DynCoordinator::Window(window.clone())))
        .await;
    for _shot in 0..2 {
        controller.execute(make_jit_instruction(1, 1, vec![])).await;
        let outcomes = Outcomes {
            gid: 1,
            outcomes: Some(deq_runtime::util::BitVector { size: 2, data: vec![0] }),
            ..Default::default()
        };
        let readouts = timeout(Duration::from_secs(5), controller.decode_single(outcomes.clone()))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(readouts.readouts.unwrap().size, 0);
        assert!(window.error_models.read().await.is_empty());
        assert_eq!(
            controller.decode_single(outcomes).await.unwrap_err().code(),
            tonic::Code::InvalidArgument
        );
        assert_eq!(
            controller
                .decode_single(Outcomes {
                    gid: 99,
                    ..Default::default()
                })
                .await
                .unwrap_err()
                .code(),
            tonic::Code::InvalidArgument
        );
        controller.reset(ResetRequest::default()).await.unwrap();
    }
}

#[tokio::test]
async fn native_monolithic_decode_wait_is_cancellable() {
    use deq_runtime::coordinator::{DynCoordinator, Outcomes, monolithic_coordinator::MonolithicCoordinator};
    use deq_runtime::decoder::{DynDecoder, MockDecoder};
    let coordinator =
        MonolithicCoordinator::new(serde_json::json!({}), DynDecoder::Mock(Arc::new(MockDecoder::new()))).into_shared();
    let mut library = basic_jit_library();
    library.gadget_types[0].base.as_mut().unwrap().logical_correction = Some(deq_runtime::util::BitMatrix {
        rows: 2,
        cols: 0,
        ..Default::default()
    });
    let controller = JitController::new_from_library(library);
    controller
        .start(CoordinatorClient::Local(DynCoordinator::Monolithic(coordinator)))
        .await;
    controller.execute(make_jit_instruction(1, 1, vec![])).await;
    let decode = controller.decode_single(Outcomes {
        gid: 1,
        outcomes: Some(deq_runtime::util::BitVector { size: 2, data: vec![0] }),
        ..Default::default()
    });
    tokio::pin!(decode);
    assert!(futures_util::poll!(&mut decode).is_pending());
    controller.cancel_pending().await;
    let error = timeout(Duration::from_secs(5), decode).await.unwrap().unwrap_err();
    assert_eq!(error.code(), tonic::Code::Cancelled);
    timeout(Duration::from_secs(5), controller.reset(ResetRequest::default()))
        .await
        .unwrap()
        .unwrap();
}

#[tokio::test]
async fn test_reuses_check_type_id() {
    let library = basic_jit_library();
    let (controller, mock) = setup_controller(library).await;

    let instruction1 = make_jit_instruction(1, 1, vec![]);
    controller.execute(instruction1).await;

    let instruction2 = make_jit_instruction(1, 2, vec![]);
    controller.execute(instruction2).await;

    let state = mock.state.read().await;

    assert_eq!(state.gadgets.len(), 2, "should have 2 gadget instances");

    assert_eq!(state.check_model_types.len(), 1, "should reuse the same check model type");

    assert_eq!(state.check_models.len(), 2, "should have 2 check model instances");

    let ctype_1 = state.check_models.get(&1).unwrap().ctype;
    let ctype_2 = state.check_models.get(&2).unwrap().ctype;
    assert_eq!(ctype_1, ctype_2, "both check models should use the same ctype");
}

#[tokio::test]
async fn test_modifier_patches_remote_gadgets() {
    let library = basic_jit_library();
    let (controller, mock) = setup_controller(library).await;

    let prepare_instruction = make_jit_instruction(1, 1, vec![]);
    controller.execute(prepare_instruction).await;

    let measure_instruction = make_jit_instruction(2, 2, vec![bin::gadget::Connector { gid: 1, port: 0 }]);
    controller.execute(measure_instruction).await;

    let state = mock.state.read().await;

    assert_eq!(state.gadgets.len(), 2);
    assert_eq!(state.check_models.len(), 2);

    let measure_check_model = state.check_models.get(&2).expect("measure_z check model should exist");

    let modifier = measure_check_model.modifier.as_ref();
    assert!(
        modifier.is_some(),
        "measure_z check model should have a modifier for remote gadget rerouting"
    );

    let reroutes = &modifier.unwrap().reroute_remote_gadgets;
    assert!(!reroutes.is_empty(), "modifier should contain remote gadget reroutes");

    let first_reroute = &reroutes[0];
    assert!(first_reroute.value.is_some());
    let remote_gadget = first_reroute.value.as_ref().unwrap();
    assert_eq!(
        remote_gadget.absolute_gid,
        Some(1),
        "remote gadget should be rerouted to prepare_z (gid=1)"
    );
}

#[tokio::test]
async fn test_error_model_timing_after_output_connection() {
    let library = basic_jit_library();
    let (controller, mock) = setup_controller(library).await;

    let prepare_instruction = make_jit_instruction(1, 1, vec![]);
    controller.execute(prepare_instruction).await;

    {
        let state = mock.state.read().await;
        let error_model_count_before = state.error_models.len();
        assert_eq!(
            error_model_count_before, 0,
            "error model should not be created before output is connected"
        );
    }

    let measure_instruction = make_jit_instruction(2, 2, vec![bin::gadget::Connector { gid: 1, port: 0 }]);
    controller.execute(measure_instruction).await;

    wait_for_error_models(&mock, 2).await;

    let state = mock.state.read().await;
    assert!(state.error_models.len() == 2, "both error models should be created");
}

#[tokio::test]
async fn test_effective_types_expand_modifiers() {
    let library = basic_jit_library();
    let (controller, mock) = setup_controller(library).await;

    let prepare_instruction = make_jit_instruction(1, 1, vec![]);
    controller.execute(prepare_instruction).await;

    let measure_instruction = make_jit_instruction(2, 2, vec![bin::gadget::Connector { gid: 1, port: 0 }]);
    controller.execute(measure_instruction).await;

    wait_for_error_models(&mock, 2).await;

    let effective = mock.get_effective_types().await;

    assert_eq!(
        effective.check_model_types.len(),
        2,
        "should have effective types for both check models"
    );

    let measure_effective_cmt = effective.check_model_types.get(&2).expect("measure_z effective type");

    assert!(
        !measure_effective_cmt.remote_gadgets.is_empty(),
        "effective type should have resolved remote gadgets"
    );
    assert_eq!(
        measure_effective_cmt.remote_gadgets[0], 1,
        "remote gadget should resolve to gid=1 (prepare_z)"
    );
}

#[tokio::test]
async fn test_multiple_gadget_types_loaded() {
    let library = basic_jit_library();
    let (controller, mock) = setup_controller(library).await;

    let prepare_instruction = make_jit_instruction(1, 1, vec![]);
    controller.execute(prepare_instruction).await;

    let measure_instruction = make_jit_instruction(2, 2, vec![bin::gadget::Connector { gid: 1, port: 0 }]);
    controller.execute(measure_instruction).await;

    let state = mock.state.read().await;

    assert_eq!(state.gadget_types.len(), 2, "both gadget types should be loaded");
    assert!(state.gadget_types.contains_key(&1));
    assert!(state.gadget_types.contains_key(&2));
}

#[tokio::test]
async fn test_gadget_type_loaded_only_once() {
    let library = basic_jit_library();
    let (controller, mock) = setup_controller(library).await;

    let instr1 = make_jit_instruction(1, 1, vec![]);
    controller.execute(instr1).await;

    let instr2 = make_jit_instruction(1, 2, vec![]);
    controller.execute(instr2).await;

    let instr3 = make_jit_instruction(1, 3, vec![]);
    controller.execute(instr3).await;

    let state = mock.state.read().await;

    // All gadget types are loaded upfront in start(), so we expect 2 types
    // (all types from the library) regardless of how many instances are created
    assert_eq!(
        state.gadget_types.len(),
        2,
        "all gadget types should be loaded upfront from library"
    );
    assert_eq!(state.gadgets.len(), 3, "all 3 gadget instances should exist");
}

// ============================================================================
// Timing tests: verify error models are sent at correct timing
// ============================================================================

/// Test that error models are blocked until all output ports are connected.
/// This mirrors the timing test in jit_compiler_tests.rs but tests the full
/// JIT controller → MockCoordinator pipeline.
#[tokio::test]
async fn test_error_model_timing_blocked_until_output_connected() {
    let library = basic_jit_library();
    let (controller, mock) = setup_controller(library).await;

    // Execute prepare_z (gid 1) - has output port that needs connection
    controller.execute(make_jit_instruction(1, 1, vec![])).await;

    {
        let state = mock.state.read().await;
        assert_eq!(state.gadgets.len(), 1, "gadget should be created");
        assert_eq!(state.check_models.len(), 1, "check model should be created");
        assert_eq!(
            state.error_models.len(),
            0,
            "error model should NOT be created while output is unconnected"
        );
    }

    // Execute measure_z (gid 2) connected to prepare_z output
    controller
        .execute(make_jit_instruction(2, 2, vec![bin::gadget::Connector { gid: 1, port: 0 }]))
        .await;

    wait_for_error_models(&mock, 2).await;

    let state = mock.state.read().await;
    assert_eq!(state.error_models.len(), 2, "prepare and measure error models should exist");
}

/// Test timing with multiple gadgets in a chain: prepare → idle → measure.
/// When idle (which has syndrome extraction) is connected to prepare_z, the
/// prepare_z error model can resolve. The idle error model stays blocked until
/// its output is connected to measure.
#[tokio::test]
async fn test_error_model_timing_chain() {
    let library = extended_jit_library_with_idle();
    let (controller, mock) = setup_controller(library).await;

    // Execute prepare_z (gid 1)
    controller.execute(make_jit_instruction(1, 1, vec![])).await;

    {
        let state = mock.state.read().await;
        assert_eq!(state.gadgets.len(), 1);
        assert_eq!(
            state.error_models.len(),
            0,
            "prepare error model should be blocked (no output connection)"
        );
    }

    // Execute idle (gid 2) connected to prepare_z
    // Since idle has syndrome extraction (finished_checks), prepare_z error model can resolve
    controller
        .execute(make_jit_instruction(3, 2, vec![bin::gadget::Connector { gid: 1, port: 0 }]))
        .await;

    wait_for_error_models(&mock, 1).await;

    {
        let state = mock.state.read().await;
        assert_eq!(state.gadgets.len(), 2);
        // Only prepare_z error model should be created; idle is still blocked
        assert_eq!(
            state.error_models.len(),
            1,
            "only prepare error model should be created; idle is blocked"
        );
    }

    // Execute measure_z (gid 3) connected to idle output
    controller
        .execute(make_jit_instruction(2, 3, vec![bin::gadget::Connector { gid: 2, port: 0 }]))
        .await;

    wait_for_error_models(&mock, 3).await;
}

/// Test that measurement gadgets (no output ports) have error models created immediately.
#[tokio::test]
async fn test_error_model_immediate_for_no_output_gadget() {
    let library = basic_jit_library();
    let (controller, mock) = setup_controller(library).await;

    // Execute prepare_z first
    controller.execute(make_jit_instruction(1, 1, vec![])).await;

    // Execute measure_z connected to prepare_z
    controller
        .execute(make_jit_instruction(2, 2, vec![bin::gadget::Connector { gid: 1, port: 0 }]))
        .await;

    wait_for_error_models(&mock, 2).await;
}

// ============================================================================
// Correctness tests: verify JIT controller output matches static_jit_compile
// ============================================================================

use common::effective_type_comparison::assert_effective_types_equivalent;
use deq_runtime::jit::static_jit_compile;

/// Test that JIT controller produces equivalent output to static_jit_compile
/// for a simple prepare → measure circuit.
#[tokio::test]
async fn test_correctness_simple_prepare_measure() {
    let mut library = basic_jit_library();

    // Set up program for static compilation
    library.program = vec![
        jit::JitInstruction {
            gadget: Some(bin::Gadget {
                gtype: 1,
                ..Default::default()
            }),
            ..Default::default()
        },
        jit::JitInstruction {
            gadget: Some(bin::Gadget {
                gtype: 2,
                connectors: vec![bin::gadget::Connector { gid: 1, port: 0 }],
                ..Default::default()
            }),
            ..Default::default()
        },
    ];

    // Get expected output from static compilation
    let expected = static_jit_compile(library.clone()).await;

    // Clear program and run through JIT controller
    library.program.clear();
    let (controller, mock) = setup_controller(library).await;

    controller.execute(make_jit_instruction(1, 1, vec![])).await;
    controller
        .execute(make_jit_instruction(2, 2, vec![bin::gadget::Connector { gid: 1, port: 0 }]))
        .await;

    wait_for_error_models(&mock, 2).await;

    // Compare effective types against expected
    assert_effective_types_equivalent(&mock, &expected).await;
}

/// Reusing types across repeated circuit segments must preserve compilation results.
#[tokio::test]
async fn test_correctness_with_reused_types() {
    let mut library = basic_jit_library();

    // Two prepare → measure pairs
    library.program = vec![
        jit::JitInstruction {
            gadget: Some(bin::Gadget {
                gtype: 1,
                ..Default::default()
            }),
            ..Default::default()
        },
        jit::JitInstruction {
            gadget: Some(bin::Gadget {
                gtype: 2,
                connectors: vec![bin::gadget::Connector { gid: 1, port: 0 }],
                ..Default::default()
            }),
            ..Default::default()
        },
        jit::JitInstruction {
            gadget: Some(bin::Gadget {
                gtype: 1,
                ..Default::default()
            }),
            ..Default::default()
        },
        jit::JitInstruction {
            gadget: Some(bin::Gadget {
                gtype: 2,
                connectors: vec![bin::gadget::Connector { gid: 3, port: 0 }],
                ..Default::default()
            }),
            ..Default::default()
        },
    ];

    let expected = static_jit_compile(library.clone()).await;

    library.program.clear();
    let (controller, mock) = setup_controller(library).await;

    controller.execute(make_jit_instruction(1, 1, vec![])).await;
    controller
        .execute(make_jit_instruction(2, 2, vec![bin::gadget::Connector { gid: 1, port: 0 }]))
        .await;
    controller.execute(make_jit_instruction(1, 3, vec![])).await;
    controller
        .execute(make_jit_instruction(2, 4, vec![bin::gadget::Connector { gid: 3, port: 0 }]))
        .await;

    wait_for_error_models(&mock, 4).await;

    assert_effective_types_equivalent(&mock, &expected).await;
}

/// Test correctness for prepare → idle → measure chain.
#[tokio::test]
async fn test_correctness_with_idle_chain() {
    let mut library = extended_jit_library_with_idle();

    library.program = vec![
        jit::JitInstruction {
            gadget: Some(bin::Gadget {
                gtype: 1,
                ..Default::default()
            }),
            ..Default::default()
        },
        jit::JitInstruction {
            gadget: Some(bin::Gadget {
                gtype: 3,
                connectors: vec![bin::gadget::Connector { gid: 1, port: 0 }],
                ..Default::default()
            }),
            ..Default::default()
        },
        jit::JitInstruction {
            gadget: Some(bin::Gadget {
                gtype: 2,
                connectors: vec![bin::gadget::Connector { gid: 2, port: 0 }],
                ..Default::default()
            }),
            ..Default::default()
        },
    ];

    let expected = static_jit_compile(library.clone()).await;

    library.program.clear();
    let (controller, mock) = setup_controller(library).await;

    controller.execute(make_jit_instruction(1, 1, vec![])).await;
    controller
        .execute(make_jit_instruction(3, 2, vec![bin::gadget::Connector { gid: 1, port: 0 }]))
        .await;
    controller
        .execute(make_jit_instruction(2, 3, vec![bin::gadget::Connector { gid: 2, port: 0 }]))
        .await;

    wait_for_error_models(&mock, 3).await;

    assert_effective_types_equivalent(&mock, &expected).await;
}

// ============================================================================
// Helper: Extended JIT library with idle gadget
// ============================================================================

/// Create a JIT library with prepare_z, measure_z, and idle gadgets.
fn extended_jit_library_with_idle() -> jit::JitLibrary {
    let mut library = basic_jit_library();

    // Add idle gadget type (gtype 3): one input, one output, has syndrome extraction
    library.gadget_types.push(jit::JitGadgetType {
        base: Some(bin::GadgetType {
            gtype: 3,
            name: "idle".to_string(),
            measurements: vec![gadget_type::Measurement::default(); 2],
            inputs: vec![gadget_type::Port {
                ptype: 1,
                ..Default::default()
            }],
            outputs: vec![gadget_type::Port {
                ptype: 1,
                ..Default::default()
            }],
            correction_propagation: Some(deq_runtime::util::BitMatrix {
                rows: 2,
                cols: 2,
                i: vec![0, 1],
                j: vec![0, 1],
            }),
            readout_propagation: Some(deq_runtime::util::BitMatrix {
                rows: 0,
                cols: 2,
                i: vec![],
                j: vec![],
            }),
            logical_correction: Some(deq_runtime::util::BitMatrix {
                rows: 2,
                cols: 0,
                i: vec![],
                j: vec![],
            }),
            physical_correction: Some(deq_runtime::util::BitMatrix {
                rows: 2,
                cols: 2,
                i: vec![],
                j: vec![],
            }),
            ..Default::default()
        }),
        finished_checks: vec![
            jit_gadget_type::Check {
                base: Some(check_model_type::Check::default()),
                measurements: vec![
                    jit_gadget_type::PresentMeasurement {
                        input_port: Some(0),
                        measurement_index: 0,
                    },
                    jit_gadget_type::PresentMeasurement {
                        measurement_index: 0,
                        ..Default::default()
                    },
                ],
            },
            jit_gadget_type::Check {
                base: Some(check_model_type::Check::default()),
                measurements: vec![
                    jit_gadget_type::PresentMeasurement {
                        input_port: Some(0),
                        measurement_index: 1,
                    },
                    jit_gadget_type::PresentMeasurement {
                        measurement_index: 1,
                        ..Default::default()
                    },
                ],
            },
        ],
        unfinished_checks: vec![
            jit_gadget_type::Check {
                base: Some(check_model_type::Check::default()),
                measurements: vec![jit_gadget_type::PresentMeasurement {
                    measurement_index: 0,
                    ..Default::default()
                }],
            },
            jit_gadget_type::Check {
                base: Some(check_model_type::Check::default()),
                measurements: vec![jit_gadget_type::PresentMeasurement {
                    measurement_index: 1,
                    ..Default::default()
                }],
            },
        ],
        errors: vec![jit_gadget_type::Error {
            base: Some(error_model_type::Error {
                tag: "idle error".to_string(),
                residual: vec![0],
                probability: 0.001,
                ..Default::default()
            }),
            finished_checks: vec![0],
            unfinished_checks: vec![0],
        }],
    });

    library
}
