use deq_runtime::bin::{self, instruction::Create};
use deq_runtime::jit::{self, jit_compiler::JitCompiler, static_jit_compile};
use std::collections::HashSet;
use std::sync::{Arc, Weak};
use std::time::Duration;
use tokio_util::sync::CancellationToken;

#[tokio::test]
async fn test_empty_jit_compile() {
    let jit_library = jit::JitLibrary::default();
    let library = static_jit_compile(jit_library).await;
    assert_eq!(library, bin::Library::default());
}

#[tokio::test]
async fn compact_static_export_deduplicates_types_and_preserves_instance_metadata() {
    for count in [4u64, 70, 600] {
        let library = jit::JitLibrary {
            gadget_types: vec![jit::JitGadgetType {
                base: Some(bin::GadgetType {
                    gtype: 1,
                    ..Default::default()
                }),
                ..Default::default()
            }],
            program: (1..=count)
                .map(|gid| jit::JitInstruction {
                    gadget: Some(bin::Gadget {
                        gid,
                        gtype: 1,
                        metadata: Some(prost_types::Struct {
                            fields: [(
                                "custom.instance".to_owned(),
                                prost_types::Value {
                                    kind: Some(prost_types::value::Kind::StringValue(gid.to_string())),
                                },
                            )]
                            .into(),
                        }),
                        ..Default::default()
                    }),
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        };
        let compact = tokio::time::timeout(Duration::from_secs(10), jit::static_jit_compile_compact(library.clone()))
            .await
            .unwrap_or_else(|error| panic!("compact export stalled with {count} instructions: {error}"));
        let ordinary = tokio::time::timeout(Duration::from_secs(10), static_jit_compile(library.clone()))
            .await
            .unwrap_or_else(|error| panic!("ordinary export stalled with {count} instructions: {error}"));
        assert_eq!(compact.check_model_types.len(), 1);
        assert_eq!(compact.error_model_types.len(), 1);
        assert_eq!(ordinary.error_model_types.len(), usize::try_from(count).unwrap());
        for output in [compact, ordinary] {
            let gadgets: Vec<_> = output
                .program
                .iter()
                .filter_map(|instruction| match instruction.create.as_ref() {
                    Some(Create::Gadget(gadget)) => Some(gadget),
                    _ => None,
                })
                .collect();
            assert_eq!(
                gadgets,
                library
                    .program
                    .iter()
                    .map(|instruction| instruction.gadget.as_ref().unwrap())
                    .collect::<Vec<_>>()
            );
        }
    }
}

fn chain_instruction(gid: u64, gtype: u64, input_gid: Option<u64>) -> jit::JitInstruction {
    jit::JitInstruction {
        gadget: Some(bin::Gadget {
            gid,
            gtype,
            connectors: input_gid
                .into_iter()
                .map(|gid| bin::gadget::Connector { gid, port: 0 })
                .collect(),
            ..Default::default()
        }),
        ..Default::default()
    }
}

#[tokio::test]
async fn reverse_map_cache_tracks_types_not_instances_and_releases_library_payloads() {
    let compiler = JitCompiler::new();
    let mut type_maps = Vec::new();
    for gtype in 1..=2 {
        compiler
            .load_library(jit::JitLibrary {
                gadget_types: vec![jit::JitGadgetType {
                    base: Some(bin::GadgetType {
                        gtype,
                        ..Default::default()
                    }),
                    ..Default::default()
                }],
                ..Default::default()
            })
            .await;
        let mut previous = None;
        for _ in 0..4 {
            for _ in 0..64 {
                let (gadget, _, _, model) = compiler
                    .compile(chain_instruction(0, gtype, None), CancellationToken::new())
                    .await;
                model.await;
                let map = Arc::downgrade(&compiler.gadgets.read().await[&gadget.gid].input_virtual_check_map);
                if let Some(previous) = &previous {
                    assert!(Weak::ptr_eq(previous, &map));
                } else {
                    assert!(type_maps.iter().all(|previous| !Weak::ptr_eq(previous, &map)));
                    type_maps.push(map.clone());
                    previous = Some(map);
                }
            }
            compiler.reset().await;
            assert!(compiler.gadgets.read().await.is_empty());
            assert!(type_maps.iter().all(|map| map.upgrade().is_some()));
        }
    }
    compiler.reset_library().await;
    assert!(type_maps.iter().all(|map| map.upgrade().is_none()));
}

#[tokio::test]
async fn connector_waits_release_receivers_on_drop_and_cancellation() {
    for cancel in [false, true] {
        let compiler = JitCompiler::new();
        compiler.load_library(basic_jit_library()).await;
        let token = CancellationToken::new();
        let (_, _, _, prepare) = compiler.compile(chain_instruction(1, 1, None), token.clone()).await;
        let sender = compiler.gadgets.read().await[&1].outputs[0].clone();
        let runtime = tokio::runtime::Handle::current();
        let task_count = runtime.metrics().num_alive_tasks();
        let mut waiting = Box::pin(prepare);
        assert!(futures_util::poll!(&mut waiting).is_pending());
        assert_eq!(sender.receiver_count(), 1);
        assert_eq!(runtime.metrics().num_alive_tasks(), task_count);
        if cancel {
            token.cancel();
            let result = tokio::time::timeout(Duration::from_secs(2), waiting).await.unwrap();
            assert_eq!(result, (bin::ErrorModelType::default(), bin::ErrorModel::default()));
        } else {
            drop(waiting);
        }
        assert_eq!(sender.receiver_count(), 0);
        assert_eq!(runtime.metrics().num_alive_tasks(), task_count);
    }
    for publish_first in [false, true] {
        let compiler = JitCompiler::new();
        compiler.load_library(basic_jit_library()).await;
        let (_, _, _, prepare) = compiler
            .compile(chain_instruction(1, 1, None), CancellationToken::new())
            .await;
        let sender = compiler.gadgets.read().await[&1].outputs[0].clone();
        let mut waiting = Box::pin(prepare);
        if !publish_first {
            assert!(futures_util::poll!(&mut waiting).is_pending());
            assert_eq!(sender.receiver_count(), 1);
        }
        let (_, _, _, measure) = compiler
            .compile(chain_instruction(2, 2, Some(1)), CancellationToken::new())
            .await;
        measure.await;
        let (error_type, _) = tokio::time::timeout(Duration::from_secs(2), waiting).await.unwrap();
        assert_eq!(error_type.errors[0].checks.len(), 2);
        assert_eq!(error_type.remote_check_models[0].absolute_cid, Some(2));
        assert_eq!(sender.receiver_count(), 0);
    }
}

#[tokio::test]
async fn virtual_check_waits_cancel_without_spawning_tasks_and_resolve_after_publication() {
    let mut library = basic_jit_library();
    let idle = &mut library.gadget_types[2];
    idle.finished_checks.clear();
    for (index, check) in idle.unfinished_checks.iter_mut().enumerate() {
        check.measurements = vec![jit::jit_gadget_type::PresentMeasurement {
            input_port: Some(0),
            measurement_index: u64::try_from(index).unwrap(),
        }];
    }
    for cancel in [false, true] {
        let compiler = JitCompiler::new();
        compiler.load_library(library.clone()).await;
        let token = CancellationToken::new();
        let (_, _, _, prepare) = compiler.compile(chain_instruction(1, 1, None), token.clone()).await;
        let (_, _, _, idle) = compiler
            .compile(chain_instruction(2, 3, Some(1)), CancellationToken::new())
            .await;
        let runtime = tokio::runtime::Handle::current();
        let task_count = runtime.metrics().num_alive_tasks();
        let mut waiting = Box::pin(prepare);
        assert!(futures_util::poll!(&mut waiting).is_pending());
        assert_eq!(runtime.metrics().num_alive_tasks(), task_count);
        if cancel {
            token.cancel();
            let result = tokio::time::timeout(Duration::from_secs(2), waiting).await.unwrap();
            assert_eq!(result, (bin::ErrorModelType::default(), bin::ErrorModel::default()));
        } else {
            drop(waiting);
        }
        assert_eq!(runtime.metrics().num_alive_tasks(), task_count);
        drop(idle);
        assert_eq!(Arc::strong_count(&compiler), 1);
    }
    for publish_first in [false, true] {
        let compiler = JitCompiler::new();
        compiler.load_library(library.clone()).await;
        let (_, _, _, prepare) = compiler
            .compile(chain_instruction(1, 1, None), CancellationToken::new())
            .await;
        let (_, _, _, idle) = compiler
            .compile(chain_instruction(2, 3, Some(1)), CancellationToken::new())
            .await;
        let mut waiting = Box::pin(prepare);
        if !publish_first {
            assert!(futures_util::poll!(&mut waiting).is_pending());
        }
        let (_, _, _, measure) = compiler
            .compile(chain_instruction(3, 2, Some(2)), CancellationToken::new())
            .await;
        measure.await;
        tokio::time::timeout(Duration::from_secs(2), idle).await.unwrap();
        let (error_type, _) = tokio::time::timeout(Duration::from_secs(2), waiting).await.unwrap();
        assert_eq!(error_type.errors[0].checks.len(), 2);
        assert_eq!(error_type.remote_check_models[0].absolute_cid, Some(3));
        assert_eq!(error_type.remote_check_models[0].check_bias, 1);
    }
}

async fn compile_prepare_measure_pair(compiler: &Arc<jit::jit_compiler::JitCompiler>, first_gid: u64) {
    let (_, _, _, prepare) = compiler
        .compile(
            jit::JitInstruction {
                gadget: Some(bin::Gadget {
                    gid: first_gid,
                    gtype: 1,
                    ..Default::default()
                }),
                ..Default::default()
            },
            CancellationToken::new(),
        )
        .await;
    let (_, _, _, measure) = compiler
        .compile(
            jit::JitInstruction {
                gadget: Some(bin::Gadget {
                    gid: first_gid + 1,
                    gtype: 2,
                    connectors: vec![bin::gadget::Connector { gid: first_gid, port: 0 }],
                    ..Default::default()
                }),
                ..Default::default()
            },
            CancellationToken::new(),
        )
        .await;
    tokio::join!(prepare, measure);
}

#[tokio::test]
async fn reverse_check_maps_are_shared_across_instances_and_shots_but_not_libraries() {
    for ports_loaded_first in [false, true] {
        let compiler = jit::jit_compiler::JitCompiler::new();
        let mut library = basic_jit_library();
        let mut changed_library = library.clone();
        let ports = std::mem::take(&mut library.port_types);
        let port_library = jit::JitLibrary {
            port_types: ports,
            ..Default::default()
        };
        let (first, second) = if ports_loaded_first {
            (port_library, library)
        } else {
            (library, port_library)
        };
        compiler.load_library(first).await;
        compiler.load_library(second).await;
        let mut previous = None;
        for _ in 0..2 {
            for first_gid in [1, 3] {
                compile_prepare_measure_pair(&compiler, first_gid).await;
                let map = Arc::clone(&compiler.gadgets.read().await[&(first_gid + 1)].input_virtual_check_map);
                assert_eq!(map[0][0].finished_checks, vec![0]);
                assert_eq!(map[0][1].finished_checks, vec![1]);
                assert!(
                    map[0]
                        .iter()
                        .all(|entry| entry.unfinished_checks.is_empty() && entry.base.is_none())
                );
                if let Some(previous) = &previous {
                    assert!(Arc::ptr_eq(previous, &map));
                }
                previous = Some(map);
            }
            compiler.reset().await;
        }
        compiler.reset_library().await;
        changed_library.gadget_types[1].finished_checks[1]
            .measurements
            .retain(|measurement| measurement.input_port.is_none());
        compiler.load_library(changed_library).await;
        compile_prepare_measure_pair(&compiler, 1).await;
        let map = Arc::clone(&compiler.gadgets.read().await[&2].input_virtual_check_map);
        assert!(!Arc::ptr_eq(previous.as_ref().unwrap(), &map));
        assert!(map[0][1].finished_checks.is_empty());
    }
}

#[tokio::test]
async fn overlapping_forwarded_virtual_checks_cancel_in_place() {
    let mut library = basic_jit_library();
    library.gadget_types[0].errors[0].unfinished_checks = vec![0];
    let idle = &mut library.gadget_types[2];
    idle.finished_checks.clear();
    for check in &mut idle.unfinished_checks {
        check.measurements.push(jit::jit_gadget_type::PresentMeasurement {
            input_port: Some(0),
            measurement_index: 0,
        });
    }
    let measure = &mut library.gadget_types[1];
    measure.finished_checks[0]
        .measurements
        .push(jit::jit_gadget_type::PresentMeasurement {
            input_port: Some(0),
            measurement_index: 1,
        });
    measure.finished_checks[1].measurements[0].measurement_index = 0;
    library.program = [(1, 1), (2, 3), (3, 2)]
        .into_iter()
        .map(|(gid, gtype)| jit::JitInstruction {
            gadget: Some(bin::Gadget {
                gid,
                gtype,
                connectors: if gid == 1 {
                    vec![]
                } else {
                    vec![bin::gadget::Connector { gid: gid - 1, port: 0 }]
                },
                ..Default::default()
            }),
            ..Default::default()
        })
        .collect();
    let compiled = tokio::time::timeout(std::time::Duration::from_secs(2), static_jit_compile(library))
        .await
        .unwrap();
    let error_model = &compiled.error_model_types[0];
    let checks: HashSet<_> = error_model.errors[0]
        .checks
        .iter()
        .map(|check| {
            if let Some(remote) = check.remote_check_model {
                let remote = &error_model.remote_check_models[usize::try_from(remote).unwrap()];
                (remote.absolute_cid.unwrap(), check.check_index + remote.check_bias)
            } else {
                (1, check.check_index)
            }
        })
        .collect();
    assert_eq!(checks, HashSet::from([(1, 1), (3, 1)]));
}

#[tokio::test]
async fn terminal_errors_are_available_before_outputs_connect() {
    let compiler = deq_runtime::jit::jit_compiler::JitCompiler::new();
    let mut library = basic_jit_library();
    library.gadget_types[0].errors = vec![
        jit::jit_gadget_type::Error {
            base: Some(bin::error_model_type::Error {
                probability: 0.1,
                ..Default::default()
            }),
            finished_checks: vec![0],
            ..Default::default()
        },
        jit::jit_gadget_type::Error {
            base: Some(bin::error_model_type::Error {
                probability: 0.2,
                residual: vec![0],
                readout_flips: vec![0],
                ..Default::default()
            }),
            finished_checks: vec![0],
            unfinished_checks: vec![0],
        },
    ];
    compiler.load_library(library).await;
    let model = compiler.terminal_error_model_types.read().await[&1].clone();
    let (_, _, check_model, _pending) = compiler
        .compile(
            jit::JitInstruction {
                gadget: Some(bin::Gadget {
                    gtype: 1,
                    ..Default::default()
                }),
                ..Default::default()
            },
            CancellationToken::new(),
        )
        .await;
    let terminal = check_model.terminal_error_model.unwrap();
    assert_eq!(terminal.etype, 1);
    assert_eq!(model.errors.len(), 2);
    assert_eq!(model.errors[1].probability, 0.2);
    assert_eq!(model.errors[1].residual, vec![0]);
    assert_eq!(model.errors[1].readout_flips, vec![0]);
    assert_eq!(model.errors[1].checks.len(), 2);
    assert_eq!(model.errors[1].checks[1].remote_check_model, Some(0));
    assert_eq!(
        model.remote_check_models[0].absolute_cid,
        Some(deq_runtime::misc::index::FUTURE_CHECK_CID)
    );
    assert_eq!(model.errors[0].checks[0].check_index, 0);
    assert!(model.errors[0].checks[0].remote_check_model.is_none());
}

#[tokio::test]
async fn terminal_projection_matches_discarded_future_checks() {
    let compiler = deq_runtime::jit::jit_compiler::JitCompiler::new();
    let mut library = basic_jit_library();
    library.gadget_types[1].finished_checks[1]
        .measurements
        .retain(|measurement| measurement.input_port.is_none());
    compiler.load_library(library).await;
    let (_, _, check_model, pending) = compiler
        .compile(
            jit::JitInstruction {
                gadget: Some(bin::Gadget {
                    gid: 1,
                    gtype: 1,
                    ..Default::default()
                }),
                ..Default::default()
            },
            CancellationToken::new(),
        )
        .await;
    let terminal =
        compiler.terminal_error_model_types.read().await[&check_model.terminal_error_model.unwrap().etype].clone();
    assert_eq!(terminal.errors[0].probability, 0.01);
    let (_, _, _, successor) = compiler
        .compile(
            jit::JitInstruction {
                gadget: Some(bin::Gadget {
                    gid: 2,
                    gtype: 2,
                    connectors: vec![bin::gadget::Connector { gid: 1, port: 0 }],
                    ..Default::default()
                }),
                ..Default::default()
            },
            CancellationToken::new(),
        )
        .await;
    let ((full, _), _) = tokio::join!(pending, successor);
    assert_eq!(full.errors[0].probability, 0.01);
    assert_eq!(full.errors[0].residual, vec![1]);
    assert_eq!(
        full.errors[0].checks,
        vec![bin::error_model_type::RemoteCheck {
            remote_check_model: None,
            check_index: 1,
        }]
    );
    let mut projected = terminal.errors[0].clone();
    projected.checks.retain(|check| check.remote_check_model.is_none());
    assert_eq!(projected, full.errors[0]);
}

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
            // Gadget type 1: prepare_z
            jit::JitGadgetType {
                base: Some(bin::GadgetType {
                    gtype: 1,
                    name: "prepare_z".to_string(),
                    measurements: vec![bin::gadget_type::Measurement::default(); 2],
                    outputs: vec![bin::gadget_type::Port {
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
                    jit::jit_gadget_type::Check {
                        base: Some(bin::check_model_type::Check::default()),
                        measurements: vec![jit::jit_gadget_type::PresentMeasurement {
                            measurement_index: 0,
                            ..Default::default()
                        }],
                    },
                    jit::jit_gadget_type::Check {
                        base: Some(bin::check_model_type::Check::default()),
                        measurements: vec![jit::jit_gadget_type::PresentMeasurement {
                            measurement_index: 1,
                            ..Default::default()
                        }],
                    },
                ],
                unfinished_checks: vec![
                    jit::jit_gadget_type::Check {
                        base: Some(bin::check_model_type::Check::default()),
                        measurements: vec![jit::jit_gadget_type::PresentMeasurement {
                            measurement_index: 0,
                            ..Default::default()
                        }],
                    },
                    jit::jit_gadget_type::Check {
                        base: Some(bin::check_model_type::Check::default()),
                        measurements: vec![jit::jit_gadget_type::PresentMeasurement {
                            measurement_index: 1,
                            ..Default::default()
                        }],
                    },
                ],
                errors: vec![jit::jit_gadget_type::Error {
                    base: Some(bin::error_model_type::Error {
                        residual: vec![1],
                        readout_flips: vec![],
                        probability: 0.01,
                        ..Default::default()
                    }),
                    finished_checks: vec![1],
                    unfinished_checks: vec![1],
                }],
            },
            // Gadget type 2: measure_z
            jit::JitGadgetType {
                base: Some(bin::GadgetType {
                    gtype: 2,
                    name: "measure_z".to_string(),
                    measurements: vec![bin::gadget_type::Measurement::default(); 3],
                    inputs: vec![bin::gadget_type::Port {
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
                    readouts: vec![bin::gadget_type::Readout {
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
                    jit::jit_gadget_type::Check {
                        base: Some(bin::check_model_type::Check::default()),
                        measurements: vec![
                            jit::jit_gadget_type::PresentMeasurement {
                                input_port: Some(0),
                                measurement_index: 0,
                            },
                            jit::jit_gadget_type::PresentMeasurement {
                                measurement_index: 0,
                                ..Default::default()
                            },
                            jit::jit_gadget_type::PresentMeasurement {
                                measurement_index: 1,
                                ..Default::default()
                            },
                        ],
                    },
                    jit::jit_gadget_type::Check {
                        base: Some(bin::check_model_type::Check::default()),
                        measurements: vec![
                            jit::jit_gadget_type::PresentMeasurement {
                                input_port: Some(0),
                                measurement_index: 1,
                            },
                            jit::jit_gadget_type::PresentMeasurement {
                                measurement_index: 1,
                                ..Default::default()
                            },
                            jit::jit_gadget_type::PresentMeasurement {
                                measurement_index: 2,
                                ..Default::default()
                            },
                        ],
                    },
                ],
                ..Default::default()
            },
            // Gadget type 3: idle
            jit::JitGadgetType {
                base: Some(bin::GadgetType {
                    gtype: 3,
                    name: "idle".to_string(),
                    measurements: vec![bin::gadget_type::Measurement::default(); 2],
                    inputs: vec![bin::gadget_type::Port {
                        ptype: 1,
                        ..Default::default()
                    }],
                    outputs: vec![bin::gadget_type::Port {
                        ptype: 1,
                        ..Default::default()
                    }],
                    correction_propagation: Some(deq_runtime::util::BitMatrix {
                        rows: 2,
                        cols: 3,
                        i: vec![0, 1],
                        j: vec![0, 1],
                    }),
                    readout_propagation: Some(deq_runtime::util::BitMatrix {
                        rows: 0,
                        cols: 3,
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
                    jit::jit_gadget_type::Check {
                        base: Some(bin::check_model_type::Check::default()),
                        measurements: vec![
                            jit::jit_gadget_type::PresentMeasurement {
                                input_port: Some(0),
                                measurement_index: 0,
                            },
                            jit::jit_gadget_type::PresentMeasurement {
                                measurement_index: 0,
                                ..Default::default()
                            },
                        ],
                    },
                    jit::jit_gadget_type::Check {
                        base: Some(bin::check_model_type::Check::default()),
                        measurements: vec![
                            jit::jit_gadget_type::PresentMeasurement {
                                input_port: Some(0),
                                measurement_index: 1,
                            },
                            jit::jit_gadget_type::PresentMeasurement {
                                measurement_index: 1,
                                ..Default::default()
                            },
                        ],
                    },
                ],
                unfinished_checks: vec![
                    jit::jit_gadget_type::Check {
                        base: Some(bin::check_model_type::Check::default()),
                        measurements: vec![jit::jit_gadget_type::PresentMeasurement {
                            measurement_index: 0,
                            ..Default::default()
                        }],
                    },
                    jit::jit_gadget_type::Check {
                        base: Some(bin::check_model_type::Check::default()),
                        measurements: vec![jit::jit_gadget_type::PresentMeasurement {
                            measurement_index: 1,
                            ..Default::default()
                        }],
                    },
                ],
                ..Default::default()
            },
        ],
        program: vec![],
        metadata: None,
    }
}

#[tokio::test]
async fn static_compilation_emits_only_full_error_models() {
    for (gadget_count, preassigned) in [(2, false), (2, true), (64, true)] {
        let mut library = basic_jit_library();
        library.program = (1..=gadget_count)
            .map(|gid| jit::JitInstruction {
                gadget: Some(bin::Gadget {
                    gid: if preassigned { gid } else { 0 },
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
        let compiled = static_jit_compile(library).await;
        assert_eq!(compiled.error_model_types.len(), gadget_count as usize);
        let mut full_models = 0;
        for instruction in &compiled.program {
            match instruction.create.as_ref().unwrap() {
                Create::CheckModel(model) => {
                    assert!(model.terminal_error_model.is_none());
                }
                Create::ErrorModel(model) => {
                    assert!(
                        compiled
                            .error_model_types
                            .iter()
                            .any(|model_type| model_type.etype == model.etype)
                    );
                    full_models += 1;
                }
                Create::Gadget(_) => {}
            }
        }
        assert_eq!(full_models, gadget_count);
    }
}

#[tokio::test]
async fn test_basic_jit_compile() {
    // cargo test test_basic_jit_compile -- --nocapture
    let mut jit_library = basic_jit_library();
    jit_library.program = vec![
        jit::JitInstruction {
            gadget: Some(bin::Gadget {
                gtype: 1,
                gid: 1,
                ..Default::default()
            }),
            ..Default::default()
        },
        jit::JitInstruction {
            gadget: Some(bin::Gadget {
                gtype: 2,
                gid: 2,
                connectors: vec![bin::gadget::Connector { gid: 1, port: 0 }],
                ..Default::default()
            }),
            ..Default::default()
        },
    ];

    let library = static_jit_compile(jit_library.clone()).await;

    for (compiled, source) in library.gadget_types.iter().zip(&jit_library.gadget_types) {
        assert!(compiled.digest.is_some());
        let expected = bin::GadgetType {
            digest: compiled.digest,
            ..source.base.clone().unwrap()
        };
        assert_eq!(compiled, &expected);
    }

    assert_eq!(
        library.check_model_types[0],
        bin::CheckModelType {
            ctype: 1,
            gtype: 1,
            checks: vec![
                bin::check_model_type::Check {
                    measurements: vec![bin::check_model_type::RemoteMeasurement {
                        measurement_index: 0,
                        ..Default::default()
                    }],
                    ..Default::default()
                },
                bin::check_model_type::Check {
                    measurements: vec![bin::check_model_type::RemoteMeasurement {
                        measurement_index: 1,
                        ..Default::default()
                    }],
                    ..Default::default()
                },
            ],
            ..Default::default()
        }
    );

    // Check model type 1 - measurements may be in different order due to HashSet iteration
    let check_model_type_1 = &library.check_model_types[1];
    assert_eq!(check_model_type_1.ctype, 2);
    assert_eq!(check_model_type_1.gtype, 2);
    assert_eq!(check_model_type_1.remote_gadgets.len(), 1);
    assert_eq!(check_model_type_1.remote_gadgets[0].absolute_gid, Some(1));
    assert_eq!(check_model_type_1.remote_gadgets[0].expecting_gtype, 1);
    assert_eq!(check_model_type_1.checks.len(), 2);
    // Check 0: should have 3 measurements - one from remote gadget (index 0), two local (indices 0, 1)
    let check0_measurements: HashSet<_> = check_model_type_1.checks[0]
        .measurements
        .iter()
        .map(|m| (m.remote_gadget, m.measurement_index))
        .collect();
    assert!(check0_measurements.contains(&(Some(0), 0)));
    assert!(check0_measurements.contains(&(None, 0)));
    assert!(check0_measurements.contains(&(None, 1)));
    // Check 1: should have 3 measurements - one from remote gadget (index 1), two local (indices 1, 2)
    let check1_measurements: HashSet<_> = check_model_type_1.checks[1]
        .measurements
        .iter()
        .map(|m| (m.remote_gadget, m.measurement_index))
        .collect();
    assert!(check1_measurements.contains(&(Some(0), 1)));
    assert!(check1_measurements.contains(&(None, 1)));
    assert!(check1_measurements.contains(&(None, 2)));

    // Check error model type 0 - the order of checks may vary due to HashSet iteration
    let error_model_type_0 = &library.error_model_types[0];
    assert_eq!(error_model_type_0.etype, 1);
    assert_eq!(error_model_type_0.ctype, 0); // WILDCARD: error model type uses wildcard ctype
    assert_eq!(error_model_type_0.remote_check_models.len(), 1);
    assert_eq!(error_model_type_0.remote_check_models[0].expecting_ctype, 2);
    assert_eq!(error_model_type_0.remote_check_models[0].absolute_cid, Some(2));
    assert_eq!(error_model_type_0.remote_check_models[0].check_bias, 1);
    assert_eq!(error_model_type_0.errors.len(), 1);
    assert_eq!(error_model_type_0.errors[0].residual, vec![1]);
    assert!((error_model_type_0.errors[0].probability - 0.01).abs() < 1e-9);
    assert_eq!(error_model_type_0.errors[0].checks.len(), 2);
    // The order of checks is non-deterministic, so check both are present
    let checks = &error_model_type_0.errors[0].checks;
    let has_local = checks.iter().any(|c| c.remote_check_model.is_none() && c.check_index == 1);
    let has_remote = checks.iter().any(|c| c.remote_check_model == Some(0) && c.check_index == 0);
    assert!(has_local, "should have local check with index 1");
    assert!(has_remote, "should have remote check with index 0");

    assert_eq!(
        library.error_model_types[1],
        bin::ErrorModelType {
            etype: 2,
            ctype: 0, // WILDCARD: error model type uses wildcard ctype
            ..Default::default()
        }
    );

    assert_eq!(
        library.program[0],
        bin::Instruction {
            create: Some(Create::Gadget(bin::Gadget {
                gtype: 1,
                gid: 1,
                ..Default::default()
            }))
        }
    );
    assert_eq!(
        library.program[1],
        bin::Instruction {
            create: Some(Create::CheckModel(bin::CheckModel {
                gid: 1,
                ctype: 1,
                cid: 1,
                ..Default::default()
            }))
        }
    );
    assert_eq!(
        library.program[3],
        bin::Instruction {
            create: Some(Create::Gadget(bin::Gadget {
                gtype: 2,
                gid: 2,
                connectors: vec![bin::gadget::Connector { gid: 1, port: 0 }],
                ..Default::default()
            }))
        }
    );
    assert_eq!(
        library.program[4],
        bin::Instruction {
            create: Some(Create::CheckModel(bin::CheckModel {
                gid: 2,
                ctype: 2,
                cid: 2,
                ..Default::default()
            }))
        }
    );
    assert_eq!(
        library.program[2],
        bin::Instruction {
            create: Some(Create::ErrorModel(bin::ErrorModel {
                cid: 1,
                etype: 1,
                eid: 1,
                ..Default::default()
            }))
        }
    );
    assert_eq!(
        library.program[5],
        bin::Instruction {
            create: Some(Create::ErrorModel(bin::ErrorModel {
                cid: 2,
                etype: 2,
                eid: 2,
                ..Default::default()
            }))
        }
    );
}

fn check_propagation_jit_library() -> jit::JitLibrary {
    jit::JitLibrary {
        description: String::new(),
        port_types: vec![jit::JitPortType {
            base: Some(bin::PortType {
                ptype: 1,
                observables: vec![bin::port_type::Observable::default(); 1],
                ..Default::default()
            }),
            stabilizers: vec![jit::jit_port_type::Stabilizer::default(); 1],
            k: 1,
            ..Default::default()
        }],
        gadget_types: vec![
            // Gadget type 1: prepare
            jit::JitGadgetType {
                base: Some(bin::GadgetType {
                    gtype: 1,
                    name: "prepare".to_string(),
                    measurements: vec![bin::gadget_type::Measurement::default(); 1],
                    outputs: vec![bin::gadget_type::Port {
                        ptype: 1,
                        ..Default::default()
                    }],
                    correction_propagation: Some(deq_runtime::util::BitMatrix {
                        rows: 1,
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
                    logical_correction: Some(deq_runtime::util::BitMatrix {
                        rows: 0,
                        cols: 0,
                        i: vec![],
                        j: vec![],
                    }),
                    physical_correction: Some(deq_runtime::util::BitMatrix {
                        rows: 1,
                        cols: 1,
                        i: vec![],
                        j: vec![],
                    }),
                    ..Default::default()
                }),
                finished_checks: vec![jit::jit_gadget_type::Check {
                    base: Some(bin::check_model_type::Check::default()),
                    measurements: vec![jit::jit_gadget_type::PresentMeasurement {
                        measurement_index: 0,
                        ..Default::default()
                    }],
                }],
                unfinished_checks: vec![jit::jit_gadget_type::Check {
                    base: Some(bin::check_model_type::Check::default()),
                    measurements: vec![jit::jit_gadget_type::PresentMeasurement {
                        measurement_index: 0,
                        ..Default::default()
                    }],
                }],
                errors: vec![jit::jit_gadget_type::Error {
                    base: Some(bin::error_model_type::Error {
                        residual: vec![0],
                        readout_flips: vec![],
                        probability: 0.01,
                        ..Default::default()
                    }),
                    finished_checks: vec![0],
                    unfinished_checks: vec![0],
                }],
            },
            // Gadget type 2: merger (no measurement)
            jit::JitGadgetType {
                base: Some(bin::GadgetType {
                    gtype: 2,
                    name: "merger".to_string(),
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
                    outputs: vec![bin::gadget_type::Port {
                        ptype: 1,
                        ..Default::default()
                    }],
                    correction_propagation: Some(deq_runtime::util::BitMatrix {
                        rows: 1,
                        cols: 3,
                        i: vec![],
                        j: vec![],
                    }),
                    readout_propagation: Some(deq_runtime::util::BitMatrix {
                        rows: 0,
                        cols: 3,
                        i: vec![],
                        j: vec![],
                    }),
                    logical_correction: Some(deq_runtime::util::BitMatrix {
                        rows: 1,
                        cols: 0,
                        i: vec![],
                        j: vec![],
                    }),
                    physical_correction: Some(deq_runtime::util::BitMatrix {
                        rows: 1,
                        cols: 0,
                        i: vec![],
                        j: vec![],
                    }),
                    ..Default::default()
                }),
                unfinished_checks: vec![jit::jit_gadget_type::Check {
                    base: Some(bin::check_model_type::Check::default()),
                    measurements: vec![
                        jit::jit_gadget_type::PresentMeasurement {
                            input_port: Some(0),
                            measurement_index: 0,
                        },
                        jit::jit_gadget_type::PresentMeasurement {
                            input_port: Some(1),
                            measurement_index: 0,
                        },
                    ],
                }],
                ..Default::default()
            },
            // Gadget type 3: measure
            jit::JitGadgetType {
                base: Some(bin::GadgetType {
                    gtype: 3,
                    name: "measure".to_string(),
                    measurements: vec![bin::gadget_type::Measurement::default(); 1],
                    inputs: vec![bin::gadget_type::Port {
                        ptype: 1,
                        ..Default::default()
                    }],
                    correction_propagation: Some(deq_runtime::util::BitMatrix {
                        rows: 0,
                        cols: 2,
                        i: vec![],
                        j: vec![],
                    }),
                    readout_propagation: Some(deq_runtime::util::BitMatrix {
                        rows: 1,
                        cols: 2,
                        i: vec![],
                        j: vec![],
                    }),
                    logical_correction: Some(deq_runtime::util::BitMatrix {
                        rows: 0,
                        cols: 1,
                        i: vec![],
                        j: vec![],
                    }),
                    readouts: vec![bin::gadget_type::Readout {
                        measurement_indices: vec![0],
                        ..Default::default()
                    }],
                    physical_correction: Some(deq_runtime::util::BitMatrix {
                        rows: 0,
                        cols: 1,
                        i: vec![],
                        j: vec![],
                    }),
                    ..Default::default()
                }),
                finished_checks: vec![jit::jit_gadget_type::Check {
                    base: Some(bin::check_model_type::Check::default()),
                    measurements: vec![
                        jit::jit_gadget_type::PresentMeasurement {
                            input_port: Some(0),
                            measurement_index: 0,
                        },
                        jit::jit_gadget_type::PresentMeasurement {
                            measurement_index: 0,
                            ..Default::default()
                        },
                    ],
                }],
                ..Default::default()
            },
        ],
        program: vec![],
        metadata: None,
    }
}

#[tokio::test]
async fn test_check_propagation_compile_two() {
    let mut jit_library = check_propagation_jit_library();
    jit_library.program = vec![
        jit::JitInstruction {
            gadget: Some(bin::Gadget {
                gtype: 1,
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
                connectors: vec![
                    bin::gadget::Connector { gid: 1, port: 0 },
                    bin::gadget::Connector { gid: 2, port: 0 },
                ],
                ..Default::default()
            }),
            ..Default::default()
        },
        jit::JitInstruction {
            gadget: Some(bin::Gadget {
                gtype: 3,
                connectors: vec![bin::gadget::Connector { gid: 3, port: 0 }],
                ..Default::default()
            }),
            ..Default::default()
        },
    ];

    let library = static_jit_compile(jit_library).await;

    assert_eq!(
        library.check_model_types[0],
        bin::CheckModelType {
            ctype: 1,
            gtype: 1,
            checks: vec![bin::check_model_type::Check {
                measurements: vec![bin::check_model_type::RemoteMeasurement {
                    measurement_index: 0,
                    ..Default::default()
                }],
                ..Default::default()
            }],
            ..Default::default()
        }
    );

    assert_eq!(
        library.check_model_types[1],
        bin::CheckModelType {
            ctype: 2,
            gtype: 1,
            checks: vec![bin::check_model_type::Check {
                measurements: vec![bin::check_model_type::RemoteMeasurement {
                    measurement_index: 0,
                    ..Default::default()
                }],
                ..Default::default()
            }],
            ..Default::default()
        }
    );

    assert_eq!(library.check_model_types[2].checks.len(), 0);

    let check_model_type_3 = &library.check_model_types[3];
    assert_eq!(check_model_type_3.ctype, 4);
    assert_eq!(check_model_type_3.gtype, 3);
    assert_eq!(check_model_type_3.checks.len(), 1);
    assert_eq!(check_model_type_3.checks[0].measurements.len(), 3);
    let expected_remote_gadgets: HashSet<_> = [
        bin::check_model_type::RemoteGadget {
            absolute_gid: Some(1),
            expecting_gtype: 1,
            ..Default::default()
        },
        bin::check_model_type::RemoteGadget {
            absolute_gid: Some(2),
            expecting_gtype: 1,
            ..Default::default()
        },
    ]
    .into_iter()
    .collect();
    let actual_remote_gadgets: HashSet<_> = check_model_type_3.remote_gadgets.iter().cloned().collect();
    assert_eq!(actual_remote_gadgets, expected_remote_gadgets);
    let expected_measurements: HashSet<_> = check_model_type_3.checks[0]
        .measurements
        .iter()
        .map(|measurement| {
            let source_gid = measurement
                .remote_gadget
                .map(|index| check_model_type_3.remote_gadgets[index as usize].absolute_gid.unwrap());
            (source_gid, measurement.measurement_index)
        })
        .collect();
    let expected_measurement_set: HashSet<_> = [(Some(1), 0), (Some(2), 0), (None, 0)].into_iter().collect();
    assert_eq!(expected_measurements, expected_measurement_set);
}

#[tokio::test]
async fn test_check_propagation_compile_three() {
    let mut jit_library = check_propagation_jit_library();
    jit_library.program = vec![
        jit::JitInstruction {
            gadget: Some(bin::Gadget {
                gtype: 1,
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
                gtype: 1,
                ..Default::default()
            }),
            ..Default::default()
        },
        jit::JitInstruction {
            gadget: Some(bin::Gadget {
                gtype: 2,
                connectors: vec![
                    bin::gadget::Connector { gid: 2, port: 0 },
                    bin::gadget::Connector { gid: 3, port: 0 },
                ],
                ..Default::default()
            }),
            ..Default::default()
        },
        jit::JitInstruction {
            gadget: Some(bin::Gadget {
                gtype: 2,
                connectors: vec![
                    bin::gadget::Connector { gid: 4, port: 0 },
                    bin::gadget::Connector { gid: 1, port: 0 },
                ],
                ..Default::default()
            }),
            ..Default::default()
        },
        jit::JitInstruction {
            gadget: Some(bin::Gadget {
                gtype: 3,
                connectors: vec![bin::gadget::Connector { gid: 5, port: 0 }],
                ..Default::default()
            }),
            ..Default::default()
        },
    ];

    let library = static_jit_compile(jit_library).await;

    assert_eq!(library.check_model_types[0].checks.len(), 1);
    assert_eq!(library.check_model_types[1].checks.len(), 1);
    assert_eq!(library.check_model_types[2].checks.len(), 1);
    assert_eq!(library.check_model_types[3].checks.len(), 0);
    assert_eq!(library.check_model_types[4].checks.len(), 0);
    assert_eq!(library.check_model_types[5].checks.len(), 1);

    let check_model_type_5 = &library.check_model_types[5];
    assert_eq!(check_model_type_5.ctype, 6);
    assert_eq!(check_model_type_5.gtype, 3);
    assert_eq!(check_model_type_5.checks.len(), 1);
    assert_eq!(check_model_type_5.checks[0].measurements.len(), 4);
    let expected_remote_gadgets: HashSet<_> = [
        bin::check_model_type::RemoteGadget {
            absolute_gid: Some(1),
            expecting_gtype: 1,
            ..Default::default()
        },
        bin::check_model_type::RemoteGadget {
            absolute_gid: Some(2),
            expecting_gtype: 1,
            ..Default::default()
        },
        bin::check_model_type::RemoteGadget {
            absolute_gid: Some(3),
            expecting_gtype: 1,
            ..Default::default()
        },
    ]
    .into_iter()
    .collect();
    let actual_remote_gadgets: HashSet<_> = check_model_type_5.remote_gadgets.iter().cloned().collect();
    assert_eq!(actual_remote_gadgets, expected_remote_gadgets);
    let expected_measurements: HashSet<_> = check_model_type_5.checks[0]
        .measurements
        .iter()
        .map(|measurement| {
            let source_gid = measurement
                .remote_gadget
                .map(|index| check_model_type_5.remote_gadgets[index as usize].absolute_gid.unwrap());
            (source_gid, measurement.measurement_index)
        })
        .collect();
    let expected_measurement_set: HashSet<_> = [(Some(1), 0), (Some(2), 0), (Some(3), 0), (None, 0)].into_iter().collect();
    assert_eq!(expected_measurements, expected_measurement_set);
}

#[tokio::test]
async fn test_check_propagation_compile_four() {
    let mut jit_library = check_propagation_jit_library();
    jit_library.program = vec![
        jit::JitInstruction {
            gadget: Some(bin::Gadget {
                gtype: 1,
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
                gtype: 1,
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
                connectors: vec![
                    bin::gadget::Connector { gid: 1, port: 0 },
                    bin::gadget::Connector { gid: 2, port: 0 },
                ],
                ..Default::default()
            }),
            ..Default::default()
        },
        jit::JitInstruction {
            gadget: Some(bin::Gadget {
                gtype: 2,
                connectors: vec![
                    bin::gadget::Connector { gid: 3, port: 0 },
                    bin::gadget::Connector { gid: 4, port: 0 },
                ],
                ..Default::default()
            }),
            ..Default::default()
        },
        jit::JitInstruction {
            gadget: Some(bin::Gadget {
                gtype: 2,
                connectors: vec![
                    bin::gadget::Connector { gid: 5, port: 0 },
                    bin::gadget::Connector { gid: 6, port: 0 },
                ],
                ..Default::default()
            }),
            ..Default::default()
        },
        jit::JitInstruction {
            gadget: Some(bin::Gadget {
                gtype: 3,
                connectors: vec![bin::gadget::Connector { gid: 7, port: 0 }],
                ..Default::default()
            }),
            ..Default::default()
        },
    ];

    let library = static_jit_compile(jit_library).await;

    assert_eq!(library.check_model_types[0].checks.len(), 1);
    assert_eq!(library.check_model_types[1].checks.len(), 1);
    assert_eq!(library.check_model_types[2].checks.len(), 1);
    assert_eq!(library.check_model_types[3].checks.len(), 1);
    assert_eq!(library.check_model_types[4].checks.len(), 0);
    assert_eq!(library.check_model_types[5].checks.len(), 0);
    assert_eq!(library.check_model_types[6].checks.len(), 0);
    assert_eq!(library.check_model_types[7].checks.len(), 1);

    let check_model_type_7 = &library.check_model_types[7];
    assert_eq!(check_model_type_7.ctype, 8);
    assert_eq!(check_model_type_7.gtype, 3);
    assert_eq!(check_model_type_7.checks.len(), 1);
    assert_eq!(check_model_type_7.checks[0].measurements.len(), 5);
    let expected_remote_gadgets: HashSet<_> = [
        bin::check_model_type::RemoteGadget {
            absolute_gid: Some(1),
            expecting_gtype: 1,
            ..Default::default()
        },
        bin::check_model_type::RemoteGadget {
            absolute_gid: Some(2),
            expecting_gtype: 1,
            ..Default::default()
        },
        bin::check_model_type::RemoteGadget {
            absolute_gid: Some(3),
            expecting_gtype: 1,
            ..Default::default()
        },
        bin::check_model_type::RemoteGadget {
            absolute_gid: Some(4),
            expecting_gtype: 1,
            ..Default::default()
        },
    ]
    .into_iter()
    .collect();
    let actual_remote_gadgets: HashSet<_> = check_model_type_7.remote_gadgets.iter().cloned().collect();
    assert_eq!(actual_remote_gadgets, expected_remote_gadgets);
    let expected_measurements: HashSet<_> = check_model_type_7.checks[0]
        .measurements
        .iter()
        .map(|measurement| {
            let source_gid = measurement
                .remote_gadget
                .map(|index| check_model_type_7.remote_gadgets[index as usize].absolute_gid.unwrap());
            (source_gid, measurement.measurement_index)
        })
        .collect();
    let expected_measurement_set: HashSet<_> = [(Some(1), 0), (Some(2), 0), (Some(3), 0), (Some(4), 0), (None, 0)]
        .into_iter()
        .collect();
    assert_eq!(expected_measurements, expected_measurement_set);
}

fn rep_code_jit_library() -> jit::JitLibrary {
    jit::JitLibrary {
        port_types: vec![jit::JitPortType {
            base: Some(bin::PortType {
                ptype: 1,
                // let's just focus on the Z observable, where every X error will flip
                // for debugging simplicity, we also consider just one data qubit error
                // on the left most and then a measurement flip error on the second ancilla
                observables: vec![bin::port_type::Observable::default(); 1],
                ..Default::default()
            }),
            stabilizers: vec![jit::jit_port_type::Stabilizer::default(); 2],
            k: 0,
            ..Default::default()
        }],
        gadget_types: vec![
            // Gadget type 1: prepare_z
            jit::JitGadgetType {
                base: Some(bin::GadgetType {
                    gtype: 1,
                    name: "prepare_z".to_string(),
                    measurements: vec![bin::gadget_type::Measurement::default(); 2],
                    outputs: vec![bin::gadget_type::Port {
                        ptype: 1,
                        ..Default::default()
                    }],
                    correction_propagation: Some(deq_runtime::util::BitMatrix {
                        rows: 1,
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
                    logical_correction: Some(deq_runtime::util::BitMatrix {
                        rows: 0,
                        cols: 0,
                        i: vec![],
                        j: vec![],
                    }),
                    physical_correction: Some(deq_runtime::util::BitMatrix {
                        rows: 1,
                        cols: 2,
                        i: vec![],
                        j: vec![],
                    }),
                    ..Default::default()
                }),
                finished_checks: vec![
                    jit::jit_gadget_type::Check {
                        base: Some(bin::check_model_type::Check::default()),
                        measurements: vec![jit::jit_gadget_type::PresentMeasurement {
                            measurement_index: 0,
                            ..Default::default()
                        }],
                    },
                    jit::jit_gadget_type::Check {
                        base: Some(bin::check_model_type::Check::default()),
                        measurements: vec![jit::jit_gadget_type::PresentMeasurement {
                            measurement_index: 1,
                            ..Default::default()
                        }],
                    },
                ],
                unfinished_checks: vec![
                    jit::jit_gadget_type::Check {
                        base: Some(bin::check_model_type::Check::default()),
                        measurements: vec![jit::jit_gadget_type::PresentMeasurement {
                            measurement_index: 0,
                            ..Default::default()
                        }],
                    },
                    jit::jit_gadget_type::Check {
                        base: Some(bin::check_model_type::Check::default()),
                        measurements: vec![jit::jit_gadget_type::PresentMeasurement {
                            measurement_index: 1,
                            ..Default::default()
                        }],
                    },
                ],
                errors: vec![
                    jit::jit_gadget_type::Error {
                        base: Some(bin::error_model_type::Error {
                            tag: "data qubit flip".to_string(),
                            residual: vec![0],
                            readout_flips: vec![],
                            probability: 0.01,
                            ..Default::default()
                        }),
                        finished_checks: vec![0],
                        unfinished_checks: vec![],
                    },
                    jit::jit_gadget_type::Error {
                        base: Some(bin::error_model_type::Error {
                            tag: "measurement flip".to_string(),
                            residual: vec![],
                            readout_flips: vec![],
                            probability: 0.01,
                            ..Default::default()
                        }),
                        finished_checks: vec![1],
                        unfinished_checks: vec![1],
                    },
                ],
            },
            // Gadget type 2: measure_z
            jit::JitGadgetType {
                base: Some(bin::GadgetType {
                    gtype: 2,
                    name: "measure_z".to_string(),
                    measurements: vec![bin::gadget_type::Measurement::default(); 3],
                    inputs: vec![bin::gadget_type::Port {
                        ptype: 1,
                        ..Default::default()
                    }],
                    correction_propagation: Some(deq_runtime::util::BitMatrix {
                        rows: 0,
                        cols: 2,
                        i: vec![],
                        j: vec![],
                    }),
                    readout_propagation: Some(deq_runtime::util::BitMatrix {
                        rows: 1,
                        cols: 2,
                        i: vec![0],
                        j: vec![0],
                    }),
                    logical_correction: Some(deq_runtime::util::BitMatrix {
                        rows: 0,
                        cols: 1,
                        i: vec![],
                        j: vec![],
                    }),
                    readouts: vec![bin::gadget_type::Readout {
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
                    jit::jit_gadget_type::Check {
                        base: Some(bin::check_model_type::Check::default()),
                        measurements: vec![
                            jit::jit_gadget_type::PresentMeasurement {
                                input_port: Some(0),
                                measurement_index: 0,
                            },
                            jit::jit_gadget_type::PresentMeasurement {
                                measurement_index: 0,
                                ..Default::default()
                            },
                            jit::jit_gadget_type::PresentMeasurement {
                                measurement_index: 1,
                                ..Default::default()
                            },
                        ],
                    },
                    jit::jit_gadget_type::Check {
                        base: Some(bin::check_model_type::Check::default()),
                        measurements: vec![
                            jit::jit_gadget_type::PresentMeasurement {
                                input_port: Some(0),
                                measurement_index: 1,
                            },
                            jit::jit_gadget_type::PresentMeasurement {
                                measurement_index: 1,
                                ..Default::default()
                            },
                            jit::jit_gadget_type::PresentMeasurement {
                                measurement_index: 2,
                                ..Default::default()
                            },
                        ],
                    },
                ],
                errors: vec![jit::jit_gadget_type::Error {
                    base: Some(bin::error_model_type::Error {
                        tag: "data measurement flip".to_string(),
                        residual: vec![],
                        readout_flips: vec![0],
                        probability: 0.01,
                        ..Default::default()
                    }),
                    finished_checks: vec![0, 1],
                    unfinished_checks: vec![],
                }],
                ..Default::default()
            },
            // Gadget type 3: idle
            jit::JitGadgetType {
                base: Some(bin::GadgetType {
                    gtype: 3,
                    name: "idle".to_string(),
                    measurements: vec![bin::gadget_type::Measurement::default(); 2],
                    inputs: vec![bin::gadget_type::Port {
                        ptype: 1,
                        ..Default::default()
                    }],
                    outputs: vec![bin::gadget_type::Port {
                        ptype: 1,
                        ..Default::default()
                    }],
                    correction_propagation: Some(deq_runtime::util::BitMatrix {
                        rows: 1,
                        cols: 2,
                        i: vec![0],
                        j: vec![0],
                    }),
                    readout_propagation: Some(deq_runtime::util::BitMatrix {
                        rows: 0,
                        cols: 2,
                        i: vec![],
                        j: vec![],
                    }),
                    logical_correction: Some(deq_runtime::util::BitMatrix {
                        rows: 1,
                        cols: 0,
                        i: vec![],
                        j: vec![],
                    }),
                    physical_correction: Some(deq_runtime::util::BitMatrix {
                        rows: 1,
                        cols: 2,
                        i: vec![],
                        j: vec![],
                    }),
                    ..Default::default()
                }),
                finished_checks: vec![
                    jit::jit_gadget_type::Check {
                        base: Some(bin::check_model_type::Check::default()),
                        measurements: vec![
                            jit::jit_gadget_type::PresentMeasurement {
                                input_port: Some(0),
                                measurement_index: 0,
                            },
                            jit::jit_gadget_type::PresentMeasurement {
                                measurement_index: 0,
                                ..Default::default()
                            },
                        ],
                    },
                    jit::jit_gadget_type::Check {
                        base: Some(bin::check_model_type::Check::default()),
                        measurements: vec![
                            jit::jit_gadget_type::PresentMeasurement {
                                input_port: Some(0),
                                measurement_index: 1,
                            },
                            jit::jit_gadget_type::PresentMeasurement {
                                measurement_index: 1,
                                ..Default::default()
                            },
                        ],
                    },
                ],
                unfinished_checks: vec![
                    jit::jit_gadget_type::Check {
                        base: Some(bin::check_model_type::Check::default()),
                        measurements: vec![jit::jit_gadget_type::PresentMeasurement {
                            measurement_index: 0,
                            ..Default::default()
                        }],
                    },
                    jit::jit_gadget_type::Check {
                        base: Some(bin::check_model_type::Check::default()),
                        measurements: vec![jit::jit_gadget_type::PresentMeasurement {
                            measurement_index: 1,
                            ..Default::default()
                        }],
                    },
                ],
                ..Default::default()
            },
            // Gadget type 4: transversal CNOT without any SE
            jit::JitGadgetType {
                base: Some(bin::GadgetType {
                    gtype: 4,
                    name: "CNOT".to_string(),
                    measurements: vec![],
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
                    correction_propagation: Some(deq_runtime::util::BitMatrix {
                        rows: 2,
                        cols: 3,
                        i: vec![0, 1, 1],
                        j: vec![0, 0, 1],
                    }),
                    readout_propagation: Some(deq_runtime::util::BitMatrix {
                        rows: 0,
                        cols: 3,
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
                        cols: 0,
                        i: vec![],
                        j: vec![],
                    }),
                    ..Default::default()
                }),
                // there is no finished checks since there is no SE
                finished_checks: vec![],
                unfinished_checks: vec![
                    jit::jit_gadget_type::Check {
                        base: Some(bin::check_model_type::Check::default()),
                        measurements: vec![jit::jit_gadget_type::PresentMeasurement {
                            input_port: Some(0),
                            measurement_index: 0,
                        }],
                    },
                    jit::jit_gadget_type::Check {
                        base: Some(bin::check_model_type::Check::default()),
                        measurements: vec![jit::jit_gadget_type::PresentMeasurement {
                            input_port: Some(0),
                            measurement_index: 1,
                        }],
                    },
                    // the checks on the target qubit must check 3 measurements
                    jit::jit_gadget_type::Check {
                        base: Some(bin::check_model_type::Check::default()),
                        measurements: vec![
                            jit::jit_gadget_type::PresentMeasurement {
                                input_port: Some(0),
                                measurement_index: 0,
                            },
                            jit::jit_gadget_type::PresentMeasurement {
                                input_port: Some(1),
                                measurement_index: 0,
                            },
                        ],
                    },
                    jit::jit_gadget_type::Check {
                        base: Some(bin::check_model_type::Check::default()),
                        measurements: vec![
                            jit::jit_gadget_type::PresentMeasurement {
                                input_port: Some(0),
                                measurement_index: 1,
                            },
                            jit::jit_gadget_type::PresentMeasurement {
                                input_port: Some(1),
                                measurement_index: 1,
                            },
                        ],
                    },
                ],
                errors: vec![
                    jit::jit_gadget_type::Error {
                        base: Some(bin::error_model_type::Error {
                            tag: "control data qubit flip".to_string(),
                            residual: vec![0, 1], // flip both control and target logical observables
                            readout_flips: vec![],
                            probability: 0.01,
                            ..Default::default()
                        }),
                        finished_checks: vec![],
                        unfinished_checks: vec![0, 2], // trigger both checks
                    },
                    jit::jit_gadget_type::Error {
                        base: Some(bin::error_model_type::Error {
                            tag: "target data qubit flip".to_string(),
                            residual: vec![1],
                            readout_flips: vec![],
                            probability: 0.01,
                            ..Default::default()
                        }),
                        finished_checks: vec![],
                        unfinished_checks: vec![2],
                    },
                ],
            },
        ],
        ..Default::default()
    }
}

#[tokio::test]
async fn test_repetition_code_jit_single_cnot() {
    // cargo test test_repetition_code_jit_single_cnot -- --nocapture
    let mut jit_library = rep_code_jit_library();
    jit_library.program = vec![
        jit::JitInstruction {
            gadget: Some(bin::Gadget {
                gtype: 1,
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
                gtype: 4,
                connectors: vec![
                    bin::gadget::Connector { gid: 1, port: 0 },
                    bin::gadget::Connector { gid: 2, port: 0 },
                ],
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
        jit::JitInstruction {
            gadget: Some(bin::Gadget {
                gtype: 2,
                connectors: vec![bin::gadget::Connector { gid: 3, port: 1 }],
                ..Default::default()
            }),
            ..Default::default()
        },
    ];

    let library = static_jit_compile(jit_library).await;

    assert!(
        library.check_model_types[2].checks.is_empty(),
        "transversalt CNOT doesn't have internel checks"
    );
    assert!(
        library.check_model_types[3].checks.len() == 2,
        "measure_z on control qubit should have 2 checks"
    );
    assert!(
        library.check_model_types[3].checks[0].measurements.len() == 3,
        "measure_z on control qubit check should have checks on 3 measurements"
    );
    assert!(
        library.check_model_types[4].checks.len() == 2,
        "measure_z on target qubit should have 2 checks"
    );
    assert!(
        library.check_model_types[4].checks[0].measurements.len() == 4,
        "measure_z on target qubit check should have checks on 4 measurements"
    );

    let error = &library.error_model_types[0].errors[0];
    assert!(error.tag == "data qubit flip");
    assert!(error.checks.len() == 1);
    assert!(error.checks[0].remote_check_model.is_none());
    let error = &library.error_model_types[0].errors[1];
    assert!(error.tag == "measurement flip");
    assert!(error.checks.len() == 3, "measurement on control flips 3 checks");

    let error = &library.error_model_types[1].errors[0];
    assert!(error.tag == "data qubit flip");
    assert!(error.checks.len() == 1);
    let error = &library.error_model_types[1].errors[1];
    assert!(error.tag == "measurement flip");
    assert!(error.checks.len() == 2, "measurement on target only flips 2 checks");

    let error = &library.error_model_types[2].errors[0];
    assert!(error.tag == "control data qubit flip");
    assert!(error.checks.len() == 2);
    assert!(error.checks[0].remote_check_model.is_some());
    let error = &library.error_model_types[2].errors[1];
    assert!(error.tag == "target data qubit flip");
    assert!(error.checks.len() == 1);
    assert!(error.checks[0].remote_check_model.is_some());

    let error = &library.error_model_types[3].errors[0];
    assert!(error.tag == "data measurement flip");
    assert!(error.checks.len() == 2, "the measurement is used in both checks");
    assert!(error.checks[0].remote_check_model.is_none());
    assert!(error.checks[1].remote_check_model.is_none());

    let error = &library.error_model_types[4].errors[0];
    assert!(error.tag == "data measurement flip");
    assert!(error.checks.len() == 2, "the measurement is used in both checks");
    assert!(error.checks[0].remote_check_model.is_none());
    assert!(error.checks[1].remote_check_model.is_none());
}

#[tokio::test]
async fn test_repetition_code_jit_self_two_cnot() {
    // cargo test test_repetition_code_jit_self_two_cnot -- --nocapture
    let mut jit_library = rep_code_jit_library();
    jit_library.program = vec![
        jit::JitInstruction {
            gadget: Some(bin::Gadget {
                gtype: 1,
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
                gtype: 4,
                connectors: vec![
                    bin::gadget::Connector { gid: 1, port: 0 },
                    bin::gadget::Connector { gid: 2, port: 0 },
                ],
                ..Default::default()
            }),
            ..Default::default()
        },
        jit::JitInstruction {
            gadget: Some(bin::Gadget {
                gtype: 4,
                connectors: vec![
                    bin::gadget::Connector { gid: 3, port: 0 },
                    bin::gadget::Connector { gid: 3, port: 1 },
                ],
                ..Default::default()
            }),
            ..Default::default()
        },
        jit::JitInstruction {
            gadget: Some(bin::Gadget {
                gtype: 2,
                connectors: vec![bin::gadget::Connector { gid: 4, port: 0 }],
                ..Default::default()
            }),
            ..Default::default()
        },
        jit::JitInstruction {
            gadget: Some(bin::Gadget {
                gtype: 2,
                connectors: vec![bin::gadget::Connector { gid: 4, port: 1 }],
                ..Default::default()
            }),
            ..Default::default()
        },
    ];

    let library = static_jit_compile(jit_library).await;

    assert!(
        library.check_model_types[2].checks.is_empty(),
        "transversalt CNOT doesn't have internel checks"
    );
    assert!(
        library.check_model_types[3].checks.is_empty(),
        "transversalt CNOT doesn't have internel checks"
    );
    assert!(
        library.check_model_types[4].checks.len() == 2,
        "measure_z on control qubit should have 2 checks"
    );
    assert!(
        library.check_model_types[4].checks[0].measurements.len() == 3,
        "two CNOTs will cancel out each other and thus the check is on 3 measurements only"
    );
    assert!(
        library.check_model_types[5].checks.len() == 2,
        "measure_z on target qubit should have 2 checks"
    );
    assert!(
        library.check_model_types[5].checks[0].measurements.len() == 3,
        "two CNOTs will cancel out each other and thus the check is on 3 measurements only"
    );

    let error = &library.error_model_types[0].errors[0];
    assert!(error.tag == "data qubit flip");
    assert!(error.checks.len() == 1);
    assert!(error.checks[0].remote_check_model.is_none());
    let error = &library.error_model_types[0].errors[1];
    assert!(error.tag == "measurement flip");
    assert!(error.checks.len() == 2, "CNOTs cancel out, measurement only flips 2 checks");

    let error = &library.error_model_types[1].errors[0];
    assert!(error.tag == "data qubit flip");
    assert!(error.checks.len() == 1);
    let error = &library.error_model_types[1].errors[1];
    assert!(error.tag == "measurement flip");
    assert!(error.checks.len() == 2, "measurement on target only flips 2 checks");

    let error = &library.error_model_types[2].errors[0];
    assert!(error.tag == "control data qubit flip");
    assert!(error.checks.len() == 1);
    assert!(error.checks[0].remote_check_model.is_some());
    assert!(
        library.error_model_types[2].remote_check_models[error.checks[0].remote_check_model.unwrap() as usize].absolute_cid
            == Some(5)
    );
    let error = &library.error_model_types[2].errors[1];
    assert!(error.tag == "target data qubit flip");
    assert!(error.checks.len() == 1);
    assert!(error.checks[0].remote_check_model.is_some());
    assert!(
        library.error_model_types[2].remote_check_models[error.checks[0].remote_check_model.unwrap() as usize].absolute_cid
            == Some(6)
    );

    let error = &library.error_model_types[3].errors[0];
    assert!(error.tag == "control data qubit flip");
    assert!(error.checks.len() == 2, "error in between two CNOT will trigger both checks");
    assert!(error.checks[0].remote_check_model.is_some());
    assert!(error.checks[1].remote_check_model.is_some());
    let error = &library.error_model_types[3].errors[1];
    assert!(error.tag == "target data qubit flip");
    assert!(error.checks.len() == 1);
    assert!(error.checks[0].remote_check_model.is_some());

    let error = &library.error_model_types[4].errors[0];
    assert!(error.tag == "data measurement flip");
    assert!(error.checks.len() == 2, "the measurement is used in both checks");
    assert!(error.checks[0].remote_check_model.is_none());
    assert!(error.checks[1].remote_check_model.is_none());

    let error = &library.error_model_types[5].errors[0];
    assert!(error.tag == "data measurement flip");
    assert!(error.checks.len() == 2, "the measurement is used in both checks");
    assert!(error.checks[0].remote_check_model.is_none());
    assert!(error.checks[1].remote_check_model.is_none());
}

/// Test that error model futures are blocked until all output ports are connected
/// to gadgets with syndrome extraction (idle or measurement gadgets).
#[tokio::test]
async fn test_error_model_blocking_until_syndrome_extraction() {
    // cargo test test_error_model_blocking_until_syndrome_extraction -- --nocapture
    use deq_runtime::jit::jit_compiler::JitCompiler;
    use futures_util::FutureExt;
    use std::pin::pin;
    use std::time::Duration;

    let jit_library = rep_code_jit_library();
    let compiler = JitCompiler::new();
    compiler.load_library(jit_library).await;

    // Prepare two logical qubits (gid 1 and 2)
    let (_, _, _, error_model_future_1) = compiler
        .compile(
            jit::JitInstruction {
                gadget: Some(bin::Gadget {
                    gtype: 1,
                    ..Default::default()
                }),
                ..Default::default()
            },
            CancellationToken::new(),
        )
        .await;

    let (_, _, _, error_model_future_2) = compiler
        .compile(
            jit::JitInstruction {
                gadget: Some(bin::Gadget {
                    gtype: 1,
                    ..Default::default()
                }),
                ..Default::default()
            },
            CancellationToken::new(),
        )
        .await;

    // Apply CNOT between them (gid 3)
    let (cnot_gadget, _, _, error_model_future_cnot) = compiler
        .compile(
            jit::JitInstruction {
                gadget: Some(bin::Gadget {
                    gtype: 4,
                    connectors: vec![
                        bin::gadget::Connector { gid: 1, port: 0 },
                        bin::gadget::Connector { gid: 2, port: 0 },
                    ],
                    ..Default::default()
                }),
                ..Default::default()
            },
            CancellationToken::new(),
        )
        .await;

    let cnot_gid = cnot_gadget.gid;

    // Pin the futures so we can poll them multiple times with select!
    let mut future_1 = pin!(error_model_future_1);
    let mut future_2 = pin!(error_model_future_2);
    let mut future_cnot = pin!(error_model_future_cnot);

    assert!(future_1.as_mut().now_or_never().is_none());
    assert!(future_2.as_mut().now_or_never().is_none());
    assert!(future_cnot.as_mut().now_or_never().is_none());

    // Add idle gates on both logical qubits (gid 4 and 5)
    let (idle_gadget_1, _, _, error_model_future_idle_1) = compiler
        .compile(
            jit::JitInstruction {
                gadget: Some(bin::Gadget {
                    gtype: 3,
                    connectors: vec![bin::gadget::Connector { gid: cnot_gid, port: 0 }],
                    ..Default::default()
                }),
                ..Default::default()
            },
            CancellationToken::new(),
        )
        .await;

    let (idle_gadget_2, _, _, error_model_future_idle_2) = compiler
        .compile(
            jit::JitInstruction {
                gadget: Some(bin::Gadget {
                    gtype: 3,
                    connectors: vec![bin::gadget::Connector { gid: cnot_gid, port: 1 }],
                    ..Default::default()
                }),
                ..Default::default()
            },
            CancellationToken::new(),
        )
        .await;

    let idle_gid_1 = idle_gadget_1.gid;
    let idle_gid_2 = idle_gadget_2.gid;

    // Pin idle futures
    let mut future_idle_1 = pin!(error_model_future_idle_1);
    let mut future_idle_2 = pin!(error_model_future_idle_2);

    // CHECK 2: Now CNOT and prepare futures should be ready (idle gates have syndrome extraction)
    // But idle futures should still be blocked (their outputs are not connected)
    // We use join! to run CNOT and prepare futures concurrently (they depend on each other)
    let ready_futures = futures_util::future::join3(&mut future_1, &mut future_2, &mut future_cnot);
    let ready_result = tokio::time::timeout(Duration::from_secs(30), ready_futures).await;
    assert!(
        ready_result.is_ok(),
        "prepare and CNOT error models should be ready after idle gates are added"
    );
    let (result_1, result_2, result_cnot) = ready_result.unwrap();

    // Verify the CNOT error model
    let (error_model_type_cnot, _) = result_cnot;
    assert_eq!(error_model_type_cnot.errors.len(), 2);
    assert_eq!(error_model_type_cnot.errors[0].tag, "control data qubit flip");
    assert_eq!(error_model_type_cnot.errors[1].tag, "target data qubit flip");

    // Verify prepare_1 error model
    let (error_model_type_1, _) = result_1;
    assert_eq!(error_model_type_1.errors.len(), 2);

    // Verify prepare_2 error model
    let (error_model_type_2, _) = result_2;
    assert_eq!(error_model_type_2.errors.len(), 2);

    assert!(future_idle_1.as_mut().now_or_never().is_none());
    assert!(future_idle_2.as_mut().now_or_never().is_none());

    // Add measurement gates to complete the circuit
    let (_, _, _, error_model_future_measure_1) = compiler
        .compile(
            jit::JitInstruction {
                gadget: Some(bin::Gadget {
                    gtype: 2,
                    connectors: vec![bin::gadget::Connector {
                        gid: idle_gid_1,
                        port: 0,
                    }],
                    ..Default::default()
                }),
                ..Default::default()
            },
            CancellationToken::new(),
        )
        .await;

    let (_, _, _, error_model_future_measure_2) = compiler
        .compile(
            jit::JitInstruction {
                gadget: Some(bin::Gadget {
                    gtype: 2,
                    connectors: vec![bin::gadget::Connector {
                        gid: idle_gid_2,
                        port: 0,
                    }],
                    ..Default::default()
                }),
                ..Default::default()
            },
            CancellationToken::new(),
        )
        .await;

    // CHECK 3: Now idle futures should be ready
    let result_idle_1 = tokio::time::timeout(Duration::from_secs(30), &mut future_idle_1).await;
    assert!(
        result_idle_1.is_ok(),
        "idle_1 error model should be ready after measurement is added"
    );

    let result_idle_2 = tokio::time::timeout(Duration::from_secs(30), &mut future_idle_2).await;
    assert!(
        result_idle_2.is_ok(),
        "idle_2 error model should be ready after measurement is added"
    );

    // CHECK 4: Measurement futures should complete immediately (no output ports)
    let all_measure_futures = vec![error_model_future_measure_1, error_model_future_measure_2];
    let measure_results = tokio::time::timeout(Duration::from_secs(30), futures_util::future::join_all(all_measure_futures))
        .await
        .expect("Measurement error models should be immediately ready");

    // Verify measurement error models
    let (error_model_type_measure_1, _) = &measure_results[0];
    assert_eq!(error_model_type_measure_1.errors.len(), 1);
    assert_eq!(error_model_type_measure_1.errors[0].tag, "data measurement flip");

    let (error_model_type_measure_2, _) = &measure_results[1];
    assert_eq!(error_model_type_measure_2.errors.len(), 1);
    assert_eq!(error_model_type_measure_2.errors[0].tag, "data measurement flip");
}

/// Test that error model future is blocked when outputs are not connected.
/// This test verifies blocking by showing that join_all times out when
/// output ports are not connected.
#[tokio::test]
async fn test_error_model_blocked_without_output_connection() {
    // cargo test test_error_model_blocked_without_output_connection -- --nocapture
    use deq_runtime::jit::jit_compiler::JitCompiler;
    use futures_util::FutureExt;

    let jit_library = rep_code_jit_library();
    let compiler = JitCompiler::new();
    compiler.load_library(jit_library).await;

    // Prepare a logical qubit (gid 1)
    let (_, _, _, error_model_future_1) = compiler
        .compile(
            jit::JitInstruction {
                gadget: Some(bin::Gadget {
                    gtype: 1,
                    ..Default::default()
                }),
                ..Default::default()
            },
            CancellationToken::new(),
        )
        .await;

    assert!(error_model_future_1.now_or_never().is_none());
}

/// Test that connecting output to measurement gadget unblocks the error model.
#[tokio::test]
async fn test_error_model_unblocked_with_measurement() {
    // cargo test test_error_model_unblocked_with_measurement -- --nocapture
    use deq_runtime::jit::jit_compiler::JitCompiler;
    use std::time::Duration;

    let jit_library = rep_code_jit_library();
    let compiler = JitCompiler::new();
    compiler.load_library(jit_library).await;

    // Prepare a logical qubit (gid 1)
    let (_, _, _, error_model_future_1) = compiler
        .compile(
            jit::JitInstruction {
                gadget: Some(bin::Gadget {
                    gtype: 1,
                    ..Default::default()
                }),
                ..Default::default()
            },
            CancellationToken::new(),
        )
        .await;

    // Connect output to measurement gadget (gid 2)
    let (_, _, _, error_model_future_measure) = compiler
        .compile(
            jit::JitInstruction {
                gadget: Some(bin::Gadget {
                    gtype: 2,
                    connectors: vec![bin::gadget::Connector { gid: 1, port: 0 }],
                    ..Default::default()
                }),
                ..Default::default()
            },
            CancellationToken::new(),
        )
        .await;

    // Now both error model futures should complete
    let results = tokio::time::timeout(
        Duration::from_secs(30),
        futures_util::future::join_all(vec![error_model_future_1, error_model_future_measure]),
    )
    .await
    .expect("Error model futures should complete when connected to measurement");

    // Verify the prepare error model
    let (error_model_type_1, _) = &results[0];
    assert_eq!(error_model_type_1.errors.len(), 2);

    // Verify the measurement error model
    let (error_model_type_measure, _) = &results[1];
    assert_eq!(error_model_type_measure.errors.len(), 1);
    assert_eq!(error_model_type_measure.errors[0].tag, "data measurement flip");
}
