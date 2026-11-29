use super::*;
use crate::decoder::DecoderType;
use crate::misc::bit_matrix::{append_bit, zeros};
use crate::misc::bit_vector::{from_sparse_indices, get_bit};

#[allow(
    clippy::too_many_lines,
    reason = "Self-contained chain fixture includes both frame and detector propagation."
)]
fn library() -> bin::Library {
    chain(3)
}

/// A chain of `count` gadgets, each with one measurement, readout, and check.
#[allow(
    clippy::too_many_lines,
    reason = "Self-contained chain fixture includes both frame and detector propagation."
)]
pub(crate) fn chain(count: u64) -> bin::Library {
    let mut copy = zeros(1, 2);
    append_bit(&mut copy, 0, 0);
    let common = bin::GadgetType {
        gtype: 1,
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
        correction_propagation: Some(copy.clone()),
        readout_propagation: Some(copy),
        logical_correction: Some(zeros(1, 1)),
        physical_correction: Some(zeros(1, 1)),
        ..Default::default()
    };
    let first = bin::GadgetType {
        gtype: 2,
        inputs: vec![],
        correction_propagation: Some(zeros(1, 1)),
        readout_propagation: Some(zeros(1, 1)),
        ..common.clone()
    };
    let mut library = bin::Library {
        port_types: vec![bin::PortType {
            ptype: 1,
            observables: vec![bin::port_type::Observable::default()],
            ..Default::default()
        }],
        gadget_types: vec![common, first],
        check_model_types: vec![
            bin::CheckModelType {
                ctype: 1,
                remote_gadgets: vec![bin::check_model_type::RemoteGadget {
                    port: Some(bin::check_model_type::remote_gadget::Port::Input(0)),
                    ..Default::default()
                }],
                checks: vec![bin::check_model_type::Check {
                    measurements: vec![
                        bin::check_model_type::RemoteMeasurement {
                            measurement_index: 0,
                            ..Default::default()
                        },
                        bin::check_model_type::RemoteMeasurement {
                            remote_gadget: Some(0),
                            measurement_index: 0,
                        },
                    ],
                    ..Default::default()
                }],
                ..Default::default()
            },
            bin::CheckModelType {
                ctype: 2,
                checks: vec![bin::check_model_type::Check {
                    measurements: vec![bin::check_model_type::RemoteMeasurement::default()],
                    ..Default::default()
                }],
                ..Default::default()
            },
        ],
        error_model_types: vec![bin::ErrorModelType {
            etype: 1,
            errors: vec![bin::error_model_type::Error {
                checks: vec![bin::error_model_type::RemoteCheck::default()],
                probability: 0.01,
                residual: vec![0],
                readout_flips: vec![0],
                ..Default::default()
            }],
            ..Default::default()
        }],
        ..Default::default()
    };
    for gid in 1..=count {
        library.program.extend([
            bin::Instruction {
                create: Some(bin::instruction::Create::Gadget(bin::Gadget {
                    gid,
                    gtype: if gid == 1 { 2 } else { 1 },
                    connectors: if gid == 1 {
                        vec![]
                    } else {
                        vec![bin::gadget::Connector { gid: gid - 1, port: 0 }]
                    },
                    ..Default::default()
                })),
            },
            bin::Instruction {
                create: Some(bin::instruction::Create::CheckModel(bin::CheckModel {
                    gid,
                    cid: gid,
                    ctype: if gid == 1 { 2 } else { 1 },
                    ..Default::default()
                })),
            },
            bin::Instruction {
                create: Some(bin::instruction::Create::ErrorModel(bin::ErrorModel {
                    eid: gid,
                    cid: gid,
                    etype: 1,
                    ..Default::default()
                })),
            },
        ]);
    }
    library
}

pub(crate) fn coordinator() -> CompiledWindowCoordinator {
    coordinator_waiting("park")
}

fn coordinator_waiting(wait: &str) -> CompiledWindowCoordinator {
    CompiledWindowCoordinator::new(
        serde_json::json!({"worker_threads": 2, "batch_size": 2, "cpus": "inherit", "wait": wait}),
        DecoderType::BlackBoxMwpm.create(serde_json::json!({"parallel": 2})),
    )
}

/// Start a shot, deliver `outcomes` in one batch, and collect every gadget's readouts in order.
pub(crate) async fn run_shot(
    coordinator: &CompiledWindowCoordinator,
    outcomes: BitVector,
    through: Option<usize>,
) -> Result<Vec<coordinator::Readouts>, String> {
    coordinator
        .reset(Request::new(coordinator::ResetRequest::default()))
        .await
        .map_err(|status| status.message().to_string())?;
    let receiver = coordinator
        .subscribe_readouts()
        .map_err(|status| status.message().to_string())?;
    let collected = tokio::task::spawn_blocking(move || receiver.into_iter().collect::<Result<Vec<_>, _>>());
    coordinator
        .ingest(
            coordinator::Outcomes {
                outcomes: Some(outcomes),
                ..Default::default()
            },
            through,
        )
        .await
        .map_err(|status| status.message().to_string())?;
    let mut readouts = collected.await.unwrap()?;
    readouts.sort_by_key(|readout| readout.gid);
    Ok(readouts)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn preceding_corrections_adjust_future_windows_without_mutating_original_syndromes() {
    let mut input = library();
    for kind in &mut input.gadget_types {
        kind.readouts[0].measurement_indices.clear();
        kind.readout_propagation = Some(zeros(1, kind.inputs.len() + 1));
    }
    for kind in &mut input.check_model_types {
        kind.remote_gadgets.clear();
        kind.checks[0].measurements = vec![bin::check_model_type::RemoteMeasurement::default()];
    }
    let error_type = &mut input.error_model_types[0];
    error_type.remote_check_models.push(bin::error_model_type::RemoteCheckModel {
        port: Some(bin::error_model_type::remote_check_model::Port::Output(0)),
        ..Default::default()
    });
    error_type.errors[0].checks.push(bin::error_model_type::RemoteCheck {
        remote_check_model: Some(0),
        check_index: 0,
    });
    error_type.errors[0].residual.clear();
    error_type.errors[0].readout_flips.clear();
    let mut terminal = error_type.clone();
    terminal.etype = 2;
    terminal.remote_check_models.clear();
    terminal.errors[0].checks.truncate(1);
    input.error_model_types.push(terminal);
    input.program.last_mut().unwrap().create = Some(bin::instruction::Create::ErrorModel(bin::ErrorModel {
        eid: 3,
        cid: 3,
        etype: 2,
        ..Default::default()
    }));
    for wait in ["park", "spin"] {
        check_preceding_corrections(coordinator_waiting(wait), input.clone()).await;
    }
}

async fn check_preceding_corrections(coordinator: CompiledWindowCoordinator, input: bin::Library) {
    coordinator.load_library(Request::new(input)).await.unwrap();
    for fault in 0..3 {
        let mut syndrome = vec![fault];
        if fault < 2 {
            syndrome.push(fault + 1);
        }
        let result = run_shot(&coordinator, from_sparse_indices(3, &syndrome), Some(3))
            .await
            .unwrap();
        for (gid, readout) in result.iter().enumerate() {
            assert_eq!(readout.correction_count, u64::from(u64::try_from(gid).unwrap() == fault));
            assert_eq!(
                readout.syndrome_count,
                u64::from(syndrome.contains(&u64::try_from(gid).unwrap()))
            );
        }
    }
    coordinator.cancel_pending().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn reset_cancels_a_running_shot_and_isolates_its_queued_work() {
    let coordinator = Arc::new(coordinator());
    coordinator.load_library(Request::new(library())).await.unwrap();
    coordinator
        .reset(Request::new(coordinator::ResetRequest::default()))
        .await
        .unwrap();
    let old = coordinator.subscribe_readouts().unwrap();
    let mut releases = Vec::new();
    for _ in 0..2 {
        let (started, ready) = tokio::sync::oneshot::channel();
        let (release, blocked) = std::sync::mpsc::channel();
        coordinator.pool.spawn(move || {
            started.send(()).unwrap();
            blocked.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
        });
        ready.await.unwrap();
        releases.push(release);
    }
    coordinator
        .ingest(
            coordinator::Outcomes {
                outcomes: Some(from_sparse_indices(3, &[0, 1, 2])),
                ..Default::default()
            },
            Some(3),
        )
        .await
        .unwrap();
    let reset = tokio::spawn({
        let coordinator = Arc::clone(&coordinator);
        async move { coordinator.reset(Request::new(coordinator::ResetRequest::default())).await }
    });
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    for release in releases {
        release.send(()).unwrap();
    }
    reset.await.unwrap().unwrap();
    assert!(old.into_iter().any(|message| message.is_err()));
    let result = run_shot(&coordinator, from_sparse_indices(3, &[]), Some(3)).await.unwrap();
    assert!(
        result
            .iter()
            .all(|value| value.syndrome_count == 0 && value.correction_count == 0)
    );
    coordinator.cancel_pending().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn immutable_frames_correct_each_single_fault_and_reset_without_recompilation() {
    let coordinator = coordinator();
    coordinator.load_library(Request::new(library())).await.unwrap();
    for fault in [None, Some(0), Some(1), Some(2)] {
        let indices: Vec<_> = fault.map_or_else(Vec::new, |index| (index..3).collect());
        let response = run_shot(&coordinator, from_sparse_indices(3, &indices), Some(3))
            .await
            .unwrap();
        assert_eq!(response.len(), 3);
        for readout in &response {
            assert!(!get_bit(readout.readouts.as_ref().unwrap(), 0));
        }
        assert_eq!(
            response.iter().map(|value| value.correction_count).sum::<u64>(),
            u64::from(fault.is_some())
        );
        assert!(
            coordinator
                .ingest(
                    coordinator::Outcomes {
                        outcomes: Some(BitVector::default()),
                        ..Default::default()
                    },
                    Some(3),
                )
                .await
                .is_err()
        );
    }
    coordinator.cancel_pending().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn readouts_stream_before_the_program_completes_and_reset_ends_them() {
    let coordinator = coordinator();
    assert!(coordinator.subscribe_readouts().is_err());
    let mut input = library();
    let initial = &mut input.gadget_types[1];
    append_bit(initial.correction_propagation.as_mut().unwrap(), 0, 0);
    append_bit(initial.readout_propagation.as_mut().unwrap(), 0, 0);
    coordinator.load_library(Request::new(input)).await.unwrap();
    coordinator
        .reset(Request::new(coordinator::ResetRequest::default()))
        .await
        .unwrap();
    let receiver = coordinator.subscribe_readouts().unwrap();
    assert!(coordinator.subscribe_readouts().is_err());
    coordinator
        .ingest(
            coordinator::Outcomes {
                outcomes: Some(from_sparse_indices(1, &[])),
                ..Default::default()
            },
            Some(1),
        )
        .await
        .unwrap();
    let first = receiver.recv_timeout(std::time::Duration::from_secs(2)).unwrap().unwrap();
    assert_eq!(first.gid, 1);
    assert!(get_bit(first.readouts.as_ref().unwrap(), 0));
    assert!(receiver.recv_timeout(std::time::Duration::from_millis(50)).is_err());
    coordinator
        .ingest(
            coordinator::Outcomes {
                outcomes: Some(from_sparse_indices(2, &[])),
                ..Default::default()
            },
            Some(3),
        )
        .await
        .unwrap();
    let rest: Vec<_> = receiver.into_iter().map(Result::unwrap).collect();
    assert_eq!(rest.len(), 2);
    for readout in rest {
        assert!(get_bit(readout.readouts.as_ref().unwrap(), 0));
    }
    coordinator
        .reset(Request::new(coordinator::ResetRequest::default()))
        .await
        .unwrap();
    let unfinished = coordinator.subscribe_readouts().unwrap();
    coordinator.cancel_pending().await;
    assert!(unfinished.into_iter().all(|message| message.is_err()));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn partial_input_does_not_wait_for_future_inputs_and_invalid_features_do_not_advance_it() {
    let coordinator = coordinator();
    coordinator.load_library(Request::new(library())).await.unwrap();
    coordinator
        .reset(Request::new(coordinator::ResetRequest::default()))
        .await
        .unwrap();
    assert!(
        coordinator
            .ingest(
                coordinator::Outcomes {
                    outcomes: Some(from_sparse_indices(1, &[])),
                    loss_mask: Some(from_sparse_indices(1, &[])),
                    ..Default::default()
                },
                Some(1)
            )
            .await
            .is_err()
    );
    let first = tokio::time::timeout(
        std::time::Duration::from_secs(2),
        coordinator.ingest(
            coordinator::Outcomes {
                outcomes: Some(from_sparse_indices(1, &[])),
                ..Default::default()
            },
            Some(1),
        ),
    )
    .await
    .unwrap()
    .unwrap();
    assert!(first.is_empty());
    let result = run_shot(&coordinator, from_sparse_indices(3, &[]), None).await.unwrap();
    assert_eq!(result.iter().map(|value| value.gid).collect::<Vec<_>>(), vec![1, 2, 3]);
    coordinator.cancel_pending().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unsupported_models_and_invalid_bindings_fail_when_loaded() {
    let mut loss = library();
    loss.gadget_types[0].loss_model = Some(bin::gadget_type::LossModel::default());
    let mut probability = library();
    probability.error_model_types[0].errors[0].probability = 0.6;
    let mut bad_reference = library();
    bad_reference.check_model_types[0].checks[0].measurements[1].remote_gadget = Some(3);
    let mut cycle = library();
    cycle.check_model_types[0].remote_gadgets[0].previous_remote_gadget = Some(0);
    for input in [loss, probability, bad_reference, cycle] {
        assert!(coordinator().load_library(Request::new(input)).await.is_err());
    }
}

#[test]
fn repeated_error_effects_do_not_expand_instance_binding_storage() {
    let mut input = library();
    let error = input.error_model_types[0].errors[0].clone();
    input.error_model_types[0].errors = vec![error; 4096];
    for (length, capacity) in stream::error_supports(input, 3).unwrap() {
        assert_eq!(length, 1);
        assert!(capacity <= 4);
    }
}

#[test]
fn inline_frame_maps_match_existing_sparse_matrix_and_modifier_semantics() {
    use binar::{BitVec, Bitwise};
    for rows in [0, 1, 50, 106, 128] {
        for columns in [0, 1, 51, 107, 128] {
            let mut source = zeros(rows, columns);
            for row in 0..rows {
                for column in 0..columns {
                    if (row * 17 + column) % 29 == 0 {
                        append_bit(&mut source, row, column);
                        source.i.push(u64::try_from(row).unwrap());
                        source.j.push(u64::try_from(column).unwrap());
                    }
                }
            }
            let input = (0..columns).fold(0_u128, |input, bit| input | (u128::from(bit % 3 == 0) << bit));
            let vector: BitVec = (0..columns).map(|bit| input & (1_u128 << bit) != 0).collect();
            let dense = crate::misc::bit_matrix::sparse_to_dense(&source);
            let expected = &dense * &vector.as_view();
            let actual = frame::LinearMap::compile(Some(&source), None, rows, columns)
                .unwrap()
                .apply(input);
            for bit in 0..rows {
                assert_eq!(expected.index(bit), actual & (1_u128 << bit) != 0);
            }
            let modifier = bin::BitMatrixModifier {
                toggle: Some(source.clone()),
                overwrite: None,
            };
            assert_eq!(
                frame::LinearMap::compile(Some(&source), Some(&modifier), rows, columns)
                    .unwrap()
                    .apply(input),
                0
            );
        }
    }
}

#[test]
fn chunked_publication_matches_every_alignment() {
    use std::sync::atomic::{AtomicU8, Ordering};
    let bits: Vec<bool> = (0..97_usize).map(|index| (index * 37 + index / 5) % 3 == 0).collect();
    for first in 0..=bits.len() {
        for second in 0..=bits.len() - first {
            let raw: Vec<AtomicU8> = (0..=bits.len().div_ceil(8)).map(|_| AtomicU8::new(0)).collect();
            let mut start = 0;
            for length in [first, second, bits.len() - first - second] {
                let chunk = &bits[start..start + length];
                let mut packed = crate::util::BitVector {
                    size: u64::try_from(length).unwrap(),
                    data: crate::misc::bit_vector::pack_bits(chunk),
                };
                if let Some(last) = packed.data.last_mut() {
                    *last |= !(u8::MAX << ((8 - length % 8) % 8));
                }
                super::runtime::publish_bits(&raw, start, &packed);
                start += length;
            }
            for (index, &bit) in bits.iter().enumerate() {
                assert_eq!(raw[index / 8].load(Ordering::Relaxed) & (0x80 >> (index % 8)) != 0, bit);
            }
            assert!(
                (bits.len()..raw.len() * 8).all(|index| raw[index / 8].load(Ordering::Relaxed) & (0x80 >> (index % 8)) == 0)
            );
        }
    }
}

pub(crate) fn streaming_coordinator(program: &std::path::Path) -> CompiledWindowCoordinator {
    CompiledWindowCoordinator::new(
        serde_json::json!({
            "worker_threads": 2,
            "cpus": "inherit",
            "batch_size": 2,
            "max_templates": 16,
            "program": program,
            "lookahead": 2,
            "slots": 32,
            "ring_bits": 128,
            "prefill": 8,
        }),
        DecoderType::BlackBoxMwpm.create(serde_json::json!({"parallel": 2})),
    )
}

fn streamed_outcomes(outcomes: &BitVector, start: u64, end: u64) -> coordinator::Outcomes {
    coordinator::Outcomes {
        outcomes: Some(crate::misc::bit_vector::slice(
            outcomes,
            usize::try_from(start).unwrap(),
            usize::try_from(end - start).unwrap(),
        )),
        ..Default::default()
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn file_programs_in_small_batches_match_a_loaded_library_through_ring_wraparound() {
    use prost::Message;
    const COUNT: u64 = 300;
    let indices: Vec<u64> = (0..COUNT).filter(|index| (index * 7 + index / 3) % 11 < 3).collect();
    let outcomes = from_sparse_indices(COUNT, &indices);
    let loaded = coordinator();
    loaded.load_library(Request::new(chain(COUNT))).await.unwrap();
    let expected = run_shot(&loaded, outcomes.clone(), None).await.unwrap();
    loaded.cancel_pending().await;
    assert_eq!(expected.len(), usize::try_from(COUNT).unwrap());
    assert!(expected.iter().any(|readout| readout.correction_count > 0));

    let directory = tempfile::tempdir().unwrap();
    let program = directory.path().join("program.deq.bin");
    std::fs::write(&program, chain(COUNT).encode_to_vec()).unwrap();
    let streamed = streaming_coordinator(&program);
    assert!(streamed.load_library(Request::new(chain(COUNT))).await.is_err());
    for _shot in 0..2 {
        streamed
            .reset(Request::new(coordinator::ResetRequest::default()))
            .await
            .unwrap();
        let receiver = streamed.subscribe_readouts().unwrap();
        let collected = tokio::task::spawn_blocking(move || receiver.into_iter().collect::<Result<Vec<_>, _>>());
        for start in (0..COUNT).step_by(7) {
            let end = (start + 7).min(COUNT);
            let readouts = streamed
                .ingest(streamed_outcomes(&outcomes, start, end), Some(usize::try_from(end).unwrap()))
                .await
                .unwrap();
            assert!(readouts.is_empty());
        }
        let mut readouts = collected.await.unwrap().unwrap();
        readouts.sort_by_key(|readout| readout.gid);
        assert_eq!(readouts, expected);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn inputs_must_carry_their_gadgets_measurements() {
    use prost::Message;
    let directory = tempfile::tempdir().unwrap();
    let program = directory.path().join("program.deq.bin");
    std::fs::write(&program, chain(20).encode_to_vec()).unwrap();
    let streamed = streaming_coordinator(&program);
    assert!(
        streamed
            .ingest(streamed_outcomes(&BitVector::default(), 0, 0), Some(0))
            .await
            .is_err()
    );
    streamed
        .reset(Request::new(coordinator::ResetRequest::default()))
        .await
        .unwrap();
    let receiver = streamed.subscribe_readouts().unwrap();
    let outcomes = from_sparse_indices(20, &[]);
    streamed.ingest(streamed_outcomes(&outcomes, 0, 3), Some(4)).await.unwrap();
    let error = tokio::task::spawn_blocking(move || receiver.into_iter().find_map(Result::err))
        .await
        .unwrap()
        .unwrap();
    assert!(error.contains("carries 3 measurements"), "{error}");

    let loaded = coordinator();
    loaded.load_library(Request::new(chain(20))).await.unwrap();
    let error = run_shot(&loaded, from_sparse_indices(21, &[]), None).await.unwrap_err();
    assert!(error.contains("carry 21 measurements, but the program has 20"), "{error}");
}
