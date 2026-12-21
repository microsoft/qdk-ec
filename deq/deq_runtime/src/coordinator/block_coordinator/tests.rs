use super::*;
use crate::decoder::DecoderType;
use crate::misc::bit_matrix::{append_bit, zeros};
use crate::misc::bit_vector::{from_sparse_indices, get_bit};
use crate::util::BitVector;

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

pub(crate) fn coordinator() -> BlockCoordinator {
    coordinator_waiting(0)
}

/// Few slots, which still hold a whole program of a few hundred gadgets.
pub(crate) fn small_config(idle_spin_us: u64) -> serde_json::Value {
    serde_json::json!({
        "worker_threads": 2, "cpus": "inherit", "idle_spin_us": idle_spin_us,
        "slots": 1024,
    })
}

fn coordinator_waiting(idle_spin_us: u64) -> BlockCoordinator {
    BlockCoordinator::new(
        small_config(idle_spin_us),
        DecoderType::BlackBoxMwpm.create(serde_json::json!({"parallel": 2})),
    )
}

/// The types of `library`, without its program.
pub(crate) fn types(library: &bin::Library) -> bin::Library {
    bin::Library {
        program: Vec::new(),
        ..library.clone()
    }
}

/// Each gadget's decode request, splitting `outcomes` by measurement count.
pub(crate) fn gadget_outcomes(library: &bin::Library, outcomes: &BitVector) -> Vec<coordinator::Outcomes> {
    let counts: hashbrown::HashMap<u64, usize> = library
        .gadget_types
        .iter()
        .map(|kind| (kind.gtype, kind.measurements.len()))
        .collect();
    let mut start = 0;
    library
        .program
        .iter()
        .filter_map(|instruction| match &instruction.create {
            Some(bin::instruction::Create::Gadget(gadget)) => Some(gadget),
            _ => None,
        })
        .map(|gadget| {
            let length = counts[&gadget.gtype];
            let bits = if length == 0 {
                BitVector::default()
            } else {
                crate::misc::bit_vector::slice(outcomes, start, length)
            };
            start += length;
            coordinator::Outcomes {
                gid: gadget.gid,
                outcomes: Some(bits),
                ..Default::default()
            }
        })
        .collect()
}

/// Execute `library`'s whole program in a new shot.
async fn execute_all(coordinator: &BlockCoordinator, library: &bin::Library) -> Result<(), Status> {
    coordinator.reset(Request::new(coordinator::ResetRequest::default())).await?;
    coordinator
        .execute_batch(Request::new(coordinator::InstructionBatch {
            instructions: library.program.clone(),
        }))
        .await?;
    Ok(())
}

/// Collect a `DecodeBatch` response in gadget order.
async fn collect(stream: coordinator::ReadoutStream) -> Result<Vec<coordinator::Readouts>, String> {
    use futures_util::TryStreamExt as _;
    let mut readouts: Vec<_> = stream
        .try_collect()
        .await
        .map_err(|status: Status| status.message().to_string())?;
    readouts.sort_by_key(|readout| readout.gid);
    Ok(readouts)
}

/// Start a shot of `library`, execute its program, decode every gadget in one
/// batch, and return their readouts in gadget order.
pub(crate) async fn run_shot(
    coordinator: &BlockCoordinator,
    library: &bin::Library,
    outcomes: &BitVector,
) -> Result<Vec<coordinator::Readouts>, String> {
    execute_all(coordinator, library)
        .await
        .map_err(|status| status.message().to_string())?;
    let stream = coordinator
        .decode_batch(Request::new(coordinator::OutcomesBatch {
            outcomes: gadget_outcomes(library, outcomes),
        }))
        .await
        .map_err(|status| status.message().to_string())?
        .into_inner();
    collect(stream).await
}

/// Start a shot of `library` and stream it in chunks of `chunk` gadgets, as a
/// timed client does: each chunk is executed and decoded once the readouts of
/// the chunk two before it arrived, so at most two chunks are in flight.
async fn run_paced(
    coordinator: &BlockCoordinator,
    library: &bin::Library,
    outcomes: &BitVector,
    chunk: usize,
) -> Result<Vec<coordinator::Readouts>, String> {
    let message = |status: Status| status.message().to_string();
    coordinator
        .reset(Request::new(coordinator::ResetRequest::default()))
        .await
        .map_err(message)?;
    let mut gadgets: Vec<Vec<bin::Instruction>> = Vec::new();
    for instruction in &library.program {
        if matches!(instruction.create, Some(bin::instruction::Create::Gadget(_))) {
            gadgets.push(Vec::new());
        }
        gadgets.last_mut().unwrap().push(instruction.clone());
    }
    let requests = gadget_outcomes(library, outcomes);
    let mut pending = std::collections::VecDeque::new();
    let mut readouts = Vec::new();
    for (instructions, requests) in gadgets.chunks(chunk).zip(requests.chunks(chunk)) {
        if pending.len() == 2 {
            let collected: tokio::task::JoinHandle<Result<Vec<_>, String>> = pending.pop_front().unwrap();
            readouts.extend(collected.await.map_err(|error| error.to_string())??);
        }
        coordinator
            .execute_batch(Request::new(coordinator::InstructionBatch {
                instructions: instructions.concat(),
            }))
            .await
            .map_err(message)?;
        let stream = coordinator
            .decode_batch(Request::new(coordinator::OutcomesBatch {
                outcomes: requests.to_vec(),
            }))
            .await
            .map_err(message)?
            .into_inner();
        pending.push_back(tokio::spawn(collect(stream)));
    }
    for collected in pending {
        readouts.extend(collected.await.map_err(|error| error.to_string())??);
    }
    readouts.sort_by_key(|readout| readout.gid);
    Ok(readouts)
}

/// A chain of `count` gadgets whose errors also flip the next gadget's check.
fn forward_chain(count: u64) -> bin::Library {
    let mut input = chain(count);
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
        eid: count,
        cid: count,
        etype: 2,
        ..Default::default()
    }));
    input
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_window_waits_for_the_blocks_it_reads_but_not_for_their_windows() {
    use futures_util::StreamExt as _;
    let input = forward_chain(3);
    let coordinator = coordinator();
    coordinator.load_library(Request::new(types(&input))).await.unwrap();
    coordinator
        .reset(Request::new(coordinator::ResetRequest::default()))
        .await
        .unwrap();
    // Gadgets 1 and 2 with their models; gadget 2's window still waits for gadget 3.
    coordinator
        .execute_batch(Request::new(coordinator::InstructionBatch {
            instructions: input.program[..6].to_vec(),
        }))
        .await
        .unwrap();
    let requests = gadget_outcomes(&input, &from_sparse_indices(3, &[0, 1]));
    let mut readouts = coordinator
        .decode_batch(Request::new(coordinator::OutcomesBatch {
            outcomes: requests[..2].to_vec(),
        }))
        .await
        .unwrap()
        .into_inner();
    let first = tokio::time::timeout(std::time::Duration::from_secs(5), readouts.next())
        .await
        .expect("gadget 1's window reads gadget 2's block, which needs no later instruction")
        .unwrap()
        .unwrap();
    assert_eq!((first.gid, first.correction_count), (1, 1));
    coordinator.cancel_pending().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn preceding_corrections_adjust_future_windows_without_mutating_original_syndromes() {
    for idle_spin_us in [0, 10_000] {
        check_preceding_corrections(coordinator_waiting(idle_spin_us), forward_chain(3)).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn windows_waiting_for_later_inputs_fit_a_small_ring() {
    const COUNT: u64 = 300;
    let input = forward_chain(COUNT);
    let indices: Vec<u64> = (0..COUNT).filter(|index| index % 7 == 3).collect();
    let outcomes = from_sparse_indices(COUNT, &indices);
    let wide = coordinator();
    wide.load_library(Request::new(types(&input))).await.unwrap();
    let expected = run_shot(&wide, &input, &outcomes).await.unwrap();
    wide.cancel_pending().await;
    assert!(expected.iter().any(|readout| readout.correction_count > 0));
    let narrow = BlockCoordinator::new(
        serde_json::json!({"worker_threads": 2, "cpus": "inherit", "slots": 16}),
        DecoderType::BlackBoxMwpm.create(serde_json::json!({"parallel": 2})),
    );
    narrow.load_library(Request::new(types(&input))).await.unwrap();
    assert_eq!(run_paced(&narrow, &input, &outcomes, 3).await.unwrap(), expected);
    let ahead = run_shot(&narrow, &input, &outcomes).await.unwrap_err();
    assert!(ahead.contains("slots"), "{ahead}");
    narrow.cancel_pending().await;
}

async fn check_preceding_corrections(coordinator: BlockCoordinator, input: bin::Library) {
    coordinator.load_library(Request::new(types(&input))).await.unwrap();
    for fault in 0..3 {
        let mut syndrome = vec![fault];
        if fault < 2 {
            syndrome.push(fault + 1);
        }
        let result = run_shot(&coordinator, &input, &from_sparse_indices(3, &syndrome))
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
    let input = library();
    coordinator.load_library(Request::new(types(&input))).await.unwrap();
    execute_all(&coordinator, &input).await.unwrap();
    let mut releases = Vec::new();
    for _ in 0..2 {
        let (started, ready) = tokio::sync::oneshot::channel();
        let (release, blocked) = std::sync::mpsc::channel();
        coordinator.workers.spawn(move || {
            started.send(()).unwrap();
            blocked.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
        });
        ready.await.unwrap();
        releases.push(release);
    }
    let old = coordinator
        .decode_batch(Request::new(coordinator::OutcomesBatch {
            outcomes: gadget_outcomes(&input, &from_sparse_indices(3, &[0, 1, 2])),
        }))
        .await
        .unwrap()
        .into_inner();
    let reset = tokio::spawn({
        let coordinator = Arc::clone(&coordinator);
        async move { coordinator.reset(Request::new(coordinator::ResetRequest::default())).await }
    });
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    for release in releases {
        release.send(()).unwrap();
    }
    reset.await.unwrap().unwrap();
    assert!(collect(old).await.is_err());
    let result = run_shot(&coordinator, &input, &from_sparse_indices(3, &[])).await.unwrap();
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
    let input = library();
    coordinator.load_library(Request::new(types(&input))).await.unwrap();
    for fault in [None, Some(0), Some(1), Some(2)] {
        let indices: Vec<_> = fault.map_or_else(Vec::new, |index| (index..3).collect());
        let response = run_shot(&coordinator, &input, &from_sparse_indices(3, &indices))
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
        let repeated = coordinator
            .decode(Request::new(gadget_outcomes(&input, &from_sparse_indices(3, &[]))[0].clone()))
            .await;
        assert!(repeated.is_err());
    }
    coordinator.cancel_pending().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_blocked_decode_leaves_cpu_workers_free_for_other_windows() {
    let mut input = chain(1);
    input.program.extend([
        bin::Instruction {
            create: Some(bin::instruction::Create::Gadget(bin::Gadget {
                gid: 2,
                gtype: 2,
                ..Default::default()
            })),
        },
        bin::Instruction {
            create: Some(bin::instruction::Create::CheckModel(bin::CheckModel {
                gid: 2,
                cid: 2,
                ctype: 2,
                ..Default::default()
            })),
        },
        bin::Instruction {
            create: Some(bin::instruction::Create::ErrorModel(bin::ErrorModel {
                eid: 2,
                cid: 2,
                etype: 1,
                ..Default::default()
            })),
        },
    ]);
    let mock = Arc::new(crate::decoder::mock_decoder::MockDecoder::new());
    mock.set_response(from_sparse_indices(1, &[0]).data, vec![0]).await;
    let coordinator = Arc::new(BlockCoordinator::new(
        serde_json::json!({
            "worker_threads": 1, "cpus": "inherit", "idle_spin_us": 0,
            "slots": 256,
        }),
        crate::decoder::DynDecoder::Mock(Arc::clone(&mock)),
    ));
    coordinator.load_library(Request::new(types(&input))).await.unwrap();
    let blocker = mock.block_next_decode();
    let shot = tokio::spawn({
        let coordinator = Arc::clone(&coordinator);
        async move { run_shot(&coordinator, &input, &from_sparse_indices(2, &[0, 1])).await }
    });
    blocker.wait_until_started().await;
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while mock.state.read().await.decode_loaded_calls.len() < 2 {
            tokio::time::sleep(std::time::Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("the only CPU worker must not wait for the blocked decode");
    blocker.release();
    let readouts = shot.await.unwrap().unwrap();
    assert_eq!(readouts.iter().map(|value| value.correction_count).sum::<u64>(), 2);
    coordinator.cancel_pending().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn each_decode_answers_when_its_frame_finishes_and_reset_ends_unanswered_ones() {
    let coordinator = coordinator();
    let mut input = library();
    let initial = &mut input.gadget_types[1];
    append_bit(initial.correction_propagation.as_mut().unwrap(), 0, 0);
    append_bit(initial.readout_propagation.as_mut().unwrap(), 0, 0);
    let requests = gadget_outcomes(&input, &from_sparse_indices(3, &[]));
    assert!(coordinator.decode(Request::new(requests[0].clone())).await.is_err());
    coordinator.load_library(Request::new(types(&input))).await.unwrap();
    execute_all(&coordinator, &input).await.unwrap();
    let first = tokio::time::timeout(
        std::time::Duration::from_secs(2),
        coordinator.decode(Request::new(requests[0].clone())),
    )
    .await
    .unwrap()
    .unwrap()
    .into_inner();
    assert_eq!(first.gid, 1);
    assert!(get_bit(first.readouts.as_ref().unwrap(), 0));
    let rest = coordinator
        .decode_batch(Request::new(coordinator::OutcomesBatch {
            outcomes: requests[1..].to_vec(),
        }))
        .await
        .unwrap()
        .into_inner();
    let rest = collect(rest).await.unwrap();
    assert_eq!(rest.iter().map(|readout| readout.gid).collect::<Vec<_>>(), vec![2, 3]);
    for readout in rest {
        assert!(get_bit(readout.readouts.as_ref().unwrap(), 0));
    }

    execute_all(&coordinator, &input).await.unwrap();
    let unfinished = coordinator
        .decode_batch(Request::new(coordinator::OutcomesBatch {
            outcomes: requests[1..].to_vec(),
        }))
        .await
        .unwrap()
        .into_inner();
    coordinator.cancel_pending().await;
    assert!(collect(unfinished).await.is_err());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_protocol_order_is_enforced_but_gadgets_may_be_decoded_in_any_order() {
    let coordinator = coordinator();
    let input = chain(20);
    coordinator.load_library(Request::new(types(&input))).await.unwrap();
    let outcomes = from_sparse_indices(20, &[3, 4, 11]);
    let expected = run_shot(&coordinator, &input, &outcomes).await.unwrap();

    coordinator
        .reset(Request::new(coordinator::ResetRequest::default()))
        .await
        .unwrap();
    let mut requests = gadget_outcomes(&input, &outcomes);
    let decode_first = coordinator.decode(Request::new(requests[0].clone())).await.unwrap_err();
    assert_eq!(decode_first.code(), tonic::Code::FailedPrecondition);
    let skipped = coordinator.execute(Request::new(input.program[3].clone())).await.unwrap_err();
    assert_eq!(skipped.code(), tonic::Code::InvalidArgument);
    let ids = coordinator
        .execute_batch(Request::new(coordinator::InstructionBatch {
            instructions: input.program.clone(),
        }))
        .await
        .unwrap()
        .into_inner()
        .ids;
    assert_eq!(ids.len(), input.program.len());
    let mut lossy = requests[0].clone();
    lossy.loss_mask = Some(from_sparse_indices(1, &[]));
    assert!(coordinator.decode(Request::new(lossy)).await.is_err());
    requests.reverse();
    let reversed = coordinator
        .decode_batch(Request::new(coordinator::OutcomesBatch {
            outcomes: requests.clone(),
        }))
        .await
        .unwrap()
        .into_inner();
    let duplicate = coordinator.decode(Request::new(requests[0].clone())).await.unwrap_err();
    assert_eq!(duplicate.code(), tonic::Code::AlreadyExists);
    assert_eq!(collect(reversed).await.unwrap(), expected);
    coordinator.cancel_pending().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unsupported_types_fail_when_loaded_and_invalid_bindings_fail_the_shot() {
    let mut loss = library();
    loss.gadget_types[0].loss_model = Some(bin::gadget_type::LossModel::default());
    let mut probability = library();
    probability.error_model_types[0].errors[0].probability = 0.6;
    for input in [loss, probability] {
        assert!(coordinator().load_library(Request::new(types(&input))).await.is_err());
    }
    assert!(coordinator().load_library(Request::new(library())).await.is_err());
    let mut bad_reference = library();
    bad_reference.check_model_types[0].checks[0].measurements[1].remote_gadget = Some(3);
    let mut cycle = library();
    cycle.check_model_types[0].remote_gadgets[0].previous_remote_gadget = Some(0);
    for input in [bad_reference, cycle] {
        let coordinator = coordinator();
        coordinator.load_library(Request::new(types(&input))).await.unwrap();
        assert!(run_shot(&coordinator, &input, &from_sparse_indices(3, &[])).await.is_err());
        coordinator.cancel_pending().await;
    }
}

#[test]
fn repeated_error_effects_do_not_expand_instance_binding_storage() {
    let mut input = library();
    let error = input.error_model_types[0].errors[0].clone();
    input.error_model_types[0].errors = vec![error; 4096];
    for (length, capacity) in super::planner::error_supports(input).unwrap() {
        assert_eq!(length, 1);
        assert!(capacity <= 4);
    }
}

#[test]
fn idle_workers_sleep_after_polling_and_wake_for_new_jobs() {
    for idle_spin in [std::time::Duration::ZERO, std::time::Duration::from_millis(1)] {
        let executor = super::executor::Executor::new(2, super::executor::Placement::Inherit, idle_spin).unwrap();
        for _ in 0..3 {
            let (sender, receiver) = std::sync::mpsc::channel();
            for job in 0..4 {
                let sender = sender.clone();
                executor.spawn(move || sender.send(job).unwrap());
            }
            let mut done: Vec<_> = (0..4)
                .map(|_| receiver.recv_timeout(std::time::Duration::from_secs(5)).unwrap())
                .collect();
            done.sort_unstable();
            assert_eq!(done, [0, 1, 2, 3]);
            // Long enough for both workers to stop polling and sleep.
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        drop(executor);
    }
}

#[test]
fn measurements_publish_whatever_their_length() {
    let bits: Vec<bool> = (0..97_usize).map(|index| (index * 37 + index / 5) % 3 == 0).collect();
    let slots = super::slots::Slots::new(2, 13, 64);
    for length in 0..=bits.len() {
        let packed = crate::util::BitVector {
            size: u64::try_from(length).unwrap(),
            data: crate::misc::bit_vector::pack_bits(&bits[..length]),
        };
        slots.write_measurements(1, &packed);
        for (index, &bit) in bits[..length].iter().enumerate() {
            assert_eq!(slots.measurement(13 * 8 + index), bit, "length {length}, bit {index}");
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn programs_streamed_through_small_rings_match_a_single_batch() {
    const COUNT: u64 = 300;
    let input = chain(COUNT);
    let indices: Vec<u64> = (0..COUNT).filter(|index| (index * 7 + index / 3) % 11 < 3).collect();
    let outcomes = from_sparse_indices(COUNT, &indices);
    let wide = coordinator();
    wide.load_library(Request::new(types(&input))).await.unwrap();
    let expected = run_shot(&wide, &input, &outcomes).await.unwrap();
    wide.cancel_pending().await;
    assert_eq!(expected.len(), usize::try_from(COUNT).unwrap());
    assert!(expected.iter().any(|readout| readout.correction_count > 0));

    let narrow = Arc::new(BlockCoordinator::new(
        serde_json::json!({
            "worker_threads": 2, "cpus": "inherit", "max_templates": 16,
            "slots": 32,
        }),
        DecoderType::BlackBoxMwpm.create(serde_json::json!({"parallel": 2})),
    ));
    narrow.load_library(Request::new(types(&input))).await.unwrap();
    for _shot in 0..2 {
        assert_eq!(run_paced(&narrow, &input, &outcomes, 7).await.unwrap(), expected);
    }
    narrow.cancel_pending().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn each_gadget_must_carry_its_measurements() {
    let coordinator = coordinator();
    let input = chain(20);
    coordinator.load_library(Request::new(types(&input))).await.unwrap();
    execute_all(&coordinator, &input).await.unwrap();
    let mut requests = gadget_outcomes(&input, &from_sparse_indices(20, &[]));
    requests[3].outcomes = Some(from_sparse_indices(2, &[]));
    let error = collect(
        coordinator
            .decode_batch(Request::new(coordinator::OutcomesBatch { outcomes: requests }))
            .await
            .unwrap()
            .into_inner(),
    )
    .await
    .unwrap_err();
    assert!(
        error.contains("gadget 4 carries 2 measurements, but its type has 1"),
        "{error}"
    );
    coordinator.cancel_pending().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn windows_are_planned_as_their_later_neighbors_arrive_without_a_program_end() {
    let coordinator = coordinator();
    let input = chain(20);
    coordinator.load_library(Request::new(types(&input))).await.unwrap();
    let outcomes = from_sparse_indices(20, &[3, 4, 11]);
    let expected = run_shot(&coordinator, &input, &outcomes).await.unwrap();
    coordinator
        .reset(Request::new(coordinator::ResetRequest::default()))
        .await
        .unwrap();
    let requests = gadget_outcomes(&input, &outcomes);
    for (gadget, instructions) in input.program.chunks(3).enumerate() {
        coordinator
            .execute_batch(Request::new(coordinator::InstructionBatch {
                instructions: instructions.to_vec(),
            }))
            .await
            .unwrap();
        let readouts = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            coordinator.decode(Request::new(requests[gadget].clone())),
        )
        .await
        .expect("a gadget whose errors touch only its own checks needs no later instruction")
        .unwrap()
        .into_inner();
        assert_eq!(readouts, expected[gadget]);
    }
    coordinator.cancel_pending().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn errors_touching_earlier_gadgets_are_rejected() {
    let mut input = library();
    input.error_model_types[0]
        .remote_check_models
        .push(bin::error_model_type::RemoteCheckModel {
            port: Some(bin::error_model_type::remote_check_model::Port::Input(0)),
            ..Default::default()
        });
    input.error_model_types[0].errors[0]
        .checks
        .push(bin::error_model_type::RemoteCheck {
            remote_check_model: Some(0),
            check_index: 0,
        });
    let coordinator = coordinator();
    coordinator.load_library(Request::new(types(&input))).await.unwrap();
    let error = run_shot(&coordinator, &input, &from_sparse_indices(3, &[]))
        .await
        .unwrap_err();
    assert!(error.contains("output ports or absolute IDs"), "{error}");
    coordinator.cancel_pending().await;
}

#[test]
fn grouped_syndromes_match_each_check_evaluated_directly() {
    use crate::bin::check_model_type::{Check, RemoteMeasurement};
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let checks: Vec<Check> = (0..150)
        .map(|_| Check {
            measurements: (0..1 + next() % 9)
                .map(|_| {
                    let source = next() % 3;
                    RemoteMeasurement {
                        remote_gadget: (source > 0).then(|| source - 1),
                        measurement_index: next() % 300,
                    }
                })
                .collect(),
            naturally_flipped: next() % 4 == 0,
            ..Default::default()
        })
        .collect();
    let kind = super::types::compile_check_type(
        1,
        &bin::CheckModelType {
            ctype: 1,
            checks: checks.clone(),
            ..Default::default()
        },
    )
    .unwrap();
    let raw: Vec<u8> = (0..4096).map(|_| (next() & 0xFF) as u8).collect();
    let raw_bit = |index: usize| raw[(index / 8) % raw.len()] & (0x80 >> (index % 8)) != 0;
    for gadgets in [1, 5, 8, 9, 16] {
        let bases: Vec<Vec<usize>> = (0..gadgets)
            .map(|_| (0..3).map(|_| usize::try_from(next() % 32_000).unwrap()).collect())
            .collect();
        let slices: Vec<&[usize]> = bases.iter().map(Vec::as_slice).collect();
        let computed = super::tasks::compute_syndromes(&kind, &slices, |index| raw[index % raw.len()]);
        for (gadget, syndrome) in bases.iter().zip(&computed) {
            let mut count = 0;
            for (row, check) in checks.iter().enumerate() {
                let value = check.measurements.iter().fold(check.naturally_flipped, |value, term| {
                    let source = term.remote_gadget.map_or(0, |remote| remote as usize + 1);
                    value ^ raw_bit(gadget[source] + term.measurement_index as usize)
                });
                assert_eq!(
                    syndrome.bits[row / 8] & (0x80 >> (row % 8)) != 0,
                    value,
                    "{gadgets} gadgets, row {row}"
                );
                count += u64::from(value);
            }
            assert_eq!(syndrome.count, count);
        }
    }
}

/// Two patches of `forward_chain` gadgets: the first prepares a patch that
/// then waits while the second runs `waiting` gadgets, and only then continues.
fn two_patches(waiting: u64) -> bin::Library {
    let mut library = forward_chain(1);
    library.program.clear();
    let mut push = |gid: u64, parent: Option<u64>, etype: u64| {
        library.program.extend([
            bin::Instruction {
                create: Some(bin::instruction::Create::Gadget(bin::Gadget {
                    gid,
                    gtype: if parent.is_some() { 1 } else { 2 },
                    connectors: parent
                        .map(|parent| bin::gadget::Connector { gid: parent, port: 0 })
                        .into_iter()
                        .collect(),
                    ..Default::default()
                })),
            },
            bin::Instruction {
                create: Some(bin::instruction::Create::CheckModel(bin::CheckModel {
                    gid,
                    cid: gid,
                    ctype: if parent.is_some() { 1 } else { 2 },
                    ..Default::default()
                })),
            },
            bin::Instruction {
                create: Some(bin::instruction::Create::ErrorModel(bin::ErrorModel {
                    eid: gid,
                    cid: gid,
                    etype,
                    ..Default::default()
                })),
            },
        ]);
    };
    push(1, None, 1);
    push(2, None, 1);
    for gid in 3..=waiting + 2 {
        push(gid, Some(gid - 1), 1);
    }
    push(waiting + 3, Some(1), 2);
    push(waiting + 4, Some(waiting + 2), 2);
    library
}

#[test]
fn a_waiting_patch_holds_back_only_its_own_window() {
    const WAITING: u64 = 1000;
    let input = two_patches(WAITING);
    let program_types = Arc::new(super::types::LibraryTypes::new(&types(&input)).unwrap());
    let mut planner = super::planner::Planner::new(program_types, 16, super::plans::TemplateCache::default());
    let mut windows = Vec::new();
    let mut most_kept = 0;
    for instruction in input.program {
        planner.add(instruction.create.unwrap()).unwrap();
        planner
            .advance(&mut |entry| {
                if let super::planner::Entry::Window(window) = entry {
                    windows.push(window.gid);
                }
                Ok(())
            })
            .unwrap();
        most_kept = most_kept.max(planner.kept());
    }
    assert!(most_kept <= 5, "{most_kept} gadgets kept");
    // Every window of the running patch but its last is planned before the waiting patch continues.
    let waiting_window = windows.iter().position(|&gid| gid == 0).unwrap();
    assert!(waiting_window >= usize::try_from(WAITING).unwrap(), "{waiting_window}");
    assert_eq!(windows.len(), usize::try_from(WAITING + 4).unwrap());
}

#[test]
fn windows_differing_only_in_neighbour_types_share_a_template() {
    let mut input = forward_chain(12);
    let mut alias = input.check_model_types[0].clone();
    alias.ctype = 3;
    input.check_model_types.push(alias);
    // Its extra error touches only the next gadget's check, which a window projecting it away never reads.
    let mut wider = input.error_model_types[0].clone();
    wider.etype = 3;
    let mut beyond = wider.errors[0].clone();
    beyond.checks.remove(0);
    beyond.probability = 0.02;
    wider.errors.push(beyond);
    input.error_model_types.push(wider);
    for instruction in &mut input.program {
        match instruction.create.as_mut().unwrap() {
            bin::instruction::Create::CheckModel(model) if model.gid > 1 => {
                model.ctype = if model.gid % 2 == 0 { 1 } else { 3 };
            }
            bin::instruction::Create::ErrorModel(model) if model.etype == 1 => {
                model.etype = if (model.eid / 2) % 2 == 0 { 1 } else { 3 };
            }
            _ => {}
        }
    }
    let program_types = Arc::new(super::types::LibraryTypes::new(&types(&input)).unwrap());
    let templates = super::plans::TemplateCache::default();
    let mut planner = super::planner::Planner::new(program_types, 16, Arc::clone(&templates));
    let mut windows = 0;
    for instruction in input.program {
        planner.add(instruction.create.unwrap()).unwrap();
        planner
            .advance(&mut |entry| {
                if let super::planner::Entry::Window(_) = entry {
                    windows += 1;
                }
                Ok(())
            })
            .unwrap();
    }
    assert_eq!(windows, 12);
    // One per own error type: windows reading checks of either alias, next to either error type, share theirs.
    assert_eq!(templates.lock().unwrap().len(), 3);
}

/// Two merges, each of two prepared patches, whose errors flip the merge's check.
/// The second merge's second input has an error type that also flips it with a
/// smaller probability.
fn two_merges() -> bin::Library {
    let mut library = forward_chain(1);
    library.program.clear();
    let one = bin::gadget_type::Port {
        ptype: 1,
        ..Default::default()
    };
    library.gadget_types.push(bin::GadgetType {
        gtype: 4,
        inputs: vec![one.clone(), one],
        outputs: vec![],
        measurements: vec![bin::gadget_type::Measurement::default()],
        correction_propagation: Some(zeros(0, 3)),
        readout_propagation: Some(zeros(0, 3)),
        logical_correction: Some(zeros(0, 0)),
        physical_correction: Some(zeros(0, 1)),
        ..Default::default()
    });
    let mut weaker = library.error_model_types[0].clone();
    weaker.etype = 4;
    let mut extra = weaker.errors[0].clone();
    extra.checks.remove(0);
    extra.probability = 0.001;
    weaker.errors.push(extra);
    library.error_model_types.push(weaker);
    let mut push = |gid: u64, gtype: u64, connectors: &[u64], etype: u64| {
        library.program.extend([
            bin::Instruction {
                create: Some(bin::instruction::Create::Gadget(bin::Gadget {
                    gid,
                    gtype,
                    connectors: connectors
                        .iter()
                        .map(|&gid| bin::gadget::Connector { gid, port: 0 })
                        .collect(),
                    ..Default::default()
                })),
            },
            bin::Instruction {
                create: Some(bin::instruction::Create::CheckModel(bin::CheckModel {
                    gid,
                    cid: gid,
                    ctype: 2,
                    ..Default::default()
                })),
            },
            bin::Instruction {
                create: Some(bin::instruction::Create::ErrorModel(bin::ErrorModel {
                    eid: gid,
                    cid: gid,
                    etype,
                    ..Default::default()
                })),
            },
        ]);
    };
    push(1, 2, &[], 1);
    push(2, 2, &[], 1);
    push(3, 4, &[1, 2], 2);
    push(4, 2, &[], 1);
    push(5, 2, &[], 4);
    push(6, 4, &[4, 5], 2);
    library
}

#[test]
fn a_successors_other_predecessors_only_open_a_boundary() {
    let input = two_merges();
    let program_types = Arc::new(super::types::LibraryTypes::new(&types(&input)).unwrap());
    let templates = super::plans::TemplateCache::default();
    let mut planner = super::planner::Planner::new(program_types, 16, Arc::clone(&templates));
    let mut windows = 0;
    for instruction in input.program {
        planner.add(instruction.create.unwrap()).unwrap();
        planner
            .advance(&mut |entry| {
                if let super::planner::Entry::Window(_) = entry {
                    windows += 1;
                }
                Ok(())
            })
            .unwrap();
    }
    assert_eq!(windows, 6);
    // Each merge's inputs share one, whichever commits first and whatever the other's
    // error type; the second input of the second merge has its own error type, and the merges one.
    assert_eq!(templates.lock().unwrap().len(), 3);
}

/// A prepared patch whose errors reach, through a measurement-free gadget, the
/// two checks of the next measuring gadget, whose one error flips both.
fn read_through() -> bin::Library {
    let mut library = forward_chain(1);
    library.program.clear();
    let mut copy = zeros(1, 2);
    append_bit(&mut copy, 0, 0);
    let one = bin::gadget_type::Port {
        ptype: 1,
        ..Default::default()
    };
    library.gadget_types.push(bin::GadgetType {
        gtype: 5,
        inputs: vec![one.clone()],
        outputs: vec![one],
        measurements: vec![],
        correction_propagation: Some(copy),
        readout_propagation: Some(zeros(0, 2)),
        logical_correction: Some(zeros(1, 0)),
        physical_correction: Some(zeros(1, 0)),
        ..Default::default()
    });
    let mut pair = library.check_model_types[1].clone();
    pair.ctype = 5;
    pair.checks.push(pair.checks[0].clone());
    library.check_model_types.push(pair);
    library.check_model_types.push(bin::CheckModelType {
        ctype: 6,
        ..Default::default()
    });
    let mut both = library.error_model_types[1].clone();
    both.etype = 5;
    both.errors[0].checks.push(bin::error_model_type::RemoteCheck {
        remote_check_model: None,
        check_index: 1,
    });
    library.error_model_types.push(both);
    library.error_model_types.push(bin::ErrorModelType {
        etype: 6,
        ..Default::default()
    });
    let mut push = |gid: u64, gtype: u64, ctype: u64, etype: u64, reroute: Option<u64>| {
        library.program.extend([
            bin::Instruction {
                create: Some(bin::instruction::Create::Gadget(bin::Gadget {
                    gid,
                    gtype,
                    connectors: (gid > 1)
                        .then_some(bin::gadget::Connector { gid: gid - 1, port: 0 })
                        .into_iter()
                        .collect(),
                    ..Default::default()
                })),
            },
            bin::Instruction {
                create: Some(bin::instruction::Create::CheckModel(bin::CheckModel {
                    gid,
                    cid: gid,
                    ctype,
                    ..Default::default()
                })),
            },
            bin::Instruction {
                create: Some(bin::instruction::Create::ErrorModel(bin::ErrorModel {
                    eid: gid,
                    cid: gid,
                    etype,
                    modifier: reroute.map(|cid| bin::error_model::ErrorModelModifier {
                        reroute_remote_check_models: vec![bin::error_model::error_model_modifier::RerouteRemoteCheckModel {
                            remote_check_model_index: 0,
                            value: Some(bin::error_model_type::RemoteCheckModel {
                                absolute_cid: Some(cid),
                                ..Default::default()
                            }),
                        }],
                        ..Default::default()
                    }),
                    ..Default::default()
                })),
            },
        ]);
    };
    push(1, 2, 2, 1, Some(3));
    push(2, 5, 6, 6, None);
    push(3, 1, 5, 5, None);
    library
}

#[test]
fn errors_of_gadgets_whose_checks_a_window_reads_stay_exact() {
    let input = read_through();
    let program_types = Arc::new(super::types::LibraryTypes::new(&types(&input)).unwrap());
    let mut planner = super::planner::Planner::new(program_types, 16, super::plans::TemplateCache::default());
    let mut first = None;
    for instruction in input.program {
        planner.add(instruction.create.unwrap()).unwrap();
        planner
            .advance(&mut |entry| {
                if let super::planner::Entry::Window(window) = entry
                    && window.gid == 0
                {
                    first = window.plans.window;
                }
                Ok(())
            })
            .unwrap();
    }
    let window = first.expect("the first gadget's window");
    assert_eq!(window.checks, [0, 2]);
    let third = window.template.starts[1] as u64;
    // The third gadget's error is decoded as one hyperedge, not as two boundary edges.
    assert!(
        window
            .template
            .graph
            .hyperedges
            .iter()
            .any(|edge| edge.vertices == [third, third + 1])
    );
}

/// Like `run_paced`, but waits only until at most `in_flight` executed gadgets
/// are undecoded, so gadgets waiting for later ones do not stall the client.
async fn run_streamed(
    coordinator: &BlockCoordinator,
    library: &bin::Library,
    outcomes: &BitVector,
    chunk: usize,
    in_flight: usize,
) -> Result<Vec<coordinator::Readouts>, String> {
    use futures_util::StreamExt as _;
    let message = |status: Status| status.message().to_string();
    coordinator
        .reset(Request::new(coordinator::ResetRequest::default()))
        .await
        .map_err(message)?;
    let mut gadgets: Vec<Vec<bin::Instruction>> = Vec::new();
    for instruction in &library.program {
        if matches!(instruction.create, Some(bin::instruction::Create::Gadget(_))) {
            gadgets.push(Vec::new());
        }
        gadgets.last_mut().unwrap().push(instruction.clone());
    }
    let requests = gadget_outcomes(library, outcomes);
    let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    let mut readouts = Vec::new();
    let mut executed = 0;
    for (instructions, requests) in gadgets.chunks(chunk).zip(requests.chunks(chunk)) {
        while executed - readouts.len() > in_flight {
            let readout: Result<coordinator::Readouts, Status> =
                tokio::time::timeout(std::time::Duration::from_secs(5), receiver.recv())
                    .await
                    .map_err(|_| "no readout arrived".to_string())?
                    .ok_or("the readout streams closed")?;
            readouts.push(readout.map_err(message)?);
        }
        coordinator
            .execute_batch(Request::new(coordinator::InstructionBatch {
                instructions: instructions.concat(),
            }))
            .await
            .map_err(message)?;
        let mut stream = coordinator
            .decode_batch(Request::new(coordinator::OutcomesBatch {
                outcomes: requests.to_vec(),
            }))
            .await
            .map_err(message)?
            .into_inner();
        let sender = sender.clone();
        tokio::spawn(async move {
            while let Some(readout) = stream.next().await {
                let _ = sender.send(readout);
            }
        });
        executed += requests.len();
    }
    drop(sender);
    while let Some(readout) = receiver.recv().await {
        readouts.push(readout.map_err(message)?);
    }
    readouts.sort_by_key(|readout| readout.gid);
    Ok(readouts)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_patch_may_wait_while_more_gadgets_run_than_the_slots_hold() {
    const WAITING: u64 = 300;
    let input = two_patches(WAITING);
    let count = WAITING + 4;
    let indices: Vec<u64> = (0..count).filter(|index| index % 7 == 3).collect();
    let outcomes = from_sparse_indices(count, &indices);
    let wide = coordinator();
    wide.load_library(Request::new(types(&input))).await.unwrap();
    let expected = run_shot(&wide, &input, &outcomes).await.unwrap();
    wide.cancel_pending().await;
    assert!(expected.iter().any(|readout| readout.correction_count > 0));
    let narrow = BlockCoordinator::new(
        serde_json::json!({"worker_threads": 2, "cpus": "inherit", "slots": 16}),
        DecoderType::BlackBoxMwpm.create(serde_json::json!({"parallel": 2})),
    );
    narrow.load_library(Request::new(types(&input))).await.unwrap();
    for _shot in 0..2 {
        assert_eq!(run_streamed(&narrow, &input, &outcomes, 3, 7).await.unwrap(), expected);
    }
    narrow.cancel_pending().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn conditional_corrections_read_readouts_of_freed_gadgets() {
    const COUNT: u64 = 60;
    const CONDITIONAL: u64 = 50;
    let mut input = chain(COUNT);
    // The first gadget prepares logical 1, so every readout of the chain is 1.
    let mut flip = zeros(1, 1);
    append_bit(&mut flip, 0, 0);
    input.gadget_types[1].correction_propagation = Some(flip.clone());
    let plain = input.clone();
    for instruction in &mut input.program {
        if let Some(bin::instruction::Create::Gadget(gadget)) = &mut instruction.create
            && gadget.gid == CONDITIONAL
        {
            gadget.modifier = Some(bin::GadgetModifier {
                remote_conditional_correction: Some(bin::RemoteConditionalCorrection {
                    remote_readouts: vec![bin::remote_conditional_correction::RemoteReadout {
                        gid: 2,
                        readout_index: 0,
                    }],
                    correction: Some(flip.clone()),
                }),
                ..Default::default()
            });
        }
    }
    let outcomes = from_sparse_indices(COUNT, &[]);
    let coordinator = || {
        BlockCoordinator::new(
            serde_json::json!({"worker_threads": 2, "cpus": "inherit", "slots": 16}),
            DecoderType::BlackBoxMwpm.create(serde_json::json!({"parallel": 2})),
        )
    };
    let before = coordinator();
    before.load_library(Request::new(types(&plain))).await.unwrap();
    let unconditional = run_paced(&before, &plain, &outcomes, 3).await.unwrap();
    before.cancel_pending().await;
    let after = coordinator();
    after.load_library(Request::new(types(&input))).await.unwrap();
    let conditional = run_paced(&after, &input, &outcomes, 3).await.unwrap();
    after.cancel_pending().await;
    let bit = |readout: &coordinator::Readouts| get_bit(readout.readouts.as_ref().unwrap(), 0);
    // Gadget 2 was freed long before gadget 50 read its readout, 1, and flipped the frame.
    for (gid, (plain, flipped)) in (1..).zip(unconditional.iter().zip(&conditional)) {
        assert_eq!(bit(plain), gid > 1, "gadget {gid}");
        assert_eq!(bit(flipped), gid > 1 && gid <= CONDITIONAL, "gadget {gid}");
    }
}

/// A gadget whose two outputs are consumed `later` gadgets apart, and whose
/// errors touch the checks of both consumers, among `forward_chain` gadgets.
fn fork(later: u64) -> bin::Library {
    let mut library = forward_chain(1);
    library.program.clear();
    let one = bin::gadget_type::Port {
        ptype: 1,
        ..Default::default()
    };
    library.gadget_types.push(bin::GadgetType {
        gtype: 3,
        inputs: vec![],
        outputs: vec![one.clone(), one],
        measurements: vec![bin::gadget_type::Measurement::default()],
        correction_propagation: Some(zeros(2, 1)),
        readout_propagation: Some(zeros(0, 1)),
        logical_correction: Some(zeros(2, 0)),
        physical_correction: Some(zeros(2, 1)),
        ..Default::default()
    });
    let mut error_type = library.error_model_types[0].clone();
    error_type.etype = 3;
    error_type.remote_check_models.push(bin::error_model_type::RemoteCheckModel {
        port: Some(bin::error_model_type::remote_check_model::Port::Output(1)),
        ..Default::default()
    });
    let mut second = error_type.errors[0].clone();
    second.checks[1].remote_check_model = Some(1);
    let mut own = error_type.errors[0].clone();
    own.checks.truncate(1);
    error_type.errors.extend([second, own]);
    library.error_model_types.push(error_type);
    let mut push = |gid: u64, gtype: u64, connector: Option<(u64, u64)>, etype: u64| {
        library.program.extend([
            bin::Instruction {
                create: Some(bin::instruction::Create::Gadget(bin::Gadget {
                    gid,
                    gtype,
                    connectors: connector
                        .map(|(gid, port)| bin::gadget::Connector { gid, port })
                        .into_iter()
                        .collect(),
                    ..Default::default()
                })),
            },
            bin::Instruction {
                create: Some(bin::instruction::Create::CheckModel(bin::CheckModel {
                    gid,
                    cid: gid,
                    ctype: if gtype == 1 { 1 } else { 2 },
                    ..Default::default()
                })),
            },
            bin::Instruction {
                create: Some(bin::instruction::Create::ErrorModel(bin::ErrorModel {
                    eid: gid,
                    cid: gid,
                    etype,
                    ..Default::default()
                })),
            },
        ]);
    };
    push(1, 3, None, 3);
    push(2, 1, Some((1, 0)), 2);
    push(3, 2, None, 1);
    for gid in 4..later + 3 {
        push(gid, 1, Some((gid - 1, 0)), 1);
    }
    push(later + 3, 1, Some((later + 2, 0)), 2);
    push(later + 4, 1, Some((1, 1)), 2);
    library
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_window_ready_before_its_predecessors_waits_for_them() {
    let input = fork(20);
    let coordinator = coordinator();
    coordinator.load_library(Request::new(types(&input))).await.unwrap();
    // The first consumer's window is ready long before the fork's, which it
    // waits for; registering it first used to lose that dependency.
    let readouts = tokio::time::timeout(
        std::time::Duration::from_secs(10),
        run_shot(&coordinator, &input, &from_sparse_indices(24, &[0])),
    )
    .await
    .expect("every gadget is decoded")
    .unwrap();
    assert_eq!(readouts.len(), 24);
    assert_eq!(readouts.iter().map(|readout| readout.correction_count).sum::<u64>(), 1);
    coordinator.cancel_pending().await;
}
