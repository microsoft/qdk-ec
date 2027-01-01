use super::*;
use crate::decoder::backend::{DecodeError, DecodeRequest};
use crate::decoder::blackbox_decoder::{DecodingHypergraph, ParityFactor};
use crate::decoder::mock_decoder::MockDecoder;
use crate::decoder::{Decoder, DecoderInstance, DecoderType, DynDecoder};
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
async fn execute_all(coordinator: &impl Coordinator, library: &bin::Library) -> Result<(), Status> {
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
    coordinator: &impl Coordinator<DecodeBatchStream = coordinator::ReadoutStream>,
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

/// `chain(count)` with a leading measurement in each gadget that no check or
/// readout reads. Later gadgets' checks reach both their measurements through
/// remote gadgets, with a measurement bias: the previous gadget through the
/// input port, and the gadget itself back through that gadget's output.
fn padded_chain(count: u64) -> bin::Library {
    use bin::check_model_type::{RemoteGadget, RemoteMeasurement, remote_gadget::Port};
    let mut input = chain(count);
    for kind in &mut input.gadget_types {
        kind.measurements.insert(0, bin::gadget_type::Measurement::default());
        kind.physical_correction = Some(zeros(1, 2));
        for readout in &mut kind.readouts {
            for index in &mut readout.measurement_indices {
                *index += 1;
            }
        }
    }
    for kind in &mut input.check_model_types {
        if kind.remote_gadgets.is_empty() {
            kind.checks[0].measurements[0].measurement_index += 1;
            continue;
        }
        kind.remote_gadgets = vec![
            RemoteGadget {
                port: Some(Port::Input(0)),
                measurement_bias: 1,
                ..Default::default()
            },
            RemoteGadget {
                previous_remote_gadget: Some(0),
                port: Some(Port::Output(0)),
                measurement_bias: 1,
                ..Default::default()
            },
        ];
        kind.checks[0].measurements = [1, 0]
            .map(|remote| RemoteMeasurement {
                remote_gadget: Some(remote),
                measurement_index: 0,
            })
            .to_vec();
    }
    input
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn checks_and_readouts_read_measurements_past_the_start_of_their_gadgets() {
    const COUNT: u64 = 20;
    let faults = [3, 4, 11];
    let plain = chain(COUNT);
    let padded = padded_chain(COUNT);
    let reference = coordinator();
    reference.load_library(Request::new(types(&plain))).await.unwrap();
    let expected = run_shot(&reference, &plain, &from_sparse_indices(COUNT, &faults))
        .await
        .unwrap();
    reference.cancel_pending().await;
    let shifted = coordinator();
    shifted.load_library(Request::new(types(&padded))).await.unwrap();
    let pads = (0..COUNT).map(|gadget| 2 * gadget);
    let mut indices: Vec<u64> = pads.chain(faults.iter().map(|&fault| 2 * fault + 1)).collect();
    indices.sort_unstable();
    let actual = run_shot(&shifted, &padded, &from_sparse_indices(2 * COUNT, &indices))
        .await
        .unwrap();
    assert_eq!(actual, expected);
    shifted.cancel_pending().await;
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
    execute_all(&*coordinator, &input).await.unwrap();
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
    let result = run_shot(&*coordinator, &input, &from_sparse_indices(3, &[])).await.unwrap();
    assert!(
        result
            .iter()
            .all(|value| value.syndrome_count == 0 && value.correction_count == 0)
    );
    coordinator.cancel_pending().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn resets_keep_the_library_and_reuse_only_cleared_slots() {
    let coordinator = coordinator();
    let input = library();
    coordinator.load_library(Request::new(types(&input))).await.unwrap();
    for flags in [
        coordinator::ResetRequest {
            reset_library: true,
            ..Default::default()
        },
        coordinator::ResetRequest {
            reset_decoder_service: true,
            ..Default::default()
        },
    ] {
        let error = coordinator.reset(Request::new(flags)).await.unwrap_err();
        assert_eq!(error.code(), tonic::Code::InvalidArgument);
    }
    let slots = || Arc::clone(coordinator.slots.lock().unwrap().as_ref().unwrap());
    let stats = || async { coordinator.get_memory_stats(Request::new(())).await.unwrap().into_inner() };
    assert_eq!(stats().await.gadgets, 0);
    let outcomes = from_sparse_indices(3, &[1]);
    let expected = run_shot(&coordinator, &input, &outcomes).await.unwrap();
    let executed = stats().await;
    assert!(executed.persistent_decoder && !executed.automatic_collection);
    let counts = [
        executed.gadgets,
        executed.check_models,
        executed.error_models,
        executed.frame_gadgets,
    ];
    assert_eq!(counts, [3; 4]);
    let unloaded = coordinator
        .unload(Request::new(coordinator::UnloadLibrary::default()))
        .await
        .unwrap_err();
    assert_eq!(unloaded.code(), tonic::Code::Unimplemented);
    let first = slots();
    assert_eq!(run_shot(&coordinator, &input, &outcomes).await.unwrap(), expected);
    assert!(Arc::ptr_eq(&first, &slots()), "a reset reuses the cleared slots");
    coordinator.cancel_pending().await;
    assert!(first.claim(), "a stopped shot leaves its slots clean");
    assert_eq!(run_shot(&coordinator, &input, &outcomes).await.unwrap(), expected);
    assert!(!Arc::ptr_eq(&first, &slots()), "slots claimed elsewhere are not shared");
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
        let repeated = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            coordinator.decode(Request::new(gadget_outcomes(&input, &from_sparse_indices(3, &[]))[0].clone())),
        )
        .await
        .expect("a repeated decode is answered");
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
    let mock = Arc::new(MockDecoder::new());
    mock.set_response(from_sparse_indices(1, &[0]).data, vec![0]).await;
    let coordinator = Arc::new(BlockCoordinator::new(
        serde_json::json!({
            "worker_threads": 1, "cpus": "inherit", "idle_spin_us": 0,
            "slots": 256,
        }),
        DynDecoder::Mock(Arc::clone(&mock)),
    ));
    coordinator.load_library(Request::new(types(&input))).await.unwrap();
    let blocker = mock.block_next_decode();
    let shot = tokio::spawn({
        let coordinator = Arc::clone(&coordinator);
        async move { run_shot(&*coordinator, &input, &from_sparse_indices(2, &[0, 1])).await }
    });
    tokio::time::timeout(std::time::Duration::from_secs(5), blocker.wait_until_started())
        .await
        .expect("the first window's decode starts");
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
async fn decodes_carry_the_shot_decoder_seed() {
    let input = library();
    let mock = Arc::new(MockDecoder::new());
    let coordinator = BlockCoordinator::new(small_config(0), DynDecoder::Mock(Arc::clone(&mock)));
    coordinator.load_library(Request::new(types(&input))).await.unwrap();
    execute_all(&coordinator, &input).await.unwrap();
    let outcomes = gadget_outcomes(&input, &from_sparse_indices(3, &[1, 2]))
        .into_iter()
        .map(|request| coordinator::Outcomes {
            decoder_seed: Some(7),
            ..request
        })
        .collect();
    let stream = coordinator
        .decode_batch(Request::new(coordinator::OutcomesBatch { outcomes }))
        .await
        .unwrap()
        .into_inner();
    // The mock's empty corrections fail the shot; only the decoder calls matter here.
    let _ = collect(stream).await;
    let seeds: Vec<_> = mock
        .state
        .read()
        .await
        .decode_loaded_calls
        .iter()
        .map(|call| call.decoder_seed)
        .collect();
    assert!(!seeds.is_empty());
    assert!(seeds.iter().all(|&seed| seed == Some(7)), "{seeds:?}");
    coordinator.cancel_pending().await;
}

/// A chain in which an error flips the checks of its gadget and of the next one. The last gadget has no errors.
fn open_chain(count: u64) -> bin::Library {
    let mut input = forward_chain(count);
    input.error_model_types[1].errors.clear();
    input
}

/// The same program, whose last gadget has no output. The window coordinator waits for the gadgets at all outputs.
fn closed(mut input: bin::Library) -> bin::Library {
    let mut last = input.gadget_types[0].clone();
    last.gtype = 3;
    last.outputs.clear();
    last.correction_propagation = Some(zeros(0, 2));
    last.logical_correction = Some(zeros(0, 1));
    last.physical_correction = Some(zeros(0, 1));
    input.gadget_types.push(last);
    let at = input.program.len() - 3;
    if let Some(bin::instruction::Create::Gadget(gadget)) = &mut input.program[at].create {
        gadget.gtype = 3;
    }
    input
}

/// Gives up if the first two checks fire, and otherwise solves the window with MWPM.
struct GivesUp(crate::decoder::mwpm_decoder::MwpmDecoderInstance);

impl DecoderInstance for GivesUp {
    fn new(graph: &DecodingHypergraph, config: &serde_json::Value) -> Self {
        Self(DecoderInstance::new(graph, config))
    }

    fn decode(&mut self, request: DecodeRequest<'_>) -> Result<ParityFactor, DecodeError> {
        if request.syndrome.data[0] >= 0xC0 {
            return Ok(ParityFactor {
                gave_up: true,
                ..Default::default()
            });
        }
        self.0.decode(request)
    }

    fn reset(&mut self) {
        self.0.reset();
    }
}

/// Corrections and uncorrected gadgets of a shot with these violated checks.
async fn what_is_corrected(
    coordinator: &impl Coordinator<DecodeBatchStream = coordinator::ReadoutStream>,
    input: &bin::Library,
    violated: &[u64],
) -> (Vec<u64>, Vec<bool>) {
    let count = u64::try_from(input.program.len() / 3).unwrap();
    let readouts = run_shot(coordinator, input, &from_sparse_indices(count, violated))
        .await
        .unwrap();
    readouts
        .iter()
        .map(|readouts| (readouts.correction_count, readouts.uncorrected))
        .unzip()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_window_on_which_the_decoder_gives_up_leaves_its_errors_to_later_windows() {
    let input = forward_chain(4);
    let decoder = Decoder::with_instance::<GivesUp>(serde_json::json!({"parallel": 2}));
    let coordinator = BlockCoordinator::new(small_config(0), DynDecoder::Native(Arc::new(decoder)));
    coordinator.load_library(Request::new(types(&input))).await.unwrap();
    for _ in 0..2 {
        // Later windows explain the second check by errors up to the end of the chain.
        let (corrections, uncorrected) = what_is_corrected(&coordinator, &input, &[0, 1]).await;
        assert_eq!(corrections, [0, 1, 1, 1]);
        assert_eq!(uncorrected, [true, false, false, false]);
        let (corrections, uncorrected) = what_is_corrected(&coordinator, &input, &[1, 2]).await;
        assert_eq!(corrections, [0, 0, 1, 1]);
        assert_eq!(uncorrected, [false, true, false, false]);
        let (corrections, uncorrected) = what_is_corrected(&coordinator, &input, &[]).await;
        assert_eq!((corrections, uncorrected), (vec![0; 4], vec![false; 4]));
    }
}

/// The last gadget's check has no error of its own, and the window before it none that flips one check.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn checks_that_nothing_explains_after_the_decoder_gave_up_do_not_fail_the_shot() {
    let decoder = || Decoder::with_instance::<GivesUp>(serde_json::json!({"parallel": 2}));
    for (count, violated, expected) in [
        // The second gadget has no window, since it has no errors.
        (2, vec![0, 1], vec![true, false]),
        // The second window has an error for both of its checks or none. Nothing is left for the last one.
        (3, vec![0, 1], vec![true, true, false]),
        // The second window explains its check by errors beyond it, which hands the problem on to the third one.
        (4, vec![0, 1], vec![true, false, true, false]),
    ] {
        let input = open_chain(count);
        let coordinator = BlockCoordinator::new(small_config(0), DynDecoder::Native(Arc::new(decoder())));
        coordinator.load_library(Request::new(types(&input))).await.unwrap();
        for _ in 0..2 {
            let (corrections, uncorrected) = what_is_corrected(&coordinator, &input, &violated).await;
            assert_eq!(uncorrected, expected, "{count} gadgets");
            assert_eq!(
                corrections,
                if count == 4 {
                    vec![0, 1, 0, 0]
                } else {
                    vec![0; expected.len()]
                }
            );
        }
    }
}

/// The same with the window coordinator, for each way in which it calls the decoder. Its windows reach one gadget further,
/// and the last one commits two.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_window_coordinator_goes_on_after_the_decoder_gave_up() {
    use crate::coordinator::WindowCoordinator;
    for (persistent, loss_strategy, assert) in [
        (false, "reweight", true),
        (true, "reweight", false),
        (false, "handoff", false),
        (true, "handoff", true),
    ] {
        let config = serde_json::json!({
            "buffer_radius": 1,
            "lookahead_radius": 0,
            "persistent_decoder": persistent,
            "loss_strategy": loss_strategy,
            "assert_parity_factor": assert,
        });
        for (input, violated, corrections, uncorrected) in [
            (
                forward_chain(4),
                vec![0, 1],
                vec![0, 1, 1, 1],
                vec![true, false, false, false],
            ),
            (open_chain(3), vec![0, 1], vec![0; 3], vec![true; 3]),
            (open_chain(4), vec![0, 1], vec![0; 4], vec![true, true, false, false]),
            // The second window hands the problem on to the third one.
            (
                open_chain(5),
                vec![0, 1],
                vec![0, 1, 0, 0, 0],
                vec![true, false, true, false, false],
            ),
        ] {
            let input = closed(input);
            let decoder = Decoder::with_instance::<GivesUp>(serde_json::json!({"parallel": 2}));
            let coordinator = WindowCoordinator::new(config.clone(), DynDecoder::Native(Arc::new(decoder))).into_shared();
            coordinator.load_library(Request::new(types(&input))).await.unwrap();
            for _ in 0..2 {
                let found = what_is_corrected(&*coordinator, &input, &violated).await;
                assert_eq!(found, (corrections.clone(), uncorrected.clone()), "{config} {violated:?}");
                // The next shot knows nothing about it.
                let count = corrections.len();
                assert_eq!(
                    what_is_corrected(&*coordinator, &input, &[]).await,
                    (vec![0; count], vec![false; count])
                );
                // If the decoder gives up on no window, a check without an explanation is an error.
                let readouts = run_shot(&*coordinator, &input, &from_sparse_indices(count as u64, &[0])).await;
                let is_open = input.error_model_types[1].errors.is_empty();
                assert_eq!(readouts.is_err(), is_open, "{config}");
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_window_coordinator_accepts_other_answers_only_after_the_decoder_gave_up() {
    use crate::coordinator::WindowCoordinator;
    let input = closed(open_chain(3));
    let run = async |first, second| {
        let mock = Arc::new(MockDecoder::new());
        mock.set_result(vec![0xC0], first).await;
        mock.set_result(vec![0x40], second).await;
        let config = serde_json::json!({"buffer_radius": 1, "lookahead_radius": 0});
        let coordinator = WindowCoordinator::new(config, DynDecoder::Mock(mock)).into_shared();
        coordinator.load_library(Request::new(types(&input))).await.unwrap();
        let readouts = run_shot(&*coordinator, &input, &from_sparse_indices(3, &[0, 1])).await?;
        Ok::<_, String>(readouts.iter().map(|readouts| readouts.uncorrected).collect::<Vec<_>>())
    };
    let gave_up = || {
        Ok(ParityFactor {
            gave_up: true,
            ..Default::default()
        })
    };
    // Edge 0 explains both checks of the second window, but only one of them fires.
    for second in [
        Ok(ParityFactor::default()),
        Ok(vec![0].into()),
        Err(Status::internal("no matching")),
    ] {
        assert_eq!(run(gave_up(), second).await.unwrap(), [true; 3]);
    }
    let error = run(gave_up(), Err(Status::unavailable("no decoder"))).await.unwrap_err();
    assert!(error.contains("no decoder"), "{error}");
    let error = run(Err(Status::internal("no matching")), gave_up()).await.unwrap_err();
    assert!(error.contains("no matching"), "{error}");
}

/// Gives up on about a third of the nonzero syndromes, and otherwise solves the window with MWPM.
struct OftenGivesUp(crate::decoder::mwpm_decoder::MwpmDecoderInstance);

static GAVE_UP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

impl DecoderInstance for OftenGivesUp {
    fn new(graph: &DecodingHypergraph, config: &serde_json::Value) -> Self {
        Self(DecoderInstance::new(graph, config))
    }

    fn decode(&mut self, request: DecodeRequest<'_>) -> Result<ParityFactor, DecodeError> {
        let bytes = request.syndrome.data.iter().map(|&byte| u64::from(byte));
        let hash = bytes.fold(request.syndrome.size, |hash, byte| hash * 31 + byte);
        let gave_up = request.syndrome.data.iter().any(|&byte| byte != 0) && hash % 3 == 0;
        if gave_up {
            GAVE_UP.store(true, std::sync::atomic::Ordering::Relaxed);
            return Ok(ParityFactor {
                gave_up,
                ..Default::default()
            });
        }
        self.0.decode(request)
    }

    fn reset(&mut self) {
        self.0.reset();
    }
}

/// All checks are those of errors that happened, so only a missing correction can leave one without an explanation.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn random_shots_end_and_say_whether_the_decoder_gave_up() {
    async fn run(
        coordinator: &impl Coordinator<DecodeBatchStream = coordinator::ReadoutStream>,
        is_open: bool,
        rng: &mut impl rand::Rng,
        name: &str,
    ) -> usize {
        const COUNT: u64 = 7;
        let input = closed(if is_open { open_chain(COUNT) } else { forward_chain(COUNT) });
        coordinator.load_library(Request::new(types(&input))).await.unwrap();
        let mut given_up = 0;
        for _ in 0..10 {
            let mut violated = from_sparse_indices(COUNT, &[]);
            for error in (0..COUNT - u64::from(is_open)).filter(|_| rng.next_u32() % 10 < 3) {
                for check in error..(error + 2).min(COUNT) {
                    crate::misc::bit_vector::flip_bit(&mut violated, check);
                }
            }
            GAVE_UP.store(false, std::sync::atomic::Ordering::Relaxed);
            let shot = run_shot(coordinator, &input, &violated);
            let readouts = tokio::time::timeout(std::time::Duration::from_secs(60), shot).await;
            let readouts = readouts.unwrap_or_else(|_| panic!("{name} does not end: {violated:?}"));
            let readouts = readouts.unwrap_or_else(|error| panic!("{name}: {violated:?}: {error}"));
            let gave_up = GAVE_UP.load(std::sync::atomic::Ordering::Relaxed);
            let is_marked = readouts.iter().any(|readouts| readouts.uncorrected);
            assert_eq!(is_marked, gave_up, "{name}: {violated:?}");
            given_up += usize::from(gave_up);
        }
        given_up
    }
    let decoder = || {
        let decoder = Decoder::with_instance::<OftenGivesUp>(serde_json::json!({"parallel": 2}));
        DynDecoder::Native(Arc::new(decoder))
    };
    let mut rng = <rand_xoshiro::Xoshiro256StarStar as rand::SeedableRng>::seed_from_u64(1);
    let mut given_up = 0;
    for is_open in [false, true] {
        let block = BlockCoordinator::new(small_config(0), decoder());
        given_up += run(&block, is_open, &mut rng, &format!("block, open: {is_open}")).await;
        block.cancel_pending().await;
        // The lookahead counts only with a buffer.
        for setting in (0..36).filter(|setting| setting % 3 > 0 || setting / 3 % 3 == 0) {
            let config = serde_json::json!({
                "buffer_radius": setting % 3,
                "lookahead_radius": setting / 3 % 3,
                "persistent_decoder": setting / 9 % 2 == 0,
                "loss_strategy": if setting / 18 == 0 { "reweight" } else { "handoff" },
                "assert_parity_factor": true,
            });
            let window = crate::coordinator::WindowCoordinator::new(config.clone(), decoder()).into_shared();
            given_up += run(&*window, is_open, &mut rng, &format!("{config}, open: {is_open}")).await;
        }
    }
    assert!(given_up > 100, "{given_up}");
}

/// The tests of the block and the window coordinator with a broken decoder, in a process of their own.
#[test]
fn a_decoder_that_fails_after_it_gave_up_is_not_hidden() {
    for test in [
        "only_a_decoder_that_says_so_may_leave_checks_violated",
        "the_window_coordinator_accepts_other_answers_only_after_the_decoder_gave_up",
    ] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--nocapture", "--exact"])
            .arg(format!("coordinator::block_coordinator::tests::{test}"))
            .output()
            .unwrap();
        let printed = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{printed}");
        assert!(
            printed
                .contains("warning: the decoder failed after it had given up on an earlier window (1x so far): no matching"),
            "{printed}"
        );
    }
}

/// Nothing in the last window flips one of its checks. Its other check is still corrected.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_check_without_an_error_does_not_stop_its_window_after_the_decoder_gave_up() {
    use bin::instruction::Create;
    let mut input = forward_chain(3);
    let mut doubled = input.check_model_types[0].clone();
    doubled.ctype = 3;
    doubled.checks.push(doubled.checks[0].clone());
    input.check_model_types.push(doubled);
    if let Some(Create::CheckModel(model)) = &mut input.program[7].create {
        model.ctype = 3;
    }
    // Only an error of the second gadget flips the new check.
    let mut reaching = input.error_model_types[0].clone();
    reaching.etype = 3;
    reaching.errors.push(reaching.errors[0].clone());
    reaching.errors[1].checks[1].check_index = 1;
    input.error_model_types.push(reaching);
    if let Some(Create::ErrorModel(model)) = &mut input.program[5].create {
        model.etype = 3;
    }
    let decoder = Decoder::with_instance::<GivesUp>(serde_json::json!({"parallel": 2}));
    let coordinator = BlockCoordinator::new(small_config(0), DynDecoder::Native(Arc::new(decoder)));
    coordinator.load_library(Request::new(types(&input))).await.unwrap();
    for _ in 0..2 {
        let (corrections, uncorrected) = what_is_corrected(&coordinator, &input, &[1, 2]).await;
        assert_eq!((corrections, uncorrected), (vec![0, 0, 1], vec![false, true, true]));
    }
    coordinator.cancel_pending().await;
}

/// An empty or wrong correction is accepted only after another window without one, and only if it does not say so itself.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn only_a_decoder_that_says_so_may_leave_checks_violated() {
    let gave_up = || {
        Ok(ParityFactor {
            gave_up: true,
            ..Default::default()
        })
    };
    let input = open_chain(3);
    let run = async |first, second| {
        let mock = Arc::new(MockDecoder::new());
        mock.set_result(vec![0xC0], first).await;
        mock.set_result(vec![0x80], second).await;
        let coordinator = BlockCoordinator::new(small_config(0), DynDecoder::Mock(mock));
        coordinator.load_library(Request::new(types(&input))).await.unwrap();
        let readouts = run_shot(&coordinator, &input, &from_sparse_indices(3, &[0, 1])).await;
        coordinator.cancel_pending().await;
        readouts.map(|readouts| readouts.iter().map(|readouts| readouts.uncorrected).collect::<Vec<_>>())
    };
    let none = || Ok(ParityFactor::default());
    let error = run(none(), none()).await.unwrap_err();
    assert!(error.contains("does not match the compiled syndrome"), "{error}");
    let broken = || Err(Status::internal("no matching"));
    let error = run(broken(), none()).await.unwrap_err();
    assert!(error.contains("no matching"), "{error}");
    // Edge 0 explains both checks of the second window, but only one of them fires.
    for second in [none(), broken(), gave_up(), Ok(vec![0].into())] {
        assert_eq!(run(gave_up(), second).await.unwrap(), [true, true, false]);
    }
    let error = run(gave_up(), Err(Status::unavailable("no decoder"))).await.unwrap_err();
    assert!(error.contains("no decoder"), "{error}");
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
    let in_time = std::time::Duration::from_secs(5);
    let duplicate = tokio::time::timeout(in_time, coordinator.decode(Request::new(requests[0].clone())))
        .await
        .expect("a repeated decode is answered")
        .unwrap_err();
    assert_eq!(duplicate.code(), tonic::Code::AlreadyExists);
    let reversed = tokio::time::timeout(in_time, collect(reversed))
        .await
        .expect("every decode is answered");
    assert_eq!(reversed.unwrap(), expected);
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
fn readout_histories_cover_the_lookback_and_every_live_readout() {
    for (slots, readouts) in [(1, 0), (3, 5), (1 << 10, 1 << 10)] {
        let required = super::constants::READOUT_LOOKBACK + slots * readouts;
        let history = super::readout_history(slots, readouts).unwrap();
        assert!(history.is_power_of_two(), "{slots} slots of {readouts}");
        assert!((required..2 * required).contains(&history), "{slots} slots of {readouts}");
    }
    let limit = usize::try_from(super::constants::MAX_READOUT_HISTORY).unwrap();
    let largest = (limit - super::constants::READOUT_LOOKBACK) >> 16;
    assert_eq!(super::readout_history(1 << 16, largest), Some(limit));
    assert_eq!(super::readout_history(1 << 16, largest + 1), None);
    assert_eq!(super::readout_history(usize::MAX, usize::MAX), None);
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

#[test]
fn projected_remote_checks_preserve_their_bias() {
    let mut input = read_through();
    let error_type = input.error_model_types.iter_mut().find(|kind| kind.etype == 6).unwrap();
    error_type.remote_check_models.push(bin::error_model_type::RemoteCheckModel {
        absolute_cid: Some(3),
        check_bias: 1,
        ..Default::default()
    });
    error_type.errors.push(bin::error_model_type::Error {
        checks: vec![bin::error_model_type::RemoteCheck {
            remote_check_model: Some(0),
            check_index: 0,
        }],
        probability: 0.123,
        ..Default::default()
    });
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
    assert!(
        window
            .template
            .graph
            .hyperedges
            .iter()
            .any(|edge| edge.vertices == [2] && edge.probability.to_bits() == 0.123_f64.to_bits())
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

/// Gadget `gadget` followed by its check model of type `ctype` and its error model of type `etype`.
fn modeled(gadget: bin::Gadget, ctype: u64, etype: u64) -> [bin::Instruction; 3] {
    use bin::instruction::Create;
    let gid = gadget.gid;
    [
        bin::Instruction {
            create: Some(Create::Gadget(gadget)),
        },
        bin::Instruction {
            create: Some(Create::CheckModel(bin::CheckModel {
                gid,
                cid: gid,
                ctype,
                ..Default::default()
            })),
        },
        bin::Instruction {
            create: Some(Create::ErrorModel(bin::ErrorModel {
                eid: gid,
                cid: gid,
                etype,
                ..Default::default()
            })),
        },
    ]
}

/// Gadget `gid` of type `gtype` without inputs.
fn gadget(gid: u64, gtype: u64) -> bin::Gadget {
    bin::Gadget {
        gid,
        gtype,
        ..Default::default()
    }
}

/// A check of measurement `index` of its own gadget.
fn own_check(index: u64) -> bin::check_model_type::Check {
    bin::check_model_type::Check {
        measurements: vec![bin::check_model_type::RemoteMeasurement {
            measurement_index: index,
            ..Default::default()
        }],
        ..Default::default()
    }
}

/// An error flipping check 0 of remote check model `remote`, or of its own gadget.
fn flip(remote: Option<u64>) -> bin::error_model_type::Error {
    bin::error_model_type::Error {
        checks: vec![bin::error_model_type::RemoteCheck {
            remote_check_model: remote,
            check_index: 0,
        }],
        probability: 0.01,
        ..Default::default()
    }
}

/// A planner for the types of `library`.
fn planner(library: &bin::Library) -> super::planner::Planner {
    let program_types = Arc::new(super::types::LibraryTypes::new(&types(library)).unwrap());
    super::planner::Planner::new(program_types, 16, super::plans::TemplateCache::default())
}

/// Plan `library`'s program, returning each planned window's gadget and error support.
fn planned_supports(library: &bin::Library) -> Result<Vec<(usize, Vec<usize>)>, String> {
    let mut planner = planner(library);
    let mut supports = Vec::new();
    for instruction in &library.program {
        planner.add(instruction.create.clone().ok_or("empty program instruction")?)?;
        planner.advance(&mut |entry| {
            if let super::planner::Entry::Window(window) = entry {
                supports.push((window.gid, window.plans.error.support.clone()));
            }
            Ok(())
        })?;
    }
    Ok(supports)
}

/// The first gadget of `library`, to live in `slot`, with its planned window,
/// whose predecessors live in `predecessor_slots`.
fn first_gadget(
    library: &bin::Library,
    slots: &super::slots::Slots,
    slot: usize,
    predecessor_slots: Vec<usize>,
) -> super::slots::LiveGadget {
    use super::planner::Entry;
    let mut planner = planner(library);
    let (mut block, mut window) = (None, None);
    for instruction in &library.program[..3] {
        planner.add(instruction.create.clone().unwrap()).unwrap();
        planner
            .advance(&mut |entry| {
                match entry {
                    Entry::Block(entry) => block = Some(entry),
                    Entry::Window(entry) => window = Some(entry),
                    Entry::Release(_) => {}
                }
                Ok(())
            })
            .unwrap();
    }
    let block = block.unwrap();
    let live = super::slots::LiveGadget {
        gid: block.gid,
        plan: block.plan,
        check_plan: block.check_plan,
        measurement_start: slots.measurement_start(slot),
        source_starts: Vec::new(),
        input_slots: Vec::new(),
        window: std::sync::OnceLock::new(),
        syndrome: std::sync::OnceLock::new(),
        correction: std::sync::OnceLock::new(),
        frame: std::sync::OnceLock::new(),
    };
    let resolved = super::slots::ResolvedWindow {
        plans: window.unwrap().plans,
        check_slots: vec![slot],
        predecessor_slots,
    };
    assert!(live.window.set(resolved).is_ok());
    live
}

/// Wait until the windows of the first `count` gadgets are registered, each in
/// the slot of its program position, as no gadget was freed yet.
async fn wait_for_windows(coordinator: &BlockCoordinator, count: usize) {
    let slots = Arc::clone(coordinator.slots.lock().unwrap().as_ref().unwrap());
    let registered = |slot| slots.gadget(slot).is_ok_and(|live| live.window.get().is_some());
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while !(0..count).all(registered) {
            tokio::time::sleep(std::time::Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("every window is registered");
}

#[test]
fn planning_names_gadgets_referenced_after_their_release_or_before_their_execution() {
    let input = chain(20);
    let mut planner = planner(&input);
    for instruction in input.program {
        planner.add(instruction.create.unwrap()).unwrap();
        planner.advance(&mut |_| Ok(())).unwrap();
    }
    let check_model = |gid| {
        bin::instruction::Create::CheckModel(bin::CheckModel {
            gid,
            cid: gid,
            ctype: 1,
            ..Default::default()
        })
    };
    let released = planner.add(check_model(1)).unwrap_err();
    assert!(
        released.starts_with("gadget 1 is referenced after it was released"),
        "{released}"
    );
    let early = planner.add(check_model(21)).unwrap_err();
    assert_eq!(early, "gadget 21 is referenced before it is executed");
}

#[test]
fn typed_models_must_match_their_gadget_and_check_types() {
    let mut input = chain(3);
    for kind in &mut input.check_model_types {
        kind.gtype = kind.ctype;
    }
    let mut first = input.error_model_types[0].clone();
    first.etype = 2;
    first.ctype = 2;
    input.error_model_types[0].ctype = 1;
    input.error_model_types.push(first);
    if let Some(bin::instruction::Create::ErrorModel(model)) = &mut input.program[2].create {
        model.etype = 2;
    }
    assert_eq!(planned_supports(&input).unwrap().len(), 3);
    let mut other_gadget = input.clone();
    other_gadget.check_model_types[0].gtype = 2;
    assert_eq!(planned_supports(&other_gadget).unwrap_err(), "check/gadget type mismatch");
    let mut other_check = input;
    other_check.error_model_types[0].ctype = 2;
    assert_eq!(planned_supports(&other_check).unwrap_err(), "error/check type mismatch");
}

#[test]
fn error_frame_corrections_must_fit_their_gadgets() {
    for (residual, readout) in [(1, 0), (0, 1)] {
        let mut input = chain(2);
        let error = &mut input.error_model_types[0].errors[0];
        error.residual = vec![residual];
        error.readout_flips = vec![readout];
        assert_eq!(
            planned_supports(&input).unwrap_err(),
            "error frame correction is out of range"
        );
    }
}

#[test]
fn measurement_biases_must_leave_the_measurements_checks_read() {
    for (bias, error) in [
        (2, "check references an unavailable measurement"),
        (3, "measurement bias out of range"),
    ] {
        let mut input = padded_chain(2);
        input.check_model_types[0].remote_gadgets[0].measurement_bias = bias;
        assert_eq!(planned_supports(&input).unwrap_err(), error, "bias {bias}");
    }
}

/// Gadgets without ports, each measuring once and checking that measurement,
/// whose errors touch their own check and, by absolute ID, the checks of the
/// gadgets listed for them.
fn unported(touched: &[&[u64]]) -> bin::Library {
    let mut library = bin::Library {
        gadget_types: vec![bin::GadgetType {
            gtype: 1,
            measurements: vec![bin::gadget_type::Measurement::default()],
            ..Default::default()
        }],
        check_model_types: vec![bin::CheckModelType {
            ctype: 1,
            checks: vec![own_check(0)],
            ..Default::default()
        }],
        ..Default::default()
    };
    for (gid, cids) in (1..).zip(touched) {
        library.error_model_types.push(bin::ErrorModelType {
            etype: gid,
            remote_check_models: cids
                .iter()
                .map(|&cid| bin::error_model_type::RemoteCheckModel {
                    absolute_cid: Some(cid),
                    ..Default::default()
                })
                .collect(),
            errors: std::iter::once(flip(None))
                .chain((0..).take(cids.len()).map(|remote| flip(Some(remote))))
                .collect(),
            ..Default::default()
        });
        library.program.extend(modeled(gadget(gid, 1), 1, gid));
    }
    library
}

#[test]
fn errors_reach_later_gadgets_by_absolute_id_but_not_earlier_ones() {
    let supports = planned_supports(&unported(&[&[2], &[]])).unwrap();
    assert_eq!(supports, [(0, vec![0, 1]), (1, vec![1])]);
    let own = planned_supports(&unported(&[&[1], &[]])).unwrap();
    assert_eq!(own, [(0, vec![0]), (1, vec![1])], "an error may name its own check model");
    let error = planned_supports(&unported(&[&[], &[1]])).unwrap_err();
    assert!(
        error.contains("an error of gadget 2 touches a check of earlier gadget 1"),
        "{error}"
    );
}

#[test]
fn error_paths_continue_only_from_earlier_entries() {
    use bin::error_model_type::{RemoteCheckModel, remote_check_model::Port};
    let mut input = forward_chain(4);
    let error_type = &mut input.error_model_types[0];
    error_type.remote_check_models.push(RemoteCheckModel {
        previous_remote_check_model: Some(0),
        port: Some(Port::Output(0)),
        ..Default::default()
    });
    let mut farther = error_type.errors[0].clone();
    farther.checks[1].remote_check_model = Some(1);
    error_type.errors.push(farther);
    assert_eq!(planned_supports(&input).unwrap()[0], (0, vec![0, 1, 2]));
    input.error_model_types[0].remote_check_models[1].previous_remote_check_model = Some(1);
    assert_eq!(
        planned_supports(&input).unwrap_err(),
        "remote check paths must refer to earlier path entries"
    );
}

#[test]
fn errors_reaching_a_gadget_twice_read_its_checks_once() {
    let mut input = forward_chain(4);
    let error_type = &mut input.error_model_types[0];
    error_type.remote_check_models.push(error_type.remote_check_models[0].clone());
    let mut again = error_type.errors[0].clone();
    again.checks[1].remote_check_model = Some(1);
    error_type.errors.push(again);
    let mut supports = planned_supports(&input).unwrap();
    supports.sort_unstable();
    assert_eq!(supports, [(0, vec![0, 1]), (1, vec![1, 2]), (2, vec![2, 3]), (3, vec![3])]);
}

#[test]
fn conditional_corrections_read_back_only_the_readout_lookback() {
    use super::constants::READOUT_LOOKBACK;
    const READOUTS: usize = 1 << 12;
    let library = bin::Library {
        gadget_types: vec![
            bin::GadgetType {
                gtype: 1,
                readouts: vec![bin::gadget_type::Readout::default(); READOUTS],
                readout_propagation: Some(zeros(READOUTS, 1)),
                ..Default::default()
            },
            bin::GadgetType {
                gtype: 2,
                ..Default::default()
            },
        ],
        check_model_types: vec![bin::CheckModelType {
            ctype: 1,
            ..Default::default()
        }],
        error_model_types: vec![bin::ErrorModelType {
            etype: 1,
            ..Default::default()
        }],
        ..Default::default()
    };
    let reader = |gid: usize, read: u64, index: usize| bin::Gadget {
        gid: u64::try_from(gid).unwrap(),
        gtype: 2,
        modifier: Some(bin::GadgetModifier {
            remote_conditional_correction: Some(bin::RemoteConditionalCorrection {
                remote_readouts: vec![bin::remote_conditional_correction::RemoteReadout {
                    gid: read,
                    readout_index: u64::try_from(index).unwrap(),
                }],
                correction: Some(zeros(0, 1)),
            }),
            ..Default::default()
        }),
        ..Default::default()
    };
    // The readouts of all but the first two gadgets fit the lookback.
    let gadgets = READOUT_LOOKBACK / READOUTS + 2;
    let mut program: Vec<bin::Instruction> = (1..=u64::try_from(gadgets).unwrap())
        .flat_map(|gid| modeled(gadget(gid, 1), 1, 1))
        .collect();
    program.extend(modeled(reader(gadgets + 1, 3, READOUTS - 1), 1, 1));
    let mut planner = planner(&library);
    let mut read = None;
    for instruction in program {
        planner.add(instruction.create.unwrap()).unwrap();
        planner
            .advance(&mut |entry| {
                if let super::planner::Entry::Block(block) = entry
                    && block.gid == gadgets
                {
                    let readout = &block.plan.remote_readouts[0];
                    read = Some((readout.gid, readout.start, readout.index));
                }
                Ok(())
            })
            .unwrap();
    }
    assert_eq!(read, Some((2, 2 * READOUTS, 3 * READOUTS - 1)));
    let create = bin::instruction::Create::Gadget(reader(gadgets + 2, 2, 0));
    assert_eq!(
        planner.add(create).unwrap_err(),
        format!(
            "gadget {} reads a readout of gadget 2 that is not among the last {READOUT_LOOKBACK} readouts",
            gadgets + 2
        )
    );
}

#[test]
fn windows_without_active_checks_or_inherited_flips_are_quiet() {
    use super::tasks::{Correction, Syndrome};
    let input = chain(1);
    let slots = super::slots::Slots::new(5, 1, 64);
    for (slot, flips) in [(0, Vec::new()), (1, vec![(0, 0)])] {
        let live = first_gadget(&input, &slots, slot, Vec::new());
        let mut correction = Correction::empty(&live.plan.frame, 0);
        correction.flips = flips;
        assert!(live.correction.set(correction).is_ok());
        slots.place(slot, live);
    }
    // Each window's slot, its own active checks, its predecessor's slot, and whether it is quiet.
    for (slot, count, predecessor, quiet) in [(2, 0, 0, true), (3, 1, 0, false), (4, 0, 1, false)] {
        let live = first_gadget(&input, &slots, slot, vec![predecessor]);
        let syndrome = Syndrome {
            bits: vec![if count == 0 { 0 } else { 0x80 }],
            count,
        };
        assert!(live.syndrome.set(syndrome).is_ok());
        slots.place(slot, live);
        let live = slots.gadget(slot).unwrap();
        let resolved = live.resolved_window().unwrap();
        assert_eq!(super::tasks::window_is_quiet(&slots, resolved).unwrap(), quiet, "slot {slot}");
    }
}

#[test]
fn slots_keep_a_readout_history_and_hand_back_their_gadgets() {
    use super::constants::{FRAME, WINDOW, task};
    use binar::BitwiseMut as _;
    let wide = super::slots::Slots::new(4, 3, 64);
    assert_eq!(wide.measurement_start(2), 48, "two slots of three bytes");
    let slots = super::slots::Slots::new(4, 1, 128);
    let readouts = |bits: &[bool]| {
        let mut readouts = binar::BitVec::zeros(bits.len());
        for (index, &bit) in bits.iter().enumerate() {
            readouts.assign_index(index, bit);
        }
        readouts
    };
    let history = |places: std::ops::Range<usize>| places.map(|place| slots.readout(place)).collect::<Vec<_>>();
    slots.record_readouts(5, &readouts(&[true, false, true]), 7);
    slots.record_readouts(126, &readouts(&[true, true, false, true]), 9);
    assert_eq!(history(4..8), [false, true, false, true]);
    assert_eq!(history(125..130), [false, true, true, false, true]);
    let inputs = [5, 126, 126 + 128].map(|start| slots.readout_input(start));
    assert_eq!(inputs, [7, 9, 9]);
    slots.record_readouts(5, &readouts(&[false, true]), 3);
    assert_eq!(history(4..8), [false, false, true, true]);
    assert_eq!(slots.readout_input(5), 3);

    slots.place(2, first_gadget(&chain(1), &slots, 2, Vec::new()));
    assert_eq!(slots.describe_task(task(2, WINDOW)), "task 1 of gadget 1");
    assert_eq!(slots.describe_task(task(1, FRAME)), "task 2 of slot 1");
    assert_eq!(slots.vacate(2).map(|live| live.gid), Some(0));
    assert!(slots.vacate(2).is_none());
    assert!(slots.gadget(2).is_err());
}

/// A gadget whose two output ports carry one and two frame bits, the last set
/// by its second measurement, and a gadget consuming its second port whose
/// readouts are the parity of its two measurements and its input's second bit.
fn wide_ports() -> bin::Library {
    let port = |ptype| bin::gadget_type::Port {
        ptype,
        ..Default::default()
    };
    let observables = |count| bin::PortType {
        ptype: count,
        observables: vec![bin::port_type::Observable::default(); usize::try_from(count).unwrap()],
        ..Default::default()
    };
    let mut physical = zeros(3, 2);
    append_bit(&mut physical, 2, 1);
    let mut input_readout = zeros(2, 3);
    append_bit(&mut input_readout, 1, 1);
    let measurements = vec![bin::gadget_type::Measurement::default(); 2];
    let mut library = bin::Library {
        port_types: vec![observables(1), observables(2)],
        gadget_types: vec![
            bin::GadgetType {
                gtype: 1,
                outputs: vec![port(1), port(2)],
                measurements: measurements.clone(),
                correction_propagation: Some(zeros(3, 1)),
                physical_correction: Some(physical),
                ..Default::default()
            },
            bin::GadgetType {
                gtype: 2,
                inputs: vec![port(2)],
                measurements,
                readouts: vec![
                    bin::gadget_type::Readout {
                        measurement_indices: vec![0, 1],
                        ..Default::default()
                    },
                    bin::gadget_type::Readout::default(),
                ],
                readout_propagation: Some(input_readout),
                ..Default::default()
            },
        ],
        check_model_types: vec![bin::CheckModelType {
            ctype: 1,
            ..Default::default()
        }],
        error_model_types: vec![bin::ErrorModelType {
            etype: 1,
            ..Default::default()
        }],
        ..Default::default()
    };
    library.program.extend(modeled(gadget(1, 1), 1, 1));
    let consumer = bin::Gadget {
        connectors: vec![bin::gadget::Connector { gid: 1, port: 1 }],
        ..gadget(2, 2)
    };
    library.program.extend(modeled(consumer, 1, 1));
    library
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn frames_read_every_bit_of_wide_ports_and_every_measurement_of_a_readout() {
    let input = wide_ports();
    let coordinator = coordinator();
    coordinator.load_library(Request::new(types(&input))).await.unwrap();
    // The first gadget measures 0 and 1, the second 1 and 1.
    let readouts = run_shot(&coordinator, &input, &from_sparse_indices(4, &[1, 2, 3]))
        .await
        .unwrap();
    let bits: Vec<Vec<bool>> = readouts
        .iter()
        .map(|readout| {
            let bits = readout.readouts.as_ref().unwrap();
            (0..bits.size).map(|index| get_bit(bits, index)).collect()
        })
        .collect();
    assert_eq!(bits, [vec![], vec![false, true]]);
    let latest: Vec<u64> = readouts.iter().map(|readout| readout.latest_input_gid).collect();
    assert_eq!(latest, [1, 2]);
    coordinator.cancel_pending().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn frames_place_each_input_connection_after_the_previous_ones() {
    let mut input = wide_ports();
    // A consumer of both ports, whose readout is its third input bit: the second
    // bit of the second port, which follows the first port's one bit.
    let mut third_input_bit = zeros(1, 4);
    append_bit(&mut third_input_bit, 0, 2);
    input.gadget_types.push(bin::GadgetType {
        gtype: 3,
        inputs: input.gadget_types[0].outputs.clone(),
        readouts: vec![bin::gadget_type::Readout::default()],
        readout_propagation: Some(third_input_bit),
        ..Default::default()
    });
    input.program.truncate(3);
    let consumer = bin::Gadget {
        connectors: vec![
            bin::gadget::Connector { gid: 1, port: 0 },
            bin::gadget::Connector { gid: 1, port: 1 },
        ],
        ..gadget(2, 3)
    };
    input.program.extend(modeled(consumer, 1, 1));
    let coordinator = coordinator();
    coordinator.load_library(Request::new(types(&input))).await.unwrap();
    // The first gadget's second measurement sets its second port's second bit.
    let readouts = run_shot(&coordinator, &input, &from_sparse_indices(2, &[1])).await.unwrap();
    let bits: Vec<Vec<bool>> = readouts
        .iter()
        .map(|readout| {
            let bits = readout.readouts.as_ref().unwrap();
            (0..bits.size).map(|index| get_bit(bits, index)).collect()
        })
        .collect();
    assert_eq!(bits, [vec![], vec![true]]);
    coordinator.cancel_pending().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn windows_read_gadgets_without_checks() {
    let mut input = forward_chain(3);
    input.check_model_types[1].checks.clear();
    let mut forward_only = input.error_model_types[0].clone();
    forward_only.etype = 3;
    forward_only.errors[0].checks.remove(0);
    input.error_model_types.push(forward_only);
    if let Some(bin::instruction::Create::ErrorModel(model)) = &mut input.program[2].create {
        model.etype = 3;
    }
    let coordinator = coordinator();
    coordinator.load_library(Request::new(types(&input))).await.unwrap();
    // The first gadget's error flips only the second gadget's check.
    let readouts = run_shot(&coordinator, &input, &from_sparse_indices(3, &[1])).await.unwrap();
    let counts: Vec<_> = readouts
        .iter()
        .map(|readout| (readout.syndrome_count, readout.correction_count))
        .collect();
    assert_eq!(counts, [(0, 1), (1, 0), (0, 0)]);
    coordinator.cancel_pending().await;
}

/// `forward_chain(count)` whose gadgets measure three times, checking each
/// measurement, and whose errors flip their own first check and, through a
/// check bias of one, the next gadget's last.
fn biased_chain(count: u64) -> bin::Library {
    let mut input = forward_chain(count);
    for kind in &mut input.gadget_types {
        kind.measurements = vec![bin::gadget_type::Measurement::default(); 3];
        kind.physical_correction = Some(zeros(1, 3));
    }
    for kind in &mut input.check_model_types {
        kind.checks = (0..3).map(own_check).collect();
    }
    let error_type = &mut input.error_model_types[0];
    error_type.remote_check_models[0].check_bias = 1;
    error_type.errors[0].checks[1].check_index = 1;
    input
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn corrections_flip_the_biased_checks_their_errors_reach() {
    let input = biased_chain(3);
    let coordinator = coordinator();
    coordinator.load_library(Request::new(types(&input))).await.unwrap();
    for fault in 0..2 {
        // The fault flips the first measurement of gadget `fault` and the last of the next one.
        let outcomes = from_sparse_indices(9, &[3 * fault, 3 * fault + 5]);
        let readouts = run_shot(&coordinator, &input, &outcomes).await.unwrap();
        let counts: Vec<_> = readouts
            .iter()
            .map(|readout| {
                (
                    readout.syndrome_count,
                    readout.correction_count,
                    readout.correction_weight > 0.0,
                )
            })
            .collect();
        let expected: Vec<_> = (0..3)
            .map(|gid| {
                (
                    u64::from(gid == fault || gid == fault + 1),
                    u64::from(gid == fault),
                    gid == fault,
                )
            })
            .collect();
        assert_eq!(counts, expected, "fault {fault}");
    }
    coordinator.cancel_pending().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_failed_task_fails_the_shot_naming_its_gadget() {
    let mut input = chain(6);
    let mut doubled = input.check_model_types[0].clone();
    doubled.ctype = 3;
    doubled.checks.push(doubled.checks[0].clone());
    input.check_model_types.push(doubled);
    // No error explains gadget 5's second check.
    if let Some(bin::instruction::Create::CheckModel(model)) = &mut input.program[13].create {
        model.ctype = 3;
    }
    let coordinator = coordinator();
    coordinator.load_library(Request::new(types(&input))).await.unwrap();
    execute_all(&coordinator, &input).await.unwrap();
    wait_for_windows(&coordinator, 6).await;
    let requests = gadget_outcomes(&input, &from_sparse_indices(6, &[4]));
    let stream = coordinator
        .decode_batch(Request::new(coordinator::OutcomesBatch {
            outcomes: requests.clone(),
        }))
        .await
        .unwrap()
        .into_inner();
    let error = tokio::time::timeout(std::time::Duration::from_secs(10), collect(stream))
        .await
        .expect("the failure answers every decode")
        .unwrap_err();
    let failure = "task 1 of gadget 5 failed: active syndrome has no modelled error in its block window";
    assert!(error.contains(failure), "{error}");
    let later = coordinator.decode(Request::new(requests[0].clone())).await.unwrap_err();
    assert!(later.message().contains(failure), "{later:?}");
    coordinator.cancel_pending().await;
}

/// Gadgets without ports, each measuring once and checking that measurement
/// with check type `ctype`, with a readout of it if `readout`, and with errors
/// flipping it if `errors`.
fn independent(gadgets: &[(u64, bool, bool)]) -> bin::Library {
    let mut library = bin::Library {
        gadget_types: vec![
            bin::GadgetType {
                gtype: 1,
                measurements: vec![bin::gadget_type::Measurement::default()],
                ..Default::default()
            },
            bin::GadgetType {
                gtype: 2,
                measurements: vec![bin::gadget_type::Measurement::default()],
                readouts: vec![bin::gadget_type::Readout {
                    measurement_indices: vec![0],
                    ..Default::default()
                }],
                readout_propagation: Some(zeros(1, 1)),
                ..Default::default()
            },
        ],
        check_model_types: [1, 2]
            .map(|ctype| bin::CheckModelType {
                ctype,
                checks: vec![own_check(0)],
                ..Default::default()
            })
            .to_vec(),
        error_model_types: vec![
            bin::ErrorModelType {
                etype: 1,
                errors: vec![flip(None)],
                ..Default::default()
            },
            bin::ErrorModelType {
                etype: 2,
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    for (gid, &(ctype, readout, errors)) in (1..).zip(gadgets) {
        let gtype = if readout { 2 } else { 1 };
        let etype = if errors { 1 } else { 2 };
        library.program.extend(modeled(gadget(gid, gtype), ctype, etype));
    }
    library
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_work_a_readout_waits_for_runs_first() {
    use futures_util::StreamExt as _;
    // Each gadget's check type, whether it has a readout, and whether it has
    // errors, and which gadgets a single worker answers first.
    let cases = [
        // A readout's syndrome runs before a longer queue of other syndromes.
        (vec![(1, false, true), (1, false, true), (2, true, true)], 3..=3),
        // Other windows do not hurry their syndromes past ready frames.
        (
            vec![(1, false, false), (1, false, false), (1, false, false), (2, false, true)],
            1..=3,
        ),
    ];
    for (gadgets, first) in cases {
        let input = independent(&gadgets);
        let coordinator = BlockCoordinator::new(
            serde_json::json!({"worker_threads": 1, "cpus": "inherit", "idle_spin_us": 0, "slots": 64}),
            DecoderType::BlackBoxMwpm.create(serde_json::json!({"parallel": 1})),
        );
        coordinator.load_library(Request::new(types(&input))).await.unwrap();
        execute_all(&coordinator, &input).await.unwrap();
        wait_for_windows(&coordinator, gadgets.len()).await;
        let count = u64::try_from(gadgets.len()).unwrap();
        let mut readouts = coordinator
            .decode_batch(Request::new(coordinator::OutcomesBatch {
                outcomes: gadget_outcomes(&input, &from_sparse_indices(count, &[])),
            }))
            .await
            .unwrap()
            .into_inner();
        let answered = readouts.next().await.unwrap().unwrap().gid;
        assert!(first.contains(&answered), "{gadgets:?}: gadget {answered} answered first");
        coordinator.cancel_pending().await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unnumbered_instructions_take_their_gadgets_ids() {
    use bin::instruction::Create;
    let input = chain(3);
    let coordinator = coordinator();
    coordinator.load_library(Request::new(types(&input))).await.unwrap();
    let outcomes = from_sparse_indices(3, &[1]);
    let expected = run_shot(&coordinator, &input, &outcomes).await.unwrap();
    let mut unnumbered = input.program.clone();
    for instruction in &mut unnumbered {
        match instruction.create.as_mut().unwrap() {
            Create::Gadget(gadget) => gadget.gid = 0,
            Create::CheckModel(model) => model.cid = 0,
            Create::ErrorModel(model) => model.eid = 0,
        }
    }
    coordinator
        .reset(Request::new(coordinator::ResetRequest::default()))
        .await
        .unwrap();
    let ids = coordinator
        .execute_batch(Request::new(coordinator::InstructionBatch {
            instructions: unnumbered,
        }))
        .await
        .unwrap()
        .into_inner()
        .ids;
    assert_eq!(ids, [1, 1, 1, 2, 2, 2, 3, 3, 3]);
    let stream = coordinator
        .decode_batch(Request::new(coordinator::OutcomesBatch {
            outcomes: gadget_outcomes(&input, &outcomes),
        }))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(collect(stream).await.unwrap(), expected);
    coordinator.cancel_pending().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dropping_a_coordinator_stops_its_shot() {
    let coordinator = coordinator();
    let input = library();
    coordinator.load_library(Request::new(types(&input))).await.unwrap();
    execute_all(&coordinator, &input).await.unwrap();
    let slots = Arc::clone(coordinator.slots.lock().unwrap().as_ref().unwrap());
    tokio::task::spawn_blocking(move || drop(coordinator)).await.unwrap();
    assert!(slots.claim(), "the stopped shot's owner cleared its slots");
}

#[cfg(feature = "cli")]
mod timing_proto {
    include!("../../proto/deq.misc.fastrace.rs");
}

#[cfg(feature = "cli")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn readout_traces_name_their_gadgets_and_latest_inputs() {
    use prost::Message as _;
    const CHILD: &str = "DEQ_TEST_BLOCK_READOUT_TRACE";
    if std::env::var_os(CHILD).is_some() {
        let output = tempfile::NamedTempFile::new().unwrap();
        crate::misc::fastrace::set_reporter(
            crate::misc::fastrace::FileReporter::new(output.path().to_str().unwrap()),
            fastrace::collector::Config::default().report_interval(std::time::Duration::from_hours(1)),
        );
        let input = chain(3);
        let coordinator = coordinator();
        coordinator.load_library(Request::new(types(&input))).await.unwrap();
        run_shot(&coordinator, &input, &from_sparse_indices(3, &[])).await.unwrap();
        coordinator.cancel_pending().await;
        crate::misc::fastrace::flush();
        let trace = timing_proto::TraceFile::decode(std::fs::read(output.path()).unwrap().as_slice()).unwrap();
        let mut readouts: Vec<[String; 3]> = trace
            .spans
            .iter()
            .filter(|span| span.name == "block_readout")
            .map(|span| {
                ["gid", "input_gid", "readout_count"].map(|key| {
                    let property = span.properties.iter().find(|property| property.key == key);
                    property.unwrap().value.clone()
                })
            })
            .collect();
        readouts.sort();
        assert_eq!(readouts, [["1", "1", "1"], ["2", "2", "1"], ["3", "3", "1"]]);
        return;
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "coordinator::block_coordinator::tests::readout_traces_name_their_gadgets_and_latest_inputs",
        ])
        .env(CHILD, "1")
        .env("DEQ_TRACE_MODE", "latency")
        .env("DEQ_TRACE_DIAGNOSTICS", "0")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "child exited with {}:\nstdout:\n{}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
}

#[tokio::test]
async fn libraries_whose_readout_history_exceeds_the_limit_are_rejected() {
    let coordinator = BlockCoordinator::new(
        serde_json::json!({"worker_threads": 1, "cpus": "inherit", "slots": usize::MAX}),
        DecoderType::BlackBoxMwpm.create(serde_json::json!({"parallel": 1})),
    );
    let error = coordinator.load_library(Request::new(types(&chain(1)))).await.unwrap_err();
    assert_eq!(error.code(), tonic::Code::InvalidArgument);
    assert!(error.message().contains("readout history limit"), "{}", error.message());
}
