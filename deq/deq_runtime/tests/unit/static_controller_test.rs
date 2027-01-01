use super::*;
use crate::controller::static_controller::static_controller_server::StaticController as _;
use crate::coordinator::{DynCoordinator, MockCoordinator, WindowCoordinator};
use crate::decoder::{DynDecoder, MockDecoder};
use crate::misc::bit_matrix::zeros;
use prost::Message;

fn controller() -> Arc<StaticController> {
    let library = bin::Library {
        gadget_types: vec![bin::GadgetType {
            gtype: 1,
            measurements: vec![bin::gadget_type::Measurement::default()],
            correction_propagation: Some(zeros(0, 1)),
            readout_propagation: Some(zeros(0, 1)),
            logical_correction: Some(zeros(0, 0)),
            physical_correction: Some(zeros(0, 1)),
            ..Default::default()
        }],
        program: (1..=2)
            .map(|gid| bin::Instruction {
                create: Some(bin::instruction::Create::Gadget(bin::Gadget {
                    gid,
                    gtype: 1,
                    ..Default::default()
                })),
            })
            .collect(),
        ..Default::default()
    };
    let file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(file.path(), library.encode_to_vec()).unwrap();
    Arc::new(StaticController::new(serde_json::json!({"filepath": file.path()})))
}

fn batch() -> Request<coordinator::Outcomes> {
    Request::new(coordinator::Outcomes {
        outcomes: Some(BitVector { size: 1, data: vec![0] }),
        ..Default::default()
    })
}

#[test]
#[should_panic(expected = "decode_task_batch_size must be positive")]
fn zero_task_batch_size_is_rejected_before_loading_the_library() {
    StaticController::new(serde_json::json!({"filepath": "not-read", "decode_task_batch_size": 0}));
}

#[tokio::test]
async fn measurement_free_gadgets_are_released_once_executed() {
    let mut library = (*controller().library).clone();
    library.gadget_types.push(bin::GadgetType {
        gtype: 2,
        ..Default::default()
    });
    let Some(bin::instruction::Create::Gadget(gadget)) = library.program[1].create.as_mut() else {
        unreachable!()
    };
    gadget.gtype = 2;
    let file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(file.path(), library.encode_to_vec()).unwrap();
    let controller = Arc::new(StaticController::new(serde_json::json!({"filepath": file.path()})));
    controller
        .start(CoordinatorClient::Local(DynCoordinator::Mock(MockCoordinator::new())))
        .await;
    let empty = |with_loss| {
        Request::new(coordinator::Outcomes {
            outcomes: Some(BitVector::default()),
            loss_mask: if with_loss { Some(BitVector::default()) } else { None },
            decoder_seed: Some(42),
            ..Default::default()
        })
    };
    for (with_loss, ahead) in [(false, false), (true, true)] {
        if ahead {
            controller.execute_through(2).await.unwrap();
        }
        assert!(
            controller
                .decode_gadgets(empty(with_loss))
                .await
                .unwrap()
                .into_inner()
                .readouts
                .is_empty()
        );
        {
            let state = controller.state.lock().await;
            assert_eq!(state.next_index, 0);
            assert_eq!(state.feed.gadgets, usize::from(ahead) * 2);
            assert_eq!(state.readouts.get(1).is_some_and(Option::is_some), ahead);
        }
        let mut measured = batch().into_inner();
        measured.decoder_seed = Some(42);
        measured.loss_mask = with_loss.then(|| BitVector { size: 1, data: vec![0] });
        let readouts = controller
            .decode_gadgets(Request::new(measured))
            .await
            .unwrap()
            .into_inner()
            .readouts;
        assert_eq!(readouts.iter().map(|readout| readout.gid).collect::<Vec<_>>(), vec![1, 2]);
        controller.reset(Request::new(())).await.unwrap();
    }
}

#[tokio::test]
async fn malformed_batches_leave_input_and_seed_state_unchanged() {
    let controller = controller();
    controller
        .start(CoordinatorClient::Local(DynCoordinator::Mock(MockCoordinator::new())))
        .await;
    for (outcomes, loss_mask) in [
        (BitVector { size: 1, data: vec![] }, None),
        (
            BitVector { size: 1, data: vec![0] },
            Some(BitVector { size: 2, data: vec![0] }),
        ),
        (BitVector { size: 3, data: vec![0] }, None),
    ] {
        let error = controller
            .decode_gadgets(Request::new(coordinator::Outcomes {
                outcomes: Some(outcomes),
                loss_mask,
                decoder_seed: Some(42),
                ..Default::default()
            }))
            .await
            .unwrap_err();
        assert_eq!(error.code(), tonic::Code::InvalidArgument);
        let state = controller.state.lock().await;
        assert_eq!(state.outcomes.size, 0);
        assert!(state.outcomes.data.is_empty());
        assert!(state.loss_mask.is_none());
        assert!(state.decoder_seed.is_none());
        assert_eq!(state.next_index, 0);
    }
    let numbered = |shot| {
        let mut request = batch().into_inner();
        request.shot = Some(shot);
        Request::new(request)
    };
    controller.decode_gadgets(numbered(3)).await.unwrap();
    for other in [batch(), numbered(4)] {
        let error = controller.decode_gadgets(other).await.unwrap_err();
        assert_eq!(error.code(), tonic::Code::InvalidArgument);
        assert!(error.message().contains("shot number cannot change"), "{error}");
    }
    assert_eq!(
        controller
            .decode_gadgets(numbered(3))
            .await
            .unwrap()
            .into_inner()
            .readouts
            .len(),
        2
    );
}

#[tokio::test]
async fn reset_drains_unpolled_decodes_and_executes_nothing_until_asked() {
    struct Dropped(Option<tokio::sync::oneshot::Sender<()>>);
    impl Drop for Dropped {
        fn drop(&mut self) {
            if let Some(sender) = self.0.take() {
                let _ = sender.send(());
            }
        }
    }
    let mock = MockCoordinator::new();
    let controller = controller();
    controller
        .start(CoordinatorClient::Local(DynCoordinator::Mock(Arc::clone(&mock))))
        .await;
    let (sender, mut dropped) = tokio::sync::oneshot::channel();
    let guard = Dropped(Some(sender));
    controller.state.lock().await.pending_decodes.spawn(async move {
        let _guard = guard;
        std::future::pending::<Result<Vec<coordinator::Readouts>, Status>>().await
    });
    controller.reset(Request::new(())).await.unwrap();
    assert!(controller.state.lock().await.pending_decodes.is_empty());
    dropped.try_recv().unwrap();
    assert!(mock.state.read().await.gadgets.is_empty());
    controller.execute_through(1).await.unwrap();
    assert_eq!(mock.state.read().await.gadgets.len(), 1);
}

#[tokio::test]
async fn immediately_ready_decodes_do_not_need_a_background_task() {
    let controller = controller();
    controller
        .start(CoordinatorClient::Local(DynCoordinator::Mock(MockCoordinator::new())))
        .await;
    assert!(
        controller
            .decode_gadgets(batch())
            .await
            .unwrap()
            .into_inner()
            .readouts
            .is_empty()
    );
    {
        let state = controller.state.lock().await;
        assert!(state.pending_decodes.is_empty());
        assert!(state.readouts[0].is_some());
    }
    let readouts = controller.decode_gadgets(batch()).await.unwrap().into_inner().readouts;
    assert_eq!(readouts.iter().map(|readout| readout.gid).collect::<Vec<_>>(), vec![1, 2]);
    controller.reset(Request::new(())).await.unwrap();
    assert_eq!(controller.state.lock().await.next_index, 0);
}

#[tokio::test]
async fn a_pending_first_poll_does_not_block_partial_input_delivery() {
    let window = WindowCoordinator::new(
        serde_json::json!({"buffer_radius": 0}),
        DynDecoder::Mock(Arc::new(MockDecoder::new())),
    )
    .into_shared();
    let controller = controller();
    controller
        .start(CoordinatorClient::Local(DynCoordinator::Window(Arc::clone(&window))))
        .await;
    controller.execute_through(2).await.unwrap();
    let gadgets = window.gadgets.write().await;
    {
        let partial = controller.decode_gadgets(batch());
        tokio::pin!(partial);
        let std::task::Poll::Ready(result) = futures_util::poll!(&mut partial) else {
            panic!("partial input delivery must not await an unavailable coordinator");
        };
        assert!(result.unwrap().into_inner().readouts.is_empty());
    }
    assert_eq!(controller.state.lock().await.pending_decodes.len(), 1);
    drop(gadgets);
    let readouts = tokio::time::timeout(std::time::Duration::from_secs(2), controller.decode_gadgets(batch()))
        .await
        .unwrap()
        .unwrap()
        .into_inner()
        .readouts;
    assert_eq!(readouts.iter().map(|readout| readout.gid).collect::<Vec<_>>(), vec![1, 2]);
    controller.reset(Request::new(())).await.unwrap();
}

#[tokio::test]
async fn pending_gadgets_share_tasks_without_waiting_for_more_input() {
    for batch_size in [Some(1), Some(16), None] {
        check_pending_gadget_batches(batch_size).await;
    }
}

async fn check_pending_gadget_batches(configured: Option<usize>) {
    let mut library = (*controller().library).clone();
    let total = DECODE_TASK_BATCH_SIZE * 2 + 6;
    library.program = (1..=total)
        .map(|gid| bin::Instruction {
            create: Some(bin::instruction::Create::Gadget(bin::Gadget {
                gid: u64::try_from(gid).unwrap(),
                gtype: 1,
                ..Default::default()
            })),
        })
        .collect();
    let file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(file.path(), library.encode_to_vec()).unwrap();
    let mut config = serde_json::json!({"filepath": file.path()});
    if let Some(batch_size) = configured {
        config["decode_task_batch_size"] = batch_size.into();
    }
    let batch_size = configured.unwrap_or(DECODE_TASK_BATCH_SIZE);
    let controller = Arc::new(StaticController::new(config));
    let window = WindowCoordinator::new(
        serde_json::json!({"buffer_radius": 0}),
        DynDecoder::Mock(Arc::new(MockDecoder::new())),
    )
    .into_shared();
    controller
        .start(CoordinatorClient::Local(DynCoordinator::Window(Arc::clone(&window))))
        .await;
    let input = |size| {
        Request::new(coordinator::Outcomes {
            outcomes: Some(crate::misc::bit_vector::from_sparse_indices(size, &[])),
            ..Default::default()
        })
    };
    controller.execute_through(total).await.unwrap();
    let gadgets = window.gadgets.write().await;
    let partial = u64::try_from(total - 5).unwrap();
    assert!(
        controller
            .decode_gadgets(input(partial))
            .await
            .unwrap()
            .into_inner()
            .readouts
            .is_empty()
    );
    assert_eq!(
        controller.state.lock().await.pending_decodes.len(),
        (total - 5).div_ceil(batch_size)
    );
    drop(gadgets);
    let completed = tokio::time::timeout(std::time::Duration::from_secs(2), controller.decode_gadgets(input(5)))
        .await
        .unwrap()
        .unwrap()
        .into_inner();
    assert_eq!(
        completed.readouts.iter().map(|readout| readout.gid).collect::<Vec<_>>(),
        (1..=u64::try_from(total).unwrap()).collect::<Vec<_>>()
    );
    controller.reset(Request::new(())).await.unwrap();
    assert!(controller.state.lock().await.pending_decodes.is_empty());
}

#[tokio::test]
async fn packed_batches_preserve_nonbyte_aligned_gadgets_and_loss_flags() {
    use crate::misc::bit_vector::{pack_bits, unpack_bits};

    let lengths = [3, 9, 5];
    let library = bin::Library {
        gadget_types: lengths
            .iter()
            .enumerate()
            .map(|(index, &length)| bin::GadgetType {
                gtype: u64::try_from(index + 1).unwrap(),
                measurements: vec![bin::gadget_type::Measurement::default(); length],
                readouts: (0..length)
                    .map(|index| bin::gadget_type::Readout {
                        measurement_indices: vec![u64::try_from(index).unwrap()],
                        ..Default::default()
                    })
                    .collect(),
                correction_propagation: Some(zeros(0, 1)),
                readout_propagation: Some(zeros(length, 1)),
                logical_correction: Some(zeros(0, length)),
                physical_correction: Some(zeros(0, length)),
                ..Default::default()
            })
            .collect(),
        program: (1..=3)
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
    let window = WindowCoordinator::new(
        serde_json::json!({"buffer_radius": 0, "loss_random_imputation": false}),
        DynDecoder::Mock(Arc::new(MockDecoder::new())),
    )
    .into_shared();
    controller
        .start(CoordinatorClient::Local(DynCoordinator::Window(window)))
        .await;
    let outcomes: Vec<bool> = (0..17).map(|index| index % 5 < 2).collect();
    let losses: Vec<bool> = (0..17).map(|index| index % 3 == 1).collect();
    let mut start = 0;
    let mut readouts = Vec::new();
    for length in [2, 5, 4, 6] {
        let end = start + length;
        readouts = controller
            .decode_gadgets(Request::new(coordinator::Outcomes {
                outcomes: Some(BitVector {
                    size: u64::try_from(length).unwrap(),
                    data: pack_bits(&outcomes[start..end]),
                }),
                loss_mask: Some(BitVector {
                    size: u64::try_from(length).unwrap(),
                    data: pack_bits(&losses[start..end]),
                }),
                ..Default::default()
            }))
            .await
            .unwrap()
            .into_inner()
            .readouts;
        start = end;
    }
    assert_eq!(readouts.len(), lengths.len());
    start = 0;
    for (readout, length) in readouts.iter().zip(lengths) {
        let bits = readout.readouts.as_ref().unwrap();
        assert_eq!(unpack_bits(&bits.data, bits.size), outcomes[start..start + length]);
        start += length;
    }
    {
        let state = controller.state.lock().await;
        assert_eq!(state.outcomes.size, 0);
        assert_eq!(state.loss_mask.as_ref().unwrap().size, 0);
        assert_eq!(state.decoded_measurements, outcomes.len());
    }
    controller.reset(Request::new(())).await.unwrap();
    let state = controller.state.lock().await;
    assert_eq!(state.outcomes.size, 0);
    assert!(state.loss_mask.is_none());
    assert_eq!(state.decoded_measurements, 0);
}

fn gadget(gid: u64) -> bin::Instruction {
    bin::Instruction {
        create: Some(bin::instruction::Create::Gadget(bin::Gadget {
            gid,
            gtype: 1,
            ..Default::default()
        })),
    }
}

fn check(gid: u64, cid: u64) -> bin::Instruction {
    bin::Instruction {
        create: Some(bin::instruction::Create::CheckModel(bin::CheckModel {
            gid,
            cid,
            ..Default::default()
        })),
    }
}

fn error(cid: u64, eid: u64) -> bin::Instruction {
    bin::Instruction {
        create: Some(bin::instruction::Create::ErrorModel(bin::ErrorModel {
            cid,
            eid,
            ..Default::default()
        })),
    }
}

#[test]
fn static_programs_carry_their_ids_and_number_gadgets_in_program_order() {
    let ids = |program: Vec<bin::Instruction>| {
        let mut gadgets = 0;
        program
            .iter()
            .map(|instruction| instruction_id(instruction, &mut gadgets))
            .collect::<Result<Vec<_>, _>>()
    };
    assert_eq!(
        ids(vec![gadget(1), check(1, 2), error(2, 1), gadget(2)]).unwrap(),
        vec![1, 2, 1, 2]
    );
    for program in [
        vec![gadget(2), gadget(1)],
        vec![gadget(0)],
        vec![gadget(1), check(1, 0)],
        vec![gadget(1), check(1, 1), error(1, 0)],
    ] {
        assert_eq!(ids(program).unwrap_err().code(), tonic::Code::InvalidArgument);
    }
}

#[tokio::test]
async fn programs_are_read_in_execute_batches_from_memory_and_files() {
    let total = EXECUTE_BATCH_SIZE + 476;
    let library = bin::Library {
        program: (1..=u64::try_from(total).unwrap()).map(gadget).collect(),
        ..Default::default()
    };
    let file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(file.path(), library.encode_to_vec()).unwrap();
    for source in [
        ProgramSource::Memory(Arc::new(library.clone())),
        ProgramSource::File(file.path().to_path_buf()),
    ] {
        let mut batches = Batches::open(source);
        let (first, last) = batches.next().await.unwrap();
        assert_eq!((first.len(), last), (EXECUTE_BATCH_SIZE, false));
        let (rest, last) = batches.next().await.unwrap();
        assert_eq!((rest.len(), last), (total - EXECUTE_BATCH_SIZE, true));
        assert_eq!([first, rest].concat(), library.program);
        if let Batches::File(receiver) = &mut batches {
            assert!(receiver.recv().await.is_none(), "the reader stops after the last batch");
        }
    }
}

/// A mock coordinator recording each `ExecuteBatch` call's size and each
/// `DecodeBatch` call's gadgets.
struct Recording {
    mock: Arc<MockCoordinator>,
    executed: std::sync::Mutex<Vec<usize>>,
    decoded: std::sync::Mutex<Vec<u64>>,
}

#[tonic::async_trait]
impl coordinator::coordinator_server::Coordinator for Recording {
    type DecodeBatchStream = coordinator::ReadoutStream;

    async fn load_library(&self, request: Request<bin::Library>) -> Result<Response<()>, Status> {
        coordinator::coordinator_server::Coordinator::load_library(self.mock.as_ref(), request).await
    }

    async fn unload(&self, request: Request<coordinator::UnloadLibrary>) -> Result<Response<()>, Status> {
        coordinator::coordinator_server::Coordinator::unload(self.mock.as_ref(), request).await
    }

    async fn execute(&self, request: Request<bin::Instruction>) -> Result<Response<coordinator::ExecuteResponse>, Status> {
        coordinator::coordinator_server::Coordinator::execute(self.mock.as_ref(), request).await
    }

    async fn execute_batch(
        &self,
        request: Request<coordinator::InstructionBatch>,
    ) -> Result<Response<coordinator::ExecuteBatchResponse>, Status> {
        self.executed.lock().unwrap().push(request.get_ref().instructions.len());
        coordinator::coordinator_server::Coordinator::execute_batch(self.mock.as_ref(), request).await
    }

    async fn decode(&self, request: Request<coordinator::Outcomes>) -> Result<Response<coordinator::Readouts>, Status> {
        coordinator::coordinator_server::Coordinator::decode(self.mock.as_ref(), request).await
    }

    async fn decode_batch(
        &self,
        request: Request<coordinator::OutcomesBatch>,
    ) -> Result<Response<Self::DecodeBatchStream>, Status> {
        let gids = request.get_ref().outcomes.iter().map(|outcomes| outcomes.gid);
        self.decoded.lock().unwrap().extend(gids);
        coordinator::coordinator_server::Coordinator::decode_batch(self.mock.as_ref(), request).await
    }

    async fn get_memory_stats(&self, request: Request<()>) -> Result<Response<coordinator::MemoryStats>, Status> {
        coordinator::coordinator_server::Coordinator::get_memory_stats(self.mock.as_ref(), request).await
    }

    async fn reset(&self, request: Request<ResetRequest>) -> Result<Response<()>, Status> {
        coordinator::coordinator_server::Coordinator::reset(self.mock.as_ref(), request).await
    }
}

#[tokio::test]
async fn the_program_is_executed_in_batches_and_every_gadget_is_decoded_once() {
    let mut library = (*controller().library).clone();
    library.description = "static".into();
    library.gadget_types.push(bin::GadgetType {
        gtype: 2,
        ..Default::default()
    });
    let total = EXECUTE_BATCH_SIZE + 76;
    library.program = (1..=u64::try_from(total).unwrap())
        .map(|gid| {
            let mut instruction = gadget(gid);
            if let Some(bin::instruction::Create::Gadget(gadget)) = instruction.create.as_mut() {
                gadget.gtype = 2 - gid % 2;
            }
            instruction
        })
        .collect();
    let file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(file.path(), library.encode_to_vec()).unwrap();
    let controller = Arc::new(StaticController::new(serde_json::json!({"filepath": file.path()})));
    let recording = Arc::new(Recording {
        mock: MockCoordinator::new(),
        executed: std::sync::Mutex::default(),
        decoded: std::sync::Mutex::default(),
    });
    controller
        .start(CoordinatorClient::Local(DynCoordinator::Custom(recording.clone())))
        .await;
    {
        let state = recording.mock.state.read().await;
        let loaded = state.libraries.last().unwrap();
        assert_eq!(loaded.description, "static");
        assert_eq!(loaded.gadget_types, library.gadget_types);
        assert!(loaded.program.is_empty());
    }
    controller.execute_through(total).await.unwrap();
    assert_eq!(*recording.executed.lock().unwrap(), vec![EXECUTE_BATCH_SIZE, 76]);
    let measured = u64::try_from(total.div_ceil(2)).unwrap();
    let readouts = controller
        .decode_gadgets(Request::new(coordinator::Outcomes {
            outcomes: Some(crate::misc::bit_vector::from_sparse_indices(measured, &[])),
            ..Default::default()
        }))
        .await
        .unwrap()
        .into_inner()
        .readouts;
    assert_eq!(readouts.len(), total);
    let mut decoded = std::mem::take(&mut *recording.decoded.lock().unwrap());
    decoded.sort_unstable();
    assert_eq!(decoded, (1..=u64::try_from(total).unwrap()).collect::<Vec<_>>());
}
#[tokio::test]
async fn cumulative_gadget_boundaries_execute_and_decode_only_through_them() {
    let mut library = (*controller().library).clone();
    library.gadget_types.push(bin::GadgetType {
        gtype: 2,
        ..Default::default()
    });
    library.program = (1..=4).map(gadget).collect();
    let Some(bin::instruction::Create::Gadget(free)) = library.program[1].create.as_mut() else {
        unreachable!()
    };
    free.gtype = 2;
    let file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(file.path(), library.encode_to_vec()).unwrap();
    let controller = Arc::new(StaticController::new(serde_json::json!({"filepath": file.path()})));
    let mock = MockCoordinator::new();
    controller
        .start(CoordinatorClient::Local(DynCoordinator::Mock(Arc::clone(&mock))))
        .await;
    let through = |measurements: u64, boundary: usize| {
        let controller = Arc::clone(&controller);
        async move {
            let request = Request::new(coordinator::Outcomes {
                outcomes: Some(crate::misc::bit_vector::from_sparse_indices(measurements, &[])),
                ..Default::default()
            });
            controller
                .decode_gadgets_through(request, Some(boundary))
                .await
                .map(|response| response.into_inner().readouts)
        }
    };
    assert!(through(1, 1).await.unwrap().is_empty());
    assert_eq!(mock.state.read().await.gadgets.len(), 1);
    controller.execute_through(2).await.unwrap();
    assert!(through(0, 1).await.unwrap().is_empty());
    assert_eq!(controller.state.lock().await.next_index, 1);
    for (measurements, boundary) in [(0, 0), (1, 2), (0, 10)] {
        let error = through(measurements, boundary).await.unwrap_err();
        assert_eq!(
            error.code(),
            tonic::Code::InvalidArgument,
            "{measurements} through {boundary}"
        );
    }
    let readouts = through(2, 4).await.unwrap();
    assert_eq!(
        readouts.iter().map(|readout| readout.gid).collect::<Vec<_>>(),
        vec![1, 2, 3, 4]
    );
}
/// A chain of `count` gadgets, each with one measurement, and their check and
/// error models in execution order.
#[cfg(feature = "mwpm")]
fn chain(count: u64) -> bin::Library {
    let mut copy = zeros(1, 2);
    crate::misc::bit_matrix::append_bit(&mut copy, 0, 0);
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

#[cfg(feature = "mwpm")]
fn window() -> CoordinatorClient {
    CoordinatorClient::Local(DynCoordinator::Window(
        WindowCoordinator::new(
            serde_json::json!({"buffer_radius": 0}),
            crate::decoder::DecoderType::BlackBoxMwpm.create(serde_json::json!({"parallel": 2})),
        )
        .into_shared(),
    ))
}

#[cfg(feature = "mwpm")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn libraries_in_memory_and_programs_streamed_from_files_decode_alike() {
    const COUNT: u64 = 300;
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("chain.deq.bin");
    std::fs::write(&path, chain(COUNT).encode_to_vec()).unwrap();
    let indices: Vec<u64> = (0..COUNT).filter(|index| index % 5 == 1).collect();
    let outcomes = crate::misc::bit_vector::from_sparse_indices(COUNT, &indices);
    let deliver = |controller: Arc<StaticController>| {
        let outcomes = outcomes.clone();
        async move {
            let mut readouts = Vec::new();
            for start in (0..COUNT).step_by(7) {
                let length = (COUNT - start).min(7);
                readouts = controller
                    .decode_gadgets(Request::new(coordinator::Outcomes {
                        outcomes: Some(crate::misc::bit_vector::slice(
                            &outcomes,
                            usize::try_from(start).unwrap(),
                            usize::try_from(length).unwrap(),
                        )),
                        ..Default::default()
                    }))
                    .await
                    .unwrap()
                    .into_inner()
                    .readouts;
            }
            readouts
        }
    };

    let in_memory = Arc::new(StaticController::new(serde_json::json!({"filepath": path})));
    in_memory.start(window()).await;
    let expected = deliver(Arc::clone(&in_memory)).await;
    assert_eq!(expected.len(), usize::try_from(COUNT).unwrap());
    assert!(expected.iter().any(|readout| readout.correction_count > 0));

    let streamed = Arc::new(StaticController::new(
        serde_json::json!({"filepath": path, "stream_program": true}),
    ));
    assert!(streamed.library.program.is_empty());
    streamed.start(window()).await;
    assert_eq!(deliver(Arc::clone(&streamed)).await, expected);
    streamed.reset(Request::new(())).await.unwrap();
    let subscribed = streamed.subscribe_readouts().await.unwrap();
    assert!(streamed.subscribe_readouts().await.is_err());
    assert!(deliver(Arc::clone(&streamed)).await.is_empty());
    let streams: Vec<_> = subscribed.into_iter().collect();
    let mut readouts: Vec<_> = futures_util::TryStreamExt::try_collect(futures_util::stream::select_all(streams))
        .await
        .unwrap();
    readouts.sort_by_key(|readout| readout.gid);
    assert_eq!(readouts, expected);
}

/// A block coordinator with few slots.
#[cfg(feature = "mwpm")]
fn block() -> CoordinatorClient {
    CoordinatorClient::Local(DynCoordinator::Block(Arc::new(
        crate::coordinator::block_coordinator::BlockCoordinator::new(
            crate::coordinator::block_coordinator::tests::small_config(0),
            crate::decoder::DecoderType::BlackBoxMwpm.create(serde_json::json!({"parallel": 2})),
        ),
    )))
}

#[cfg(feature = "mwpm")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn block_coordinators_decode_libraries_in_memory_and_programs_streamed_from_files() {
    use crate::coordinator::block_coordinator::tests::chain;
    const COUNT: u64 = 300;
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("chain.deq.bin");
    std::fs::write(&path, chain(COUNT).encode_to_vec()).unwrap();
    let indices: Vec<u64> = (0..COUNT).filter(|index| index % 5 == 1).collect();
    let outcomes = crate::misc::bit_vector::from_sparse_indices(COUNT, &indices);
    let deliver = |controller: Arc<StaticController>| {
        let outcomes = outcomes.clone();
        async move {
            let mut readouts = Vec::new();
            for start in (0..COUNT).step_by(7) {
                let length = (COUNT - start).min(7);
                readouts = controller
                    .decode_gadgets(Request::new(coordinator::Outcomes {
                        outcomes: Some(crate::misc::bit_vector::slice(
                            &outcomes,
                            usize::try_from(start).unwrap(),
                            usize::try_from(length).unwrap(),
                        )),
                        ..Default::default()
                    }))
                    .await
                    .unwrap()
                    .into_inner()
                    .readouts;
            }
            readouts
        }
    };

    let in_memory = Arc::new(StaticController::new(serde_json::json!({"filepath": path})));
    in_memory.start(block()).await;
    let expected = deliver(Arc::clone(&in_memory)).await;
    assert_eq!(expected.len(), usize::try_from(COUNT).unwrap());
    assert!(expected.iter().any(|readout| readout.correction_count > 0));

    let streamed = Arc::new(StaticController::new(
        serde_json::json!({"filepath": path, "stream_program": true}),
    ));
    assert!(streamed.library.program.is_empty());
    streamed.start(block()).await;
    assert_eq!(deliver(Arc::clone(&streamed)).await, expected);
    streamed.reset(Request::new(())).await.unwrap();
    let subscribed = streamed.subscribe_readouts().await.unwrap();
    assert!(streamed.subscribe_readouts().await.is_err());
    assert!(deliver(Arc::clone(&streamed)).await.is_empty());
    let streams: Vec<_> = subscribed.into_iter().collect();
    let mut readouts: Vec<_> = futures_util::TryStreamExt::try_collect(futures_util::stream::select_all(streams))
        .await
        .unwrap();
    readouts.sort_by_key(|readout| readout.gid);
    assert_eq!(readouts, expected);
}
