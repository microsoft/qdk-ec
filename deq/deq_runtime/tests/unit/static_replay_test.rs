use super::*;
use crate::coordinator::block_coordinator::BlockCoordinator;
use crate::coordinator::block_coordinator::tests::{chain, coordinator, run_shot, small_config, types};
use crate::coordinator::coordinator_server::Coordinator;
use crate::coordinator::{CoordinatorClient, DynCoordinator};
use prost::Message;
use prost_types::value::Kind;
use std::path::Path;

const COUNT: u64 = 300;

fn number(value: u64) -> prost_types::Value {
    #[allow(clippy::cast_precision_loss)]
    prost_types::Value {
        kind: Some(Kind::NumberValue(value as f64)),
    }
}

/// The chain fixture with gadgets completing 20 µs apart and its last gadget
/// asserting each decoded readout, the first one inverted with `wrong`.
async fn timed_chain(directory: &Path, outcomes: &BitVector, wrong: bool) -> PathBuf {
    let loaded = coordinator();
    loaded.load_library(tonic::Request::new(types(&chain(COUNT)))).await.unwrap();
    let readouts = run_shot(&loaded, &chain(COUNT), outcomes).await.unwrap();
    loaded.cancel_pending().await;
    let rows = readouts
        .iter()
        .zip(0..)
        .map(|(readout, index)| {
            let value = bit_vector::get_bit(readout.readouts.as_ref().unwrap(), 0) ^ (wrong && index == 0);
            let fields = [
                (
                    "readouts".to_string(),
                    prost_types::Value {
                        kind: Some(Kind::ListValue(prost_types::ListValue {
                            values: vec![number(index)],
                        })),
                    },
                ),
                (
                    "value".to_string(),
                    prost_types::Value {
                        kind: Some(Kind::BoolValue(value)),
                    },
                ),
            ];
            prost_types::Value {
                kind: Some(Kind::StructValue(prost_types::Struct {
                    fields: fields.into_iter().collect(),
                })),
            }
        })
        .collect::<Vec<_>>();
    let mut library = chain(COUNT);
    for instruction in &mut library.program {
        if let Some(crate::bin::instruction::Create::Gadget(gadget)) = &mut instruction.create {
            let mut metadata = crate::simulator::program_timing::timing_metadata(gadget.gid * 20_000, 0).unwrap();
            if gadget.gid == COUNT {
                metadata.fields.insert(
                    "assertions".into(),
                    prost_types::Value {
                        kind: Some(Kind::ListValue(prost_types::ListValue { values: rows.clone() })),
                    },
                );
            }
            gadget.metadata = Some(metadata);
        }
    }
    let path = directory.join(if wrong { "wrong.deq.bin" } else { "program.deq.bin" });
    std::fs::write(&path, library.encode_to_vec()).unwrap();
    path
}

async fn simulate(program: &Path, samples: &Path, output: &Path, lead_seconds: f64) -> serde_json::Value {
    let block = Arc::new(BlockCoordinator::new(
        small_config(0),
        crate::decoder::DecoderType::BlackBoxMwpm.create(serde_json::json!({"parallel": 2})),
    ));
    let controller = Arc::new(StaticController::new(
        serde_json::json!({"filepath": program, "stream_program": true}),
    ));
    controller.start(CoordinatorClient::Local(DynCoordinator::Block(block))).await;
    let simulator = crate::simulator::StaticSimulator::new(serde_json::json!({
        "samples_filepath": samples,
        "shots": 0,
        "strict_timing": true,
        "registration_lead_seconds": lead_seconds,
        "cpus": "inherit",
        "output": output,
    }));
    let (shutdown, _signal) = tokio::sync::oneshot::channel();
    simulator
        .start(
            crate::controller::ControllerClient::Local(crate::controller::DynController::Static(controller)),
            shutdown,
        )
        .await
        .unwrap();
    serde_json::from_str(&std::fs::read_to_string(output).unwrap()).unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn shots_are_timed_on_arrival_and_judged_by_their_assertions() {
    let indices: Vec<u64> = (0..COUNT).filter(|index| (index * 7 + index / 3) % 11 < 3).collect();
    let outcomes = bit_vector::from_sparse_indices(COUNT, &indices);
    let directory = tempfile::tempdir().unwrap();
    let mut shot = vec![0_u8; usize::try_from(COUNT).unwrap().div_ceil(8)];
    for &index in &indices {
        let index = usize::try_from(index).unwrap();
        shot[index / 8] |= 1 << (index % 8);
    }
    let samples = directory.path().join("samples.b8");
    std::fs::write(&samples, [shot.clone(), shot].concat()).unwrap();

    let program = timed_chain(directory.path(), &outcomes, false).await;
    // Gadgets complete 20 µs apart, so a 1 ms lead executes 50 gadgets ahead.
    for lead_seconds in [0.0, 0.001] {
        let summary = simulate(&program, &samples, &directory.path().join("summary.json"), lead_seconds).await;
        assert_eq!(summary["shots"], 2);
        assert_eq!(summary["logical_error_shots"], 0);
        assert_eq!(summary["intermediate"]["samples"], 2 * (COUNT - 1));
        assert_eq!(summary["final"]["samples"], 2);
    }

    let wrong = timed_chain(directory.path(), &outcomes, true).await;
    let summary = simulate(&wrong, &samples, &directory.path().join("wrong.json"), 0.0).await;
    assert_eq!(summary["logical_error_shots"], 2);
}

#[test]
fn decoded_readouts_are_stored_once_complete_and_read_back() {
    // Chunks of 128 readouts; readouts arrive in gadgets of 3, the second
    // chunk's last gadget late, as when a window waits for later inputs.
    let mut decoded = DecodedReadouts::with_chunk_words(2, None).unwrap();
    let total = 128 * 10 + 7;
    let value = |index: usize| index.is_multiple_of(7) || index % 11 == 3;
    let gadgets: Vec<(usize, usize)> = (0..total).step_by(3).map(|start| (start, 3.min(total - start))).collect();
    let late = gadgets.iter().position(|&(start, count)| start + count > 255).unwrap();
    let mut order: Vec<usize> = (0..gadgets.len()).filter(|&gadget| gadget != late).collect();
    order.insert(order.len() / 2, late);
    let mut most_resident = 0;
    for gadget in order {
        let (start, count) = gadgets[gadget];
        let indices: Vec<u64> = (0..count).filter(|&bit| value(start + bit)).map(|bit| bit as u64).collect();
        decoded
            .record(
                start,
                count,
                &crate::misc::bit_vector::from_sparse_indices(count as u64, &indices),
            )
            .unwrap();
        most_resident = most_resident.max(decoded.resident.len());
    }
    assert!(most_resident <= 6, "{most_resident} chunks held in memory");
    let finished = decoded.finish().unwrap();
    assert!(finished.first_chunk >= 9);
    for index in 0..total + 70 {
        assert_eq!(finished.get(index).unwrap(), index < total && value(index), "readout {index}");
    }
}

#[test]
fn decoded_readouts_arriving_after_their_chunk_was_stored_are_rejected() {
    let mut decoded = DecodedReadouts::with_chunk_words(1, None).unwrap();
    let bits = crate::misc::bit_vector::from_sparse_indices(64, &[]);
    decoded.record(0, 64, &bits).unwrap();
    decoded.record(64, 64, &bits).unwrap();
    assert!(
        decoded
            .record(10, 1, &bits)
            .unwrap_err()
            .contains("after its chunk was stored")
    );
}

#[test]
fn the_readout_store_writer_binds_to_the_given_cpus() {
    let decoded = DecodedReadouts::with_chunk_words(1, Some(vec![usize::MAX])).unwrap();
    let Err(error) = decoded.finish() else {
        panic!("a writer that cannot bind must fail the store");
    };
    assert!(error.contains("cannot store readouts"), "{error}");
}
