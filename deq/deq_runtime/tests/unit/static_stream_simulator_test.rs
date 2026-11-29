use super::*;
use crate::coordinator::compiled_window::tests::{chain, coordinator, run_shot, streaming_coordinator};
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
    loaded.load_library(tonic::Request::new(chain(COUNT))).await.unwrap();
    let readouts = run_shot(&loaded, outcomes.clone(), None).await.unwrap();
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
            let mut metadata = super::super::program_timing::timing_metadata(gadget.gid * 20_000, 0).unwrap();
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

async fn simulate(program: &Path, samples: &Path, output: &Path) -> serde_json::Value {
    let compiled = Arc::new(streaming_coordinator(program));
    let controller = Arc::new(StaticController::new(serde_json::json!({})));
    controller
        .start(CoordinatorClient::Local(DynCoordinator::CompiledWindow(compiled)))
        .await;
    let simulator = StaticStreamSimulator::new(serde_json::json!({
        "samples_filepath": samples,
        "shots": 2,
        "cpus": "inherit",
        "output": output,
    }));
    let (shutdown, _signal) = tokio::sync::oneshot::channel();
    simulator
        .start_with_controller(
            tonic::transport::Endpoint::from_static("http://[::1]:1"),
            shutdown,
            controller,
        )
        .await;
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
    let summary = simulate(&program, &samples, &directory.path().join("summary.json")).await;
    assert_eq!(summary["shots"], 2);
    assert_eq!(summary["logical_error_shots"], 0);
    assert_eq!(summary["intermediate"]["samples"], 2 * (COUNT - 1));
    assert_eq!(summary["final"]["samples"], 2);

    let wrong = timed_chain(directory.path(), &outcomes, true).await;
    let summary = simulate(&wrong, &samples, &directory.path().join("wrong.json")).await;
    assert_eq!(summary["logical_error_shots"], 2);
}
