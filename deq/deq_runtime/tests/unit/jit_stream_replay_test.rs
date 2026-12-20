use super::*;
use crate::bin;
use prost_types::value::Kind;
use std::path::{Path, PathBuf};

/// Independent memories, each prepared and then measured; the first passes
/// through a measurement-free identity gadget, which is delivered as soon as
/// it is registered. Their readouts span more than one 64-bit word.
const CHAINS: u64 = 70;
const GADGETS: u64 = 2 * CHAINS + 1;
/// Two preparation and three final measurements per memory.
const MEASUREMENTS: u64 = 5 * CHAINS;
/// Gadgets complete this far apart, in program order.
const SPACING_NS: u64 = 20_000;

/// The noiseless readout of each memory: its three final measurements are all
/// 1 or all 0, which flips no check.
fn readout(chain: u64) -> bool {
    chain.is_multiple_of(3)
}

fn number(value: u64) -> prost_types::Value {
    #[allow(clippy::cast_precision_loss)]
    prost_types::Value {
        kind: Some(Kind::NumberValue(value as f64)),
    }
}

/// The timed program, asserting each readout's noiseless value except for
/// memory `flipped`; with `decreasing`, the third gadget completes first.
fn memories(flipped: Option<u64>, decreasing: bool) -> jit::JitLibrary {
    let mut program = Vec::new();
    let mut gid = 0;
    for chain in 0..CHAINS {
        let gtypes: &[u64] = if chain == 0 { &[1, 4, 2] } else { &[1, 2] };
        for &gtype in gtypes {
            gid += 1;
            let completion = if decreasing && gid == 3 { 0 } else { gid * SPACING_NS };
            let mut metadata = crate::simulator::program_timing::timing_metadata(completion, 0).unwrap();
            if gtype == 2 {
                let row = prost_types::Struct {
                    fields: [
                        (
                            "readouts".to_string(),
                            prost_types::Value {
                                kind: Some(Kind::ListValue(prost_types::ListValue {
                                    values: vec![number(chain)],
                                })),
                            },
                        ),
                        (
                            "value".to_string(),
                            prost_types::Value {
                                kind: Some(Kind::BoolValue(readout(chain) ^ (flipped == Some(chain)))),
                            },
                        ),
                    ]
                    .into_iter()
                    .collect(),
                };
                metadata.fields.insert(
                    "assertions".into(),
                    prost_types::Value {
                        kind: Some(Kind::ListValue(prost_types::ListValue {
                            values: vec![prost_types::Value {
                                kind: Some(Kind::StructValue(row)),
                            }],
                        })),
                    },
                );
            }
            program.push(jit::JitInstruction {
                gadget: Some(bin::Gadget {
                    gid,
                    gtype,
                    connectors: if gtype == 1 {
                        vec![]
                    } else {
                        vec![bin::gadget::Connector { gid: gid - 1, port: 0 }]
                    },
                    metadata: Some(metadata),
                    ..Default::default()
                }),
                ..Default::default()
            });
        }
    }
    jit::JitLibrary {
        program,
        ..crate::test_library::test_jit_library()
    }
}

fn write_library(directory: &Path, name: &str, library: &jit::JitLibrary) -> String {
    let path = directory.join(name);
    std::fs::write(&path, library.encode_to_vec()).unwrap();
    path.to_str().unwrap().to_string()
}

/// `shots` noiseless shots in `b8`: the first measurement of each byte in its
/// least significant bit, each shot padded to a byte.
fn write_samples(directory: &Path, shots: usize) -> PathBuf {
    let mut shot = vec![0_u8; usize::try_from(MEASUREMENTS.div_ceil(8)).unwrap()];
    for chain in (0..CHAINS).filter(|&chain| readout(chain)) {
        for measurement in 5 * chain + 2..5 * chain + 5 {
            let measurement = usize::try_from(measurement).unwrap();
            shot[measurement / 8] |= 1 << (measurement % 8);
        }
    }
    let path = directory.join("samples.b8");
    std::fs::write(&path, shot.repeat(shots)).unwrap();
    path
}

async fn local_controller() -> (
    std::sync::Arc<crate::server::LocalServer>,
    crate::controller::ControllerClient,
) {
    use clap::Parser;
    let server = crate::server::ServerConfigs::try_parse_from([
        "server",
        "--decoder",
        "black-box-relay-bp",
        "--decoder-config",
        r#"{"parallel": 1}"#,
        "--coordinator",
        "window",
        "--coordinator-config",
        r#"{"buffer_radius": 0, "persistent_decoder": false}"#,
        "--controller",
        "jit",
    ])
    .unwrap()
    .build_local()
    .await;
    server
        .jit_controller()
        .unwrap()
        .load_library(crate::test_library::test_jit_library())
        .await
        .unwrap();
    let controller = crate::controller::ControllerClient::Local(server.controller().clone());
    (server, controller)
}

fn config(library: String, samples: &Path, strict_timing: bool) -> StreamConfig {
    let common: CommonSimulatorConfig = serde_json::from_value(serde_json::json!({
        "shots": 0,
        "strict_timing": strict_timing,
    }))
    .unwrap();
    StreamConfig {
        jit_library_filepath: library,
        samples_filepath: samples.to_str().unwrap().to_string(),
        registration_lead: Duration::from_millis(1),
        common,
    }
}

async fn reset(client: &mut JitClient) {
    client
        .reset(coordinator::ResetRequest {
            reset_library: false,
            reset_decoder_service: false,
            custom: String::new(),
        })
        .await
        .unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn shots_are_delivered_on_schedule_and_judged_by_their_assertions() {
    let directory = tempfile::tempdir().unwrap();
    let samples = write_samples(directory.path(), 3);
    let (server, controller) = local_controller().await;
    let mut client = controller.jit_controller().await.unwrap();
    let mut stream = SampleStream::open(&samples, 1 << 20, None).unwrap();
    for (flipped, strict) in [(None, true), (Some(66), true), (None, false)] {
        let library = write_library(directory.path(), "memories.deq.jit", &memories(flipped, false));
        let shot = decode_shot(&config(library, &samples, strict), &mut client, &mut stream)
            .await
            .unwrap();
        assert_eq!(shot.gadgets, GADGETS);
        assert_eq!(shot.measurements, MEASUREMENTS);
        assert_eq!(shot.assertions, usize::try_from(CHAINS).unwrap());
        assert_eq!(shot.failed_assertions, usize::from(flipped.is_some()));
        let statistics = &shot.statistics;
        assert_eq!(statistics.outstanding, 0);
        assert!((1..=CHAINS).contains(&statistics.readout_batches));
        assert!((statistics.readout_batches..=GADGETS).contains(&statistics.batches));
        assert!(statistics.max_readout_lateness <= statistics.max_lateness);
        assert!(statistics.max_lateness <= statistics.total_lateness);
        if strict {
            // The identity gadget is delivered apart from the measured gadgets,
            // and the last of them no earlier than its completion.
            let program = Duration::from_nanos(GADGETS * SPACING_NS);
            assert!(statistics.batches >= 2);
            assert!(statistics.last_completion <= program);
            assert!(shot.elapsed >= program);
        }
        reset(&mut client).await;
    }
    assert!(stream.finished().unwrap());
    server.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn decreasing_completions_and_short_samples_fail_the_shot() {
    let directory = tempfile::tempdir().unwrap();
    let samples = write_samples(directory.path(), 1);
    let short = directory.path().join("short.b8");
    std::fs::write(&short, [0; 3]).unwrap();
    let cases = [
        (memories(None, true), &samples, "nondecreasing"),
        (memories(None, false), &short, "ended before the program"),
    ];
    for (library, samples, message) in cases {
        let (server, controller) = local_controller().await;
        let mut client = controller.jit_controller().await.unwrap();
        let library = write_library(directory.path(), "memories.deq.jit", &library);
        let mut stream = SampleStream::open(samples, 1 << 20, None).unwrap();
        let Err(error) = decode_shot(&config(library, samples, true), &mut client, &mut stream).await else {
            panic!("the shot must fail with {message}");
        };
        assert!(error.to_string().contains(message), "{error}");
        server.shutdown().await.unwrap();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn run_decodes_every_shot_and_then_shuts_down() {
    let directory = tempfile::tempdir().unwrap();
    let samples = write_samples(directory.path(), 2);
    let library = write_library(directory.path(), "memories.deq.jit", &memories(None, false));
    let (server, controller) = local_controller().await;
    let (shutdown, signal) = tokio::sync::oneshot::channel();
    run(config(library, &samples, true), controller, shutdown).await;
    signal.await.expect("the simulation must signal its end");
    server.shutdown().await.unwrap();
}
