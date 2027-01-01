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
/// One assertion per memory and one of two readouts.
const ASSERTIONS: usize = CHAINS as usize + 1;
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

/// An `ASSERT_EQ` row: the parity of `readouts` is `value`.
fn row(readouts: &[u64], value: bool) -> prost_types::Value {
    let row = prost_types::Struct {
        fields: [
            (
                "readouts".to_string(),
                prost_types::Value {
                    kind: Some(Kind::ListValue(prost_types::ListValue {
                        values: readouts.iter().map(|&readout| number(readout)).collect(),
                    })),
                },
            ),
            (
                "value".to_string(),
                prost_types::Value {
                    kind: Some(Kind::BoolValue(value)),
                },
            ),
        ]
        .into_iter()
        .collect(),
    };
    prost_types::Value {
        kind: Some(Kind::StructValue(row)),
    }
}

/// The timed program, asserting each readout's noiseless value except for
/// memory `flipped`; with `decreasing`, the third gadget completes first.
fn memories(flipped: Option<u64>, decreasing: bool) -> jit::JitLibrary {
    spaced_memories(flipped, decreasing, SPACING_NS)
}

/// [`memories`] with gadgets completing `spacing` nanoseconds apart.
fn spaced_memories(flipped: Option<u64>, decreasing: bool, spacing: u64) -> jit::JitLibrary {
    let mut program = Vec::new();
    let mut gid = 0;
    for chain in 0..CHAINS {
        let gtypes: &[u64] = if chain == 0 { &[1, 4, 2] } else { &[1, 2] };
        for &gtype in gtypes {
            gid += 1;
            let completion = if decreasing && gid == 3 { 0 } else { gid * spacing };
            let mut metadata = crate::simulator::program_timing::timing_metadata(completion, 0).unwrap();
            if gtype == 2 {
                let mut rows = vec![row(&[chain], readout(chain) ^ (flipped == Some(chain)))];
                if chain == CHAINS - 1 {
                    // Two noiseless readouts of 1, whose parity is 0.
                    rows.push(row(&[0, 3], false));
                }
                metadata.fields.insert(
                    "assertions".into(),
                    prost_types::Value {
                        kind: Some(Kind::ListValue(prost_types::ListValue { values: rows })),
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
    local_controller_with("black-box-relay-bp", r#"{"parallel": 1}"#).await
}

async fn local_controller_with(
    decoder: &str,
    decoder_config: &str,
) -> (
    std::sync::Arc<crate::server::LocalServer>,
    crate::controller::ControllerClient,
) {
    use clap::Parser;
    let server = crate::server::ServerConfigs::try_parse_from([
        "server",
        "--decoder",
        decoder,
        "--decoder-config",
        decoder_config,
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
        loss_filepath: None,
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
    // Gadgets complete far enough apart that delivering any before its completion
    // ends the shot measurably early, and all are registered at once.
    const LONG_SPACING_NS: u64 = 2_000_000;
    for (flipped, strict) in [(None, true), (Some(66), true), (None, false)] {
        let library = write_library(
            directory.path(),
            "memories.deq.jit",
            &spaced_memories(flipped, false, LONG_SPACING_NS),
        );
        let config = StreamConfig {
            registration_lead: Duration::from_secs(10),
            ..config(library, &samples, strict)
        };
        let shot = decode_shot::<MAX_OUTSTANDING_GADGETS>(&config, &mut client, &mut stream, None)
            .await
            .unwrap();
        assert_eq!(shot.gadgets, GADGETS);
        assert_eq!(shot.measurements, MEASUREMENTS);
        assert_eq!(shot.assertions, ASSERTIONS);
        assert_eq!(shot.failed_assertions, usize::from(flipped.is_some()));
        let statistics = &shot.statistics;
        assert_eq!(statistics.outstanding, 0);
        assert!((1..=CHAINS).contains(&statistics.readout_batches));
        assert!((statistics.readout_batches..=GADGETS).contains(&statistics.batches));
        assert!(statistics.max_readout_lateness <= statistics.max_lateness);
        assert!(statistics.max_lateness <= statistics.total_lateness);
        if strict {
            // The identity gadget, without readouts, is delivered apart from
            // the measured gadgets, and the last of them no earlier than its
            // completion.
            let program = Duration::from_nanos(GADGETS * LONG_SPACING_NS);
            assert!(statistics.readout_batches < statistics.batches);
            assert!(statistics.last_completion <= program);
            assert!(shot.elapsed >= program);
        } else {
            // Every gadget is due at once, so all are registered and delivered together.
            assert_eq!(statistics.batches, 1);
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
        let Err(error) =
            decode_shot::<MAX_OUTSTANDING_GADGETS>(&config(library, samples, true), &mut client, &mut stream, None).await
        else {
            panic!("the shot must fail with {message}");
        };
        assert!(error.to_string().contains(message), "{error}");
        server.shutdown().await.unwrap();
    }
}

/// Early answers that are no corrections must not pass for a fast decoder.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn gadgets_that_miss_the_deadline_of_the_decoder_are_counted() {
    let directory = tempfile::tempdir().unwrap();
    let samples = write_samples(directory.path(), 2);
    let library = write_library(directory.path(), "memories.deq.jit", &memories(None, false));
    for (deadline_us, expected) in [("null", 0), ("1", 2)] {
        let decoder =
            format!(r#"{{"decoder": "mock", "decoder_config": {{"decode_delay_ms": 20}}, "deadline_us": {deadline_us}}}"#);
        let (server, controller) = local_controller_with("deadline", &decoder).await;
        let tally = replay(&config(library.clone(), &samples, false), controller).await.unwrap();
        assert_eq!((tally.shots, tally.failed, tally.uncorrected), (2, 0, expected));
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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn registration_pauses_while_too_many_gadgets_are_outstanding() {
    const OUTSTANDING: u64 = 8;
    let directory = tempfile::tempdir().unwrap();
    let samples = write_samples(directory.path(), 1);
    let library = write_library(directory.path(), "memories.deq.jit", &memories(None, false));
    let (server, controller) = local_controller().await;
    let mut client = controller.jit_controller().await.unwrap();
    let mut stream = SampleStream::open(&samples, 1 << 20, None).unwrap();
    let shot = decode_shot::<OUTSTANDING>(&config(library, &samples, false), &mut client, &mut stream, None)
        .await
        .unwrap();
    assert_eq!(shot.gadgets, GADGETS);
    assert_eq!(shot.failed_assertions, 0);
    // Untimed gadgets are delivered as they are registered: a batch of each
    // `OUTSTANDING` gadgets, the next registered once the last is decoded.
    let batches = GADGETS.div_ceil(OUTSTANDING);
    assert_eq!(shot.statistics.batches, batches);
    assert_eq!(shot.statistics.readout_batches, batches);
    // Waiting for a decoded batch does not sleep through the idle timeout.
    let idle = Duration::from_millis(200);
    assert!(
        shot.elapsed < idle * u32::try_from(batches / 2).unwrap(),
        "{:?}",
        shot.elapsed
    );
    server.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn runs_stop_at_their_shot_and_error_limits() {
    let directory = tempfile::tempdir().unwrap();
    let samples = write_samples(directory.path(), 2);
    let short = directory.path().join("short.b8");
    std::fs::write(&short, [0; 3]).unwrap();
    let correct = write_library(directory.path(), "correct.deq.jit", &memories(None, false));
    let flipped = write_library(directory.path(), "flipped.deq.jit", &memories(Some(1), false));
    let limited = |library: &str, samples: &Path, shots: usize, errors: usize| {
        let mut config = config(library.to_string(), samples, true);
        config.common.shots = shots;
        config.common.errors = errors;
        config
    };
    // (library, samples, shots, errors) -> (shots, logical errors, failed shots)
    let cases = [
        (&correct, &samples, 0, 0, (2, 0, 0)),
        (&correct, &samples, 1, 0, (1, 0, 0)),
        (&correct, &samples, 0, 1, (2, 0, 0)),
        (&flipped, &samples, 0, 1, (1, 1, 0)),
        (&flipped, &samples, 0, 0, (2, 2, 0)),
        (&correct, &short, 0, 0, (1, 0, 1)),
    ];
    for (library, samples, shots, errors, expected) in cases {
        let (server, controller) = local_controller().await;
        let tally = replay(&limited(library, samples, shots, errors), controller).await.unwrap();
        assert_eq!((tally.shots, tally.logical_errors, tally.failed), expected);
        assert!(tally.decoding >= tally.latency);
        server.shutdown().await.unwrap();
    }
    let (server, controller) = local_controller().await;
    let mut skipping = limited(&correct, &samples, 0, 0);
    skipping.common.skip_shots = 1;
    let Err(error) = replay(&skipping, controller).await else {
        panic!("skipping shots of streamed samples must fail");
    };
    assert!(error.contains("skip_shots"), "{error}");
    server.shutdown().await.unwrap();
}

#[test]
fn lost_measurements_get_another_random_value_in_each_shot() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("loss.b8");
    std::fs::write(&path, [0b0000_0101_u8, 0].repeat(400)).unwrap();
    let mut losses = LossStream::open(path.to_str().unwrap(), 1).unwrap();
    let mut counts = [0; 4];
    for _ in 0..400 {
        let mut outcomes = util::BitVector {
            size: 10,
            data: vec![0b0101_0000, 0b0100_0000],
        };
        let mask = losses.take(&mut outcomes, 1).unwrap();
        losses.mask.end_shot();
        assert_eq!((mask.size, mask.data), (10, vec![0b1010_0000, 0]));
        assert_eq!((outcomes.data[0] & 0b0101_1111, outcomes.data[1]), (0b0101_0000, 0b0100_0000));
        counts[usize::from(outcomes.data[0] >> 7) * 2 + usize::from(outcomes.data[0] >> 5 & 1)] += 1;
    }
    assert!(counts.iter().all(|count| (60..140).contains(count)), "{counts:?}");
    assert!(losses.mask.finished().unwrap());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_program_that_can_lose_qubits_is_replayed_with_its_loss_mask() {
    let directory = tempfile::tempdir().unwrap();
    let samples = write_samples(directory.path(), 2);
    let bytes = std::fs::metadata(&samples).unwrap().len() as usize;
    let mut lossy = memories(None, false);
    for gadget_type in &mut lossy.gadget_types {
        let base = gadget_type.base.as_mut().unwrap();
        if base.gtype == 2 {
            base.loss_model = Some(bin::gadget_type::LossModel {
                losses: vec![bin::gadget_type::loss_model::Loss {
                    probability: 1e-3,
                    loss_measurements: vec![0],
                    ..Default::default()
                }],
                ..Default::default()
            });
        }
    }
    let library = write_library(directory.path(), "lossy.deq.jit", &lossy);
    let mask = directory.path().join("loss.b8");
    let with_mask = StreamConfig {
        loss_filepath: Some(mask.to_str().unwrap().into()),
        ..config(library.clone(), &samples, false)
    };
    std::fs::write(&mask, vec![0; bytes]).unwrap();
    let (server, controller) = local_controller().await;
    let tally = replay(&with_mask, controller).await.unwrap();
    assert_eq!((tally.shots, tally.failed, tally.logical_errors), (2, 0, 0));
    server.shutdown().await.unwrap();

    let ones = std::fs::read(&samples).unwrap();
    for (lost, message) in [
        (vec![0; bytes / 2], "the mask ended before the samples"),
        (vec![0; bytes * 2], "the samples ended before the mask"),
        (ones, "reads 1"),
    ] {
        std::fs::write(&mask, lost).unwrap();
        let (server, controller) = local_controller().await;
        let error = replay(&with_mask, controller).await.err().unwrap();
        assert!(
            error.contains("does not belong to these samples") && error.contains(message),
            "{error}"
        );
        server.shutdown().await.unwrap();
    }
    let (server, controller) = local_controller().await;
    let error = replay(&config(library, &samples, false), controller).await.err().unwrap();
    assert!(error.contains("can lose qubits") && error.contains("--loss-b8"), "{error}");
    server.shutdown().await.unwrap();
}

#[test]
fn the_summary_reports_the_shots_against_their_limits() {
    let tally = Tally {
        max_shots: usize::MAX,
        max_errors: 3,
        shots: 4,
        logical_errors: 1,
        failed: 2,
        decoding: Duration::from_secs(2),
        latency: Duration::from_secs(1),
        uncorrected: 0,
    };
    assert_eq!(
        tally.summary(),
        "=== Simulation Complete ===\n  Shots: 4/4\n  Logical errors: 1/3\n  Failed shots: 2\n  \
         Error rate: 5.000000e-1 \u{b1} 6.93e-1\n  Decoding time: 2.000s (5.000e-1s per shot)\n  \
         Last-batch latency: 1.000s (2.500e-1s per shot)"
    );
    let limited = Tally {
        max_shots: 5,
        max_errors: usize::MAX,
        ..tally
    };
    assert!(limited.summary().contains("Shots: 4/5\n  Logical errors: 1/1\n"));
    let uncorrected = Tally {
        uncorrected: 3,
        ..limited
    };
    assert!(
        uncorrected
            .summary()
            .contains("Failed shots: 2\n  Uncorrected shots: 3 (the decoder gave up on a part of them)\n  Error")
    );
}

#[test]
fn absorbed_batches_set_their_readouts_and_statistics() {
    let mut statistics = Statistics {
        outstanding: 5,
        ..Statistics::default()
    };
    let mut decoded = vec![];
    let delivered = |gadgets, completion_ms, lateness_ms, readouts| Delivered {
        gadgets,
        completion: Duration::from_millis(completion_ms),
        lateness: Duration::from_millis(lateness_ms),
        uncorrected: gadgets - 1,
        readouts,
    };
    let values = crate::misc::bit_vector::from_sparse_indices(5, &[0, 2, 4]);
    absorb(delivered(3, 2, 1, vec![(62, 5, Some(values))]), &mut statistics, &mut decoded).unwrap();
    absorb(delivered(2, 1, 3, vec![]), &mut statistics, &mut decoded).unwrap();
    assert_eq!(decoded, vec![1 << 62, 0b101]);
    assert_eq!(statistics.batches, 2);
    assert_eq!(statistics.readout_batches, 1);
    assert_eq!(statistics.outstanding, 0);
    assert_eq!(statistics.uncorrected, 3);
    assert_eq!(statistics.total_lateness, Duration::from_millis(4));
    assert_eq!(statistics.max_lateness, Duration::from_millis(3));
    assert_eq!(statistics.max_readout_lateness, Duration::from_millis(1));
    assert_eq!(statistics.last_completion, Duration::from_millis(2));
    assert_eq!(statistics.last_lateness, Duration::from_millis(3));

    let short = crate::misc::bit_vector::from_sparse_indices(1, &[]);
    for (readouts, message) in [(None, "no readouts"), (Some(short), "wrong number")] {
        let mut statistics = Statistics {
            outstanding: 1,
            ..Statistics::default()
        };
        let error = absorb(delivered(1, 0, 0, vec![(0, 2, readouts)]), &mut statistics, &mut decoded).unwrap_err();
        assert!(error.to_string().contains(message), "{error}");
    }
}

#[test]
fn completed_registrations_are_forgotten_beyond_the_limit() {
    let mut senders = Vec::new();
    let mut registering = hashbrown::HashMap::new();
    for (gid, done) in [(1, true), (2, false), (3, true)] {
        let (sender, receiver) = watch::channel(done);
        senders.push(sender);
        registering.insert(gid, receiver);
    }
    forget_registered(&mut registering, 3);
    assert_eq!(registering.len(), 3);
    forget_registered(&mut registering, 2);
    assert_eq!(registering.keys().copied().collect::<Vec<_>>(), vec![2]);
}

#[test]
fn progress_is_reported_once_per_interval() {
    let mut recent = Instant::now();
    assert!(!report_due(&mut recent));
    let mut overdue = Instant::now().checked_sub(REPORT_INTERVAL).unwrap();
    assert!(report_due(&mut overdue));
    assert!(overdue.elapsed() < REPORT_INTERVAL);
}
