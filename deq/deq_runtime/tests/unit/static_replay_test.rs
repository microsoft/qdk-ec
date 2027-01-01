use super::*;
use crate::coordinator::block_coordinator::BlockCoordinator;
use crate::coordinator::block_coordinator::tests::{chain, coordinator, run_shot, small_config, types};
use crate::coordinator::coordinator_server::Coordinator;
use crate::coordinator::{CoordinatorClient, DynCoordinator};
use crate::decoder::backend::{DecodeError, DecodeRequest, DecoderInstance};
use crate::decoder::blackbox_decoder::{DecodingHypergraph, ParityFactor};
use crate::decoder::{Decoder, DynDecoder};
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

fn mwpm() -> DynDecoder {
    crate::decoder::DecoderType::BlackBoxMwpm.create(serde_json::json!({"parallel": 2}))
}

/// The block coordinator decoding `program` behind a streaming static controller.
async fn controller(program: &Path, decoder: DynDecoder) -> Arc<StaticController> {
    let block = Arc::new(BlockCoordinator::new(small_config(0), decoder));
    let controller = Arc::new(StaticController::new(
        serde_json::json!({"filepath": program, "stream_program": true}),
    ));
    controller.start(CoordinatorClient::Local(DynCoordinator::Block(block))).await;
    controller
}

async fn simulate(program: &Path, samples: &Path, output: &Path, series: &Path, lead_seconds: f64) -> serde_json::Value {
    let controller = controller(program, mwpm()).await;
    let simulator = crate::simulator::StaticSimulator::new(serde_json::json!({
        "samples_filepath": samples,
        "shots": 0,
        "strict_timing": true,
        "registration_lead_seconds": lead_seconds,
        "output": output,
        "latency_series": series,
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

/// Every shot of `samples`, as `ReplayConfig` reads them by default.
fn replay_config(samples: &Path) -> ReplayConfig {
    ReplayConfig {
        program: None,
        samples: samples.to_path_buf(),
        shots: 0,
        errors: 0,
        warmup_shots: 0,
        lead: Duration::ZERO,
        cpus: None,
        output: None,
        latency_series: None,
        schedule_window: 1 << 20,
    }
}

/// Replay `program` with `config`, returning the aggregate and each shot's line.
async fn replay_lines(program: &Path, config: ReplayConfig) -> (Result<serde_json::Value, String>, Vec<serde_json::Value>) {
    replay_lines_with(program, config, mwpm()).await
}

async fn replay_lines_with(
    program: &Path,
    config: ReplayConfig,
    decoder: DynDecoder,
) -> (Result<serde_json::Value, String>, Vec<serde_json::Value>) {
    let controller = controller(program, decoder).await;
    let runtime = tokio::runtime::Handle::current();
    tokio::task::spawn_blocking(move || {
        let mut lines = Vec::new();
        let result = replay(&config, &controller, &runtime, |line| lines.push(line.clone()));
        (result, lines)
    })
    .await
    .unwrap()
}

/// The chain's measurements and `shots` copies of them in `b8`.
fn chain_samples(directory: &Path, shots: usize) -> (BitVector, PathBuf) {
    let indices: Vec<u64> = (0..COUNT).filter(|index| (index * 7 + index / 3) % 11 < 3).collect();
    let mut shot = vec![0_u8; usize::try_from(COUNT).unwrap().div_ceil(8)];
    for &index in &indices {
        let index = usize::try_from(index).unwrap();
        shot[index / 8] |= 1 << (index % 8);
    }
    let samples = directory.join(format!("samples-{shots}.b8"));
    std::fs::write(&samples, shot.repeat(shots)).unwrap();
    (bit_vector::from_sparse_indices(COUNT, &indices), samples)
}

fn microseconds(distribution: &serde_json::Value, statistic: &str) -> f64 {
    distribution[statistic].as_f64().unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn shots_are_timed_on_arrival_and_judged_by_their_assertions() {
    let directory = tempfile::tempdir().unwrap();
    let (outcomes, samples) = chain_samples(directory.path(), 2);
    let program = timed_chain(directory.path(), &outcomes, false).await;
    let series = directory.path().join("series.jsonl");
    // Gadgets complete 20 µs apart, so a 1 ms lead executes 50 gadgets ahead.
    for lead_seconds in [0.0, 0.001] {
        let summary = simulate(
            &program,
            &samples,
            &directory.path().join("summary.json"),
            &series,
            lead_seconds,
        )
        .await;
        assert_eq!(summary["shots"], 2);
        assert_eq!(summary["logical_error_shots"], 0);
        assert_eq!(summary["intermediate"]["samples"], 2 * (COUNT - 1));
        assert_eq!(summary["final"]["samples"], 2);
        // A shot's readouts are summarized in one line by default.
        assert_eq!(std::fs::read_to_string(&series).unwrap().lines().count(), 2);
    }

    let wrong = timed_chain(directory.path(), &outcomes, true).await;
    let summary = simulate(&wrong, &samples, &directory.path().join("wrong.json"), &series, 0.0).await;
    assert_eq!(summary["logical_error_shots"], 2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn each_shot_is_reported_and_the_shots_after_the_warmup_are_aggregated() {
    let directory = tempfile::tempdir().unwrap();
    let (outcomes, samples) = chain_samples(directory.path(), 3);
    let program = timed_chain(directory.path(), &outcomes, false).await;
    let config = ReplayConfig {
        program: Some(program.clone()),
        warmup_shots: 1,
        lead: Duration::from_millis(1),
        ..replay_config(&samples)
    };
    let (aggregate, lines) = replay_lines(&program, config).await;
    let aggregate = aggregate.unwrap();
    assert_eq!(lines.len(), 3);
    for (shot, line) in lines.iter().enumerate() {
        assert_eq!(line["shot"], shot);
        assert_eq!(line["warmup"], shot == 0);
        for count in ["gadgets", "measurements", "readouts", "assertions"] {
            assert_eq!(line[count], COUNT, "{count}");
        }
        assert_eq!(line["failed_assertions"], 0);
        assert_eq!(line["uncorrected_gadgets"], 0);
        assert_eq!(line["logical_error"], false);
        assert_eq!(line["intermediate"]["samples"], COUNT - 1);
        assert_eq!(line["final"]["samples"], 1);
        assert_eq!(line["scheduled_seconds"], 0.006);
        let late = line["max_late_input_us"].as_f64().unwrap();
        assert!((0.0..10_000_000.0).contains(&late), "{late}");
        assert_eq!(line["peak_rss_gib"].is_number(), cfg!(target_os = "linux"));
        // A readout cannot be decoded before the last input it depended on,
        // which completes no earlier than its own gadget.
        let latest = &line["from_latest_input"];
        assert!(latest["samples"].as_u64().unwrap() > 0);
        let own = microseconds(&line["intermediate"], "max_us").max(microseconds(&line["final"], "max_us"));
        assert!(microseconds(latest, "max_us") <= own, "{line}");
    }
    assert_eq!(aggregate["shots"], 3);
    assert_eq!(aggregate["warmup_shots"], 1);
    assert_eq!(aggregate["logical_error_shots"], 0);
    assert_eq!(aggregate["intermediate"]["samples"], 2 * (COUNT - 1));
    assert_eq!(aggregate["final"]["samples"], 2);
}

/// Early answers that are no corrections must not pass for a fast decoder.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn gadgets_on_which_the_decoder_gives_up_are_counted() {
    struct GivesUp;
    impl DecoderInstance for GivesUp {
        fn new(_: &DecodingHypergraph, _: &serde_json::Value) -> Self {
            Self
        }
        fn decode(&mut self, _: DecodeRequest<'_>) -> Result<ParityFactor, DecodeError> {
            Ok(ParityFactor {
                gave_up: true,
                ..Default::default()
            })
        }
        fn reset(&mut self) {}
    }
    let decoder = || {
        DynDecoder::Native(Arc::new(Decoder::with_instance::<GivesUp>(
            serde_json::json!({"parallel": 2}),
        )))
    };
    let directory = tempfile::tempdir().unwrap();
    let (outcomes, samples) = chain_samples(directory.path(), 3);
    let program = timed_chain(directory.path(), &outcomes, false).await;
    let block = BlockCoordinator::new(small_config(0), decoder());
    block.load_library(tonic::Request::new(types(&chain(COUNT)))).await.unwrap();
    let readouts = run_shot(&block, &chain(COUNT), &outcomes).await.unwrap();
    let expected = readouts.iter().filter(|readouts| readouts.uncorrected).count();
    assert!(expected > 0);
    let config = ReplayConfig {
        program: Some(program.clone()),
        warmup_shots: 1,
        ..replay_config(&samples)
    };
    let (aggregate, lines) = replay_lines_with(&program, config, decoder()).await;
    assert_eq!(lines.len(), 3);
    assert!(lines.iter().all(|line| line["uncorrected_gadgets"] == expected));
    assert_eq!(aggregate.unwrap()["uncorrected_gadgets"], 2 * expected);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn replays_stop_at_their_shot_and_error_limits() {
    let directory = tempfile::tempdir().unwrap();
    let (outcomes, samples) = chain_samples(directory.path(), 2);
    let correct = timed_chain(directory.path(), &outcomes, false).await;
    let wrong = timed_chain(directory.path(), &outcomes, true).await;
    // (program, shots, errors) -> shots replayed
    for (program, shots, errors, expected) in
        [(&correct, 1, 0, 1), (&correct, 0, 1, 2), (&wrong, 0, 1, 1), (&wrong, 0, 0, 2)]
    {
        let config = ReplayConfig {
            program: Some(program.clone()),
            shots,
            errors,
            ..replay_config(&samples)
        };
        let (aggregate, lines) = replay_lines(program, config).await;
        assert_eq!(aggregate.unwrap()["shots"], expected);
        assert_eq!(lines.len(), expected);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_program_that_can_lose_qubits_is_rejected() {
    let directory = tempfile::tempdir().unwrap();
    let (outcomes, _) = chain_samples(directory.path(), 1);
    let program = timed_chain(directory.path(), &outcomes, false).await;
    let mut library = crate::bin::Library::decode(std::fs::read(&program).unwrap().as_slice()).unwrap();
    library.gadget_types.last_mut().unwrap().loss_model = Some(crate::bin::gadget_type::LossModel {
        losses: vec![crate::bin::gadget_type::loss_model::Loss {
            probability: 1e-9,
            ..Default::default()
        }],
        ..Default::default()
    });
    std::fs::write(&program, library.encode_to_vec()).unwrap();
    let (sender, _deliveries) = mpsc::sync_channel(COUNT as usize);
    let error = schedule_shot(&program, &Schedule::new(1 << 10), &sender).unwrap_err();
    assert!(
        error.contains("can lose qubits") && error.contains("deq simulate timing --loss-b8"),
        "{error}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_readout_depending_on_a_gadget_outside_the_window_fails_the_shot() {
    let directory = tempfile::tempdir().unwrap();
    let (outcomes, samples) = chain_samples(directory.path(), 1);
    let program = timed_chain(directory.path(), &outcomes, false).await;
    let config = ReplayConfig {
        program: Some(program.clone()),
        schedule_window: 1,
        ..replay_config(&samples)
    };
    let error = replay_lines(&program, config).await.0.unwrap_err();
    assert!(error.starts_with("shot 0: a readout depended on gadget"), "{error}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_thread_that_cannot_take_its_cpu_fails_the_shot() {
    let directory = tempfile::tempdir().unwrap();
    let (outcomes, samples) = chain_samples(directory.path(), 1);
    let program = timed_chain(directory.path(), &outcomes, false).await;
    let config = ReplayConfig {
        program: Some(program.clone()),
        cpus: Some(vec![usize::MAX, 0, 0]),
        ..replay_config(&samples)
    };
    assert!(replay_lines(&program, config).await.0.is_err());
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
    for index in (0..total + 70).chain([128 * 11, 1 << 30]) {
        assert_eq!(finished.get(index).unwrap(), index < total && value(index), "readout {index}");
    }
}

#[test]
fn stored_chunks_after_a_chunk_still_receiving_are_read_back() {
    let mut decoded = DecodedReadouts::with_chunk_words(1, None).unwrap();
    let value = |index: usize| index.is_multiple_of(3);
    let indices: Vec<u64> = (0..64).filter(|&bit| value(64 + bit)).map(|bit| bit as u64).collect();
    decoded
        .record(64, 64, &crate::misc::bit_vector::from_sparse_indices(64, &indices))
        .unwrap();
    decoded
        .record(0, 2, &crate::misc::bit_vector::from_sparse_indices(2, &[0]))
        .unwrap();
    let finished = decoded.finish().unwrap();
    assert_eq!(finished.first_chunk, 0);
    for index in 0..128 {
        assert_eq!(
            finished.get(index).unwrap(),
            if index < 64 { index == 0 } else { value(index) }
        );
    }
}

#[test]
fn readouts_arriving_too_far_ahead_of_an_awaited_one_fail_instead_of_exhausting_memory() {
    let bits = crate::misc::bit_vector::from_sparse_indices(1, &[0]);
    let mut decoded = DecodedReadouts::with_chunk_words(1, None).unwrap();
    decoded.record(64 * (MAX_RESIDENT_CHUNKS - 1), 1, &bits).unwrap();
    assert_eq!(decoded.resident.len(), MAX_RESIDENT_CHUNKS);
    let mut decoded = DecodedReadouts::with_chunk_words(1, None).unwrap();
    let error = decoded.record(64 * MAX_RESIDENT_CHUNKS, 1, &bits).unwrap_err();
    assert!(error.contains("after an earlier readout still awaited"), "{error}");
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

#[test]
fn readouts_are_timed_from_recently_scheduled_gadgets_only() {
    let schedule = Schedule::new(4);
    for gid in 0..7 {
        schedule.completion_ns[gid & schedule.mask].store(1_000 * (gid as u64 + 1), Ordering::Relaxed);
    }
    schedule.scheduled.store(7, Ordering::Release);
    for gid in 4..7 {
        assert_eq!(schedule.completion_ns(gid), Ok(1_000 * (gid as u64 + 1)));
    }
    for gid in [0, 3, 7, 100] {
        assert!(
            schedule
                .completion_ns(gid)
                .unwrap_err()
                .contains("outside the last 4 gadgets"),
            "gadget {gid}"
        );
    }
    schedule.fail("first".into());
    schedule.fail("second".into());
    assert!(schedule.failed.load(Ordering::Acquire));
    assert_eq!(schedule.error.lock().unwrap().as_deref(), Some("first"));
}

/// The decoding system's response for gadget `gid`.
fn response(gid: u64, latest_input_gid: u64, values: &[bool]) -> Result<crate::coordinator::Readouts, tonic::Status> {
    Ok(crate::coordinator::Readouts {
        gid,
        readouts: Some(BitVector {
            size: values.len() as u64,
            data: bit_vector::pack_bits(values),
        }),
        latest_input_gid,
        ..Default::default()
    })
}

/// Four gadgets with 2, 0, 3, and 1 readouts, completing 1, 2, 3, and 4 ms
/// into the shot, of which the last is final, and `total` readouts.
fn four_gadgets(total: u64) -> Schedule {
    let schedule = Schedule::new(8);
    for (gid, (completion_ms, readout_start, readout_count)) in
        [(1, 0, 2), (2, 2, 0), (3, 2, 3), (4, 5, 1)].into_iter().enumerate()
    {
        let completion_ns = completion_ms * 1_000_000;
        schedule.completion_ns[gid].store(completion_ns, Ordering::Relaxed);
        schedule.outstanding.lock().unwrap().insert(
            gid,
            Outstanding {
                completion_ns,
                readout_start,
                readout_count,
            },
        );
    }
    schedule.scheduled.store(4, Ordering::Release);
    schedule.total_readouts.store(total, Ordering::Release);
    schedule.final_completion_ns.store(4_000_000, Ordering::Release);
    schedule
}

/// Consume `responses` of `schedule`'s shot, which began 10 ms ago.
fn consume(
    schedule: &Schedule,
    responses: Vec<Result<crate::coordinator::Readouts, tonic::Status>>,
) -> Result<ShotSummary, String> {
    let (sender, receiver) = mpsc::channel();
    sender
        .send(Box::pin(futures_util::stream::iter(responses)) as crate::coordinator::ReadoutStream)
        .unwrap();
    drop(sender);
    let origin = Instant::now().checked_sub(Duration::from_millis(10)).unwrap();
    consume_shot(&receiver, schedule, origin, false, None, None)
}

#[test]
fn arriving_readouts_are_timed_recorded_and_judged() {
    let schedule = four_gadgets(6);
    // Readouts 0 to 5 are 1, 0, 1, 1, 0, 1.
    schedule.assertions.lock().unwrap().extend([
        (vec![0, 2], false),
        (vec![0, 1], true),
        (vec![3, 5, 4], false),
        (vec![5], false),
        (vec![2, 3, 5], true),
    ]);
    let summary = consume(
        &schedule,
        vec![
            response(2, 0, &[]),
            response(1, 0, &[true, false]),
            response(4, 4, &[true]),
            response(3, 0, &[true, true, false]),
        ],
    )
    .unwrap();
    assert_eq!(summary.readouts, 6);
    assert_eq!(summary.assertions, 5);
    assert_eq!(summary.failed_assertions, 1);
    let (intermediate, last, latest) = (
        summary.intermediate.to_json(),
        summary.final_readouts.to_json(),
        summary.from_latest_input.to_json(),
    );
    assert_eq!(intermediate["samples"], 5);
    assert_eq!(last["samples"], 1);
    // The last gadget's readout depended on its own measurements last.
    assert_eq!(latest, last);
    assert!(microseconds(&intermediate, "max_us") >= 7_000.0);
}

#[test]
fn readouts_that_do_not_match_the_schedule_fail_the_shot() {
    let cases = [
        (
            6,
            vec![response(1, 0, &[true, false]), response(1, 0, &[true, false])],
            "arrived twice",
        ),
        (
            6,
            vec![response(1, 0, &[true, false, true])],
            "returned 3 readouts instead of 2",
        ),
        (
            6,
            vec![response(1, 0, &[true, false])],
            "the coordinator stopped after 2 of 6 readouts",
        ),
        (
            u64::MAX,
            vec![response(1, 0, &[true, false])],
            "the readouts ended before the program was read",
        ),
    ];
    for (total, responses, message) in cases {
        let error = consume(&four_gadgets(total), responses).unwrap_err();
        assert!(error.contains(message), "{error}");
    }
}

#[derive(Debug, PartialEq)]
enum Call {
    /// Executing through `gadgets` gadgets, after `polls` deliveries were requested.
    Execute { gadgets: usize, polls: usize },
    /// Decoding through `gadgets` gadgets with `measurements`; `last` once the
    /// final completion is known.
    Decode {
        gadgets: usize,
        measurements: Vec<bool>,
        polls: usize,
        last: bool,
    },
}

/// The measurements of two shots of six gadgets, in `b8`.
const MEASUREMENTS: [bool; 9] = [true, false, true, true, false, false, true, false, true];

fn two_shots(directory: &Path) -> PathBuf {
    let path = directory.join("deliveries.b8");
    let shot: Vec<u8> = MEASUREMENTS
        .chunks(8)
        .map(|chunk| chunk.iter().rev().fold(0, |byte, &bit| byte << 1 | u8::from(bit)))
        .collect();
    std::fs::write(&path, shot.repeat(2)).unwrap();
    path
}

/// A delivery's program time origin, outcome, and calls, each with when it was made.
type Recorded = (Instant, Result<(usize, usize, u64), String>, Vec<(Call, Instant)>);

/// Deliver gadgets `(completion_ns, measurements)` of `samples` with `lead_ns`,
/// recording each call and when it was made. Program time begins `start`
/// after the samples are ready, or long before without `start`.
fn deliver(samples: &Path, gadgets: &[(u64, usize)], lead_ns: u64, start: Option<Duration>, spin: bool) -> Recorded {
    let schedule = Schedule::new(4);
    let mut stream = SampleStream::open(samples, 0, None).unwrap();
    assert!(!stream.finished().unwrap());
    let origin = start.map_or_else(
        || Instant::now().checked_sub(Duration::from_secs(1)).unwrap(),
        |start| Instant::now() + start,
    );
    // A delivery that stopped making progress fails at once instead of recording without end.
    const MAX_CALLS: usize = 64;
    let polls = std::cell::Cell::new(0);
    let calls = std::cell::RefCell::new(Vec::new());
    let record = |call| {
        let mut calls = calls.borrow_mut();
        assert!(calls.len() < MAX_CALLS, "the delivery made too many calls");
        calls.push((call, Instant::now()));
        Ok(())
    };
    let mut upcoming = gadgets.iter().map(|&(completion_ns, measurements)| Delivery {
        completion_ns,
        measurements,
    });
    let result = deliver_shot(
        &mut stream,
        || {
            polls.set(polls.get() + 1);
            assert!(polls.get() < MAX_CALLS, "the delivery polled too often");
            upcoming.next()
        },
        &schedule,
        Pace {
            origin,
            lead: Duration::from_nanos(lead_ns),
            spin,
        },
        |gadgets| {
            record(Call::Execute {
                gadgets,
                polls: polls.get(),
            })
        },
        |batch, gadgets| {
            record(Call::Decode {
                gadgets,
                measurements: bit_vector::unpack_bits(&batch.data, batch.size),
                polls: polls.get(),
                last: schedule.final_completion_ns.load(Ordering::Acquire) != u64::MAX,
            })
        },
    );
    if result.is_ok() {
        // The shot ends on a byte, where the next one starts.
        let next = stream.take(MEASUREMENTS.len()).unwrap();
        assert_eq!(bit_vector::unpack_bits(&next.data, next.size), MEASUREMENTS);
    }
    (origin, result, calls.into_inner())
}

const GADGETS: [(u64, usize); 6] = [(10, 1), (20, 2), (20, 0), (30, 3), (45, 1), (60, 2)];

fn decode(gadgets: usize, measurements: std::ops::Range<usize>, polls: usize, last: bool) -> Call {
    Call::Decode {
        gadgets,
        measurements: MEASUREMENTS[measurements].to_vec(),
        polls,
        last,
    }
}

#[test]
fn gadgets_are_executed_their_lead_ahead_and_delivered_in_batches_of_equal_completions() {
    let directory = tempfile::tempdir().unwrap();
    let samples = two_shots(directory.path());
    let execute = |gadgets, polls| Call::Execute { gadgets, polls };
    let cases = [
        (
            0,
            vec![
                decode(1, 0..1, 2, false),
                decode(3, 1..3, 4, false),
                decode(4, 3..6, 5, false),
                decode(5, 6..7, 6, false),
                decode(6, 7..9, 7, true),
            ],
        ),
        (
            15,
            vec![
                execute(1, 2),
                execute(3, 4),
                decode(1, 0..1, 4, false),
                execute(4, 5),
                decode(3, 1..3, 5, false),
                decode(4, 3..6, 5, false),
                execute(5, 6),
                decode(5, 6..7, 6, false),
                execute(6, 7),
                decode(6, 7..9, 7, true),
            ],
        ),
        (
            100,
            vec![
                execute(6, 7),
                decode(1, 0..1, 7, false),
                decode(3, 1..3, 7, false),
                decode(4, 3..6, 7, false),
                decode(5, 6..7, 7, false),
                decode(6, 7..9, 7, true),
            ],
        ),
    ];
    for (lead_ns, expected) in cases {
        let (_, result, calls) = deliver(&samples, &GADGETS, lead_ns, None, false);
        let (delivered, measurements, _) = result.unwrap();
        assert_eq!((delivered, measurements), (6, 9), "lead {lead_ns}");
        let calls: Vec<Call> = calls.into_iter().map(|(call, _)| call).collect();
        assert_eq!(calls, expected, "lead {lead_ns}");
    }
}

#[test]
fn deliveries_wait_for_their_completion_and_executions_for_their_lead() {
    let directory = tempfile::tempdir().unwrap();
    let samples = two_shots(directory.path());
    let millisecond = 1_000_000;
    let gadgets = GADGETS.map(|(completion, measurements)| (completion * millisecond / 5, measurements));
    let lead_ns = 3 * millisecond;
    for spin in [false, true] {
        let (origin, result, calls) = deliver(&samples, &gadgets, lead_ns, Some(Duration::from_millis(10)), spin);
        let (delivered, measurements, max_late_ns) = result.unwrap();
        assert_eq!((delivered, measurements), (6, 9));
        assert!(max_late_ns < 10_000 * millisecond);
        assert_eq!(calls.len(), 10);
        for (call, at) in calls {
            let (through, ahead) = match call {
                Call::Execute { gadgets, .. } => (gadgets, lead_ns),
                Call::Decode { gadgets, .. } => (gadgets, 0),
            };
            let due = gadgets[through - 1].0.saturating_sub(ahead);
            assert!(
                at >= origin + Duration::from_nanos(due),
                "spin {spin}: gadget {through} early"
            );
        }
    }
}

#[test]
fn decreasing_completions_fail_the_delivery() {
    let directory = tempfile::tempdir().unwrap();
    let samples = two_shots(directory.path());
    let (_, result, calls) = deliver(&samples, &[(10, 1), (5, 1)], 0, None, false);
    assert!(result.unwrap_err().contains("nondecreasing"));
    assert!(calls.is_empty());
}

#[test]
fn the_readout_thread_is_woken_by_its_streams() {
    let wakes = Arc::new(AtomicUsize::new(0));
    let unpark = {
        let wakes = Arc::clone(&wakes);
        move || {
            wakes.fetch_add(1, Ordering::Relaxed);
        }
    };
    let waker = std::task::Waker::from(Arc::new(Unpark(unpark)));
    waker.wake_by_ref();
    assert_eq!(wakes.load(Ordering::Relaxed), 1);
    waker.wake();
    assert_eq!(wakes.load(Ordering::Relaxed), 2);
}

#[test]
fn peak_resident_memory_is_read_in_gib() {
    assert_eq!(peak_rss_gib_in("Name:\ttest\nVmHWM:\t 2097152 kB\nVmRSS:\t1 kB\n"), Some(2.0));
    assert_eq!(peak_rss_gib_in("VmRSS:\t1 kB\n"), None);
    let read = || {
        std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|status| peak_rss_gib_in(&status))
    };
    let before = read();
    let peak = peak_rss_gib();
    let after = read();
    match (before, after) {
        (Some(before), Some(after)) => assert!(peak.is_some_and(|peak| before <= peak && peak <= after), "{peak:?}"),
        _ => assert_eq!(peak, None),
    }
}

#[test]
fn threads_are_bound_only_to_the_cpus_they_are_given() {
    assert_eq!(bind(None), Ok(()));
    assert!(bind(Some(&[usize::MAX])).is_err());
}

#[test]
fn shots_start_after_a_delay_and_report_in_their_units() {
    let before = Instant::now();
    assert!(shot_origin() >= before + SHOT_START_DELAY);
    assert!((nanoseconds_in(1_500, 1e3) - 1.5).abs() < 1e-12);
    assert!((nanoseconds_in(6_000_000, 1e9) - 0.006).abs() < 1e-15);
}
