//! Decode a sampled `.deq.jit` program by streaming both the program and its samples from disk.
//!
//! The in-memory JIT simulator registers every gadget and creates every decode
//! request before the shot starts, which bounds program size by memory. This
//! client instead reads gadgets in program order with
//! [`crate::jit::sampler::JitProgramStream`] and their measurements from a Stim
//! `b8` file written by `deq sample --fast-dem`. Each gadget is registered
//! `registration_lead_seconds` before its completion and delivered at its
//! completion, both relative to the shot start; gadgets completing at the same
//! time are registered and delivered in one batch. Memory holds the registration
//! lead window and the decode requests still in flight, not the program.
//!
//! Logical errors are judged by the `ASSERT_EQ` rows stored in gadget metadata:
//! a shot fails when any decoded readout parity differs from its asserted value.

use crate::controller::jit_controller::BatchOutcomes;
use crate::controller::jit_controller::jit_controller_client::JitControllerClient;
use crate::jit::sampler::{JitProgramStream, assertion_rows};
use crate::misc::deadline::DeadlineTimer;
use crate::simulator::common::CommonSimulatorConfig;
use crate::{coordinator, jit, util};
use prost::Message;
use std::collections::VecDeque;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::time::{Duration, Instant};
use tokio::sync::oneshot::Sender;
use tokio::sync::watch;
use tokio::task::JoinSet;

type BoxError = Box<dyn std::error::Error + Send + Sync>;

/// Paths and timing for one streamed simulation.
pub struct StreamConfig {
    pub jit_library_filepath: String,
    pub samples_filepath: String,
    pub registration_lead: Duration,
    pub common: CommonSimulatorConfig,
}

/// Read `count` bits of a Stim `b8` stream into an MSB-first [`util::BitVector`].
struct SampleReader {
    reader: BufReader<std::fs::File>,
    byte: u8,
    remaining: u32,
}

impl SampleReader {
    fn open(path: &str, offset: u64) -> std::io::Result<Self> {
        if crate::jit::sampler::is_compressed_sample_path(std::path::Path::new(path)) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "compressed samples need sequential reading; decompress them or use the static-stream simulator",
            ));
        }
        let mut file = std::fs::File::open(path)?;
        file.seek(SeekFrom::Start(offset))?;
        Ok(Self {
            reader: BufReader::with_capacity(1 << 20, file),
            byte: 0,
            remaining: 0,
        })
    }

    fn read(&mut self, count: usize) -> std::io::Result<util::BitVector> {
        let mut data = vec![0_u8; count.div_ceil(8)];
        for index in 0..count {
            if self.remaining == 0 {
                let mut byte = [0];
                self.reader.read_exact(&mut byte)?;
                self.byte = byte[0];
                self.remaining = 8;
            }
            if self.byte & 1 != 0 {
                data[index / 8] |= 0x80 >> (index % 8);
            }
            self.byte >>= 1;
            self.remaining -= 1;
        }
        Ok(util::BitVector {
            size: count as u64,
            data,
        })
    }
}

/// A registered gadget waiting for its completion deadline.
struct Pending {
    registered: watch::Receiver<bool>,
    completion: Duration,
    outcomes: coordinator::Outcomes,
    readout_offset: u64,
    readouts: u64,
}

/// Decode results of one delivered batch.
struct Delivered {
    gadgets: u64,
    completion: Duration,
    lateness: Duration,
    readouts: Vec<(u64, u64, Option<util::BitVector>)>,
}

#[derive(Default)]
struct Statistics {
    batches: u64,
    readout_batches: u64,
    total_lateness: Duration,
    max_lateness: Duration,
    max_readout_lateness: Duration,
    last_completion: Duration,
    last_lateness: Duration,
    outstanding: u64,
}

/// Outcome of one streamed shot.
struct Shot {
    measurements: u64,
    gadgets: u64,
    failed_assertions: usize,
    assertions: usize,
    elapsed: Duration,
    statistics: Statistics,
}

/// Requests still awaiting responses before registration pauses.
const MAX_IN_FLIGHT_BATCHES: usize = 4096;
/// Largest registration batch.
const MAX_REGISTRATION_BATCH: usize = 65_536;
/// Concurrent `Execute` calls; independent gadgets compile in parallel in the controller.
const MAX_CONCURRENT_REGISTRATIONS: usize = 512;
/// Gadgets registered but not yet decoded. When the runtime falls behind,
/// registration pauses instead of buffering the program, so lateness grows
/// while memory stays bounded.
const MAX_OUTSTANDING_GADGETS: u64 = 262_144;

fn completion(gadget: &crate::bin::Gadget) -> Result<Duration, BoxError> {
    let (start, duration) =
        super::program_timing::gadget_timing(gadget)?.ok_or("streamed decoding needs PROGRAM timing on every gadget")?;
    Ok(Duration::from_nanos(
        start.checked_add(duration).ok_or("gadget completion overflows")?,
    ))
}

/// Read the next instruction and its delivery deadline, checking completion order.
fn fetch(
    stream: &mut JitProgramStream<Box<dyn Read + Send>>,
    strict: bool,
    previous: &mut Duration,
) -> Result<Option<(Duration, jit::JitInstruction)>, BoxError> {
    let Some(bytes) = stream.next_instruction()? else {
        return Ok(None);
    };
    let instruction = jit::JitInstruction::decode(bytes)?;
    let gadget = instruction.gadget.as_ref().ok_or("JIT instruction without gadget")?;
    let due = if strict { completion(gadget)? } else { Duration::ZERO };
    if due < *previous {
        return Err("gadget completion times must be nondecreasing".into());
    }
    *previous = due;
    Ok(Some((due, instruction)))
}

fn absorb(delivered: Delivered, statistics: &mut Statistics, decoded: &mut Vec<u64>) -> Result<(), BoxError> {
    statistics.batches += 1;
    statistics.outstanding -= delivered.gadgets;
    statistics.total_lateness += delivered.lateness;
    statistics.max_lateness = statistics.max_lateness.max(delivered.lateness);
    statistics.last_completion = statistics.last_completion.max(delivered.completion);
    statistics.last_lateness = delivered.lateness;
    if !delivered.readouts.is_empty() {
        statistics.readout_batches += 1;
        statistics.max_readout_lateness = statistics.max_readout_lateness.max(delivered.lateness);
    }
    for (offset, count, values) in delivered.readouts {
        let values = values.ok_or("decoder returned no readouts")?;
        if values.size != count {
            return Err("decoder returned the wrong number of readouts".into());
        }
        for index in 0..count {
            let global = offset + index;
            let word = usize::try_from(global / 64)?;
            if decoded.len() <= word {
                decoded.resize(word + 1, 0);
            }
            if crate::misc::bit_vector::get_bit(&values, index) {
                decoded[word] |= 1 << (global % 64);
            }
        }
    }
    Ok(())
}

async fn decode_shot(
    config: &StreamConfig,
    client: &mut JitControllerClient<tonic::transport::Channel>,
    sample_offset: u64,
) -> Result<Shot, BoxError> {
    let mut stream = JitProgramStream::new(crate::jit::sampler::open_jit_file(&config.jit_library_filepath)?)?;
    let counts: hashbrown::HashMap<u64, (usize, u64)> = stream
        .gadget_types
        .iter()
        .filter_map(|gadget_type| gadget_type.base.as_ref())
        .map(|base| (base.gtype, (base.measurements.len(), base.readouts.len() as u64)))
        .collect();
    let mut samples = SampleReader::open(&config.samples_filepath, sample_offset)?;
    let timer = DeadlineTimer::new()?;
    let strict = config.common.strict_timing;
    let mut registered: VecDeque<Pending> = VecDeque::new();
    let mut in_flight: JoinSet<Result<Delivered, BoxError>> = JoinSet::new();
    let mut decoded_readouts: Vec<u64> = vec![];
    let mut assertions: Vec<(Vec<u64>, bool)> = vec![];
    let mut statistics = Statistics::default();
    let (mut readout_total, mut measurement_total, mut gadget_total) = (0_u64, 0_u64, 0_u64);
    let mut previous_completion = Duration::ZERO;
    let mut registering: hashbrown::HashMap<u64, watch::Receiver<bool>> = hashbrown::HashMap::new();
    let mut registrations: JoinSet<Result<(), BoxError>> = JoinSet::new();
    let registration_slots = std::sync::Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_REGISTRATIONS));
    let mut last_report = Instant::now();
    let t0 = Instant::now();
    let mut upcoming = fetch(&mut stream, strict, &mut previous_completion)?;
    let mut exhausted = upcoming.is_none();

    loop {
        while let Some(result) = in_flight.try_join_next() {
            absorb(result??, &mut statistics, &mut decoded_readouts)?;
        }
        while let Some(result) = registrations.try_join_next() {
            result??;
        }
        if registering.len() > 4 * MAX_REGISTRATION_BATCH {
            registering.retain(|_, done| !*done.borrow());
        }
        while in_flight.len() >= MAX_IN_FLIGHT_BATCHES {
            let result = in_flight.join_next().await.unwrap();
            absorb(result??, &mut statistics, &mut decoded_readouts)?;
        }
        if last_report.elapsed() >= Duration::from_secs(60) {
            last_report = Instant::now();
            if let Ok(stats) = client.get_memory_stats(()).await.map(tonic::Response::into_inner) {
                eprintln!(
                    "[stream] live gadgets {} jit gadgets {} check models {} error models {} check/error types {}/{} frame gadgets {} retained readouts {}",
                    stats.gadgets,
                    stats.jit_gadgets,
                    stats.check_models,
                    stats.error_models,
                    stats.check_model_types,
                    stats.error_model_types,
                    stats.frame_gadgets,
                    stats.retained_readouts,
                );
            }
            eprintln!(
                "[stream] elapsed {:.0}s scheduled {:.0}s gadgets {gadget_total} outstanding {} in-flight batches {} max lateness {:.3}s last {:.3}s",
                t0.elapsed().as_secs_f64(),
                statistics.last_completion.as_secs_f64(),
                statistics.outstanding,
                in_flight.len(),
                statistics.max_lateness.as_secs_f64(),
                statistics.last_lateness.as_secs_f64(),
            );
        }
        let now = t0.elapsed();
        let register_due = statistics.outstanding < MAX_OUTSTANDING_GADGETS
            && upcoming
                .as_ref()
                .is_some_and(|(due, _)| due.saturating_sub(config.registration_lead) <= now);
        if register_due {
            let mut batch = vec![];
            let mut instructions = vec![];
            while let Some((due, _)) = upcoming.as_ref() {
                if due.saturating_sub(config.registration_lead) > now {
                    break;
                }
                let (due, mut instruction) = upcoming.take().unwrap();
                let gadget = instruction.gadget.as_mut().unwrap();
                let (measurement_count, readout_count) = *counts
                    .get(&gadget.gtype)
                    .ok_or_else(|| format!("unknown gadget type {}", gadget.gtype))?;
                if let Some(metadata) = gadget.metadata.as_ref() {
                    assertions.extend(assertion_rows(metadata)?);
                }
                let outcomes = coordinator::Outcomes {
                    gid: gadget.gid,
                    outcomes: Some(samples.read(measurement_count)?),
                    ..Default::default()
                };
                let dependencies: Vec<watch::Receiver<bool>> = gadget
                    .connectors
                    .iter()
                    .map(|connector| connector.gid)
                    .chain(
                        gadget
                            .modifier
                            .iter()
                            .filter_map(|modifier| modifier.remote_conditional_correction.as_ref())
                            .flat_map(|remote| remote.remote_readouts.iter().map(|readout| readout.gid)),
                    )
                    .filter_map(|gid| registering.get(&gid).cloned())
                    .collect();
                let (done, registered) = watch::channel(false);
                registering.insert(gadget.gid, registered.clone());
                batch.push(Pending {
                    registered,
                    completion: if measurement_count == 0 { Duration::ZERO } else { due },
                    outcomes,
                    readout_offset: readout_total,
                    readouts: readout_count,
                });
                readout_total += readout_count;
                statistics.outstanding += 1;
                measurement_total += measurement_count as u64;
                gadget_total += 1;
                instructions.push((instruction, dependencies, done));
                if !exhausted {
                    upcoming = fetch(&mut stream, strict, &mut previous_completion)?;
                    exhausted = upcoming.is_none();
                }
                if instructions.len() >= MAX_REGISTRATION_BATCH || statistics.outstanding >= MAX_OUTSTANDING_GADGETS {
                    break;
                }
            }
            for (instruction, dependencies, done) in instructions {
                let mut client = client.clone();
                let slots = std::sync::Arc::clone(&registration_slots);
                registrations.spawn(async move {
                    for mut dependency in dependencies {
                        dependency.wait_for(|registered| *registered).await?;
                    }
                    let _slot = slots.acquire_owned().await?;
                    client.execute(instruction).await?;
                    done.send_replace(true);
                    Ok(())
                });
            }
            // Measurement-free gadgets are delivered right after registration.
            let (immediate, timed): (Vec<_>, Vec<_>) = batch.into_iter().partition(|pending| pending.completion.is_zero());
            if !immediate.is_empty() {
                spawn_delivery(&mut in_flight, client.clone(), immediate, t0, now);
            }
            registered.extend(timed);
            continue;
        }
        let deliver_due = registered.front().is_some_and(|pending| pending.completion <= now);
        if deliver_due {
            let completion = registered.front().unwrap().completion;
            let mut batch = vec![];
            while registered.front().is_some_and(|pending| pending.completion <= now) {
                batch.push(registered.pop_front().unwrap());
            }
            spawn_delivery(&mut in_flight, client.clone(), batch, t0, completion);
            continue;
        }
        if exhausted && upcoming.is_none() && registered.is_empty() {
            break;
        }
        let next = [
            upcoming
                .as_ref()
                .filter(|_| statistics.outstanding < MAX_OUTSTANDING_GADGETS)
                .map(|(due, _)| due.saturating_sub(config.registration_lead)),
            registered.front().map(|pending| pending.completion),
        ]
        .into_iter()
        .flatten()
        .min()
        .unwrap_or(now + Duration::from_millis(200));
        let wake = next.min(now + Duration::from_millis(200));
        if !in_flight.is_empty() && wake > now + Duration::from_millis(1) {
            tokio::select! {
                result = in_flight.join_next() => {
                    if let Some(result) = result {
                        absorb(result??, &mut statistics, &mut decoded_readouts)?;
                    }
                }
                waited = timer.wait_until(t0 + wake) => waited?,
            }
        } else {
            timer.wait_until(t0 + wake).await?;
        }
    }
    while let Some(result) = in_flight.join_next().await {
        absorb(result??, &mut statistics, &mut decoded_readouts)?;
    }
    while let Some(result) = registrations.join_next().await {
        result??;
    }
    let elapsed = t0.elapsed();
    let bit = |index: u64| {
        decoded_readouts
            .get((index / 64) as usize)
            .is_some_and(|word| word >> (index % 64) & 1 != 0)
    };
    let failed_assertions = assertions
        .iter()
        .filter(|(readouts, value)| readouts.iter().fold(false, |parity, &index| parity ^ bit(index)) != *value)
        .count();
    Ok(Shot {
        measurements: measurement_total,
        gadgets: gadget_total,
        failed_assertions,
        assertions: assertions.len(),
        elapsed,
        statistics,
    })
}

fn spawn_delivery(
    in_flight: &mut JoinSet<Result<Delivered, BoxError>>,
    mut client: JitControllerClient<tonic::transport::Channel>,
    batch: Vec<Pending>,
    t0: Instant,
    completion: Duration,
) {
    in_flight.spawn(async move {
        for pending in &batch {
            pending.registered.clone().wait_for(|registered| *registered).await?;
        }
        let gadgets = batch.len() as u64;
        let readout_spans: Vec<(u64, u64)> = batch
            .iter()
            .map(|pending| (pending.readout_offset, pending.readouts))
            .collect();
        let outcomes = batch.into_iter().map(|pending| pending.outcomes).collect();
        let response = client.batch_decode(BatchOutcomes { outcomes }).await?.into_inner();
        let lateness = t0.elapsed().saturating_sub(completion);
        if response.readouts.len() != readout_spans.len() {
            return Err("batch decode returned the wrong number of results".into());
        }
        let readouts = readout_spans
            .into_iter()
            .zip(response.readouts)
            .filter(|((_, count), _)| *count > 0)
            .map(|((offset, count), readouts)| (offset, count, readouts.readouts))
            .collect();
        Ok(Delivered {
            gadgets,
            completion,
            lateness,
            readouts,
        })
    });
}

/// Decode `common.shots` shots streamed from disk and print the standard summary.
pub async fn run(config: StreamConfig, endpoint: tonic::transport::Endpoint, shutdown: Sender<()>) {
    if config.common.simulator_trace_output.is_some() {
        eprintln!("simulator_trace_output is not supported with samples_filepath and is ignored");
    }
    let mut client = match JitControllerClient::connect(endpoint).await {
        Ok(client) => client.max_decoding_message_size(usize::MAX),
        Err(error) => {
            eprintln!("Failed to initialize client: {error}");
            shutdown.send(()).unwrap();
            return;
        }
    };
    let available = std::fs::metadata(&config.samples_filepath)
        .map(|metadata| metadata.len())
        .unwrap_or(0);
    let max_shots = if config.common.shots == 0 {
        usize::MAX
    } else {
        config.common.shots
    };
    let max_errors = if config.common.errors == 0 {
        usize::MAX
    } else {
        config.common.errors
    };
    let (mut shots, mut logical_errors, mut failed) = (0_usize, 0_usize, 0_usize);
    let mut decoding = Duration::ZERO;
    let mut latency = Duration::ZERO;
    let mut shot_bytes: Option<u64> = None;
    let mut offset = 0;
    if config.common.skip_shots > 0 {
        eprintln!("skip_shots is not supported with samples_filepath");
        shutdown.send(()).unwrap();
        return;
    }
    while shots < max_shots && logical_errors < max_errors {
        if shot_bytes.is_some_and(|bytes| offset + bytes > available) || offset >= available {
            break;
        }
        shots += 1;
        match decode_shot(&config, &mut client, offset).await {
            Ok(shot) => {
                let bytes = shot.measurements.div_ceil(8);
                shot_bytes = Some(bytes);
                decoding += shot.elapsed;
                latency += shot.statistics.last_lateness;
                let statistics = &shot.statistics;
                println!(
                    "[stream] shot {} gadgets {} measurements {} elapsed {:.3}s scheduled {:.3}s batches {} \
                     mean lateness {:.6}s max lateness {:.6}s max readout lateness {:.6}s final lateness {:.6}s \
                     failed assertions {}/{}",
                    shots - 1,
                    shot.gadgets,
                    shot.measurements,
                    shot.elapsed.as_secs_f64(),
                    statistics.last_completion.as_secs_f64(),
                    statistics.batches,
                    statistics.total_lateness.as_secs_f64() / statistics.batches.max(1) as f64,
                    statistics.max_lateness.as_secs_f64(),
                    statistics.max_readout_lateness.as_secs_f64(),
                    statistics.last_lateness.as_secs_f64(),
                    shot.failed_assertions,
                    shot.assertions,
                );
                logical_errors += usize::from(shot.failed_assertions > 0);
                offset += bytes;
            }
            Err(error) => {
                eprintln!("Decode failed for shot {}: {error}", shots - 1);
                failed += 1;
                break;
            }
        }
        if let Err(error) = client
            .reset(coordinator::ResetRequest {
                reset_library: false,
                reset_decoder_service: false,
                custom: String::new(),
            })
            .await
        {
            eprintln!("Failed to reset client: {error}");
            break;
        }
    }
    let retained = shots - failed;
    let rate = logical_errors as f64 / retained.max(1) as f64;
    println!("=== Simulation Complete ===");
    println!("  Shots: {shots}/{}", if max_shots == usize::MAX { shots } else { max_shots });
    println!(
        "  Logical errors: {logical_errors}/{}",
        if max_errors == usize::MAX {
            logical_errors
        } else {
            max_errors
        }
    );
    println!("  Failed shots: {failed}");
    println!(
        "  Error rate: {rate:.6e} ± {:.2e}",
        1.96 * (rate * (1.0 - rate) / retained.max(1) as f64).sqrt()
    );
    println!(
        "  Decoding time: {:.3}s ({:.3e}s per shot)",
        decoding.as_secs_f64(),
        decoding.as_secs_f64() / shots.max(1) as f64
    );
    println!(
        "  Last-batch latency: {:.3}s ({:.3e}s per shot)",
        latency.as_secs_f64(),
        latency.as_secs_f64() / shots.max(1) as f64
    );
    let _ = std::io::Write::flush(&mut std::io::stdout());
    shutdown.send(()).unwrap();
}
