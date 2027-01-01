//! Decode a sampled `.deq.jit` program by streaming both the program and its samples from disk.
//!
//! The in-memory JIT simulator registers every gadget and creates every decode
//! request before the shot starts, which bounds program size by memory. This
//! client instead reads gadgets in program order with
//! [`crate::jit::sampler::JitProgramStream`] and their measurements from a Stim
//! `b8` file (or `.gz`) written by `deq sample --simulator jit`, read ahead by a
//! [`crate::misc::sample_stream::SampleStream`]. Each gadget is registered
//! `registration_lead_seconds` before its completion and delivered at its
//! completion, both relative to the shot start, with its lost measurements from a
//! second `b8` file if there is one; gadgets completing at the same
//! time are registered and delivered in one batch. Memory holds the registration
//! lead window and the decode requests still in flight, not the program.
//!
//! Logical errors are judged by the `ASSERT_EQ` rows stored in gadget metadata:
//! a shot fails when any decoded readout parity differs from its asserted value.

use crate::controller::client::JitClient;
use crate::controller::jit_controller::BatchOutcomes;
use crate::jit::sampler::{JitProgramStream, assertion_rows, lossy_gadget};
use crate::misc::deadline::DeadlineTimer;
use crate::misc::sample_stream::{DEFAULT_READ_AHEAD, SampleStream};
use crate::simulator::common::CommonSimulatorConfig;
use crate::{coordinator, jit, util};
use prost::Message;
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use std::collections::VecDeque;
use std::io::Read;
use std::time::{Duration, Instant};
use tokio::sync::oneshot::Sender;
use tokio::sync::watch;
use tokio::task::JoinSet;

type BoxError = Box<dyn std::error::Error + Send + Sync>;

/// Paths and timing for one streamed simulation.
pub struct StreamConfig {
    pub jit_library_filepath: String,
    pub samples_filepath: String,
    pub loss_filepath: Option<String>,
    pub registration_lead: Duration,
    pub common: CommonSimulatorConfig,
}

/// Which of the samples' measurements were lost.
struct LossStream {
    mask: SampleStream,
    rng: Xoshiro256PlusPlus,
}

impl LossStream {
    fn open(path: &str, seed: u64) -> Result<Self, String> {
        Ok(Self {
            mask: SampleStream::open(std::path::Path::new(path), DEFAULT_READ_AHEAD, None)?,
            rng: Xoshiro256PlusPlus::seed_from_u64(seed),
        })
    }

    /// The mask of the next `outcomes`, whose lost measurements, all 0 in the samples, become random.
    ///
    /// Coordinators replace lost measurements, too, but equally in every shot.
    fn take(&mut self, outcomes: &mut util::BitVector, gid: u64) -> Result<util::BitVector, BoxError> {
        let mask = self
            .mask
            .take(usize::try_from(outcomes.size).map_err(|error| error.to_string())?)?;
        check_mask(outcomes, &mask, gid)?;
        for (outcome, lost) in outcomes.data.iter_mut().zip(&mask.data) {
            if *lost != 0 {
                *outcome ^= lost & self.rng.next_u64().to_le_bytes()[0];
            }
        }
        Ok(mask)
    }
}

/// The loss mask belongs to other samples.
#[derive(Debug)]
struct MaskMismatch(String);

impl std::fmt::Display for MaskMismatch {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "the loss mask does not belong to these samples: {}", self.0)
    }
}

impl std::error::Error for MaskMismatch {}

/// Lost measurements read 0 in the samples.
fn check_mask(outcomes: &util::BitVector, mask: &util::BitVector, gid: u64) -> Result<(), MaskMismatch> {
    if outcomes
        .data
        .iter()
        .zip(&mask.data)
        .any(|(outcome, lost)| outcome & lost != 0)
    {
        return Err(MaskMismatch(format!("a lost measurement of gadget gid={gid} reads 1")));
    }
    Ok(())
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
    /// Gadgets on whose window the decoder gave up.
    uncorrected: u64,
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
    uncorrected: u64,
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
/// Registrations kept for the gadgets that depend on them, four registration
/// batches, before those already completed are forgotten.
const MAX_REGISTERING: usize = 262_144;
/// How often a shot reports its progress.
const REPORT_INTERVAL: Duration = Duration::from_secs(60);

/// Forget the completed registrations once more than `limit` are kept; those
/// still in progress stay for the gadgets that wait on them.
fn forget_registered(registering: &mut hashbrown::HashMap<u64, watch::Receiver<bool>>, limit: usize) {
    if registering.len() > limit {
        registering.retain(|_, done| !*done.borrow());
    }
}

/// Whether a progress report is due, restarting its interval if so.
fn report_due(last_report: &mut Instant) -> bool {
    let due = last_report.elapsed() >= REPORT_INTERVAL;
    if due {
        *last_report = Instant::now();
    }
    due
}

fn completion(gadget: &crate::bin::Gadget) -> Result<Duration, BoxError> {
    let (start, duration) = crate::simulator::program_timing::gadget_timing(gadget)?
        .ok_or("streamed decoding needs PROGRAM timing on every gadget")?;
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
    statistics.uncorrected += delivered.uncorrected;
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
                decoded[word] |= 1 << (global & 63);
            }
        }
    }
    Ok(())
}

/// Decode one shot, registering at most `MAX_OUTSTANDING` gadgets not yet decoded.
async fn decode_shot<const MAX_OUTSTANDING: u64>(
    config: &StreamConfig,
    client: &mut JitClient,
    samples: &mut SampleStream,
    mut losses: Option<&mut LossStream>,
) -> Result<Shot, BoxError> {
    let mut stream = JitProgramStream::new(crate::jit::sampler::open_jit_file(&config.jit_library_filepath)?)?;
    let counts: hashbrown::HashMap<u64, (usize, u64)> = stream
        .gadget_types
        .iter()
        .filter_map(|gadget_type| gadget_type.base.as_ref())
        .map(|base| (base.gtype, (base.measurements.len(), base.readouts.len() as u64)))
        .collect();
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

    loop {
        while let Some(result) = in_flight.try_join_next() {
            absorb(result??, &mut statistics, &mut decoded_readouts)?;
        }
        while let Some(result) = registrations.try_join_next() {
            result??;
        }
        forget_registered(&mut registering, MAX_REGISTERING);
        while in_flight.len() >= MAX_IN_FLIGHT_BATCHES {
            let result = in_flight.join_next().await.unwrap();
            absorb(result??, &mut statistics, &mut decoded_readouts)?;
        }
        if report_due(&mut last_report) {
            if let Ok(stats) = client.get_memory_stats().await {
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
        let is_due = |upcoming: &Option<(Duration, jit::JitInstruction)>| {
            upcoming
                .as_ref()
                .is_some_and(|(due, _)| due.saturating_sub(config.registration_lead) <= now)
        };
        let can_register = statistics.outstanding < MAX_OUTSTANDING;
        if can_register && is_due(&upcoming) {
            let mut batch = vec![];
            let mut instructions = vec![];
            while is_due(&upcoming) {
                let (due, mut instruction) = upcoming.take().unwrap();
                let gadget = instruction.gadget.as_mut().unwrap();
                let (measurement_count, readout_count) = *counts
                    .get(&gadget.gtype)
                    .ok_or_else(|| format!("unknown gadget type {}", gadget.gtype))?;
                if let Some(metadata) = gadget.metadata.as_ref() {
                    assertions.extend(assertion_rows(metadata)?);
                }
                let mut outcomes = samples.take(measurement_count)?;
                let loss_mask = losses
                    .as_mut()
                    .map(|losses| losses.take(&mut outcomes, gadget.gid))
                    .transpose()?;
                let outcomes = coordinator::Outcomes {
                    gid: gadget.gid,
                    outcomes: Some(outcomes),
                    loss_mask,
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
                upcoming = fetch(&mut stream, strict, &mut previous_completion)?;
                if instructions.len() >= MAX_REGISTRATION_BATCH || statistics.outstanding >= MAX_OUTSTANDING {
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
        if upcoming.is_none() && registered.is_empty() {
            break;
        }
        // Nothing was registered or delivered, so `can_register` still holds.
        let next = [
            upcoming
                .as_ref()
                .filter(|_| can_register)
                .map(|(due, _)| due.saturating_sub(config.registration_lead)),
            registered.front().map(|pending| pending.completion),
        ]
        .into_iter()
        .flatten()
        .min()
        .unwrap_or(now + Duration::from_millis(200));
        let wake = next.min(now + Duration::from_millis(200));
        let deadline = t0.checked_add(wake).ok_or("wake time overflows")?;
        if wake.saturating_sub(now) <= Duration::from_millis(1) {
            timer.wait_until(deadline).await?;
        } else {
            tokio::select! {
                Some(result) = in_flight.join_next() => absorb(result??, &mut statistics, &mut decoded_readouts)?,
                waited = timer.wait_until(deadline) => waited?,
            }
        }
    }
    while let Some(result) = in_flight.join_next().await {
        absorb(result??, &mut statistics, &mut decoded_readouts)?;
    }
    while let Some(result) = registrations.join_next().await {
        result??;
    }
    let elapsed = t0.elapsed();
    samples.end_shot();
    if let Some(losses) = losses {
        losses.mask.end_shot();
    }
    let bit = |index: u64| {
        decoded_readouts
            .get((index / 64) as usize)
            .is_some_and(|word| word >> (index & 63) & 1 != 0)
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
    mut client: JitClient,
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
        let response = client.batch_decode(BatchOutcomes { outcomes }).await?;
        let lateness = t0.elapsed().saturating_sub(completion);
        if response.readouts.len() != readout_spans.len() {
            return Err("batch decode returned the wrong number of results".into());
        }
        let uncorrected = response.readouts.iter().map(|readouts| u64::from(readouts.uncorrected)).sum();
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
            uncorrected,
            readouts,
        })
    });
}

/// Shots decoded so far, against the run's limits.
#[derive(Default)]
struct Tally {
    max_shots: usize,
    max_errors: usize,
    shots: usize,
    logical_errors: usize,
    failed: usize,
    /// Shots with gadgets on whose window the decoder gave up.
    uncorrected: usize,
    decoding: Duration,
    latency: Duration,
}

impl Tally {
    /// No shots yet, with `common`'s limits; 0 is unlimited.
    fn new(common: &CommonSimulatorConfig) -> Self {
        let limit = |value: usize| if value == 0 { usize::MAX } else { value };
        Self {
            max_shots: limit(common.shots),
            max_errors: limit(common.errors),
            ..Self::default()
        }
    }

    fn wants_more(&self) -> bool {
        self.shots < self.max_shots && self.logical_errors < self.max_errors
    }

    /// The standard simulation summary.
    fn summary(&self) -> String {
        let shots = self.shots;
        let retained = shots - self.failed;
        let rate = self.logical_errors as f64 / retained.max(1) as f64;
        let limit = |value: usize, max: usize| if max == usize::MAX { value } else { max };
        let uncorrected = match self.uncorrected {
            0 => String::new(),
            shots => format!("\n  Uncorrected shots: {shots} (the decoder gave up on a part of them)"),
        };
        format!(
            "=== Simulation Complete ===\n  Shots: {shots}/{}\n  Logical errors: {}/{}\n  Failed shots: {}{uncorrected}\n  \
             Error rate: {rate:.6e} ± {:.2e}\n  Decoding time: {:.3}s ({:.3e}s per shot)\n  \
             Last-batch latency: {:.3}s ({:.3e}s per shot)",
            limit(shots, self.max_shots),
            self.logical_errors,
            limit(self.logical_errors, self.max_errors),
            self.failed,
            1.96 * (rate * (1.0 - rate) / retained.max(1) as f64).sqrt(),
            self.decoding.as_secs_f64(),
            self.decoding.as_secs_f64() / shots.max(1) as f64,
            self.latency.as_secs_f64(),
            self.latency.as_secs_f64() / shots.max(1) as f64,
        )
    }
}

/// Decode `common.shots` shots streamed from disk and print the standard summary.
pub async fn run(config: StreamConfig, controller: crate::controller::ControllerClient, shutdown: Sender<()>) {
    match replay(&config, controller).await {
        Ok(tally) => {
            println!("{}", tally.summary());
            let _ = std::io::Write::flush(&mut std::io::stdout());
        }
        Err(error) => eprintln!("{error}"),
    }
    shutdown.send(()).unwrap();
}

/// Decode the configured shots, printing each; fails if the run cannot start.
async fn replay(config: &StreamConfig, controller: crate::controller::ControllerClient) -> Result<Tally, String> {
    if config.common.simulator_trace_output.is_some() {
        eprintln!("simulator_trace_output is not supported with samples_filepath and is ignored");
    }
    let mut client = controller
        .jit_controller()
        .await
        .map_err(|error| format!("Failed to initialize client: {error}"))?;
    if config.loss_filepath.is_none()
        && let Some(name) = lossy_gadget(&config.jit_library_filepath).map_err(|error| error.to_string())?
    {
        return Err(format!(
            "gadget {name} can lose qubits, and a lost measurement reads 0 in the samples: add the loss mask that \
             deq sample --loss-b8 wrote (--loss-b8 of deq simulate timing, loss_filepath of the simulator)"
        ));
    }
    let mut samples = SampleStream::open(std::path::Path::new(&config.samples_filepath), DEFAULT_READ_AHEAD, None)
        .map_err(|error| format!("Failed to open the samples: {error}"))?;
    let seed = config.common.seed.unwrap_or_default();
    let mut losses = (config
        .loss_filepath
        .as_deref()
        .map(|path| LossStream::open(path, seed))
        .transpose())
    .map_err(|error| format!("Failed to open the loss mask: {error}"))?;
    if config.common.skip_shots > 0 {
        return Err("skip_shots is not supported with samples_filepath".into());
    }
    let mut tally = Tally::new(&config.common);
    while tally.wants_more() {
        let finished = match samples.finished() {
            Ok(finished) => finished,
            Err(error) => {
                eprintln!("Failed to read the samples: {error}");
                break;
            }
        };
        if let Some(losses) = &mut losses
            && losses.mask.finished()? != finished
        {
            let (shorter, longer) = if finished { ("samples", "mask") } else { ("mask", "samples") };
            return Err(MaskMismatch(format!("the {shorter} ended before the {longer}")).to_string());
        }
        if finished {
            break;
        }
        tally.shots += 1;
        match decode_shot::<MAX_OUTSTANDING_GADGETS>(config, &mut client, &mut samples, losses.as_mut()).await {
            Ok(shot) => {
                tally.decoding += shot.elapsed;
                tally.latency += shot.statistics.last_lateness;
                let statistics = &shot.statistics;
                println!(
                    "[stream] shot {} gadgets {} measurements {} elapsed {:.3}s scheduled {:.3}s batches {} \
                     mean lateness {:.6}s max lateness {:.6}s max readout lateness {:.6}s final lateness {:.6}s \
                     failed assertions {}/{} uncorrected gadgets {}",
                    tally.shots - 1,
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
                    statistics.uncorrected,
                );
                tally.uncorrected += usize::from(statistics.uncorrected > 0);
                tally.logical_errors += usize::from(shot.failed_assertions > 0);
            }
            Err(error) if error.is::<MaskMismatch>() => return Err(error.to_string()),
            Err(error) => {
                eprintln!("Decode failed for shot {}: {error}", tally.shots - 1);
                tally.failed += 1;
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
    Ok(tally)
}

#[cfg(all(test, feature = "relay-bp"))]
#[path = "../../../tests/unit/jit_stream_replay_test.rs"]
mod tests;
