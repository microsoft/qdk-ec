//! Common simulation functionality shared between static and JIT static simulators.

#[cfg(feature = "simulator")]
use crate::SIGNAL_CHECKER;
#[cfg(feature = "simulator")]
use crate::misc::bit_vector::{self, bit_vector_to_string};
#[cfg(feature = "simulator")]
use crate::misc::fastrace::{Event, Span, SpanContext};
use crate::simulator::DeterministicRng;
#[cfg(feature = "simulator")]
use crate::simulator::{SimulatorShot, SimulatorTrace};
use crate::util::BitVector;
#[cfg(all(feature = "cli", feature = "simulator"))]
use indicatif::{MultiProgress, ProgressBar, ProgressDrawTarget, ProgressStyle};
#[cfg(feature = "simulator")]
use prost::Message;
use serde::{Deserialize, Serialize};
#[cfg(all(feature = "cli", feature = "simulator"))]
use std::io::IsTerminal;
#[cfg(feature = "simulator")]
use std::time::Instant;
#[cfg(feature = "cli")]
use structdoc::StructDoc;
#[cfg(feature = "simulator")]
use tokio::sync::oneshot::Sender;

/// Common configuration fields shared by all static-style simulators.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "cli", derive(StructDoc))]
#[serde(deny_unknown_fields)]
pub struct CommonSimulatorConfig {
    /// the optional seed for the random number generator
    pub seed: Option<u64>,
    /// skipping the first N shots (without actually decoding them)
    #[serde(default)]
    pub skip_shots: usize,
    /// the number of the first shot, counting skipped ones, by which coordinators choose the random bits of lost
    /// measurements; runs that share a seed for these, such as the batches of a simulation, need disjoint ranges
    #[serde(default)]
    pub first_shot: u64,
    /// the number of shots to simulate, by default 4000; setting it to 0 means
    /// infinite shots until reaching the error limit
    #[serde(default = "default_shots")]
    pub shots: usize,
    /// the number of logical errors before terminating, by default 4000; setting it to 0 means
    /// infinite errors until reaching the shot limit
    #[serde(default = "default_shots")]
    pub errors: usize,
    /// iterate single errors, helpful for testing if a decoder works properly
    #[serde(default)]
    pub iterate_single_error: bool,
    #[serde(default)]
    pub print_all: bool,
    #[serde(default)]
    pub print_on_error: bool,
    /// when true, (1) sampling is synchronous with decoding so that decoder
    /// timing measurements are not distorted by concurrent sampling work,
    /// and (2) physical-measurement delivery deadlines are respected, falling
    /// back to handwritten Stim ``#!delay`` directives for untimed programs.
    /// Deadlines are absolute offsets from each shot's start_decoding event.
    /// When false, hardware measurement delays are ignored and
    /// the sampler runs ahead in the background for throughput. JIT window
    /// simulations pause submission while decoder requests or input-ready graph
    /// preparation fill the worker budget. Input-dependent windows never pause submission.
    #[serde(default)]
    pub strict_timing: bool,
    /// optional path to a Rhai script that defines
    /// `fn is_logical_error(shot, readouts, measurements)`;
    /// when set, the script is the sole arbiter of logical errors instead of
    /// the built-in readout comparison
    #[serde(default)]
    pub logical_assert_filepath: Option<String>,
    /// Optional protobuf path for per-gadget readouts and decoding statistics,
    /// optional scores, and per-shot logical-error labels. No selection is applied.
    #[serde(default)]
    pub simulator_trace_output: Option<String>,
    /// Maximum number of resample attempts when preselect checks fail.
    /// Only used when the Stim circuit contains `SELECT { ... REQUIRE ... }`
    /// blocks (QDK v1.30+).
    #[serde(default = "default_preselect_max_attempts")]
    pub preselect_max_attempts: u64,
}

pub fn default_preselect_max_attempts() -> u64 {
    1_000_000
}

pub fn default_shots() -> usize {
    4000
}

/// Trait for decoder clients that can be used with the common simulation loop.
#[allow(async_fn_in_trait)]
pub trait DecoderClient: Send {
    /// Initialize the client connection and any setup required before simulation.
    async fn initialize(&mut self) -> Result<(), Box<dyn std::error::Error + Send + Sync>>;

    /// Decode a sample and return each gadget's readouts and statistics in program order.
    async fn decode(
        &mut self,
        sample: &ErrorSet,
    ) -> Result<Vec<crate::coordinator::Readouts>, Box<dyn std::error::Error + Send + Sync>>;

    /// Decode using the simulation loop's shared shot/trace clock origin.
    async fn decode_at(
        &mut self,
        sample: &ErrorSet,
        _origin: std::time::Instant,
    ) -> Result<Vec<crate::coordinator::Readouts>, Box<dyn std::error::Error + Send + Sync>> {
        self.decode(sample).await
    }

    /// Reset the decoder state for the next shot.
    async fn reset(&mut self) -> Result<(), Box<dyn std::error::Error + Send + Sync>>;

    /// Get the name of the simulator for logging purposes.
    fn simulator_name(&self) -> &'static str;

    /// Return the latency of the last decode batch (time from sending the final
    /// measurement batch to receiving readouts). For batch mode this equals the
    /// total decode time; for streaming mode it measures only the final blocking
    /// call. Returns 0.0 if not applicable.
    fn last_decode_latency_secs(&self) -> f64 {
        0.0
    }
}

/// A delay schedule entry: send measurements [0..count) at the given delay.
#[derive(Debug, Clone)]
pub struct DelayBatch {
    /// Cumulative measurement count up to and including this batch.
    pub cumulative_count: usize,
    /// Exact time in nanoseconds at which this batch becomes available.
    pub delay_ns: u64,
}

impl DelayBatch {
    /// Sleep from the time `previous` became available (or the shot start)
    /// until this batch does.
    pub async fn wait_after(&self, previous: Option<&Self>) {
        let delay =
            std::time::Duration::from_nanos(self.delay_ns.saturating_sub(previous.map_or(0, |batch| batch.delay_ns)));
        if !delay.is_zero() {
            tokio::time::sleep(delay).await;
        }
    }
}

/// Run the common simulation loop with the given decoder client.
///
/// # Errors
/// Returns client initialization/reset failures after shutdown and trace flushing.
#[cfg(feature = "simulator")]
pub async fn run_simulation_loop<C: DecoderClient>(
    config: &CommonSimulatorConfig,
    sampler: &dyn Sampler,
    rng: &mut DeterministicRng,
    client: &mut C,
    shutdown: Sender<()>,
    rhai_engine: &crate::simulator::rhai_assert::RhaiAssertEngine,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    // Initialize the client
    if let Err(e) = client.initialize().await {
        eprintln!("Failed to initialize client: {e}");
        shutdown.send(()).unwrap();
        return Err(e);
    }

    let mut max_shots = if config.shots == 0 { usize::MAX } else { config.shots };
    let mut max_errors = if config.errors == 0 { usize::MAX } else { config.errors };
    if config.iterate_single_error {
        max_shots = sampler.count_single_error();
        max_errors = max_shots;
    }

    // Progress bar setup (only with indicatif feature)
    #[cfg(feature = "cli")]
    let (multi, shot_bar, error_bar, stats_bar) = {
        let is_tty = std::io::stdout().is_terminal() && std::io::stderr().is_terminal();
        let multi = if is_tty {
            MultiProgress::new()
        } else {
            MultiProgress::with_draw_target(ProgressDrawTarget::hidden())
        };
        let shot_bar = ProgressBar::new(max_shots as u64);
        shot_bar.set_style(ProgressStyle::with_template(" shots: [{eta_precise}] {wide_bar} {pos}/{len}").unwrap());
        multi.add(shot_bar.clone());
        let error_bar = ProgressBar::new(max_errors as u64);
        error_bar.set_style(ProgressStyle::with_template("errors: [{eta_precise}] {wide_bar} {pos}/{len}").unwrap());
        multi.add(error_bar.clone());
        let stats_bar = ProgressBar::new(1_u64);
        stats_bar.set_style(ProgressStyle::with_template("elapsed: [{elapsed_precise}] {msg}").unwrap());
        multi.add(stats_bar.clone());
        (multi, shot_bar, error_bar, stats_bar)
    };

    for _ in 0..config.skip_shots {
        #[cfg(feature = "cli")]
        shot_bar.inc(1);
        rng.jump();
    }

    let mut decode_elapsed = 0.0;
    let mut latency_elapsed = 0.0;
    let mut actual_shots = 0;
    let mut logical_errors = 0;
    let mut failed_shots = 0;
    let mut uncorrected_shots = 0;
    let mut interrupted = false;
    let mut reset_error = None;
    let simulator_name = client.simulator_name();
    let mut trace_output = config.simulator_trace_output.as_ref().map(|path| {
        crate::misc::fastrace::LimitedWriter::new(
            std::io::BufWriter::new(
                std::fs::File::create(path).unwrap_or_else(|error| panic!("failed to create {path}: {error}")),
            ),
            crate::misc::fastrace::file_size_limit(),
        )
    });

    for shot in config.skip_shots..max_shots {
        // Check for Ctrl+C signal
        if SIGNAL_CHECKER.check().is_err() {
            println!("\nInterrupted by user (Ctrl+C)");
            interrupted = true;
            break;
        }

        #[cfg(feature = "cli")]
        let mut direct = crate::misc::fastrace::LatencySpan::new(simulator_name);
        #[cfg(feature = "cli")]
        let span = if direct.is_some() {
            Span::noop()
        } else {
            Span::root(simulator_name, SpanContext::random())
        };
        #[cfg(not(feature = "cli"))]
        let span = Span::root(simulator_name, SpanContext::random());
        span.add_property(|| ("shot", format!("{shot}")));
        #[cfg(feature = "cli")]
        if let Some(record) = direct.as_mut() {
            record.property("shot", shot.to_string());
        }
        actual_shots += 1;
        #[cfg(feature = "cli")]
        shot_bar.inc(1);

        // Sample errors
        let mut sample = if config.iterate_single_error {
            sampler.sample_single_error(shot)
        } else {
            sampler.sample(rng)
        };
        sample.shot = Some(config.first_shot + shot as u64);
        if !crate::misc::fastrace::latency_only() {
            span.add_property(|| ("sample", format!("{sample:?}")));
        }
        rng.jump();

        // Decode
        let decode_start = Instant::now();
        span.add_event(Event::new("start_decoding"));
        #[cfg(feature = "cli")]
        if let Some(record) = direct.as_mut() {
            record.event_at("start_decoding", decode_start);
        }
        let (gadget_readouts, decoded) = match client.decode_at(&sample, decode_start).await {
            Ok(gadget_readouts) => {
                let decoded = crate::coordinator::Readouts::gather(&gadget_readouts).map_err(Into::into);
                (gadget_readouts, decoded)
            }
            Err(error) => {
                eprintln!("Decode failed for shot {shot}: {error}");
                (vec![], Err(error))
            }
        };
        decode_elapsed += decode_start.elapsed().as_secs_f64();
        let shot_latency = client.last_decode_latency_secs();
        latency_elapsed += shot_latency;
        span.add_property(|| ("last_decode_latency_secs", format!("{shot_latency}")));

        // Process results
        span.add_event(Event::new("process_result"));
        #[cfg(feature = "cli")]
        if let Some(record) = direct.as_mut() {
            record.event_at("process_result", Instant::now());
        }
        let is_decode_failure = decoded.is_err();
        failed_shots += usize::from(is_decode_failure);
        uncorrected_shots += usize::from(decoded.as_ref().is_ok_and(|decoded| decoded.uncorrected));
        let is_logical_error = decoded
            .as_ref()
            .is_ok_and(|decoded| rhai_engine.is_logical_error(shot, decoded.readouts.as_ref(), &sample.measurements));
        if is_logical_error {
            logical_errors += 1;
            #[cfg(feature = "cli")]
            error_bar.inc(1);
        }
        if !crate::misc::fastrace::latency_only() {
            span.add_property(|| ("readouts", format!("{decoded:?}")));
        }
        span.add_property(|| ("error", (if is_logical_error { "1" } else { "0" }).to_string()));
        #[cfg(feature = "cli")]
        if let Some(record) = direct.as_mut() {
            record.property("error", usize::from(is_logical_error).to_string());
        }

        if config.print_all || (config.print_on_error && (is_logical_error || is_decode_failure)) {
            let logical_str = if is_decode_failure {
                "(failed)"
            } else if is_logical_error {
                "(error)"
            } else {
                ""
            };
            let readouts_str = decoded
                .as_ref()
                .ok()
                .and_then(|result| result.readouts.as_ref())
                .map_or_else(|| "None".to_string(), bit_vector_to_string);
            let physical_str = sample
                .errors
                .iter()
                .map(|(mi, ei)| format!("({mi},{ei})'{}'", sampler.error_tag(*mi, *ei)))
                .collect::<Vec<_>>()
                .join(",");
            let message = format!(
                "\n[{}]{}: readouts:{}, physical_errors:{}",
                shot, logical_str, readouts_str, physical_str
            );
            #[cfg(feature = "cli")]
            let _ = multi.println(message);
            #[cfg(not(feature = "cli"))]
            println!("{}", message);
        }

        if let Some(output) = trace_output.as_mut() {
            let decoded = decoded.ok();
            if let Some(decoded) = &decoded {
                assert!(
                    decoded.probabilities.is_empty()
                        || decoded.probabilities.len() == usize::try_from(decoded.readouts.as_ref().unwrap().size).unwrap(),
                    "forced-gap probability count must match the logical readout count"
                );
            }
            let record = SimulatorShot {
                shot: shot as u64,
                decode_result: decoded,
                logical_error: is_logical_error,
                gadget_readouts,
            };
            write_simulator_shot(output, record).expect("failed to write simulator trace");
        }

        // Reset for next shot
        span.add_event(Event::new("reset"));
        if let Err(e) = client.reset().await {
            eprintln!("Failed to reset client: {e}");
            reset_error = Some(e);
            break;
        }

        // Update progress bar
        #[cfg(feature = "cli")]
        {
            error_bar.tick();
            let retained_shots = actual_shots - failed_shots;
            let error_rate = logical_errors as f64 / retained_shots.max(1) as f64;
            let confidence_interval_95_percent =
                1.96 * (error_rate * (1. - error_rate) / retained_shots.max(1) as f64).sqrt() / error_rate;
            stats_bar.set_message(format!(
                "decoding time: {:.3e}s ({:.3e}s per shots), failed shots: {}, logical error rate: {:.3e} ± {:.1e}",
                decode_elapsed,
                decode_elapsed / (actual_shots as f64),
                failed_shots,
                error_rate,
                confidence_interval_95_percent
            ));
        }

        if logical_errors >= max_errors {
            #[cfg(feature = "cli")]
            {
                shot_bar.force_draw();
                error_bar.force_draw();
                stats_bar.force_draw();
            }
            break;
        }
    }

    if let Some(output) = trace_output.as_mut() {
        std::io::Write::flush(output).expect("failed to flush simulator trace");
    }

    // Print summary
    let status = if reset_error.is_some() {
        "Failed"
    } else if interrupted {
        "Interrupted"
    } else {
        "Complete"
    };
    let retained_shots = actual_shots - failed_shots;
    let error_rate: f64 = if retained_shots > 0 {
        (logical_errors as f64) / (retained_shots as f64)
    } else {
        0.0
    };
    let confidence_interval = if retained_shots > 0 {
        1.96 * (error_rate * (1. - error_rate) / (retained_shots as f64)).sqrt()
    } else {
        0.0
    };
    println!("=== Simulation {status} ===");
    if max_shots == usize::MAX {
        println!("  Shots: {}", actual_shots);
    } else {
        println!("  Shots: {}/{}", actual_shots, max_shots);
    }
    if max_errors == usize::MAX {
        println!("  Logical errors: {}", logical_errors);
    } else {
        println!("  Logical errors: {}/{}", logical_errors, max_errors);
    }
    println!("  Failed shots: {failed_shots}");
    if uncorrected_shots > 0 {
        println!("  Uncorrected shots: {uncorrected_shots} (the decoder gave up on a part of them)");
    }
    let retries = sampler.filtered_count();
    if retries > 0 {
        let total = retries + actual_shots as u64;
        let pct = 100.0 * retries as f64 / total.max(1) as f64;
        println!("  Retries: {retries} ({pct:.2}%)");
    }
    if retained_shots > 0 {
        println!("  Error rate: {:.6e} ± {:.2e}", error_rate, confidence_interval);
    } else {
        println!("  Error rate: unavailable (no successful shots)");
    }
    println!(
        "  Decoding time: {:.3}s ({:.3e}s per shot)",
        decode_elapsed,
        if actual_shots > 0 {
            decode_elapsed / (actual_shots as f64)
        } else {
            0.0
        }
    );
    if latency_elapsed > 0.0 {
        println!(
            "  Last-batch latency: {:.3}s ({:.3e}s per shot)",
            latency_elapsed,
            if actual_shots > 0 {
                latency_elapsed / (actual_shots as f64)
            } else {
                0.0
            }
        );
    }

    // Don't drop the progress bar so that the final printings are preserved
    #[cfg(feature = "cli")]
    {
        std::mem::forget(multi);
        std::mem::forget(shot_bar);
        std::mem::forget(error_bar);
        std::mem::forget(stats_bar);
    }

    let _ = std::io::Write::flush(&mut std::io::stdout());

    shutdown.send(()).unwrap();
    reset_error.map_or(Ok(()), Err)
}

#[cfg(feature = "simulator")]
fn write_simulator_shot(output: &mut impl std::io::Write, shot: SimulatorShot) -> std::io::Result<()> {
    output.write_all(&SimulatorTrace { shots: vec![shot] }.encode_to_vec())
}

#[derive(Clone, Debug)]
pub struct ErrorSet {
    /// (index of the marginal, index of the error in the marginal)
    pub errors: Vec<(usize, usize)>,
    pub measurements: BitVector,
    /// Optional per-measurement loss mask, one bit per measurement in
    /// `measurements`. A set bit means the corresponding measurement came from
    /// a lost qubit. `None` when the
    /// sampler cannot distinguish loss from a regular outcome (which is the
    /// case for every loss-unaware sampler today).
    pub loss_mask: Option<BitVector>,
    /// Number of the shot, see [`CommonSimulatorConfig::first_shot`]; set by the simulation loop.
    pub shot: Option<u64>,
}

/// Trait for measurement samplers used by the simulation loop.
pub trait Sampler: Send + Sync {
    /// Sample a set of errors.
    fn sample(&self, rng: &mut DeterministicRng) -> ErrorSet;

    /// Return the error set for a specific single error by index.
    fn sample_single_error(&self, index: usize) -> ErrorSet;

    /// Total number of individual errors across all marginals.
    fn count_single_error(&self) -> usize;

    /// Check if actual readouts match expected, respecting the readout mask.
    fn readouts_match(&self, actual: &BitVector, expected: &BitVector) -> bool;

    /// Get the tag string for a specific error in a specific marginal.
    fn error_tag(&self, marginal_index: usize, error_index: usize) -> &str;

    /// Number of samples that were filtered out (e.g. due to preselect
    /// failures).  Returns 0 by default.
    fn filtered_count(&self) -> u64 {
        0
    }
}

/// Circuit sampler that draws the static and jit-static simulators' shots
/// from their Stim-format `filepath`, selected by its `type`:
/// `{"type": "qdk", ...}` with [`QdkSamplerConfig`] options, or
/// `{"type": "stim"}`.
#[cfg(feature = "simulator")]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum CircuitSampler {
    /// QDK's loss-aware stabilizer simulator, run by the builtin
    /// ``@qdk_sampler`` Python adapter. The default; requires the `python`
    /// feature and the ``qdk`` Python package.
    Qdk(QdkSamplerConfig),
    /// Stim's compiled measurement sampler; requires the `stim` feature.
    Stim {},
}

#[cfg(feature = "simulator")]
impl Default for CircuitSampler {
    fn default() -> Self {
        Self::Qdk(QdkSamplerConfig::default())
    }
}

/// Options of the QDK circuit sampler, forwarded to the builtin
/// ``@qdk_sampler`` Python adapter.
#[cfg(feature = "simulator")]
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QdkSamplerConfig {
    /// shots drawn per QDK call, by default 256
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch_size: Option<std::num::NonZeroUsize>,
    /// QDK gate-to-loss-policy overrides; unlisted gates keep QDK's defaults
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loss_config: Option<serde_json::Value>,
    /// QDK simulation type, passed to QDK as `type`: ``"clifford"``
    /// (default; stabilizer branching for sparse non-Clifford gates) or
    /// ``"cpu"`` (full state)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub simulation_type: Option<String>,
}

#[cfg(feature = "simulator")]
impl QdkSamplerConfig {
    /// The `config` of the ``@qdk_sampler`` adapter, which names the
    /// simulation type `type`.
    #[must_use]
    pub fn adapter_config(&self) -> serde_json::Value {
        let mut config = serde_json::Map::new();
        if let Some(batch_size) = self.batch_size {
            config.insert("batch_size".into(), batch_size.get().into());
        }
        if let Some(loss_config) = &self.loss_config {
            config.insert("loss_config".into(), loss_config.clone());
        }
        if let Some(simulation_type) = &self.simulation_type {
            config.insert("type".into(), simulation_type.as_str().into());
        }
        serde_json::Value::Object(config)
    }
}

/// Check that a simulator only selects a circuit sampler when it samples its
/// `filepath`.
///
/// # Errors
/// Returns the reason the selection is inconsistent.
#[cfg(feature = "simulator")]
pub fn validate_circuit_sampler_selection(
    circuit_sampler: Option<&CircuitSampler>,
    samples_circuit: bool,
) -> Result<(), &'static str> {
    if circuit_sampler.is_some() && !samples_circuit {
        return Err("circuit_sampler applies only to sampling filepath");
    }
    Ok(())
}

/// Sample Stim-format circuit text, resampling each shot until every
/// `SELECT { ... REQUIRE ... }` check passes.
///
/// Both samplers receive the text without its preselect directives. The QDK
/// sampler also omits embedded Rhai scripts, and its measurement count comes
/// from scanning the text rather than from Stim. Returns the sampler and the
/// number of measurements per shot.
///
/// # Errors
/// Returns an error if this build lacks the selected sampler or the sampler
/// fails to start.
#[cfg(feature = "simulator")]
#[cfg_attr(
    not(all(feature = "python", feature = "stim")),
    allow(unused_variables, reason = "a build lacking a sampler ignores its options")
)]
pub fn sample_circuit_text(
    circuit_text: &std::sync::Arc<String>,
    circuit_sampler: &CircuitSampler,
    seed: u64,
    skip_shots: usize,
    strict_timing: bool,
    preselect_max_attempts: u64,
) -> Result<(Box<dyn Sampler>, usize), String> {
    let (stim_only_text, preselect_schedule) =
        crate::simulator::preselect_directives::split_preselect_directives(circuit_text);
    let sampler_text = match stim_only_text {
        std::borrow::Cow::Borrowed(_) => std::sync::Arc::clone(circuit_text),
        std::borrow::Cow::Owned(text) => std::sync::Arc::new(text),
    };
    let (sampler, measurement_count) = match circuit_sampler {
        #[cfg(feature = "python")]
        CircuitSampler::Qdk(config) => qdk_circuit_sampler(&sampler_text, config, seed, skip_shots),
        #[cfg(not(feature = "python"))]
        CircuitSampler::Qdk(_) => Err(QDK_UNAVAILABLE.to_owned()),
        #[cfg(feature = "stim")]
        CircuitSampler::Stim {} => Ok(stim_circuit_sampler(sampler_text, seed, skip_shots, strict_timing)),
        #[cfg(not(feature = "stim"))]
        CircuitSampler::Stim {} => Err(STIM_UNAVAILABLE.to_owned()),
    }?;
    let sampler: Box<dyn Sampler> = if preselect_schedule.is_empty() {
        sampler
    } else {
        Box::new(ResamplePreselectSampler::new(
            sampler,
            preselect_schedule,
            preselect_max_attempts,
        ))
    };
    Ok((sampler, measurement_count))
}

#[cfg(all(feature = "simulator", feature = "python"))]
fn qdk_circuit_sampler(
    sampler_text: &str,
    config: &QdkSamplerConfig,
    seed: u64,
    skip_shots: usize,
) -> Result<(Box<dyn Sampler>, usize), String> {
    use crate::simulator::python_sampler::{PythonSampler, PythonSamplerConfig};
    let measurement_count = crate::simulator::stim_delays::count_measurements(sampler_text);
    let python_config = PythonSamplerConfig {
        sampler: "@qdk_sampler".into(),
        name: "Sampler".into(),
        py_config: Some(config.adapter_config()),
    };
    let sampler_text = crate::simulator::rhai_assert::strip_rhai_scripts(sampler_text);
    let sampler =
        PythonSampler::try_new(&sampler_text, &python_config, seed, skip_shots, measurement_count).map_err(|error| {
            if pyo3::Python::attach(|py| error.is_instance_of::<pyo3::exceptions::PyImportError>(py)) {
                format!("the QDK circuit sampler needs the `qdk` Python package: {error}")
            } else {
                format!("failed to start the QDK circuit sampler: {error}")
            }
        })?;
    Ok((Box::new(sampler), measurement_count))
}

#[cfg(all(feature = "simulator", not(feature = "python")))]
const QDK_UNAVAILABLE: &str = "the QDK circuit sampler requires the `python` feature, which this build lacks; \
     rebuild with `--features python` or select the \"stim\" circuit sampler";

#[cfg(feature = "stim")]
fn stim_circuit_sampler(
    sampler_text: std::sync::Arc<String>,
    seed: u64,
    skip_shots: usize,
    strict_timing: bool,
) -> (Box<dyn Sampler>, usize) {
    let sampler = StimSampler::from_text(sampler_text, seed, skip_shots, strict_timing);
    let measurement_count = sampler.measurement_count;
    (Box::new(sampler), measurement_count)
}

#[cfg(all(feature = "simulator", not(feature = "stim")))]
const STIM_UNAVAILABLE: &str = "Stim sampling requires Stim, which this deq_runtime build lacks; \
     rebuild with `--features stim` or select the \"qdk\" sampler";

/// Load a Stim-format circuit file and sample it with `circuit_sampler`,
/// returning the sampler, the `#!delay` schedule, and any embedded Rhai script.
///
/// # Panics
/// Panics if the file cannot be read, this build lacks the selected sampler,
/// the sampler fails to start, or the delay schedule is invalid.
#[cfg(feature = "simulator")]
#[must_use]
pub fn load_circuit(
    filepath: &str,
    circuit_sampler: &CircuitSampler,
    seed: u64,
    common: &CommonSimulatorConfig,
) -> (Box<dyn Sampler>, Vec<DelayBatch>, Option<String>) {
    let circuit_text = std::sync::Arc::new(
        std::fs::read_to_string(filepath).unwrap_or_else(|e| panic!("Failed to read Stim circuit file '{filepath}': {e}")),
    );
    let embedded_rhai_script = crate::simulator::rhai_assert::extract_rhai_script(&circuit_text);
    let (sampler, measurement_count) = sample_circuit_text(
        &circuit_text,
        circuit_sampler,
        seed,
        common.skip_shots,
        common.strict_timing,
        common.preselect_max_attempts,
    )
    .unwrap_or_else(|error| panic!("{error}"));
    let delay_schedule = crate::simulator::stim_delays::extract_delay_schedule(&circuit_text, measurement_count);
    (sampler, delay_schedule, embedded_rhai_script)
}

/// Backend selector for the standalone Python sampler.
///
/// Every variant accepts a Stim-format circuit string; backends differ in how
/// they drive sampling and how they handle preselect directives. Constructed
/// via [`SamplerType::from_name`] and turned into a [`Sampler`] by
/// [`SamplerType::create`].
#[cfg(feature = "simulator")]
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum SamplerType {
    /// QDK's loss-aware stabilizer simulator through the builtin
    /// ``@qdk_sampler`` Python adapter (the default). Requires the `python`
    /// feature and the ``qdk`` Python package. Like `Stim`, it is wrapped with
    /// [`ResamplePreselectSampler`] when the circuit has preselect blocks.
    Qdk,
    /// Stim's compiled measurement sampler. When the circuit contains
    /// `SELECT { ... REQUIRE ... }` blocks, the result is automatically
    /// wrapped with [`ResamplePreselectSampler`], which resamples each shot
    /// from the beginning until every REQUIRE check passes. Requires the
    /// `stim` feature.
    Stim,
    /// Tableau-based sampler with retry-from-checkpoint semantics. Drives
    /// `stim::TableauSimulator` directly and handles preselect natively.
    /// More efficient than the `Stim` backend when many shots would be
    /// rejected. Requires the `stim` feature.
    Preselect,
}

#[cfg(feature = "simulator")]
impl SamplerType {
    /// Look up a backend by its lowercase name.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "qdk" => Some(Self::Qdk),
            "stim" => Some(Self::Stim),
            "preselect" => Some(Self::Preselect),
            _ => None,
        }
    }

    /// List of recognized backend names, for error messages.
    pub fn variant_names() -> &'static [&'static str] {
        &["qdk", "stim", "preselect"]
    }

    /// Build a sampler backend from this variant and a JSON config.
    ///
    /// Each variant deserializes its **own** config: ``qdk`` accepts the
    /// [`QdkSamplerConfig`] keys plus ``preselect_max_attempts``; see
    /// `StimSamplerConfig` and `PreselectSamplerConfig` for the Stim backends.
    ///
    /// # Errors
    /// Returns an error for an invalid config, a backend this build lacks, or
    /// a backend that fails to start.
    pub fn create(
        &self,
        circuit_text: &str,
        seed: u64,
        skip_shots: usize,
        config: serde_json::Value,
    ) -> Result<std::sync::Arc<dyn Sampler>, String> {
        let circuit_text = std::sync::Arc::new(circuit_text.to_owned());
        match self {
            Self::Qdk => {
                let (qdk_config, preselect_max_attempts) =
                    qdk_backend_config(config).map_err(|e| format!("invalid qdk simulator_config: {e}"))?;
                let (sampler, _) = sample_circuit_text(
                    &circuit_text,
                    &CircuitSampler::Qdk(qdk_config),
                    seed,
                    skip_shots,
                    false,
                    preselect_max_attempts,
                )?;
                Ok(sampler.into())
            }
            #[cfg(feature = "stim")]
            Self::Stim => {
                let config: StimSamplerConfig =
                    serde_json::from_value(config).map_err(|e| format!("invalid stim simulator_config: {e}"))?;
                let (sampler, _) = sample_circuit_text(
                    &circuit_text,
                    &CircuitSampler::Stim {},
                    seed,
                    skip_shots,
                    false,
                    config.preselect_max_attempts,
                )?;
                Ok(sampler.into())
            }
            #[cfg(feature = "stim")]
            Self::Preselect => {
                let config: crate::simulator::tableau_preselect_sampler::PreselectSamplerConfig =
                    serde_json::from_value(config).map_err(|e| format!("invalid preselect simulator_config: {e}"))?;
                Ok(std::sync::Arc::new(
                    crate::simulator::tableau_preselect_sampler::TableauPreselectSampler::new(
                        &circuit_text,
                        seed,
                        skip_shots,
                        false,
                        config.preselect_max_attempts,
                    ),
                ))
            }
            #[cfg(not(feature = "stim"))]
            Self::Stim | Self::Preselect => Err(STIM_UNAVAILABLE.into()),
        }
    }
}

/// Split the ``qdk`` backend's JSON config into the QDK sampler options and
/// the preselect resampling limit.
#[cfg(feature = "simulator")]
fn qdk_backend_config(config: serde_json::Value) -> Result<(QdkSamplerConfig, u64), String> {
    let mut options = match config {
        serde_json::Value::Null => serde_json::Map::new(),
        serde_json::Value::Object(options) => options,
        other => return Err(format!("expected a JSON object, got {other}")),
    };
    let preselect_max_attempts = match options.remove("preselect_max_attempts") {
        None => default_preselect_max_attempts(),
        Some(value) => value
            .as_u64()
            .ok_or_else(|| format!("preselect_max_attempts must be a nonnegative integer, got {value}"))?,
    };
    let qdk_config = serde_json::from_value(serde_json::Value::Object(options)).map_err(|e| e.to_string())?;
    Ok((qdk_config, preselect_max_attempts))
}

/// A wrapper sampler that resamples until all preselect checks pass.
///
/// This is used by the static and jit-static simulators: after drawing a
/// sample from the inner sampler, it checks the measurement record against
/// the preselect schedule and retries (up to `max_attempts`) if any check
/// fails.
#[cfg(feature = "simulator")]
pub struct ResamplePreselectSampler {
    inner: Box<dyn Sampler>,
    schedule: crate::simulator::preselect_directives::PreselectSchedule,
    max_attempts: u64,
    filtered: std::sync::atomic::AtomicU64,
}

#[cfg(feature = "simulator")]
impl ResamplePreselectSampler {
    pub fn new(
        inner: Box<dyn Sampler>,
        schedule: crate::simulator::preselect_directives::PreselectSchedule,
        max_attempts: u64,
    ) -> Self {
        Self {
            inner,
            schedule,
            max_attempts,
            filtered: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// Whether every check passes on `sample`.
    fn checks_pass(&self, sample: &ErrorSet) -> bool {
        self.schedule.checks.iter().all(|check| check_passes(check, sample))
    }
}

/// Whether `check` passes on `sample`: every measurement it depends on, after
/// duplicate references cancel, was measured and not lost, and the XOR of its
/// (possibly negated) targets is 0.
#[cfg(feature = "simulator")]
fn check_passes(check: &crate::simulator::preselect_directives::PreselectCheck, sample: &ErrorSet) -> bool {
    let mut indices: Vec<u64> = check.targets.iter().map(|target| target.abs_meas_idx as u64).collect();
    indices.sort_unstable();
    let mut parity = check.targets.iter().fold(false, |parity, target| parity ^ target.negated);
    for references in indices.chunk_by(|first, second| first == second) {
        if references.len().is_multiple_of(2) {
            continue;
        }
        let index = references[0];
        let lost = sample.loss_mask.as_ref().is_some_and(|mask| bit_vector::get_bit(mask, index));
        if index >= sample.measurements.size || lost {
            return false;
        }
        parity ^= bit_vector::get_bit(&sample.measurements, index);
    }
    !parity
}

#[cfg(feature = "simulator")]
impl Sampler for ResamplePreselectSampler {
    fn sample(&self, rng: &mut DeterministicRng) -> ErrorSet {
        for _ in 0..self.max_attempts {
            let sample = self.inner.sample(rng);
            if self.checks_pass(&sample) {
                return sample;
            }
            self.filtered.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        panic!(
            "Preselect checks failed after {} attempts; \
             consider increasing preselect_max_attempts",
            self.max_attempts
        );
    }

    fn sample_single_error(&self, index: usize) -> ErrorSet {
        self.inner.sample_single_error(index)
    }

    fn count_single_error(&self) -> usize {
        self.inner.count_single_error()
    }

    fn readouts_match(&self, actual: &BitVector, expected: &BitVector) -> bool {
        self.inner.readouts_match(actual, expected)
    }

    fn error_tag(&self, marginal_index: usize, error_index: usize) -> &str {
        self.inner.error_tag(marginal_index, error_index)
    }

    fn filtered_count(&self) -> u64 {
        self.filtered.load(std::sync::atomic::Ordering::Relaxed)
    }
}

/// JSON config for the [`SamplerType::Stim`] backend.
///
/// Used by [`SamplerType::create`]; unrelated to [`CommonSimulatorConfig`],
/// which configures the full LER simulator harness.
#[cfg(feature = "stim")]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct StimSamplerConfig {
    /// Maximum number of resample attempts when the circuit contains
    /// `SELECT { ... REQUIRE ... }` blocks. Ignored when the circuit has no
    /// preselect directives.
    pub preselect_max_attempts: u64,
}

#[cfg(feature = "stim")]
impl Default for StimSamplerConfig {
    fn default() -> Self {
        Self {
            preselect_max_attempts: default_preselect_max_attempts(),
        }
    }
}

/// A sampler that pulls measurements from a Stim circuit via a background
/// thread. The constructor waits for that thread to parse the circuit once, then it builds a
/// `stim::MeasurementSampler` and streams one shot at a time through a channel. The thread stops
/// automatically when the `StimSampler` (and its receiver) is dropped.
#[cfg(feature = "stim")]
pub struct StimSampler {
    measurement_count: usize,
    receiver: std::sync::Mutex<std::sync::mpsc::Receiver<Vec<bool>>>,
    /// In strict-timing mode, a request is sent before each sample so the
    /// background thread only works on-demand.
    request: Option<std::sync::mpsc::SyncSender<()>>,
}

#[cfg(feature = "stim")]
impl StimSampler {
    /// Create a new stim sampler.
    ///
    /// When `strict_timing` is true the background thread only samples
    /// on-demand (one request → one sample) so it does not consume CPU while
    /// the decoder is running, keeping timing measurements accurate.  When
    /// false the thread samples ahead into a bounded buffer for throughput.
    pub fn new(circuit_text: &str, seed: u64, skip_shots: usize, strict_timing: bool) -> Self {
        Self::from_text(std::sync::Arc::new(circuit_text.to_owned()), seed, skip_shots, strict_timing)
    }

    fn from_text(circuit_text: std::sync::Arc<String>, seed: u64, skip_shots: usize, strict_timing: bool) -> Self {
        let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<bool>>(if strict_timing { 0 } else { 16 });
        let (parsed_tx, parsed_rx) = std::sync::mpsc::sync_channel(0);

        let (request, request_rx) = if strict_timing {
            let (req_tx, req_rx) = std::sync::mpsc::sync_channel::<()>(0);
            (Some(req_tx), Some(req_rx))
        } else {
            (None, None)
        };

        std::thread::Builder::new()
            .name("stim-sampler".into())
            .spawn(move || {
                let circuit: stim::Circuit = circuit_text.parse().expect("Failed to parse Stim circuit");
                drop(circuit_text);
                if parsed_tx.send(usize::try_from(circuit.num_measurements()).unwrap()).is_err() {
                    return;
                }
                let has_measurements = circuit.num_measurements() != 0;
                let mut sampler = circuit.compile_sampler_with_seed(false, seed);
                drop(circuit);

                if has_measurements {
                    for _ in 0..skip_shots {
                        let _ = sampler.sample(1);
                    }
                }

                loop {
                    if let Some(ref req_rx) = request_rx
                        && req_rx.recv().is_err()
                    {
                        break;
                    }

                    let shot = if has_measurements {
                        sampler.sample(1).row(0).to_vec()
                    } else {
                        // stim's Rust batch unpacker cannot represent a zero-width row.
                        vec![]
                    };
                    if tx.send(shot).is_err() {
                        break;
                    }
                }
            })
            .expect("Failed to spawn stim sampler thread");

        Self {
            measurement_count: parsed_rx.recv().expect("Stim circuit parsing thread stopped unexpectedly"),
            receiver: std::sync::Mutex::new(rx),
            request,
        }
    }

    fn recv_sample(&self) -> ErrorSet {
        if let Some(ref req) = self.request {
            req.send(()).expect("Stim sampling thread stopped unexpectedly");
        }
        let rx = self.receiver.lock().unwrap();
        let measurements_bool = rx.recv().expect("Stim sampling thread stopped unexpectedly");
        ErrorSet {
            errors: vec![],
            measurements: BitVector {
                size: measurements_bool.len() as u64,
                data: bit_vector::pack_bits(&measurements_bool),
            },
            loss_mask: None,
            shot: None,
        }
    }
}

#[cfg(feature = "stim")]
impl Sampler for StimSampler {
    fn sample(&self, _rng: &mut DeterministicRng) -> ErrorSet {
        self.recv_sample()
    }

    fn sample_single_error(&self, _index: usize) -> ErrorSet {
        panic!("sample_single_error is not supported for StimSampler")
    }

    fn count_single_error(&self) -> usize {
        panic!("count_single_error is not supported for StimSampler")
    }

    fn readouts_match(&self, _actual: &BitVector, _expected: &BitVector) -> bool {
        true // readout assertion not yet implemented for stim
    }

    fn error_tag(&self, _marginal_index: usize, _error_index: usize) -> &str {
        ""
    }
}

/// Convert an [`ErrorSet`] (the in-Rust per-shot record produced by a
/// [`Sampler`]) into a [`crate::simulator::ShotSample`] proto suitable for
/// crossing the Python FFI as raw bytes. Used by the standalone Python
/// `Sampler` binding.
#[cfg(feature = "simulator")]
pub fn error_set_to_shot_sample(sample: &ErrorSet) -> crate::simulator::ShotSample {
    crate::simulator::ShotSample {
        outcomes: Some(sample.measurements.clone()),
        loss_mask: sample.loss_mask.clone(),
        shot: sample.shot,
    }
}

/// Placeholder sampler: streamed samples are read by the streaming client.
#[cfg(feature = "simulator")]
pub(crate) struct StreamedSamples;

#[cfg(feature = "simulator")]
impl Sampler for StreamedSamples {
    fn sample(&self, _rng: &mut DeterministicRng) -> ErrorSet {
        panic!("streamed samples are read by the replaying client")
    }
    fn sample_single_error(&self, _index: usize) -> ErrorSet {
        panic!("streamed samples do not support single-error iteration")
    }
    fn count_single_error(&self) -> usize {
        panic!("streamed samples do not support single-error iteration")
    }
    fn readouts_match(&self, _actual: &crate::util::BitVector, _expected: &crate::util::BitVector) -> bool {
        true
    }
    fn error_tag(&self, _marginal_index: usize, _error_index: usize) -> &str {
        ""
    }
}

#[cfg(test)]
#[cfg(feature = "simulator")]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};

    /// One measurement per shot from a coin flip of the simulation's random
    /// number generator: the flip itself, or, when `lossy`, a zero
    /// placeholder that the flip marks as lost.
    struct CoinSampler {
        lossy: bool,
    }

    impl Sampler for CoinSampler {
        fn sample(&self, rng: &mut DeterministicRng) -> ErrorSet {
            let heads = [rng.next_u64().is_multiple_of(2)];
            let one_bit = |bits: &[bool]| BitVector {
                size: 1,
                data: bit_vector::pack_bits(bits),
            };
            ErrorSet {
                errors: vec![],
                measurements: one_bit(if self.lossy { &[false] } else { &heads }),
                loss_mask: self.lossy.then(|| one_bit(&heads)),
                shot: None,
            }
        }
        fn sample_single_error(&self, _index: usize) -> ErrorSet {
            unreachable!("the tests do not iterate single errors")
        }
        fn count_single_error(&self) -> usize {
            unreachable!("the tests do not iterate single errors")
        }
        fn readouts_match(&self, _actual: &BitVector, _expected: &BitVector) -> bool {
            unreachable!("Rhai assertions judge the tests' logical errors")
        }
        fn error_tag(&self, _marginal_index: usize, _error_index: usize) -> &'static str {
            unreachable!("the samples have no errors to tag")
        }
    }

    #[tokio::test]
    async fn batches_wait_only_for_the_delay_since_the_previous_batch() {
        let batch = |delay_ms: u64| DelayBatch {
            cumulative_count: 1,
            delay_ns: delay_ms * 1_000_000,
        };
        let (first, second) = (batch(20), batch(40));
        let start = std::time::Instant::now();
        first.wait_after(None).await;
        assert!(start.elapsed() >= std::time::Duration::from_millis(20));
        let start = std::time::Instant::now();
        second.wait_after(Some(&first)).await;
        assert!(start.elapsed() >= std::time::Duration::from_millis(20));
        let start = std::time::Instant::now();
        first.wait_after(Some(&second)).await;
        second.wait_after(Some(&second)).await;
        assert!(start.elapsed() < std::time::Duration::from_secs(5));
    }

    #[tokio::test]
    async fn decode_failures_are_recorded_and_do_not_stop_later_shots() {
        struct Client {
            attempts: usize,
            resets: usize,
        }

        impl DecoderClient for Client {
            async fn initialize(&mut self) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
                Ok(())
            }
            async fn decode(
                &mut self,
                _sample: &ErrorSet,
            ) -> Result<Vec<crate::coordinator::Readouts>, Box<dyn std::error::Error + Send + Sync>> {
                self.attempts += 1;
                match self.attempts {
                    1 => Err(tonic::Status::failed_precondition("invalid decoder state").into()),
                    3 => Err(tonic::Status::internal("decoder failure").into()),
                    5 => Err(std::io::Error::other("local decoder failure").into()),
                    _ => Ok(vec![crate::coordinator::Readouts {
                        gid: 7,
                        readouts: Some(BitVector {
                            size: 1,
                            data: vec![if self.attempts == 4 { 0x80 } else { 0 }],
                        }),
                        syndrome_count: 3,
                        correction_count: 20,
                        correction_weight: 12.5,
                        ..Default::default()
                    }]),
                }
            }
            async fn reset(&mut self) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
                self.resets += 1;
                Ok(())
            }
            fn simulator_name(&self) -> &'static str {
                "failure-test"
            }
        }

        let output = tempfile::NamedTempFile::new().unwrap();
        let config: CommonSimulatorConfig = serde_json::from_value(serde_json::json!({
            "shots": 6, "errors": 7, "simulator_trace_output": output.path(),
        }))
        .unwrap();
        let sampler = CoinSampler { lossy: false };
        let mut client = Client { attempts: 0, resets: 0 };
        let (shutdown, receiver) = tokio::sync::oneshot::channel();
        let engine = crate::simulator::rhai_assert::RhaiAssertEngine::from_source(
            "test",
            "fn is_logical_error(shot, readouts, measurements) { readouts[0] }",
        );
        run_simulation_loop(
            &config,
            &sampler,
            &mut DeterministicRng::seed_from_u64(3),
            &mut client,
            shutdown,
            &engine,
        )
        .await
        .unwrap();
        receiver.await.unwrap();
        assert_eq!((client.attempts, client.resets), (6, 6));
        let trace = SimulatorTrace::decode(std::fs::read(output.path()).unwrap().as_slice()).unwrap();
        assert_eq!(trace.shots.len(), 6);
        assert_eq!(trace.shots[1].gadget_readouts[0].gid, 7);
        assert_eq!(trace.shots[1].gadget_readouts[0].correction_count, 20);
        assert_eq!(trace.shots[1].decode_result.as_ref().unwrap().correction_weight, 12.5);
        assert_eq!(
            trace
                .shots
                .iter()
                .map(|shot| shot.decode_result.is_some())
                .collect::<Vec<_>>(),
            vec![false, true, false, true, false, true]
        );
        assert_eq!(
            trace.shots.iter().map(|shot| shot.logical_error).collect::<Vec<_>>(),
            vec![false, false, false, true, false, false]
        );
    }

    /// The summary goes to the standard output, so a child process runs the simulation.
    #[tokio::test]
    async fn shots_on_which_the_decoder_gave_up_are_counted() {
        struct Client {
            shots: usize,
            uncorrected: usize,
        }

        impl DecoderClient for Client {
            async fn initialize(&mut self) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
                Ok(())
            }
            async fn decode(
                &mut self,
                _sample: &ErrorSet,
            ) -> Result<Vec<crate::coordinator::Readouts>, Box<dyn std::error::Error + Send + Sync>> {
                self.shots += 1;
                let gadget = |uncorrected| crate::coordinator::Readouts {
                    readouts: Some(BitVector::default()),
                    uncorrected,
                    ..Default::default()
                };
                Ok(vec![gadget(false), gadget(self.shots <= self.uncorrected)])
            }
            async fn reset(&mut self) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
                Ok(())
            }
            fn simulator_name(&self) -> &'static str {
                "uncorrected-test"
            }
        }

        const UNCORRECTED: &str = "DEQ_TEST_UNCORRECTED_SHOTS";
        if let Ok(uncorrected) = std::env::var(UNCORRECTED) {
            let config: CommonSimulatorConfig =
                serde_json::from_value(serde_json::json!({"shots": 5, "errors": 0})).unwrap();
            let engine = crate::simulator::rhai_assert::RhaiAssertEngine::from_source(
                "test",
                "fn is_logical_error(shot, readouts, measurements) { false }",
            );
            let mut client = Client {
                shots: 0,
                uncorrected: uncorrected.parse().unwrap(),
            };
            let (shutdown, _receiver) = tokio::sync::oneshot::channel();
            let sampler = CoinSampler { lossy: false };
            let mut rng = DeterministicRng::seed_from_u64(3);
            run_simulation_loop(&config, &sampler, &mut rng, &mut client, shutdown, &engine)
                .await
                .unwrap();
            return;
        }
        for (uncorrected, line) in [(0, None), (3, Some("Uncorrected shots: 3 "))] {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "--nocapture",
                    "simulator::common::tests::shots_on_which_the_decoder_gave_up_are_counted",
                ])
                .env(UNCORRECTED, uncorrected.to_string())
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(output.status.success() && stdout.contains("Failed shots: 0"), "{stdout}");
            assert_eq!(stdout.contains("Uncorrected shots"), line.is_some(), "{stdout}");
            assert!(stdout.contains(line.unwrap_or_default()), "{stdout}");
        }
    }

    #[cfg(feature = "cli")]
    #[tokio::test]
    async fn full_traces_keep_shot_samples_and_readouts() {
        const CHILD: &str = "DEQ_TEST_SHOT_TRACE_PAYLOADS";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "simulator::common::tests::full_traces_keep_shot_samples_and_readouts",
                ])
                .env(CHILD, "1")
                .env("DEQ_TRACE_MODE", "full")
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "child exited with {}:\nstdout:\n{}\nstderr:\n{}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr),
            );
            return;
        }
        struct Client;

        impl DecoderClient for Client {
            async fn initialize(&mut self) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
                Ok(())
            }
            async fn decode(
                &mut self,
                _sample: &ErrorSet,
            ) -> Result<Vec<crate::coordinator::Readouts>, Box<dyn std::error::Error + Send + Sync>> {
                Ok(vec![crate::coordinator::Readouts {
                    gid: 1,
                    readouts: Some(BitVector::default()),
                    ..Default::default()
                }])
            }
            async fn reset(&mut self) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
                Ok(())
            }
            fn simulator_name(&self) -> &'static str {
                "payload-test"
            }
        }

        let (reporter, records) = fastrace::collector::TestReporter::new();
        crate::misc::fastrace::set_reporter(reporter, fastrace::collector::Config::default());
        let config: CommonSimulatorConfig = serde_json::from_value(serde_json::json!({"shots": 1, "errors": 1})).unwrap();
        let (shutdown, receiver) = tokio::sync::oneshot::channel();
        let engine = crate::simulator::rhai_assert::RhaiAssertEngine::from_source(
            "test",
            "fn is_logical_error(shot, readouts, measurements) { false }",
        );
        run_simulation_loop(
            &config,
            &CoinSampler { lossy: false },
            &mut DeterministicRng::seed_from_u64(3),
            &mut Client,
            shutdown,
            &engine,
        )
        .await
        .unwrap();
        receiver.await.unwrap();
        crate::misc::fastrace::flush();
        let records = records.lock();
        let shot = records
            .iter()
            .find(|record| record.name == "payload-test")
            .expect("the shot span must be reported");
        for key in ["sample", "readouts"] {
            assert!(shot.properties.iter().any(|(name, _)| name == key), "{key}");
        }
    }

    #[test]
    fn streamed_trace_roundtrips_hard_and_scored_readouts() {
        let shots = vec![
            SimulatorShot {
                shot: 17,
                decode_result: Some(crate::coordinator::Readouts {
                    readouts: Some(BitVector { size: 1, data: vec![0] }),
                    ..Default::default()
                }),
                logical_error: false,
                gadget_readouts: vec![],
            },
            SimulatorShot {
                shot: 18,
                decode_result: Some(crate::coordinator::Readouts {
                    readouts: Some(BitVector {
                        size: 1,
                        data: vec![0x80],
                    }),
                    probabilities: vec![0.1],
                    ..Default::default()
                }),
                logical_error: true,
                gadget_readouts: vec![],
            },
        ];
        let mut output = vec![];
        for shot in &shots {
            write_simulator_shot(&mut output, shot.clone()).unwrap();
        }
        assert_eq!(SimulatorTrace::decode(output.as_slice()).unwrap().shots, shots);
    }

    #[test]
    fn trace_preserves_gadget_statistics_without_choosing_an_aggregation_policy() {
        let gadget_readouts = vec![
            crate::coordinator::Readouts {
                gid: 17,
                readouts: Some(BitVector::default()),
                frame_probabilities: vec![0.2, 0.05],
                latest_input_gid: 23,
                syndrome_count: 2,
                correction_count: 3,
                correction_weight: 7.0,
                ..Default::default()
            },
            crate::coordinator::Readouts {
                gid: 9,
                readouts: Some(BitVector {
                    size: 1,
                    data: vec![0x80],
                }),
                probabilities: vec![0.1],
                syndrome_count: 1,
                correction_count: 2,
                correction_weight: 4.0,
                frame_probabilities: vec![],
                latest_input_gid: 0,
                uncorrected: false,
            },
        ];
        let aggregate = crate::coordinator::Readouts::gather(&gadget_readouts).unwrap();
        assert_eq!((aggregate.syndrome_count, aggregate.correction_count), (3, 5));
        assert_eq!(aggregate.correction_weight, 11.0);
        assert_eq!(aggregate.latest_input_gid, 23);
        let shot = SimulatorShot {
            shot: 0,
            decode_result: Some(aggregate),
            logical_error: true,
            gadget_readouts,
        };
        let mut output = vec![];
        write_simulator_shot(&mut output, shot.clone()).unwrap();
        let trace = SimulatorTrace::decode(output.as_slice()).unwrap();
        assert_eq!(trace.shots, vec![shot]);
        assert_eq!(
            trace.shots[0]
                .gadget_readouts
                .iter()
                .map(|gadget| gadget.correction_count)
                .max(),
            Some(3)
        );
    }

    #[test]
    fn resample_preselect_filters_and_counts() {
        // Circuit: H 0 then M 0 — measurement is random 50/50.
        // The PREPARE/REQUIRE block enforces that measurement 0 == 0
        // (REQUIRE rec[-1] succeeds when XOR of listed records is 0).
        // About half the samples should be rejected.
        let circuit_text = "SELECT {\nH 0\nM 0\nREQUIRE rec[-1]\n}\n";

        let inner = CoinSampler { lossy: false };
        let schedule = crate::simulator::preselect_directives::extract_preselect_schedule(circuit_text);
        assert!(!schedule.is_empty(), "schedule should have 1 check");

        let sampler = ResamplePreselectSampler::new(Box::new(inner), schedule, 1_000_000);

        let mut rng = DeterministicRng::seed_from_u64(99);
        for _ in 0..20 {
            let sample = sampler.sample(&mut rng);
            // Measurement 0 must always be false (preselected to 0)
            let bit = bit_vector::get_bit(&sample.measurements, 0);
            assert!(!bit, "preselect should enforce measurement 0 == false");
        }

        let filtered = sampler.filtered_count();
        assert!(
            filtered > 0,
            "with 50/50 outcomes over 20 shots, some should have been filtered; got {filtered}"
        );
        println!("Filtered {filtered} samples out of 20 successful shots");
    }

    #[test]
    fn error_set_to_shot_sample_propagates_loss_mask() {
        let measurements = BitVector {
            size: 4,
            data: vec![0b1010_0000],
        };
        let loss_mask = BitVector {
            size: 4,
            data: vec![0b0100_0000],
        };

        let with_loss = ErrorSet {
            errors: vec![],
            measurements: measurements.clone(),
            loss_mask: Some(loss_mask.clone()),
            shot: None,
        };
        let shot = error_set_to_shot_sample(&with_loss);
        assert_eq!(shot.outcomes.as_ref(), Some(&measurements));
        assert_eq!(shot.loss_mask.as_ref(), Some(&loss_mask));

        let without_loss = ErrorSet {
            errors: vec![],
            measurements: measurements.clone(),
            loss_mask: None,
            shot: None,
        };
        let shot = error_set_to_shot_sample(&without_loss);
        assert_eq!(shot.outcomes.as_ref(), Some(&measurements));
        assert!(
            shot.loss_mask.is_none(),
            "loss_mask should stay absent when the sampler did not produce one"
        );
    }

    #[test]
    fn streamed_samples_accept_any_readouts_and_have_no_error_tags() {
        let readouts = BitVector { size: 1, data: vec![0] };
        let flipped = BitVector {
            size: 1,
            data: vec![0x80],
        };
        assert!(StreamedSamples.readouts_match(&readouts, &flipped));
        assert_eq!(StreamedSamples.error_tag(0, 0), "");
    }

    #[test]
    #[should_panic(expected = "do not support single-error iteration")]
    fn streamed_samples_cannot_count_single_errors() {
        let _ = StreamedSamples.count_single_error();
    }

    #[test]
    fn circuit_sampler_settings_apply_only_to_sampling_the_circuit_file() {
        let stim = CircuitSampler::Stim {};
        assert!(validate_circuit_sampler_selection(None, false).is_ok());
        assert!(validate_circuit_sampler_selection(None, true).is_ok());
        assert!(validate_circuit_sampler_selection(Some(&stim), true).is_ok());
        assert_eq!(
            validate_circuit_sampler_selection(Some(&stim), false),
            Err("circuit_sampler applies only to sampling filepath")
        );
    }

    #[test]
    fn circuit_samplers_are_tagged_by_type_and_forward_qdk_options() {
        let parse = |value: serde_json::Value| serde_json::from_value::<CircuitSampler>(value);
        assert_eq!(parse(serde_json::json!({"type": "stim"})).unwrap(), CircuitSampler::Stim {});
        assert_eq!(parse(serde_json::json!({"type": "qdk"})).unwrap(), CircuitSampler::default());
        let qdk = parse(serde_json::json!({
            "type": "qdk", "batch_size": 8, "loss_config": {"cz": "SKIP"}, "simulation_type": "cpu",
        }))
        .unwrap();
        let CircuitSampler::Qdk(config) = qdk else {
            panic!("expected the QDK sampler");
        };
        assert_eq!(
            config.adapter_config(),
            serde_json::json!({"batch_size": 8, "loss_config": {"cz": "SKIP"}, "type": "cpu"})
        );
        for invalid in [
            serde_json::json!({"type": "stim", "batch_size": 8}),
            serde_json::json!({"type": "qdk", "qdk_typo": 1}),
            serde_json::json!({"type": "qdk", "batch_size": 0}),
            serde_json::json!({"type": "tableau"}),
            serde_json::json!({}),
        ] {
            assert!(parse(invalid.clone()).is_err(), "{invalid}");
        }
    }

    #[test]
    fn qdk_backend_config_separates_the_preselect_limit_and_rejects_unknown_options() {
        let options = serde_json::json!({"batch_size": 8, "simulation_type": "cpu", "loss_config": {"mz": "Remove"}});
        let mut config = options.clone();
        config["preselect_max_attempts"] = 5.into();
        let (qdk_config, preselect_max_attempts) = qdk_backend_config(config).unwrap();
        assert_eq!(preselect_max_attempts, 5);
        assert_eq!(serde_json::to_value(&qdk_config).unwrap(), options);
        assert_eq!(
            qdk_backend_config(serde_json::Value::Null).unwrap(),
            (QdkSamplerConfig::default(), default_preselect_max_attempts())
        );
        for invalid in [
            serde_json::json!({"batch_size": 0}),
            serde_json::json!({"max_attempts_typo": 1}),
            serde_json::json!({"preselect_max_attempts": -1}),
            serde_json::json!([]),
        ] {
            assert!(qdk_backend_config(invalid).is_err());
        }
    }

    #[cfg(feature = "stim")]
    #[test]
    fn stim_circuit_text_is_resampled_until_preselect_checks_pass() {
        let circuit_text = std::sync::Arc::new("SELECT {\nH 0\nM 0\nREQUIRE rec[-1]\n}\nM 1\n".to_owned());
        let (sampler, measurement_count) =
            sample_circuit_text(&circuit_text, &CircuitSampler::Stim {}, 7, 0, false, 1_000_000).unwrap();
        assert_eq!(measurement_count, 2);
        let mut rng = DeterministicRng::seed_from_u64(0);
        for _ in 0..20 {
            assert!(!bit_vector::get_bit(&sampler.sample(&mut rng).measurements, 0));
        }
        assert!(sampler.filtered_count() > 0);
    }

    #[cfg(not(feature = "stim"))]
    #[test]
    fn stim_sampling_without_stim_explains_how_to_enable_it() {
        let circuit_text = std::sync::Arc::new("M 0\n".to_owned());
        let Err(error) = sample_circuit_text(&circuit_text, &CircuitSampler::Stim {}, 0, 0, false, 1) else {
            panic!("Stim sampling must fail without the stim feature");
        };
        assert!(error.contains("--features stim"), "{error}");
        let Err(error) = SamplerType::Preselect.create("M 0\n", 0, 0, serde_json::Value::Null) else {
            panic!("preselect sampling must fail without the stim feature");
        };
        assert!(error.contains("--features stim"), "{error}");
    }

    #[cfg(not(feature = "python"))]
    #[test]
    fn qdk_sampling_without_python_explains_how_to_enable_it() {
        let circuit_text = std::sync::Arc::new("M 0\n".to_owned());
        let Err(error) = sample_circuit_text(&circuit_text, &CircuitSampler::default(), 0, 0, false, 1) else {
            panic!("QDK sampling must fail without the python feature");
        };
        assert!(error.contains("--features python"), "{error}");
    }

    #[test]
    fn preselect_checks_reject_lost_measurements_unless_their_references_cancel() {
        let circuit_text = "SELECT {\nM 0\nREQUIRE rec[-1]\n}\n";
        let schedule = crate::simulator::preselect_directives::extract_preselect_schedule(circuit_text);
        let sampler = ResamplePreselectSampler::new(Box::new(CoinSampler { lossy: true }), schedule, 1_000_000);
        let mut rng = DeterministicRng::seed_from_u64(99);
        for _ in 0..20 {
            let loss_mask = sampler.sample(&mut rng).loss_mask.unwrap();
            assert!(!bit_vector::get_bit(&loss_mask, 0), "a lost REQUIRE target must be resampled");
        }
        assert!(sampler.filtered_count() > 0);

        let cancelled = "SELECT {\nM 0\nREQUIRE rec[-1] rec[-1]\n}\n";
        let schedule = crate::simulator::preselect_directives::extract_preselect_schedule(cancelled);
        let sampler = ResamplePreselectSampler::new(Box::new(CoinSampler { lossy: true }), schedule, 1);
        for _ in 0..20 {
            sampler.sample(&mut rng);
        }
        assert_eq!(sampler.filtered_count(), 0);

        let negated = "SELECT {\nM 0\nREQUIRE !rec[-1]\n}\n";
        let schedule = crate::simulator::preselect_directives::extract_preselect_schedule(negated);
        let sampler = ResamplePreselectSampler::new(Box::new(CoinSampler { lossy: false }), schedule, 1_000_000);
        for _ in 0..20 {
            assert!(bit_vector::get_bit(&sampler.sample(&mut rng).measurements, 0));
        }
        assert!(sampler.filtered_count() > 0);

        let cancelled_negations = "SELECT {\nM 0\nREQUIRE !rec[-1] !rec[-1]\n}\n";
        let schedule = crate::simulator::preselect_directives::extract_preselect_schedule(cancelled_negations);
        let sampler = ResamplePreselectSampler::new(Box::new(CoinSampler { lossy: false }), schedule, 1);
        for _ in 0..20 {
            sampler.sample(&mut rng);
        }
        assert_eq!(sampler.filtered_count(), 0);
    }

    #[cfg(feature = "stim")]
    #[test]
    fn stim_circuit_text_with_repeat_blocks_is_counted_and_sampled() {
        let circuit_text = std::sync::Arc::new("REPEAT 2 {\nX 0\nM 0\n}\n".to_owned());
        let (sampler, measurement_count) =
            sample_circuit_text(&circuit_text, &CircuitSampler::Stim {}, 3, 0, false, 1).unwrap();
        assert_eq!(measurement_count, 2);
        let measurements = sampler.sample(&mut DeterministicRng::seed_from_u64(0)).measurements;
        assert_eq!(bit_vector::unpack_bits(&measurements.data, measurements.size), [true, false]);
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), circuit_text.as_str()).unwrap();
        let common: CommonSimulatorConfig = serde_json::from_value(serde_json::json!({})).unwrap();
        let (_, delay_schedule, _) = load_circuit(file.path().to_str().unwrap(), &CircuitSampler::Stim {}, 3, &common);
        assert!(delay_schedule.is_empty());
    }

    /// QDK samples when its Python package is importable; otherwise starting
    /// the sampler fails with the reason, after counting the measurements.
    #[cfg(feature = "python")]
    #[test]
    fn qdk_circuit_text_with_repeat_blocks_is_counted() {
        let qdk_installed = pyo3::Python::attach(|py| py.import("qdk").is_ok());
        let result = qdk_circuit_sampler("REPEAT 2 {\nX 0\nM 0\n}\n", &QdkSamplerConfig::default(), 3, 0);
        if !qdk_installed {
            assert!(result.is_err());
            return;
        }
        let (sampler, measurement_count) = result.unwrap();
        assert_eq!(measurement_count, 2);
        let measurements = sampler.sample(&mut DeterministicRng::seed_from_u64(0)).measurements;
        assert_eq!(bit_vector::unpack_bits(&measurements.data, measurements.size), [true, false]);
    }

    #[test]
    fn sampler_types_are_named_by_their_backends() {
        assert_eq!(SamplerType::variant_names(), ["qdk", "stim", "preselect"]);
        for (name, sampler_type) in [
            ("qdk", SamplerType::Qdk),
            ("stim", SamplerType::Stim),
            ("preselect", SamplerType::Preselect),
        ] {
            assert_eq!(SamplerType::from_name(name), Some(sampler_type));
        }
        assert_eq!(SamplerType::from_name("tableau"), None);
    }

    #[cfg(feature = "stim")]
    #[test]
    fn stim_circuit_sampler_reports_and_samples_the_circuit_measurements() {
        let (sampler, measurement_count) =
            stim_circuit_sampler(std::sync::Arc::new("X 0\nM 0 1 2\n".to_owned()), 5, 0, false);
        assert_eq!(measurement_count, 3);
        let measurements = sampler.sample(&mut DeterministicRng::seed_from_u64(0)).measurements;
        assert_eq!(
            bit_vector::unpack_bits(&measurements.data, measurements.size),
            [true, false, false]
        );
    }

    /// QDK samples when its Python package is importable; otherwise starting
    /// the sampler fails with the reason.
    #[cfg(feature = "python")]
    #[test]
    fn qdk_circuit_sampler_reports_and_samples_the_circuit_measurements() {
        let qdk_installed = pyo3::Python::attach(|py| py.import("qdk").is_ok());
        let result = qdk_circuit_sampler(
            "#!rhai\n# fn is_logical_error(shot, readouts) { false }\nX 0\nM 0 1 2\n",
            &QdkSamplerConfig::default(),
            5,
            0,
        );
        if !qdk_installed {
            let Err(error) = result else {
                panic!("the QDK sampler cannot start without the qdk package");
            };
            assert!(error.contains("needs the `qdk` Python package"), "{error}");
            return;
        }
        let (sampler, measurement_count) = result.unwrap();
        assert_eq!(measurement_count, 3);
        let measurements = sampler.sample(&mut DeterministicRng::seed_from_u64(0)).measurements;
        assert_eq!(
            bit_vector::unpack_bits(&measurements.data, measurements.size),
            [true, false, false]
        );
        let Err(error) = qdk_circuit_sampler("NOT_A_GATE 0\n", &QdkSamplerConfig::default(), 5, 0) else {
            panic!("QDK cannot compile an unknown gate");
        };
        assert!(error.starts_with("failed to start the QDK circuit sampler"), "{error}");
    }
}
