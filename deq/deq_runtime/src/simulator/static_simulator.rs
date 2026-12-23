#[cfg(feature = "cli")]
use crate::coordinator;
use crate::simulator::DeterministicRng;
use crate::simulator::common::{
    CircuitSampler, CommonSimulatorConfig, DelayBatch, QdkSamplerConfig, Sampler, load_circuit,
    validate_circuit_sampler_selection,
};
#[cfg(feature = "cli")]
use crate::simulator::common::{DecoderClient, ErrorSet, run_simulation_loop};
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};
#[cfg(feature = "cli")]
use std::time::{Duration, Instant};
#[cfg(feature = "cli")]
use structdoc::StructDoc;
#[cfg(feature = "cli")]
use tokio::sync::oneshot::Sender;

/// Readout latency over time while replaying samples (`latency_series`).
#[cfg(feature = "cli")]
mod latency_series;
/// Replaying offline samples of a static program too large for memory (`samples_filepath`).
#[cfg(feature = "cli")]
mod replay;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "cli", derive(StructDoc))]
#[serde(deny_unknown_fields)]
pub struct StaticSimulatorConfig {
    /// the filepath to a Stim-format circuit file, sampled by
    /// `circuit_sampler`; unused with `samples_filepath`
    #[serde(default)]
    pub filepath: String,
    /// the sampler of `filepath`: `"qdk"` (default; QDK's loss-aware
    /// simulator through the builtin `@qdk_sampler` Python adapter, needing
    /// the `python` feature and the `qdk` Python package) or `"stim"`
    /// (needing the `stim` feature)
    #[serde(default)]
    pub circuit_sampler: Option<CircuitSampler>,
    /// options of the QDK circuit sampler: `batch_size`, `loss_config`, and `type`
    #[serde(default)]
    pub qdk_sampler_config: Option<QdkSamplerConfig>,
    /// Stim `b8` measurements of consecutive shots (a file or FIFO; a `.gz`
    /// name is decompressed), for example from `deq sample --simulator jit --b8`.
    /// When set, the shots are replayed instead of sampled, streaming the
    /// program through the local static controller, and logical errors are
    /// judged by the program's `ASSERT_EQ` metadata; requires `strict_timing`.
    #[serde(default)]
    pub samples_filepath: Option<String>,
    /// Python sampling from typed PROGRAM metadata instead of a Stim file.
    #[cfg(feature = "python")]
    #[serde(default)]
    pub python_sampler: Option<super::python_sampler::PythonSamplerConfig>,
    /// Timed static library (`.deq.bin`) supplying the measurement count and
    /// schedule: required by the Python sampler, and replayed with
    /// `samples_filepath` instead of the static controller's `filepath`.
    #[serde(default)]
    pub program_filepath: Option<String>,
    /// In strict timing, execute each gadget this many seconds before its
    /// scheduled completion, as the JIT simulator's option of the same name
    /// registers it; unset or 0 executes it with its measurements. Needs the
    /// local static controller and PROGRAM timing. Evaluations should execute
    /// about two blocks ahead, such as 0.14 for d=7 rounds of 10 ms.
    #[serde(default)]
    pub registration_lead_seconds: Option<f64>,
    /// With `samples_filepath`, leading shots excluded from the aggregate latency.
    #[serde(default)]
    pub warmup_shots: usize,
    /// With `samples_filepath`, CPUs of the replay threads: `"inherit"` or a
    /// CPU list, on which the readout thread spins. With three or more CPUs,
    /// the delivery and readout threads, which the measured latency depends
    /// on, each get one of their own and spin there, and the program and
    /// sample readers share the rest.
    #[serde(default = "default_cpus")]
    pub cpus: String,
    /// With `samples_filepath`, file receiving the aggregate JSON summary,
    /// whose latency distributions record their statistics and every nonempty
    /// bucket as `[smallest_ns, largest_ns, count]`; each bucket spans at most
    /// 6.25% of its latencies.
    #[serde(default)]
    pub output: Option<String>,
    /// With `samples_filepath`, file receiving the `from_latest_input` latency
    /// distribution of every `latency_series_readouts` consecutive readouts as
    /// a JSON line, as in `output`, with its shot, the shot's readouts so far,
    /// and the time since the shot began.
    #[serde(default)]
    pub latency_series: Option<String>,
    /// Readouts summarized by each `latency_series` line.
    #[serde(default = "default_latency_series_readouts")]
    pub latency_series_readouts: u64,
    /// With `samples_filepath`, recent gadgets whose completion times are kept
    /// (a power of two), to time each readout from the latest input it depended
    /// on: a shot fails once the coordinator falls this many gadgets behind.
    /// Each costs 8 bytes, allocated up front.
    #[serde(default = "default_schedule_window")]
    pub schedule_window: usize,
    /// common simulation configuration
    #[serde(flatten)]
    pub common: CommonSimulatorConfig,
}

fn default_cpus() -> String {
    "inherit".into()
}

fn default_latency_series_readouts() -> u64 {
    1_000_000
}

fn default_schedule_window() -> usize {
    1 << 20
}

impl StaticSimulatorConfig {
    /// Check that a registration lead comes with strict timing and is a valid duration.
    fn validate_registration_timing(&self) -> Result<(), &'static str> {
        if let Some(lead) = self.registration_lead_seconds {
            if !self.common.strict_timing {
                return Err("registration_lead_seconds requires strict_timing");
            }
            if std::time::Duration::try_from_secs_f64(lead).is_err() {
                return Err("registration_lead_seconds must be finite and nonnegative");
            }
        }
        Ok(())
    }

    /// Check the registration lead, the circuit sampler selection, that replay
    /// settings come with `samples_filepath`, and that replay settings are consistent.
    fn validate_replay(&self) -> Result<(), &'static str> {
        self.validate_registration_timing()?;
        #[cfg(feature = "python")]
        let python_sampling = self.python_sampler.is_some();
        #[cfg(not(feature = "python"))]
        let python_sampling = false;
        validate_circuit_sampler_selection(
            self.circuit_sampler,
            self.qdk_sampler_config.as_ref(),
            self.samples_filepath.is_none() && !python_sampling,
        )?;
        if self.latency_series_readouts == 0 {
            return Err("latency_series_readouts must be positive");
        }
        if !self.schedule_window.is_power_of_two() {
            return Err("schedule_window must be a power of two");
        }
        if self.samples_filepath.is_none() {
            if self.output.is_some() || self.warmup_shots != 0 || self.latency_series.is_some() {
                return Err("warmup_shots, output, and latency_series require samples_filepath");
            }
            return Ok(());
        }
        if !self.filepath.is_empty() {
            return Err("set either filepath or samples_filepath, not both");
        }
        #[cfg(feature = "python")]
        if self.python_sampler.is_some() {
            return Err("set either python_sampler or samples_filepath, not both");
        }
        if !self.common.strict_timing {
            return Err("samples_filepath replays at the program's timing and requires strict_timing");
        }
        Ok(())
    }
}

pub struct StaticSimulator {
    pub config: StaticSimulatorConfig,
    pub rng: DeterministicRng,
    pub sampler: Box<dyn Sampler>,
    #[cfg_attr(not(feature = "cli"), allow(dead_code))]
    delay_schedule: Vec<DelayBatch>,
    #[cfg_attr(not(feature = "cli"), allow(dead_code))]
    embedded_rhai_script: Option<String>,
}

impl StaticSimulator {
    pub fn new(config: serde_json::Value) -> Self {
        let config: StaticSimulatorConfig = serde_json::from_value(config).unwrap();
        config.validate_replay().expect("invalid static sample replay");
        let seed: u64 = config.common.seed.unwrap_or_else(|| rand::rng().next_u64());
        if config.samples_filepath.is_some() {
            return Self {
                config,
                rng: DeterministicRng::seed_from_u64(seed),
                sampler: Box::new(crate::simulator::common::StreamedSamples),
                delay_schedule: vec![],
                embedded_rhai_script: None,
            };
        }
        #[cfg(feature = "python")]
        let python_sampling = config.python_sampler.as_ref().map(|sampler| {
            assert!(
                config.filepath.is_empty(),
                "Python PROGRAM sampling cannot also specify a Stim filepath"
            );
            assert!(
                config.common.logical_assert_filepath.is_some(),
                "Python PROGRAM sampling requires logical assertions"
            );
            let path = config
                .program_filepath
                .as_ref()
                .expect("Python PROGRAM sampling requires program_filepath");
            let data = std::fs::read(path).expect("failed to read the sampling program");
            let library: crate::bin::Library = prost::Message::decode(data.as_slice()).expect("invalid sampling program");
            let timing = super::program_timing::validate_static(&library)
                .expect("invalid sampling program timing")
                .expect("Python PROGRAM sampling requires typed timing metadata");
            super::python_sampler::from_timed_program(sampler, seed, config.common.skip_shots, timing)
        });
        #[cfg(feature = "python")]
        assert!(
            config.python_sampler.is_some() || config.program_filepath.is_none(),
            "program_filepath requires python_sampler or samples_filepath"
        );
        #[cfg(not(feature = "python"))]
        assert!(
            config.program_filepath.is_none(),
            "program_filepath requires samples_filepath"
        );
        #[cfg(not(feature = "python"))]
        let python_sampling = None;
        #[cfg_attr(
            not(feature = "python"),
            allow(
                clippy::unnecessary_literal_unwrap,
                reason = "only Python sampling replaces the circuit sampler"
            )
        )]
        let (sampler, delay_schedule, embedded_rhai_script) = python_sampling.unwrap_or_else(|| {
            load_circuit(
                &config.filepath,
                config.circuit_sampler.unwrap_or_default(),
                &config.qdk_sampler_config.clone().unwrap_or_default(),
                seed,
                &config.common,
            )
        });
        Self {
            config,
            rng: DeterministicRng::seed_from_u64(seed),
            sampler,
            delay_schedule,
            embedded_rhai_script,
        }
    }

    /// Sample shots and decode them through `controller`.
    ///
    /// A local controller also supplies the program's timing and delivers
    /// timed batches through their gadget boundaries.
    ///
    /// # Panics
    /// Panics if the static controller cannot be reached, or for Python
    /// PROGRAM sampling without the local controller.
    #[cfg(feature = "cli")]
    pub async fn start(
        mut self,
        controller: crate::controller::ControllerClient,
        shutdown: Sender<()>,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        if let Some(samples) = &self.config.samples_filepath {
            let config = &self.config;
            let replay = replay::ReplayConfig {
                program: config.program_filepath.as_ref().map(std::path::PathBuf::from),
                samples: samples.into(),
                shots: config.common.shots,
                errors: config.common.errors,
                warmup_shots: config.warmup_shots,
                lead: config
                    .registration_lead_seconds
                    .map_or(Ok(Duration::ZERO), super::program_timing::duration)
                    .expect("invalid registration lead"),
                cpus: match config.cpus.as_str() {
                    "inherit" => None,
                    list => Some(crate::misc::topology::parse_cpus(list).expect("invalid replay CPU list")),
                },
                output: config.output.as_ref().map(std::path::PathBuf::from),
                latency_series: config
                    .latency_series
                    .as_ref()
                    .map(|path| (std::path::PathBuf::from(path), config.latency_series_readouts)),
                schedule_window: config.schedule_window,
            };
            replay::run(replay, controller, shutdown).await;
            return Ok(());
        }
        let client = controller
            .static_controller()
            .await
            .expect("cannot reach the static controller");
        #[cfg(feature = "python")]
        assert!(
            self.config.python_sampler.is_none() || client.local().is_some(),
            "Python PROGRAM sampling requires the local static controller"
        );
        let rhai_engine = crate::simulator::rhai_assert::RhaiAssertEngine::build(
            &self.config.filepath,
            self.embedded_rhai_script.as_deref(),
            self.config.common.logical_assert_filepath.as_deref(),
        );
        let timing = client.local().and_then(|controller| {
            super::program_timing::validate_static(&controller.library).expect("invalid program timing")
        });
        if let Some(timing) = &timing {
            super::program_timing::validate_stim(timing, &self.delay_schedule).expect("invalid Stim/program timing");
        }
        let schedule = if !self.config.common.strict_timing {
            vec![]
        } else if let Some(timing) = &timing {
            DeliveryBatch::from_program(timing)
        } else {
            self.delay_schedule
                .iter()
                .map(|batch| DeliveryBatch {
                    cumulative_count: batch.cumulative_count,
                    completion: Duration::from_nanos(batch.delay_ns),
                    completed_gadgets: None,
                })
                .collect()
        };
        let lead = self
            .config
            .registration_lead_seconds
            .map_or(Duration::ZERO, Duration::from_secs_f64);
        assert!(
            lead.is_zero() || (client.local().is_some() && timing.is_some()),
            "registration_lead_seconds requires the local static controller and PROGRAM timing"
        );
        let mut client = StaticDecoderClient {
            client,
            schedule,
            lead,
            last_latency_secs: 0.0,
        };
        run_simulation_loop(
            &self.config.common,
            self.sampler.as_ref(),
            &mut self.rng,
            &mut client,
            shutdown,
            &rhai_engine,
        )
        .await
    }
}

#[cfg(feature = "cli")]
struct DeliveryBatch {
    cumulative_count: usize,
    completion: Duration,
    completed_gadgets: Option<usize>,
}

#[cfg(feature = "cli")]
impl DeliveryBatch {
    fn from_program(timing: &super::program_timing::ProgramTiming) -> Vec<Self> {
        let mut batches: Vec<Self> = Vec::new();
        for (index, (&cumulative_count, &completion)) in
            timing.cumulative_measurements.iter().zip(&timing.completions).enumerate()
        {
            if let Some(previous) = batches.last_mut()
                && previous.completion == completion
            {
                previous.cumulative_count = cumulative_count;
                previous.completed_gadgets = Some(index + 1);
            } else {
                batches.push(Self {
                    cumulative_count,
                    completion,
                    completed_gadgets: Some(index + 1),
                });
            }
        }
        batches
    }
}

#[cfg(feature = "cli")]
struct StaticDecoderClient {
    client: crate::controller::client::StaticClient,
    schedule: Vec<DeliveryBatch>,
    /// How long before its completion each gadget is executed; zero executes
    /// it with its measurements.
    lead: Duration,
    last_latency_secs: f64,
}

#[cfg(feature = "cli")]
impl StaticDecoderClient {
    /// Execute, `lead` before their completion, the batches from `executed`
    /// on that are due before `until`; returns the first batch not executed.
    async fn execute_ahead(
        &self,
        timer: &crate::misc::deadline::DeadlineTimer,
        origin: Instant,
        mut executed: usize,
        until: Duration,
    ) -> Result<usize, Box<dyn std::error::Error + Send + Sync>> {
        if self.lead.is_zero() {
            return Ok(executed);
        }
        let controller = self
            .client
            .local()
            .ok_or("a registration lead needs the local static controller")?;
        while let Some(batch) = self.schedule.get(executed) {
            let due = batch.completion.saturating_sub(self.lead);
            if due >= until {
                break;
            }
            while self
                .schedule
                .get(executed + 1)
                .is_some_and(|next| next.completion.saturating_sub(self.lead) <= due)
            {
                executed += 1;
            }
            let through = self.schedule[executed]
                .completed_gadgets
                .ok_or("a registration lead needs PROGRAM timing")?;
            timer
                .wait_until(origin.checked_add(due).ok_or("execution deadline overflow")?)
                .await?;
            controller.execute_through(through).await?;
            executed += 1;
        }
        Ok(executed)
    }

    async fn deliver(
        &mut self,
        sample: &ErrorSet,
        start: usize,
        end: usize,
        boundary: Option<usize>,
    ) -> Result<Vec<coordinator::Readouts>, tonic::Status> {
        let request = coordinator::Outcomes {
            outcomes: Some(crate::misc::bit_vector::slice(&sample.measurements, start, end - start)),
            loss_mask: sample
                .loss_mask
                .as_ref()
                .map(|mask| crate::misc::bit_vector::slice(mask, start, end - start)),
            ..Default::default()
        };
        match self.client.local() {
            Some(local) => Ok(local
                .decode_gadgets_through(tonic::Request::new(request), boundary)
                .await?
                .into_inner()
                .readouts),
            None => self.client.decode_gadgets(request).await,
        }
    }
}

#[cfg(feature = "cli")]
impl DecoderClient for StaticDecoderClient {
    async fn initialize(&mut self) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        Ok(())
    }

    async fn decode(
        &mut self,
        sample: &ErrorSet,
    ) -> Result<Vec<coordinator::Readouts>, Box<dyn std::error::Error + Send + Sync>> {
        self.decode_at(sample, Instant::now()).await
    }

    async fn decode_at(
        &mut self,
        sample: &ErrorSet,
        origin: Instant,
    ) -> Result<Vec<coordinator::Readouts>, Box<dyn std::error::Error + Send + Sync>> {
        self.last_latency_secs = 0.0;
        let total = usize::try_from(sample.measurements.size)?;
        crate::misc::validation::validate_outcomes(
            &sample.measurements,
            sample.loss_mask.as_ref(),
            sample.measurements.size,
        )?;
        if self.schedule.is_empty() {
            let result = self.deliver(sample, 0, total, None).await;
            self.last_latency_secs = origin.elapsed().as_secs_f64();
            return Ok(result?);
        }
        let mut previous = 0;
        let mut previous_completion = Duration::ZERO;
        for batch in &self.schedule {
            if batch.cumulative_count < previous || batch.cumulative_count > total || batch.completion < previous_completion
            {
                return Err("invalid chronological measurement schedule".into());
            }
            origin.checked_add(batch.completion).ok_or("completion deadline overflow")?;
            previous = batch.cumulative_count;
            previous_completion = batch.completion;
        }
        if previous != total {
            return Err("schedule does not consume every sample measurement".into());
        }
        let timer = crate::misc::deadline::DeadlineTimer::new()?;
        if self.schedule.first().is_some_and(|batch| !batch.completion.is_zero()) {
            self.deliver(sample, 0, 0, Some(0)).await?;
        }
        let mut previous = 0;
        let mut readouts = vec![];
        // Batches before this one were executed ahead of their completion.
        let mut executed = 0;
        for index in 0..self.schedule.len() {
            executed = self
                .execute_ahead(&timer, origin, executed, self.schedule[index].completion)
                .await?;
            let batch = &self.schedule[index];
            let end = batch.cumulative_count;
            let boundary = batch.completed_gadgets;
            let mut delivery = crate::decoder::worker_trace::WorkerTrace::root(
                "input_delivery",
                crate::misc::fastrace::system_diagnostics_enabled(),
            );
            delivery.property("scheduled_offset_ns", || batch.completion.as_nanos().to_string());
            delivery.property("completed_gadgets", || format!("{boundary:?}"));
            delivery.property("measurement_count", || (previous..end).len().to_string());
            timer
                .wait_until(origin.checked_add(batch.completion).ok_or("completion deadline overflow")?)
                .await?;
            delivery.event("timer_ready");
            readouts = self.deliver(sample, previous, end, boundary).await?;
            delivery.event("submitted");
            previous = end;
        }
        self.last_latency_secs = origin.elapsed().saturating_sub(previous_completion).as_secs_f64();
        Ok(readouts)
    }

    async fn reset(&mut self) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        Ok(self.client.reset().await?)
    }

    fn simulator_name(&self) -> &'static str {
        "static_simulator"
    }

    fn last_decode_latency_secs(&self) -> f64 {
        self.last_latency_secs
    }
}

#[cfg(all(test, feature = "cli"))]
#[path = "../../tests/unit/static_simulator_timing_test.rs"]
mod tests;
