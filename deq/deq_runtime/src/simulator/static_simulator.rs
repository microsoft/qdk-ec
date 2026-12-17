#[cfg(feature = "cli")]
use crate::coordinator;
use crate::simulator::DeterministicRng;
use crate::simulator::common::{CommonSimulatorConfig, DelayBatch, Sampler, load_stim_circuit};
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

#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "cli", derive(StructDoc))]
#[serde(deny_unknown_fields)]
pub struct StaticSimulatorConfig {
    /// the filepath to a Stim circuit file
    pub filepath: String,
    /// In strict timing, execute each gadget this many seconds before its
    /// scheduled completion, as the JIT simulator's option of the same name
    /// registers it; unset or 0 executes it with its measurements. Needs the
    /// local static controller and PROGRAM timing. Evaluations should execute
    /// about two blocks ahead, such as 0.14 for d=7 rounds of 10 ms.
    #[serde(default)]
    pub registration_lead_seconds: Option<f64>,
    /// common simulation configuration
    #[serde(flatten)]
    pub common: CommonSimulatorConfig,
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
        config
            .validate_registration_timing()
            .expect("invalid static registration timing");
        let seed: u64 = config.common.seed.unwrap_or_else(|| rand::rng().next_u64());
        let (sampler, delay_schedule, embedded_rhai_script) =
            load_stim_circuit(&config.filepath, seed, config.common.skip_shots, config.common.strict_timing);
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
    /// Panics if the static controller cannot be reached.
    #[cfg(feature = "cli")]
    pub async fn start(
        mut self,
        controller: crate::controller::ControllerClient,
        shutdown: Sender<()>,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let client = controller
            .static_controller()
            .await
            .expect("cannot reach the static controller");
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
            timer
                .wait_until(origin.checked_add(batch.completion).ok_or("completion deadline overflow")?)
                .await?;
            readouts = self.deliver(sample, previous, end, boundary).await?;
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
