#[cfg(feature = "cli")]
use crate::controller::static_controller::static_controller_client::StaticControllerClient;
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
    /// common simulation configuration
    #[serde(flatten)]
    pub common: CommonSimulatorConfig,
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

    #[cfg(feature = "cli")]
    pub async fn start(mut self, endpoint: tonic::transport::Endpoint, shutdown: Sender<()>) {
        let rhai_engine = crate::simulator::rhai_assert::RhaiAssertEngine::build(
            &self.config.filepath,
            self.embedded_rhai_script.as_deref(),
            self.config.common.logical_assert_filepath.as_deref(),
        );
        let schedule = if self.config.common.strict_timing {
            std::mem::take(&mut self.delay_schedule)
        } else {
            vec![]
        };
        let mut client = StaticDecoderClient {
            client: None,
            endpoint,
            schedule,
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
        .await;
    }
}

#[cfg(feature = "cli")]
struct StaticDecoderClient {
    client: Option<StaticControllerClient<tonic::transport::Channel>>,
    endpoint: tonic::transport::Endpoint,
    schedule: Vec<DelayBatch>,
    last_latency_secs: f64,
}

#[cfg(feature = "cli")]
impl StaticDecoderClient {
    async fn deliver(
        &mut self,
        sample: &ErrorSet,
        start: usize,
        end: usize,
    ) -> Result<Vec<coordinator::Readouts>, tonic::Status> {
        let request = coordinator::Outcomes {
            outcomes: Some(crate::misc::bit_vector::slice(&sample.measurements, start, end - start)),
            loss_mask: sample
                .loss_mask
                .as_ref()
                .map(|mask| crate::misc::bit_vector::slice(mask, start, end - start)),
            ..Default::default()
        };
        let response = self.client.as_mut().unwrap().decode_gadgets(request).await?;
        Ok(response.into_inner().readouts)
    }
}

#[cfg(feature = "cli")]
impl DecoderClient for StaticDecoderClient {
    async fn initialize(&mut self) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        self.client = Some(
            StaticControllerClient::connect(self.endpoint.clone())
                .await?
                .max_decoding_message_size(usize::MAX),
        );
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
            let result = self.deliver(sample, 0, total).await;
            self.last_latency_secs = origin.elapsed().as_secs_f64();
            return Ok(result?);
        }
        let mut previous = 0;
        let mut previous_completion = Duration::ZERO;
        for batch in &self.schedule {
            let completion = Duration::from_nanos(batch.delay_ns);
            if batch.cumulative_count <= previous || batch.cumulative_count > total || completion < previous_completion {
                return Err("invalid chronological measurement schedule".into());
            }
            origin.checked_add(completion).ok_or("completion deadline overflow")?;
            previous = batch.cumulative_count;
            previous_completion = completion;
        }
        if previous != total {
            return Err("schedule does not consume every sample measurement".into());
        }
        let timer = crate::misc::deadline::DeadlineTimer::new()?;
        if self.schedule[0].delay_ns > 0 {
            self.deliver(sample, 0, 0).await?;
        }
        let mut previous = 0;
        let mut readouts = vec![];
        for index in 0..self.schedule.len() {
            let batch = &self.schedule[index];
            let end = batch.cumulative_count;
            timer
                .wait_until(
                    origin
                        .checked_add(Duration::from_nanos(batch.delay_ns))
                        .ok_or("completion deadline overflow")?,
                )
                .await?;
            readouts = self.deliver(sample, previous, end).await?;
            previous = end;
        }
        self.last_latency_secs = origin.elapsed().saturating_sub(previous_completion).as_secs_f64();
        Ok(readouts)
    }

    async fn reset(&mut self) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        self.client.as_mut().unwrap().reset(()).await?;
        Ok(())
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
