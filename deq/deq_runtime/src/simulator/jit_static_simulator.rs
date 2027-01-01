//! JIT Static Simulator
//!
//! A simulator that uses the JIT controller to execute programs before sampling.
//! This allows simulating circuits that are compiled at runtime using the JIT compiler.

#[cfg(feature = "cli")]
use crate::coordinator;
use crate::jit;
#[cfg(feature = "cli")]
use crate::misc::bit_vector;
use crate::simulator::DeterministicRng;
use crate::simulator::common::{
    CircuitSampler, CommonSimulatorConfig, DelayBatch, Sampler, load_circuit, validate_circuit_sampler_selection,
};
#[cfg(feature = "cli")]
use crate::simulator::common::{DecoderClient, ErrorSet, run_simulation_loop};
#[cfg(feature = "cli")]
use hashbrown::HashMap;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};
#[cfg(feature = "cli")]
use std::sync::Arc;
#[cfg(feature = "cli")]
use structdoc::StructDoc;
#[cfg(feature = "cli")]
use tokio::sync::oneshot::Sender;

/// Replaying offline samples while streaming a `.deq.jit` program (`samples_filepath`).
#[cfg(feature = "cli")]
mod replay;
#[cfg(feature = "cli")]
use tokio::sync::watch;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "cli", derive(StructDoc))]
#[serde(deny_unknown_fields)]
pub struct JitStaticSimulatorConfig {
    /// the filepath to a Stim-format circuit file, sampled by
    /// `circuit_sampler`; unused with `samples_filepath`
    #[serde(default)]
    pub filepath: String,
    /// the sampler of `filepath`: `{"type": "qdk"}` (default; QDK's
    /// loss-aware simulator through the builtin `@qdk_sampler` Python adapter,
    /// needing the `python` feature and the `qdk` Python package), with
    /// optional `batch_size`, `loss_config`, and `simulation_type`; or
    /// `{"type": "stim"}` (needing the `stim` feature)
    #[serde(default)]
    #[cfg_attr(feature = "cli", structdoc(leaf = "JSON object"))]
    pub circuit_sampler: Option<CircuitSampler>,
    /// a Stim b8 file written by `deq sample --simulator jit` for this library; when
    /// set, the program and its samples are streamed from disk instead of
    /// sampling the circuit file, and logical errors are judged by the library's assertions
    #[serde(default)]
    pub samples_filepath: Option<String>,
    /// with `samples_filepath`, a Stim b8 file that tells which of its measurements
    /// were lost, written by `deq sample --simulator jit --loss-b8`; needed if the
    /// program can lose qubits
    #[serde(default)]
    pub loss_filepath: Option<String>,
    /// Python sampling using the JIT library's measurement count and typed schedule.
    #[cfg(feature = "python")]
    #[serde(default)]
    pub python_sampler: Option<super::python_sampler::PythonSamplerConfig>,
    /// the filepath to the JIT library containing gadget types, port types, and program
    pub jit_library_filepath: String,
    /// In strict timing, register gadgets this many seconds before their
    /// measurements arrive instead of registering the entire program upfront.
    #[serde(default)]
    pub registration_lead_seconds: Option<f64>,
    /// common simulation configuration
    #[serde(flatten)]
    pub common: CommonSimulatorConfig,
}

impl JitStaticSimulatorConfig {
    fn validate_circuit_sampler(&self) -> Result<(), &'static str> {
        #[cfg(feature = "python")]
        let python_sampling = self.python_sampler.is_some();
        #[cfg(not(feature = "python"))]
        let python_sampling = false;
        validate_circuit_sampler_selection(
            self.circuit_sampler.as_ref(),
            self.samples_filepath.is_none() && !python_sampling,
        )
    }

    fn validate_registration_timing(&self) -> Result<(), &'static str> {
        if let Some(lead) = self.registration_lead_seconds {
            if !self.common.strict_timing {
                return Err("registration_lead_seconds requires strict_timing");
            }
            if !lead.is_finite() || lead < 0.0 {
                return Err("registration_lead_seconds must be finite and nonnegative");
            }
            if std::time::Duration::try_from_secs_f64(lead).is_err() {
                return Err("registration_lead_seconds overflows duration");
            }
        }
        Ok(())
    }
}

pub struct JitStaticSimulator {
    pub config: JitStaticSimulatorConfig,
    pub rng: DeterministicRng,
    pub sampler: Box<dyn Sampler>,
    pub jit_library: jit::JitLibrary,
    #[cfg_attr(not(feature = "cli"), allow(dead_code))]
    delay_schedule: Vec<DelayBatch>,
    #[cfg_attr(not(feature = "cli"), allow(dead_code))]
    embedded_rhai_script: Option<String>,
}

impl JitStaticSimulator {
    pub fn new(config: serde_json::Value) -> Self {
        let config: JitStaticSimulatorConfig = serde_json::from_value(config).unwrap();
        config
            .validate_registration_timing()
            .expect("invalid JIT registration timing");
        config.validate_circuit_sampler().expect("invalid circuit sampler");
        let seed: u64 = config.common.seed.unwrap_or_else(|| rand::rng().next_u64());
        if config.samples_filepath.is_some() {
            assert!(
                config.filepath.is_empty(),
                "set either filepath or samples_filepath, not both"
            );
            return Self {
                config,
                rng: DeterministicRng::seed_from_u64(seed),
                sampler: Box::new(crate::simulator::common::StreamedSamples),
                jit_library: jit::JitLibrary::default(),
                delay_schedule: vec![],
                embedded_rhai_script: None,
            };
        }

        // Load JIT library (always needed for controller setup)
        let jit_library = crate::jit::sampler::read_jit_library(&config.jit_library_filepath)
            .unwrap_or_else(|error| panic!("failed to load '{}': {error}", config.jit_library_filepath));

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
            let timing = super::program_timing::validate(&jit_library)
                .expect("invalid sampling program timing")
                .expect("Python PROGRAM sampling requires typed timing metadata");
            super::python_sampler::from_timed_program(sampler, seed, config.common.skip_shots, timing)
        });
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
                &config.circuit_sampler.clone().unwrap_or_default(),
                seed,
                &config.common,
            )
        });
        if let Some(timing) = super::program_timing::validate(&jit_library).expect("invalid program timing") {
            super::program_timing::validate_stim(&timing, &delay_schedule).expect("invalid Stim/program timing");
        }
        Self {
            config,
            rng: DeterministicRng::seed_from_u64(seed),
            sampler,
            jit_library,
            delay_schedule,
            embedded_rhai_script,
        }
    }

    #[cfg(feature = "cli")]
    pub async fn start(
        mut self,
        controller: crate::controller::ControllerClient,
        shutdown: Sender<()>,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        if let Some(samples_filepath) = self.config.samples_filepath.clone() {
            let lead = self
                .config
                .registration_lead_seconds
                .map(super::program_timing::duration)
                .transpose()
                .expect("invalid registration lead")
                .unwrap_or_default();
            let config = replay::StreamConfig {
                jit_library_filepath: self.config.jit_library_filepath.clone(),
                samples_filepath,
                loss_filepath: self.config.loss_filepath.clone(),
                registration_lead: lead,
                common: self.config.common.clone(),
            };
            replay::run(config, controller, shutdown).await;
            return Ok(());
        }
        let rhai_engine = crate::simulator::rhai_assert::RhaiAssertEngine::build(
            &self.config.filepath,
            self.embedded_rhai_script.as_deref(),
            self.config.common.logical_assert_filepath.as_deref(),
        );

        let delay_schedule = if self.config.common.strict_timing {
            self.delay_schedule.clone()
        } else {
            vec![]
        };
        let mut client = JitDecoderClient {
            client: None,
            controller,
            jit_library: self.jit_library.clone(),
            measurement_ranges: Vec::new(),
            expected_gid_to_index: Arc::new(HashMap::new()),
            delay_schedule,
            last_latency_secs: 0.0,
            registration_lead_seconds: self.config.registration_lead_seconds,
            strict_timing: self.config.common.strict_timing,
            instruction_completions: vec![],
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
struct JitDecoderClient {
    client: Option<crate::controller::client::JitClient>,
    controller: crate::controller::ControllerClient,
    jit_library: jit::JitLibrary,
    /// Pre-computed (measurement_start, measurement_count) for each instruction.
    measurement_ranges: Vec<(usize, usize)>,
    /// Map from expected gid (in the JIT library) to instruction index.
    /// Used to determine which watch channel to wait on for dependencies.
    expected_gid_to_index: Arc<HashMap<u64, usize>>,
    /// Delay schedule: when measurement batches become available.
    delay_schedule: Vec<DelayBatch>,
    /// Latency of the last decode call (seconds).
    last_latency_secs: f64,
    registration_lead_seconds: Option<f64>,
    strict_timing: bool,
    instruction_completions: Vec<std::time::Duration>,
}

#[cfg(feature = "cli")]
impl DecoderClient for JitDecoderClient {
    async fn initialize(&mut self) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        self.client = Some(self.controller.jit_controller().await?);

        // Pre-compute measurement ranges for each instruction
        let mut gtype_to_measurement_count: HashMap<u64, usize> = HashMap::new();
        for gadget_type in &self.jit_library.gadget_types {
            if let Some(base) = &gadget_type.base {
                gtype_to_measurement_count.insert(base.gtype, base.measurements.len());
            }
        }

        self.measurement_ranges.clear();
        let mut expected_gid_to_index = HashMap::new();
        let mut measurement_offset = 0;
        for (index, instruction) in self.jit_library.program.iter_mut().enumerate() {
            let gadget = instruction.gadget.as_mut().unwrap();
            let gtype = gadget.gtype;
            let measurement_count = gtype_to_measurement_count.get(&gtype).copied().unwrap();
            self.measurement_ranges.push((measurement_offset, measurement_count));
            measurement_offset += measurement_count;
            if gadget.gid == 0 {
                gadget.gid = (index + 1) as u64;
            }
            let gid = gadget.gid;
            assert!(!expected_gid_to_index.contains_key(&gid), "Duplicate gid {}", gid);
            expected_gid_to_index.insert(gid, index);
        }
        self.expected_gid_to_index = Arc::new(expected_gid_to_index);
        validate_submission_dependencies(&self.jit_library, &self.expected_gid_to_index)?;
        annotate_remote_references(&mut self.jit_library);
        let timing = super::program_timing::validate(&self.jit_library)?;
        self.instruction_completions = if !self.strict_timing {
            vec![std::time::Duration::ZERO; self.measurement_ranges.len()]
        } else if let Some(timing) = timing {
            super::program_timing::validate_stim(&timing, &self.delay_schedule)?;
            timing.completions
        } else {
            super::program_timing::legacy_completions(&self.measurement_ranges, &self.delay_schedule)?
        };

        Ok(())
    }

    async fn decode(
        &mut self,
        sample: &ErrorSet,
    ) -> Result<Vec<coordinator::Readouts>, Box<dyn std::error::Error + Send + Sync>> {
        self.decode_at(sample, std::time::Instant::now()).await
    }

    async fn decode_at(
        &mut self,
        sample: &ErrorSet,
        t0: std::time::Instant,
    ) -> Result<Vec<coordinator::Readouts>, Box<dyn std::error::Error + Send + Sync>> {
        self.last_latency_secs = 0.0;
        let total = self.measurement_ranges.last().map_or(0, |&(start, count)| start + count);
        crate::misc::validation::validate_outcomes(&sample.measurements, sample.loss_mask.as_ref(), u64::try_from(total)?)?;
        // Unresolved readout RPCs must not occupy the connection needed to publish future inputs.
        let decoding = self.client.as_ref().unwrap().duplicate().await?;
        let measurements = sample.measurements.clone();
        let timer = Arc::new(crate::misc::deadline::DeadlineTimer::new()?);

        let max_delay = self
            .instruction_completions
            .iter()
            .zip(&self.measurement_ranges)
            .filter_map(|(&completion, &(_, count))| (count != 0).then_some(completion))
            .max()
            .unwrap_or_default();
        let lead = self
            .registration_lead_seconds
            .map(super::program_timing::duration)
            .transpose()?;

        let shot = sample.shot;
        let gid_signals: Arc<Vec<watch::Sender<Option<u64>>>> =
            Arc::new((0..self.jit_library.program.len()).map(|_| watch::channel(None).0).collect());

        let decode_futures: Vec<_> = self
            .jit_library
            .program
            .clone()
            .into_iter()
            .zip(self.measurement_ranges.iter().copied())
            .zip(self.instruction_completions.iter().copied())
            .enumerate()
            .map(
                |(index, ((instruction, (measurement_start, measurement_count)), completion))| {
                    let timer = Arc::clone(&timer);
                    let client = self.client.as_ref().unwrap().clone();
                    let mut decoding = decoding.clone();
                    let gadget_measurements = bit_vector::slice(&measurements, measurement_start, measurement_count);
                    let loss_mask = sample
                        .loss_mask
                        .as_ref()
                        .map(|mask| bit_vector::slice(mask, measurement_start, measurement_count));
                    let gid_signals = Arc::clone(&gid_signals);
                    let expected_gid_to_index = Arc::clone(&self.expected_gid_to_index);

                    let dependency_indices: Vec<usize> = instruction
                        .gadget
                        .as_ref()
                        .unwrap()
                        .submission_dependencies()
                        .map(|gid| expected_gid_to_index[&gid])
                        .collect();

                    async move {
                        if let Some(lead) = lead
                            && measurement_count != 0
                        {
                            let deadline = t0
                                .checked_add(completion.saturating_sub(lead))
                                .ok_or("registration deadline overflow")?;
                            timer.wait_until(deadline).await?;
                        }
                        for &dep_index in &dependency_indices {
                            let mut rx = gid_signals[dep_index].subscribe();
                            rx.wait_for(|v| v.is_some()).await?;
                        }

                        let mut client = client;

                        let response = client.execute(instruction).await?;
                        let gid = response.id;

                        gid_signals[index].send_replace(Some(gid));

                        if measurement_count != 0 {
                            timer
                                .wait_until(t0.checked_add(completion).ok_or("completion deadline overflow")?)
                                .await?;
                        }

                        let outcomes = coordinator::Outcomes {
                            gid,
                            outcomes: Some(gadget_measurements),
                            modifiers: vec![],
                            loss_mask,
                            decoder_seed: None,
                            shot,
                        };
                        let response = decoding.decode(outcomes).await?;
                        Ok::<_, Box<dyn std::error::Error + Send + Sync>>((index, response))
                    }
                },
            )
            .collect();

        let results = futures_util::future::try_join_all(decode_futures).await;
        let total_elapsed = t0.elapsed().as_secs_f64();
        self.last_latency_secs = (total_elapsed - max_delay.as_secs_f64()).max(0.0);

        let mut results = results?;
        results.sort_by_key(|(index, _)| *index);
        Ok(results.into_iter().map(|(_, response)| response).collect())
    }

    async fn reset(&mut self) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let client = self.client.as_mut().unwrap();
        client
            .reset(coordinator::ResetRequest {
                reset_library: false,
                reset_decoder_service: false,
                custom: String::new(),
            })
            .await?;
        Ok(())
    }

    fn simulator_name(&self) -> &'static str {
        "jit_static_simulator"
    }

    fn last_decode_latency_secs(&self) -> f64 {
        self.last_latency_secs
    }
}

#[cfg(feature = "cli")]
fn validate_submission_dependencies(library: &jit::JitLibrary, indices: &HashMap<u64, usize>) -> Result<(), tonic::Status> {
    let mut successors = vec![vec![]; library.program.len()];
    let mut remaining = vec![0; library.program.len()];
    for (index, instruction) in library.program.iter().enumerate() {
        for gid in instruction.gadget.as_ref().unwrap().submission_dependencies() {
            let predecessor = *indices
                .get(&gid)
                .ok_or_else(|| tonic::Status::invalid_argument(format!("unknown predecessor gid={gid}")))?;
            successors[predecessor].push(index);
            remaining[index] += 1;
        }
    }
    let mut ready: std::collections::BinaryHeap<_> = remaining
        .iter()
        .enumerate()
        .filter(|(_, count)| **count == 0)
        .map(|(index, _)| std::cmp::Reverse(index))
        .collect();
    let mut visited = 0;
    while let Some(std::cmp::Reverse(index)) = ready.pop() {
        visited += 1;
        for &successor in &successors[index] {
            remaining[successor] -= 1;
            if remaining[successor] == 0 {
                ready.push(std::cmp::Reverse(successor));
            }
        }
    }
    if visited != library.program.len() {
        return Err(tonic::Status::invalid_argument("cyclic JIT program dependencies"));
    }
    Ok(())
}

#[cfg(feature = "cli")]
fn annotate_remote_references(library: &mut jit::JitLibrary) {
    let mut references = HashMap::<u64, u64>::new();
    for instruction in &library.program {
        let gadget = instruction.gadget.as_ref().unwrap();
        if let Some(remote) = gadget
            .modifier
            .as_ref()
            .and_then(|modifier| modifier.remote_conditional_correction.as_ref())
        {
            for source in remote
                .remote_readouts
                .iter()
                .map(|readout| readout.gid)
                .collect::<hashbrown::HashSet<_>>()
            {
                *references.entry(source).or_default() += 1;
            }
        }
    }
    for (index, instruction) in library.program.iter_mut().enumerate() {
        let gadget = instruction.gadget.as_mut().unwrap();
        let gid = if gadget.gid == 0 {
            u64::try_from(index).unwrap() + 1
        } else {
            gadget.gid
        };
        gadget.expected_remote_references = gadget
            .expected_remote_references
            .max(references.get(&gid).copied().unwrap_or(0));
    }
}

#[cfg(test)]
#[cfg(feature = "cli")]
mod tests {
    use super::*;

    #[test]
    fn circuit_sampler_settings_need_a_sampled_circuit_file() {
        let validate = |config: serde_json::Value| {
            serde_json::from_value::<JitStaticSimulatorConfig>(config)
                .unwrap()
                .validate_circuit_sampler()
        };
        let circuit = serde_json::json!({"filepath": "circuit.stim", "jit_library_filepath": "unused"});
        let with = |key: &str, value: serde_json::Value| {
            let mut config = circuit.clone();
            config[key] = value;
            config
        };
        assert!(validate(with("circuit_sampler", serde_json::json!({"type": "stim"}))).is_ok());
        assert!(validate(with("circuit_sampler", serde_json::json!({"type": "qdk", "batch_size": 8}))).is_ok());
        let unsampled = "circuit_sampler applies only to sampling filepath";
        let replay = serde_json::json!({
            "samples_filepath": "samples.b8", "circuit_sampler": {"type": "qdk"}, "jit_library_filepath": "unused",
        });
        assert_eq!(validate(replay), Err(unsampled));
        #[cfg(feature = "python")]
        assert_eq!(
            validate(serde_json::json!({
                "python_sampler": {"sampler": "@b8_sampler"},
                "circuit_sampler": {"type": "qdk"},
                "jit_library_filepath": "unused",
            })),
            Err(unsampled)
        );
    }

    #[tokio::test]
    async fn timed_jit_releases_empty_gadgets_on_registration_and_reuses_shared_origin() {
        use crate::bin;
        use crate::server::ServerConfigs;
        use clap::Parser;
        use std::time::{Duration, Instant};
        for (measured, terminal_measured) in [(false, false), (true, false), (true, true)] {
            let library = jit::JitLibrary {
                gadget_types: [measured, terminal_measured]
                    .into_iter()
                    .enumerate()
                    .map(|(index, has_measurements)| jit::JitGadgetType {
                        base: Some(bin::GadgetType {
                            gtype: u64::try_from(index).unwrap() + 1,
                            measurements: vec![bin::gadget_type::Measurement::default(); usize::from(has_measurements)],
                            ..Default::default()
                        }),
                        ..Default::default()
                    })
                    .collect(),
                program: (1..=2)
                    .map(|gid| jit::JitInstruction {
                        gadget: Some(bin::Gadget {
                            gid,
                            gtype: gid,
                            metadata: super::super::program_timing::timing_metadata(
                                0,
                                if (gid == 1 && measured) || (gid == 2 && terminal_measured) {
                                    gid * 10_000_000
                                } else {
                                    gid * 3_600_000_000_000
                                },
                            ),
                            ..Default::default()
                        }),
                        ..Default::default()
                    })
                    .collect(),
                ..Default::default()
            };
            let server = ServerConfigs::try_parse_from(["server", "--coordinator", "naive", "--controller", "jit"])
                .unwrap()
                .build_local()
                .await;
            server.jit_controller().unwrap().load_library(library.clone()).await.unwrap();
            let endpoint =
                tonic::transport::Endpoint::from_shared(server.bind_grpc(([127, 0, 0, 1], 0).into()).await.unwrap())
                    .unwrap();
            let mut client = JitDecoderClient {
                client: None,
                controller: crate::controller::ControllerClient::remote(endpoint),
                jit_library: library,
                measurement_ranges: vec![],
                expected_gid_to_index: Arc::new(HashMap::new()),
                delay_schedule: vec![],
                last_latency_secs: 0.0,
                registration_lead_seconds: Some(0.001),
                strict_timing: true,
                instruction_completions: vec![],
            };
            client.initialize().await.unwrap();
            let sample = ErrorSet {
                measurements: crate::util::BitVector {
                    size: u64::from(measured) + u64::from(terminal_measured),
                    data: if measured { vec![0] } else { vec![] },
                },
                loss_mask: None,
                errors: vec![],
                shot: None,
            };
            for _ in 0..2 {
                let origin = Instant::now();
                assert_eq!(
                    tokio::time::timeout(Duration::from_secs(2), client.decode_at(&sample, origin))
                        .await
                        .unwrap()
                        .unwrap()
                        .len(),
                    2,
                );
                if measured {
                    assert!(origin.elapsed() >= Duration::from_millis(if terminal_measured { 20 } else { 10 }));
                }
                let last_measured_completion = match (measured, terminal_measured) {
                    (false, _) => 0.0,
                    (true, false) => 0.01,
                    (true, true) => 0.02,
                };
                assert!(client.last_latency_secs > 0.0);
                assert!(client.last_latency_secs <= origin.elapsed().as_secs_f64() - last_measured_completion + 1e-6);
                client.reset().await.unwrap();
            }
            client.instruction_completions = vec![Duration::from_secs(1), Duration::from_secs(2)];
            let origin = Instant::now() - Duration::from_secs(3);
            assert_eq!(
                tokio::time::timeout(Duration::from_millis(500), client.decode_at(&sample, origin))
                    .await
                    .unwrap()
                    .unwrap()
                    .len(),
                2
            );
            server.shutdown().await.unwrap();
        }
    }

    #[test]
    fn static_programs_hint_future_conditional_readouts() {
        let mut library = future_context_library(5);
        library.program[4].gadget.as_mut().unwrap().modifier = Some(crate::bin::GadgetModifier {
            remote_conditional_correction: Some(crate::bin::RemoteConditionalCorrection {
                remote_readouts: vec![crate::bin::remote_conditional_correction::RemoteReadout {
                    gid: 1,
                    readout_index: 0,
                }],
                ..Default::default()
            }),
            ..Default::default()
        });
        annotate_remote_references(&mut library);
        assert_eq!(library.program[0].gadget.as_ref().unwrap().expected_remote_references, 1);
        for instruction in &library.program[1..] {
            assert_eq!(instruction.gadget.as_ref().unwrap().expected_remote_references, 0);
        }
        library.program[0].gadget.as_mut().unwrap().expected_remote_references = u64::MAX;
        annotate_remote_references(&mut library);
        assert_eq!(
            library.program[0].gadget.as_ref().unwrap().expected_remote_references,
            u64::MAX
        );
    }

    fn future_context_library(gadget_count: u64) -> jit::JitLibrary {
        use crate::bin;
        use crate::misc::bit_matrix::zeros;

        jit::JitLibrary {
            port_types: vec![jit::JitPortType {
                base: Some(bin::PortType {
                    ptype: 1,
                    ..Default::default()
                }),
                ..Default::default()
            }],
            gadget_types: (1..=3)
                .map(|gtype| jit::JitGadgetType {
                    base: Some(bin::GadgetType {
                        gtype,
                        inputs: if gtype == 1 {
                            vec![]
                        } else {
                            vec![bin::gadget_type::Port {
                                ptype: 1,
                                ..Default::default()
                            }]
                        },
                        outputs: if gtype == 3 {
                            vec![]
                        } else {
                            vec![bin::gadget_type::Port {
                                ptype: 1,
                                ..Default::default()
                            }]
                        },
                        measurements: vec![bin::gadget_type::Measurement::default()],
                        correction_propagation: Some(zeros(0, 1)),
                        readout_propagation: Some(zeros(0, 1)),
                        logical_correction: Some(zeros(0, 0)),
                        physical_correction: Some(zeros(0, 1)),
                        ..Default::default()
                    }),
                    finished_checks: vec![jit::jit_gadget_type::Check {
                        base: Some(bin::check_model_type::Check::default()),
                        measurements: vec![jit::jit_gadget_type::PresentMeasurement::default()],
                    }],
                    errors: vec![jit::jit_gadget_type::Error {
                        base: Some(bin::error_model_type::Error {
                            probability: 0.1,
                            ..Default::default()
                        }),
                        finished_checks: vec![0],
                        ..Default::default()
                    }],
                    ..Default::default()
                })
                .collect(),
            program: (1..=gadget_count)
                .map(|gid| jit::JitInstruction {
                    gadget: Some(bin::Gadget {
                        gid,
                        gtype: if gid == 1 {
                            1
                        } else if gid == gadget_count {
                            3
                        } else {
                            2
                        },
                        connectors: if gid == 1 {
                            vec![]
                        } else {
                            vec![bin::gadget::Connector { gid: gid - 1, port: 0 }]
                        },
                        ..Default::default()
                    }),
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        }
    }

    #[cfg(feature = "relay-bp")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn future_inputs_progress_while_graph_slots_are_full() {
        for coordinator in ["window", "monolithic"] {
            for workers in [1, 2] {
                for lead in [None, Some(0.002)] {
                    check_future_context_capacity(coordinator, lead, false, workers).await;
                }
            }
        }
    }

    #[cfg(feature = "relay-bp")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn reset_cancels_ready_work_waiting_for_graph_slots() {
        for coordinator in ["window", "monolithic"] {
            check_future_context_capacity(coordinator, None, true, 1).await;
        }
    }

    #[cfg(feature = "relay-bp")]
    #[allow(
        clippy::too_many_lines,
        reason = "Keep the shared saturation, cancellation, and reset scenario together."
    )]
    async fn check_future_context_capacity(
        coordinator_name: &str,
        registration_lead_seconds: Option<f64>,
        cancel: bool,
        workers: u32,
    ) {
        use crate::coordinator::{CoordinatorClient, DynCoordinator};
        use crate::server::ServerConfigs;
        use clap::Parser;
        use std::time::Duration;

        const GADGETS: u64 = 65;
        let library = future_context_library(GADGETS);
        let decoder_config = serde_json::json!({"parallel": workers}).to_string();
        let coordinator_config = if coordinator_name == "window" {
            serde_json::json!({"buffer_radius": 128, "lookahead_radius": 0, "persistent_decoder": false})
        } else {
            serde_json::json!({"persistent_decoder": false})
        };
        let coordinator_config = coordinator_config.to_string();
        let config = ServerConfigs::try_parse_from([
            "server",
            "--decoder",
            "black-box-relay-bp",
            "--decoder-config",
            &decoder_config,
            "--coordinator",
            coordinator_name,
            "--coordinator-config",
            &coordinator_config,
            "--controller",
            "jit",
        ])
        .unwrap();
        let server = config.build_local().await;
        server.jit_controller().unwrap().load_library(library.clone()).await.unwrap();
        let CoordinatorClient::Local(coordinator) = server.coordinator_client() else {
            panic!("expected a local coordinator");
        };
        let (slots, decoder) = match &coordinator {
            DynCoordinator::Window(window) => (&window.decoding_slots, &window.decoder),
            DynCoordinator::Monolithic(monolithic) => (&monolithic.decoding_slots, &monolithic.decoder),
            _ => panic!("expected a decoding coordinator"),
        };
        let capacity = 2 * workers;
        assert_eq!(slots.available_permits(), usize::try_from(capacity).unwrap());
        let graph_slot = slots.acquire_many(capacity).await.unwrap();
        let endpoint =
            tonic::transport::Endpoint::from_shared(server.bind_grpc(([127, 0, 0, 1], 0).into()).await.unwrap()).unwrap();
        let mut client = JitDecoderClient {
            client: None,
            controller: crate::controller::ControllerClient::remote(endpoint),
            jit_library: library,
            measurement_ranges: vec![],
            expected_gid_to_index: Arc::new(HashMap::new()),
            delay_schedule: if registration_lead_seconds.is_some() {
                (1..=GADGETS)
                    .map(|gid| DelayBatch {
                        cumulative_count: usize::try_from(gid).unwrap(),
                        delay_ns: gid * 1_000_000,
                    })
                    .collect()
            } else {
                vec![]
            },
            last_latency_secs: 0.0,
            registration_lead_seconds,
            strict_timing: true,
            instruction_completions: vec![],
        };
        client.initialize().await.unwrap();
        let sample = ErrorSet {
            measurements: bit_vector::from_sparse_indices(GADGETS, &[GADGETS - 1]),
            loss_mask: None,
            errors: vec![],
            shot: None,
        };
        let decoding = tokio::spawn(async move {
            let result = client.decode(&sample).await;
            (client, sample, result)
        });
        let supplied = tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                let supplied = match &coordinator {
                    DynCoordinator::Window(window) => window
                        .gadgets
                        .read()
                        .await
                        .get(&GADGETS)
                        .is_some_and(|gadget| gadget.outcomes.borrow().is_some()),
                    DynCoordinator::Monolithic(monolithic) => {
                        server.jit_controller().unwrap().compiler.contains_gid(GADGETS).await
                            && monolithic.gadgets.read().await.is_empty()
                    }
                    _ => unreachable!(),
                };
                if supplied {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await;
        supplied.expect("occupied graph slots must not prevent publishing future inputs");
        let crate::decoder::DynDecoder::Native(decoder) = decoder else {
            panic!("expected a native decoder");
        };
        assert_eq!(
            *decoder.in_flight().borrow(),
            0,
            "graph saturation must defer backend construction"
        );
        assert!(!decoding.is_finished());
        if cancel {
            tokio::time::timeout(
                Duration::from_secs(10),
                server.jit_controller().unwrap().reset(coordinator::ResetRequest::default()),
            )
            .await
            .unwrap()
            .unwrap();
        }
        drop(graph_slot);
        let (mut client, sample, result) = tokio::time::timeout(Duration::from_secs(10), decoding)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(slots.available_permits(), usize::try_from(capacity).unwrap());
        if cancel {
            assert!(result.is_err());
        } else {
            assert!(result.is_ok());
        }
        client.reset().await.unwrap();
        let repeated = tokio::time::timeout(Duration::from_secs(10), client.decode(&sample))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            repeated.iter().map(|readout| readout.gid).collect::<Vec<_>>(),
            (1..=GADGETS).collect::<Vec<_>>()
        );
        assert_eq!(repeated.iter().map(|readout| readout.correction_count).sum::<u64>(), 1);
        if let Ok(readouts) = result {
            assert_eq!(repeated, readouts);
        }
        server.shutdown().await.unwrap();
    }

    #[test]
    fn registration_timing_requires_strict_finite_nonnegative_lead() {
        for (strict_timing, lead, valid) in [
            (false, None, true),
            (true, None, true),
            (true, Some(0.0), true),
            (true, Some(2.0), true),
            (false, Some(1.0), false),
            (true, Some(-1.0), false),
            (true, Some(f64::INFINITY), false),
            (true, Some(f64::NAN), false),
        ] {
            let mut config: JitStaticSimulatorConfig = serde_json::from_value(serde_json::json!({
                "filepath": "unused",
                "jit_library_filepath": "unused",
                "strict_timing": strict_timing,
            }))
            .unwrap();
            config.registration_lead_seconds = lead;
            assert_eq!(config.validate_registration_timing().is_ok(), valid);
        }
    }

    #[test]
    fn submission_dependencies_accept_forward_references_but_reject_cycles_and_unknown_ids() {
        let mut library = jit::JitLibrary {
            program: [3, 1, 2]
                .into_iter()
                .map(|gid| jit::JitInstruction {
                    gadget: Some(crate::bin::Gadget {
                        gid,
                        connectors: if gid == 1 {
                            vec![]
                        } else {
                            vec![crate::bin::gadget::Connector { gid: gid - 1, port: 0 }]
                        },
                        ..Default::default()
                    }),
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        };
        let indices = HashMap::from([(3, 0), (1, 1), (2, 2)]);
        validate_submission_dependencies(&library, &indices).unwrap();
        library.program[1]
            .gadget
            .as_mut()
            .unwrap()
            .connectors
            .push(crate::bin::gadget::Connector { gid: 3, port: 0 });
        assert_eq!(
            validate_submission_dependencies(&library, &indices).unwrap_err().code(),
            tonic::Code::InvalidArgument
        );
        library.program[1].gadget.as_mut().unwrap().connectors[0].gid = 99;
        assert_eq!(
            validate_submission_dependencies(&library, &indices).unwrap_err().code(),
            tonic::Code::InvalidArgument
        );
    }
}
