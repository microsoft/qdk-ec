//! Bounded dataflow decoding of immutable programs, streamed in every shot.
//!
//! The program is a static library, either a file named by `program`, which
//! need not fit in memory, or one loaded with `load_library`. Each reset
//! starts a shot that plans the program as it reads it (see [`stream`]);
//! inputs arrive through [`CompiledWindowCoordinator::ingest`], and every
//! gadget's readouts through [`CompiledWindowCoordinator::subscribe_readouts`]
//! as its frame finishes.
//!
//! This coordinator owns each gadget's errors exactly once. Its decoder window
//! contains their complete check support; incoming future errors are projected
//! onto that window. Earlier touching corrections are immutable dependencies.
//! Frames are published only after every input frame and owned correction exists.

use crate::coordinator::{self, coordinator_server::Coordinator};
use crate::decoder::DynDecoder;
use crate::misc::validation::validate_outcomes;
use crate::{bin, util::BitVector};
use serde::{Deserialize, Serialize};
use std::sync::{Arc, Mutex};
#[cfg(feature = "cli")]
use structdoc::StructDoc;
use tonic::{Request, Response, Status};

mod executor;
mod frame;
mod plan;
mod runtime;
mod stream;
mod tasks;
pub use stream::StreamedReadouts;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[cfg_attr(feature = "cli", derive(StructDoc))]
pub struct CompiledWindowConfig {
    /// CPU workers for syndrome, window and frame computation; 0 selects the
    /// topology plan's frontend size (see `deq-runtime-cli thread-plan`).
    pub worker_threads: usize,
    /// CPUs for those workers, the dataflow owner, and the planner: `"auto"`
    /// (the topology plan's frontend CPUs), `"inherit"` (the creating thread's
    /// affinity), or a CPU list such as `"0-7"`. With at least two more CPUs
    /// than workers and owner, the planner gets the remainder.
    pub cpus: String,
    /// How idle workers and the dataflow owner wait: `"spin"` polls on their
    /// CPUs, avoiding OS wakeup and CPU idle-state exit latency; `"park"`
    /// sleeps; `"auto"` spins only when pinned to enough CPUs for every worker
    /// and the owner.
    pub wait: String,
    /// Maximum dataflow tasks per CPU batch.
    pub batch_size: usize,
    /// Reject programs exceeding this number of distinct decoder templates.
    pub max_templates: usize,
    /// A static library (`.deq.bin`, optionally gzip-compressed) to read on
    /// every shot instead of loading one; it need not fit in memory.
    pub program: Option<String>,
    /// Maximum distance, in gadgets, of any reference between gadgets; check
    /// and error models must follow their gadget within it, as static
    /// compilation and `generate_large_jit.py --static` write them.
    pub lookahead: usize,
    /// Planned gadgets kept in flight (a power of two above eight lookaheads);
    /// a loaded library uses no more than it needs.
    pub slots: usize,
    /// Measurement ring capacity in bits (a power of two); a loaded library
    /// uses no more than it needs.
    pub ring_bits: usize,
    /// Gadgets planned before a reset returns.
    pub prefill: usize,
}

impl Default for CompiledWindowConfig {
    fn default() -> Self {
        Self {
            worker_threads: 0,
            cpus: "auto".into(),
            wait: "auto".into(),
            batch_size: 8,
            max_templates: 2048,
            program: None,
            lookahead: 4096,
            slots: 1 << 17,
            ring_bits: 1 << 31,
            prefill: 16384,
        }
    }
}

pub struct CompiledWindowCoordinator {
    config: CompiledWindowConfig,
    decoder: DynDecoder,
    pool: Arc<executor::Executor>,
    owner_cpus: Option<Vec<usize>>,
    planner_cpus: Option<Vec<usize>>,
    spin: bool,
    lifecycle: tokio::sync::Mutex<()>,
    /// The shot configuration, once the program is known, and its gadget count if loaded.
    program: Mutex<Option<(Arc<stream::StreamConfig>, Option<usize>)>>,
    templates: stream::TemplateCache,
    shot: Mutex<Option<Arc<stream::StreamedShot>>>,
}

impl CompiledWindowCoordinator {
    /// Construct an immutable-program coordinator.
    ///
    /// # Panics
    /// Panics for unsupported configuration or if its CPU pool cannot start.
    #[must_use]
    pub fn new(value: serde_json::Value, decoder: DynDecoder) -> Self {
        let mut config: CompiledWindowConfig = serde_json::from_value(value).expect("invalid compiled-window configuration");
        let plan = crate::misc::topology::default_plan();
        if config.worker_threads == 0 {
            config.worker_threads = plan.as_ref().map_or_else(
                |_| std::thread::available_parallelism().map_or(1, |count| count.get().div_ceil(2)),
                |plan| plan.compiled_worker_threads,
            );
        }
        let cpus: Option<Vec<usize>> = match config.cpus.as_str() {
            "inherit" => None,
            "auto" => plan.ok().map(|plan| plan.frontend_cpus),
            list => Some(crate::misc::topology::parse_cpus(list).expect("invalid compiled-window CPU list")),
        };
        assert!(
            config.worker_threads > 0 && config.worker_threads <= 1024,
            "invalid compiled worker count"
        );
        assert!(
            config.batch_size > 0 && config.batch_size <= 256,
            "invalid compiled batch size"
        );
        assert!(config.max_templates > 0, "compiled template limit must be positive");
        let spin = match config.wait.as_str() {
            "spin" => true,
            "park" => false,
            "auto" => cpus.as_ref().is_some_and(|cpus| cpus.len() > config.worker_threads),
            other => panic!("unknown compiled-window wait policy {other:?}"),
        };
        config.wait = if spin { "spin" } else { "park" }.into();
        config.cpus = cpus
            .as_deref()
            .map_or_else(|| "inherit".into(), crate::misc::topology::format_cpus);
        // The planner does not spin; with enough CPUs it gets those beyond
        // the owner and workers.
        let spinners = config.worker_threads + 1;
        let (owner_cpus, planner_cpus) = match &cpus {
            Some(cpus) if cpus.len() >= spinners + 2 => (Some(cpus[..spinners].to_vec()), Some(cpus[spinners..].to_vec())),
            cpus => (cpus.clone(), cpus.clone()),
        };
        let pool = executor::Executor::new(config.worker_threads, owner_cpus.clone(), spin)
            .expect("cannot create compiled CPU pool");
        let mut coordinator = Self {
            config,
            decoder,
            pool: Arc::new(pool),
            owner_cpus,
            planner_cpus,
            spin,
            lifecycle: tokio::sync::Mutex::new(()),
            program: Mutex::new(None),
            templates: stream::TemplateCache::default(),
            shot: Mutex::new(None),
        };
        if let Some(path) = coordinator.config.program.clone() {
            let config = coordinator.shot_config(
                stream::ProgramSource::File(path.into()),
                coordinator.config.lookahead,
                coordinator.config.slots,
                coordinator.config.ring_bits,
            );
            *coordinator.program.get_mut().unwrap() = Some((config, None));
        }
        coordinator
    }

    fn shot_config(
        &self,
        source: stream::ProgramSource,
        lookahead: usize,
        slots: usize,
        ring_bits: usize,
    ) -> Arc<stream::StreamConfig> {
        Arc::new(stream::StreamConfig {
            source,
            lookahead,
            slots,
            ring_bits,
            worker_threads: self.config.worker_threads,
            batch_size: self.config.batch_size,
            max_templates: self.config.max_templates,
            prefill: self.config.prefill,
            owner_cpus: self.owner_cpus.clone(),
            planner_cpus: self.planner_cpus.clone(),
            spin: self.spin,
        })
    }

    /// Whether the coordinator reads its program from the `program` file.
    #[must_use]
    pub fn owns_program(&self) -> bool {
        self.config.program.is_some()
    }

    /// The `program` file, if any.
    #[must_use]
    pub fn program_file(&self) -> Option<std::path::PathBuf> {
        self.config.program.as_ref().map(std::path::PathBuf::from)
    }

    /// CPUs the planner uses, beyond those of the owner and workers.
    #[must_use]
    pub fn planner_cpus(&self) -> Option<Vec<usize>> {
        self.planner_cpus.clone()
    }

    /// Take the current shot's readouts: one message per gadget as its frame
    /// finishes, ending with the shot, after an `Err` if it failed.
    ///
    /// The subscriber must keep up: a full readout queue fails the shot.
    ///
    /// # Errors
    /// Fails before a reset has started a shot, or if its readouts were already taken.
    pub fn subscribe_readouts(&self) -> Result<std::sync::mpsc::Receiver<StreamedReadouts>, Status> {
        self.shot
            .lock()
            .unwrap()
            .as_ref()
            .ok_or_else(|| Status::failed_precondition("reset starts each shot"))?
            .take_readouts()
            .ok_or_else(|| Status::failed_precondition("the shot's readouts are already subscribed"))
    }

    async fn stop_shot(&self) {
        let shot = self.shot.lock().unwrap().take();
        if let Some(shot) = shot {
            let _ = tokio::task::spawn_blocking(move || shot.stop()).await;
        }
    }

    async fn start_shot(&self, config: &Arc<stream::StreamConfig>) -> Result<(), Status> {
        self.stop_shot().await;
        let shot = Arc::new(
            stream::StreamedShot::start(config, &self.pool, &self.decoder, &self.templates)
                .map_err(Status::invalid_argument)?,
        );
        let prefill = config.prefill;
        let ready = Arc::clone(&shot);
        tokio::task::spawn_blocking(move || ready.wait_ready(prefill))
            .await
            .map_err(|error| Status::internal(error.to_string()))?
            .map_err(Status::invalid_argument)?;
        *self.shot.lock().unwrap() = Some(shot);
        Ok(())
    }

    /// Queue the next measurements of the current shot without waiting for decoding.
    ///
    /// `through`, when given, is the number of gadgets these and all previous
    /// measurements complete; otherwise every gadget they complete, including
    /// following measurement-free gadgets, is released. Readouts arrive
    /// through [`Self::subscribe_readouts`], so the result is always empty.
    ///
    /// # Errors
    /// Rejects unsupported features, a missing shot, or one that has ended;
    /// inconsistent measurement counts fail the shot.
    pub async fn ingest(
        &self,
        request: coordinator::Outcomes,
        through: Option<usize>,
    ) -> Result<Vec<coordinator::Readouts>, Status> {
        if request.loss_mask.is_some() || !request.modifiers.is_empty() {
            return Err(Status::invalid_argument(
                "compiled-window does not support losses or probability updates",
            ));
        }
        let outcomes: BitVector = request.outcomes.ok_or_else(|| Status::invalid_argument("missing outcomes"))?;
        validate_outcomes(&outcomes, None, outcomes.size).map_err(Status::invalid_argument)?;
        let shot = self
            .shot
            .lock()
            .unwrap()
            .clone()
            .ok_or_else(|| Status::failed_precondition("reset starts each shot"))?;
        shot.ingest(through, outcomes, request.decoder_seed)
            .await
            .map_err(Status::aborted)?;
        Ok(vec![])
    }

    pub async fn cancel_pending(&self) {
        self.stop_shot().await;
    }
}

#[tonic::async_trait]
impl Coordinator for CompiledWindowCoordinator {
    async fn load_library(&self, request: Request<bin::Library>) -> Result<Response<()>, Status> {
        if self.owns_program() {
            return Err(Status::failed_precondition(
                "compiled-window reads its program from `program` and cannot also load a library",
            ));
        }
        let _lifecycle = self.lifecycle.lock().await;
        if self.program.lock().unwrap().is_some() {
            return Err(Status::already_exists(
                "compiled program is immutable; create a new coordinator to replace it",
            ));
        }
        let source = stream::ProgramSource::Library(Arc::new(request.into_inner()));
        let lookahead = self.config.lookahead;
        let maximum = self.config.max_templates;
        let templates = Arc::clone(&self.templates);
        let planned = source.clone();
        let size = tokio::task::spawn_blocking(move || stream::plan_program(&planned, lookahead, maximum, &templates))
            .await
            .map_err(|error| Status::internal(format!("compiled preparation failed: {error}")))?
            .map_err(Status::invalid_argument)?;
        let templates: Vec<_> = self.templates.lock().unwrap().values().cloned().collect();
        for template in templates {
            if template.hid.get().is_none() {
                let loaded = self.decoder.load_hypergraph(template.graph.graph().clone()).await?;
                let _ = template.hid.set(loaded.hid);
            }
        }
        let lookahead = lookahead.min(size.gadgets.max(1));
        let slots = (8 * lookahead + 1)
            .max(size.gadgets + 1)
            .next_power_of_two()
            .min(self.config.slots);
        let ring_bits = (size.measurements + 4 * lookahead + 72)
            .next_power_of_two()
            .clamp(64, self.config.ring_bits);
        let config = self.shot_config(source, lookahead, slots, ring_bits);
        *self.program.lock().unwrap() = Some((config, Some(size.gadgets)));
        Ok(Response::new(()))
    }

    async fn reset(&self, request: Request<coordinator::ResetRequest>) -> Result<Response<()>, Status> {
        let flags = request.into_inner();
        if flags.reset_library || flags.reset_decoder_service {
            return Err(Status::invalid_argument(
                "compiled reset retains its immutable library and decoder templates",
            ));
        }
        let _lifecycle = self.lifecycle.lock().await;
        let config = self.program.lock().unwrap().as_ref().map(|(config, _)| Arc::clone(config));
        match config {
            Some(config) => self.start_shot(&config).await?,
            None => self.stop_shot().await,
        }
        Ok(Response::new(()))
    }

    async fn execute(&self, _: Request<bin::Instruction>) -> Result<Response<coordinator::ExecuteResponse>, Status> {
        Err(Status::unimplemented(
            "compiled-window requires a complete library and local static-controller ingestion",
        ))
    }

    async fn decode(&self, _: Request<coordinator::Outcomes>) -> Result<Response<coordinator::Readouts>, Status> {
        Err(Status::unimplemented(
            "compiled-window uses bulk local static-controller ingestion",
        ))
    }

    async fn unload(&self, _: Request<coordinator::UnloadLibrary>) -> Result<Response<()>, Status> {
        Err(Status::unimplemented(
            "compiled programs are immutable until coordinator destruction",
        ))
    }

    async fn get_memory_stats(&self, _: Request<()>) -> Result<Response<coordinator::MemoryStats>, Status> {
        let count = self
            .program
            .lock()
            .unwrap()
            .as_ref()
            .and_then(|(_, gadgets)| *gadgets)
            .map_or(0, |gadgets| u64::try_from(gadgets).unwrap());
        Ok(Response::new(coordinator::MemoryStats {
            automatic_collection: false,
            persistent_decoder: true,
            gadgets: count,
            check_models: count,
            error_models: count,
            frame_gadgets: count,
            ..Default::default()
        }))
    }
}

#[cfg(all(test, feature = "mwpm"))]
pub(crate) mod tests;
