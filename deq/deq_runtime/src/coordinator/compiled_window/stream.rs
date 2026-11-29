//! The compiled-window dataflow, which streams every program it decodes.
//!
//! Each shot reads its program, a static library from a file (`.deq.bin`,
//! optionally gzip-compressed) or one loaded in memory, one instruction at a
//! time:
//!
//! - a planner thread resolves every reference within a lookahead of `H`
//!   gadgets, finalizing check and error plans `H` gadgets behind its reading
//!   position and windows `2H` behind; references reaching further fail
//!   explicitly rather than producing a truncated window;
//! - an owner thread registers planned gadgets into fixed-capacity rings,
//!   writes the measurements from [`StreamedShot::ingest`] into a bit ring as
//!   space frees up, releases syndrome, window, and frame tasks to the workers
//!   as their inputs arrive, streams each gadget's readouts to the shot's
//!   subscriber as its frame finishes, and retires gadgets once every possible
//!   reader has finished.
//!
//! Memory therefore depends on the lookahead and the decoding backlog, not on
//! the program length; rings for a loaded library are sized to it.

use super::executor::Executor;
use super::frame::FrameType;
use super::plan::{
    CheckPlan, CheckType, ErrorLimits, ErrorPattern, ErrorPlan, FRAME, FrameInput, GadgetPlan, SYNDROME, Template, WINDOW,
    WindowKey, WindowPlan, compile_check_type, error_limits, template,
};
use super::runtime::{Correction, Frame, Syndrome, publish_bits, readout_bits};
use super::tasks::{self, GadgetView, Store};
use crate::decoder::DynDecoder;
use crate::misc::bit_vector;
use crate::misc::program_stream::ProgramStream;
use crate::util::BitVector;
use crate::{bin, coordinator};
use hashbrown::HashMap;
use prost::Message;
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use tonic::Status;

const EXTERNAL_CHECK_MODEL: u64 = u64::MAX - 2;

/// Where each shot reads its program from.
#[derive(Clone, Debug)]
pub(super) enum ProgramSource {
    File(PathBuf),
    Library(Arc<bin::Library>),
}

/// A program's types and its instructions in order.
enum Reader {
    File(ProgramStream),
    Library { library: Arc<bin::Library>, next: usize },
}

impl Reader {
    fn open(source: &ProgramSource) -> Result<Self, String> {
        Ok(match source {
            ProgramSource::File(path) => Self::File(ProgramStream::open(path)?),
            ProgramSource::Library(library) => Self::Library {
                library: Arc::clone(library),
                next: 0,
            },
        })
    }

    fn gadget_types(&self) -> &[bin::GadgetType] {
        match self {
            Self::File(stream) => &stream.gadget_types,
            Self::Library { library, .. } => &library.gadget_types,
        }
    }

    fn port_types(&self) -> &[bin::PortType] {
        match self {
            Self::File(stream) => &stream.port_types,
            Self::Library { library, .. } => &library.port_types,
        }
    }

    fn check_types(&self) -> &[bin::CheckModelType] {
        match self {
            Self::File(stream) => &stream.check_types,
            Self::Library { library, .. } => &library.check_model_types,
        }
    }

    fn error_types(&self) -> &[bin::ErrorModelType] {
        match self {
            Self::File(stream) => &stream.error_types,
            Self::Library { library, .. } => &library.error_model_types,
        }
    }

    fn next_instruction(&mut self) -> Result<Option<bin::instruction::Create>, String> {
        match self {
            Self::File(stream) => stream.next_instruction(),
            Self::Library { library, next } => {
                let Some(instruction) = library.program.get(*next) else {
                    return Ok(None);
                };
                *next += 1;
                instruction
                    .create
                    .clone()
                    .map(Some)
                    .ok_or_else(|| "empty program instruction".to_string())
            }
        }
    }
}

/// Limits and placement of a shot.
#[derive(Clone, Debug)]
pub(super) struct StreamConfig {
    /// The program; check and error models must follow their gadget within
    /// the lookahead.
    pub source: ProgramSource,
    /// Maximum distance, in gadgets, of any reference between gadgets.
    pub lookahead: usize,
    /// Gadgets planned ahead of execution and kept for late readers (power of two).
    pub slots: usize,
    /// Measurement-bit ring capacity (power of two, at least 64).
    pub ring_bits: usize,
    pub worker_threads: usize,
    pub batch_size: usize,
    pub max_templates: usize,
    /// Planned gadgets registered before a shot is ready for input.
    pub prefill: usize,
    /// CPUs of the owner; the workers share them.
    pub owner_cpus: Option<Vec<usize>>,
    /// CPUs of the planner thread.
    pub planner_cpus: Option<Vec<usize>>,
    /// Whether the owner spins while idle instead of parking.
    pub spin: bool,
}

/// One frame's logical readouts, or the error that ended the shot.
pub type StreamedReadouts = Result<coordinator::Readouts, String>;

/// Bounded queue of finished readouts awaiting the subscriber.
const READOUT_QUEUE: usize = 1 << 16;

/// Internal counters of one shot, logged when it ends.
#[derive(Default)]
struct ShotStats {
    gadgets: usize,
    measurements: usize,
    readouts: u64,
    decoded_windows: u64,
    corrections: u64,
    max_pending_tasks: usize,
}

// ---------------------------------------------------------------------------
// Planner

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Prerequisite {
    Input(usize),
    Task(usize),
}

/// One gadget's finalized plan and task prerequisites.
pub(super) struct Entry {
    gid: usize,
    gadget: Arc<GadgetPlan>,
    check: Arc<CheckPlan>,
    error: Arc<ErrorPlan>,
    window: Option<WindowPlan>,
    /// Prerequisites of the syndrome, window, and frame tasks; `None` when the task does not exist.
    prerequisites: [Option<Vec<Prerequisite>>; 3],
}

struct Record {
    kind: Arc<bin::GadgetType>,
    gadget: Arc<GadgetPlan>,
    outputs: Vec<Option<usize>>,
    check_source: Option<bin::CheckModel>,
    error_source: Option<bin::ErrorModel>,
    check: Option<Arc<CheckPlan>>,
    error: Option<Arc<ErrorPlan>>,
    incident: Vec<usize>,
}

pub(super) type TemplateCache = Arc<Mutex<HashMap<WindowKey, Arc<Template>>>>;

struct Planner {
    lookahead: usize,
    max_templates: usize,
    gadget_types: HashMap<u64, Arc<bin::GadgetType>>,
    port_bits: HashMap<u64, usize>,
    check_types: HashMap<u64, bin::CheckModelType>,
    error_types: HashMap<u64, Arc<bin::ErrorModelType>>,
    compiled_checks: HashMap<u64, Arc<CheckType>>,
    error_limits: HashMap<u64, ErrorLimits>,
    frames: HashMap<(u64, Vec<u8>), Arc<FrameType>>,
    templates: TemplateCache,
    records: VecDeque<Record>,
    base: usize,
    checked: usize,
    windowed: usize,
    measurements: usize,
}

fn absolute(id: u64) -> Result<usize, String> {
    usize::try_from(id)
        .ok()
        .and_then(|id| id.checked_sub(1))
        .ok_or_else(|| format!("invalid absolute ID {id}"))
}

impl Planner {
    fn new(stream: &Reader, lookahead: usize, max_templates: usize, templates: TemplateCache) -> Result<Self, String> {
        let mut planner = Self {
            lookahead,
            max_templates,
            gadget_types: HashMap::new(),
            port_bits: HashMap::new(),
            check_types: HashMap::new(),
            error_types: HashMap::new(),
            compiled_checks: HashMap::new(),
            error_limits: HashMap::new(),
            frames: HashMap::new(),
            templates,
            records: VecDeque::new(),
            base: 0,
            checked: 0,
            windowed: 0,
            measurements: 0,
        };
        for kind in stream.gadget_types() {
            if kind.loss_model.is_some() {
                return Err("compiled-window does not support loss models".into());
            }
            if planner.gadget_types.insert(kind.gtype, Arc::new(kind.clone())).is_some() {
                return Err(format!("duplicate gadget type {}", kind.gtype));
            }
        }
        for kind in stream.port_types() {
            planner.port_bits.insert(kind.ptype, kind.observables.len());
        }
        for kind in stream.check_types() {
            planner
                .compiled_checks
                .insert(kind.ctype, compile_check_type(kind.ctype, kind)?);
            if planner.check_types.insert(kind.ctype, kind.clone()).is_some() {
                return Err(format!("duplicate check model type {}", kind.ctype));
            }
        }
        for kind in stream.error_types() {
            if kind
                .errors
                .iter()
                .any(|error| !error.probability.is_finite() || !(0.0..0.5).contains(&error.probability))
            {
                return Err("compiled-window requires fixed error probabilities in [0, 0.5)".into());
            }
            planner.error_limits.insert(kind.etype, error_limits(kind)?);
            if planner.error_types.insert(kind.etype, Arc::new(kind.clone())).is_some() {
                return Err(format!("duplicate error model type {}", kind.etype));
            }
        }
        Ok(planner)
    }

    fn count(&self) -> usize {
        self.base + self.records.len()
    }

    fn record(&self, gid: usize) -> Result<&Record, String> {
        if gid < self.base {
            return Err(format!(
                "gadget {} references gadget {}, which is beyond the lookahead of {}",
                self.windowed + 1,
                gid + 1,
                self.lookahead
            ));
        }
        self.records.get(gid - self.base).ok_or_else(|| {
            format!(
                "a reference to gadget {} reaches beyond the lookahead of {}",
                gid + 1,
                self.lookahead
            )
        })
    }

    fn record_mut(&mut self, gid: usize) -> Result<&mut Record, String> {
        if gid < self.base {
            return Err(format!("gadget {} is beyond the lookahead of {}", gid + 1, self.lookahead));
        }
        let base = self.base;
        let lookahead = self.lookahead;
        self.records
            .get_mut(gid - base)
            .ok_or_else(|| format!("gadget {} is beyond the lookahead of {lookahead}", gid + 1))
    }

    fn port_bits(&self, ptype: u64) -> Result<usize, String> {
        self.port_bits.get(&ptype).copied().ok_or_else(|| "unknown port type".into())
    }

    fn add_gadget(&mut self, gadget: bin::Gadget) -> Result<(), String> {
        let gid = self.count();
        if absolute(gadget.gid)? != gid {
            return Err("gadget instructions must have ascending dense IDs".into());
        }
        let kind = Arc::clone(
            self.gadget_types
                .get(&gadget.gtype)
                .ok_or_else(|| format!("unknown gadget type {}", gadget.gtype))?,
        );
        if gadget.connectors.len() != kind.inputs.len() {
            return Err("input port count mismatch".into());
        }
        let input_bits = kind
            .inputs
            .iter()
            .map(|port| self.port_bits(port.ptype))
            .collect::<Result<Vec<_>, _>>()?;
        let output_bits = kind
            .outputs
            .iter()
            .map(|port| self.port_bits(port.ptype))
            .collect::<Result<Vec<_>, _>>()?;
        let mut inputs = Vec::new();
        for (input, connector) in gadget.connectors.iter().enumerate() {
            let parent = absolute(connector.gid)?;
            if parent >= gid {
                return Err("compiled frames require topologically ordered input IDs".into());
            }
            let port = usize::try_from(connector.port).map_err(|_| "port exceeds usize")?;
            if parent < self.checked {
                return Err(format!(
                    "gadget {} consumes an output of gadget {}, more than the lookahead of {} earlier",
                    gid + 1,
                    parent + 1,
                    self.lookahead
                ));
            }
            let parent_kind = Arc::clone(&self.record(parent)?.kind);
            if parent_kind.outputs.get(port).map(|item| item.ptype) != Some(kind.inputs[input].ptype) {
                return Err("connected port types do not match".into());
            }
            let offset = parent_kind.outputs[..port]
                .iter()
                .map(|item| self.port_bits(item.ptype))
                .sum::<Result<usize, _>>()?;
            if self.record_mut(parent)?.outputs[port].replace(gid).is_some() {
                return Err("output port connected twice".into());
            }
            inputs.push(FrameInput {
                gid: parent,
                offset,
                bits: input_bits[input],
            });
        }
        let mut normalized = gadget.modifier.clone().unwrap_or_default();
        let mut remote_readouts = Vec::new();
        if let Some(remote) = &mut normalized.remote_conditional_correction {
            for readout in &remote.remote_readouts {
                let parent = absolute(readout.gid)?;
                let bit = usize::try_from(readout.readout_index).map_err(|_| "readout index exceeds usize")?;
                if parent >= gid || bit >= self.record(parent)?.kind.readouts.len() {
                    return Err("remote readout must reference an earlier valid readout".into());
                }
                remote_readouts.push((parent, bit));
            }
            for readout in &mut remote.remote_readouts {
                readout.gid = 0;
                readout.readout_index = 0;
            }
        }
        let key = (gadget.gtype, normalized.encode_to_vec());
        let frame = if let Some(frame) = self.frames.get(&key) {
            Arc::clone(frame)
        } else {
            let frame = Arc::new(FrameType::compile(
                &kind,
                gadget.modifier.as_ref(),
                input_bits.iter().sum(),
                output_bits.iter().sum(),
            )?);
            self.frames.insert(key, Arc::clone(&frame));
            frame
        };
        let measurements = kind.measurements.len();
        let record = Record {
            gadget: Arc::new(GadgetPlan {
                frame,
                inputs,
                remote_readouts,
                measurement_start: self.measurements,
                measurements,
            }),
            outputs: vec![None; kind.outputs.len()],
            check_source: None,
            error_source: None,
            check: None,
            error: None,
            incident: Vec::new(),
            kind: Arc::clone(&kind),
        };
        self.measurements = self
            .measurements
            .checked_add(measurements)
            .ok_or("measurement count overflow")?;
        self.records.push_back(record);
        Ok(())
    }

    fn add_check(&mut self, model: bin::CheckModel) -> Result<(), String> {
        let gid = absolute(model.cid)?;
        if model.gid != model.cid {
            return Err("compiled-window requires exactly one check model with cid=gid".into());
        }
        if model.error_model_count.unwrap_or(1) != 1 {
            return Err("compiled-window requires one error model per gadget".into());
        }
        let record = self.record_mut(gid)?;
        if record.check_source.replace(model).is_some() {
            return Err("duplicate check model".into());
        }
        Ok(())
    }

    fn add_error(&mut self, model: bin::ErrorModel) -> Result<(), String> {
        let gid = absolute(model.eid)?;
        if model.eid != model.cid {
            return Err("compiled-window requires exactly one error model with eid=cid".into());
        }
        if model
            .modifier
            .as_ref()
            .is_some_and(|modifier| modifier.probability_modifier.is_some())
        {
            return Err("compiled-window does not support probability modifiers".into());
        }
        let record = self.record_mut(gid)?;
        if record.error_source.replace(model).is_some() {
            return Err("duplicate error model".into());
        }
        Ok(())
    }

    fn hop(&self, gid: Option<usize>, port: Option<(bool, u64)>) -> Result<Option<usize>, String> {
        let Some(gid) = gid else { return Ok(None) };
        let (output, port) = port.ok_or("remote reference needs a port or absolute ID")?;
        let port = usize::try_from(port).map_err(|_| "port exceeds usize")?;
        let record = self.record(gid)?;
        if output {
            record
                .outputs
                .get(port)
                .copied()
                .ok_or_else(|| "remote output port is out of range".into())
        } else {
            record
                .gadget
                .inputs
                .get(port)
                .map(|input| Some(input.gid))
                .ok_or_else(|| "remote input port is out of range".into())
        }
    }

    #[allow(
        clippy::too_many_lines,
        reason = "Check and error binding mirror the finite compiler's single validation pass."
    )]
    fn finalize_models(&mut self, gid: usize) -> Result<(), String> {
        let record = self.record(gid)?;
        let check_source = record.check_source.clone().ok_or_else(|| {
            format!(
                "the check model of gadget {} did not arrive within the lookahead of {}",
                gid + 1,
                self.lookahead
            )
        })?;
        let error_source = record.error_source.clone().ok_or_else(|| {
            format!(
                "the error model of gadget {} did not arrive within the lookahead of {}",
                gid + 1,
                self.lookahead
            )
        })?;
        let measurement_start = record.gadget.measurement_start;
        let measurements = record.gadget.measurements;
        let gtype = record.kind.gtype;
        let kind = self.check_types.get(&check_source.ctype).ok_or("unknown check type")?;
        if kind.gtype != 0 && kind.gtype != gtype {
            return Err("check/gadget type mismatch".into());
        }
        let remotes =
            crate::misc::validation::apply_check_model_reroutes(&kind.remote_gadgets, check_source.modifier.as_ref())?;
        let mut resolved = Vec::new();
        let mut bases = vec![measurement_start];
        let mut lengths = vec![measurements];
        for (position, remote) in remotes.iter().enumerate() {
            let value = if let Some(remote) = remote {
                let target = if let Some(absolute_gid) = remote.absolute_gid {
                    Some(absolute(absolute_gid)?)
                } else {
                    let previous = if let Some(previous) = remote.previous_remote_gadget {
                        let previous = usize::try_from(previous).map_err(|_| "remote predecessor overflow")?;
                        if previous >= position {
                            return Err("remote paths must refer to earlier path entries".into());
                        }
                        resolved[previous]
                    } else {
                        Some(gid)
                    };
                    let port = remote.port.map(|value| match value {
                        bin::check_model_type::remote_gadget::Port::Input(port) => (false, port),
                        bin::check_model_type::remote_gadget::Port::Output(port) => (true, port),
                    });
                    self.hop(previous, port)?
                };
                if let Some(target) = target {
                    let bias = usize::try_from(remote.measurement_bias).map_err(|_| "measurement bias overflow")?;
                    let target_plan = &self.record(target)?.gadget;
                    if bias > target_plan.measurements {
                        return Err("measurement bias out of range".into());
                    }
                    bases.push(target_plan.measurement_start + bias);
                    lengths.push(target_plan.measurements - bias);
                } else {
                    bases.push(0);
                    lengths.push(0);
                }
                target
            } else {
                bases.push(0);
                lengths.push(0);
                None
            };
            resolved.push(value);
        }
        let compiled = Arc::clone(&self.compiled_checks[&check_source.ctype]);
        let mut last_input = gid;
        for &(source_index, measurement) in &compiled.source_limits {
            if measurement >= *lengths.get(source_index).ok_or("check remote index out of range")? {
                return Err("check references an unavailable measurement".into());
            }
            if source_index != 0 {
                last_input = last_input.max(resolved[source_index - 1].ok_or("unresolved check input")?);
            }
        }
        let check = Arc::new(CheckPlan {
            kind: compiled,
            bases,
            last_input,
        });
        let kind = Arc::clone(self.error_types.get(&error_source.etype).ok_or("unknown error type")?);
        if kind.ctype != 0 && kind.ctype != check_source.ctype {
            return Err("error/check type mismatch".into());
        }
        let modified =
            crate::misc::validation::apply_error_model_reroutes(&kind.remote_check_models, error_source.modifier.as_ref())?;
        let mut remotes: Vec<Option<(usize, usize)>> = Vec::new();
        for (position, remote) in modified.iter().enumerate() {
            let target = if let Some(remote) = remote {
                let target = if let Some(absolute_cid) = remote.absolute_cid {
                    if absolute_cid == EXTERNAL_CHECK_MODEL {
                        None
                    } else {
                        Some(absolute(absolute_cid)?)
                    }
                } else {
                    let previous = if let Some(previous) = remote.previous_remote_check_model {
                        let previous = usize::try_from(previous).map_err(|_| "remote predecessor overflow")?;
                        if previous >= position {
                            return Err("remote check paths must refer to earlier path entries".into());
                        }
                        remotes[previous].map(|value| value.0)
                    } else {
                        Some(gid)
                    };
                    let port = remote.port.map(|value| match value {
                        bin::error_model_type::remote_check_model::Port::Input(port) => (false, port),
                        bin::error_model_type::remote_check_model::Port::Output(port) => (true, port),
                    });
                    self.hop(previous, port)?
                };
                target.map(|target| (target, usize::try_from(remote.check_bias).unwrap()))
            } else {
                None
            };
            remotes.push(target);
        }
        let mut support = vec![gid];
        let limits = &self.error_limits[&kind.etype];
        let frame = &self.record(gid)?.gadget.frame;
        if limits.residual_bits > frame.output_bits || limits.readout_bits > frame.readouts.len() {
            return Err("error frame correction is out of range".into());
        }
        for &(remote, bit) in &limits.checks {
            let target = if let Some(remote) = remote {
                *remotes.get(remote).ok_or("remote error check is out of range")?
            } else {
                Some((gid, 0))
            };
            if let Some((target, bias)) = target {
                let target_ctype = if target == gid {
                    check_source.ctype
                } else {
                    self.record(target)?
                        .check_source
                        .as_ref()
                        .ok_or("an error references a check model that has not arrived within the lookahead")?
                        .ctype
                };
                if bias
                    .checked_add(bit)
                    .is_none_or(|bit| bit >= self.check_types[&target_ctype].checks.len())
                {
                    return Err("error references a check outside its type".into());
                }
                if !support.contains(&target) {
                    support.push(target);
                }
            }
        }
        support.sort_unstable();
        let has_errors = !kind.errors.is_empty();
        let error = Arc::new(ErrorPlan { kind, remotes, support });
        if has_errors {
            for &cid in &error.support {
                let windowed = self.windowed;
                let incident = &mut self.record_mut(cid)?.incident;
                if incident.iter().any(|&owner| owner < windowed) {
                    return Err(format!(
                        "an error of gadget {} touches a check of gadget {} after its window was planned; \
                         increase the lookahead of {}",
                        gid + 1,
                        cid + 1,
                        self.lookahead
                    ));
                }
                incident.push(gid);
            }
        }
        let record = self.record_mut(gid)?;
        record.check = Some(check);
        record.error = Some(error);
        record.check_source = None;
        record.error_source = None;
        Ok(())
    }

    fn finalize_window(&mut self, gid: usize) -> Result<Entry, String> {
        let record = self.record(gid)?;
        let check = Arc::clone(record.check.as_ref().ok_or("check plan missing")?);
        let error = Arc::clone(record.error.as_ref().ok_or("error plan missing")?);
        let gadget = Arc::clone(&record.gadget);
        let window = if error.kind.errors.is_empty() {
            None
        } else {
            let read_checks = error.support.clone();
            let mut owners = Vec::new();
            for &cid in &read_checks {
                owners.extend(self.record(cid)?.incident.iter().copied());
            }
            owners.sort_unstable();
            owners.dedup();
            let predecessors: Vec<_> = owners.iter().copied().filter(|&owner| owner < gid).collect();
            let mut patterns = Vec::new();
            for &owner in owners.iter().filter(|&&owner| owner >= gid) {
                let owner_error = self.record(owner)?.error.as_ref().ok_or("owner error plan missing")?;
                patterns.push(ErrorPattern {
                    etype: owner_error.kind.etype,
                    local: read_checks.binary_search(&owner).ok(),
                    remotes: owner_error
                        .remotes
                        .iter()
                        .map(|remote| {
                            remote.and_then(|(cid, bias)| read_checks.binary_search(&cid).ok().map(|index| (index, bias)))
                        })
                        .collect(),
                    owned: owner == gid,
                });
            }
            let mut check_ids = Vec::with_capacity(read_checks.len());
            let mut last_input = gid;
            for &cid in &read_checks {
                let plan = self.record(cid)?.check.as_ref().ok_or("check plan missing")?;
                check_ids.push(plan.kind.id);
                last_input = last_input.max(plan.last_input);
            }
            let key = WindowKey {
                checks: check_ids,
                errors: patterns,
            };
            let template = {
                let mut templates = self.templates.lock().unwrap();
                if let Some(template) = templates.get(&key) {
                    Arc::clone(template)
                } else {
                    if templates.len() == self.max_templates {
                        return Err("compiled decoder template limit exceeded".into());
                    }
                    let template = Arc::new(template(&key, &self.check_types, &self.error_types));
                    templates.insert(key, Arc::clone(&template));
                    template
                }
            };
            Some(WindowPlan {
                template,
                checks: read_checks,
                predecessors,
                last_input,
            })
        };
        let syndrome = (!check.kind.rows.is_empty()).then(|| vec![Prerequisite::Input(check.last_input)]);
        let window_prerequisites = match &window {
            None => None,
            Some(plan) => {
                let mut prerequisites = vec![Prerequisite::Input(plan.last_input)];
                for &cid in &plan.checks {
                    if !self
                        .record(cid)?
                        .check
                        .as_ref()
                        .ok_or("check plan missing")?
                        .kind
                        .rows
                        .is_empty()
                    {
                        prerequisites.push(Prerequisite::Task(cid * 3 + SYNDROME));
                    }
                }
                for &owner in &plan.predecessors {
                    let owner_error = self.record(owner)?.error.as_ref().ok_or("owner error plan missing")?;
                    if !owner_error.kind.errors.is_empty() {
                        prerequisites.push(Prerequisite::Task(owner * 3 + WINDOW));
                    }
                }
                Some(prerequisites)
            }
        };
        let mut frame = vec![Prerequisite::Input(gid)];
        frame.extend(gadget.inputs.iter().map(|input| Prerequisite::Task(input.gid * 3 + FRAME)));
        frame.extend(
            gadget
                .remote_readouts
                .iter()
                .map(|&(parent, _)| Prerequisite::Task(parent * 3 + FRAME)),
        );
        if window.is_some() {
            frame.push(Prerequisite::Task(gid * 3 + WINDOW));
        }
        Ok(Entry {
            gid,
            gadget,
            check,
            error,
            window,
            prerequisites: [syndrome, window_prerequisites, Some(frame)],
        })
    }

    /// Finalize what the lookahead allows; with `end`, finalize everything.
    fn advance(&mut self, end: bool, emit: &mut impl FnMut(Entry) -> Result<(), String>) -> Result<(), String> {
        let lookahead = self.lookahead;
        while self.checked < self.count() && (end || self.count() - self.checked > lookahead) {
            self.finalize_models(self.checked)?;
            self.checked += 1;
        }
        while self.windowed < self.checked && (end || self.checked - self.windowed > 2 * lookahead) {
            let entry = self.finalize_window(self.windowed)?;
            self.windowed += 1;
            emit(entry)?;
        }
        let keep_from = self.windowed.saturating_sub(3 * lookahead);
        while self.base < keep_from {
            self.records.pop_front();
            self.base += 1;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Epoch

pub(super) struct Live {
    entry: Entry,
    syndrome: OnceLock<Syndrome>,
    correction: OnceLock<Correction>,
    frame: OnceLock<Frame>,
}

impl GadgetView for Arc<Live> {
    fn gadget(&self) -> &GadgetPlan {
        &self.entry.gadget
    }

    fn check(&self) -> &CheckPlan {
        &self.entry.check
    }

    fn error(&self) -> &ErrorPlan {
        &self.entry.error
    }

    fn window(&self) -> Option<&WindowPlan> {
        self.entry.window.as_ref()
    }

    fn syndrome(&self) -> &OnceLock<Syndrome> {
        &self.syndrome
    }

    fn correction(&self) -> &OnceLock<Correction> {
        &self.correction
    }

    fn frame(&self) -> &OnceLock<Frame> {
        &self.frame
    }
}

struct StreamEpoch {
    slots: Box<[RwLock<Option<Arc<Live>>>]>,
    slot_mask: usize,
    raw: Box<[AtomicU8]>,
    raw_mask: usize,
    /// Per task kind: total worker nanoseconds and task count, when diagnosing.
    task_time: Option<[(AtomicU64, AtomicU64); 3]>,
}

impl Store for StreamEpoch {
    type View<'a> = Arc<Live>;

    fn view(&self, gid: usize) -> Result<Arc<Live>, Status> {
        match &*self.slots[gid & self.slot_mask].read().unwrap() {
            Some(live) if live.entry.gid == gid => Ok(Arc::clone(live)),
            _ => Err(Status::internal(format!("gadget {} is not live in the epoch", gid + 1))),
        }
    }

    fn raw_bit(&self, index: usize) -> bool {
        self.raw[(index >> 3) & self.raw_mask].load(Ordering::Relaxed) & (0x80 >> (index & 7)) != 0
    }

    #[cfg_attr(not(feature = "cli"), allow(unused_variables))]
    fn frame_ready(&self, gid: usize, frame: &Frame, readout_count: usize) {
        #[cfg(feature = "cli")]
        if let Some(mut trace) = crate::misc::fastrace::LatencySpan::new("compiled_readout") {
            trace.property("gid", (gid + 1).to_string());
            trace.property("input_gid", (frame.required_input + 1).to_string());
            trace.property("readout_count", readout_count.to_string());
            trace.event_at("ready", frame.ready);
        }
    }
}

impl StreamEpoch {
    fn publish(&self, start: usize, bits: &BitVector) {
        let ring_bits = self.raw.len() * 8;
        let local = start % ring_bits;
        let length = usize::try_from(bits.size).unwrap();
        if local + length <= ring_bits {
            publish_bits(&self.raw, local, bits);
        } else {
            let head = ring_bits - local;
            publish_bits(&self.raw, local, &bit_vector::slice(bits, 0, head));
            publish_bits(&self.raw, 0, &bit_vector::slice(bits, head, length - head));
        }
    }

    fn zero(&self, first_byte: usize, end_byte: usize) {
        for byte in first_byte..end_byte {
            self.raw[byte & self.raw_mask].store(0, Ordering::Relaxed);
        }
    }

    fn run(
        &self,
        task: usize,
        decoder: &DynDecoder,
        runtime: &tokio::runtime::Handle,
        seed: Option<u64>,
    ) -> Result<(), Status> {
        let started = self.task_time.as_ref().map(|_| std::time::Instant::now());
        let result = tasks::run(self, task, decoder, runtime, seed);
        if let (Some(times), Some(started)) = (&self.task_time, started) {
            let (nanoseconds, count) = &times[task % 3];
            nanoseconds.fetch_add(
                u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX),
                Ordering::Relaxed,
            );
            count.fetch_add(1, Ordering::Relaxed);
        }
        result
    }
}

impl Drop for StreamEpoch {
    fn drop(&mut self) {
        let Some(times) = &self.task_time else { return };
        if times.iter().all(|(_, count)| count.load(Ordering::Relaxed) == 0) {
            return;
        }
        let summary: Vec<String> = ["syndrome", "window", "frame"]
            .iter()
            .zip(times)
            .map(|(name, (nanoseconds, count))| {
                let count = count.load(Ordering::Relaxed);
                let total = nanoseconds.load(Ordering::Relaxed);
                format!(
                    "{name}: {count} tasks, {:?} total, {:?}/task",
                    std::time::Duration::from_nanos(total),
                    std::time::Duration::from_nanos(total / count.max(1))
                )
            })
            .collect();
        eprintln!("compiled epoch worker time: {}", summary.join("; "));
    }
}

/// State shared by one shot's threads.
struct Shared {
    cancelled: AtomicBool,
    error: Mutex<Option<String>>,
    registered: AtomicUsize,
    planned_all: AtomicBool,
    /// Set when the owner has stopped, after its last readout.
    finished: AtomicBool,
    /// The parking owner, woken by every event it waits for.
    owner: OnceLock<std::thread::Thread>,
    spin: bool,
}

impl Shared {
    fn fail(&self, error: String) {
        self.error.lock().unwrap().get_or_insert(error);
        self.cancelled.store(true, Ordering::Release);
        self.wake();
    }

    fn wake(&self) {
        if !self.spin
            && let Some(owner) = self.owner.get()
        {
            owner.unpark();
        }
    }
}

/// Measurements following the previous input; `through`, when given, is the
/// number of gadgets they complete.
struct Input {
    through: Option<usize>,
    bits: BitVector,
    seed: Option<u64>,
    #[cfg_attr(not(feature = "cli"), allow(dead_code))]
    sent: std::time::Instant,
}

type Completion = Vec<(usize, Result<(), Status>)>;

struct Owner<'a> {
    config: &'a StreamConfig,
    shared: &'a Shared,
    epoch: Arc<StreamEpoch>,
    executor: &'a Executor,
    decoder: &'a DynDecoder,
    runtime: &'a tokio::runtime::Handle,
    completions_sender: mpsc::Sender<Completion>,
    readouts: &'a mpsc::SyncSender<StreamedReadouts>,
    remaining: Vec<[u32; 3]>,
    done: Vec<[bool; 3]>,
    exists: Vec<[bool; 3]>,
    dependents: Vec<[Vec<usize>; 3]>,
    input_dependents: Vec<Vec<usize>>,
    ready: [VecDeque<usize>; 3],
    running: usize,
    registered: usize,
    done_frontier: usize,
    retired: usize,
    /// Gadgets whose measurements are in the ring and released to their tasks.
    published: usize,
    /// Measurements written into the ring.
    published_bits: usize,
    /// Measurements received, including those waiting for ring space.
    declared_bits: usize,
    /// Received measurements not yet in the ring, with the count already written.
    pending: VecDeque<(BitVector, usize)>,
    /// Gadgets declared complete by explicit input boundaries.
    through_limit: usize,
    /// Explicit boundaries and the measurement count each must end at, until checked.
    boundaries: VecDeque<(usize, usize)>,
    /// Whether inputs without a boundary publish every gadget their measurements complete.
    automatic: bool,
    seed: Option<Option<u64>>,
    program_measurements: usize,
    live_bits: usize,
    zeroed_bytes: usize,
    stats: ShotStats,
}

impl Owner<'_> {
    fn slot(&self, gid: usize) -> usize {
        gid & (self.config.slots - 1)
    }

    fn release(&mut self, task: usize) {
        let slot = self.slot(task / 3);
        let remaining = &mut self.remaining[slot][task % 3];
        *remaining -= 1;
        if *remaining == 0 {
            self.ready[task % 3].push_back(task);
        }
    }

    fn can_register(&self) -> bool {
        self.registered + 3 * self.config.lookahead < self.retired + self.config.slots
    }

    fn register(&mut self, entry: Entry) -> Result<(), String> {
        let gid = entry.gid;
        if gid != self.registered {
            return Err("planned gadgets arrived out of order".into());
        }
        if let Some(window) = &entry.window
            && window.template.hid.get().is_none()
        {
            let loaded = self
                .runtime
                .block_on(self.decoder.load_hypergraph(window.template.graph.graph().clone()))
                .map_err(|status| status.message().to_string())?;
            let _ = window.template.hid.set(loaded.hid);
        }
        self.program_measurements = entry.gadget.measurement_start + entry.gadget.measurements;
        let slot = self.slot(gid);
        let prerequisites = entry.prerequisites.clone();
        *self.epoch.slots[slot].write().unwrap() = Some(Arc::new(Live {
            entry,
            syndrome: OnceLock::new(),
            correction: OnceLock::new(),
            frame: OnceLock::new(),
        }));
        for (kind, prerequisites) in prerequisites.into_iter().enumerate() {
            let Some(prerequisites) = prerequisites else { continue };
            let task = gid * 3 + kind;
            self.exists[slot][kind] = true;
            let mut remaining = 0;
            for prerequisite in prerequisites {
                match prerequisite {
                    Prerequisite::Input(source) => {
                        if source >= self.published {
                            if source >= self.retired + self.config.slots {
                                return Err("a task waits for an input beyond the planning ring".into());
                            }
                            let source_slot = self.slot(source);
                            self.input_dependents[source_slot].push(task);
                            remaining += 1;
                        }
                    }
                    Prerequisite::Task(source) => {
                        let source_slot = self.slot(source / 3);
                        if source / 3 < self.retired {
                            return Err("a task depends on a retired gadget; increase the lookahead".into());
                        }
                        if !self.done[source_slot][source % 3] {
                            self.dependents[source_slot][source % 3].push(task);
                            remaining += 1;
                        }
                    }
                }
            }
            self.remaining[slot][kind] = remaining;
            if remaining == 0 {
                self.ready[kind].push_back(task);
            }
        }
        self.registered += 1;
        self.shared.registered.store(self.registered, Ordering::Release);
        self.check_boundaries()?;
        self.advance_published()
    }

    fn accept_input(&mut self, input: Input) -> Result<(), String> {
        coordinator::accept_decoder_seed(&mut self.seed, input.seed).map_err(|status| status.message().to_string())?;
        let length = usize::try_from(input.bits.size).unwrap();
        self.declared_bits = self.declared_bits.checked_add(length).ok_or("measurement count overflow")?;
        match input.through {
            Some(through) => {
                if through < self.through_limit {
                    return Err("input batches must cover consecutive gadgets".into());
                }
                self.through_limit = through;
                self.boundaries.push_back((through, self.declared_bits));
            }
            None => self.automatic = true,
        }
        #[cfg(feature = "cli")]
        let mut trace = crate::misc::fastrace::system_diagnostics_enabled()
            .then(|| crate::misc::fastrace::LatencySpan::new("compiled_input"))
            .flatten();
        #[cfg(feature = "cli")]
        if let Some(trace) = trace.as_mut() {
            trace.property("queued_ns", input.sent.elapsed().as_nanos().to_string());
            trace.property("measurements", length.to_string());
        }
        if length > 0 {
            self.pending.push_back((input.bits, 0));
        }
        self.check_boundaries()?;
        self.publish_pending();
        self.advance_published()?;
        #[cfg(feature = "cli")]
        if let Some(trace) = trace.as_mut() {
            trace.event_at("released", std::time::Instant::now());
            trace.property("published", self.published.to_string());
        }
        Ok(())
    }

    /// Check that each explicit boundary ends exactly at its last gadget's measurements.
    fn check_boundaries(&mut self) -> Result<(), String> {
        while let Some(&(through, bits)) = self.boundaries.front() {
            let end = match through.checked_sub(1) {
                None => 0,
                Some(last) if last < self.retired => {
                    self.boundaries.pop_front();
                    continue;
                }
                Some(last) if last < self.registered => {
                    let live = self.epoch.view(last).map_err(|status| status.message().to_string())?;
                    live.entry.gadget.measurement_start + live.entry.gadget.measurements
                }
                Some(_) => break,
            };
            if end != bits {
                return Err(format!(
                    "the input batch ending at gadget {through} carries {bits} measurements in total, but its gadgets have {end}"
                ));
            }
            self.boundaries.pop_front();
        }
        Ok(())
    }

    /// Write pending measurements into the ring as far as live gadgets allow.
    fn publish_pending(&mut self) {
        let ring_bits = self.epoch.raw.len() * 8;
        while let Some((bits, offset)) = self.pending.front_mut() {
            let capacity = ((self.live_bits / 8) * 8 + ring_bits).saturating_sub(self.published_bits + 8);
            if capacity == 0 {
                break;
            }
            let size = usize::try_from(bits.size).unwrap();
            let count = (size - *offset).min(capacity);
            if *offset == 0 && count == size {
                self.epoch.publish(self.published_bits, bits);
            } else {
                self.epoch
                    .publish(self.published_bits, &bit_vector::slice(bits, *offset, count));
            }
            self.published_bits += count;
            *offset += count;
            if *offset == size {
                self.pending.pop_front();
            }
        }
    }

    /// Release the inputs of every declared gadget whose measurements are in the ring.
    fn advance_published(&mut self) -> Result<(), String> {
        while self.published < self.registered {
            let live = self
                .epoch
                .view(self.published)
                .map_err(|status| status.message().to_string())?;
            let end = live.entry.gadget.measurement_start + live.entry.gadget.measurements;
            let declared = self.published < self.through_limit || (self.automatic && end <= self.declared_bits);
            if !declared || end > self.published_bits {
                break;
            }
            let slot = self.slot(self.published);
            for task in std::mem::take(&mut self.input_dependents[slot]) {
                self.release(task);
            }
            self.published += 1;
        }
        Ok(())
    }

    fn complete(&mut self, task: usize) -> Result<(), String> {
        let gid = task / 3;
        let kind = task % 3;
        let slot = self.slot(gid);
        self.done[slot][kind] = true;
        for dependent in std::mem::take(&mut self.dependents[slot][kind]) {
            self.release(dependent);
        }
        let live = self.epoch.view(gid).map_err(|status| status.message().to_string())?;
        if kind == WINDOW
            && let Some(correction) = live.correction.get()
        {
            if correction.count > 0 {
                self.stats.decoded_windows += 1;
            }
            self.stats.corrections += correction.count;
        }
        if kind == FRAME {
            let frame = live.frame.get().ok_or("frame missing after its task")?;
            let count = live.entry.gadget.frame.readouts.len();
            self.stats.readouts += u64::try_from(count).unwrap();
            let correction = live.correction.get();
            let readouts = coordinator::Readouts {
                gid: u64::try_from(gid + 1).unwrap(),
                readouts: Some(readout_bits(count, frame.readouts)),
                syndrome_count: live.syndrome.get().map_or(0, |value| value.count),
                correction_count: correction.map_or(0, |value| value.count),
                correction_weight: correction.map_or(0.0, |value| value.weight),
                latest_input_gid: u64::try_from(frame.required_input + 1).unwrap(),
                ..Default::default()
            };
            match self.readouts.try_send(Ok(readouts)) {
                Ok(()) => {}
                Err(mpsc::TrySendError::Full(_)) => {
                    return Err("the readout subscriber fell behind the bounded readout queue".into());
                }
                Err(mpsc::TrySendError::Disconnected(_)) => {
                    return Err("the readout subscriber stopped before the shot ended".into());
                }
            }
        }
        Ok(())
    }

    fn dispatch(&mut self) {
        while self.running < self.config.worker_threads * 2 {
            let mut tasks = Vec::with_capacity(self.config.batch_size);
            for kind in [FRAME, WINDOW, SYNDROME] {
                while tasks.len() < self.config.batch_size {
                    let Some(task) = self.ready[kind].pop_front() else { break };
                    tasks.push(task);
                }
            }
            if tasks.is_empty() {
                break;
            }
            self.running += 1;
            let epoch = Arc::clone(&self.epoch);
            let decoder = self.decoder.clone();
            let runtime = self.runtime.clone();
            let sender = self.completions_sender.clone();
            let seed = self.seed.flatten();
            let owner = (!self.shared.spin).then(std::thread::current);
            self.executor.spawn(move || {
                let results = tasks
                    .into_iter()
                    .map(|task| {
                        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            epoch.run(task, &decoder, &runtime, seed)
                        }))
                        .unwrap_or_else(|_| Err(Status::internal("compiled worker panicked")));
                        (task, result)
                    })
                    .collect();
                let _ = sender.send(results);
                if let Some(owner) = owner {
                    owner.unpark();
                }
            });
        }
        let pending = self.running * self.config.batch_size + self.ready.iter().map(VecDeque::len).sum::<usize>();
        self.stats.max_pending_tasks = self.stats.max_pending_tasks.max(pending);
    }

    fn retire(&mut self) {
        while self.done_frontier < self.registered {
            let slot = self.slot(self.done_frontier);
            if (0..3).any(|kind| self.exists[slot][kind] && !self.done[slot][kind]) {
                break;
            }
            self.done_frontier += 1;
        }
        while self.retired + 3 * self.config.lookahead < self.done_frontier {
            let slot = self.slot(self.retired);
            if let Some(live) = self.epoch.slots[slot].write().unwrap().take() {
                let plan = &live.entry.gadget;
                self.live_bits = self.live_bits.max(plan.measurement_start + plan.measurements);
            }
            self.remaining[slot] = [0; 3];
            self.done[slot] = [false; 3];
            self.exists[slot] = [false; 3];
            self.dependents[slot] = Default::default();
            self.input_dependents[slot].clear();
            self.retired += 1;
        }
        let live_byte = self.live_bits / 8;
        if live_byte > self.zeroed_bytes {
            self.epoch.zero(self.zeroed_bytes, live_byte);
            self.zeroed_bytes = live_byte;
        }
    }
}

fn spin_receive<T>(receiver: &mpsc::Receiver<T>) -> Result<Option<T>, ()> {
    match receiver.try_recv() {
        Ok(value) => Ok(Some(value)),
        Err(mpsc::TryRecvError::Empty) => Ok(None),
        Err(mpsc::TryRecvError::Disconnected) => Err(()),
    }
}

/// The owner's planned gadgets and inputs, and its readout queue.
struct OwnerChannels {
    entries: mpsc::Receiver<Entry>,
    inputs: mpsc::Receiver<Input>,
    readouts: mpsc::SyncSender<StreamedReadouts>,
}

#[allow(
    clippy::too_many_lines,
    reason = "One owner loop coordinates registration, input, completion, and retirement without locks."
)]
fn own_shot(
    config: &StreamConfig,
    shared: &Shared,
    executor: &Executor,
    decoder: &DynDecoder,
    runtime: &tokio::runtime::Handle,
    channels: &OwnerChannels,
) -> Result<ShotStats, String> {
    let OwnerChannels {
        entries,
        inputs,
        readouts,
    } = channels;
    let slots = config.slots;
    let epoch = Arc::new(StreamEpoch {
        slots: (0..slots).map(|_| RwLock::new(None)).collect(),
        slot_mask: slots - 1,
        raw: (0..config.ring_bits / 8).map(|_| AtomicU8::new(0)).collect(),
        raw_mask: config.ring_bits / 8 - 1,
        task_time: super::runtime::diagnostics_enabled().then(Default::default),
    });
    // Fault every page in now rather than during timed input publication.
    for byte in epoch.raw.iter().step_by(4096) {
        byte.store(0, Ordering::Relaxed);
    }
    let (completions_sender, completions) = mpsc::channel::<Completion>();
    let mut owner = Owner {
        config,
        shared,
        epoch,
        executor,
        decoder,
        runtime,
        completions_sender,
        readouts,
        remaining: vec![[0; 3]; slots],
        done: vec![[false; 3]; slots],
        exists: vec![[false; 3]; slots],
        dependents: (0..slots).map(|_| Default::default()).collect(),
        input_dependents: vec![Vec::new(); slots],
        ready: Default::default(),
        running: 0,
        registered: 0,
        done_frontier: 0,
        retired: 0,
        published: 0,
        published_bits: 0,
        declared_bits: 0,
        pending: VecDeque::new(),
        through_limit: 0,
        boundaries: VecDeque::new(),
        automatic: false,
        seed: None,
        program_measurements: 0,
        live_bits: 0,
        zeroed_bytes: 0,
        stats: ShotStats::default(),
    };
    let mut planned_all = false;
    loop {
        if shared.cancelled.load(Ordering::Acquire) {
            while owner.running > 0 {
                if completions.recv().is_ok() {
                    owner.running -= 1;
                }
            }
            return Err(shared.error.lock().unwrap().clone().unwrap_or_else(|| "cancelled".into()));
        }
        let mut progressed = false;
        while let Ok(Some(results)) = spin_receive(&completions) {
            owner.running -= 1;
            progressed = true;
            for (task, result) in results {
                if let Err(status) = result {
                    shared.fail(format!(
                        "task {} of gadget {} failed: {}",
                        task % 3,
                        task / 3 + 1,
                        status.message()
                    ));
                    break;
                }
                if let Err(error) = owner.complete(task) {
                    shared.fail(error);
                    break;
                }
            }
        }
        loop {
            match spin_receive(inputs) {
                Ok(Some(input)) => {
                    progressed = true;
                    if let Err(error) = owner.accept_input(input) {
                        shared.fail(error);
                        break;
                    }
                }
                Ok(None) => break,
                Err(()) => {
                    shared.fail("the input stream closed before the end of the program".into());
                    break;
                }
            }
        }
        while !planned_all && owner.can_register() {
            match spin_receive(entries) {
                Ok(Some(entry)) => {
                    progressed = true;
                    if let Err(error) = owner.register(entry) {
                        shared.fail(error);
                        break;
                    }
                }
                Ok(None) => break,
                Err(()) => planned_all = true,
            }
        }
        owner.dispatch();
        owner.retire();
        let before = (owner.published, owner.published_bits);
        owner.publish_pending();
        if let Err(error) = owner.advance_published() {
            shared.fail(error);
        }
        progressed |= before != (owner.published, owner.published_bits);
        if planned_all
            && owner.pending.is_empty()
            && owner.published == owner.registered
            && owner.done_frontier == owner.registered
            && owner.running == 0
        {
            if !shared.planned_all.load(Ordering::Acquire) {
                return Err("the planner stopped before the end of the program".into());
            }
            if owner.declared_bits != owner.program_measurements {
                return Err(format!(
                    "the shot's inputs carry {} measurements, but the program has {}",
                    owner.declared_bits, owner.program_measurements
                ));
            }
            break;
        }
        if !progressed {
            if shared.spin {
                std::hint::spin_loop();
            } else {
                std::thread::park_timeout(std::time::Duration::from_millis(1));
            }
        }
    }
    let mut stats = owner.stats;
    stats.gadgets = owner.registered;
    stats.measurements = owner.published_bits;
    Ok(stats)
}

/// Gadget and measurement counts of a planned program.
pub(super) struct ProgramSize {
    pub gadgets: usize,
    pub measurements: usize,
}

/// Plan the whole program once, checking it and filling `templates`.
///
/// # Errors
/// Fails for invalid programs, as a shot would.
pub(super) fn plan_program(
    source: &ProgramSource,
    lookahead: usize,
    max_templates: usize,
    templates: &TemplateCache,
) -> Result<ProgramSize, String> {
    let mut stream = Reader::open(source)?;
    let mut planner = Planner::new(&stream, lookahead, max_templates, Arc::clone(templates))?;
    let mut gadgets = 0;
    let mut measurements = 0;
    let mut count = |entry: Entry| {
        gadgets += 1;
        measurements = entry.gadget.measurement_start + entry.gadget.measurements;
        Ok(())
    };
    while let Some(instruction) = stream.next_instruction()? {
        match instruction {
            bin::instruction::Create::Gadget(gadget) => planner.add_gadget(gadget)?,
            bin::instruction::Create::CheckModel(model) => planner.add_check(model)?,
            bin::instruction::Create::ErrorModel(model) => planner.add_error(model)?,
        }
        planner.advance(false, &mut count)?;
    }
    planner.advance(true, &mut count)?;
    Ok(ProgramSize { gadgets, measurements })
}

/// The length and capacity of each planned gadget's error support.
#[cfg(all(test, feature = "mwpm"))]
pub(super) fn error_supports(library: bin::Library, lookahead: usize) -> Result<Vec<(usize, usize)>, String> {
    let mut stream = Reader::open(&ProgramSource::Library(Arc::new(library)))?;
    let mut planner = Planner::new(&stream, lookahead, 16, TemplateCache::default())?;
    let mut supports = Vec::new();
    let mut record = |entry: Entry| {
        supports.push((entry.error.support.len(), entry.error.support.capacity()));
        Ok(())
    };
    while let Some(instruction) = stream.next_instruction()? {
        match instruction {
            bin::instruction::Create::Gadget(gadget) => planner.add_gadget(gadget)?,
            bin::instruction::Create::CheckModel(model) => planner.add_check(model)?,
            bin::instruction::Create::ErrorModel(model) => planner.add_error(model)?,
        }
        planner.advance(false, &mut record)?;
    }
    planner.advance(true, &mut record)?;
    Ok(supports)
}

fn plan_shot(
    config: &StreamConfig,
    shared: &Shared,
    templates: &TemplateCache,
    entries: &mpsc::SyncSender<Entry>,
) -> Result<(), String> {
    let mut stream = Reader::open(&config.source)?;
    let mut planner = Planner::new(&stream, config.lookahead, config.max_templates, Arc::clone(templates))?;
    let mut emit = |entry: Entry| {
        entries
            .send(entry)
            .map_err(|_| "the decoder stopped before planning finished".to_string())?;
        shared.wake();
        Ok(())
    };
    while let Some(instruction) = stream.next_instruction()? {
        if shared.cancelled.load(Ordering::Acquire) {
            return Ok(());
        }
        match instruction {
            bin::instruction::Create::Gadget(gadget) => planner.add_gadget(gadget)?,
            bin::instruction::Create::CheckModel(model) => planner.add_check(model)?,
            bin::instruction::Create::ErrorModel(model) => planner.add_error(model)?,
        }
        planner.advance(false, &mut emit)?;
    }
    planner.advance(true, &mut emit)?;
    shared.planned_all.store(true, Ordering::Release);
    shared.wake();
    Ok(())
}

fn bind(cpus: Option<&[usize]>, role: &str) {
    if let Some(cpus) = cpus
        && let Err(error) = crate::misc::topology::bind_current_thread(cpus)
    {
        eprintln!("compiled-window {role} keeps its inherited affinity: {error}");
    }
}

/// One shot: its planner and owner threads, the input queue, and the readouts
/// awaiting a subscriber.
pub(super) struct StreamedShot {
    shared: Arc<Shared>,
    inputs: Mutex<Option<mpsc::SyncSender<Input>>>,
    readouts: Mutex<Option<mpsc::Receiver<StreamedReadouts>>>,
    threads: Mutex<Vec<std::thread::JoinHandle<()>>>,
}

impl StreamedShot {
    /// Start planning and decoding a new shot of `config.source`.
    ///
    /// # Errors
    /// Rejects invalid ring sizes or fails if a thread cannot start.
    pub fn start(
        config: &Arc<StreamConfig>,
        executor: &Arc<Executor>,
        decoder: &DynDecoder,
        templates: &TemplateCache,
    ) -> Result<Self, String> {
        if !config.slots.is_power_of_two() || !config.ring_bits.is_power_of_two() || config.ring_bits < 64 {
            return Err("slots and ring_bits must be powers of two, with ring_bits at least 64".into());
        }
        if config.slots <= 8 * config.lookahead {
            return Err("slots must exceed eight times the lookahead".into());
        }
        let runtime = tokio::runtime::Handle::current();
        let shared = Arc::new(Shared {
            cancelled: AtomicBool::new(false),
            error: Mutex::new(None),
            registered: AtomicUsize::new(0),
            planned_all: AtomicBool::new(false),
            finished: AtomicBool::new(false),
            owner: OnceLock::new(),
            spin: config.spin,
        });
        let (entry_sender, entries) = mpsc::sync_channel(4096);
        let (input_sender, inputs) = mpsc::sync_channel(1024);
        let (readout_sender, readouts) = mpsc::sync_channel(READOUT_QUEUE);
        let planner = {
            let (config, shared, templates) = (Arc::clone(config), Arc::clone(&shared), Arc::clone(templates));
            std::thread::Builder::new().name("deq-compiled-plan".into()).spawn(move || {
                bind(config.planner_cpus.as_deref(), "planner");
                if let Err(error) = plan_shot(&config, &shared, &templates, &entry_sender) {
                    shared.fail(error);
                }
            })
        }
        .map_err(|error| error.to_string())?;
        let owner = {
            let (config, shared, executor, decoder) =
                (Arc::clone(config), Arc::clone(&shared), Arc::clone(executor), decoder.clone());
            std::thread::Builder::new().name("deq-compiled".into()).spawn(move || {
                let _ = shared.owner.set(std::thread::current());
                bind(config.owner_cpus.as_deref(), "owner");
                let channels = OwnerChannels {
                    entries,
                    inputs,
                    readouts: readout_sender,
                };
                match own_shot(&config, &shared, &executor, &decoder, &runtime, &channels) {
                    Ok(stats) => {
                        if super::runtime::diagnostics_enabled() {
                            eprintln!(
                                "[compiled-window] shot: gadgets {} measurements {} readouts {} decoded windows {} \
                                 corrections {} max pending tasks {}",
                                stats.gadgets,
                                stats.measurements,
                                stats.readouts,
                                stats.decoded_windows,
                                stats.corrections,
                                stats.max_pending_tasks
                            );
                        }
                    }
                    Err(error) => {
                        shared.fail(error.clone());
                        let _ = channels.readouts.try_send(Err(error));
                    }
                }
                shared.finished.store(true, Ordering::Release);
            })
        };
        let owner = match owner {
            Ok(owner) => owner,
            Err(error) => {
                shared.fail(error.to_string());
                let _ = planner.join();
                return Err(error.to_string());
            }
        };
        Ok(Self {
            shared,
            inputs: Mutex::new(Some(input_sender)),
            readouts: Mutex::new(Some(readouts)),
            threads: Mutex::new(vec![planner, owner]),
        })
    }

    fn error(&self) -> String {
        self.shared
            .error
            .lock()
            .unwrap()
            .clone()
            .unwrap_or_else(|| "the shot has ended; reset starts the next".into())
    }

    /// Block until `prefill` gadgets are registered or the program is fully planned.
    ///
    /// # Errors
    /// Returns the shot's error if planning or decoding failed first.
    pub fn wait_ready(&self, prefill: usize) -> Result<(), String> {
        loop {
            if self.shared.cancelled.load(Ordering::Acquire) {
                return Err(self.error());
            }
            if self.shared.registered.load(Ordering::Acquire) >= prefill || self.shared.planned_all.load(Ordering::Acquire) {
                return Ok(());
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// Queue measurements following the previous input; `through`, when given,
    /// is the number of gadgets they complete, and otherwise every gadget
    /// they complete, including measurement-free ones, is released.
    ///
    /// # Errors
    /// Returns the shot's error once it has stopped or ended.
    pub async fn ingest(&self, through: Option<usize>, bits: BitVector, seed: Option<u64>) -> Result<(), String> {
        if self.shared.finished.load(Ordering::Acquire) || self.shared.cancelled.load(Ordering::Acquire) {
            return Err(self.error());
        }
        let sender = self.inputs.lock().unwrap().clone().ok_or_else(|| self.error())?;
        let input = Input {
            through,
            bits,
            seed,
            sent: std::time::Instant::now(),
        };
        match sender.try_send(input) {
            Ok(()) => {}
            Err(mpsc::TrySendError::Full(input)) => tokio::task::spawn_blocking(move || sender.send(input))
                .await
                .map_err(|error| error.to_string())?
                .map_err(|_| self.error())?,
            Err(mpsc::TrySendError::Disconnected(_)) => return Err(self.error()),
        }
        self.shared.wake();
        Ok(())
    }

    /// Every gadget's readouts as its frame finishes, ending with the shot; available once.
    pub fn take_readouts(&self) -> Option<mpsc::Receiver<StreamedReadouts>> {
        self.readouts.lock().unwrap().take()
    }

    /// Cancel the shot and wait for its threads.
    pub fn stop(&self) {
        if !self.shared.finished.load(Ordering::Acquire) {
            self.shared.cancelled.store(true, Ordering::Release);
            self.shared.wake();
        }
        self.inputs.lock().unwrap().take();
        for thread in std::mem::take(&mut *self.threads.lock().unwrap()) {
            let _ = thread.join();
        }
    }
}

impl Drop for StreamedShot {
    fn drop(&mut self) {
        self.stop();
    }
}
