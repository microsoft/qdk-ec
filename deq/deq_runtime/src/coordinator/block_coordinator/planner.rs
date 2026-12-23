//! The planner, which turns a shot's program into blocks and windows.
//!
//! Each gadget is a block whose check models read only gadgets executed before
//! them, and whose error models touch only its own checks and those of later
//! gadgets. A gadget's block (its frame and syndrome) is handed to the owner as
//! soon as its check model arrives. Its window reads the checks its errors
//! touch, so it is planned once those check models, and the error models of
//! every gadget up to them, have arrived: no later error can touch them. Errors
//! of later gadgets whose other checks have not arrived are projected onto the
//! window. Windows are planned in whatever order they become ready, so a patch
//! waiting for its next gadget holds back only the windows reading it.
//!
//! A gadget is kept only while a later instruction or an unplanned window may
//! still read it: until its window is planned, each of its outputs is consumed,
//! each consumer's window is planned, and every window reading its checks is
//! planned. Check models read the gadgets feeding their inputs, directly or
//! through measurement-free gadgets, so a measurement-free gadget keeps its
//! producers for as long as it is kept itself. Memory thus depends on the
//! number of live patches, not on how many gadgets run between two gadgets of
//! one patch. Feed-forward reads earlier readouts from a history of the last
//! [`READOUT_LOOKBACK`] readouts instead.

use super::constants::{FRAME, READOUT_LOOKBACK, SYNDROME, WINDOW, task};
use super::frame::FrameType;
use super::plans::{
    CheckPlan, ErrorPattern, ErrorPlan, FrameInput, GadgetPlan, Placement, RemoteReadout, Template, TemplateCache,
    WindowKey, WindowPlan,
};
use super::types::{LibraryTypes, PortLayout};
use crate::bin;
use hashbrown::HashMap;
use prost::Message;
use std::cmp::Ordering;
use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

/// What a task waits for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Prerequisite {
    /// The measurements of a gadget.
    Input(usize),
    /// A task (`3 * gid + kind`) of a gadget that is still kept.
    Task(usize),
    /// The frame of a gadget whose readouts are read, unless it already finished.
    Readouts(usize),
}

/// What the planner hands the owner: each gadget's block once its check model
/// arrived, in program order; its window once planned, in any order; and its
/// release once no later entry refers to it.
pub(super) enum Entry {
    Block(BlockEntry),
    Window(WindowEntry),
    Release(usize),
}

/// A gadget's frame and check plans, and the syndrome task's prerequisites
/// (`None` without checks).
pub(super) struct BlockEntry {
    pub gid: usize,
    pub plan: Arc<GadgetPlan>,
    pub check_plan: Arc<CheckPlan>,
    pub syndrome_prerequisites: Option<Vec<Prerequisite>>,
}

/// A gadget's error and window plans, and the prerequisites of its window
/// task (`None` without errors) and frame task.
pub(super) struct WindowEntry {
    pub gid: usize,
    pub plans: WindowPlans,
    pub window_prerequisites: Option<Vec<Prerequisite>>,
    pub frame_prerequisites: Vec<Prerequisite>,
}

pub(super) struct WindowPlans {
    pub error: Arc<ErrorPlan>,
    pub window: Option<WindowPlan>,
}

/// What an error's remote check waits for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Wait {
    /// The check model of a gadget.
    Check(usize),
    /// The gadget consuming an output port.
    Port(usize, usize),
}

/// A remote check of an error model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RemoteCheck {
    /// The checks of a check model, from a bias on.
    Known(usize, usize),
    /// No check, or one outside every window.
    Absent,
    /// A check model of a gadget later than every one executed when it was resolved.
    Waiting(Wait),
}

/// An error model, its remote checks resolved as later gadgets arrive.
struct PendingError {
    kind: Arc<bin::ErrorModelType>,
    paths: Vec<Option<bin::error_model_type::RemoteCheckModel>>,
    remotes: Vec<RemoteCheck>,
    /// Its own check model and every known one its errors touch.
    support: Vec<usize>,
    waits: Vec<Wait>,
}

struct GadgetRecord {
    kind: Arc<bin::GadgetType>,
    layout: Arc<PortLayout>,
    plan: Arc<GadgetPlan>,
    outputs: Vec<Option<usize>>,
    ctype: Option<u64>,
    check_plan: Option<Arc<CheckPlan>>,
    error: Option<PendingError>,
    /// The error plan, once every remote check is known.
    error_plan: Option<Arc<ErrorPlan>>,
    /// Gadgets whose errors touch this gadget's checks.
    touched_by: Vec<usize>,
    /// Reasons to keep the record: its unplanned window, each output not yet
    /// consumed, each consumer keeping it, each gadget whose checks its errors
    /// touch while windows reading them are unplanned, and those windows.
    holds: usize,
    /// Unplanned windows reading this gadget's checks: its own and those of `incident`.
    unplanned_readers: usize,
    /// Whether a window reading this gadget's checks was planned.
    checks_read: bool,
    /// Whether its window was handed over.
    window_handed_over: bool,
    /// The producers of its inputs, kept until its window is planned or, for a
    /// measurement-free gadget, which later check models read through, until
    /// it is released.
    producers: Vec<usize>,
}

pub(super) struct Planner {
    max_templates: usize,
    types: Arc<LibraryTypes>,
    frame_types: HashMap<(u64, Vec<u8>), Arc<FrameType>>,
    templates: TemplateCache,
    records: HashMap<usize, GadgetRecord>,
    /// Gadgets executed.
    executed: usize,
    /// Gadgets before this one have their error models.
    modeled: usize,
    /// Gadgets before this one were handed to the owner as blocks.
    blocks_handed_over: usize,
    readout_count: usize,
    /// The first readout and readout count of each recent gadget with readouts.
    readout_starts: VecDeque<(usize, usize, usize)>,
    /// Windows whose remote checks are known, by the last gadget they read.
    ready_windows: BTreeMap<usize, Vec<usize>>,
    /// Planned windows waiting for earlier windows to be handed over, and how many.
    held_windows: HashMap<usize, (WindowEntry, usize)>,
    /// The windows waiting for each gadget's window.
    held_by_window: HashMap<usize, Vec<usize>>,
    /// Gadgets released since the last entries were handed over.
    released: Vec<usize>,
    waiters: HashMap<Wait, Vec<usize>>,
}

pub(super) fn zero_based(id: u64) -> Result<usize, String> {
    usize::try_from(id)
        .ok()
        .and_then(|id| id.checked_sub(1))
        .ok_or_else(|| format!("invalid absolute ID {id}"))
}

impl Planner {
    pub fn new(types: Arc<LibraryTypes>, max_templates: usize, templates: TemplateCache) -> Self {
        Self {
            max_templates,
            types,
            frame_types: HashMap::new(),
            templates,
            records: HashMap::new(),
            executed: 0,
            modeled: 0,
            blocks_handed_over: 0,
            readout_count: 0,
            readout_starts: VecDeque::new(),
            ready_windows: BTreeMap::new(),
            held_windows: HashMap::new(),
            held_by_window: HashMap::new(),
            released: Vec::new(),
            waiters: HashMap::new(),
        }
    }

    pub fn add(&mut self, create: bin::instruction::Create) -> Result<(), String> {
        match create {
            bin::instruction::Create::Gadget(gadget) => self.add_gadget(gadget),
            bin::instruction::Create::CheckModel(model) => self.add_check(model),
            bin::instruction::Create::ErrorModel(model) => self.add_error(model),
        }
    }

    fn missing_record(&self, gid: usize) -> String {
        if gid < self.executed {
            format!(
                "gadget {} is referenced after it was released; check models may read only the gadgets \
                 feeding their inputs, directly or through measurement-free gadgets",
                gid + 1
            )
        } else {
            format!("gadget {} is referenced before it is executed", gid + 1)
        }
    }

    fn record(&self, gid: usize) -> Result<&GadgetRecord, String> {
        self.records.get(&gid).ok_or_else(|| self.missing_record(gid))
    }

    fn record_mut(&mut self, gid: usize) -> Result<&mut GadgetRecord, String> {
        if self.records.contains_key(&gid) {
            Ok(self.records.get_mut(&gid).unwrap())
        } else {
            Err(self.missing_record(gid))
        }
    }

    fn add_gadget(&mut self, mut gadget: bin::Gadget) -> Result<(), String> {
        drop(gadget.metadata.take());
        let gid = self.executed;
        if zero_based(gadget.gid)? != gid {
            return Err("gadget instructions must have ascending dense IDs".into());
        }
        let kind = Arc::clone(
            self.types
                .gadget_types
                .get(&gadget.gtype)
                .ok_or_else(|| format!("unknown gadget type {}", gadget.gtype))?,
        );
        if gadget.connectors.len() != kind.inputs.len() {
            return Err("input port count mismatch".into());
        }
        let layout = Arc::clone(self.types.port_layouts.get(&gadget.gtype).ok_or("unknown port type")?);
        let mut inputs = Vec::with_capacity(gadget.connectors.len());
        let mut connected = Vec::with_capacity(gadget.connectors.len());
        for (input, connector) in gadget.connectors.iter().enumerate() {
            let parent = zero_based(connector.gid)?;
            if parent >= gid {
                return Err("block frames require topologically ordered input IDs".into());
            }
            let port = usize::try_from(connector.port).map_err(|_| "port exceeds usize")?;
            let parent_record = self.record_mut(parent)?;
            if parent_record.kind.outputs.get(port).map(|item| item.ptype) != Some(kind.inputs[input].ptype) {
                return Err("connected port types do not match".into());
            }
            let offset = parent_record.layout.output_offsets[port];
            // The open output's hold becomes the consumer's.
            if parent_record.outputs[port].replace(gid).is_some() {
                return Err("output port connected twice".into());
            }
            inputs.push(FrameInput {
                gid: parent,
                offset,
                bits: layout.inputs[input],
            });
            connected.push(Wait::Port(parent, port));
        }
        let mut normalized = gadget.modifier.clone();
        let mut remote_readouts = Vec::new();
        if let Some(remote) = normalized
            .as_mut()
            .and_then(|modifier| modifier.remote_conditional_correction.as_mut())
        {
            for readout in &remote.remote_readouts {
                let parent = zero_based(readout.gid)?;
                let bit = usize::try_from(readout.readout_index).map_err(|_| "readout index exceeds usize")?;
                remote_readouts.push(self.remote_readout(gid, parent, bit)?);
            }
            for readout in &mut remote.remote_readouts {
                readout.gid = 0;
                readout.readout_index = 0;
            }
        }
        let key = (
            gadget.gtype,
            normalized.map(|modifier| modifier.encode_to_vec()).unwrap_or_default(),
        );
        let frame = if let Some(frame) = self.frame_types.get(&key) {
            Arc::clone(frame)
        } else {
            let frame = Arc::new(FrameType::compile(
                &kind,
                gadget.modifier.as_ref(),
                layout.input_bits,
                layout.output_bits,
            )?);
            self.frame_types.insert(key, Arc::clone(&frame));
            frame
        };
        let measurement_count = kind.measurements.len();
        let readout_start = self.readout_count;
        if !kind.readouts.is_empty() {
            self.readout_starts.push_back((gid, readout_start, kind.readouts.len()));
            self.readout_count += kind.readouts.len();
            while self
                .readout_starts
                .front()
                .is_some_and(|&(_, start, count)| start + count + READOUT_LOOKBACK <= self.readout_count)
            {
                self.readout_starts.pop_front();
            }
        }
        let producers = inputs.iter().map(|input| input.gid).collect();
        let record = GadgetRecord {
            plan: Arc::new(GadgetPlan {
                frame,
                inputs,
                remote_readouts,
                measurement_count,
                readout_start,
            }),
            outputs: vec![None; kind.outputs.len()],
            ctype: None,
            check_plan: None,
            error: None,
            error_plan: None,
            touched_by: Vec::new(),
            holds: 2 + kind.outputs.len(),
            unplanned_readers: 1,
            checks_read: false,
            window_handed_over: false,
            producers,
            kind,
            layout,
        };
        self.records.insert(gid, record);
        self.executed += 1;
        for wait in connected {
            self.resolve_waiters(wait)?;
        }
        Ok(())
    }

    /// Where readout `bit` of gadget `parent`, read by gadget `gid`, lies in the readout history.
    fn remote_readout(&self, gid: usize, parent: usize, bit: usize) -> Result<RemoteReadout, String> {
        if parent >= gid {
            return Err("remote readout must reference an earlier valid readout".into());
        }
        let index = self
            .readout_starts
            .binary_search_by_key(&parent, |&(gid, ..)| gid)
            .map_err(|_| {
                format!(
                    "gadget {} reads a readout of gadget {} that is not among the last {READOUT_LOOKBACK} readouts",
                    gid + 1,
                    parent + 1
                )
            })?;
        let (_, start, count) = self.readout_starts[index];
        if bit >= count {
            return Err("remote readout must reference an earlier valid readout".into());
        }
        Ok(RemoteReadout {
            gid: parent,
            index: start + bit,
            start,
        })
    }

    /// The gadget a check model reads through a port of `gid`.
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
                .ok_or("remote output port is out of range")?
                .map(Some)
                .ok_or_else(|| "check models may read only gadgets executed before them".into())
        } else {
            record
                .plan
                .inputs
                .get(port)
                .map(|input| Some(input.gid))
                .ok_or_else(|| "remote input port is out of range".into())
        }
    }
    fn add_check(&mut self, model: bin::CheckModel) -> Result<(), String> {
        let gid = zero_based(model.cid)?;
        if model.gid != model.cid {
            return Err("block coordinator requires exactly one check model with cid=gid".into());
        }
        if model.error_model_count.unwrap_or(1) != 1 {
            return Err("block coordinator requires one error model per gadget".into());
        }
        let record = self.record(gid)?;
        if record.ctype.is_some() {
            return Err("duplicate check model".into());
        }
        let measurements = record.plan.measurement_count;
        let gtype = record.kind.gtype;
        let kind = self.types.check_types.get(&model.ctype).ok_or("unknown check type")?;
        if kind.gtype != 0 && kind.gtype != gtype {
            return Err("check/gadget type mismatch".into());
        }
        let remotes = crate::misc::validation::apply_check_model_reroutes(&kind.remote_gadgets, model.modifier.as_ref())?;
        let mut resolved = Vec::new();
        let mut sources = vec![Some((gid, 0))];
        let mut lengths = vec![measurements];
        for (position, remote) in remotes.iter().enumerate() {
            let value = if let Some(remote) = remote {
                let target = if let Some(absolute_gid) = remote.absolute_gid {
                    Some(zero_based(absolute_gid)?)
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
                    let target_plan = &self.record(target)?.plan;
                    if bias > target_plan.measurement_count {
                        return Err("measurement bias out of range".into());
                    }
                    sources.push(Some((target, bias)));
                    lengths.push(target_plan.measurement_count - bias);
                } else {
                    sources.push(None);
                    lengths.push(0);
                }
                target
            } else {
                sources.push(None);
                lengths.push(0);
                None
            };
            resolved.push(value);
        }
        let compiled = Arc::clone(&self.types.compiled_checks[&model.ctype]);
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
            sources,
            last_input,
        });
        let record = self.record_mut(gid)?;
        record.ctype = Some(model.ctype);
        record.check_plan = Some(check);
        self.resolve_waiters(Wait::Check(gid))
    }

    fn add_error(&mut self, model: bin::ErrorModel) -> Result<(), String> {
        let gid = zero_based(model.eid)?;
        if model.eid != model.cid {
            return Err("block coordinator requires exactly one error model with eid=cid".into());
        }
        if model
            .modifier
            .as_ref()
            .is_some_and(|modifier| modifier.probability_modifier.is_some())
        {
            return Err("block coordinator does not support probability modifiers".into());
        }
        let kind = Arc::clone(self.types.error_types.get(&model.etype).ok_or("unknown error type")?);
        let record = self.record(gid)?;
        let ctype = record.ctype.ok_or("an error model must follow its check model")?;
        if record.error.is_some() {
            return Err("duplicate error model".into());
        }
        if kind.ctype != 0 && kind.ctype != ctype {
            return Err("error/check type mismatch".into());
        }
        let limits = &self.types.error_limits[&kind.etype];
        let frame = &record.plan.frame;
        if limits.residual_bits > frame.output_bits || limits.readout_bits > frame.readouts.len() {
            return Err("error frame correction is out of range".into());
        }
        let paths = crate::misc::validation::apply_error_model_reroutes(&kind.remote_check_models, model.modifier.as_ref())?;
        let record = self.record_mut(gid)?;
        if !kind.errors.is_empty() {
            record.touched_by.push(gid);
        }
        record.error = Some(PendingError {
            remotes: vec![RemoteCheck::Absent; paths.len()],
            kind,
            paths,
            support: vec![gid],
            waits: Vec::new(),
        });
        self.resolve(gid)?;
        // A released gadget had its error model.
        while self.modeled < self.executed && self.records.get(&self.modeled).is_none_or(|record| record.error.is_some()) {
            self.modeled += 1;
        }
        Ok(())
    }

    /// The remote check model `target` of an error of gadget `owner`.
    fn check_target(&self, owner: usize, target: usize, bias: u64) -> Result<RemoteCheck, String> {
        if target < owner {
            return Err(format!(
                "an error of gadget {} touches a check of earlier gadget {}; errors may touch only their own and later gadgets",
                owner + 1,
                target + 1
            ));
        }
        if target >= self.executed || self.record(target)?.ctype.is_none() {
            return Ok(RemoteCheck::Waiting(Wait::Check(target)));
        }
        Ok(RemoteCheck::Known(
            target,
            usize::try_from(bias).map_err(|_| "check bias overflow")?,
        ))
    }

    /// Resolve the remote checks of `gid`'s error model as far as executed gadgets allow.
    fn resolve(&mut self, gid: usize) -> Result<(), String> {
        let pending = self.record(gid)?.error.as_ref().ok_or("error model missing")?;
        let mut remotes = Vec::with_capacity(pending.paths.len());
        for (position, path) in pending.paths.iter().enumerate() {
            let Some(path) = path else {
                remotes.push(RemoteCheck::Absent);
                continue;
            };
            let remote = if let Some(cid) = path.absolute_cid {
                if cid == crate::misc::index::FUTURE_CHECK_CID {
                    RemoteCheck::Absent
                } else {
                    self.check_target(gid, zero_based(cid)?, path.check_bias)?
                }
            } else {
                let from = match path.previous_remote_check_model {
                    None => gid,
                    Some(previous) => {
                        let previous = usize::try_from(previous).map_err(|_| "remote predecessor overflow")?;
                        if previous >= position {
                            return Err("remote check paths must refer to earlier path entries".into());
                        }
                        match remotes[previous] {
                            RemoteCheck::Known(target, _) => target,
                            unresolved => {
                                remotes.push(unresolved);
                                continue;
                            }
                        }
                    }
                };
                match path.port {
                    Some(bin::error_model_type::remote_check_model::Port::Output(port)) => {
                        let port = usize::try_from(port).map_err(|_| "port exceeds usize")?;
                        match *self
                            .record(from)?
                            .outputs
                            .get(port)
                            .ok_or("remote output port is out of range")?
                        {
                            Some(target) => self.check_target(gid, target, path.check_bias)?,
                            None => RemoteCheck::Waiting(Wait::Port(from, port)),
                        }
                    }
                    Some(bin::error_model_type::remote_check_model::Port::Input(_)) => {
                        return Err("errors may reach other gadgets only through output ports or absolute IDs".into());
                    }
                    None => return Err("remote reference needs a port or absolute ID".into()),
                }
            };
            remotes.push(remote);
        }
        let limits = &self.types.error_limits[&pending.kind.etype];
        let own_type = self.record(gid)?.ctype.ok_or("check model missing")?;
        let mut touched = Vec::new();
        for &(remote, bit) in &limits.checks {
            let (target, bias, ctype) = match remote {
                None => (gid, 0, own_type),
                Some(remote) => match *remotes.get(remote).ok_or("remote error check is out of range")? {
                    RemoteCheck::Known(target, bias) => {
                        (target, bias, self.record(target)?.ctype.ok_or("check model missing")?)
                    }
                    RemoteCheck::Absent | RemoteCheck::Waiting(_) => continue,
                },
            };
            if bias
                .checked_add(bit)
                .is_none_or(|bit| bit >= self.types.check_types[&ctype].checks.len())
            {
                return Err("error references a check outside its type".into());
            }
            if target != gid && !touched.contains(&target) {
                touched.push(target);
            }
        }
        let has_errors = !pending.kind.errors.is_empty();
        // Remote checks waiting for the same event register this model once, so that it resolves once.
        let mut waits: Vec<Wait> = Vec::new();
        for remote in &remotes {
            if let RemoteCheck::Waiting(wait) = *remote
                && !waits.contains(&wait)
            {
                waits.push(wait);
            }
        }
        let added: Vec<usize> = touched
            .into_iter()
            .filter(|target| !pending.support.contains(target))
            .collect();
        let registered = pending.waits.clone();
        if has_errors {
            for &target in &added {
                let record = self.record_mut(target)?;
                if record.checks_read {
                    return Err(format!(
                        "an error of gadget {} touches a check of gadget {} after a window reading it was planned",
                        gid + 1,
                        target + 1
                    ));
                }
                record.touched_by.push(gid);
                record.unplanned_readers += 1;
            }
            // Each gadget whose checks these errors touch keeps this one for the windows reading them.
            self.record_mut(gid)?.holds += added.len();
        }
        for &wait in &waits {
            if !registered.contains(&wait) {
                self.waiters.entry(wait).or_default().push(gid);
            }
        }
        let record = self.record_mut(gid)?;
        let pending = record.error.as_mut().ok_or("error model missing")?;
        pending.support.extend(added);
        pending.remotes = remotes;
        pending.waits = waits;
        if !pending.waits.is_empty() {
            return Ok(());
        }
        let mut support = pending.support.clone();
        support.sort_unstable();
        let last = *support.last().ok_or("empty error support")?;
        record.error_plan = Some(Arc::new(ErrorPlan {
            kind: Arc::clone(&pending.kind),
            remotes: pending
                .remotes
                .iter()
                .map(|remote| match *remote {
                    RemoteCheck::Known(target, bias) => Some((target, bias)),
                    RemoteCheck::Absent | RemoteCheck::Waiting(_) => None,
                })
                .collect(),
            support,
        }));
        // No later error can touch the window's checks once every gadget up to `last` has its error model.
        self.ready_windows.entry(last).or_default().push(gid);
        Ok(())
    }

    /// Resolve again the error models waiting for `wait`.
    fn resolve_waiters(&mut self, wait: Wait) -> Result<(), String> {
        for owner in self.waiters.remove(&wait).unwrap_or_default() {
            self.resolve(owner)?;
        }
        Ok(())
    }

    fn block_entry(&self, gid: usize) -> Result<BlockEntry, String> {
        let record = self.record(gid)?;
        let check_plan = Arc::clone(record.check_plan.as_ref().ok_or("check plan missing")?);
        let syndrome_prerequisites =
            (!check_plan.kind.row_ends.is_empty()).then(|| vec![Prerequisite::Input(check_plan.last_input)]);
        Ok(BlockEntry {
            gid,
            plan: Arc::clone(&record.plan),
            check_plan,
            syndrome_prerequisites,
        })
    }

    /// The template of `gid`'s window, which reads `read_checks` touched by
    /// `owners`, and the last input it waits for.
    fn window_template(
        &self,
        gid: usize,
        read_checks: &[usize],
        owners: &[usize],
    ) -> Result<(Arc<Template>, usize), String> {
        let record = self.record(gid)?;
        let own = record.error.as_ref().ok_or("error model missing")?;
        let mut check_counts = Vec::with_capacity(read_checks.len());
        let mut starts = Vec::with_capacity(read_checks.len());
        let mut vertices = 0;
        let mut last_input = gid;
        for &cid in read_checks {
            let plan = self.record(cid)?.check_plan.as_ref().ok_or("check plan missing")?;
            let count = self.types.check_types[&plan.kind.id].checks.len();
            check_counts.push(count);
            starts.push(vertices);
            vertices += count;
            last_input = last_input.max(plan.last_input);
        }
        // Checks not yet known lie beyond every read check and are projected away.
        let place = |remote: &RemoteCheck| match *remote {
            RemoteCheck::Known(cid, bias) => read_checks.binary_search(&cid).ok().map(|index| (index, bias)),
            RemoteCheck::Absent | RemoteCheck::Waiting(_) => None,
        };
        let mut templates = self.templates.lock().unwrap();
        let mut projected = Vec::new();
        for &owner in owners {
            let touches_own = record.touched_by.contains(&owner);
            match owner.cmp(&gid) {
                Ordering::Equal => continue,
                // Earlier error models touching its own checks were committed.
                Ordering::Less if touches_own => continue,
                Ordering::Less | Ordering::Greater => {}
            }
            // Error models of gadgets outside the window, such as its successors' other
            // predecessors, committed or not, only open a boundary of the checks it reads,
            // so windows do not depend on their types or order.
            let boundary = !touches_own && read_checks.binary_search(&owner).is_err();
            let owner_error = self.record(owner)?.error.as_ref().ok_or("owner error model missing")?;
            let placement = Placement {
                etype: owner_error.kind.etype,
                local: read_checks.binary_search(&owner).ok().map(|index| starts[index]),
                remotes: owner_error
                    .remotes
                    .iter()
                    .map(|remote| place(remote).map(|(index, bias)| starts[index] + bias))
                    .collect(),
                boundary,
            };
            projected.push(templates.contribution(placement, &self.types.error_types, self.max_templates)?);
        }
        projected.sort_unstable();
        let key = WindowKey {
            checks: check_counts,
            owned: ErrorPattern {
                etype: own.kind.etype,
                local: read_checks.binary_search(&gid).ok(),
                remotes: own.remotes.iter().map(place).collect(),
            },
            projected,
        };
        Ok((
            templates.template(key, &self.types.error_types, self.max_templates)?,
            last_input,
        ))
    }

    fn plan_window(&self, gid: usize) -> Result<WindowEntry, String> {
        let record = self.record(gid)?;
        let error = Arc::clone(record.error_plan.as_ref().ok_or("error plan missing")?);
        let gadget = Arc::clone(&record.plan);
        let window = if error.kind.errors.is_empty() {
            None
        } else {
            let read_checks = error.support.clone();
            let mut owners = Vec::new();
            for &cid in &read_checks {
                owners.extend(self.record(cid)?.touched_by.iter().copied());
            }
            owners.sort_unstable();
            owners.dedup();
            let predecessors: Vec<_> = owners.iter().copied().filter(|&owner| owner < gid).collect();
            let (template, last_input) = self.window_template(gid, &read_checks, &owners)?;
            Some(WindowPlan {
                template,
                checks: read_checks,
                predecessors,
                last_input,
            })
        };
        let window_prerequisites = match &window {
            None => None,
            Some(plan) => {
                let mut prerequisites = vec![Prerequisite::Input(plan.last_input)];
                for &cid in &plan.checks {
                    if !self
                        .record(cid)?
                        .check_plan
                        .as_ref()
                        .ok_or("check plan missing")?
                        .kind
                        .row_ends
                        .is_empty()
                    {
                        prerequisites.push(Prerequisite::Task(task(cid, SYNDROME)));
                    }
                }
                for &owner in &plan.predecessors {
                    let owner_error = self.record(owner)?.error.as_ref().ok_or("owner error model missing")?;
                    if !owner_error.kind.errors.is_empty() {
                        prerequisites.push(Prerequisite::Task(task(owner, WINDOW)));
                    }
                }
                Some(prerequisites)
            }
        };
        let mut frame_prerequisites = vec![Prerequisite::Input(gid)];
        frame_prerequisites.extend(gadget.inputs.iter().map(|input| Prerequisite::Task(task(input.gid, FRAME))));
        frame_prerequisites.extend(
            gadget
                .remote_readouts
                .iter()
                .map(|readout| Prerequisite::Readouts(readout.gid)),
        );
        if window.is_some() {
            frame_prerequisites.push(Prerequisite::Task(task(gid, WINDOW)));
        }
        Ok(WindowEntry {
            gid,
            plans: WindowPlans { error, window },
            window_prerequisites,
            frame_prerequisites,
        })
    }

    /// Drop the holds a planned window `gid` had: its own, its consumer's on its
    /// producers, and those of the windows reading the checks it reads.
    fn release_window_holds(&mut self, gid: usize) -> Result<(), String> {
        let record = self.record_mut(gid)?;
        record.window_handed_over = true;
        let support = record.error_plan.as_ref().ok_or("error plan missing")?.support.clone();
        let producers = if record.kind.measurements.is_empty() {
            Vec::new()
        } else {
            std::mem::take(&mut record.producers)
        };
        self.release(gid)?;
        for producer in producers {
            self.release(producer)?;
        }
        for target in support {
            let record = self.record_mut(target)?;
            record.checks_read = true;
            record.unplanned_readers -= 1;
            if record.unplanned_readers == 0 {
                let owners: Vec<usize> = record.touched_by.iter().copied().filter(|&owner| owner != target).collect();
                self.release(target)?;
                for owner in owners {
                    self.release(owner)?;
                }
            }
        }
        Ok(())
    }

    /// Hand over a planned window once the windows of the earlier gadgets its
    /// tasks wait for were: its predecessors', whose corrections it reads, and
    /// those of the gadgets whose frames or readouts its frame reads. The owner
    /// registers a task only after the tasks it waits for.
    fn hand_over(&mut self, window: WindowEntry, emit: &mut impl FnMut(Entry) -> Result<(), String>) -> Result<(), String> {
        let gid = window.gid;
        let gadget = Arc::clone(&self.record(gid)?.plan);
        let mut waiting = 0;
        let earlier = window
            .plans
            .window
            .iter()
            .flat_map(|plan| plan.predecessors.iter().copied())
            .chain(gadget.inputs.iter().map(|input| input.gid))
            .chain(gadget.remote_readouts.iter().map(|readout| readout.gid));
        for earlier in earlier {
            // A released gadget's window was handed over.
            if self.records.get(&earlier).is_some_and(|record| !record.window_handed_over) {
                self.held_by_window.entry(earlier).or_default().push(gid);
                waiting += 1;
            }
        }
        if waiting > 0 {
            self.held_windows.insert(gid, (window, waiting));
            return Ok(());
        }
        let mut handed = vec![window];
        while let Some(window) = handed.pop() {
            let gid = window.gid;
            emit(Entry::Window(window))?;
            self.release_window_holds(gid)?;
            for later in self.held_by_window.remove(&gid).unwrap_or_default() {
                let (_, waiting) = self.held_windows.get_mut(&later).ok_or("held window missing")?;
                *waiting -= 1;
                if *waiting == 0 {
                    handed.push(self.held_windows.remove(&later).unwrap().0);
                }
            }
        }
        Ok(())
    }

    /// Drop one hold of `gid`, releasing it, and what it keeps, once none is left.
    fn release(&mut self, gid: usize) -> Result<(), String> {
        let mut pending = vec![gid];
        while let Some(gid) = pending.pop() {
            let record = self.record_mut(gid)?;
            record.holds -= 1;
            if record.holds == 0 {
                let record = self.records.remove(&gid).unwrap();
                pending.extend(record.producers);
                self.released.push(gid);
            }
        }
        Ok(())
    }

    /// Hand over every block whose check model arrived, in program order, then
    /// plan every window that became ready, then release what no later entry
    /// refers to.
    pub fn advance(&mut self, emit: &mut impl FnMut(Entry) -> Result<(), String>) -> Result<(), String> {
        while self.blocks_handed_over < self.executed && self.record(self.blocks_handed_over)?.check_plan.is_some() {
            let entry = self.block_entry(self.blocks_handed_over)?;
            self.blocks_handed_over += 1;
            emit(Entry::Block(entry))?;
        }
        while let Some(entry) = self.ready_windows.first_entry()
            && *entry.key() < self.modeled
        {
            for gid in entry.remove() {
                let window = self.plan_window(gid)?;
                self.hand_over(window, emit)?;
            }
        }
        for gid in std::mem::take(&mut self.released) {
            emit(Entry::Release(gid))?;
        }
        Ok(())
    }

    /// Gadgets kept for later instructions and unplanned windows.
    #[cfg(test)]
    #[cfg(feature = "mwpm")]
    pub fn kept(&self) -> usize {
        self.records.len()
    }
}

/// The length and capacity of each planned gadget's error support.
#[cfg(test)]
#[cfg(feature = "mwpm")]
pub(super) fn error_supports(library: bin::Library) -> Result<Vec<(usize, usize)>, String> {
    let types = Arc::new(LibraryTypes::new(&bin::Library {
        program: Vec::new(),
        ..library.clone()
    })?);
    let mut planner = Planner::new(types, 16, TemplateCache::default());
    let mut supports = Vec::new();
    let mut record = |entry: Entry| {
        if let Entry::Window(entry) = entry {
            let support = &entry.plans.error.support;
            supports.push((support.len(), support.capacity()));
        }
        Ok(())
    };
    for instruction in library.program {
        planner.add(instruction.create.ok_or("empty program instruction")?)?;
        planner.advance(&mut record)?;
    }
    Ok(supports)
}
