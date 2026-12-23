//! Sample a program one gadget at a time, while the caller decides what comes next.
//!
//! [`super::sample_jit_file`] streams a program that is already written. A session instead
//! samples each gadget as soon as it is applied and returns its measurements, so the next gadget
//! can depend on them. Only gadget types are compiled, once; the program never exists as a whole.
//! [`JitSamplerSession::split`] lets several threads sample gadgets that one thread orders.

use super::{GadgetJob, PortStore, ReadoutStore, Result, SamplerLibrary, Scratch, ShotState, StreamedInstruction, invalid};
use crate::{bin, jit};
use hashbrown::HashMap;

/// The live state of one shot, on compiled gadget types that every shot shares.
pub struct JitSamplerSession {
    shot: LiveShot,
    order: Order,
    worker: Worker,
}

/// The part of a session that several threads can sample from at once.
pub struct LiveShot {
    library: SamplerLibrary,
    ports: PortStore,
    readouts: ReadoutStore,
    seed: u64,
}

/// The place of the next gadget in the program.
#[derive(Default)]
struct Order {
    /// Gadget type and number of readouts.
    types_by_name: HashMap<String, (u64, u64)>,
    readout_count: u64,
    position: u64,
}

/// Appends gadgets to a session's program; see [`JitSamplerSession::split`].
pub struct Submitter<'a> {
    shot: &'a LiveShot,
    order: &'a mut Order,
}

/// A gadget that has its place in the program but is not sampled yet.
pub struct Submitted {
    gtype: u64,
    position: u64,
    first_readout: u64,
    readouts: u64,
    inputs: Inputs,
    max_attempts: Option<u64>,
    assumed_readouts: Vec<Option<bool>>,
}

/// `(gid, port)` pairs, without an allocation for as many as lattice surgery merges.
enum Inputs {
    Few([(u64, u64); 3], usize),
    Many(Box<[(u64, u64)]>),
}

impl Inputs {
    fn new(ports: &[(u64, u64)]) -> Self {
        let mut few = [(0, 0); 3];
        if let Some(slots) = few.get_mut(..ports.len()) {
            slots.copy_from_slice(ports);
            Self::Few(few, ports.len())
        } else {
            Self::Many(ports.into())
        }
    }

    fn as_slice(&self) -> &[(u64, u64)] {
        match self {
            Self::Few(ports, count) => &ports[..*count],
            Self::Many(ports) => ports,
        }
    }
}

impl Submitted {
    /// The id by which later gadgets refer to this gadget's output ports.
    #[must_use]
    pub fn gid(&self) -> u64 {
        self.position + 1
    }

    /// Fix the logical readouts that are not `None`; see [`JitSamplerSession::apply_assuming`].
    ///
    /// # Errors
    /// Returns an error unless there is one entry for each logical readout of the gadget.
    pub fn assuming(mut self, readouts: &[Option<bool>]) -> Result<Self> {
        if readouts.len() as u64 != self.readouts {
            return invalid(format!(
                "{} assumed values for a gadget with {} logical readouts",
                readouts.len(),
                self.readouts
            ));
        }
        self.assumed_readouts = readouts.to_vec();
        Ok(self)
    }
}

/// Buffers that a thread reuses across gadgets.
#[derive(Default)]
pub struct Worker {
    scratch: Scratch,
    instruction: StreamedInstruction,
}

/// One sampled gadget.
pub struct Applied<'a> {
    /// The id by which later gadgets refer to this gadget's output ports.
    pub gid: u64,
    /// How often the gadget was attempted; 1 unless it is post-selected.
    pub attempts: u64,
    pub measurements: usize,
    /// The measurements, 64 per word with the first in the least significant bit.
    pub words: &'a [u64],
    /// Which measurements were lost, packed the same way; empty if no gadget type has a loss model.
    /// Lost measurements read 0 in `words`.
    pub loss_words: &'a [u64],
    /// The logical readouts without any error, assumed or random, packed the same way: what a decoder
    /// should answer.
    pub readouts: &'a [u64],
}

impl JitSamplerSession {
    /// Compile the gadget types of `library` and start a shot.
    ///
    /// # Errors
    /// Returns an error if a gadget type is malformed or two share a name.
    pub fn new(library: &jit::JitLibrary, seed: u64) -> Result<Self> {
        let library = SamplerLibrary::new(&library.gadget_types, &library.port_types)?;
        let mut types_by_name = HashMap::new();
        for (&gtype, plan) in &library.types {
            let entry = (gtype, plan.num_readouts as u64);
            if types_by_name.insert(plan.name.clone(), entry).is_some() {
                return invalid(format!("several gadget types are named {}", plan.name));
            }
        }
        Ok(Self {
            shot: LiveShot {
                library,
                ports: PortStore::new(),
                readouts: ReadoutStore::new(),
                seed,
            },
            order: Order {
                types_by_name,
                ..Order::default()
            },
            worker: Worker::default(),
        })
    }

    /// Discard the current shot and start another. Gadget ids start from 1 again.
    pub fn restart(&mut self, seed: u64) {
        self.shot.ports = PortStore::new();
        self.shot.readouts.clear(self.order.readout_count);
        self.shot.seed = seed;
        self.order.readout_count = 0;
        self.order.position = 0;
    }

    /// Sample a gadget on the output ports `inputs`, given as `(gid, port)`.
    ///
    /// Logical readouts are uniformly random, as for a program without `ASSERT_EQ`. With `max_attempts`,
    /// a gadget without inputs is attempted until all its finished checks pass.
    ///
    /// # Errors
    /// Returns an error if the gadget is unknown, its inputs do not match, or every attempt fails.
    pub fn apply(&mut self, gadget: &str, inputs: &[(u64, u64)], max_attempts: Option<u64>) -> Result<Applied<'_>> {
        let (mut submitter, shot) = self.shot.with(&mut self.order);
        let submitted = submitter.submit(gadget, inputs, max_attempts)?;
        shot.sample(&submitted, &mut self.worker)
    }

    /// [`Self::apply`] with an assumed value for each logical readout, or `None` for a random one.
    ///
    /// This is to a live program what `ASSERT_EQ` is to a written one. The session does not track the
    /// logical state, so it is the caller who knows which readouts earlier ones determine. As with
    /// `ASSERT_EQ`, a wrong value yields samples that no physical circuit could produce.
    ///
    /// # Errors
    /// Returns an error like [`Self::apply`], or if `readouts` does not have an entry for every readout.
    pub fn apply_assuming(
        &mut self,
        gadget: &str,
        inputs: &[(u64, u64)],
        max_attempts: Option<u64>,
        readouts: &[Option<bool>],
    ) -> Result<Applied<'_>> {
        let (mut submitter, shot) = self.shot.with(&mut self.order);
        let submitted = submitter.submit(gadget, inputs, max_attempts)?.assuming(readouts)?;
        shot.sample(&submitted, &mut self.worker)
    }

    /// Separate ordering gadgets from sampling them, so that other threads can sample.
    ///
    /// One thread submits gadgets in program order. Any thread can sample a submitted gadget once
    /// [`LiveShot::is_ready`]. The outcomes are those of the same calls to [`Self::apply`],
    /// whichever thread samples a gadget and in whatever order.
    pub fn split(&mut self) -> (Submitter<'_>, &LiveShot) {
        self.shot.with(&mut self.order)
    }
}

impl Submitter<'_> {
    /// Give a gadget its place in the program; the arguments are those of [`JitSamplerSession::apply`].
    ///
    /// # Errors
    /// Returns an error if the gadget is unknown or the program has too many logical readouts.
    pub fn submit(&mut self, gadget: &str, inputs: &[(u64, u64)], max_attempts: Option<u64>) -> Result<Submitted> {
        let Some(&(gtype, readouts)) = self.order.types_by_name.get(gadget) else {
            return invalid(format!("no gadget named {gadget}"));
        };
        let submitted = Submitted {
            gtype,
            position: self.order.position,
            first_readout: self.order.readout_count,
            readouts,
            inputs: Inputs::new(inputs),
            max_attempts,
            assumed_readouts: vec![],
        };
        self.order.position += 1;
        self.order.readout_count += readouts;
        self.shot.readouts.reserve(self.order.readout_count)?;
        Ok(submitted)
    }
}

impl LiveShot {
    fn with<'a>(&'a self, order: &'a mut Order) -> (Submitter<'a>, &'a Self) {
        (Submitter { shot: self, order }, self)
    }

    /// Whether every gadget that `submitted` takes an input from has been sampled.
    pub fn is_ready(&self, submitted: &Submitted) -> bool {
        let mut inputs = submitted.inputs.as_slice().iter();
        inputs.all(|&input| self.ports.contains(input))
    }

    /// Sample a gadget that is ready.
    ///
    /// # Errors
    /// Returns an error if the gadget is not ready, its inputs do not match, or every attempt fails.
    pub fn sample<'a>(&self, submitted: &Submitted, worker: &'a mut Worker) -> Result<Applied<'a>> {
        let shot = ShotState {
            library: &self.library,
            shot_seed: self.seed,
            fixed_gauge: false,
            emit_loss_mask: self.library.has_loss,
            ports: &self.ports,
            readouts: &self.readouts,
            errors: std::sync::atomic::AtomicU64::new(0),
            losses: std::sync::atomic::AtomicU64::new(0),
            loss_measurements: std::sync::atomic::AtomicU64::new(0),
        };
        let gid = submitted.gid();
        let gadget = worker.instruction.gadget.get_or_insert_default();
        gadget.gtype = submitted.gtype;
        gadget.connectors.clear();
        let inputs = submitted.inputs.as_slice().iter();
        gadget
            .connectors
            .extend(inputs.map(|&(gid, port)| bin::gadget::Connector { gid, port }));
        let job = GadgetJob {
            bytes: vec![],
            position: submitted.position,
            gid,
            first_readout: submitted.first_readout,
            remote_readouts: vec![],
            assumed_readouts: submitted.assumed_readouts.clone(),
        };
        let sampled = shot.sample(&worker.instruction, &job, submitted.max_attempts, &mut worker.scratch)?;
        Ok(Applied {
            gid,
            attempts: sampled.attempts,
            measurements: sampled.measurements,
            words: &worker.scratch.words,
            loss_words: &worker.scratch.loss_words,
            readouts: &worker.scratch.readout_values,
        })
    }
}

/// Python class `JitSamplerSession`.
#[cfg(feature = "python_binding")]
#[pyo3::pyclass(name = "JitSamplerSession", unsendable)]
pub struct PyJitSamplerSession {
    session: JitSamplerSession,
    /// Bytes of the last applied gadget's packed measurements.
    width: usize,
    /// Logical readouts of the last applied gadget without errors.
    readouts: Vec<bool>,
}

#[cfg(feature = "python_binding")]
#[pyo3::pymethods]
impl PyJitSamplerSession {
    #[new]
    #[pyo3(signature = (jit_path, *, seed = None))]
    fn py_new(jit_path: std::path::PathBuf, seed: Option<u64>) -> pyo3::PyResult<Self> {
        let library = super::read_library_types(jit_path).map_err(value_error)?;
        JitSamplerSession::new(&library, seed_or_random(seed))
            .map(|session| Self {
                session,
                width: 0,
                readouts: vec![],
            })
            .map_err(value_error)
    }

    #[pyo3(signature = (*, seed = None))]
    fn restart(&mut self, seed: Option<u64>) {
        self.session.restart(seed_or_random(seed));
        self.width = 0;
        self.readouts.clear();
    }

    #[pyo3(signature = (gadget, inputs = vec![], *, max_attempts = None, readouts = None))]
    #[allow(clippy::needless_pass_by_value, reason = "extracted from Python")]
    fn apply(
        &mut self,
        gadget: &str,
        inputs: Vec<(u64, u64)>,
        max_attempts: Option<u64>,
        readouts: Option<Vec<Option<bool>>>,
    ) -> pyo3::PyResult<(u64, std::borrow::Cow<'_, [u8]>, u64)> {
        self.width = 0;
        self.readouts.clear();
        let count = self
            .session
            .order
            .types_by_name
            .get(gadget)
            .map_or(0, |&(_, readouts)| readouts);
        let applied = match readouts {
            Some(readouts) => self.session.apply_assuming(gadget, &inputs, max_attempts, &readouts),
            None => self.session.apply(gadget, &inputs, max_attempts),
        }
        .map_err(value_error)?;
        self.readouts
            .extend((0..count as usize).map(|readout| super::linear::bit(applied.readouts, readout) != 0));
        let width = applied.measurements.div_ceil(8);
        let measurements = packed_bytes(applied.words, width);
        let result = (applied.gid, measurements.into(), applied.attempts);
        self.width = width;
        Ok(result)
    }

    fn readouts(&self) -> Vec<bool> {
        self.readouts.clone()
    }

    fn loss_mask(&self) -> std::borrow::Cow<'_, [u8]> {
        let mut mask = packed_bytes(&self.session.worker.scratch.loss_words, self.width);
        mask.resize(self.width, 0);
        mask.into()
    }
}

#[cfg(feature = "python_binding")]
fn packed_bytes(words: &[u64], width: usize) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).take(width).collect()
}

#[cfg(feature = "python_binding")]
fn seed_or_random(seed: Option<u64>) -> u64 {
    use rand::Rng;
    seed.unwrap_or_else(|| rand::rng().next_u64())
}

#[cfg(feature = "python_binding")]
#[allow(clippy::needless_pass_by_value, reason = "used as a map_err callback")]
fn value_error(error: super::JitSampleError) -> pyo3::PyErr {
    pyo3::exceptions::PyValueError::new_err(error.to_string())
}

#[cfg(test)]
#[path = "../../../tests/unit/session_test.rs"]
mod tests;
