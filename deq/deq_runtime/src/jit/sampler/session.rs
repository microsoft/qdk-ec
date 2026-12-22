//! Sample a program one gadget at a time, while the caller decides what comes next.
//!
//! [`super::sample_jit_file`] streams a program that is already written. A session instead
//! samples each gadget as soon as it is applied and returns its measurements, so the next gadget
//! can depend on them. Only gadget types are compiled, once; the program never exists as a whole.

use super::{
    GadgetJob, PortStore, ReadoutStore, Result, SamplerLibrary, Scratch, ShotState, StreamedGadget, StreamedInstruction,
    invalid,
};
use crate::{bin, jit};
use hashbrown::HashMap;

/// The live state of one shot, on compiled gadget types that every shot shares.
pub struct JitSamplerSession {
    library: SamplerLibrary,
    types_by_name: HashMap<String, u64>,
    ports: PortStore,
    readouts: ReadoutStore,
    readout_count: u64,
    seed: u64,
    position: u64,
    scratch: Scratch,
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
            if types_by_name.insert(plan.name.clone(), gtype).is_some() {
                return invalid(format!("several gadget types are named {}", plan.name));
            }
        }
        Ok(Self {
            library,
            types_by_name,
            ports: PortStore::new(),
            readouts: ReadoutStore::new(),
            readout_count: 0,
            seed,
            position: 0,
            scratch: Scratch::default(),
        })
    }

    /// Discard the current shot and start another. Gadget ids start from 1 again.
    pub fn restart(&mut self, seed: u64) {
        self.ports = PortStore::new();
        self.readouts.clear(self.readout_count);
        self.readout_count = 0;
        self.seed = seed;
        self.position = 0;
    }

    /// Sample a gadget on the output ports `inputs`, given as `(gid, port)`.
    ///
    /// Logical readouts are uniformly random, as for a program without `ASSERT_EQ`. With
    /// `max_attempts`, a gadget without inputs is attempted until all its finished checks pass.
    ///
    /// # Errors
    /// Returns an error if the gadget is unknown, its inputs do not match, or every attempt fails.
    pub fn apply(&mut self, gadget: &str, inputs: &[(u64, u64)], max_attempts: Option<u64>) -> Result<Applied<'_>> {
        let Some(&gtype) = self.types_by_name.get(gadget) else {
            return invalid(format!("no gadget named {gadget}"));
        };
        let gid = self.position + 1;
        let connectors = inputs.iter().map(|&(gid, port)| bin::gadget::Connector { gid, port });
        let instruction = StreamedInstruction {
            gadget: Some(StreamedGadget {
                gtype,
                connectors: connectors.collect(),
                ..StreamedGadget::default()
            }),
            ..StreamedInstruction::default()
        };
        let job = GadgetJob {
            bytes: vec![],
            position: self.position,
            gid,
            first_readout: self.readout_count,
            remote_readouts: vec![],
        };
        self.position += 1;
        self.readout_count += self.library.types[&gtype].num_readouts as u64;
        self.readouts.reserve(self.readout_count)?;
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
        let sampled = shot.sample(&instruction, &job, max_attempts, &mut self.scratch)?;
        Ok(Applied {
            gid,
            attempts: sampled.attempts,
            measurements: sampled.measurements,
            words: &self.scratch.words,
            loss_words: &self.scratch.loss_words,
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
}

#[cfg(feature = "python_binding")]
#[pyo3::pymethods]
impl PyJitSamplerSession {
    #[new]
    #[pyo3(signature = (jit_path, *, seed = None))]
    fn py_new(jit_path: std::path::PathBuf, seed: Option<u64>) -> pyo3::PyResult<Self> {
        let library = super::read_library_types(jit_path).map_err(value_error)?;
        JitSamplerSession::new(&library, seed_or_random(seed))
            .map(|session| Self { session, width: 0 })
            .map_err(value_error)
    }

    #[pyo3(signature = (*, seed = None))]
    fn restart(&mut self, seed: Option<u64>) {
        self.session.restart(seed_or_random(seed));
        self.width = 0;
    }

    #[pyo3(signature = (gadget, inputs = vec![], *, max_attempts = None))]
    #[allow(clippy::needless_pass_by_value, reason = "extracted from Python")]
    fn apply(
        &mut self,
        gadget: &str,
        inputs: Vec<(u64, u64)>,
        max_attempts: Option<u64>,
    ) -> pyo3::PyResult<(u64, std::borrow::Cow<'_, [u8]>, u64)> {
        self.width = 0;
        let applied = self.session.apply(gadget, &inputs, max_attempts).map_err(value_error)?;
        let width = applied.measurements.div_ceil(8);
        let measurements = packed_bytes(applied.words, width);
        let result = (applied.gid, measurements.into(), applied.attempts);
        self.width = width;
        Ok(result)
    }

    fn loss_mask(&self) -> std::borrow::Cow<'_, [u8]> {
        let mut mask = packed_bytes(&self.session.scratch.loss_words, self.width);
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
