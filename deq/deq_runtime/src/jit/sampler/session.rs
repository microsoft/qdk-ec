//! Sample a program one gadget at a time, while the caller decides what comes next.
//!
//! [`super::sample_jit_file`] streams a program that is already written. A session instead
//! samples each gadget as soon as it is applied and returns its measurements, so the next gadget
//! can depend on them. Only gadget types are compiled, once; the program never exists as a whole.
//! Gadgets have no modifiers here: it is the caller who applies corrections that depend on readouts of
//! other gadgets, which a written program has as `remote_conditional_correction`.

use super::word_plan::Assumed;
use super::{Call, PortState, Result, SamplerLibrary, Scratch, TypePlan, gadget_seed, invalid};
use crate::jit;
use hashbrown::HashMap;

/// The live state of one shot, on compiled gadget types that every shot shares.
pub struct JitSamplerSession {
    types_by_name: HashMap<String, TypePlan>,
    seed: u64,
    /// The place of the next gadget in the program.
    position: u64,
    /// Output ports that no gadget has consumed yet, by `(gid, port)`.
    ports: HashMap<(u64, u64), PortState>,
    scratch: Scratch,
}

/// One sampled gadget.
pub struct Applied<'a> {
    /// The id by which later gadgets refer to this gadget's output ports.
    pub gid: u64,
    /// How often the gadget was attempted; 1 unless it is post-selected.
    pub attempts: u64,
    pub measurement_count: usize,
    /// The measurements, 64 per word with the first in the least significant bit.
    pub words: &'a [u64],
    /// Which measurements were lost, packed the same way. Lost measurements read 0 in `words`.
    pub loss_words: &'a [u64],
    pub readout_count: usize,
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
        let SamplerLibrary { types } = SamplerLibrary::new(&library.gadget_types, &library.port_types)?;
        let mut types_by_name = HashMap::new();
        for plan in types.into_values() {
            if let Some(other) = types_by_name.insert(plan.name.clone(), plan) {
                return invalid(format!("several gadget types are named {}", other.name));
            }
        }
        Ok(Self {
            types_by_name,
            seed,
            position: 0,
            ports: HashMap::new(),
            scratch: Scratch::default(),
        })
    }

    /// Discard the current shot and start another. Gadget ids start from 1 again.
    pub fn restart(&mut self, seed: u64) {
        self.seed = seed;
        self.position = 0;
        self.ports.clear();
    }

    /// Sample a gadget on the output ports `inputs`, given as `(gid, port)`.
    ///
    /// Logical readouts are uniformly random, as for a program without `ASSERT_EQ`, unless the checks determine them.
    /// With `max_attempts`, a gadget without inputs is attempted until all its finished checks pass.
    ///
    /// # Errors
    /// Returns an error if the gadget is unknown, its inputs do not match, or every attempt fails. The inputs then
    /// stay available. The next gadget draws other random numbers, even if it is the same one.
    pub fn apply(&mut self, gadget: &str, inputs: &[(u64, u64)], max_attempts: Option<u64>) -> Result<Applied<'_>> {
        self.sample(gadget, inputs, max_attempts, None, None)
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
        self.sample(gadget, inputs, max_attempts, Some(readouts), None)
    }

    fn sample(
        &mut self,
        gadget: &str,
        inputs: &[(u64, u64)],
        max_attempts: Option<u64>,
        assumed: Option<&[Option<bool>]>,
        is_interrupted: Option<&dyn Fn() -> bool>,
    ) -> Result<Applied<'_>> {
        let Some(plan) = self.types_by_name.get(gadget) else {
            return invalid(format!("no gadget named {gadget}"));
        };
        let position = self.position;
        self.position += 1;
        let gid = position + 1;
        if let Some(readouts) = assumed
            && readouts.len() != plan.num_readouts
        {
            return invalid(format!(
                "gid {gid} ({gadget}): {} assumed values for a gadget with {} logical readouts",
                readouts.len(),
                plan.num_readouts
            ));
        }
        for (index, input) in inputs.iter().enumerate() {
            if inputs[..index].contains(input) || !self.ports.contains_key(input) {
                return invalid(format!(
                    "gid {gid} ({gadget}): input gid {} port {} is unknown or already consumed",
                    input.0, input.1
                ));
            }
        }
        let call = Call {
            seed: gadget_seed(self.seed, position),
            max_attempts,
            is_interrupted,
            ..Call::default()
        };
        let states = inputs.iter().map(|input| &self.ports[input]);
        let assumed = assumed.into_iter().flatten().enumerate();
        let assumed = assumed.filter_map(|(readout, value)| {
            value.map(|value| Assumed {
                readout,
                others: vec![],
                value,
            })
        });
        let assumed: Vec<Assumed> = assumed.collect();
        let sampled = plan
            .sample(&call, states, &assumed, &mut self.scratch)
            .or_else(|error| invalid(format!("gid {gid} ({gadget}): {error}")))?;
        for input in inputs {
            self.ports.remove(input);
        }
        for (port, state) in (0..).zip(self.scratch.outputs.drain(..)) {
            self.ports.insert((gid, port), state);
        }
        Ok(Applied {
            gid,
            attempts: sampled.attempts,
            measurement_count: plan.num_measurements,
            words: plan.measurements(&self.scratch),
            loss_words: &self.scratch.losses.measurements,
            readout_count: plan.num_readouts,
            readouts: plan.readouts(&self.scratch),
        })
    }
}

/// Python class `AppliedGadget`.
///
/// One gadget that a `JitSamplerSession` has sampled.
#[cfg(feature = "python_binding")]
#[pyo3::pyclass(name = "AppliedGadget", frozen, get_all)]
pub struct PyAppliedGadget {
    /// The id by which later gadgets refer to this gadget's output ports.
    gid: u64,
    /// The measurements, packed as in `sample_jit`.
    measurements: pyo3::Py<pyo3::types::PyBytes>,
    measurement_count: usize,
    /// The logical readouts without any error: what a decoder should answer.
    readouts: Vec<bool>,
    /// How often the gadget was attempted; 1 without `max_attempts`.
    attempts: u64,
    /// Which measurements were lost, packed like `measurements`. Lost measurements read 0.
    loss_mask: pyo3::Py<pyo3::types::PyBytes>,
}

#[cfg(feature = "python_binding")]
#[pyo3::pymethods]
impl PyAppliedGadget {
    fn __repr__(&self, py: pyo3::Python<'_>) -> String {
        let readouts: String = self.readouts.iter().map(|&readout| if readout { '1' } else { '0' }).collect();
        format!(
            "AppliedGadget(gid={}, measurements={}, readouts={readouts:?}, attempts={})",
            self.gid,
            self.measurements.bind(py),
            self.attempts
        )
    }
}

/// Time between two checks for signals, such as Ctrl-C, during repeated attempts. Getting the interpreter back from a
/// busy thread can take longer than thousands of attempts.
#[cfg(feature = "python_binding")]
const SIGNAL_INTERVAL: std::time::Duration = std::time::Duration::from_millis(100);

/// Python class `JitSamplerSession`.
///
/// Sample a program one gadget at a time, deciding each gadget after seeing earlier measurements.
#[cfg(feature = "python_binding")]
#[pyo3::pyclass(name = "JitSamplerSession")]
pub struct PyJitSamplerSession {
    session: JitSamplerSession,
}

#[cfg(feature = "python_binding")]
#[pyo3::pymethods]
impl PyJitSamplerSession {
    #[new]
    #[pyo3(signature = (jit_path, *, seed = None))]
    fn py_new(jit_path: std::path::PathBuf, seed: Option<u64>) -> pyo3::PyResult<Self> {
        let library = super::read_library_types(jit_path).map_err(value_error)?;
        JitSamplerSession::new(&library, seed_or_random(seed))
            .map(|session| Self { session })
            .map_err(value_error)
    }

    /// Discard the current shot and start another. Gadget ids start from 1 again.
    #[pyo3(signature = (*, seed = None))]
    fn restart(&mut self, seed: Option<u64>) {
        self.session.restart(seed_or_random(seed));
    }

    /// Sample a gadget on the output ports `inputs`, given as `(gid, port)`, and return an `AppliedGadget`.
    #[pyo3(signature = (gadget, inputs = vec![], *, max_attempts = None, readouts = None))]
    #[allow(clippy::needless_pass_by_value, reason = "extracted from Python")]
    fn apply(
        &mut self,
        py: pyo3::Python<'_>,
        gadget: &str,
        inputs: Vec<(u64, u64)>,
        max_attempts: Option<u64>,
        readouts: Option<Vec<Option<bool>>>,
    ) -> pyo3::PyResult<PyAppliedGadget> {
        let signal = std::sync::Mutex::new(None);
        let next_check = std::sync::Mutex::new(std::time::Instant::now() + SIGNAL_INTERVAL);
        let is_interrupted = || {
            let mut next_check = next_check.lock().unwrap();
            if std::time::Instant::now() < *next_check {
                return false;
            }
            let error = pyo3::Python::attach(|py| py.check_signals().err());
            let is_interrupted = error.is_some();
            *signal.lock().unwrap() = error;
            *next_check = std::time::Instant::now() + SIGNAL_INTERVAL;
            is_interrupted
        };
        let (session, readouts) = (&mut self.session, readouts.as_deref());
        // Other threads may run during repeated attempts. A single one takes microseconds, much less than getting the
        // interpreter back from a busy thread.
        let applied = if max_attempts.is_some() {
            py.detach(|| session.sample(gadget, &inputs, max_attempts, readouts, Some(&is_interrupted)))
        } else {
            session.sample(gadget, &inputs, None, readouts, None)
        };
        let applied = applied.map_err(|error| signal.lock().unwrap().take().unwrap_or_else(|| value_error(error)))?;
        let width = applied.measurement_count.div_ceil(8);
        let bytes = |words| pyo3::types::PyBytes::new(py, &packed_bytes(words, width).collect::<Vec<u8>>()).unbind();
        let readout = |index| super::linear::bit(applied.readouts, index) != 0;
        Ok(PyAppliedGadget {
            gid: applied.gid,
            measurements: bytes(applied.words),
            measurement_count: applied.measurement_count,
            readouts: (0..applied.readout_count).map(readout).collect(),
            attempts: applied.attempts,
            loss_mask: bytes(applied.loss_words),
        })
    }
}

#[cfg(feature = "python_binding")]
fn packed_bytes(words: &[u64], width: usize) -> impl Iterator<Item = u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).take(width)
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
