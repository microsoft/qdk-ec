//! Python sampler
//!
//! Calls a sampler implemented in Python with the following protocol:
//!
//! ```python
//! class Sampler:
//!     def __init__(self, circuit_text: str, config: dict) -> None: ...
//!     def sample(self) -> str | bytes | tuple[bytes, bytes]:
//!         """Return one shot as a length-N string of '0', '1', or '-' chars,
//!         where N == circuit.num_measurements().  '-' means the qubit was
//!         lost during the corresponding measurement; the Rust side packs a
//!         placeholder `false` bit at that position and sets the
//!         corresponding bit of `ErrorSet.loss_mask` to 1.  The coordinator
//!         then decides what to do with those flagged bits (random
//!         imputation by default; see `LossImputation`).
//!         ('-' is used rather than 'L' because 'L' and '1' look nearly
//!         identical in a fixed-width string.)
//!         """
//! ```
//!
//! A ``bytes`` result represents loss-free measurements packed LSB-first,
//! with exactly ``ceil(num_measurements / 8)`` bytes and zero high padding
//! bits. It is converted directly to the runtime's MSB-first bit vectors.
//! A pair ``(measurements, loss_mask)`` of such ``bytes`` also says which
//! measurements were lost; these should be 0 in the first one.
//!
//! The class name defaults to ``Sampler`` and can be overridden via the
//! ``name`` field in the sampler JSON config.  Constructor ``config`` is
//! the user-supplied ``py_config`` dictionary augmented with the simulator
//! ``seed``, ``skip_shots`` and ``num_measurements`` so that the adapter
//! can seed its own RNG and pre-advance shots if desired.
//!
//! ## Loss handling
//!
//! The Rust side maps each ``'-'`` to a placeholder `false` bit in
//! ``ErrorSet.measurements`` and sets the corresponding bit of
//! ``ErrorSet.loss_mask`` to 1.  The actual decision of what to do with
//! lost bits — random imputation, erasure handling, etc. — lives in the
//! coordinator (see ``coordinator::loss_handler::LossImputation``).  That
//! way any future loss-aware sampler "just works": it only needs to emit
//! correct ``loss_mask`` bits and a sensible placeholder; the coordinator
//! handles the rest.
use crate::misc::bit_vector;
use crate::misc::python::{get_or_load_module, get_or_load_module_from_source, json_value_to_py};
use crate::simulator::DeterministicRng;
use crate::simulator::common::{ErrorSet, Sampler};
use crate::util::BitVector;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyTuple};
use serde::{Deserialize, Serialize};
use std::sync::Mutex;
#[cfg(feature = "cli")]
use structdoc::StructDoc;

/// Compile-time-embedded Python sampler adapters.
///
/// When a [`PythonSamplerConfig::sampler`] value starts with `@`, the
/// string after the `@` is looked up here instead of being treated as
/// a filesystem path.  The registry maps the short name to Python
/// source baked into the ``deq_runtime`` binary, so callers never need
/// to know where the adapter lives on disk (or ship it alongside
/// their program).  The `@` prefix is reserved for this: no filesystem
/// path starting with `@` will be opened by the sampler; use
/// ``./@name.py`` or an absolute path to load such a file.
mod builtin_samplers {
    /// Return `(virtual_filename, source_code)` for a named builtin, or
    /// `None` if the name is unknown.  ``virtual_filename`` is what
    /// Python tracebacks display (typically the `@name` sentinel).
    pub fn lookup(name: &str) -> Option<(&'static str, &'static str)> {
        match name {
            "qdk_sampler" => Some(("@qdk_sampler", include_str!("qdk_sampler.py"))),
            "b8_sampler" => Some(("@b8_sampler", include_str!("b8_sampler.py"))),
            _ => None,
        }
    }

    /// All known builtin sampler names (without the leading `@`).
    pub fn names() -> &'static [&'static str] {
        &["qdk_sampler", "b8_sampler"]
    }
}

/// Configuration for a Python-backed sampler.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "cli", derive(StructDoc))]
pub struct PythonSamplerConfig {
    /// Where to find the Python sampler.
    ///
    /// * A filesystem path to a ``*.py`` file.
    /// * Or a ``@name`` sentinel that resolves to a compile-time-embedded
    ///   adapter in the [`builtin_samplers`] registry above (e.g.
    ///   ``@qdk_sampler``).  The ``@`` prefix is reserved and never
    ///   opens a real file.
    pub sampler: String,
    /// The name of the sampler class inside the Python file; defaults to ``Sampler``.
    #[serde(default = "default_class_name")]
    pub name: String,
    /// Arbitrary Python sampler parameters; forwarded as the second
    /// argument to the Python class constructor.  The simulator-level
    /// ``seed``, ``skip_shots`` and ``num_measurements`` fields are
    /// auto-merged in unless already present.
    #[cfg_attr(feature = "cli", structdoc(skip))]
    #[serde(default)]
    pub py_config: Option<serde_json::Value>,
}

fn default_class_name() -> String {
    "Sampler".to_string()
}

/// Load the compile-time-embedded sampler adapter `name` (without the
/// leading `@`) as a Python module, reusing it once loaded.
fn load_builtin_sampler<'py>(py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    let (fname, source) = builtin_samplers::lookup(name).ok_or_else(|| {
        let known = builtin_samplers::names()
            .iter()
            .map(|n| format!("@{n}"))
            .collect::<Vec<_>>()
            .join(", ");
        PyValueError::new_err(format!("unknown builtin sampler '@{name}'.  Known builtins: {known}"))
    })?;
    get_or_load_module_from_source(py, fname, source)
}

/// Return the compile-time-embedded sampler adapter `name` (for example
/// ``"qdk_sampler"``) as a Python module, so Python code can reuse its
/// helpers, such as ``lower_for_qdk``, without a copy.
///
/// # Errors
/// Returns an error for an unknown name or if the module fails to load.
#[cfg(feature = "python_binding")]
#[pyfunction]
#[pyo3(name = "builtin_sampler")]
pub fn py_builtin_sampler<'py>(py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    load_builtin_sampler(py, name)
}

/// A sampler that forwards each shot request to a Python ``sample()`` method.
///
/// The Python object is held behind a [`Mutex`] so the sampler can implement
/// [`Sampler`] with `&self`.  Each call:
///
/// 1. Acquires the GIL via [`Python::attach`].
/// 2. Calls ``instance.sample()`` and extracts a ``str``.
/// 3. Maps each char to a bool: ``'0' -> false``, ``'1' -> true``,
///    ``'-' -> false`` (placeholder; the coordinator decides what to do
///    with the corresponding ``loss_mask`` bit).
/// 4. Packs the bools into a [`BitVector`] and returns an [`ErrorSet`].
pub struct PythonSampler {
    instance: Mutex<Py<PyAny>>,
    num_measurements: usize,
}

enum PythonShot {
    Text(String),
    Packed(Vec<u8>),
    PackedWithLoss(Vec<u8>, Vec<u8>),
}

fn unpack_packed_bytes(bytes: &[u8], num_measurements: usize, label: &str) -> PyResult<Vec<u8>> {
    if bytes.len() != num_measurements.div_ceil(8) {
        return Err(PyValueError::new_err(format!("{label} has the wrong byte count")));
    }
    let remainder = num_measurements % 8;
    if remainder != 0 && bytes.last().is_some_and(|byte| byte >> remainder != 0) {
        return Err(PyValueError::new_err(format!("{label} has nonzero padding bits")));
    }
    Ok(bytes.iter().map(|byte| byte.reverse_bits()).collect())
}

impl PythonSampler {
    /// Construct a new Python sampler.
    ///
    /// `circuit_text` is passed verbatim as the first constructor argument.
    /// `seed`, `skip_shots`, and `num_measurements` are merged into the
    /// `py_config` dictionary (without overwriting user-provided keys) so
    /// the Python adapter can seed its own RNG and validate the expected
    /// shot length.
    pub fn new(
        circuit_text: &str,
        config: &PythonSamplerConfig,
        seed: u64,
        skip_shots: usize,
        num_measurements: usize,
    ) -> Self {
        Self::try_new(circuit_text, config, seed, skip_shots, num_measurements).expect("failed to construct Python sampler")
    }

    /// Construct a new Python sampler, returning the Python exception if the
    /// sampler cannot be loaded or constructed.
    ///
    /// # Errors
    /// Returns an error if `py_config` is not a JSON object, the sampler
    /// module cannot be loaded, or its constructor raises.
    pub fn try_new(
        circuit_text: &str,
        config: &PythonSamplerConfig,
        seed: u64,
        skip_shots: usize,
        num_measurements: usize,
    ) -> PyResult<Self> {
        let mut py_cfg_json = config.py_config.clone().unwrap_or_else(|| serde_json::json!({}));
        if let serde_json::Value::Object(ref mut map) = py_cfg_json {
            map.entry("seed".to_string()).or_insert(serde_json::json!(seed));
            map.entry("skip_shots".to_string()).or_insert(serde_json::json!(skip_shots));
            map.entry("num_measurements".to_string())
                .or_insert(serde_json::json!(num_measurements));
        } else {
            return Err(PyValueError::new_err(format!(
                "py_config must be a JSON object, got: {py_cfg_json}"
            )));
        }

        let instance = Python::attach(|py| -> PyResult<Py<PyAny>> {
            let module = if let Some(builtin_name) = config.sampler.strip_prefix('@') {
                load_builtin_sampler(py, builtin_name)?
            } else {
                get_or_load_module(py, &config.sampler)?
            };
            let sampler_class = module.getattr(config.name.as_str())?;
            let py_cfg = json_value_to_py(py, &py_cfg_json)?;
            let inst = sampler_class.call1((circuit_text, py_cfg))?;
            Ok(inst.unbind())
        })?;

        Ok(Self {
            instance: Mutex::new(instance),
            num_measurements,
        })
    }

    fn next_shot(&self) -> PythonShot {
        let guard = self.instance.lock().expect("PythonSampler mutex poisoned");
        Python::attach(|py| -> PyResult<PythonShot> {
            let inst = guard.bind(py);
            let py_result = inst.call_method0("sample")?;
            if let Ok(bytes) = py_result.cast::<PyBytes>() {
                Ok(PythonShot::Packed(unpack_packed_bytes(
                    bytes.as_bytes(),
                    self.num_measurements,
                    "packed sample",
                )?))
            } else if let Ok(tuple) = py_result.cast::<PyTuple>() {
                if tuple.len() != 2 {
                    return Err(PyValueError::new_err(
                        "packed sample tuple must have length 2: (measurements, loss_mask)",
                    ));
                }
                let meas = tuple.get_item(0)?;
                let loss = tuple.get_item(1)?;
                let meas_bytes = meas
                    .cast::<PyBytes>()
                    .map_err(|_| PyValueError::new_err("packed sample measurements must be bytes"))?;
                let loss_bytes = loss
                    .cast::<PyBytes>()
                    .map_err(|_| PyValueError::new_err("packed sample loss_mask must be bytes"))?;
                Ok(PythonShot::PackedWithLoss(
                    unpack_packed_bytes(meas_bytes.as_bytes(), self.num_measurements, "packed sample")?,
                    unpack_packed_bytes(loss_bytes.as_bytes(), self.num_measurements, "packed loss_mask")?,
                ))
            } else {
                py_result.extract::<String>().map(PythonShot::Text)
            }
        })
        .expect("Python sampler.sample() raised an exception")
    }
}

impl Sampler for PythonSampler {
    fn sample(&self, _rng: &mut DeterministicRng) -> ErrorSet {
        let shot = match self.next_shot() {
            PythonShot::Text(shot) => shot,
            PythonShot::Packed(data) => {
                return ErrorSet {
                    errors: vec![],
                    measurements: BitVector {
                        size: u64::try_from(self.num_measurements).expect("measurement count fits uint64"),
                        data,
                    },
                    loss_mask: None,
                    shot: None,
                };
            }
            PythonShot::PackedWithLoss(data, loss_data) => {
                let size = u64::try_from(self.num_measurements).expect("measurement count fits uint64");
                return ErrorSet {
                    errors: vec![],
                    measurements: BitVector { size, data },
                    loss_mask: Some(BitVector { size, data: loss_data }),
                    shot: None,
                };
            }
        };
        assert_eq!(
            shot.chars().count(),
            self.num_measurements,
            "Python sampler returned {} chars, expected {} measurement chars",
            shot.chars().count(),
            self.num_measurements
        );

        // Build `measurements` and `loss_flags` side by side.  Every `'-'`
        // contributes a placeholder `false` to `measurements` and a `true`
        // to `loss_flags`; the coordinator is responsible for XORing random
        // bits into those positions via its
        // `loss_random_imputation` policy.  Doing the imputation at the
        // coordinator (rather than here at the sampler) means any future
        // loss-aware sampler just emits the `loss_mask` and "just works",
        // and loss-aware decoders can opt out of imputation entirely.
        let mut bits: Vec<bool> = Vec::with_capacity(self.num_measurements);
        let mut loss_flags: Vec<bool> = Vec::with_capacity(self.num_measurements);
        for c in shot.chars() {
            match c {
                '0' => {
                    bits.push(false);
                    loss_flags.push(false);
                }
                '1' => {
                    bits.push(true);
                    loss_flags.push(false);
                }
                '-' => {
                    bits.push(false);
                    loss_flags.push(true);
                }
                other => panic!("Python sampler returned invalid char {other:?} (expected '0', '1', or '-')"),
            }
        }

        ErrorSet {
            errors: vec![],
            measurements: BitVector {
                size: bits.len() as u64,
                data: bit_vector::pack_bits(&bits),
            },
            loss_mask: Some(BitVector {
                size: loss_flags.len() as u64,
                data: bit_vector::pack_bits(&loss_flags),
            }),
            shot: None,
        }
    }

    fn sample_single_error(&self, _index: usize) -> ErrorSet {
        panic!("sample_single_error is not supported for PythonSampler")
    }

    fn count_single_error(&self) -> usize {
        panic!("count_single_error is not supported for PythonSampler")
    }

    fn readouts_match(&self, _actual: &BitVector, _expected: &BitVector) -> bool {
        // Loss-as-flip discards expected-readout information; treat every
        // shot as decode-only (no logical-error comparison) by default.
        // Users who want logical-error tracking should supply a Rhai
        // ``is_logical_error`` script via ``logical_assert_filepath``.
        true
    }

    fn error_tag(&self, _marginal_index: usize, _error_index: usize) -> &str {
        ""
    }
}

pub(crate) fn from_timed_program(
    config: &PythonSamplerConfig,
    seed: u64,
    skip_shots: usize,
    timing: super::program_timing::ProgramTiming,
) -> (Box<dyn Sampler>, Vec<super::common::DelayBatch>, Option<String>) {
    let measurements = timing.cumulative_measurements.last().copied().unwrap_or_default();
    let sampler = PythonSampler::new("", config, seed, skip_shots, measurements);
    let schedule = timing
        .cumulative_measurements
        .into_iter()
        .zip(timing.completions)
        .map(|(cumulative_count, completion)| super::common::DelayBatch {
            cumulative_count,
            delay_ns: u64::try_from(completion.as_nanos()).expect("validated program timing fits uint64"),
        })
        .collect();
    (Box::new(sampler), schedule, None)
}
