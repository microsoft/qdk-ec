//! Python classes for live machines: `LiveMachine`, `LiveOutcomes` and `LiveDecoder`.

use super::{
    GadgetLibrary, Idling, LiveDecoder, LiveError, Machine, MachineOptions, Operation, Outcomes, Placed, Qubit, Statistics,
    Tester,
};
use crate::jit::JitLibrary;
use crate::jit::sampler::checks::{CheckPlans, CheckScratch};
use crate::jit::sampler::read_library_types;
use crate::jit::sampler::session::{packed_bytes, seed_or_random};
use crate::misc::clock::{Clock, Cycle};
use crate::python::{PyJitController, encode_message, status_to_pyerr};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use pyo3_async_runtimes::tokio as bridge;
use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// What outcomes need to describe themselves.
struct Gadgets {
    library: Arc<GadgetLibrary>,
    checks: CheckPlans,
}

/// Python class `LiveMachine`.
#[pyclass(name = "LiveMachine", frozen)]
pub struct PyLiveMachine {
    machine: Machine,
    gadgets: Arc<Gadgets>,
}

thread_local! {
    /// The exception of the tester in the call of this thread.
    static FAILURE: RefCell<Option<PyErr>> = const { RefCell::new(None) };
}

/// Python class `LiveOutcomes`.
#[pyclass(name = "LiveOutcomes", frozen)]
pub struct PyLiveOutcomes {
    outcomes: Outcomes,
    gadgets: Arc<Gadgets>,
}

/// Python class `LiveDecoder`.
#[pyclass(name = "LiveDecoder", frozen)]
pub struct PyLiveDecoder {
    decoder: LiveDecoder,
}

#[allow(clippy::needless_pass_by_value, reason = "used as a map_err callback")]
fn to_pyerr(error: LiveError) -> PyErr {
    let message = error.to_string();
    match error {
        LiveError::Full | LiveError::Stopped(_) | LiveError::Thread(_) => PyRuntimeError::new_err(message),
        _ => PyValueError::new_err(message),
    }
}

/// The gadgets of `jit` as the keyword arguments of the class describe them.
fn describe(
    jit: &JitLibrary,
    seed: u64,
    cycles: &BTreeMap<String, Vec<usize>>,
    kept: &BTreeMap<String, Vec<usize>>,
    idle: &[String],
) -> super::Result<GadgetLibrary> {
    let mut library = GadgetLibrary::new(jit, seed)?;
    for name in cycles.keys().chain(kept.keys().filter(|name| !cycles.contains_key(*name))) {
        let gadget = library.get(library.gadget(name)?).expect("a gadget of the library");
        let outcomes = cycles.get(name).cloned().unwrap_or_else(|| vec![gadget.measurements]);
        let kept = kept.get(name).cloned().unwrap_or_else(|| (0..gadget.outputs.len()).collect());
        library.describe(name, &outcomes, &kept)?;
    }
    for name in idle {
        library.idle_with(name)?;
    }
    Ok(library)
}

/// Lets a Python function state readouts. If it fails, it states a wrong number of them, so that the operation is refused.
fn tester(function: Py<PyAny>, library: Arc<GadgetLibrary>) -> Tester {
    Box::new(move |placed: &Placed| {
        let qubits: Vec<u32> = placed.qubits.iter().map(|qubit| qubit.0).collect();
        let stated = Python::attach(|py| {
            let stated = function.bind(py).call1((library.name(placed.gadget), qubits))?;
            if stated.is_none() { Ok(vec![]) } else { stated.extract() }
        });
        stated.unwrap_or_else(|error| {
            FAILURE.set(Some(error));
            let count = library.get(placed.gadget).map_or(0, |gadget| gadget.readouts);
            vec![None; count + 1]
        })
    })
}

#[pymethods]
impl PyLiveMachine {
    #[new]
    #[pyo3(signature = (
        jit_path,
        qubits,
        *,
        cycle_seconds = None,
        seed = None,
        cycles = BTreeMap::new(),
        kept = BTreeMap::new(),
        idle = vec![],
        tester = None,
        partitions = None,
        capacity = 4096,
    ))]
    #[allow(clippy::too_many_arguments, reason = "keyword arguments in Python")]
    #[allow(clippy::needless_pass_by_value, reason = "extracted from Python")]
    fn new(
        py: Python<'_>,
        jit_path: PathBuf,
        qubits: u32,
        cycle_seconds: Option<f64>,
        seed: Option<u64>,
        cycles: BTreeMap<String, Vec<usize>>,
        kept: BTreeMap<String, Vec<usize>>,
        idle: Vec<String>,
        tester: Option<Py<PyAny>>,
        partitions: Option<Vec<Vec<u32>>>,
        capacity: usize,
    ) -> PyResult<Self> {
        let cycle = cycle_seconds.map(|seconds| match Duration::try_from_secs_f64(seconds) {
            Ok(cycle) if !cycle.is_zero() => Ok(cycle),
            _ => Err(PyValueError::new_err("cycle_seconds must be at least a nanosecond")),
        });
        let cycle = cycle.transpose()?;
        let mut options = MachineOptions::new(qubits);
        options.capacity = capacity;
        if let Some(partitions) = partitions {
            let partition = |qubits: Vec<u32>| qubits.into_iter().map(Qubit).collect();
            options.partitions = partitions.into_iter().map(partition).collect();
            if options.partitions.iter().map(Vec::len).sum::<usize>() != qubits as usize {
                return Err(PyValueError::new_err("the partitions must have every qubit once"));
            }
        }
        py.detach(|| {
            let jit = read_library_types(jit_path).map_err(LiveError::from).map_err(to_pyerr)?;
            let library = describe(&jit, seed_or_random(seed), &cycles, &kept, &idle).map_err(to_pyerr)?;
            let library = Arc::new(library);
            let checks = CheckPlans::new(&jit).map_err(LiveError::from).map_err(to_pyerr)?;
            let clock = cycle.map_or_else(Clock::unpaced, Clock::stopped);
            let machine = if let Some(function) = tester {
                let tester = self::tester(function, Arc::clone(&library));
                Machine::start_tested(Arc::clone(&library), clock, &options, tester)
            } else {
                Machine::start(Arc::clone(&library), clock, &options)
            };
            let machine = machine.map_err(to_pyerr)?;
            if cycle.is_some() {
                machine.clock().start(Instant::now());
            }
            Ok(Self {
                machine,
                gadgets: Arc::new(Gadgets { library, checks }),
            })
        })
    }

    #[pyo3(signature = (gadget, qubits, *, start = None, readouts = vec![]))]
    #[allow(clippy::needless_pass_by_value, reason = "extracted from Python")]
    fn apply<'py>(
        &self,
        py: Python<'py>,
        gadget: &str,
        qubits: Vec<u32>,
        start: Option<Cycle>,
        readouts: Vec<Option<bool>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        // Without an event loop this fails, and the operation must not have taken its place then.
        let locals = bridge::get_current_locals(py)?;
        let qubits: Vec<Qubit> = qubits.into_iter().map(Qubit).collect();
        let operation = Operation {
            start,
            readouts: &readouts,
            ..Operation::new(self.gadgets.library.gadget(gadget).map_err(to_pyerr)?, &qubits)
        };
        // The tester may run in another thread, which then needs the interpreter before this one can go on. So nobody may wait for
        // the machine without detaching.
        let pending = py.detach(|| self.machine.submit(&operation));
        let pending = pending.map_err(|error| FAILURE.take().unwrap_or_else(|| to_pyerr(error)))?;
        let gadgets = Arc::clone(&self.gadgets);
        bridge::future_into_py_with_locals(py, locals, async move {
            let outcomes = pending.await.map_err(to_pyerr)?;
            Ok(PyLiveOutcomes { outcomes, gadgets })
        })
    }

    fn free(&self, py: Python<'_>, qubit: u32) -> PyResult<Cycle> {
        py.detach(|| self.machine.free(Qubit(qubit))).map_err(to_pyerr)
    }

    fn now(&self) -> Cycle {
        self.machine.clock().now()
    }

    fn wait<'py>(&self, py: Python<'py>, over: Cycle) -> PyResult<Bound<'py, PyAny>> {
        let machine = self.machine.clone();
        bridge::future_into_py(py, async move { machine.wait(over).await.map_err(to_pyerr) })
    }

    fn room<'py>(&self, py: Python<'py>, qubits: Vec<u32>, ahead: Cycle) -> PyResult<Bound<'py, PyAny>> {
        let machine = self.machine.clone();
        bridge::future_into_py(py, async move {
            let qubits: Vec<Qubit> = qubits.into_iter().map(Qubit).collect();
            machine.room(&qubits, ahead).await.map_err(to_pyerr)
        })
    }

    fn stop<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let machine = self.machine.clone();
        bridge::future_into_py(py, async move {
            let stopped = tokio::task::spawn_blocking(|| machine.stop()).await;
            let stopped = stopped.map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
            let statistics = stopped.map_err(to_pyerr)?;
            Python::attach(|py| Ok(dictionary(py, &statistics)?.unbind()))
        })
    }
}

fn dictionary<'py>(py: Python<'py>, statistics: &Statistics) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("operations", statistics.operations)?;
    result.set_item("inserted", statistics.inserted)?;
    result.set_item("late", statistics.late)?;
    result.set_item("latest_seconds", statistics.latest.as_secs_f64())?;
    result.set_item("gap", statistics.gap)?;
    Ok(result)
}

impl PyLiveOutcomes {
    fn bytes(&self, words: &[u64]) -> Vec<u8> {
        let gadget = self.gadgets.library.get(self.outcomes.placed.gadget);
        packed_bytes(words, gadget.map_or(0, |gadget| gadget.measurements.div_ceil(8))).collect()
    }
}

#[pymethods]
impl PyLiveOutcomes {
    #[getter]
    fn id(&self) -> u64 {
        self.outcomes.placed.id
    }

    #[getter]
    fn gadget(&self) -> &str {
        self.gadgets.library.name(self.outcomes.placed.gadget)
    }

    #[getter]
    fn qubits(&self) -> Vec<u32> {
        self.outcomes.placed.qubits.iter().map(|qubit| qubit.0).collect()
    }

    #[getter]
    fn inputs(&self) -> Vec<(u64, u64)> {
        self.outcomes.placed.inputs.clone()
    }

    #[getter]
    fn cycles(&self) -> (Cycle, Cycle) {
        (self.outcomes.placed.cycles.start, self.outcomes.placed.cycles.end)
    }

    #[getter]
    fn measurements(&self) -> Cow<'_, [u8]> {
        self.bytes(&self.outcomes.words).into()
    }

    #[getter]
    fn loss_mask(&self) -> Cow<'_, [u8]> {
        self.bytes(&self.outcomes.lost).into()
    }

    #[getter]
    fn late_seconds(&self) -> f64 {
        self.outcomes.late.as_secs_f64()
    }

    #[getter]
    fn inserted(&self) -> Vec<Self> {
        let gadgets = |outcomes| Self {
            outcomes,
            gadgets: Arc::clone(&self.gadgets),
        };
        self.outcomes.inserted.iter().flat_map(Idling::iter).map(gadgets).collect()
    }

    fn fired_checks(&self) -> PyResult<Vec<usize>> {
        let Gadgets { library, checks } = &*self.gadgets;
        if !self.outcomes.placed.inputs.is_empty() {
            return Err(PyValueError::new_err(format!(
                "the checks of {} depend on the gadgets before it",
                self.gadget()
            )));
        }
        let gtype = library.gadget_type(self.outcomes.placed.gadget);
        let (mut stabilizers, mut scratch) = (vec![], CheckScratch::default());
        let fired = checks.evaluate(gtype, &self.outcomes.words, &[], &mut stabilizers, &mut scratch);
        fired.map(<[usize]>::to_vec).map_err(|error| to_pyerr(error.into()))
    }

    fn __repr__(&self) -> String {
        let (start, end) = self.cycles();
        format!(
            "LiveOutcomes({} on {:?}, cycles {start} to {end})",
            self.gadget(),
            self.qubits()
        )
    }
}

#[pymethods]
impl PyLiveDecoder {
    #[new]
    fn new(controller: &PyJitController, machine: &PyLiveMachine) -> Self {
        let library = Arc::clone(&machine.gadgets.library);
        Self {
            decoder: LiveDecoder::new(Arc::clone(&controller.controller), library),
        }
    }

    fn submit<'py>(&self, py: Python<'py>, outcomes: &PyLiveOutcomes) -> PyResult<Bound<'py, PyAny>> {
        let locals = bridge::get_current_locals(py)?;
        let decoding = {
            let _runtime = bridge::get_runtime().enter();
            self.decoder.submit(outcomes.outcomes.clone())
        };
        bridge::future_into_py_with_locals(py, locals, async move {
            let readouts = decoding.await.map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
            readouts.map(|readouts| encode_message(&readouts)).map_err(status_to_pyerr)
        })
    }
}

/// Register the classes of this module.
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyLiveMachine>()?;
    module.add_class::<PyLiveOutcomes>()?;
    module.add_class::<PyLiveDecoder>()
}

#[cfg(test)]
#[path = "../../tests/unit/live_python_test.rs"]
mod tests;
