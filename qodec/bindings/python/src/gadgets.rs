//! Python bindings for the gadget surface: gadgets, circuits,
//! checks, and readouts.

use std::collections::{BTreeMap, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyInt, PyList, PyMapping, PyString, PyTuple};
use qodec::{Block, ParityTerm, Reference, ReferenceSegment, Wire};

use crate::codes::PyCode;
use crate::types::{PyInstruction, PyInstructionCall, PyInstructionSet, instruction_call_to_py};

#[allow(
    dead_code,
    reason = "Only the YAML loader needs the operand and width for diagnostics."
)]
#[path = "../../../src/wires.rs"]
mod wires;

// ── Reference wrapping ───────────────────────────────────────────────────────────

/// An authored path and its cached parsed fields, shared with the Rust model.
#[pyclass(name = "Reference", module = "qodec", frozen)]
pub struct PyReference {
    pub(crate) inner: Reference,
}

impl PyReference {
    pub(crate) fn from_inner(inner: Reference) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyReference {
    #[new]
    fn new(value: ReferenceArg) -> Self {
        Self::from_inner(value.0)
    }

    #[getter]
    fn path(&self) -> &str {
        self.inner.path()
    }

    #[getter]
    fn segments<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let owner = py.get_type::<Self>();
        let values = self
            .inner
            .segments()
            .iter()
            .map(|segment| match segment {
                ReferenceSegment::Field(name) => owner.getattr("Field")?.call1((name,)),
                ReferenceSegment::Key(value) => owner.getattr("Key")?.call1((value,)),
                ReferenceSegment::Index(value) => owner.getattr("Index")?.call1((*value,)),
                ReferenceSegment::Slice { start, stop, step } => owner
                    .getattr("Slice")?
                    .call_method1("_from_validated", (*start, *stop, *step)),
                ReferenceSegment::Union(indices) => owner.getattr("Union")?.call1((PyTuple::new(py, indices)?,)),
            })
            .collect::<PyResult<Vec<_>>>()?;
        PyTuple::new(py, values)
    }

    fn expand(slf: PyRef<'_, Self>) -> PyResult<Vec<Py<Self>>> {
        slf.inner
            .expand()
            .map(|inner| Py::new(slf.py(), Self::from_inner(inner)))
            .collect()
    }

    fn __str__(&self) -> &str {
        self.inner.path()
    }

    #[pyo3(name = "_repr_pretty_")]
    fn repr_pretty(slf: &Bound<'_, Self>, printer: &Bound<'_, PyAny>, cycle: bool) -> PyResult<()> {
        crate::display::pretty(slf.as_any(), printer, cycle)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "Reference({})",
            PyString::new(py, self.inner.path()).repr()?.extract::<String>()?
        ))
    }

    fn __hash__(&self) -> u64 {
        let mut hasher = DefaultHasher::new();
        self.inner.hash(&mut hasher);
        hasher.finish()
    }

    fn __richcmp__(&self, other: &Bound<'_, PyAny>, operation: pyo3::basic::CompareOp) -> PyResult<Py<PyAny>> {
        let py = other.py();
        let equal = if let Ok(reference) = other.extract::<PyRef<'_, Self>>() {
            self.inner == reference.inner
        } else {
            return Ok(py.NotImplemented());
        };
        let result = match operation {
            pyo3::basic::CompareOp::Eq => equal,
            pyo3::basic::CompareOp::Ne => !equal,
            _ => return Ok(py.NotImplemented()),
        };
        Ok(result.into_pyobject(py)?.to_owned().into_any().unbind())
    }
}

/// A property-path reference accepted from Python as either a plain `str`
/// or a `Reference` value object. Existing values retain their parsed fields.
struct ReferenceArg(Reference);

impl<'py> FromPyObject<'_, 'py> for ReferenceArg {
    type Error = PyErr;

    fn extract(object: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        if let Ok(reference) = object.extract::<PyRef<'_, PyReference>>() {
            return Ok(Self(reference.inner.clone()));
        }
        let text = object.extract::<String>()?;
        Reference::parse(&text)
            .map(Self)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }
}

/// Retain validated references extracted from the Python inputs.
struct ParityTermArg(ParityTerm);

impl<'py> FromPyObject<'_, 'py> for ParityTermArg {
    type Error = PyErr;

    fn extract(object: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        if object.is_instance_of::<PyBool>() {
            return Err(PyValueError::new_err(
                "parity constants must be integer 0 or 1, not booleans",
            ));
        }
        if object.is_instance_of::<PyInt>() {
            return match object.extract::<i64>()? {
                0 => Ok(Self(ParityTerm::Bit(false))),
                1 => Ok(Self(ParityTerm::Bit(true))),
                _ => Err(PyValueError::new_err("parity constants must be integer 0 or 1")),
            };
        }
        let reference = ReferenceArg::extract(object)?.0;
        parity_reference(reference).map(|reference| Self(reference.into()))
    }
}

fn parity_reference(reference: Reference) -> PyResult<Reference> {
    ParityTerm::Reference(reference.clone())
        .validate()
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(reference)
}

fn equations_from_py(rows: Vec<Vec<ParityTermArg>>) -> Vec<qodec::ParityEquation> {
    rows.into_iter()
        .map(|row| row.into_iter().map(|reference| reference.0).collect())
        .collect()
}

struct FramesArg(BTreeMap<Reference, Vec<ParityTermArg>>);

impl<'py> FromPyObject<'_, 'py> for FramesArg {
    type Error = PyErr;

    fn extract(object: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        let mapping = object.cast::<PyMapping>()?;
        let mut entries = BTreeMap::new();
        for item in mapping.items()?.iter() {
            let (target, terms): (ReferenceArg, Vec<ParityTermArg>) = item.extract()?;
            if entries.contains_key(&target.0) {
                return Err(PyValueError::new_err(format!(
                    "duplicate frame target '{}'",
                    target.0.path()
                )));
            }
            entries.insert(target.0, terms);
        }
        Ok(Self(entries))
    }
}

fn frames_from_py(
    frames: BTreeMap<Reference, Vec<ParityTermArg>>,
) -> PyResult<BTreeMap<qodec::Reference, qodec::ParityEquation>> {
    frames
        .into_iter()
        .map(|(target, terms)| {
            let target = parity_reference(target)?;
            Ok((target, terms.into_iter().map(|term| term.0).collect()))
        })
        .collect()
}

/// Wrap each reference of each parity equation (`checks` / `readouts`) in `Reference`.
pub(crate) fn wrap_equation<'py>(py: Python<'py>, equation: &[ParityTerm]) -> PyResult<Bound<'py, PyTuple>> {
    let terms = equation
        .iter()
        .map(|term| match term {
            ParityTerm::Reference(inner) => Py::new(py, PyReference::from_inner(inner.clone())).map(Py::into_any),
            ParityTerm::Bit(value) => Ok(u8::from(*value).into_pyobject(py)?.into_any().unbind()),
        })
        .collect::<PyResult<Vec<_>>>()?;
    PyTuple::new(py, terms)
}

fn wrap_equations<'py>(py: Python<'py>, equations: &[qodec::ParityEquation]) -> PyResult<Bound<'py, PyTuple>> {
    let rows = equations
        .iter()
        .map(|equation| wrap_equation(py, equation))
        .collect::<PyResult<Vec<_>>>()?;
    PyTuple::new(py, rows)
}

/// Copy authored readout data, leaving positions and roles to the destination gadget.
fn readouts_from_py(value: &[Bound<'_, PyAny>]) -> PyResult<Vec<qodec::ReadoutSpec>> {
    let mut out = Vec::with_capacity(value.len());
    for item in value {
        if let Ok(readout) = item.extract::<PyRef<'_, PyReadout>>() {
            out.push(readout.inner.to_spec());
        } else if let Ok(dict) = item.cast::<PyMapping>() {
            if dict.len()? != 1 {
                return Err(PyValueError::new_err(
                    "a named readout must be a single-key {name: parity-equation} mapping",
                ));
            }
            let key = dict.keys()?.get_item(0)?;
            let val = dict.get_item(&key)?;
            let name: String = key.extract()?;
            let equation: Vec<ParityTermArg> = val.extract()?;
            out.push(qodec::ReadoutSpec {
                name: Some(name),
                equation: equation.into_iter().map(|reference| reference.0).collect(),
            });
        } else {
            let equation = item.extract::<Vec<ParityTermArg>>().map_err(|error| {
                if error.is_instance_of::<PyValueError>(item.py()) {
                    error
                } else {
                    PyValueError::new_err(
                        "each readout must be a Readout, a parity equation (a sequence of property-path references), \
                         or a single-key {name: parity-equation} mapping",
                    )
                }
            })?;
            out.push(qodec::ReadoutSpec {
                name: None,
                equation: equation.into_iter().map(|reference| reference.0).collect(),
            });
        }
    }
    Ok(out)
}

/// A gadget output equation with its position, optional name, and flag role.
///
/// Returned by ``Gadget.readouts`` and accepted by its constructor and setter.
/// Position and role are assigned by the destination gadget.
#[pyclass(name = "Readout", module = "qodec.gadgets", frozen)]
pub struct PyReadout {
    pub(crate) inner: qodec::Readout,
}

#[pymethods]
impl PyReadout {
    /// Index in ``Gadget.readouts``, addressed as ``readouts[i]``.
    #[getter]
    fn position(&self) -> usize {
        self.inner.position
    }

    /// The authored name, or `None` if the entry is anonymous.
    ///
    /// Independent of `is_flag`: an observable may be named too.
    #[getter]
    fn name(&self) -> Option<&str> {
        self.inner.name.as_deref()
    }

    /// Whether this position follows the implemented instruction's observe outcomes.
    #[getter]
    fn is_flag(&self) -> bool {
        self.inner.is_flag
    }

    /// The parity terms as an immutable tuple of references and integer bits.
    #[getter]
    fn equation<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        wrap_equation(py, &self.inner.equation)
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .extract::<PyRef<'_, Self>>()
            .is_ok_and(|other| self.inner == other.inner)
    }

    fn __str__(&self, py: Python<'_>) -> PyResult<String> {
        let value = pythonize::pythonize(py, &self.inner.to_spec())?;
        let options = PyDict::new(py);
        options.set_item("ensure_ascii", false)?;
        py.import("json")?
            .call_method("dumps", (value,), Some(&options))?
            .extract()
    }

    #[pyo3(name = "_repr_pretty_")]
    fn repr_pretty(slf: &Bound<'_, Self>, printer: &Bound<'_, PyAny>, cycle: bool) -> PyResult<()> {
        crate::display::pretty(slf.as_any(), printer, cycle)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let is_flag = if self.inner.is_flag { "True" } else { "False" };
        let name = match &self.inner.name {
            Some(name) => PyString::new(py, name).repr()?.extract::<String>()?,
            None => "None".to_owned(),
        };
        let terms = self
            .inner
            .equation
            .iter()
            .map(|term| match term {
                ParityTerm::Reference(reference) => reference
                    .path()
                    .into_pyobject(py)
                    .map(|value| value.into_any().unbind()),
                ParityTerm::Bit(value) => u8::from(*value)
                    .into_pyobject(py)
                    .map(|value| value.into_any().unbind()),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let equation = PyList::new(py, terms)?.repr()?.extract::<String>()?;
        Ok(format!(
            "Readout(position={}, name={name}, is_flag={is_flag}, equation={equation})",
            self.inner.position
        ))
    }
}

fn readouts_to_py<'py>(
    py: Python<'py>,
    readouts: &[qodec::ReadoutSpec],
    observe_count: usize,
) -> PyResult<Bound<'py, PyTuple>> {
    let values = qodec::Readout::resolve_list(readouts, observe_count)
        .into_iter()
        .map(|inner| Py::new(py, PyReadout { inner }))
        .collect::<PyResult<Vec<_>>>()?;
    PyTuple::new(py, values)
}

// ── Gadgets ─────────────────────────────────────────────────────────────────

fn extract_circuit_wire(item: &Bound<'_, PyAny>, instruction_set: &PyInstructionSet) -> PyResult<Wire> {
    if item.is_instance_of::<PyTuple>() {
        let (label, block) = item.extract()?;
        return Ok(Wire { label, block });
    }
    if item.is_instance_of::<PyString>() {
        let label: String = item.extract()?;
        let [sole] = instruction_set.blocks.as_slice() else {
            return Err(PyValueError::new_err(format!(
                "circuit wire {label:?} omits its block type, and instruction set {:?} declares {} block types (shorthand requires exactly one)",
                instruction_set.name,
                instruction_set.blocks.len()
            )));
        };
        return Ok(Wire {
            label,
            block: sole.name.clone(),
        });
    }
    if item.hasattr("keys")? {
        let map = crate::collections::mapping(item)?;
        let dict = map.cast::<PyDict>()?;
        if dict.len() != 1 {
            return Err(PyValueError::new_err(
                "a circuit wire mapping in a sequence must contain exactly one label and block type",
            ));
        }
        let (label, block) = dict.iter().next().expect("checked length 1");
        return Ok(Wire {
            label: label.extract()?,
            block: block.extract()?,
        });
    }
    Err(PyTypeError::new_err(
        "expected a (label, block) pair, a label, or a single-entry wire mapping",
    ))
}

fn extract_circuit_wires(value: &Bound<'_, PyAny>, instruction_set: &PyInstructionSet) -> PyResult<Vec<Wire>> {
    if value.is_instance_of::<PyString>() || value.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(
            "circuit wires must be a mapping or sequence of wires, not str or bytes",
        ));
    }
    let entries = if value.hasattr("keys")? {
        crate::collections::mapping(value)?.cast::<PyDict>()?.items().into_any()
    } else {
        value.clone()
    };
    let wires = entries
        .try_iter()?
        .map(|item| extract_circuit_wire(&item?, instruction_set))
        .collect::<PyResult<Vec<_>>>()?;
    let mut seen = HashSet::with_capacity(wires.len());
    for Wire { label, .. } in &wires {
        if !seen.insert(label) {
            return Err(PyValueError::new_err(format!("duplicate circuit wire label {label:?}")));
        }
    }
    Ok(wires)
}

fn default_wires_for_codes(
    py: Python<'_>,
    codes: &[Py<PyCode>],
    instruction_set: &PyInstructionSet,
) -> Option<Vec<Wire>> {
    if codes.is_empty() {
        return Some(Vec::new());
    }
    let [sole] = instruction_set.blocks.as_slice() else {
        return None;
    };
    let widths = codes.iter().map(|code| code.borrow(py).to_arc().physical_qubit_count());
    let count = wires::count(sole, widths).ok()?;
    wires::sequential(sole, count).ok()
}

fn wires_to_py<'py>(py: Python<'py>, wires: &[Wire]) -> PyResult<Bound<'py, PyList>> {
    let wire_type = py.import("qodec.gadgets")?.getattr("Wire")?;
    let values = PyList::empty(py);
    for wire in wires {
        values.append(wire_type.call1((&wire.label, &wire.block))?)?;
    }
    Ok(values)
}

/// Source text, ordered input and output wires, and a shared instruction set, with an optional format tag.
///
/// Construction stores the text without reading a file or parsing it.
/// ``calls``, ``blocks``, and ``readouts`` parse the current source
/// on access and raise ``ValueError`` on unsupported formats, parse failures,
/// or a call naming an instruction the instruction set does not declare.
#[pyclass(name = "Circuit", module = "qodec.gadgets")]
pub struct PyCircuit {
    /// The target instruction set the circuit source calls into.
    pub(crate) instruction_set: Py<PyInstructionSet>,
    /// The circuit source, verbatim.
    pub(crate) source: String,
    /// Optional explicit source format (`stim` / `openqasm`). `None`
    /// leaves the format to be inferred from the source on demand.
    pub(crate) format: Option<String>,
    /// Only an omitted, not yet inferred side is `None`. An empty list is a layout.
    inputs: Option<Vec<Wire>>,
    outputs: Option<Vec<Wire>>,
}

impl PyCircuit {
    fn owned_copy(py: Python<'_>, circuit: &Py<Self>) -> PyResult<Py<Self>> {
        Py::new(py, circuit.try_borrow(py)?.copy_shell(py))
    }

    pub(crate) fn input_wires(&self) -> &[Wire] {
        self.inputs.as_deref().unwrap_or_default()
    }

    pub(crate) fn output_wires(&self) -> &[Wire] {
        self.outputs.as_deref().unwrap_or_default()
    }

    /// The core circuit this wrapper mirrors, for the derived accessors.
    pub(crate) fn resolved(&self, py: Python<'_>) -> qodec::Circuit {
        qodec::Circuit {
            instruction_set: self.instruction_set.borrow(py).to_arc(py),
            source: self.source.clone(),
            format: self.format.clone(),
            inputs: self.input_wires().to_vec(),
            outputs: self.output_wires().to_vec(),
        }
    }
}

#[pymethods]
impl PyCircuit {
    #[new]
    #[pyo3(signature = (instruction_set, source, *, format = None, inputs = None, outputs = None))]
    fn new(
        py: Python<'_>,
        instruction_set: Py<PyInstructionSet>,
        source: String,
        format: Option<String>,
        inputs: Option<Bound<'_, PyAny>>,
        outputs: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let extract = |value| extract_circuit_wires(value, &instruction_set.borrow(py));
        let inputs = inputs.as_ref().map(extract).transpose()?;
        let outputs = outputs.as_ref().map(extract).transpose()?;
        Ok(Self {
            instruction_set,
            source,
            format,
            inputs,
            outputs,
        })
    }

    #[getter]
    fn instruction_set(&self, py: Python<'_>) -> Py<PyInstructionSet> {
        self.instruction_set.clone_ref(py)
    }

    #[pyo3(name = "_copy_shell")]
    fn copy_shell(&self, py: Python<'_>) -> Self {
        Self {
            instruction_set: self.instruction_set.clone_ref(py),
            source: self.source.clone(),
            format: self.format.clone(),
            inputs: self.inputs.clone(),
            outputs: self.outputs.clone(),
        }
    }

    #[pyo3(name = "_replace_fields")]
    fn replace_fields<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let fields = PyDict::new(py);
        fields.set_item("instruction_set", self.instruction_set.clone_ref(py))?;
        fields.set_item("source", &self.source)?;
        fields.set_item("format", &self.format)?;
        if let Some(inputs) = &self.inputs {
            fields.set_item("inputs", wires_to_py(py, inputs)?)?;
        }
        if let Some(outputs) = &self.outputs {
            fields.set_item("outputs", wires_to_py(py, outputs)?)?;
        }
        Ok(fields)
    }

    #[setter]
    fn set_instruction_set(&mut self, value: Py<PyInstructionSet>) {
        self.instruction_set = value;
    }

    #[getter]
    fn source(&self) -> &str {
        &self.source
    }

    #[setter]
    fn set_source(&mut self, value: String) {
        self.source = value;
    }

    #[getter]
    fn format(&self) -> Option<&str> {
        self.format.as_deref()
    }

    #[setter]
    fn set_format(&mut self, value: Option<String>) {
        self.format = value;
    }

    #[getter]
    fn inputs<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        crate::collections::view(slf.as_any(), "inputs", false)
    }

    #[pyo3(name = "_get_inputs")]
    fn get_inputs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        wires_to_py(py, self.input_wires())
    }

    #[setter]
    fn set_inputs(slf: &Bound<'_, Self>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let py = slf.py();
        let instruction_set = slf.borrow().instruction_set.clone_ref(py);
        let wires = extract_circuit_wires(value, &instruction_set.borrow(py))?;
        slf.borrow_mut().inputs = Some(wires);
        Ok(())
    }

    #[getter]
    fn outputs<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        crate::collections::view(slf.as_any(), "outputs", false)
    }

    #[pyo3(name = "_get_outputs")]
    fn get_outputs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        wires_to_py(py, self.output_wires())
    }

    #[setter]
    fn set_outputs(slf: &Bound<'_, Self>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let py = slf.py();
        let instruction_set = slf.borrow().instruction_set.clone_ref(py);
        let wires = extract_circuit_wires(value, &instruction_set.borrow(py))?;
        slf.borrow_mut().outputs = Some(wires);
        Ok(())
    }

    /// The format tag if set, otherwise the one inferred from the source.
    #[getter]
    fn effective_format(&self, py: Python<'_>) -> String {
        self.resolved(py).effective_format().to_owned()
    }

    #[pyo3(signature = (*, parser = None))]
    fn calls(&self, py: Python<'_>, parser: Option<Py<PyAny>>) -> PyResult<Vec<PyInstructionCall>> {
        let circuit = self.resolved(py);
        let calls = crate::parsers::with_errors(|| match parser {
            Some(parser) => circuit.calls_with(|source, target| {
                crate::parsers::invoke(py, parser.bind(py), source, target).map_err(crate::parsers::callback_error)
            }),
            None => circuit.calls(),
        })?;
        Ok(calls.iter().map(instruction_call_to_py).collect())
    }

    /// Distinct block labels in first-appearance order.
    ///
    /// Multi-qubit blocks are not expanded into individual qubits.
    /// These are labels, not physical addresses or a simulator size.
    #[getter]
    fn blocks(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        crate::parsers::with_errors(|| self.resolved(py).blocks())
    }

    /// One entry per output bit this circuit produces, in record
    /// order, so the list index is the ``i`` of a ``circuit.readouts[i]``
    /// reference.
    ///
    /// Each call contributes its ``observe`` outcomes first, then its declared
    /// flags. Entries are `Outcome` or `Flag`; neither carries its own
    /// position, so ``enumerate`` it rather than filtering first.
    #[getter]
    fn readouts(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        let readouts = crate::parsers::with_errors(|| self.resolved(py).readouts())?;
        readouts
            .into_iter()
            .map(|readout| match readout {
                qodec::CircuitReadout::Outcome {
                    instruction,
                    observable,
                } => Py::new(
                    py,
                    PyOutcome {
                        instruction,
                        observable: observable.0,
                    },
                )
                .map(|value: Py<PyOutcome>| value.into_any()),
                qodec::CircuitReadout::Flag { instruction, name } => {
                    Py::new(py, PyFlag { instruction, name }).map(|value: Py<PyFlag>| value.into_any())
                }
            })
            .collect()
    }

    fn __eq__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> bool {
        other
            .extract::<PyRef<'_, PyCircuit>>()
            .is_ok_and(|other| circuit_struct_eq(self, &other, py))
    }

    fn __repr__(&self, py: Python<'_>) -> String {
        format!("Circuit(instruction_set={:?})", self.instruction_set.borrow(py).name)
    }

    fn __str__(&self, py: Python<'_>) -> String {
        self.resolved(py).to_string()
    }

    #[pyo3(name = "_repr_pretty_")]
    fn repr_pretty(slf: &Bound<'_, Self>, printer: &Bound<'_, PyAny>, cycle: bool) -> PyResult<()> {
        crate::display::pretty(slf.as_any(), printer, cycle)
    }
}

/// One output bit from a circuit call's ``observe`` action.
#[pyclass(name = "Outcome", module = "qodec.gadgets", frozen)]
pub struct PyOutcome {
    instruction: usize,
    observable: String,
}

#[pymethods]
impl PyOutcome {
    /// Index into `Circuit.calls` of the call that produced this bit.
    #[getter]
    fn instruction(&self) -> usize {
        self.instruction
    }

    /// The observable as declared by the called instruction, not rewritten
    /// with this call's circuit labels.
    #[getter]
    fn observable(&self) -> &str {
        &self.observable
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .extract::<PyRef<'_, Self>>()
            .is_ok_and(|other| self.instruction == other.instruction && self.observable == other.observable)
    }

    fn __repr__(&self) -> String {
        format!(
            "Outcome(instruction={}, observable={:?})",
            self.instruction, self.observable
        )
    }
}

/// One output bit from a circuit call's declared flags.
#[pyclass(name = "Flag", module = "qodec.gadgets", frozen)]
pub struct PyFlag {
    instruction: usize,
    name: String,
}

#[pymethods]
impl PyFlag {
    /// Index into `Circuit.calls` of the call that produced this bit.
    #[getter]
    fn instruction(&self) -> usize {
        self.instruction
    }

    /// The flag's declared name on the called instruction.
    #[getter]
    fn name(&self) -> &str {
        &self.name
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .extract::<PyRef<'_, Self>>()
            .is_ok_and(|other| self.instruction == other.instruction && self.name == other.name)
    }

    fn __repr__(&self) -> String {
        format!("Flag(instruction={}, name={:?})", self.instruction, self.name)
    }
}

/// A shared code as used at one input or output of a gadget.
#[pyclass(name = "OperandEncoding", module = "qodec.gadgets", extends = PyCode)]
pub struct PyOperandEncoding {
    gadget: Py<PyGadget>,
    #[pyo3(get, name = "_code")]
    code: Py<PyCode>,
    is_input: bool,
    index: usize,
}

/// Supplying an encoding as a code must not bind its source gadget to the new owner.
pub(crate) fn declaration(py: Python<'_>, code: Py<PyCode>) -> Py<PyCode> {
    if let Ok(encoding) = code.bind(py).cast::<PyOperandEncoding>() {
        encoding.borrow().code.clone_ref(py)
    } else {
        code
    }
}

#[pymethods]
impl PyOperandEncoding {
    fn __repr__(&self, py: Python<'_>) -> String {
        format!("OperandEncoding({:?})", self.code.borrow(py).to_arc().name)
    }

    /// The ordered circuit wires carrying this operand's code.
    #[getter]
    fn support<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let gadget = self.gadget.borrow(py);
        let codes = gadget.operand_codes(py, self.is_input);
        if !codes.get(self.index).is_some_and(|code| code.is(&self.code)) {
            return Err(PyValueError::new_err("the code is no longer bound to this operand"));
        }
        let circuit = gadget.circuit.borrow(py);
        let (side, wires) = if self.is_input {
            ("input", circuit.input_wires())
        } else {
            ("output", circuit.output_wires())
        };
        let widths = codes.iter().map(|code| code.borrow(py).to_arc().physical_qubit_count());
        let target = circuit.instruction_set.borrow(py);
        let supports =
            wires::partition(side, codes.len(), widths, wires, &target.blocks).map_err(PyValueError::new_err)?;
        Ok(wires_to_py(py, supports[self.index])?.to_tuple())
    }
}

#[pyclass(name = "Gadget", module = "qodec")]
pub struct PyGadget {
    pub(crate) implements: Py<PyInstruction>,
    #[pyo3(get, set, name = "_circuit")]
    pub(crate) circuit: Py<PyCircuit>,
    #[pyo3(get, set, name = "_inputs")]
    pub(crate) inputs: Vec<Py<PyCode>>,
    #[pyo3(get, set, name = "_outputs")]
    pub(crate) outputs: Vec<Py<PyCode>>,
    /// Bindings from implemented-instruction parameter names to the
    /// circuit-source parameters they forward into (`{"theta": "angle"}`).
    pub(crate) parameter_bindings: BTreeMap<String, String>,
    /// Deterministic syndrome checks, retaining parsed reference expressions.
    pub(crate) checks: Vec<qodec::ParityEquation>,
    /// Terminal readouts the gadget exposes, as one positional list: the
    /// implemented instruction's `observe` outcomes first (the observables),
    /// then its `flags:` flags (each a single parity). Each entry carries an
    /// optional name. At the Python boundary it is a
    /// `list[list[ReferenceLike] | dict[str, list[ReferenceLike]]]`.
    pub(crate) readouts: Vec<qodec::ReadoutSpec>,
    pub(crate) frames: BTreeMap<qodec::Reference, qodec::ParityEquation>,
    /// Free-form, qodec-opaque annotations (see [`qodec::Metadata`]).
    pub(crate) metadata: qodec::Metadata,
}

impl PyGadget {
    pub(crate) fn owned_copy(py: Python<'_>, gadget: &Py<Self>) -> PyResult<Py<Self>> {
        Py::new(py, gadget.try_borrow(py)?.copy_shell(py)?)
    }

    fn encodings<'py>(slf: &Bound<'py, Self>, is_input: bool) -> PyResult<Bound<'py, PyTuple>> {
        let py = slf.py();
        let gadget = slf.borrow();
        let codes = gadget.operand_codes(py, is_input);
        let mut encodings = Vec::with_capacity(codes.len());
        for (index, code) in codes.iter().enumerate() {
            let encoding = PyOperandEncoding {
                gadget: slf.clone().unbind(),
                code: code.clone_ref(py),
                is_input,
                index,
            };
            encodings.push(Py::new(py, (encoding, code.borrow(py).clone()))?);
        }
        PyTuple::new(py, encodings)
    }

    /// A live instruction edit can leave a side without a matching code sequence.
    pub(crate) fn operand_codes(&self, py: Python<'_>, is_input: bool) -> &[Py<PyCode>] {
        let instruction = self.implements.borrow(py);
        let (codes, operands) = if is_input {
            (&self.inputs, &instruction.inner.inputs)
        } else {
            (&self.outputs, &instruction.inner.outputs)
        };
        if codes.len() == operands.len() { codes } else { &[] }
    }

    /// Infer each omitted side once, after all its operand codes are bound.
    pub(crate) fn infer_missing_wires(&self, py: Python<'_>) {
        let circuit = &mut *self.circuit.borrow_mut(py);
        if circuit.inputs.is_some() && circuit.outputs.is_some() {
            return;
        }
        let instruction = self.implements.borrow(py);
        let target = circuit.instruction_set.borrow(py);
        if circuit.inputs.is_none() && self.inputs.len() == instruction.inner.inputs.len() {
            circuit.inputs = default_wires_for_codes(py, &self.inputs, &target);
        }
        if circuit.outputs.is_none() && self.outputs.len() == instruction.inner.outputs.len() {
            circuit.outputs = default_wires_for_codes(py, &self.outputs, &target);
        }
    }

    /// Materialize a resolved `Gadget` snapshot of the current state.
    pub fn to_resolved(&self, py: Python<'_>) -> qodec::Gadget {
        let checks: Vec<qodec::ParityEquation> = self.checks.clone();
        let circuit = self.circuit.borrow(py).resolved(py);
        let implements = self.implements.borrow(py).inner.clone();
        let readouts = qodec::Readout::resolve_list(&self.readouts, implements.observe_count());
        qodec::Gadget {
            implements,
            circuit,
            inputs: self.inputs.iter().map(|code| code.borrow(py).to_arc()).collect(),
            outputs: self.outputs.iter().map(|code| code.borrow(py).to_arc()).collect(),
            parameter_bindings: self.parameter_bindings.clone(),
            checks,
            readouts,
            frames: self.frames.clone(),
            metadata: self.metadata.clone(),
        }
    }

    /// Build a `PyGadget` from a resolved `Gadget`, sharing the supplied
    /// instruction, instruction set, and code cells for identity.
    pub fn from_resolved(
        gadget: &qodec::Gadget,
        implements: Py<PyInstruction>,
        instruction_set: Py<PyInstructionSet>,
        codes_by_name: &BTreeMap<String, Py<PyCode>>,
        py: Python<'_>,
    ) -> PyResult<Self> {
        let shared_code = |code: &std::sync::Arc<qodec::Code>| {
            codes_by_name
                .get(&code.name)
                .map(|shared| shared.clone_ref(py))
                .ok_or_else(|| PyValueError::new_err(format!("internal: code '{}' not found", code.name)))
        };
        let circuit = Py::new(
            py,
            PyCircuit {
                instruction_set,
                source: gadget.circuit.source.clone(),
                format: gadget.circuit.format.clone(),
                inputs: Some(gadget.circuit.inputs.clone()),
                outputs: Some(gadget.circuit.outputs.clone()),
            },
        )?;
        Ok(Self {
            implements,
            circuit,
            inputs: gadget.inputs.iter().map(shared_code).collect::<PyResult<_>>()?,
            outputs: gadget.outputs.iter().map(shared_code).collect::<PyResult<_>>()?,
            parameter_bindings: gadget.parameter_bindings.clone(),
            checks: gadget.checks.clone(),
            readouts: gadget.readouts.iter().map(qodec::Readout::to_spec).collect(),
            frames: gadget.frames.clone(),
            metadata: gadget.metadata.clone(),
        })
    }
}

/// Structural equality of two circuits: same source, format, ordered wires, and an
/// instruction set whose underlying definition matches (by value, not cell identity).
fn circuit_struct_eq(a: &PyCircuit, b: &PyCircuit, py: Python<'_>) -> bool {
    a.source == b.source
        && a.format == b.format
        && a.input_wires() == b.input_wires()
        && a.output_wires() == b.output_wires()
        && a.instruction_set.borrow(py).to_inner(py) == b.instruction_set.borrow(py).to_inner(py)
}

impl PyGadget {
    /// Structural (value) equality over every field, dereferencing shared
    /// `Py<...>` cells so that two gadgets compare equal when their
    /// contents match regardless of cell identity. Reused by `PyLayer`.
    pub(crate) fn struct_eq(&self, other: &PyGadget, py: Python<'_>) -> bool {
        self.implements.borrow(py).inner == other.implements.borrow(py).inner
            && circuit_struct_eq(&self.circuit.borrow(py), &other.circuit.borrow(py), py)
            && self.inputs.len() == other.inputs.len()
            && self.outputs.len() == other.outputs.len()
            && self
                .inputs
                .iter()
                .chain(&self.outputs)
                .zip(other.inputs.iter().chain(&other.outputs))
                .all(|(a, b)| a.borrow(py).to_arc() == b.borrow(py).to_arc())
            && self.parameter_bindings == other.parameter_bindings
            && self.checks == other.checks
            && self.readouts == other.readouts
            && self.frames == other.frames
            && self.metadata == other.metadata
    }
}

#[pymethods]
impl PyGadget {
    /// Resolve an address relative to this gadget without interpreting circuit source.
    fn resolve(slf: &Bound<'_, Self>, path: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let node = slf.py().import("qodec._nodes")?.getattr("Node")?;
        Ok(node.call_method1("_create", (slf, path))?.unbind())
    }

    #[new]
    #[pyo3(signature = (
        implements,
        circuit,
        *,
        inputs = None,
        outputs = None,
        checks = Vec::new(),
        readouts = None,
        frames = None,
        parameter_bindings = None,
        metadata = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        implements: Py<PyInstruction>,
        circuit: Py<PyCircuit>,
        inputs: Option<Vec<Py<PyCode>>>,
        outputs: Option<Vec<Py<PyCode>>>,
        checks: Vec<Vec<ParityTermArg>>,
        readouts: Option<Vec<Bound<'_, PyAny>>>,
        frames: Option<FramesArg>,
        parameter_bindings: Option<BTreeMap<String, String>>,
        metadata: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let instruction = implements.borrow(py);
        for (side, codes, operands) in [
            ("inputs", &inputs, &instruction.inner.inputs),
            ("outputs", &outputs, &instruction.inner.outputs),
        ] {
            if let Some(codes) = codes
                && codes.len() != operands.len()
            {
                return Err(PyValueError::new_err(format!(
                    "{side} must contain one code per operand: expected {}, got {}",
                    operands.len(),
                    codes.len()
                )));
            }
        }
        drop(instruction);
        let readouts = match readouts {
            Some(list) => readouts_from_py(&list)?,
            None => Vec::new(),
        };
        let gadget = Self {
            implements,
            circuit: PyCircuit::owned_copy(py, &circuit)?,
            inputs: inputs
                .unwrap_or_default()
                .into_iter()
                .map(|code| declaration(py, code))
                .collect(),
            outputs: outputs
                .unwrap_or_default()
                .into_iter()
                .map(|code| declaration(py, code))
                .collect(),
            parameter_bindings: parameter_bindings.unwrap_or_default(),
            checks: equations_from_py(checks),
            readouts,
            frames: frames
                .map(|value| frames_from_py(value.0))
                .transpose()?
                .unwrap_or_default(),
            metadata: crate::metadata_from_py(metadata.as_ref())?,
        };
        gadget.infer_missing_wires(py);
        Ok(gadget)
    }

    #[getter]
    fn implements(&self, py: Python<'_>) -> Py<PyInstruction> {
        self.implements.clone_ref(py)
    }

    #[setter]
    fn set_implements(&mut self, py: Python<'_>, value: Py<PyInstruction>) -> PyResult<()> {
        if self.implements.borrow(py).inner.mnemonic != value.borrow(py).inner.mnemonic {
            return Err(PyValueError::new_err(
                "replacing implements cannot change the gadget mnemonic",
            ));
        }
        self.implements = value;
        self.infer_missing_wires(py);
        Ok(())
    }

    #[getter]
    fn circuit(&self, py: Python<'_>) -> Py<PyCircuit> {
        self.circuit.clone_ref(py)
    }

    #[setter]
    fn set_circuit(&mut self, py: Python<'_>, value: Py<PyCircuit>) -> PyResult<()> {
        self.circuit = PyCircuit::owned_copy(py, &value)?;
        self.infer_missing_wires(py);
        Ok(())
    }

    #[getter]
    fn inputs<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        Self::encodings(slf, true)
    }

    #[getter]
    fn outputs<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        Self::encodings(slf, false)
    }

    #[pyo3(name = "_replace_fields")]
    fn replace_fields<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let fields = PyDict::new(py);
        fields.set_item("implements", self.implements.clone_ref(py))?;
        fields.set_item("circuit", self.circuit.clone_ref(py))?;
        if !self.inputs.is_empty() {
            fields.set_item("inputs", &self.inputs)?;
        }
        if !self.outputs.is_empty() {
            fields.set_item("outputs", &self.outputs)?;
        }
        fields.set_item("checks", self.get_checks(py)?)?;
        fields.set_item("readouts", self.get_readouts(py)?)?;
        fields.set_item("frames", self.get_frames(py)?)?;
        fields.set_item("parameter_bindings", self.get_parameter_bindings())?;
        fields.set_item("metadata", self.get_metadata(py)?)?;
        Ok(fields)
    }

    #[getter]
    fn parameter_bindings<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        crate::collections::view(slf.as_any(), "parameter_bindings", true)
    }

    #[pyo3(name = "_get_parameter_bindings")]
    fn get_parameter_bindings(&self) -> BTreeMap<String, String> {
        self.parameter_bindings.clone()
    }

    #[setter]
    fn set_parameter_bindings(slf: &Bound<'_, Self>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let bindings = crate::collections::mapping(value)?.extract()?;
        slf.borrow_mut().parameter_bindings = bindings;
        Ok(())
    }

    #[getter]
    fn metadata<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        crate::collections::view(slf.as_any(), "metadata", true)
    }

    #[pyo3(name = "_get_metadata")]
    fn get_metadata<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::metadata_to_py(py, &self.metadata)
    }

    #[setter]
    fn set_metadata(slf: &Bound<'_, Self>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let metadata = crate::metadata_from_py(Some(value))?;
        slf.borrow_mut().metadata = metadata;
        Ok(())
    }

    #[getter]
    fn checks<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        crate::collections::view(slf.as_any(), "checks", false)
    }

    #[pyo3(name = "_get_checks")]
    fn get_checks<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        wrap_equations(py, &self.checks)
    }

    #[setter]
    fn set_checks(&mut self, value: Vec<Vec<ParityTermArg>>) {
        self.checks = equations_from_py(value);
    }

    #[getter]
    fn frames<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        crate::collections::view(slf.as_any(), "frames", true)
    }

    #[pyo3(name = "_get_frames")]
    fn get_frames<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let result = PyDict::new(py);
        for (target, equation) in &self.frames {
            result.set_item(target.path(), wrap_equation(py, equation)?)?;
        }
        Ok(result)
    }

    #[staticmethod]
    #[pyo3(name = "_validate_frame_key")]
    fn validate_frame_key(value: ReferenceArg) -> PyResult<PyReference> {
        parity_reference(value.0).map(PyReference::from_inner)
    }

    #[setter]
    fn set_frames(&mut self, value: FramesArg) -> PyResult<()> {
        self.frames = frames_from_py(value.0)?;
        Ok(())
    }

    /// Terminal readouts this gadget exposes, resolved against the
    /// instruction it implements: the instruction's ``observe`` outcomes
    /// first, then its declared flags.
    ///
    /// Returns a live sequence of immutable descriptors. The setter copies equations and names from
    /// ``Readout`` values, parity sequences, or single-key named dictionaries.
    #[getter]
    fn readouts<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        crate::collections::view(slf.as_any(), "readouts", false)
    }

    #[pyo3(name = "_get_readouts")]
    fn get_readouts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let observe = self.implements.borrow(py).inner.observe_count();
        readouts_to_py(py, &self.readouts, observe)
    }

    #[setter]
    fn set_readouts(&mut self, value: Vec<Bound<'_, PyAny>>) -> PyResult<()> {
        self.readouts = readouts_from_py(&value)?;
        Ok(())
    }

    #[pyo3(name = "_copy_shell")]
    fn copy_shell(&self, py: Python<'_>) -> PyResult<Self> {
        Ok(Self {
            implements: self.implements.clone_ref(py),
            circuit: PyCircuit::owned_copy(py, &self.circuit)?,
            inputs: self.inputs.iter().map(|code| code.clone_ref(py)).collect(),
            outputs: self.outputs.iter().map(|code| code.clone_ref(py)).collect(),
            checks: self.checks.clone(),
            readouts: self.readouts.clone(),
            frames: self.frames.clone(),
            parameter_bindings: self.parameter_bindings.clone(),
            metadata: self.metadata.clone(),
        })
    }

    fn __eq__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> bool {
        other
            .extract::<PyRef<'_, PyGadget>>()
            .is_ok_and(|other| self.struct_eq(&other, py))
    }

    fn __repr__(&self, py: Python<'_>) -> String {
        format!("Gadget({:?})", self.implements.borrow(py).inner.mnemonic)
    }

    fn __str__(&self, py: Python<'_>) -> String {
        self.to_resolved(py).to_string()
    }

    #[pyo3(name = "_repr_pretty_")]
    fn repr_pretty(slf: &Bound<'_, Self>, printer: &Bound<'_, PyAny>, cycle: bool) -> PyResult<()> {
        crate::display::pretty(slf.as_any(), printer, cycle)
    }
}
