//! Python bindings for quantum-code definitions.
//!
//! Hosts `PyCode`.

use std::path::PathBuf;
use std::sync::{Arc, RwLock};

use pyo3::prelude::*;

// ── Codes ───────────────────────────────────────────────────────────────────

#[pyclass(name = "Code", module = "qodec", subclass, skip_from_py_object)]
#[derive(Clone)]
pub struct PyCode {
    // Operand views share edits. A Rust snapshot keeps the value it read.
    inner: Arc<RwLock<Arc<qodec::Code>>>,
}

impl PyCode {
    pub fn to_arc(&self) -> Arc<qodec::Code> {
        Arc::clone(&self.inner.read().expect("code lock poisoned"))
    }

    fn edit(&self, update: impl FnOnce(&mut qodec::Code)) {
        let mut code = self.inner.write().expect("code lock poisoned");
        update(Arc::make_mut(&mut code));
    }

    /// Build a `PyCode` cell from a Rust `Code` snapshot.
    pub fn from_inner(inner: qodec::Code) -> Self {
        Self {
            inner: Arc::new(RwLock::new(Arc::new(inner))),
        }
    }
}

#[pymethods]
impl PyCode {
    #[new]
    #[pyo3(signature = (
        name,
        stabilizers,
        x,
        z,
        *,
        description = String::new(),
        metadata = None,
    ))]
    fn new(
        name: String,
        stabilizers: Vec<Bound<'_, PyAny>>,
        x: Vec<Bound<'_, PyAny>>,
        z: Vec<Bound<'_, PyAny>>,
        description: String,
        metadata: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let inner = qodec::Code {
            name,
            description,
            stabilizers: crate::pauli_strings(stabilizers)?,
            x: crate::pauli_strings(x)?,
            z: crate::pauli_strings(z)?,
            metadata: crate::metadata_from_py(metadata.as_ref())?,
        };
        inner.validate().map_err(pyo3::exceptions::PyValueError::new_err)?;
        Ok(Self::from_inner(inner))
    }

    /// Load and validate a standalone code-definition YAML file.
    ///
    /// Raises ``QodecLoadError`` if reading, parsing, or validation fails.
    #[staticmethod]
    fn load(path: PathBuf) -> PyResult<Self> {
        qodec::Code::load(&path)
            .map(Self::from_inner)
            .map_err(|error| crate::QodecLoadError::new_err(format!("{}: {error}", path.display())))
    }

    /// Validate and write a standalone code-definition YAML file, creating parent directories.
    ///
    /// Raises ``QodecSaveError`` if validation, serialization, or writing fails.
    fn save(&self, path: PathBuf) -> PyResult<()> {
        self.to_arc()
            .save(&path)
            .map_err(|error| crate::QodecSaveError::new_err(format!("{}: {error}", path.display())))
    }

    #[getter]
    fn name(&self) -> String {
        self.to_arc().name.clone()
    }

    #[setter]
    fn set_name(&mut self, value: String) {
        self.edit(|code| code.name = value);
    }

    #[getter]
    fn description(&self) -> String {
        self.to_arc().description.clone()
    }

    #[setter]
    fn set_description(&mut self, value: String) {
        self.edit(|code| code.description = value);
    }

    #[getter]
    fn stabilizers<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        crate::collections::view(slf.as_any(), "stabilizers", false)
    }

    #[pyo3(name = "_get_stabilizers")]
    fn get_stabilizers(&self) -> Vec<String> {
        self.to_arc().stabilizers.iter().map(|pauli| pauli.0.clone()).collect()
    }

    /// Number of declared logical X operators, without checking the Z list.
    #[getter]
    fn logical_count(&self) -> usize {
        self.to_arc().logical_count()
    }

    /// Number of physical qubits, inferred from the highest qubit index used.
    #[getter]
    fn physical_qubit_count(&self) -> usize {
        self.to_arc().physical_qubit_count()
    }

    #[setter]
    fn set_stabilizers(slf: &Bound<'_, Self>, value: Vec<Bound<'_, PyAny>>) -> PyResult<()> {
        let operators = crate::pauli_strings(value)?;
        slf.borrow().edit(|code| code.stabilizers = operators);
        Ok(())
    }

    #[getter]
    fn x<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        crate::collections::view(slf.as_any(), "x", false)
    }

    #[pyo3(name = "_get_x")]
    fn get_x(&self) -> Vec<String> {
        self.to_arc().x.iter().map(|pauli| pauli.0.clone()).collect()
    }

    #[setter]
    fn set_x(slf: &Bound<'_, Self>, value: Vec<Bound<'_, PyAny>>) -> PyResult<()> {
        let operators = crate::pauli_strings(value)?;
        slf.borrow().edit(|code| code.x = operators);
        Ok(())
    }

    #[getter]
    fn z<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        crate::collections::view(slf.as_any(), "z", false)
    }

    #[pyo3(name = "_get_z")]
    fn get_z(&self) -> Vec<String> {
        self.to_arc().z.iter().map(|pauli| pauli.0.clone()).collect()
    }

    #[setter]
    fn set_z(slf: &Bound<'_, Self>, value: Vec<Bound<'_, PyAny>>) -> PyResult<()> {
        let operators = crate::pauli_strings(value)?;
        slf.borrow().edit(|code| code.z = operators);
        Ok(())
    }

    #[getter]
    fn metadata<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        crate::collections::view(slf.as_any(), "metadata", true)
    }

    #[pyo3(name = "_get_metadata")]
    fn get_metadata<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::metadata_to_py(py, &self.to_arc().metadata)
    }

    #[setter]
    fn set_metadata(slf: &Bound<'_, Self>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let metadata = crate::metadata_from_py(Some(value))?;
        slf.borrow().edit(|code| code.metadata = metadata);
        Ok(())
    }

    #[pyo3(name = "_copy_shell")]
    fn copy_shell(&self) -> Self {
        Self {
            inner: Arc::new(RwLock::new(self.to_arc())),
        }
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .extract::<PyRef<'_, PyCode>>()
            .is_ok_and(|other| self.to_arc() == other.to_arc())
    }

    fn __repr__(&self) -> String {
        format!("Code({:?})", self.to_arc().name)
    }

    fn __str__(&self) -> String {
        crate::display::yaml(self.to_arc().as_ref())
    }

    #[pyo3(name = "_repr_pretty_")]
    fn repr_pretty(slf: &Bound<'_, Self>, printer: &Bound<'_, PyAny>, cycle: bool) -> PyResult<()> {
        crate::display::pretty(slf.as_any(), printer, cycle)
    }
}
