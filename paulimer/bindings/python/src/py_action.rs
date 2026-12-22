use std::collections::HashSet;

use binar::{BitMatrix, BitVec};
use paulimer::clifford::Clifford;
use paulimer::pauli::commutes_with;
use paulimer::{Pauli, UnitaryOp};
use pauliverse::action::{action_of, CircuitAction, SignedPauli};
use pauliverse::{CircuitBuilder, Simulation};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::enums::PyUnitaryOp;
use crate::py_clifford::PyCliffordUnitary;
use crate::py_sparse_pauli::PySparsePauli;

#[derive(Clone, Default)]
#[must_use]
#[pyclass(name = "Circuit", module = "paulimer")]
pub struct PyCircuit {
    inner: CircuitBuilder,
}

#[derive(Clone)]
#[must_use]
#[pyclass(name = "SignedPauli", module = "paulimer", frozen)]
pub struct PySignedPauli {
    inner: SignedPauli,
}

#[derive(Clone)]
#[must_use]
#[pyclass(name = "CircuitAction", module = "paulimer", frozen)]
pub struct PyCircuitAction {
    inner: CircuitAction,
}

fn action_error(error: &pauliverse::action::ActionError) -> PyErr {
    PyValueError::new_err(format!("failed to compute circuit action: {error:?}"))
}

fn sparse_paulis(paulis: &[paulimer::SparsePauli]) -> Vec<PySparsePauli> {
    paulis.iter().cloned().map(Into::into).collect()
}

fn signed_paulis(paulis: Vec<SignedPauli>) -> Vec<PySignedPauli> {
    paulis.into_iter().map(|inner| PySignedPauli { inner }).collect()
}

fn validate_distinct(indices: &[usize], label: &str) -> PyResult<()> {
    let duplicate = match indices {
        [] | [_] => false,
        [left, right] => left == right,
        _ => indices.iter().collect::<HashSet<_>>().len() != indices.len(),
    };
    if duplicate {
        return Err(PyValueError::new_err(format!("{label} must contain distinct indices")));
    }
    Ok(())
}

fn validate_observable(observable: &PySparsePauli) -> PyResult<()> {
    if !observable.inner.is_order_two() {
        return Err(PyValueError::new_err("observable must be Hermitian"));
    }
    Ok(())
}

impl PyCircuit {
    fn compute_action(&self, input_qubits: &[usize], output_qubits: &[usize]) -> PyResult<PyCircuitAction> {
        validate_distinct(input_qubits, "input qubits")?;
        validate_distinct(output_qubits, "output qubits")?;
        action_of(self.inner.circuit(), input_qubits, output_qubits)
            .map(|inner| PyCircuitAction { inner })
            .map_err(|error| action_error(&error))
    }
}

#[pymethods]
impl PyCircuit {
    #[new]
    pub fn new() -> Self {
        Self::default()
    }

    #[getter]
    #[must_use]
    pub fn qubit_count(&self) -> usize {
        self.inner.circuit().qubit_count()
    }

    #[getter]
    #[must_use]
    pub fn outcome_count(&self) -> usize {
        self.inner.outcome_count()
    }

    #[getter]
    #[must_use]
    pub fn instruction_count(&self) -> usize {
        self.inner.circuit().len()
    }

    #[allow(clippy::needless_pass_by_value)]
    /// # Errors
    ///
    /// Rejects an incorrect gate arity or repeated support qubits.
    pub fn apply_unitary(&mut self, unitary_op: PyUnitaryOp, support: Vec<usize>) -> PyResult<()> {
        let operation: UnitaryOp = unitary_op.into();
        let arity = match operation {
            UnitaryOp::Swap | UnitaryOp::ControlledX | UnitaryOp::ControlledZ | UnitaryOp::PrepareBell => 2,
            _ => 1,
        };
        if support.len() != arity {
            return Err(PyValueError::new_err(format!(
                "{operation} requires {arity} support qubits"
            )));
        }
        validate_distinct(&support, "gate support")?;
        Simulation::unitary_op(&mut self.inner, operation, &support);
        Ok(())
    }

    /// # Errors
    ///
    /// Rejects a non-Hermitian rotation observable.
    pub fn apply_pauli_exp(&mut self, observable: &PySparsePauli) -> PyResult<()> {
        validate_observable(observable)?;
        Simulation::pauli_exp(&mut self.inner, &observable.inner);
        Ok(())
    }

    #[pyo3(signature = (observable, controlled_by=None))]
    /// # Errors
    ///
    /// Rejects non-Hermitian or anticommuting controlled-Pauli operands.
    pub fn apply_pauli(&mut self, observable: &PySparsePauli, controlled_by: Option<&PySparsePauli>) -> PyResult<()> {
        if let Some(control) = controlled_by {
            validate_observable(control)?;
            validate_observable(observable)?;
            if !commutes_with(&control.inner, &observable.inner) {
                return Err(PyValueError::new_err("controlled-Pauli operands must commute"));
            }
            Simulation::controlled_pauli(&mut self.inner, &control.inner, &observable.inner);
        } else {
            Simulation::pauli(&mut self.inner, &observable.inner);
        }
        Ok(())
    }

    #[allow(clippy::needless_pass_by_value)]
    #[pyo3(signature = (observable, outcomes, parity=true))]
    /// # Errors
    ///
    /// Rejects references to outcomes that have not been recorded.
    pub fn apply_conditional_pauli(
        &mut self,
        observable: &PySparsePauli,
        outcomes: Vec<usize>,
        parity: bool,
    ) -> PyResult<()> {
        let count = self.outcome_count();
        if let Some(outcome) = outcomes.iter().find(|&&outcome| outcome >= count) {
            return Err(PyValueError::new_err(format!(
                "outcome index {outcome} is out of bounds for {count} recorded outcomes"
            )));
        }
        Simulation::conditional_pauli(&mut self.inner, &observable.inner, &outcomes, parity);
        Ok(())
    }

    #[allow(clippy::needless_pass_by_value)]
    #[pyo3(signature = (permutation, supported_by=None))]
    /// # Errors
    ///
    /// Rejects a non-bijective permutation or repeated support qubits.
    pub fn apply_permutation(&mut self, permutation: Vec<usize>, supported_by: Option<Vec<usize>>) -> PyResult<()> {
        let support = supported_by.unwrap_or_else(|| (0..self.qubit_count()).collect());
        if permutation.len() != support.len() || permutation.iter().any(|&index| index >= support.len()) {
            return Err(PyValueError::new_err(
                "permutation must map every support position within its bounds",
            ));
        }
        validate_distinct(&support, "permutation support")?;
        validate_distinct(&permutation, "permutation")?;
        Simulation::permute(&mut self.inner, &permutation, &support);
        Ok(())
    }

    #[allow(clippy::needless_pass_by_value)]
    #[pyo3(signature = (clifford, supported_by=None))]
    /// # Errors
    ///
    /// Rejects support that does not match the Clifford's size or repeats a qubit.
    pub fn apply_clifford(&mut self, clifford: &PyCliffordUnitary, supported_by: Option<Vec<usize>>) -> PyResult<()> {
        let support = supported_by.unwrap_or_else(|| (0..self.qubit_count()).collect());
        if support.len() != clifford.inner.num_qubits() {
            return Err(PyValueError::new_err(
                "support size must match the Clifford qubit count",
            ));
        }
        validate_distinct(&support, "Clifford support")?;
        Simulation::clifford(&mut self.inner, &clifford.inner, &support);
        Ok(())
    }

    /// # Errors
    ///
    /// Rejects a non-Hermitian measurement observable.
    pub fn measure(&mut self, observable: &PySparsePauli) -> PyResult<usize> {
        validate_observable(observable)?;
        Ok(Simulation::measure(&mut self.inner, &observable.inner))
    }

    pub fn allocate_random_bit(&mut self) -> usize {
        Simulation::allocate_random_bit(&mut self.inner)
    }

    #[allow(clippy::needless_pass_by_value)]
    /// # Errors
    ///
    /// Rejects repeated port qubits, simulation failure, or an entangled auxiliary qubit.
    pub fn action(&self, input_qubits: Vec<usize>, output_qubits: Vec<usize>) -> PyResult<PyCircuitAction> {
        self.compute_action(&input_qubits, &output_qubits)
    }

    #[must_use]
    pub fn __repr__(&self) -> String {
        format!(
            "Circuit(qubit_count={}, outcome_count={}, instruction_count={})",
            self.qubit_count(),
            self.outcome_count(),
            self.instruction_count()
        )
    }
}

#[pymethods]
impl PySignedPauli {
    #[getter]
    pub fn pauli(&self) -> PySparsePauli {
        self.inner.pauli.clone().into()
    }

    #[getter]
    pub fn outcomes_sign_mask(&self) -> BitVec {
        self.inner.outcomes_sign_mask.clone()
    }

    #[must_use]
    pub fn sign_support(&self) -> Vec<usize> {
        self.inner.sign_support()
    }

    #[must_use]
    pub fn __repr__(&self) -> String {
        format!("{:?}", self.inner)
    }
}

#[pymethods]
impl PyCircuitAction {
    #[getter]
    #[must_use]
    pub fn observables(&self) -> Vec<PySparsePauli> {
        sparse_paulis(self.inner.observables())
    }

    #[getter]
    #[must_use]
    pub fn stabilizers(&self) -> Vec<PySparsePauli> {
        sparse_paulis(self.inner.stabilizers())
    }

    #[getter]
    #[must_use]
    pub fn choi_state_stabilizers(&self) -> Vec<PySparsePauli> {
        sparse_paulis(self.inner.choi_state_stabilizers())
    }

    #[getter]
    #[must_use]
    pub fn auxiliary_stabilizers(&self) -> Vec<PySparsePauli> {
        sparse_paulis(self.inner.auxiliary_stabilizers())
    }

    #[getter]
    #[must_use]
    pub fn signed_observables(&self) -> Vec<PySignedPauli> {
        signed_paulis(self.inner.signed_observables())
    }

    #[getter]
    #[must_use]
    pub fn signed_stabilizers(&self) -> Vec<PySignedPauli> {
        signed_paulis(self.inner.signed_stabilizers())
    }

    #[getter]
    #[must_use]
    pub fn signed_choi_state_stabilizers(&self) -> Vec<PySignedPauli> {
        signed_paulis(self.inner.signed_choi_state_stabilizers())
    }

    #[getter]
    #[must_use]
    pub fn signed_auxiliary_stabilizers(&self) -> Vec<PySignedPauli> {
        signed_paulis(self.inner.signed_auxiliary_stabilizers())
    }

    #[getter]
    #[must_use]
    pub fn input_qubits(&self) -> Vec<usize> {
        self.inner.input_qubits().to_vec()
    }

    #[getter]
    #[must_use]
    pub fn output_qubits(&self) -> Vec<usize> {
        self.inner.output_qubits().to_vec()
    }

    #[getter]
    #[must_use]
    pub fn auxiliary_qubits(&self) -> Vec<usize> {
        self.inner.auxiliary_qubits().to_vec()
    }

    #[getter]
    #[must_use]
    pub fn outcome_count(&self) -> usize {
        self.inner.outcome_count()
    }

    #[getter]
    pub fn outcome_matrix(&self) -> BitMatrix {
        self.inner.outcome_matrix().clone()
    }

    #[getter]
    pub fn outcome_shift(&self) -> BitVec {
        self.inner.outcome_shift().clone()
    }

    #[must_use]
    pub fn __repr__(&self) -> String {
        format!("{:?}", self.inner)
    }
}

#[pyfunction(name = "action_of")]
#[allow(clippy::needless_pass_by_value)]
/// # Errors
///
/// Returns an error if simulation fails or an auxiliary qubit remains entangled.
pub fn py_action_of(
    circuit: &PyCircuit,
    input_qubits: Vec<usize>,
    output_qubits: Vec<usize>,
) -> PyResult<PyCircuitAction> {
    circuit.compute_action(&input_qubits, &output_qubits)
}
