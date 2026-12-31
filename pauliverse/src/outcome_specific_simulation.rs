use crate::outcome_free_simulation::{
    PivotHistory, RandomOutcomeBuffers, assign_clifford_preimage, max_pair_support, max_support,
    update_encoder_for_random_outcome,
};
use crate::{OutcomeId, Simulation};
use binar::Bitwise;
use paulimer::UnitaryOp;
use paulimer::clifford::{Clifford, CliffordMutable, CliffordUnitary};
use paulimer::pauli::{DensePauli, Pauli, PauliBits, PauliUnitary, anti_commutes_with, generic::PhaseExponent};
use paulimer::pauli::{PauliBinaryOps, PauliMutable};
use paulimer::traits::NeutralElement;
use rand::{RngExt, SeedableRng, rngs::StdRng};

type SparsePauli = paulimer::pauli::SparsePauli;

/// Traditional stabilizer simulation with random measurement outcomes.
///
/// This simulator draws random measurement outcomes as needed during simulation,
/// representing a single execution path through the quantum circuit. Each measurement
/// with a random outcome is sampled and recorded, allowing adaptive circuits and
/// noise injection based on concrete outcome values.
///
/// # Use Cases
///
/// - **Monte Carlo sampling**: Run many independent shots to estimate error rates
/// - **Adaptive circuits**: Runtime measurement outcomes determine subsequent gates
/// - **Dynamic noise injection**: Insert novel noise models based on circuit state
/// - **Debugging circuits**: Trace specific execution paths with concrete outcomes
///
/// # Performance
///
/// - **Complexity**: `O(n_gates × n_qubits²)` worst-case per shot
/// - **Best for**: Few shots or adaptive circuits where next gates depend on outcomes
/// - **Compared to `OutcomeComplete`**: More efficient when `shots << branch_count`, where `branch_count` is the
///   number of random measurements. `OutcomeComplete` becomes advantageous when you need
///   many samples of the same circuit.
/// - **Space**: `O(n_qubits² + n_measurements)`
///
/// # Examples
///
/// ```
/// use pauliverse::{OutcomeSpecificSimulation, Simulation};
/// use paulimer::{UnitaryOp, SparsePauli};
///
/// // Run multiple shots to collect outcome statistics
/// for _ in 0..10 {
///     let mut sim = OutcomeSpecificSimulation::new_with_random_samples(2);
///     sim.unitary_op(UnitaryOp::Hadamard, &[0]);
///     sim.unitary_op(UnitaryOp::ControlledX, &[0, 1]);
///     
///     let observable: SparsePauli = "ZI".parse().unwrap();
///     let outcome_id = sim.measure(&observable);
///     
///     // Access the concrete measurement outcome
///     if outcome_id < sim.outcome_count() {
///         let _value = sim.outcome_vector()[outcome_id];
///         // Process this shot's outcome for statistics...
///     }
/// }
/// ```
///
/// # Alternatives
///
/// - Use [`crate::OutcomeCompleteSimulation`] when you need all possible outcomes
/// - Use [`crate::OutcomeFreeSimulation`] when outcomes don't matter
/// - Use [`crate::FaultySimulation`] for noisy simulations
#[must_use]
pub struct OutcomeSpecificSimulation {
    clifford: CliffordUnitary, // R
    outcome_vector: Vec<bool>,
    bit_source: Box<dyn Iterator<Item = bool> + Send + Sync>,
    outcome_introduces_branch_bit: Vec<bool>, // vec(p), [j] is true iff vec(p)_j = 1/2
    num_branch_bits: usize,
    qubit_count: usize,
    /// Preimage of the observable being measured, reused across measurements. It has the size of `clifford`.
    preimage: DensePauli,
    random_outcome_buffers: RandomOutcomeBuffers,
    pivot_history: PivotHistory,
}

impl std::fmt::Debug for OutcomeSpecificSimulation {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("OutcomeSpecificSimulation")
            .field("state_encoder", &self.clifford.clone().resize(self.qubit_count))
            .field("outcome_vector", &self.outcome_vector)
            .field("bit_source", &"<bit source iterator>")
            .field("outcome_introduces_branch_bit", &self.outcome_introduces_branch_bit)
            .field("num_branch_bits", &self.num_branch_bits)
            .field("qubit_count", &self.qubit_count)
            .finish_non_exhaustive()
    }
}

impl Default for OutcomeSpecificSimulation {
    fn default() -> Self {
        OutcomeSpecificSimulation::with_capacity(0, 0, 0)
    }
}

impl OutcomeSpecificSimulation {
    #[deprecated(since = "0.1.8", note = "use branch_bit_count")]
    #[must_use]
    pub fn random_outcome_count(&self) -> usize {
        self.branch_bit_count()
    }

    #[deprecated(since = "0.1.8", note = "use outcome_introduces_branch_bit")]
    #[must_use]
    pub fn random_outcome_indicator(&self) -> &[bool] {
        self.outcome_introduces_branch_bit()
    }

    #[deprecated(since = "0.1.8", note = "use new_with_zero_samples")]
    pub fn new_with_zero_outcomes(num_qubits: usize) -> Self {
        Self::new_with_zero_samples(num_qubits)
    }

    #[deprecated(since = "0.1.8", note = "use new_with_random_samples")]
    pub fn new_with_random_outcomes(num_qubits: usize) -> Self {
        Self::new_with_random_samples(num_qubits)
    }

    #[deprecated(since = "0.1.8", note = "use new_with_seeded_random_samples")]
    pub fn new_with_seeded_random_outcomes(num_qubits: usize, seed: u64) -> Self {
        Self::new_with_seeded_random_samples(num_qubits, seed)
    }

    #[deprecated(since = "0.1.8", note = "use with_zero_samples_and_capacity")]
    pub fn with_zero_outcomes_and_capacity(num_qubits: usize, num_outcomes: usize) -> Self {
        Self::with_zero_samples_and_capacity(num_qubits, num_outcomes)
    }

    fn ensure_qubit_capacity(&mut self, max_qubit_id: Option<usize>) {
        if let Some(target_qubit_id) = max_qubit_id {
            self.qubit_count = std::cmp::max(self.qubit_count, target_qubit_id + 1);
            if target_qubit_id >= self.qubit_capacity() {
                let new_capacity = (target_qubit_id + 1).next_power_of_two();
                self.reserve_qubits(new_capacity);
            }
        }
    }

    /// Create a simulation with a custom source for random outcome bits.
    ///
    /// The `bit_source` iterator provides outcome values for random measurements.
    /// This allows deterministic testing or custom random number generation.
    pub fn new_with_bit_source(
        num_qubits: usize,
        bit_source: impl Iterator<Item = bool> + 'static + Send + Sync,
    ) -> Self {
        OutcomeSpecificSimulation {
            clifford: CliffordUnitary::identity(num_qubits),
            outcome_vector: Vec::new(),
            bit_source: Box::new(bit_source),
            outcome_introduces_branch_bit: Vec::new(),
            num_branch_bits: 0,
            qubit_count: num_qubits,
            preimage: DensePauli::neutral_element_of_size(num_qubits),
            random_outcome_buffers: RandomOutcomeBuffers::default(),
            pivot_history: PivotHistory::default(),
        }
    }

    /// Create a simulation with custom bit source and pre-allocated capacity.
    pub fn with_bit_source_and_capacity(
        num_qubits: usize,
        bit_source: impl Iterator<Item = bool> + 'static + Send + Sync,
        num_outcomes: usize,
    ) -> Self {
        OutcomeSpecificSimulation {
            clifford: CliffordUnitary::identity(num_qubits),
            outcome_vector: Vec::with_capacity(num_outcomes),
            bit_source: Box::new(bit_source),
            outcome_introduces_branch_bit: Vec::with_capacity(num_outcomes),
            num_branch_bits: 0,
            qubit_count: num_qubits,
            preimage: DensePauli::neutral_element_of_size(num_qubits),
            random_outcome_buffers: RandomOutcomeBuffers::default(),
            pivot_history: PivotHistory::default(),
        }
    }

    /// Create a simulation with thread-local random number generation.
    ///
    /// This is the standard constructor for Monte Carlo sampling.
    pub fn new_with_random_samples(num_qubits: usize) -> Self {
        Self::new_with_bit_source(num_qubits, SeededRandomBitIterator::new(rand::rng().random()))
    }

    /// Create a simulation with seeded random number generation.
    ///
    /// Useful for reproducible simulations and testing.
    pub fn new_with_seeded_random_samples(num_qubits: usize, seed: u64) -> Self {
        Self::new_with_bit_source(num_qubits, SeededRandomBitIterator::new(seed))
    }

    /// Create a simulation whose sample source always returns zero.
    ///
    /// Deterministic measurements still return their actual outcomes.
    pub fn new_with_zero_samples(num_qubits: usize) -> Self {
        Self::new_with_bit_source(num_qubits, ZeroBitIterator)
    }

    /// Create a simulation with zero samples and pre-allocated capacity.
    pub fn with_zero_samples_and_capacity(num_qubits: usize, num_outcomes: usize) -> Self {
        Self::with_bit_source_and_capacity(num_qubits, ZeroBitIterator, num_outcomes)
    }

    /// Get the Clifford unitary encoding the current stabilizer state.
    ///
    /// This is the unitary R such that R|0⟩ equals the current state.
    pub fn state_encoder(&self) -> CliffordUnitary {
        let mut res = self.clifford.clone();
        res.resize(self.qubit_count);
        res
    }

    /// Get the vector of measurement outcome values.
    ///
    /// Returns a slice where `[i]` is the boolean value of outcome `i`.
    #[must_use]
    pub fn outcome_vector(&self) -> &Vec<bool> {
        &self.outcome_vector
    }

    pub fn with_capacity(num_qubits: usize, num_outcomes: usize, _num_branch_bits: usize) -> Self {
        Self::with_bit_source_and_capacity(
            num_qubits,
            SeededRandomBitIterator::new(rand::rng().random()),
            num_outcomes,
        )
    }

    pub fn new(num_qubits: usize) -> Self {
        Self::new_with_random_samples(num_qubits)
    }

    /// # Panics
    /// Panics if `hint` commutes with `observable`
    fn measure_with_hint_generic<HintBits: PauliBits, HintPhase: PhaseExponent>(
        &mut self,
        observable: &SparsePauli,
        hint: &PauliUnitary<HintBits, HintPhase>,
    ) {
        assert!(
            anti_commutes_with(observable, hint),
            "observable={observable}, hint={hint}"
        );

        let preimage = self.clifford.preimage(hint);
        if preimage.x_bits().support().next().is_some() {
            // hint is not true
            self.measure(observable);
        } else {
            let mut pauli = observable.clone();
            pauli.mul_assign_right(hint);
            pauli.add_assign_phase_exp(3u8.wrapping_sub(preimage.xz_phase_exponent().raw_value()));
            self.clifford.left_mul_pauli_exp(&pauli);
            self.allocate_random_bit();
            self.apply_conditional_pauli_generic(hint, &[self.outcome_count() - 1], true);
        }
    }

    /// Records the outcome of a measurement whose preimage, held in `self.preimage`, has no X or Y component.
    fn measure_deterministic(&mut self) {
        let phase = self.preimage.xz_phase_exponent();
        debug_assert!(phase.is_even());
        self.outcome_vector.push(phase.value() == 2);
        self.outcome_introduces_branch_bit.push(false);
    }

    fn apply_conditional_pauli_generic<Bits: PauliBits, Phase: PhaseExponent>(
        &mut self,
        pauli: &PauliUnitary<Bits, Phase>,
        outcomes_indicator: &[usize],
        parity: bool,
    ) {
        if total_parity(self.outcome_vector(), outcomes_indicator) == parity {
            self.clifford.left_mul_pauli(pauli);
        }
    }

    /// Get the number of random (non-deterministic) measurement outcomes.
    #[must_use]
    pub fn branch_bit_count(&self) -> usize {
        self.num_branch_bits
    }

    /// Get indicators for which outcomes are random.
    ///
    /// Returns a slice where `[i]` is true if outcome `i` was random.
    #[must_use]
    pub fn outcome_introduces_branch_bit(&self) -> &[bool] {
        &self.outcome_introduces_branch_bit
    }
}

impl Simulation for OutcomeSpecificSimulation {
    fn allocate_random_bit(&mut self) -> usize {
        let branch_bit = self.bit_source.next().expect("Bit source iterator should be infinite");

        self.outcome_vector.push(branch_bit);
        self.outcome_introduces_branch_bit.push(true);
        self.num_branch_bits += 1;
        self.outcome_introduces_branch_bit.len() - 1
    }

    fn conditional_pauli(&mut self, observable: &crate::Pauli, outcomes: &[OutcomeId], parity: bool) {
        self.apply_conditional_pauli_generic(observable, outcomes, parity);
    }

    implement_common_simulation_methods!();

    fn is_stabilizer(&self, observable: &SparsePauli) -> bool {
        let preimage = self.clifford.preimage(observable);
        preimage.x_bits().weight() == 0 && preimage.xz_phase_exponent().value() == 0
    }

    fn is_stabilizer_with_conditional_sign(&self, observable: &crate::Pauli, outcomes: &[OutcomeId]) -> bool {
        let parity = total_parity(self.outcome_vector(), outcomes);
        let preimage = self.clifford.preimage(observable);
        preimage.x_bits().weight() == 0
            && preimage.xz_phase_exponent().is_even()
            && (preimage.xz_phase_exponent().value() == 0) != parity
    }

    fn measure(&mut self, observable: &crate::Pauli) -> OutcomeId {
        self.ensure_qubit_capacity(observable.max_support());
        assign_clifford_preimage(&mut self.preimage, &self.clifford, observable);
        let non_zero_pos = self.pivot_history.choose(self.preimage.x_bits().as_words());
        match non_zero_pos {
            Some(pos) => {
                self.allocate_random_bit();
                let outcome = self.outcome_vector[self.outcome_count() - 1];
                update_encoder_for_random_outcome(
                    &mut self.clifford,
                    observable,
                    &mut self.preimage,
                    pos,
                    outcome,
                    &mut self.random_outcome_buffers,
                );
            }
            None => {
                self.measure_deterministic();
            }
        }
        self.outcome_count() - 1
    }

    fn measure_with_hint(&mut self, observable: &SparsePauli, hint: &SparsePauli) -> OutcomeId {
        self.ensure_qubit_capacity(max_pair_support(observable, hint));
        self.measure_with_hint_generic(observable, hint);
        self.outcome_vector().len() - 1
    }

    fn outcome_count(&self) -> usize {
        self.outcome_introduces_branch_bit.len()
    }

    fn with_capacity(qubit_count: usize, outcome_count: usize, branch_bit_count: usize) -> Self
    where
        Self: Sized,
    {
        OutcomeSpecificSimulation::with_capacity(qubit_count, outcome_count, branch_bit_count)
    }

    fn qubit_capacity(&self) -> usize {
        self.clifford.num_qubits()
    }

    // Growth is rare. Keeping it out of line lets the capacity check inline into every gate and measurement.
    #[inline(never)]
    fn reserve_qubits(&mut self, new_capacity: usize) {
        if new_capacity > self.qubit_capacity() {
            self.clifford.resize(new_capacity);
            self.preimage = DensePauli::neutral_element_of_size(new_capacity);
        }
    }

    fn outcome_capacity(&self) -> usize {
        self.outcome_introduces_branch_bit.capacity()
    }

    fn random_outcome_capacity(&self) -> usize {
        self.outcome_capacity()
    }

    fn reserve_outcomes(&mut self, new_outcome_capacity: usize, new_branch_bit_capacity: usize) {
        let target_capacity = new_outcome_capacity.max(new_branch_bit_capacity);
        self.outcome_vector
            .reserve(target_capacity.saturating_sub(self.outcome_vector.len()));
        self.outcome_introduces_branch_bit
            .reserve(target_capacity.saturating_sub(self.outcome_introduces_branch_bit.len()));
    }
}

fn total_parity(outcome_vector: &[bool], outcomes_indicator: &[usize]) -> bool {
    let mut res = false;
    for j in outcomes_indicator {
        res ^= outcome_vector[*j];
    }
    res
}

//TODO: move to tests module
#[test]
fn init_test() {
    let outcome_specific_simulation = OutcomeSpecificSimulation::new(2);
    // Verify it initializes correctly with just qubit count
    assert_eq!(outcome_specific_simulation.outcome_vector().len(), 0);
}

#[test]
fn reserve_outcomes_does_not_underflow_when_branch_bit_capacity_exceeds_outcome_capacity() {
    let mut sim = OutcomeSpecificSimulation::with_zero_samples_and_capacity(1, 64);
    sim.reserve_outcomes(8, 128);
    assert!(sim.outcome_capacity() >= 128);
    assert!(sim.outcome_vector.capacity() >= 128);
}

pub struct RandomBitIterator {
    rng: rand::rngs::ThreadRng,
}

impl RandomBitIterator {
    #[must_use]
    pub fn new() -> Self {
        Self { rng: rand::rng() }
    }
}

impl Default for RandomBitIterator {
    fn default() -> Self {
        Self::new()
    }
}

impl Iterator for RandomBitIterator {
    type Item = bool;

    fn next(&mut self) -> Option<bool> {
        Some(self.rng.random::<bool>())
    }
}

pub struct SeededRandomBitIterator {
    rng: StdRng,
}

impl SeededRandomBitIterator {
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self {
            rng: StdRng::seed_from_u64(seed),
        }
    }
}

impl Iterator for SeededRandomBitIterator {
    type Item = bool;

    fn next(&mut self) -> Option<bool> {
        Some(self.rng.random::<bool>())
    }
}

/// Iterator that always returns false
pub struct ZeroBitIterator;

impl Iterator for ZeroBitIterator {
    type Item = bool;

    fn next(&mut self) -> Option<bool> {
        Some(false)
    }
}
