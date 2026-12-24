use binar::Bitwise;
use paulimer::{
    clifford::{Clifford, CliffordMutable, CliffordUnitaryModPauli, MutablePreImages, PreimageViews},
    pauli::{
        DensePauliProjective, Pauli, PauliBinaryOps, PauliBits, PauliMutable, PauliUnitaryProjective,
        SparsePauliProjective, anti_commutes_with,
    },
    traits::NeutralElement,
};

use crate::Simulation;

type SparsePauli = paulimer::pauli::SparsePauli;
type OutcomeId = crate::circuit::OutcomeId;
type QubitId = crate::circuit::QubitId;
type Operation = paulimer::UnitaryOp;
type Unitary = paulimer::clifford::CliffordUnitary;

/// Stabilizer simulation without tracking specific measurement outcomes.
///
/// This simulator tracks the quantum state evolution through measurements without
/// committing to specific outcome values. Measurements update the stabilizer state, modulo
/// Paulis, but outcomes remain unspecified, which permits faster simulation.
///
/// The state is represented purely by a Clifford unitary (modulo Paulis) that gets
/// updated after each measurement without branching or recording outcome values.
///
/// # Use Cases
///
/// - **Circuit validation**: Verify stabilizer evolution, up to signs.
///
/// # Performance
///
/// - **Time**: `O(n_gates × n_qubits²)`
/// - **Space**: `O(n_qubits²)`
/// - **Most lightweight**: No sign tracking overhead
///
/// # Examples
///
/// ```
/// use pauliverse::{OutcomeFreeSimulation, Simulation};
/// use paulimer::{UnitaryOp, SparsePauli};
///
/// let mut sim = OutcomeFreeSimulation::new(3);
/// sim.unitary_op(UnitaryOp::Hadamard, &[0]);
/// sim.unitary_op(UnitaryOp::ControlledX, &[0, 1]);
///
/// let observable: SparsePauli = "ZII".parse().unwrap();
/// sim.measure(&observable);
///
/// // Query stabilizers without caring about the outcome value
/// let test_pauli: SparsePauli = "ZII".parse().unwrap();
/// assert!(sim.is_stabilizer(&test_pauli));
///
/// let test_pauli2: SparsePauli = "XII".parse().unwrap();
/// assert!(!sim.is_stabilizer(&test_pauli2));
/// ```
///
/// # Alternatives
///
/// - Use [`crate::OutcomeSpecificSimulation`] when you need concrete outcome values
/// - Use [`crate::OutcomeCompleteSimulation`] to track all possible outcomes
/// - Use [`crate::FaultySimulation`] for noisy simulations
#[must_use]
#[derive(Debug)]
pub struct OutcomeFreeSimulation {
    clifford: CliffordUnitaryModPauli,
    outcome_introduces_branch_bit: Vec<bool>, // vec(p), [j] is true iff vec(p)_j = 1/2
    branch_bit_count: usize,
    qubit_count: usize,
    /// Preimage of the observable being measured, reused across measurements. It has the size of `clifford`.
    preimage: DensePauliProjective,
    random_outcome_buffers: RandomOutcomeBuffers,
    pivot_history: PivotHistory,
}

impl Default for OutcomeFreeSimulation {
    fn default() -> Self {
        OutcomeFreeSimulation::with_capacity(0, 0, 0)
    }
}

impl OutcomeFreeSimulation {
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

    /// Measure a Pauli observable with an anticommuting hint for optimization.
    ///
    /// # Panics
    /// Panics if `hint` commutes with `observable`
    pub fn measure_with_hint_generic<HintBits: PauliBits>(
        &mut self,
        observable: &SparsePauliProjective,
        hint: &PauliUnitaryProjective<HintBits>,
    ) {
        assert!(
            anti_commutes_with(observable, hint),
            "observable={observable}, hint={hint}"
        );
        let preimage = self.clifford.preimage(hint);
        if preimage.x_bits().support().next().is_some() {
            // hint is not true
            self.measure_projective(observable);
        } else {
            let mut pauli: SparsePauliProjective = observable.clone();
            pauli.mul_assign_right(hint);
            self.clifford.left_mul_pauli_exp(&pauli);
            self.allocate_random_bit();
        }
    }

    /// Measure a projective Pauli observable without tracking the outcome value.
    ///
    /// Updates the stabilizer state but doesn't record the specific outcome.
    /// Returns the outcome ID (which indicates a measurement occurred).
    pub fn measure_projective(&mut self, observable: &SparsePauliProjective) -> OutcomeId {
        assign_clifford_preimage(&mut self.preimage, &self.clifford, observable);
        let non_zero_pos = self.pivot_history.choose(self.preimage.x_bits().as_words());
        match non_zero_pos {
            Some(pos) => {
                self.allocate_random_bit();
                update_encoder_for_random_outcome(
                    &mut self.clifford,
                    observable,
                    &mut self.preimage,
                    pos,
                    false,
                    &mut self.random_outcome_buffers,
                );
            }
            None => {
                self.outcome_introduces_branch_bit.push(false);
            }
        }
        self.outcome_count() - 1
    }

    /// Get the Clifford unitary encoding the current stabilizer state.
    ///
    /// Returns the unitary modulo Pauli operators (since outcome values aren't tracked).
    pub fn state_encoder(&self) -> CliffordUnitaryModPauli {
        let mut res = self.clifford.clone();
        res.resize(self.qubit_count);
        res
    }

    /// Get the number of random (non-deterministic) measurement outcomes.
    #[must_use]
    pub fn branch_bit_count(&self) -> usize {
        self.branch_bit_count
    }

    /// Get indicators for which outcomes are random.
    ///
    /// Returns a slice where `[i]` is true if outcome `i` was random.
    #[must_use]
    pub fn outcome_introduces_branch_bit(&self) -> &[bool] {
        &self.outcome_introduces_branch_bit
    }

    fn ensure_qubit_capacity(&mut self, max_qubit_id: Option<usize>) {
        if let Some(max_qubit_id) = max_qubit_id {
            self.qubit_count = std::cmp::max(self.qubit_count, max_qubit_id + 1);
            if max_qubit_id >= self.qubit_capacity() {
                let new_capacity = (max_qubit_id + 1).next_power_of_two();
                self.reserve_qubits(new_capacity);
            }
        }
    }
}

impl Simulation for OutcomeFreeSimulation {
    fn allocate_random_bit(&mut self) -> OutcomeId {
        self.branch_bit_count += 1;
        self.outcome_introduces_branch_bit.push(true);
        self.outcome_introduces_branch_bit.len() - 1
    }

    // Growth is rare. Keeping it out of line lets the capacity check inline into every gate and measurement.
    #[inline(never)]
    fn reserve_qubits(&mut self, new_capacity: usize) {
        if new_capacity > self.qubit_capacity() {
            self.clifford.resize(new_capacity);
            self.preimage = DensePauliProjective::neutral_element_of_size(new_capacity);
        }
    }

    fn clifford(&mut self, clifford: &Unitary, support: &[QubitId]) {
        self.clifford.left_mul_clifford(clifford.as_ref(), support);
    }

    fn conditional_pauli(&mut self, _observable: &SparsePauli, _outcomes: &[OutcomeId], _parity: bool) {}

    fn controlled_pauli(&mut self, observable1: &SparsePauli, observable2: &SparsePauli) {
        self.ensure_qubit_capacity(max_pair_support(observable1, observable2));
        self.clifford
            .left_mul_controlled_pauli(observable1.as_ref(), observable2.as_ref());
    }

    fn pauli(&mut self, _observable: &SparsePauli) {}

    fn pauli_exp(&mut self, sparse_pauli: &SparsePauli) {
        self.ensure_qubit_capacity(sparse_pauli.max_support());
        self.clifford.left_mul_pauli_exp(sparse_pauli.as_ref());
    }

    fn permute(&mut self, permutation: &[usize], support: &[QubitId]) {
        self.ensure_qubit_capacity(max_support(support));
        self.clifford.left_mul_permutation(permutation, support);
    }

    fn unitary_op(&mut self, operation: Operation, support: &[QubitId]) {
        self.ensure_qubit_capacity(max_support(support));
        self.clifford.left_mul(operation, support);
    }

    /// Sign-blind: this simulator tracks the state only modulo Pauli operators, so
    /// `P` and `-P` are indistinguishable. Equivalent to
    /// [`Simulation::is_stabilizer_up_to_sign`].
    fn is_stabilizer(&self, observable: &SparsePauli) -> bool {
        self.is_stabilizer_up_to_sign(observable)
    }

    fn is_stabilizer_up_to_sign(&self, observable: &SparsePauli) -> bool {
        self.clifford.preimage(observable.as_ref()).x_bits().is_zero()
    }

    fn is_stabilizer_with_conditional_sign(&self, observable: &SparsePauli, _outcomes: &[OutcomeId]) -> bool {
        self.is_stabilizer_up_to_sign(observable)
    }

    fn measure(&mut self, observable: &SparsePauli) -> OutcomeId {
        self.ensure_qubit_capacity(observable.max_support());
        self.measure_projective(observable.as_ref());
        self.outcome_count() - 1
    }

    fn measure_with_hint(&mut self, observable: &SparsePauli, anti_commuting_stabilizer: &SparsePauli) -> OutcomeId {
        self.ensure_qubit_capacity(observable.max_support());
        self.measure_with_hint_generic(observable.as_ref(), anti_commuting_stabilizer.as_ref());
        self.outcome_count() - 1
    }

    fn outcome_count(&self) -> usize {
        self.outcome_introduces_branch_bit.len()
    }

    fn with_capacity(qubit_count: usize, outcome_count: usize, _branch_bit_count: usize) -> Self
    where
        Self: Sized,
    {
        OutcomeFreeSimulation {
            clifford: CliffordUnitaryModPauli::identity(qubit_count),
            outcome_introduces_branch_bit: Vec::with_capacity(outcome_count),
            branch_bit_count: 0,
            qubit_count,
            preimage: DensePauliProjective::neutral_element_of_size(qubit_count),
            random_outcome_buffers: RandomOutcomeBuffers::default(),
            pivot_history: PivotHistory::default(),
        }
    }

    fn qubit_count(&self) -> usize {
        self.qubit_count
    }

    fn qubit_capacity(&self) -> usize {
        self.clifford.num_qubits()
    }

    fn outcome_capacity(&self) -> usize {
        self.outcome_introduces_branch_bit.capacity()
    }

    fn random_outcome_capacity(&self) -> usize {
        self.outcome_capacity()
    }

    fn reserve_outcomes(&mut self, new_outcome_capacity: usize, new_branch_bit_capacity: usize) {
        if new_outcome_capacity > self.outcome_capacity() || new_branch_bit_capacity > self.branch_bit_capacity() {
            let new_capacity = new_outcome_capacity.max(new_branch_bit_capacity);
            self.outcome_introduces_branch_bit
                .reserve(new_capacity - self.outcome_introduces_branch_bit.capacity());
        }
    }
}

pub(crate) fn max_support(support: &[usize]) -> Option<usize> {
    support.iter().copied().max()
}

pub(crate) fn max_pair_support<PauliLike1: Pauli, PauliLike2: Pauli>(a: &PauliLike1, b: &PauliLike2) -> Option<usize> {
    match (a.max_support(), b.max_support()) {
        (None, None) => None,
        (Some(id), None) | (None, Some(id)) => Some(id),
        (Some(id1), Some(id2)) => Some(std::cmp::max(id1, id2)),
    }
}

/// Sets `target` to the preimage of `observable` under `clifford` without allocating. The first factor is assigned
/// rather than multiplied into the identity.
pub(crate) fn assign_clifford_preimage<'life, Target, Encoder: PreimageViews, Observable: Pauli>(
    target: &mut Target,
    clifford: &'life Encoder,
    observable: &Observable,
) where
    Target: PauliBinaryOps<Encoder::PreImageView<'life>> + Pauli<PhaseExponentValue = Observable::PhaseExponentValue>,
{
    let x_factors = observable.x_bits().support().map(|id| clifford.preimage_x_view(id));
    let z_factors = observable.z_bits().support().map(|id| clifford.preimage_z_view(id));
    let mut factors = x_factors.chain(z_factors);
    match factors.next() {
        Some(first) => target.assign(&first),
        None => target.set_identity(),
    }
    for factor in factors {
        target.mul_assign_right(&factor);
    }
    target.mul_assign_phase_from(observable);
}

/// Buffers used by [`update_encoder_for_random_outcome`]. Each simulation keeps one and reuses it across
/// measurements, so that a measurement with a random outcome does not allocate.
#[derive(Debug, Default)]
pub(crate) struct RandomOutcomeBuffers {
    x_generators: Vec<usize>,
    z_generators: Vec<usize>,
}

/// Chooses the pivot of each measurement with a random outcome.
///
/// A position `k` is a valid pivot when the preimage of the measured observable has an X or Y component at `k`, that
/// is, when the stabilizer generator `image_z(k)` anticommutes with the observable. Every valid pivot yields the same
/// outcomes and the same encoded state. The cost of the encoder update grows with the weight of the pivot generator,
/// and the update multiplies the pivot generator into other generators, which can raise their weight. A measurement
/// replaces its pivot generator with the measured observable, so generators that served as pivots recently tend to have
/// low weight. Choosing the candidate that served as a pivot most recently keeps the update cheap and limits the weight
/// that it adds to other generators.
#[derive(Debug, Default)]
pub(crate) struct PivotHistory {
    /// For each generator, the value of `clock` when it last served as a pivot, or zero if it never did.
    refreshed_at: Vec<u64>,
    clock: u64,
}

impl PivotHistory {
    /// Returns the position of the set bit of `candidates` that served as a pivot most recently, preferring the lowest
    /// position among ties, and records it as the newest pivot. Returns `None` if no bit is set.
    pub(crate) fn choose(&mut self, candidates: &[u64]) -> Option<usize> {
        let pivot = most_recently_refreshed(candidates, &self.refreshed_at)?;
        if pivot >= self.refreshed_at.len() {
            self.refreshed_at.resize(pivot + 1, 0);
        }
        self.clock += 1;
        self.refreshed_at[pivot] = self.clock;
        Some(pivot)
    }
}

#[inline]
fn most_recently_refreshed(candidates: &[u64], refreshed_at: &[u64]) -> Option<usize> {
    let mut best = None;
    let mut best_time = 0;
    for (word_index, &word) in candidates.iter().enumerate() {
        let mut bits = word;
        while bits != 0 {
            let position = word_index * 64 + bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let time = refreshed_at.get(position).copied().unwrap_or(0);
            if best.is_none() || time > best_time {
                best = Some(position);
                best_time = time;
            }
        }
    }
    best
}

/// Updates `encoder` for a measurement of `observable` with random outcome `outcome`, given the `preimage` of
/// `observable` under `encoder` and a qubit `pivot` on which `preimage` has an X or Y component.
///
/// The stabilizer `image_z(pivot)` anticommutes with `observable`. The preimage of each generator that anticommutes
/// with the product of `observable` and `image_z(pivot)` is multiplied on the right by `preimage · Z_pivot`. When
/// `outcome` is true, the preimage of each generator that anticommutes with `image_z(pivot)` is negated. A generator
/// anticommutes with `image_z(pivot)` exactly when its preimage has an X or Y component on `pivot`. Only generators
/// that anticommute with `image_z(pivot)` or with `observable` are visited, because the others are unchanged.
///
/// On return, `preimage` holds `preimage · Z_pivot`.
pub(crate) fn update_encoder_for_random_outcome<Encoder>(
    encoder: &mut Encoder,
    observable: &impl Pauli,
    preimage: &mut Encoder::DensePauli,
    pivot: usize,
    outcome: bool,
    buffers: &mut RandomOutcomeBuffers,
) where
    Encoder: Clifford + MutablePreImages + PreimageViews,
    for<'life> Encoder::PreImageViewMut<'life>: PauliBinaryOps<Encoder::DensePauli>,
{
    preimage.mul_assign_right_z(pivot);
    let factor = &*preimage;
    let RandomOutcomeBuffers {
        x_generators,
        z_generators,
    } = buffers;
    {
        let z_image_support = encoder.z_image_view_up_to_phase(pivot);
        assign_support(x_generators, z_image_support.z_bits());
        assign_support(z_generators, z_image_support.x_bits());
    }
    for &qubit in x_generators.iter() {
        let anticommutes_with_observable = observable.z_bits().index(qubit);
        let mut x_preimage = encoder.preimage_x_view_mut(qubit);
        update_anticommuting_generator_preimage(&mut x_preimage, factor, anticommutes_with_observable, outcome);
    }
    for &qubit in z_generators.iter() {
        let anticommutes_with_observable = observable.x_bits().index(qubit);
        let mut z_preimage = encoder.preimage_z_view_mut(qubit);
        update_anticommuting_generator_preimage(&mut z_preimage, factor, anticommutes_with_observable, outcome);
    }
    // The remaining generators to update anticommute with `observable` but commute with `image_z(pivot)`.
    for qubit in observable.z_bits().support() {
        if x_generators.binary_search(&qubit).is_err() {
            encoder.preimage_x_view_mut(qubit).mul_assign_right(factor);
        }
    }
    for qubit in observable.x_bits().support() {
        if z_generators.binary_search(&qubit).is_err() {
            encoder.preimage_z_view_mut(qubit).mul_assign_right(factor);
        }
    }
}

fn assign_support(indices: &mut Vec<usize>, bits: &impl Bitwise) {
    indices.clear();
    indices.extend(bits.support());
}

/// Updates the preimage of a generator that anticommutes with `image_z(pivot)`.
fn update_anticommuting_generator_preimage<Factor: Pauli>(
    generator_preimage: &mut impl PauliBinaryOps<Factor>,
    factor: &Factor,
    anticommutes_with_observable: bool,
    outcome: bool,
) {
    if !anticommutes_with_observable {
        generator_preimage.mul_assign_right(factor);
    }
    if outcome {
        generator_preimage.negate();
    }
}

#[cfg(test)]
mod pivot_history_tests {
    use super::PivotHistory;

    #[test]
    fn choose_without_candidates_returns_none_and_keeps_clock() {
        let mut history = PivotHistory::default();
        assert_eq!(history.choose(&[0, 0]), None);
        assert_eq!(history.clock, 0);
        assert_eq!(history.refreshed_at, [] as [u64; 0]);
    }

    #[test]
    fn choose_prefers_lowest_position_among_ties() {
        let mut history = PivotHistory::default();
        assert_eq!(history.choose(&[0b1010_0100]), Some(2));
    }

    #[test]
    fn choose_prefers_most_recent_pivot() {
        let mut history = PivotHistory::default();
        assert_eq!(history.choose(&[0b1000]), Some(3));
        assert_eq!(history.choose(&[0b0010]), Some(1));
        assert_eq!(history.choose(&[0b1011]), Some(1));
        assert_eq!(history.choose(&[0b1001]), Some(3));
    }

    #[test]
    fn choose_handles_positions_beyond_first_word() {
        let mut history = PivotHistory::default();
        assert_eq!(history.choose(&[0, 1 << 6]), Some(70));
        assert_eq!(history.refreshed_at.len(), 71);
        assert_eq!(history.choose(&[1, 1 << 6]), Some(70));
    }
}
