//! A gadget type's sampling rule on packed bits.
//!
//! The measurements and the output ports are a linear function of the errors, the input ports, the readouts, and the free
//! bits. A plan keeps all of these in one buffer, its state. An error toggles few bits of the state, and a [`BitMap`]
//! from the state to itself adds everything else.

use super::linear::{self, BitMap, cancel_pairs, cancel_pairs_in_place};
use super::{BitRow, CheckTerms, ErrorEffect, PortShape, SolvePlan, SparseRows};
use std::ops::Range;

/// Where the state has its bits. Every part, and every port, starts at a new word.
///
/// A port has its stabilizer values and then its observables.
pub(super) struct Layout {
    /// The words of a bit for each of [`SolvePlan::dependencies`]. They follow the measurements.
    pub(super) dependencies: Range<usize>,
    pub(super) outputs: Vec<Range<usize>>,
    pub(super) inputs: Vec<Range<usize>>,
    pub(super) readouts: Range<usize>,
    /// The words of the free bits, in the order of their measurements.
    pub(super) free: Range<usize>,
    pub(super) free_bits: usize,
    words: usize,
    /// The positions of single bits. Those of the input observables end with that of the constant 1.
    output_stabilizers: Vec<usize>,
    pub(super) output_observables: Vec<usize>,
    input_stabilizers: Vec<usize>,
    pub(super) input_observables: Vec<usize>,
    /// A bit without a meaning.
    spare: usize,
}

/// Takes words for `bits` bits from the end of a state of `words` words.
fn allocate(words: &mut usize, bits: usize) -> Range<usize> {
    let start = *words;
    *words += bits.div_ceil(64);
    start..*words
}

/// Takes words for `ports`, and returns them and the positions of the ports' stabilizers and observables.
fn allocate_ports(words: &mut usize, ports: &[PortShape]) -> (Vec<Range<usize>>, Vec<usize>, Vec<usize>) {
    let (mut ranges, mut stabilizers, mut observables) = (vec![], vec![], vec![]);
    for port in ports {
        let range = allocate(words, port.stabilizers + port.observables);
        let first_observable = range.start * 64 + port.stabilizers;
        stabilizers.extend(range.start * 64..first_observable);
        observables.extend(first_observable..first_observable + port.observables);
        ranges.push(range);
    }
    (ranges, stabilizers, observables)
}

impl Layout {
    fn new(solve: &SolvePlan, readouts: usize, inputs: &[PortShape], outputs: &[PortShape]) -> Self {
        let mut words = 0;
        allocate(&mut words, solve.rules.len());
        let dependencies = allocate(&mut words, solve.dependencies.len());
        let (outputs, output_stabilizers, output_observables) = allocate_ports(&mut words, outputs);
        let (inputs, input_stabilizers, mut input_observables) = allocate_ports(&mut words, inputs);
        let constants = allocate(&mut words, 2);
        input_observables.push(constants.start * 64);
        let free_bits = solve.rules.iter().filter(|rule| rule.is_none()).count();
        Self {
            dependencies,
            outputs,
            inputs,
            readouts: allocate(&mut words, readouts),
            free: allocate(&mut words, free_bits),
            free_bits,
            words,
            output_stabilizers,
            output_observables,
            input_stabilizers,
            input_observables,
            spare: constants.start * 64 + 1,
        }
    }
}

/// The state starts from `constants`, errors toggle single bits of it, and the map adds everything else.
pub(super) struct WordPlan {
    pub(super) layout: Layout,
    constants: Vec<u64>,
    map: BitMap,
    /// The bits of the state that each constraint of [`SolvePlan`] toggles: finished checks, then readouts.
    constraints: Vec<Vec<u32>>,
    finished: usize,
    /// What the redundant constraints say about readouts.
    determined: Vec<Determined>,
    footprints: Footprints,
}

/// A parity of readouts that the checks determine, which is that of some bits of the state.
struct Determined {
    readouts: BitRow,
    sources: Vec<usize>,
}

/// A readout whose value is given: `value`, plus that of the earlier readouts `others`.
pub(super) struct Assumed {
    pub(super) readout: usize,
    pub(super) others: Vec<usize>,
    pub(super) value: bool,
}

impl Assumed {
    /// The values that are not `None`, by readout.
    pub(super) fn given(readouts: &[Option<bool>]) -> Vec<Self> {
        let readouts = readouts.iter().enumerate();
        let given = readouts.filter_map(|(readout, value)| {
            value.map(|value| Self {
                readout,
                others: vec![],
                value,
            })
        });
        given.collect()
    }
}

/// A parity of readouts and its value.
struct Equation {
    readouts: BitRow,
    value: bool,
}

/// The bits that an error toggles, seldom more than four in a circuit. Toggling always as many leaves nothing for the
/// processor to predict. They are filled up with the spare bit; or [`Footprints::LONG`] and their range in `long`.
pub(super) type Footprint = [u32; 4];

/// The bits that each error toggles.
#[derive(Default)]
struct Footprints {
    errors: Vec<Footprint>,
    long: Vec<u32>,
}

impl Footprints {
    const LONG: u32 = u32::MAX;

    /// The bits that the errors `0..count` toggle, which `extend` adds to a buffer, some of them perhaps several times.
    fn new(count: usize, extend: impl Fn(usize, &mut Vec<u32>), spare: u32) -> Self {
        let (mut long, mut set) = (vec![], vec![]);
        let errors = (0..count)
            .map(|error| {
                set.clear();
                extend(error, &mut set);
                cancel_pairs_in_place(&mut set);
                let mut bits = [spare; 4];
                if let Some(short) = bits.get_mut(..set.len()) {
                    short.copy_from_slice(&set);
                } else {
                    let start = long.len() as u32;
                    long.extend_from_slice(&set);
                    bits[..3].copy_from_slice(&[Self::LONG, start, long.len() as u32]);
                }
                bits
            })
            .collect();
        Self { errors, long }
    }

    /// Toggle the bits of `errors`. `found` is a buffer.
    fn apply(&self, errors: &[u32], found: &mut Vec<Footprint>, state: &mut [u64]) {
        // Most footprints are not in a fast cache. Reading all of them first lets the processor wait for several at once.
        found.clear();
        found.extend(errors.iter().map(|&error| self.errors[error as usize]));
        for bits in found.iter() {
            if bits[0] == Self::LONG {
                for &bit in &self.long[bits[1] as usize..bits[2] as usize] {
                    linear::toggle(state, bit as usize);
                }
            } else {
                for &bit in bits {
                    linear::toggle(state, bit as usize);
                }
            }
        }
    }
}

impl WordPlan {
    pub(super) fn new(
        (inputs, outputs): (&[PortShape], &[PortShape]),
        finished: &[CheckTerms],
        unfinished: &[CheckTerms],
        solve: &SolvePlan,
        errors: &[ErrorEffect],
        [
            correction_propagation,
            readout_propagation,
            logical_correction,
            physical_correction,
        ]: [&SparseRows; 4],
    ) -> Self {
        let readouts = readout_propagation.rows.len();
        let layout = Layout::new(solve, readouts, inputs, outputs);
        let indices = |range: &Range<usize>, count: usize| (range.start * 64..).take(count).collect::<Vec<_>>();
        let measurements = indices(&(0..0), solve.rules.len());

        let mut constraints = vec![vec![]; finished.len() + readouts];
        for (measurement, rule) in solve.rules.iter().enumerate() {
            for &constraint in rule.iter().flat_map(|rule| &rule.constraints) {
                constraints[constraint as usize].push(measurement as u32);
            }
        }
        for (index, dependency) in solve.dependencies.iter().enumerate() {
            for &constraint in dependency {
                constraints[constraint as usize].push((layout.dependencies.start * 64 + index) as u32);
            }
        }

        let mut constants = vec![0; layout.words];
        linear::toggle(&mut constants, *layout.input_observables.last().expect("the constant 1"));
        // What the state's bits take from the inputs, the readouts and the free bits.
        let mut terms = correction_propagation.terms(&layout.output_observables, &layout.input_observables);
        terms.extend(logical_correction.terms(&layout.output_observables, &indices(&layout.readouts, readouts)));
        let mut add_check = |check: &CheckTerms, bits: &[u32]| {
            for &bit in bits {
                if check.flipped != 0 {
                    linear::toggle(&mut constants, bit as usize);
                }
                let inputs = check.inputs.iter().map(|&input| layout.input_stabilizers[input as usize]);
                terms.extend(inputs.map(|input| (bit as usize, input)));
            }
        };
        for (check, bits) in finished.iter().zip(&constraints) {
            add_check(check, bits);
        }
        for (check, &position) in unfinished.iter().zip(&layout.output_stabilizers) {
            add_check(check, &[position as u32]);
        }
        for (readout, bits) in constraints[finished.len()..].iter().enumerate() {
            let observables = readout_propagation.rows[readout].iter();
            let observables = observables.map(|&column| layout.input_observables[column as usize]);
            let sources: Vec<usize> = observables.chain([layout.readouts.start * 64 + readout]).collect();
            terms.extend(
                bits.iter()
                    .flat_map(|&bit| sources.iter().map(move |&source| (bit as usize, source))),
            );
        }
        let determined = solve.dependencies.iter().zip(layout.dependencies.start * 64..);
        let determined = determined.map(|(dependency, bit)| {
            let mut readouts_of = BitRow::new(readouts);
            // The bit of the dependency itself has the errors, and the checks that are naturally flipped.
            let mut sources = vec![bit];
            for &constraint in dependency {
                let constraint = constraint as usize;
                if let Some(readout) = constraint.checked_sub(finished.len()) {
                    readouts_of.set(readout);
                    let observables = readout_propagation.rows[readout].iter();
                    sources.extend(observables.map(|&column| layout.input_observables[column as usize]));
                } else {
                    let inputs = finished[constraint].inputs.iter();
                    sources.extend(inputs.map(|&input| layout.input_stabilizers[input as usize]));
                }
            }
            Determined {
                readouts: readouts_of,
                sources: cancel_pairs(sources),
            }
        });
        let determined = determined.filter(|determined| determined.readouts.count() > 0).collect();
        let free_measurements = solve.rules.iter().enumerate().filter(|(_, rule)| rule.is_none());
        let free_bits = free_measurements.zip(layout.free.start * 64..);
        terms.extend(free_bits.map(|((measurement, _), free)| (measurement, free)));
        let mut map = BitMap::default();
        map.then(terms);

        // Measurements that depend on earlier ones, grouped by the length of the longest chain of these.
        let mut depths = vec![0_usize; solve.rules.len()];
        let mut stages: Vec<Vec<(usize, usize)>> = vec![];
        for (measurement, rule) in solve.rules.iter().enumerate() {
            let others = rule.iter().flat_map(|rule| &rule.others).map(|&other| other as usize);
            let depth = others.clone().map(|other| depths[other] + 1).max().unwrap_or(0);
            depths[measurement] = depth;
            stages.resize(stages.len().max(depth), vec![]);
            if depth > 0 {
                stages[depth - 1].extend(others.map(|other| (measurement, other)));
            }
        }
        stages.into_iter().for_each(|stage| map.then(stage));
        let mut terms = physical_correction.terms(&layout.output_observables, &measurements);
        for (check, &position) in unfinished.iter().zip(&layout.output_stabilizers) {
            terms.extend(check.local.iter().map(|&local| (position, local as usize)));
        }
        map.then(terms);

        let mut plan = Self {
            layout,
            constants,
            map,
            constraints,
            finished: finished.len(),
            determined,
            footprints: Footprints::default(),
        };
        plan.footprints = Footprints::new(
            errors.len(),
            |error, set| set.extend(plan.toggled_by(&errors[error])),
            plan.layout.spare as u32,
        );
        plan
    }

    /// The bits of the state that `effect` toggles, some of them perhaps several times.
    fn toggled_by(&self, effect: &ErrorEffect) -> impl Iterator<Item = u32> {
        let readouts = effect.readouts.iter().map(|&readout| self.finished as u32 + readout);
        let constraints = effect.finished.iter().copied().chain(readouts);
        let position = |positions: &[usize], index: u32| positions[index as usize] as u32;
        let stabilizers = effect.unfinished.iter();
        let observables = effect.residual.iter();
        constraints
            .flat_map(|constraint| self.constraints[constraint as usize].iter().copied())
            .chain(stabilizers.map(move |&check| position(&self.layout.output_stabilizers, check)))
            .chain(observables.map(move |&row| position(&self.layout.output_observables, row)))
    }

    /// Set `state` to what it is without errors, inputs, readouts and free bits.
    pub(super) fn start(&self, state: &mut Vec<u64>) {
        state.clear();
        state.extend_from_slice(&self.constants);
    }

    /// Toggle the bits that errors flip. `found` is a buffer.
    pub(super) fn apply_errors(&self, errors: &[u32], found: &mut Vec<Footprint>, state: &mut [u64]) {
        self.footprints.apply(errors, found, state);
    }

    /// Toggle the bits that `effect` flips.
    pub(super) fn apply_effect(&self, effect: &ErrorEffect, state: &mut [u64]) {
        for bit in self.toggled_by(effect) {
            linear::toggle(state, bit as usize);
        }
    }

    /// Choose the readouts: `assumed` ones, which are in order, and others at random with the coins that `flip` returns.
    ///
    /// The errors, the inputs and the changes that [`Self::toggle_readout`] makes have to be in `state` already.
    pub(super) fn choose_readouts(
        &self,
        count: usize,
        assumed: &[Assumed],
        mut flip: impl FnMut() -> bool,
        state: &mut [u64],
    ) {
        let first = self.layout.readouts.start * 64;
        let is_set = |state: &[u64], readout: usize| linear::bit(state, first + readout) != 0;
        let mut rest = assumed.iter().peekable();
        for readout in 0..count {
            let value = match rest.next_if(|assumed| assumed.readout == readout) {
                Some(assumed) => assumed
                    .others
                    .iter()
                    .fold(assumed.value, |sum, &other| sum ^ is_set(state, other)),
                None => flip(),
            };
            if value {
                linear::toggle(state, first + readout);
            }
        }
        if !self.determined.is_empty() {
            self.correct_determined_readouts(count, assumed, state);
        }
    }

    /// Change the readouts that follow from earlier ones, from the checks and from `assumed`.
    fn correct_determined_readouts(&self, count: usize, assumed: &[Assumed], state: &mut [u64]) {
        let first = self.layout.readouts.start * 64;
        let is_set = |state: &[u64], readout: usize| linear::bit(state, first + readout) != 0;
        // The last readout of every independent equation follows from the earlier ones.
        let mut equations: Vec<Option<Equation>> = (0..count).map(|_| None).collect();
        let determined = self.determined.iter().map(|determined| Equation {
            readouts: BitRow(determined.readouts.0.clone()),
            value: determined
                .sources
                .iter()
                .fold(false, |sum, &bit| sum ^ (linear::bit(state, bit) != 0)),
        });
        let assumed = assumed.iter().map(|assumed| {
            let mut readouts = BitRow::new(count);
            assumed.others.iter().for_each(|&other| readouts.set(other));
            readouts.set(assumed.readout);
            Equation {
                readouts,
                value: assumed.value,
            }
        });
        for mut equation in assumed.chain(determined) {
            while let Some(last) = equation.readouts.last() {
                let Some(other) = &equations[last] else {
                    equations[last] = Some(equation);
                    break;
                };
                equation.readouts.xor(&other.readouts);
                equation.value ^= other.value;
            }
        }
        for (readout, equation) in equations.iter().enumerate() {
            if let Some(equation) = equation {
                let wrong = equation
                    .readouts
                    .ones()
                    .fold(equation.value, |sum, other| sum ^ is_set(state, other));
                if wrong {
                    linear::toggle(state, first + readout);
                }
            }
        }
    }

    /// Flip the value that the measurements of `readout` have to add up to.
    pub(super) fn toggle_readout(&self, readout: usize, state: &mut [u64]) {
        for &bit in &self.constraints[self.finished + readout] {
            linear::toggle(state, bit as usize);
        }
    }

    /// Compute the measurements and the output ports from everything else, which `state` has already.
    pub(super) fn finish(&self, state: &mut [u64]) {
        self.map.apply(state);
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/sampler_word_plan_test.rs"]
mod tests;
