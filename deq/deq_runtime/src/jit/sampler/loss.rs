//! Losses of qubits in gadgets with a loss model, and the mutually exclusive errors and losses of one fault.

use super::draws::{self, Rate};
use super::{EXCLUSIVE_LINK_KEY, Result, TypePlan, mix};
use crate::bin;
use crate::bin::gadget_type::LossModel;
use prost_types::{Struct, value::Kind};
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use std::fmt;

/// Loss metadata key identifying the deterministic companion Pauli error row of a mixed correlated branch.
const EXCLUSIVE_COMPANION_PAULI_KEY: &str = "co_pauli";
/// Loss metadata key listing companion-only `source_errors` excluded from stochastic Pauli-envelope draws.
const EXCLUSIVE_SKIP_SOURCES_KEY: &str = "co_skip";

type ParseResult<T> = std::result::Result<T, String>;

/// An error or loss row of a gadget type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Row {
    Error(usize),
    Loss(usize),
}

impl fmt::Display for Row {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Error(index) => write!(formatter, "error {index}"),
            Self::Loss(index) => write!(formatter, "loss {index}"),
        }
    }
}

/// One fault: a single row, or mutually exclusive linked ones.
#[derive(Debug)]
pub(super) struct Event {
    pub(super) rows: Vec<Row>,
    pub(super) cumulative: Vec<f64>,
    pub(super) total: f64,
}

impl Event {
    pub(super) fn has_loss(&self) -> bool {
        self.rows.iter().any(|row| matches!(row, Row::Loss(_)))
    }
}

/// The [`EXCLUSIVE_LINK_KEY`] links between rows. Loss `k` has the number `errors + k`.
pub(super) struct Links {
    errors: usize,
    next: Vec<Option<usize>>,
    is_target: Vec<bool>,
}

impl Links {
    pub(super) fn new(errors: usize, losses: usize) -> Self {
        Self {
            errors,
            next: vec![None; errors + losses],
            is_target: vec![false; errors + losses],
        }
    }

    fn number(&self, row: Row) -> usize {
        match row {
            Row::Error(index) => index,
            Row::Loss(index) => self.errors + index,
        }
    }

    fn row(&self, number: usize) -> Row {
        number.checked_sub(self.errors).map_or(Row::Error(number), Row::Loss)
    }

    /// Read the link in the `metadata` of `source`, if any.
    pub(super) fn add(&mut self, source: Row, metadata: Option<&Struct>) -> ParseResult<()> {
        let Some(link) = metadata.and_then(|metadata| metadata.fields.get(EXCLUSIVE_LINK_KEY)) else {
            return Ok(());
        };
        let target = match &link.kind {
            // A number refers to a row of the same kind.
            Some(Kind::NumberValue(number)) => {
                let (Row::Error(index) | Row::Loss(index)) = source;
                if number.fract() != 0.0 || *number <= index as f64 {
                    return Err(format!("{source} must link forward to an existing entry"));
                }
                match source {
                    Row::Error(_) => Row::Error(*number as usize),
                    Row::Loss(_) => Row::Loss(*number as usize),
                }
            }
            Some(Kind::StringValue(text)) => {
                let index = |digits: &str| {
                    digits
                        .bytes()
                        .all(|byte| byte.is_ascii_digit())
                        .then(|| digits.parse().ok())?
                };
                let target = (text.strip_prefix('E').and_then(index).map(Row::Error))
                    .or_else(|| text.strip_prefix('L').and_then(index).map(Row::Loss));
                target.ok_or_else(|| format!("{source} has an invalid \"co\" link {text:?}"))?
            }
            _ => return Err(format!("{source} has a \"co\" link that is neither a number nor a string")),
        };
        let exists = match target {
            Row::Error(index) => index < self.errors,
            Row::Loss(index) => index < self.next.len() - self.errors,
        };
        let is_backward = match (source, target) {
            (Row::Error(from), Row::Error(to)) | (Row::Loss(from), Row::Loss(to)) => to <= from,
            _ => false,
        };
        if !exists || is_backward {
            return Err(format!("{source} must link forward to an existing entry"));
        }
        let (from, to) = (self.number(source), self.number(target));
        if std::mem::replace(&mut self.is_target[to], true) {
            return Err(format!("{target} is linked from more than one entry"));
        }
        self.next[from] = Some(to);
        Ok(())
    }

    /// Every fault that can happen, except for the errors that come with a loss.
    pub(super) fn events(&self, losses: &[LossNode], probability: impl Fn(Row) -> f64) -> ParseResult<Vec<Event>> {
        let mut is_visited = vec![false; self.next.len()];
        for error in losses.iter().filter_map(|loss| loss.companion) {
            let error = error as usize;
            if std::mem::replace(&mut is_visited[error], true) {
                return Err(format!("error {error} is claimed as \"co_pauli\" by more than one loss node"));
            }
            if self.is_target[error] || self.next[error].is_some() {
                return Err(format!(
                    "error {error} cannot both be \"co_pauli\" and participate in a \"co\" chain"
                ));
            }
        }
        let mut events = vec![];
        for head in 0..self.next.len() {
            if is_visited[head] || self.is_target[head] {
                continue;
            }
            let (mut rows, mut cumulative, mut total) = (vec![], vec![], 0.0);
            let mut current = Some(head);
            while let Some(number) = current {
                is_visited[number] = true;
                let row = self.row(number);
                total += probability(row);
                rows.push(row);
                cumulative.push(total);
                current = self.next[number];
            }
            if total > 1.0 + 1e-9 {
                return Err(format!(
                    "exclusive chain starting at {} has total probability {total}",
                    self.row(head)
                ));
            }
            if total > 0.0 {
                events.push(Event {
                    rows,
                    cumulative,
                    total: total.min(1.0),
                });
            }
        }
        if is_visited.contains(&false) {
            return Err("exclusive \"co\" links contain a cycle".into());
        }
        Ok(events)
    }
}

/// What the loss of a qubit causes at one place of the circuit.
struct Consequences {
    /// Each of these errors happens with probability 1/2.
    continuation_errors: Vec<u32>,
    child_losses: Vec<u32>,
    child_output_qubits: Vec<u32>,
    loss_measurements: Vec<u32>,
}

/// A place where a qubit can get lost.
pub(super) struct LossNode {
    pub(super) probability: f64,
    /// More errors that each happen with probability 1/2 if the loss starts here.
    source_errors: Vec<u32>,
    /// An error that happens if the loss starts here.
    companion: Option<u32>,
    consequences: Consequences,
}

/// How many rows, qubits and measurements a loss model can refer to.
#[derive(Clone, Copy)]
pub(super) struct Limits {
    pub(super) errors: usize,
    pub(super) input_qubits: usize,
    pub(super) output_qubits: usize,
    pub(super) measurements: usize,
}

/// The loss model of a gadget type. Errors have their index in the gadget type.
pub(super) struct LossPlan {
    pub(super) nodes: Vec<LossNode>,
    /// For each input qubit that is already missing.
    inputs: Vec<Consequences>,
    /// The faults that can start a loss.
    pub(super) events: Vec<Event>,
    /// The events of each probability class.
    pub(super) classes: Vec<(Rate, Vec<usize>)>,
}

fn checked(indices: &[u64], limit: usize, what: &str) -> ParseResult<Vec<u32>> {
    let below = |&index: &u64| {
        if index < limit as u64 {
            Ok(index as u32)
        } else {
            Err(format!("{what} index {index} out of range 0..{limit}"))
        }
    };
    indices.iter().map(below).collect()
}

fn error_index(value: &prost_types::Value, errors: usize, what: &str) -> ParseResult<u32> {
    match value.kind {
        Some(Kind::NumberValue(number)) if number.fract() == 0.0 && (0.0..errors as f64).contains(&number) => {
            Ok(number as u32)
        }
        _ => Err(format!("{what} must be the index of an error")),
    }
}

impl LossPlan {
    /// Read `model`, and add the links of its losses to `links`.
    pub(super) fn new(model: &LossModel, limits: Limits, links: &mut Links) -> ParseResult<Self> {
        if model.input_losses.len() > limits.input_qubits {
            return Err(format!(
                "loss model has {} input_losses for {} input qubits",
                model.input_losses.len(),
                limits.input_qubits
            ));
        }
        let losses = model.losses.len();
        let mut nodes = vec![];
        for (index, loss) in model.losses.iter().enumerate() {
            let probability = loss.probability;
            if !(0.0..=1.0).contains(&probability) {
                return Err(format!("loss node {index} has probability {probability} outside [0, 1]"));
            }
            let metadata = loss.metadata.as_ref();
            links.add(Row::Loss(index), metadata)?;
            let field = |key: &str| metadata.and_then(|metadata| metadata.fields.get(key));
            let companion = field(EXCLUSIVE_COMPANION_PAULI_KEY)
                .map(|value| error_index(value, limits.errors, &format!("loss node {index} \"co_pauli\"")))
                .transpose()?;
            let mut source_errors = checked(&loss.source_errors, limits.errors, "source_error")?;
            if let Some(skipped) = field(EXCLUSIVE_SKIP_SOURCES_KEY) {
                let Some(Kind::ListValue(skipped)) = &skipped.kind else {
                    return Err(format!("loss node {index} \"co_skip\" must be a list"));
                };
                for value in &skipped.values {
                    let skipped = error_index(value, limits.errors, &format!("loss node {index} \"co_skip\" entry"))?;
                    source_errors.retain(|&error| error != skipped);
                }
            }
            let child_losses = checked(&loss.child_losses, losses, "child_loss")?;
            if child_losses.iter().any(|&child| child as usize <= index) {
                return Err(format!("loss node {index} has non-forward child_loss"));
            }
            nodes.push(LossNode {
                probability,
                source_errors,
                companion,
                consequences: Consequences {
                    continuation_errors: checked(&loss.continuation_errors, limits.errors, "continuation_error")?,
                    child_losses,
                    child_output_qubits: checked(&loss.child_output_qubits, limits.output_qubits, "child_output_qubit")?,
                    loss_measurements: checked(&loss.loss_measurements, limits.measurements, "loss_measurement")?,
                },
            });
        }
        let mut inputs = vec![];
        for input in &model.input_losses {
            inputs.push(Consequences {
                continuation_errors: checked(&input.continuation_errors, limits.errors, "input continuation_error")?,
                child_losses: checked(&input.child_losses, losses, "input child_loss")?,
                child_output_qubits: checked(&input.child_output_qubits, limits.output_qubits, "input child_output_qubit")?,
                loss_measurements: checked(&input.loss_measurements, limits.measurements, "input loss_measurement")?,
            });
        }
        Ok(Self {
            nodes,
            inputs,
            events: vec![],
            classes: vec![],
        })
    }
}

/// The losses in one gadget.
#[derive(Default)]
pub(super) struct Losses {
    /// The missing qubits of all input ports, and of all output ports.
    pub(super) inputs: Vec<u32>,
    pub(super) outputs: Vec<u32>,
    /// The measurements of missing qubits, packed.
    pub(super) measurements: Vec<u64>,
    /// Sets of nodes: where a loss starts, and what an earlier loss reaches.
    fresh: Vec<u64>,
    reached: Vec<u64>,
    /// Errors that each happen with probability 1/2.
    generators: Vec<u32>,
}

impl Losses {
    /// Prepare for a gadget with so many `measurements`. None of them is lost yet, and no qubit of any port is missing.
    pub(super) fn clear(&mut self, measurements: usize) {
        self.inputs.clear();
        self.outputs.clear();
        self.measurements.clear();
        self.measurements.resize(measurements.div_ceil(64), 0);
    }

    fn follow(&mut self, consequences: &Consequences) {
        self.generators.extend_from_slice(&consequences.continuation_errors);
        self.outputs.extend_from_slice(&consequences.child_output_qubits);
        for &measurement in &consequences.loss_measurements {
            set_bit(&mut self.measurements, measurement as usize);
        }
        for &child in &consequences.child_losses {
            set_bit(&mut self.reached, child as usize);
        }
    }

    /// Sample the losses that start in a gadget of type `plan`, and follow these and those of the inputs. The errors that
    /// they cause are added to `fired`. Returns how many losses start.
    #[inline(never)] // Gadgets without a loss model, by far the most, should not carry its code.
    pub(super) fn sample(
        &mut self,
        plan: &TypePlan,
        loss_plan: &LossPlan,
        modifier: Option<&bin::ProbabilityModifier>,
        seed: u64,
        fired: &mut Vec<u32>,
    ) -> Result<u64> {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(mix(seed ^ 0x1055_1055_1055_1055));
        for set in [&mut self.fresh, &mut self.reached] {
            set.clear();
            set.resize(loss_plan.nodes.len().div_ceil(64), 0);
        }
        self.generators.clear();
        for index in 0..self.inputs.len() {
            if let Some(consequences) = loss_plan.inputs.get(self.inputs[index] as usize) {
                self.follow(consequences);
            }
        }

        let mut happen = |row: Row| {
            let error = match row {
                Row::Error(index) => Some(index as u32),
                Row::Loss(index) => {
                    set_bit(&mut self.fresh, index);
                    loss_plan.nodes[index].companion
                }
            };
            fired.extend(error.map(|error| plan.numbers[error as usize]));
        };
        let has_error = |event: &Event| event.rows.iter().any(|row| matches!(row, Row::Error(_)));
        if let Some(modifier) = modifier.filter(|_| loss_plan.events.iter().any(has_error)) {
            let probabilities = plan.modified_error_probabilities(modifier)?;
            let probability = |row: Row| match row {
                Row::Error(index) => probabilities[plan.numbers[index] as usize],
                Row::Loss(index) => loss_plan.nodes[index].probability,
            };
            for event in &loss_plan.events {
                let probabilities = event.rows.iter().copied().map(probability);
                if let Some(chosen) = draws::happening(probabilities, draws::uniform(rng.next_u64())) {
                    happen(event.rows[chosen]);
                }
            }
        } else {
            for (rate, events) in &loss_plan.classes {
                let mut next = rate.failures(&mut rng);
                while let Some(&event) = usize::try_from(next).ok().and_then(|next| events.get(next)) {
                    let event = &loss_plan.events[event];
                    let mut chosen = 0;
                    if event.rows.len() > 1 {
                        let draw = draws::uniform(rng.next_u64()) * event.total;
                        chosen = draws::choose(&event.cumulative, draw);
                    }
                    happen(event.rows[chosen]);
                    next += 1 + rate.failures(&mut rng);
                }
            }
        }

        // A node reaches only later ones, so one pass over the nodes that are lost is enough.
        let mut started = 0;
        for word in 0..self.reached.len() {
            let mut later = u64::MAX;
            loop {
                let lost = (self.fresh[word] | self.reached[word]) & later;
                if lost == 0 {
                    break;
                }
                let bit = lost.trailing_zeros();
                later = u64::MAX.checked_shl(bit + 1).unwrap_or(0);
                let node = &loss_plan.nodes[word * 64 + bit as usize];
                if self.reached[word] >> bit & 1 == 0 {
                    started += 1;
                    self.generators.extend_from_slice(&node.source_errors);
                }
                self.follow(&node.consequences);
            }
        }

        self.generators.sort_unstable();
        self.generators.dedup();
        for errors in self.generators.chunks(64) {
            let coins = rng.next_u64();
            let happening = (0..).zip(errors).filter(|(index, _)| coins >> index & 1 != 0);
            fired.extend(happening.map(|(_, &error)| plan.numbers[error as usize]));
        }
        self.outputs.sort_unstable();
        self.outputs.dedup();
        Ok(started)
    }
}

fn set_bit(words: &mut [u64], index: usize) {
    words[index / 64] |= 1 << (index % 64);
}

#[cfg(test)]
#[path = "../../../tests/unit/sampler_loss_test.rs"]
mod tests;
