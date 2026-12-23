//! Exact native outcomes of `@CLIFFORD_PROXY` rotations.
//!
//! An error row lists the rotations it inverts, and the gadget stores each
//! rotation axis's footprint and measured value. `deq/transpiler/clifford_proxy.py`
//! derives this data and the sampling rule implemented by [`CliffordProxy::sample`].

use super::{BitRow, ErrorEffect};
use crate::jit;
use prost_types::{Struct, value::Kind};
use rand::Rng;
use rand_xoshiro::Xoshiro256PlusPlus;
use std::collections::BTreeMap;

const INVERTED_ROTATIONS_KEY: &str = "inverted_rotations";
const PROXY_ROTATIONS_KEY: &str = "proxy_rotations";
const PROXY_OUTPUT_KEY: &str = "proxy_output";

/// The output's frame column that its own rotation, about logical Z, flips.
const X_COLUMN: u32 = 0;

type ParseResult<T> = Result<T, String>;

/// A rotation axis with measured value `branches . r + parity` for uniformly random bits `r`.
struct Axis {
    footprint: ErrorEffect,
    /// Numbers of the parities that the footprint flips.
    parities: Vec<usize>,
    branches: BitRow,
    parity: bool,
}

pub(super) struct CliffordProxy {
    /// The gadget's rotations, followed by the output magic state's own rotation if it has one.
    axes: Vec<Axis>,
    /// The Pauli frame after which an odd number of quarter turns of the output is compared.
    odd_turn_frame: Option<ErrorEffect>,
    branch_count: usize,
    /// How many parities the axes flip in total, and the one of the output's own rotation.
    parity_count: usize,
    output_parity: usize,
    /// The rotations inverted by each error row.
    inverted_by_error: Vec<Vec<u32>>,
}

impl CliffordProxy {
    /// Read the rotation data of a gadget type, or `None` if it has no `@CLIFFORD_PROXY` rotations.
    pub(super) fn parse(
        gadget_type: &jit::JitGadgetType,
        is_in_range: impl Fn(&ErrorEffect) -> bool,
    ) -> ParseResult<Option<Self>> {
        let inverted_by_error = gadget_type
            .errors
            .iter()
            .map(|error| {
                let metadata = error.base.as_ref().and_then(|base| base.metadata.as_ref());
                match metadata {
                    Some(metadata) if metadata.fields.contains_key(INVERTED_ROTATIONS_KEY) => {
                        indices(metadata, INVERTED_ROTATIONS_KEY)
                    }
                    _ => Ok(vec![]),
                }
            })
            .collect::<ParseResult<Vec<_>>>()?;
        let metadata = gadget_type.base.as_ref().and_then(|base| base.metadata.as_ref());
        let field = |key: &str| metadata.and_then(|metadata| metadata.fields.get(key)?.kind.as_ref());
        let mut objects = match field(PROXY_ROTATIONS_KEY) {
            None => vec![],
            Some(Kind::ListValue(list)) => list.values.iter().map(|value| value.kind.as_ref()).collect(),
            Some(_) => return Err(format!("\"{PROXY_ROTATIONS_KEY}\" must be a list")),
        };
        if inverted_by_error
            .iter()
            .flatten()
            .any(|&rotation| rotation as usize >= objects.len())
        {
            return Err(format!(
                "an error's \"{INVERTED_ROTATIONS_KEY}\" refers to a missing rotation"
            ));
        }
        if objects.is_empty() {
            return Ok(None);
        }
        let output = field(PROXY_OUTPUT_KEY);
        objects.extend(output.map(Some));
        let odd_turn_frame = match output {
            Some(Kind::StructValue(output)) => Some(ErrorEffect {
                residual: indices(output, "odd_turn_frame")?,
                ..ErrorEffect::default()
            }),
            _ => None,
        };
        let parsed = objects
            .into_iter()
            .map(|object| match object {
                Some(Kind::StructValue(object)) => parse_axis(object),
                _ => Err("each rotation must be an object".into()),
            })
            .collect::<ParseResult<Vec<_>>>()?;
        let branch_count = parsed
            .iter()
            .flat_map(|(_, branches, _)| branches)
            .max()
            .map_or(0, |&branch| branch as usize + 1);
        let mut numbers: BTreeMap<(usize, u32), usize> = BTreeMap::new();
        let mut number = |parity| {
            let next = numbers.len();
            *numbers.entry(parity).or_insert(next)
        };
        let output_parity = number((RESIDUAL, X_COLUMN));
        let axes: Vec<Axis> = parsed
            .into_iter()
            .map(|(footprint, branches, parity)| {
                let mut row = BitRow::new(branch_count);
                for branch in branches {
                    row.set(branch as usize);
                }
                Axis {
                    parities: flipped_parities(&footprint).map(&mut number).collect(),
                    footprint,
                    branches: row,
                    parity,
                }
            })
            .collect();
        if !axes
            .iter()
            .map(|axis| &axis.footprint)
            .chain(&odd_turn_frame)
            .all(is_in_range)
        {
            return Err("a rotation refers to a missing check, readout, or observable".into());
        }
        Ok(Some(Self {
            axes,
            odd_turn_frame,
            branch_count,
            parity_count: numbers.len(),
            output_parity,
            inverted_by_error,
        }))
    }

    /// The rotations inverted by an error row.
    pub(super) fn inverted_by(&self, error: usize) -> &[u32] {
        &self.inverted_by_error[error]
    }

    /// The number of rotations that errors can invert.
    pub(super) fn rotation_count(&self) -> usize {
        self.axes.len() - usize::from(self.odd_turn_frame.is_some())
    }

    /// Everything that inverted rotations can flip.
    pub(super) fn footprints(&self) -> impl Iterator<Item = &ErrorEffect> {
        self.axes.iter().map(|axis| &axis.footprint).chain(&self.odd_turn_frame)
    }

    /// Draw the extra effects of the rotations inverted by the `fired` errors.
    pub(super) fn sample(&self, fired: &[u32], rng: &mut Xoshiro256PlusPlus) -> Vec<&ErrorEffect> {
        let mut inverted = vec![false; self.axes.len()];
        for &rotation in fired.iter().flat_map(|&error| self.inverted_by(error as usize)) {
            inverted[rotation as usize] ^= true;
        }
        let rotations: Vec<usize> = (0..inverted.len()).filter(|&rotation| inverted[rotation]).collect();
        if rotations.is_empty() {
            return vec![];
        }
        let outcomes = self.outcomes(rotations);
        let branches: Vec<u64> = (0..self.branch_count.div_ceil(64)).map(|_| rng.next_u64()).collect();
        outcomes
            .terms
            .iter()
            .filter(|&&(rotation, constant)| {
                let row = &self.axes[rotation].branches.0;
                let overlap = row.iter().zip(&branches).fold(0, |sum, (a, b)| sum ^ (a & b));
                constant ^ (overlap.count_ones() % 2 == 1)
            })
            .map(|&(rotation, _)| &self.axes[rotation].footprint)
            .chain(outcomes.frame)
            .collect()
    }

    /// The outcomes of a nonempty set of inverted `rotations`: `base`, XORed with a uniformly random subset
    /// of `generators`, both encoded as sets of flips by `encode`.
    pub(super) fn law<const WORDS: usize>(
        &self,
        rotations: Vec<usize>,
        encode: impl Fn(&ErrorEffect) -> [u64; WORDS],
    ) -> Law<WORDS> {
        let outcomes = self.outcomes(rotations);
        let mut base = outcomes.frame.map_or([0; WORDS], &encode);
        let mut generators = vec![[0; WORDS]; self.branch_count];
        for (rotation, constant) in outcomes.terms {
            let axis = &self.axes[rotation];
            let footprint = encode(&axis.footprint);
            if constant {
                xor(&mut base, &footprint);
            }
            axis.branches
                .ones()
                .for_each(|branch| xor(&mut generators[branch], &footprint));
        }
        generators.retain(|generator| *generator != [0; WORDS]);
        Law { base, generators }
    }

    /// Resolve which footprints a nonempty set of inverted rotations applies.
    ///
    /// Inverting rotations turns the output magic state by quarter turns about logical Z,
    /// each equivalent to a Pauli: `I` or `Z` after an even number, `X` or `Y` after an odd
    /// number. If the checks do not fix the turn, the state is the even mixture of `I` and `Z`.
    fn outcomes(&self, mut rotations: Vec<usize>) -> Outcomes<'_> {
        let mut constraints = self.constraints(&rotations);
        let mut frame = None;
        if self.odd_turn_frame.is_some() && !constraints.fixes_output {
            rotations.push(self.axes.len() - 1);
            let after_odd_turns = self.constraints(&rotations);
            if after_odd_turns.fixes_output {
                constraints = after_odd_turns;
                frame = self.odd_turn_frame.as_ref();
            } else {
                rotations.pop();
            }
        }
        let terms = rotations
            .into_iter()
            .zip(constraints.offsets)
            .map(|(rotation, offset)| (rotation, self.axes[rotation].parity ^ offset))
            .collect();
        Outcomes { terms, frame }
    }

    /// Solve `v . b = |b| / 2` for the sets `b` of inverted axes that are both flipped
    /// together by some parity of checks and multiply to a stabilizer of the proxy state.
    fn constraints(&self, rotations: &[usize]) -> Constraints {
        let output_marker = self.branch_count + rotations.len();
        let stride = output_marker / 64 + 1;
        let toggle = |row: &mut [u64], column: usize| row[column / 64] ^= 1 << (column % 64);
        // One row per flipped parity, all in `rows`.
        let mut rows: Vec<u64> = vec![];
        let mut row_of_parity = vec![usize::MAX; self.parity_count];
        let mut row = |parity: usize, rows: &mut Vec<u64>| {
            if row_of_parity[parity] == usize::MAX {
                row_of_parity[parity] = rows.len();
                rows.resize(rows.len() + stride, 0);
            }
            row_of_parity[parity]..row_of_parity[parity] + stride
        };
        if self.odd_turn_frame.is_some() {
            let output = row(self.output_parity, &mut rows);
            toggle(&mut rows[output], output_marker);
        }
        for (position, &rotation) in rotations.iter().enumerate() {
            let axis = &self.axes[rotation];
            for &parity in &axis.parities {
                let range = row(parity, &mut rows);
                let row = &mut rows[range];
                row.iter_mut()
                    .zip(&axis.branches.0)
                    .for_each(|(word, branches)| *word ^= branches);
                toggle(row, self.branch_count + position);
            }
        }
        reduce(&mut rows, stride, output_marker);
        let mut constraints = Constraints {
            offsets: vec![false; rotations.len()],
            fixes_output: false,
        };
        for row in rows.chunks_exact(stride) {
            let mut ones = ones(row);
            let Some(pivot) = ones.next().filter(|&first| first >= self.branch_count) else {
                continue;
            };
            let fixes_output = row[output_marker / 64] >> (output_marker % 64) & 1 != 0;
            if pivot < output_marker {
                let members = 1 + ones.count() - usize::from(fixes_output);
                constraints.offsets[pivot - self.branch_count] = members % 4 == 2;
            }
            constraints.fixes_output |= fixes_output;
        }
        constraints
    }
}

/// Bring rows of `stride` words into reduced echelon form on their first `columns` bits.
fn reduce(rows: &mut [u64], stride: usize, columns: usize) {
    let mut start = 0;
    for column in 0..columns {
        let (word, bit) = (column / 64, column % 64);
        let is_set = |row: &[u64]| row[word] >> bit & 1 != 0;
        let Some(found) = rows[start..].chunks_exact(stride).position(is_set) else {
            continue;
        };
        for offset in 0..stride {
            rows.swap(start + offset, start + found * stride + offset);
        }
        let (above, rest) = rows.split_at_mut(start);
        let (pivot, below) = rest.split_at_mut(stride);
        for row in above.chunks_exact_mut(stride).chain(below.chunks_exact_mut(stride)) {
            if is_set(row) {
                row.iter_mut().zip(&*pivot).for_each(|(word, other)| *word ^= other);
            }
        }
        start += stride;
    }
}

fn ones(words: &[u64]) -> impl Iterator<Item = usize> + '_ {
    words.iter().enumerate().flat_map(|(index, &word)| {
        let mut rest = word;
        std::iter::from_fn(move || {
            let bit = rest.trailing_zeros() as usize;
            rest &= rest.wrapping_sub(1);
            (bit < 64).then_some(index * 64 + bit)
        })
    })
}

/// The affine space of flips that a set of inverted rotations can cause.
pub(super) struct Law<const WORDS: usize> {
    pub(super) base: [u64; WORDS],
    pub(super) generators: Vec<[u64; WORDS]>,
}

pub(super) fn xor<const WORDS: usize>(target: &mut [u64; WORDS], other: &[u64; WORDS]) {
    for (word, other) in target.iter_mut().zip(other) {
        *word ^= other;
    }
}

struct Outcomes<'a> {
    /// Axes whose footprint applies if `constant ^ branches . r` is 1 for random bits `r`.
    terms: Vec<(usize, bool)>,
    frame: Option<&'a ErrorEffect>,
}

struct Constraints {
    /// One solution `v`, by position in the inverted rotations.
    offsets: Vec<bool>,
    /// Whether the checks fix the output's logical state along its own axis.
    fixes_output: bool,
}

const RESIDUAL: usize = 3;

/// The parities that a footprint flips, as `(kind, index)`.
fn flipped_parities(footprint: &ErrorEffect) -> impl Iterator<Item = (usize, u32)> + '_ {
    [
        &footprint.finished,
        &footprint.unfinished,
        &footprint.readouts,
        &footprint.residual,
    ]
    .into_iter()
    .enumerate()
    .flat_map(|(kind, indices)| indices.iter().map(move |&index| (kind, index)))
}

fn parse_axis(object: &Struct) -> ParseResult<(ErrorEffect, Vec<u32>, bool)> {
    let footprint = ErrorEffect {
        finished: indices(object, "finished")?,
        unfinished: indices(object, "unfinished")?,
        readouts: indices(object, "readouts")?,
        residual: indices(object, "residual")?,
    };
    let Some(Kind::BoolValue(parity)) = object.fields.get("parity").and_then(|value| value.kind.as_ref()) else {
        return Err("a rotation's \"parity\" must be a boolean".into());
    };
    Ok((footprint, indices(object, "branches")?, *parity))
}

/// Read a strictly increasing list of indices.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn indices(object: &Struct, key: &str) -> ParseResult<Vec<u32>> {
    let Some(Kind::ListValue(list)) = object.fields.get(key).and_then(|value| value.kind.as_ref()) else {
        return Err(format!("\"{key}\" must be a list"));
    };
    let result = list
        .values
        .iter()
        .map(|value| match value.kind {
            Some(Kind::NumberValue(number)) if number.fract() == 0.0 && (0.0..=f64::from(u32::MAX)).contains(&number) => {
                Ok(number as u32)
            }
            _ => Err(format!("\"{key}\" must contain nonnegative integers")),
        })
        .collect::<ParseResult<Vec<_>>>()?;
    if result.is_sorted_by(|a, b| a < b) {
        Ok(result)
    } else {
        Err(format!("\"{key}\" must be strictly increasing"))
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/clifford_proxy_test.rs"]
mod tests;
