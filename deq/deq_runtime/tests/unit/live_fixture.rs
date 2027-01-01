//! A small library whose outcomes depend on everything before them, for the tests of live machines.

use crate::bin::{self, gadget_type};
use crate::jit::jit_gadget_type::{Check, Error, PresentMeasurement};
use crate::jit::sampler::ports::{Buffers, Patch, PortSampler};
use crate::jit::{JitGadgetType, JitLibrary, JitPortType, jit_port_type};
use crate::live::{GadgetLibrary, Placed, Qubit};
use crate::misc::clock::Cycle;
use crate::util::BitMatrix;
use rand::RngExt as _;
use std::collections::HashMap;

/// Port types of a patch, and of another one that only `Grow` accepts.
pub(crate) const PATCH: u64 = 1;
pub(crate) const SEED: u64 = 2;
/// Every port has so many stabilizers, and a logical observable.
const STABILIZERS: u64 = 2;

/// Name, rounds of measurements, whether it ends with a logical readout, and its input and output ports.
struct Shape(&'static str, u64, bool, &'static [u64], &'static [u64]);

const SHAPES: [Shape; 10] = [
    Shape("Prepare", 1, false, &[], &[PATCH]),
    Shape("Idle", 1, false, &[PATCH], &[PATCH]),
    Shape("Idle4", 4, false, &[PATCH], &[PATCH]),
    Shape("Frame", 0, false, &[PATCH], &[PATCH]),
    Shape("Merge", 3, true, &[PATCH, PATCH, PATCH], &[PATCH, PATCH]),
    Shape("Measure", 1, true, &[PATCH], &[]),
    Shape("Seed", 2, false, &[], &[SEED]),
    Shape("Grow", 1, false, &[SEED], &[PATCH]),
    Shape("Split", 1, false, &[PATCH], &[PATCH, PATCH]),
    Shape("Pair", 2, false, &[PATCH, PATCH], &[PATCH, PATCH]),
];

/// The matrix with ones at the diagonal of its first rows and columns.
fn diagonal(rows: usize, cols: usize) -> BitMatrix {
    let ones = 0..rows.min(cols.saturating_sub(1)) as u64;
    BitMatrix {
        rows: rows as u64,
        cols: cols as u64,
        i: ones.clone().collect(),
        j: ones.collect(),
    }
}

/// Every round measures the stabilizers of all patches once. Errors flip outcomes, stabilizers and observables with this
/// `probability` each.
fn gadget(gtype: u64, Shape(name, rounds, reads, inputs, outputs): &Shape, probability: f64) -> JitGadgetType {
    let (rounds, patches) = (*rounds, inputs.len().max(outputs.len()) as u64);
    let width = patches * STABILIZERS;
    let port = |&ptype: &u64| gadget_type::Port {
        ptype,
        ..Default::default()
    };
    let local = |measurement_index| PresentMeasurement {
        input_port: None,
        measurement_index,
    };
    // The value of a stabilizer before a round: of the round before, or of the input port.
    let before = |round: u64, index: u64| {
        let (patch, measurement_index) = (index / STABILIZERS, index % STABILIZERS);
        match round {
            0 if patch < inputs.len() as u64 => Some(PresentMeasurement {
                input_port: Some(patch),
                measurement_index,
            }),
            0 => None,
            _ => Some(local((round - 1) * width + index)),
        }
    };
    let compared = (0..rounds).flat_map(|round| (0..width).map(move |index| (round, index)));
    let finished = compared.filter_map(|(round, index)| {
        Some(Check {
            measurements: vec![before(round, index)?, local(round * width + index)],
            base: Some(bin::check_model_type::Check::default()),
        })
    });
    let finished: Vec<Check> = finished.collect();
    let unfinished = (0..outputs.len() as u64 * STABILIZERS).map(|index| Check {
        measurements: before(rounds, index).into_iter().collect(),
        base: Some(bin::check_model_type::Check::default()),
    });
    let unfinished: Vec<Check> = unfinished.collect();
    let error = |finished: Option<usize>, unfinished: Option<usize>, residual: Option<usize>, readout: bool| Error {
        finished_checks: finished.into_iter().map(|index| index as u64).collect(),
        unfinished_checks: unfinished.into_iter().map(|index| index as u64).collect(),
        base: Some(bin::error_model_type::Error {
            probability,
            residual: residual.into_iter().map(|index| index as u64).collect(),
            readout_flips: if readout { vec![0] } else { vec![] },
            ..Default::default()
        }),
    };
    let errors = (0..finished.len()).map(|index| error(Some(index), None, None, *reads && index == 0));
    let of_outputs = (0..unfinished.len()).map(|index| error(None, Some(index), None, false));
    let of_observables = (0..outputs.len()).map(|index| error(None, None, Some(index), false));
    let (last, count) = (rounds * width, usize::from(*reads));
    JitGadgetType {
        errors: errors.chain(of_outputs).chain(of_observables).collect(),
        finished_checks: finished,
        unfinished_checks: unfinished,
        base: Some(bin::GadgetType {
            gtype,
            name: (*name).into(),
            measurements: (0..last + count as u64)
                .map(|_| gadget_type::Measurement::default())
                .collect(),
            inputs: inputs.iter().map(port).collect(),
            outputs: outputs.iter().map(port).collect(),
            readouts: (0..count)
                .map(|_| gadget_type::Readout {
                    measurement_indices: vec![last],
                    ..Default::default()
                })
                .collect(),
            correction_propagation: Some(diagonal(outputs.len(), inputs.len() + 1)),
            readout_propagation: Some(diagonal(count, inputs.len() + 1)),
            ..Default::default()
        }),
    }
}

pub(crate) fn jit_library() -> JitLibrary {
    let port_types = [PATCH, SEED].map(|ptype| JitPortType {
        base: Some(bin::PortType {
            ptype,
            observables: vec![bin::port_type::Observable::default()],
            ..Default::default()
        }),
        stabilizers: (0..STABILIZERS).map(|_| jit_port_type::Stabilizer::default()).collect(),
        ..Default::default()
    });
    JitLibrary {
        port_types: port_types.into(),
        gadget_types: (1..).zip(&SHAPES).map(|(gtype, shape)| gadget(gtype, shape, 0.1)).collect(),
        ..Default::default()
    }
}

/// [`jit_library`] with all that a controller needs, whose gadgets have errors with this probability.
pub(crate) fn decodable_library(probability: f64) -> JitLibrary {
    let mut jit = jit_library();
    for error in jit.gadget_types.iter_mut().flat_map(|gadget_type| &mut gadget_type.errors) {
        error.base.as_mut().unwrap().probability = probability;
    }
    // The controller wants every matrix.
    for gadget_type in &mut jit.gadget_types {
        let base = gadget_type.base.as_mut().unwrap();
        let zeros = |cols: usize| BitMatrix {
            rows: base.outputs.len() as u64,
            cols: cols as u64,
            ..Default::default()
        };
        let corrections = (zeros(base.readouts.len()), zeros(base.measurements.len()));
        (base.logical_correction, base.physical_correction) = (Some(corrections.0), Some(corrections.1));
    }
    jit
}

/// [`jit_library`] with gadgets of different lengths, of which two can idle if `idles`.
pub(crate) fn live_library(idles: bool) -> GadgetLibrary {
    let mut library = GadgetLibrary::new(&jit_library(), 7).unwrap();
    library.describe("Idle4", &[2; 4], &[0]).unwrap();
    library.describe("Frame", &[], &[0]).unwrap();
    library.describe("Merge", &[0, 6, 0, 13], &[0, 2]).unwrap();
    library.describe("Seed", &[4, 0], &[0]).unwrap();
    library.describe("Pair", &[4, 4], &[0, 1]).unwrap();
    if idles {
        library.idle_with("Idle").unwrap();
        library.idle_with("Idle4").unwrap();
    }
    library
}

/// Samples the same program one operation after the other.
pub(crate) struct Reference {
    library: GadgetLibrary,
    sampler: PortSampler,
    buffers: Buffers,
    patches: HashMap<(u64, u64), Patch>,
}

impl Reference {
    pub(crate) fn new(idles: bool) -> Self {
        Self {
            library: live_library(idles),
            sampler: PortSampler::new(&jit_library(), 7).unwrap(),
            buffers: Buffers::default(),
            patches: HashMap::new(),
        }
    }

    pub(crate) fn sample(&mut self, placed: &Placed, readouts: &[Option<bool>]) -> Vec<u64> {
        let gtype = self.library.get(placed.gadget).unwrap().gtype;
        let inputs: Vec<_> = placed
            .inputs
            .iter()
            .map(|input| self.patches.remove(input).expect("a patch that somebody has made"))
            .collect();
        let mut outputs = vec![];
        let (position, buffers) = (placed.id - 1, &mut self.buffers);
        let sampled = self.sampler.sample(gtype, position, &inputs, readouts, &mut outputs, buffers);
        let words = sampled.unwrap().words.to_vec();
        self.patches
            .extend((0..).zip(outputs).map(|(port, patch)| ((placed.id, port), patch)));
        words
    }
}

/// An operation of a random program.
#[derive(Clone, Debug)]
pub(crate) struct Step {
    pub(crate) name: &'static str,
    pub(crate) qubits: Vec<Qubit>,
    pub(crate) home: usize,
    pub(crate) readouts: Vec<Option<bool>>,
    /// Cycles after the last operation on its qubits, or `None` for as soon as possible.
    pub(crate) pause: Option<Cycle>,
}

/// A program of `count` operations that fit the patches that are there.
pub(crate) fn random_program(rng: &mut rand_xoshiro::Xoshiro256StarStar, qubits: u32, count: usize) -> Vec<Step> {
    let mut held = vec![None; qubits as usize];
    let mut program = vec![];
    while program.len() < count {
        let Shape(name, _, reads, inputs, outputs) = &SHAPES[rng.random_range(0..SHAPES.len())];
        let mut left: Vec<u32> = (0..qubits).collect();
        let own = (0..inputs.len().max(outputs.len())).map(|_| Qubit(left.remove(rng.random_range(0..left.len()))));
        let own: Vec<Qubit> = own.collect();
        if inputs
            .iter()
            .zip(&own)
            .any(|(&ptype, qubit)| held[qubit.0 as usize] != Some(ptype))
        {
            continue;
        }
        for qubit in &own {
            held[qubit.0 as usize] = None;
        }
        let kept = if *name == "Merge" { [0, 2] } else { [0, 1] };
        for (&ptype, position) in outputs.iter().zip(kept) {
            held[own[position].0 as usize] = Some(ptype);
        }
        let stated = [None, Some(false), Some(true)][rng.random_range(0..3)];
        program.push(Step {
            name,
            home: rng.random_range(0..own.len()),
            qubits: own,
            readouts: if *reads && rng.random() { vec![stated] } else { vec![] },
            pause: [None, Some(0), Some(rng.random_range(0..8))][rng.random_range(0..3)],
        });
    }
    program
}
