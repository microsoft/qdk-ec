//! Benchmark the JIT sampler on rounds of a rotated surface code with depolarizing noise, and with the feature `live` also live
//! machines.

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use deq_runtime::bin::gadget_type::{Measurement, Port, Readout};
use deq_runtime::bin::{self, error_model_type, port_type};
use deq_runtime::jit::jit_gadget_type::{Check, Error, PresentMeasurement};
use deq_runtime::jit::sampler::session::JitSamplerSession;
use deq_runtime::jit::sampler::{EXCLUSIVE_LINK_KEY, JitSampleOptions, sample_jit_file};
use deq_runtime::jit::{JitGadgetType, JitInstruction, JitLibrary, JitPortType, jit_port_type};
use deq_runtime::util::BitMatrix;
use prost::Message;
use prost_types::{ListValue, Struct, Value, value::Kind};
use std::hint::black_box;

const PROBABILITY: f64 = 0.001;
const PTYPE: u64 = 1;
/// Observables of a patch before those of its stabilizers: X and Z of its logical qubit.
const LOGICAL: usize = 2;

/// What the check of an outcome compares it with.
#[derive(Clone, Copy)]
enum Reference {
    /// The outcome of the previous round. An error flips few checks.
    PreviousRound,
    /// The stabilizer at the input. An error flips a check in every later round.
    Input,
}

#[derive(Clone, Copy, PartialEq)]
enum Depolarizing {
    /// As independent errors.
    Independent,
    /// As mutually exclusive alternatives of one fault.
    Exclusive,
}

struct Stabilizer {
    is_x: bool,
    data: Vec<usize>,
}

/// A rotated surface code whose qubit `(row, column)` has the number `row * distance + column`.
struct SurfaceCode {
    distance: usize,
    stabilizers: Vec<Stabilizer>,
    /// How the 15 errors of two-qubit depolarizing noise are written.
    depolarizing: Depolarizing,
}

impl SurfaceCode {
    fn new(distance: usize, depolarizing: Depolarizing) -> Self {
        let inner = 1..distance;
        let stabilizers = (0..=distance)
            .flat_map(|row| (0..=distance).map(move |column| (row, column)))
            .filter_map(|(row, column)| {
                let is_x = (row + column) % 2 == 0;
                let exists = match (inner.contains(&row), inner.contains(&column)) {
                    (true, true) => true,
                    (false, true) => is_x,
                    (true, false) => !is_x,
                    (false, false) => false,
                };
                let near = |index: usize| index.saturating_sub(1)..(index + 1).min(distance);
                exists.then(|| Stabilizer {
                    is_x,
                    data: near(row)
                        .flat_map(|row| near(column).map(move |column| row * distance + column))
                        .collect(),
                })
            })
            .collect();
        Self {
            distance,
            stabilizers,
            depolarizing,
        }
    }

    /// The stabilizers and logical observables that an error on a data qubit flips.
    fn flipped_by(&self, qubit: usize, has_x: bool, has_z: bool) -> (Vec<usize>, Vec<usize>) {
        let stabilizers = (0..self.stabilizers.len())
            .filter(|&index| {
                let stabilizer = &self.stabilizers[index];
                stabilizer.data.contains(&qubit) && if stabilizer.is_x { has_z } else { has_x }
            })
            .collect();
        let crosses_x = has_z && qubit.is_multiple_of(self.distance);
        let crosses_z = has_x && qubit < self.distance;
        let logical = [crosses_x, crosses_z].into_iter().enumerate();
        (
            stabilizers,
            logical.filter(|&(_, flips)| flips).map(|(index, _)| index).collect(),
        )
    }

    /// `rounds` rounds of syndrome extraction. Without an input, they also prepare the patch, and read out the parity
    /// of its new X stabilizers, which depends on as many outcomes as the readout of a lattice-surgery merge.
    fn syndrome_rounds(
        &self,
        gtype: u64,
        name: &str,
        rounds: usize,
        has_input: bool,
        reference: Reference,
    ) -> JitGadgetType {
        let width = self.stabilizers.len();
        let is_new = |index: usize| !has_input && self.stabilizers[index].is_x;
        let new_stabilizers = Readout {
            measurement_indices: (0..width).filter(|&index| is_new(index)).map(|index| index as u64).collect(),
            ..Default::default()
        };
        let mut gadget = JitGadgetType {
            base: Some(bin::GadgetType {
                gtype,
                name: name.into(),
                measurements: vec![Measurement::default(); rounds * width],
                inputs: if has_input { vec![patch()] } else { vec![] },
                outputs: vec![patch()],
                readouts: if has_input { vec![] } else { vec![new_stabilizers] },
                correction_propagation: has_input.then(|| {
                    let columns = LOGICAL + width + 1;
                    matrix(LOGICAL + width, columns, (0..LOGICAL).map(|index| (index, index)))
                }),
                physical_correction: Some(matrix(
                    LOGICAL + width,
                    rounds * width,
                    (0..width).map(|index| (LOGICAL + index, (rounds - 1) * width + index)),
                )),
                ..Default::default()
            }),
            unfinished_checks: (0..width).map(|index| check([local((rounds - 1) * width + index)])).collect(),
            ..Default::default()
        };
        let mut check_numbers = vec![None; rounds * width];
        for (outcome, number) in check_numbers.iter_mut().enumerate() {
            let (round, index) = (outcome / width, outcome % width);
            let other = match reference {
                Reference::PreviousRound if round > 0 => Some(local(outcome - width)),
                _ => has_input.then(|| incoming(index)),
            };
            if other.is_some() || !is_new(index) {
                *number = Some(gadget.finished_checks.len() as u64);
                gadget
                    .finished_checks
                    .push(check(std::iter::once(local(outcome)).chain(other)));
            }
        }
        // An error that changes stabilizer `index` from `round` on, or only the outcome of this round.
        let add_flips = |error: &mut Error, index: usize, round: usize, is_lasting: bool| {
            let flipped = match (reference, is_lasting) {
                (Reference::PreviousRound, true) => round..round + 1,
                (Reference::PreviousRound, false) => round..round + 2,
                (Reference::Input, true) => round..rounds,
                (Reference::Input, false) => round..round + 1,
            };
            let checks = flipped.filter(|&round| round < rounds);
            for check in checks.filter_map(|round| check_numbers[round * width + index]) {
                toggle(&mut error.finished_checks, check);
            }
            if round == if is_lasting { rounds } else { rounds - 1 } {
                toggle(&mut error.unfinished_checks, index as u64);
                toggle(&mut error.base.as_mut().unwrap().residual, (LOGICAL + index) as u64);
            }
            if round == 0 && !is_lasting && is_new(index) {
                toggle(&mut error.base.as_mut().unwrap().readout_flips, 0);
            }
        };
        for round in 0..rounds {
            for (index, stabilizer) in self.stabilizers.iter().enumerate() {
                let mut error = new_error(PROBABILITY);
                add_flips(&mut error, index, round, false);
                gadget.errors.push(error);
                for &qubit in &stabilizer.data {
                    for pauli in 1..16 {
                        let mut error = new_error(PROBABILITY / 15.0);
                        let (flipped, logical) = self.flipped_by(qubit, pauli & 1 != 0, pauli & 2 != 0);
                        for index in flipped {
                            add_flips(&mut error, index, round + 1, true);
                        }
                        if pauli & 4 != 0 {
                            add_flips(&mut error, index, round, false);
                        }
                        let base = error.base.as_mut().unwrap();
                        base.residual.extend(logical.iter().map(|&observable| observable as u64));
                        if self.depolarizing == Depolarizing::Exclusive && pauli < 15 {
                            base.metadata = Some(exclusive_with(gadget.errors.len() + 1));
                        }
                        gadget.errors.push(error);
                    }
                }
            }
        }
        gadget
    }

    /// Measure every data qubit in the Z basis, and read out the logical qubit.
    fn measurement(&self, gtype: u64, name: &str) -> JitGadgetType {
        let qubits = self.distance * self.distance;
        let z_checks = || self.stabilizers.iter().enumerate().filter(|(_, stabilizer)| !stabilizer.is_x);
        JitGadgetType {
            base: Some(bin::GadgetType {
                gtype,
                name: name.into(),
                measurements: vec![Measurement::default(); qubits],
                inputs: vec![patch()],
                readouts: vec![Readout {
                    measurement_indices: (0..self.distance as u64).collect(),
                    ..Default::default()
                }],
                readout_propagation: Some(matrix(1, LOGICAL + self.stabilizers.len() + 1, [(0, 1)])),
                ..Default::default()
            }),
            finished_checks: z_checks()
                .map(|(index, stabilizer)| {
                    let outcomes = stabilizer.data.iter().map(|&qubit| local(qubit));
                    check(outcomes.chain([incoming(index)]))
                })
                .collect(),
            errors: (0..qubits)
                .map(|qubit| {
                    let mut error = new_error(PROBABILITY);
                    let flipped = z_checks()
                        .enumerate()
                        .filter(|(_, (_, stabilizer))| stabilizer.data.contains(&qubit));
                    error.finished_checks = flipped.map(|(number, _)| number as u64).collect();
                    error.base.as_mut().unwrap().readout_flips = if qubit < self.distance { vec![0] } else { vec![] };
                    error
                })
                .collect(),
            ..Default::default()
        }
    }

    fn library(&self, prepare_rounds: usize, rounds: usize, reference: Reference) -> JitLibrary {
        let logical = ["X0".into(), "Z0".into()].into_iter();
        let stabilizers = (0..self.stabilizers.len()).map(|index| format!("S{index}:"));
        JitLibrary {
            port_types: vec![JitPortType {
                base: Some(bin::PortType {
                    ptype: PTYPE,
                    observables: logical
                        .chain(stabilizers)
                        .map(|tag| port_type::Observable {
                            tag,
                            ..Default::default()
                        })
                        .collect(),
                    ..Default::default()
                }),
                stabilizers: vec![jit_port_type::Stabilizer::default(); self.stabilizers.len()],
                ..Default::default()
            }],
            gadget_types: vec![
                self.syndrome_rounds(PREPARE, "Prepare", prepare_rounds, false, reference),
                self.syndrome_rounds(IDLE, "Idle", rounds, true, reference),
                self.measurement(MEASURE, "Measure"),
            ],
            ..Default::default()
        }
    }
}

const PREPARE: u64 = 1;
const IDLE: u64 = 2;
const MEASURE: u64 = 3;

fn patch() -> Port {
    Port {
        ptype: PTYPE,
        ..Default::default()
    }
}

fn local(measurement: usize) -> PresentMeasurement {
    PresentMeasurement {
        input_port: None,
        measurement_index: measurement as u64,
    }
}

fn incoming(stabilizer: usize) -> PresentMeasurement {
    PresentMeasurement {
        input_port: Some(0),
        measurement_index: stabilizer as u64,
    }
}

fn check(measurements: impl IntoIterator<Item = PresentMeasurement>) -> Check {
    Check {
        measurements: measurements.into_iter().collect(),
        ..Default::default()
    }
}

fn matrix(rows: usize, columns: usize, entries: impl IntoIterator<Item = (usize, usize)>) -> BitMatrix {
    let (i, j) = entries.into_iter().map(|(row, column)| (row as u64, column as u64)).unzip();
    BitMatrix {
        rows: rows as u64,
        cols: columns as u64,
        i,
        j,
    }
}

fn new_error(probability: f64) -> Error {
    Error {
        base: Some(error_model_type::Error {
            probability,
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn exclusive_with(next: usize) -> Struct {
    let value = Value {
        kind: Some(Kind::NumberValue(next as f64)),
    };
    Struct {
        fields: [(EXCLUSIVE_LINK_KEY.into(), value)].into_iter().collect(),
    }
}

fn toggle(indices: &mut Vec<u64>, index: u64) {
    if let Some(position) = indices.iter().position(|&other| other == index) {
        indices.remove(position);
    } else {
        indices.push(index);
    }
}

/// Prepare a patch, apply `gadgets` idle gadgets one after the other, and measure it.
fn sample_memory(session: &mut JitSamplerSession, gadgets: usize) -> u64 {
    session.restart(1);
    let mut patch = session.apply("Prepare", &[], None).unwrap().gid;
    for _ in 0..gadgets {
        patch = session.apply("Idle", &[(patch, 0)], None).unwrap().gid;
    }
    session.apply("Measure", &[(patch, 0)], None).unwrap().readouts[0]
}

fn bench_live(criterion: &mut Criterion) {
    const GADGETS: usize = 200;
    let mut group = criterion.benchmark_group("jit_sampler/live");
    group.throughput(Throughput::Elements(GADGETS as u64));
    let (independent, exclusive) = (Depolarizing::Independent, Depolarizing::Exclusive);
    let (previous, input) = (Reference::PreviousRound, Reference::Input);
    for (name, distance, rounds, depolarizing, reference) in [
        ("independent_errors", 7, 1, independent, previous),
        ("independent_errors", 15, 1, independent, previous),
        ("independent_errors", 15, 8, independent, previous),
        ("independent_errors", 15, 15, independent, previous),
        // More measurements than lattice surgery with three patches of distance 15.
        ("independent_errors", 25, 41, independent, previous),
        ("exclusive_errors", 15, 15, exclusive, previous),
        ("checks_with_input", 15, 15, independent, input),
    ] {
        let library = SurfaceCode::new(distance, depolarizing).library(1, rounds, reference);
        let mut session = JitSamplerSession::new(&library, 1).unwrap();
        group.bench_function(BenchmarkId::new(name, format!("d{distance}_rounds{rounds}")), |bencher| {
            bencher.iter(|| sample_memory(&mut session, black_box(GADGETS)));
        });
    }
    let library = SurfaceCode::new(15, independent).library(15, 1, previous);
    let mut session = JitSamplerSession::new(&library, 1).unwrap();
    group.bench_function("long_readout/d15_rounds15", |bencher| {
        bencher.iter(|| {
            session.restart(1);
            for _ in 0..black_box(GADGETS) {
                black_box(session.apply("Prepare", &[], None).unwrap().words[0]);
            }
        });
    });
    let mut session = JitSamplerSession::new(&rotations_library(), 1).unwrap();
    group.bench_function("inverted_rotations", |bencher| {
        bencher.iter(|| {
            session.restart(1);
            for _ in 0..black_box(GADGETS) {
                black_box(session.apply("Rotate", &[], None).unwrap().words[0]);
            }
        });
    });
    group.finish();
}

/// A gadget in which two errors per run invert several `@CLIFFORD_PROXY` rotations, whose axes share checks.
fn rotations_library() -> JitLibrary {
    const ROTATIONS: usize = 40;
    const ERRORS: usize = 2000;
    let number = |number: usize| Value {
        kind: Some(Kind::NumberValue(number as f64)),
    };
    let list = |values: Vec<Value>| Value {
        kind: Some(Kind::ListValue(ListValue { values })),
    };
    let object = |fields: Vec<(&str, Value)>| Struct {
        fields: fields.into_iter().map(|(key, value)| (key.into(), value)).collect(),
    };
    let rotation = |index: usize| {
        let parity = Value {
            kind: Some(Kind::BoolValue(index.is_multiple_of(3))),
        };
        let fields = object(vec![
            ("finished", list(vec![number(index), number(index + 1)])),
            ("unfinished", list(vec![])),
            ("readouts", list(vec![])),
            ("residual", list(vec![])),
            ("branches", list(vec![number(index / 2), number(ROTATIONS / 2 + index)])),
            ("parity", parity),
        ]);
        Value {
            kind: Some(Kind::StructValue(fields)),
        }
    };
    let errors = (0..ERRORS).map(|index| {
        let mut error = new_error(2.0 / ERRORS as f64);
        let first = index % (ROTATIONS - 8);
        error.finished_checks = vec![first as u64];
        let inverted = (first..first + 8).step_by(1 + index % 2).map(number).collect();
        error.base.as_mut().unwrap().metadata = Some(object(vec![("inverted_rotations", list(inverted))]));
        error
    });
    JitLibrary {
        gadget_types: vec![JitGadgetType {
            base: Some(bin::GadgetType {
                gtype: 1,
                name: "Rotate".into(),
                measurements: vec![Measurement::default(); ROTATIONS + 1],
                metadata: Some(object(vec![(
                    "proxy_rotations",
                    list((0..ROTATIONS).map(rotation).collect()),
                )])),
                ..Default::default()
            }),
            finished_checks: (0..=ROTATIONS).map(|index| check([local(index)])).collect(),
            errors: errors.collect(),
            ..Default::default()
        }],
        ..Default::default()
    }
}

fn bench_program(criterion: &mut Criterion) {
    const PATCHES: u64 = 20;
    const LAYERS: u64 = 500;
    let mut library = SurfaceCode::new(7, Depolarizing::Independent).library(1, 1, Reference::PreviousRound);
    library.program = (0..PATCHES * LAYERS)
        .map(|position| {
            let (gid, previous) = (position + 1, (position + 1).checked_sub(PATCHES));
            let connectors = previous.filter(|&gid| gid > 0);
            JitInstruction {
                gadget: Some(bin::Gadget {
                    gtype: match position / PATCHES {
                        0 => PREPARE,
                        layer if layer + 1 < LAYERS => IDLE,
                        _ => MEASURE,
                    },
                    gid,
                    connectors: connectors
                        .map(|gid| bin::gadget::Connector { gid, port: 0 })
                        .into_iter()
                        .collect(),
                    ..Default::default()
                }),
                ..Default::default()
            }
        })
        .collect();
    let folder = tempfile::tempdir().unwrap();
    let (program, samples) = (folder.path().join("memory.deq.jit"), folder.path().join("memory.b8"));
    std::fs::write(&program, library.encode_to_vec()).unwrap();
    let mut group = criterion.benchmark_group("jit_sampler/program");
    group.throughput(Throughput::Elements(PATCHES * LAYERS)).sample_size(20);
    for threads in [1, 4] {
        let options = JitSampleOptions {
            seed: 1,
            shots: 1,
            fixed_gauge: false,
            threads,
            loss_output: None,
        };
        group.bench_function(BenchmarkId::new("one_round_d7/threads", threads), |bencher| {
            bencher.iter(|| sample_jit_file(&program, &samples, black_box(&options)).unwrap());
        });
    }
    group.finish();
}

fn bench_compile(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("jit_sampler/compile");
    group.sample_size(10);
    for (name, distance, rounds, reference) in [
        ("checks_between_rounds", 7, 7, Reference::PreviousRound),
        ("checks_between_rounds", 15, 15, Reference::PreviousRound),
        ("checks_with_input", 7, 7, Reference::Input),
        ("checks_with_input", 15, 15, Reference::Input),
    ] {
        let library = SurfaceCode::new(distance, Depolarizing::Independent).library(1, rounds, reference);
        group.bench_function(BenchmarkId::new(name, format!("d{distance}_rounds{rounds}")), |bencher| {
            bencher.iter(|| JitSamplerSession::new(&library, 1).unwrap());
        });
    }
    group.finish();
}

/// The same patch as in [`bench_live`] on a live machine without a clock: what the machine adds to the sampler.
#[cfg(feature = "live")]
fn bench_machine(criterion: &mut Criterion) {
    use deq_runtime::live::{GadgetLibrary, Layout, Machine, MachineOptions, Operation, Partition, Qubit};
    use deq_runtime::misc::clock::Clock;
    use std::sync::Arc;

    const GADGETS: usize = 200;
    const PATCH: [Qubit; 1] = [Qubit(0)];
    let library = SurfaceCode::new(15, Depolarizing::Independent).library(1, 1, Reference::PreviousRound);
    let library = Arc::new(GadgetLibrary::new(&library, 1).unwrap());
    let mut group = criterion.benchmark_group("live");
    group.throughput(Throughput::Elements(GADGETS as u64));
    let [prepare, idle] = ["Prepare", "Idle"].map(|name| Operation::new(library.gadget(name).unwrap(), &PATCH));

    let layout = Layout::new(vec![PATCH.to_vec()]);
    let partitions = Partition::divide(&layout, &Clock::unpaced(), |_| (Arc::clone(&library), ()));
    let mut partition = partitions.unwrap().remove(0);
    partition.apply(&prepare).unwrap();
    group.bench_function("partition/d15_rounds1", |bencher| {
        bencher.iter(|| {
            for _ in 0..black_box(GADGETS) {
                partition.apply(&idle).unwrap();
                while partition.is_busy() {
                    partition.turn().unwrap();
                    partition.receive(|delivery| _ = black_box(delivery.words[0]));
                }
            }
        });
    });

    // Each gadget waits for the outcomes of the one before it, so a thread has to wake up twice.
    let machine = Machine::start(library.clone(), Clock::unpaced(), &MachineOptions::new(1)).unwrap();
    drop(machine.submit(&prepare).unwrap());
    group.bench_function("machine_one_by_one/d15_rounds1", |bencher| {
        bencher.iter(|| {
            for _ in 0..black_box(GADGETS) {
                black_box(machine.submit(&idle).unwrap().wait().unwrap());
            }
        });
    });
    group.finish();
}

#[cfg(not(feature = "live"))]
fn bench_machine(_: &mut Criterion) {}

criterion_group!(benches, bench_live, bench_program, bench_compile, bench_machine);
criterion_main!(benches);
