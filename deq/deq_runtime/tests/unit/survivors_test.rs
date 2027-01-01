use super::*;
use crate::jit::jit_gadget_type;
use crate::jit::sampler::session::JitSamplerSession;
use crate::{bin, util};
use prost_types::value::Kind;
use prost_types::{ListValue, Struct, Value};

/// An error row flipping one finished check per entry, plus readouts and output observables.
struct Row {
    probability: f64,
    checks: &'static [u64],
    readouts: &'static [u64],
    residual: &'static [u64],
    inverted: &'static [f64],
    /// The next mutually exclusive row.
    exclusive: Option<usize>,
}

const NOTHING: Row = Row {
    probability: 0.0,
    checks: &[],
    readouts: &[],
    residual: &[],
    inverted: &[],
    exclusive: None,
};

fn list(numbers: &[f64]) -> Value {
    let number = |&number| Value {
        kind: Some(Kind::NumberValue(number)),
    };
    let values = numbers.iter().map(number).collect();
    Value {
        kind: Some(Kind::ListValue(ListValue { values })),
    }
}

fn object(fields: Vec<(&str, Value)>) -> Struct {
    let fields = fields.into_iter().map(|(key, value)| (key.to_string(), value)).collect();
    Struct { fields }
}

/// A gadget `Factory` with finished checks, one two-stabilizer output with two observables, and two readouts.
fn library(checks: usize, rows: &[Row], metadata: Option<Struct>) -> jit::JitLibrary {
    let error = |row: &Row| {
        let mut fields = vec![];
        if !row.inverted.is_empty() {
            fields.push(("inverted_rotations", list(row.inverted)));
        }
        if let Some(target) = row.exclusive {
            let kind = Some(Kind::NumberValue(target as f64));
            fields.push(("co", Value { kind }));
        }
        let (finished, unfinished): (Vec<u64>, Vec<u64>) = row.checks.iter().partition(|&&check| check < checks as u64);
        jit_gadget_type::Error {
            finished_checks: finished,
            unfinished_checks: unfinished.iter().map(|check| check - checks as u64).collect(),
            base: Some(bin::error_model_type::Error {
                probability: row.probability,
                readout_flips: row.readouts.to_vec(),
                residual: row.residual.to_vec(),
                metadata: (!fields.is_empty()).then(|| object(fields)),
                ..Default::default()
            }),
        }
    };
    let empty = |rows, cols| {
        Some(util::BitMatrix {
            rows,
            cols,
            ..Default::default()
        })
    };
    jit::JitLibrary {
        port_types: vec![jit::JitPortType {
            base: Some(bin::PortType {
                ptype: 1,
                observables: vec![Default::default(); 2],
                ..Default::default()
            }),
            stabilizers: vec![Default::default(); 2],
            ..Default::default()
        }],
        gadget_types: vec![jit::JitGadgetType {
            base: Some(bin::GadgetType {
                gtype: 1,
                name: "Factory".into(),
                outputs: vec![bin::gadget_type::Port {
                    ptype: 1,
                    ..Default::default()
                }],
                readouts: vec![Default::default(); 2],
                correction_propagation: empty(2, 1),
                readout_propagation: empty(2, 1),
                logical_correction: empty(2, 2),
                physical_correction: empty(2, 0),
                metadata,
                ..Default::default()
            }),
            finished_checks: vec![Default::default(); checks],
            unfinished_checks: vec![Default::default(); 2],
            errors: rows.iter().map(error).collect(),
        }],
        ..Default::default()
    }
}

const ATTEMPTS: u64 = 1_000_000;

/// Assert that each combination of logical flips survives with its expected probability, and no other occurs.
fn assert_rates(library: &jit::JitLibrary, expected: &[(&[u32], &[u32], f64)]) {
    let survivors = sample_survivors(library, "Factory", ATTEMPTS, 7, 1, false).unwrap();
    let expected: BTreeMap<Flips, f64> = expected
        .iter()
        .map(|&(readouts, residual, rate)| {
            let (readouts, residual) = (readouts.to_vec(), residual.to_vec());
            let unfinished = vec![];
            (
                Flips {
                    readouts,
                    residual,
                    unfinished,
                },
                rate,
            )
        })
        .collect();
    assert_eq!(
        survivors.keys().collect::<Vec<_>>(),
        expected.keys().collect::<Vec<_>>(),
        "{survivors:?}"
    );
    for (flips, rate) in expected {
        let mean = ATTEMPTS as f64 * rate;
        let deviation = (mean * (1.0 - rate)).sqrt();
        let count = survivors[&flips] as f64;
        assert!(
            (count - mean).abs() <= 5.0 * deviation,
            "{flips:?}: {count} instead of {mean}"
        );
    }
}

/// Two finished checks, one unfinished check, and logical flips, each flipped by one error.
const INDEPENDENT: [Row; 4] = [
    Row {
        probability: 0.1,
        checks: &[0],
        ..NOTHING
    },
    Row {
        probability: 0.2,
        checks: &[1],
        residual: &[0],
        ..NOTHING
    },
    Row {
        probability: 0.3,
        checks: &[3],
        ..NOTHING
    },
    Row {
        probability: 0.4,
        readouts: &[1],
        residual: &[0, 1],
        ..NOTHING
    },
];

#[test]
fn finished_checks_reject_and_unfinished_checks_only_on_demand() {
    let library = library(2, &INDEPENDENT, None);
    let logical = |unfinished: &[u32]| {
        [
            Flips {
                unfinished: unfinished.to_vec(),
                ..Default::default()
            },
            Flips {
                readouts: vec![1],
                residual: vec![0, 1],
                unfinished: unfinished.to_vec(),
            },
        ]
    };
    let survivors = sample_survivors(&library, "Factory", ATTEMPTS, 7, 1, false).unwrap();
    let total: u64 = survivors.values().sum();
    assert!((total as f64 / ATTEMPTS as f64 - 0.9 * 0.8).abs() < 0.003, "{survivors:?}");
    let with_flip: u64 = logical(&[1]).iter().map(|flips| survivors[flips]).sum();
    assert!((with_flip as f64 / total as f64 - 0.3).abs() < 0.004, "{survivors:?}");
    assert_eq!(survivors.len(), 4);

    let without_flip = sample_survivors(&library, "Factory", ATTEMPTS, 7, 1, true).unwrap();
    assert!(without_flip.keys().eq(&logical(&[])));
    let total: u64 = without_flip.values().sum();
    assert!(
        (total as f64 / ATTEMPTS as f64 - 0.9 * 0.8 * 0.7).abs() < 0.003,
        "{without_flip:?}"
    );
}

#[test]
fn a_session_accepts_the_same_attempts() {
    let mut library = library(2, &INDEPENDENT, None);
    // A session also needs the measurements: one for each check, then one for each readout.
    let gadget = &mut library.gadget_types[0];
    let base = gadget.base.as_mut().unwrap();
    base.measurements = vec![Default::default(); 6];
    base.physical_correction = Some(util::BitMatrix {
        rows: 2,
        cols: 6,
        ..Default::default()
    });
    let checks = gadget.finished_checks.iter_mut().chain(&mut gadget.unfinished_checks);
    for (index, check) in checks.enumerate() {
        check.measurements = vec![jit_gadget_type::PresentMeasurement {
            measurement_index: index as u64,
            ..Default::default()
        }];
    }
    for (index, readout) in base.readouts.iter_mut().enumerate() {
        readout.measurement_indices = vec![4 + index as u64];
    }

    let survivors = sample_survivors(&library, "Factory", ATTEMPTS, 7, 1, false).unwrap();
    let acceptance = survivors.values().sum::<u64>() as f64 / ATTEMPTS as f64;
    let mut session = JitSamplerSession::new(&library, 7).unwrap();
    let states = 20_000;
    let attempts: u64 = (0..states)
        .map(|_| session.apply("Factory", &[], Some(1000)).unwrap().attempts)
        .sum();
    let rate = f64::from(states) / attempts as f64;
    assert!((rate - acceptance).abs() < 0.015, "{rate} instead of {acceptance}");
}

#[test]
fn errors_that_cancel_on_the_checks_survive() {
    // The pair is invisible to every check; rows with equal flips combine like independent errors.
    let rows = [
        Row {
            probability: 0.2,
            checks: &[0, 1],
            readouts: &[0],
            ..NOTHING
        },
        Row {
            probability: 0.1,
            checks: &[1],
            ..NOTHING
        },
        Row {
            probability: 0.3,
            checks: &[0],
            ..NOTHING
        },
        Row {
            probability: 0.25,
            checks: &[1],
            ..NOTHING
        },
    ];
    let odd = 0.1 * 0.75 + 0.9 * 0.25;
    assert_rates(
        &library(2, &rows, None),
        &[(&[], &[], 0.8 * 0.7 * (1.0 - odd)), (&[0], &[], 0.2 * 0.3 * odd)],
    );
}

#[test]
fn exclusive_errors_never_occur_together() {
    let rows = [
        Row {
            probability: 0.3,
            readouts: &[0],
            exclusive: Some(1),
            ..NOTHING
        },
        Row {
            probability: 0.2,
            readouts: &[1],
            exclusive: Some(2),
            ..NOTHING
        },
        Row {
            probability: 0.1,
            checks: &[0],
            ..NOTHING
        },
    ];
    assert_rates(
        &library(1, &rows, None),
        &[(&[], &[], 0.4), (&[0], &[], 0.3), (&[1], &[], 0.2)],
    );
}

#[test]
fn certain_and_impossible_errors_are_exact() {
    let rows = [
        Row {
            probability: 1.0,
            readouts: &[0],
            ..NOTHING
        },
        Row {
            probability: 0.0,
            checks: &[0],
            ..NOTHING
        },
        Row {
            probability: 0.5,
            readouts: &[1],
            exclusive: Some(3),
            ..NOTHING
        },
        Row {
            probability: 0.5,
            ..NOTHING
        },
    ];
    assert_rates(&library(1, &rows, None), &[(&[0], &[], 0.5), (&[0, 1], &[], 0.5)]);
    assert_rates(&library(1, &[], None), &[(&[], &[], 1.0)]);
    let rejected = [Row {
        probability: 1.0,
        checks: &[0],
        ..NOTHING
    }];
    assert_rates(&library(1, &rejected, None), &[]);
}

#[test]
fn rare_errors_are_reached_across_many_attempts() {
    let rows = [
        Row {
            probability: 1e-3,
            readouts: &[0],
            ..NOTHING
        },
        Row {
            probability: 2e-3,
            checks: &[0],
            ..NOTHING
        },
    ];
    assert_rates(
        &library(1, &rows, None),
        &[(&[], &[], 0.999 * 0.998), (&[0], &[], 1e-3 * 0.998)],
    );
}

#[test]
fn every_word_count_gives_the_same_law() {
    let rows = [
        Row {
            probability: 0.1,
            checks: &[0],
            ..NOTHING
        },
        Row {
            probability: 0.2,
            checks: &[0],
            residual: &[1],
            ..NOTHING
        },
    ];
    let expected: &[(&[u32], &[u32], f64)] = &[(&[], &[], 0.72), (&[], &[1], 0.02)];
    for checks in [1, 60, 120, 180, 250, 500, 1000, 4000] {
        assert_rates(&library(checks, &rows, None), expected);
    }
    let error = sample_survivors(&library(5000, &rows, None), "Factory", 1, 0, 1, false).unwrap_err();
    assert!(error.to_string().contains("too many checks"));
}

/// Two rotations about one axis that flips check 0 and output observable 0.
fn proxy_metadata() -> Struct {
    let boolean = |value| Value {
        kind: Some(Kind::BoolValue(value)),
    };
    let axis = |parity| Value {
        kind: Some(Kind::StructValue(object(vec![
            ("finished", list(&[0.0])),
            ("unfinished", list(&[])),
            ("readouts", list(&[])),
            ("residual", list(&[0.0])),
            ("branches", list(&[0.0])),
            ("parity", boolean(parity)),
        ]))),
    };
    let values = vec![axis(false), axis(false)];
    let kind = Some(Kind::ListValue(ListValue { values }));
    object(vec![("proxy_rotations", Value { kind })])
}

#[test]
fn native_outcomes_of_inverted_rotations_decide_survival() {
    // One inverted rotation flips check 0 half of the time; both together always do, and only the
    // error on check 0 can undo that.
    let rows = [
        Row {
            probability: 0.2,
            inverted: &[0.0],
            ..NOTHING
        },
        Row {
            probability: 0.3,
            inverted: &[1.0],
            ..NOTHING
        },
        Row {
            probability: 0.1,
            checks: &[0],
            ..NOTHING
        },
    ];
    let (none, one, both) = (0.8 * 0.7, 0.2 * 0.7 + 0.8 * 0.3, 0.2 * 0.3);
    assert_rates(
        &library(2, &rows, Some(proxy_metadata())),
        &[(&[], &[], (none + one / 2.0) * 0.9), (&[], &[0], (one / 2.0 + both) * 0.1)],
    );
}

#[test]
fn results_depend_on_the_seed_but_not_on_the_threads() {
    let rows = [
        Row {
            probability: 0.1,
            checks: &[0],
            ..NOTHING
        },
        Row {
            probability: 0.2,
            readouts: &[0],
            ..NOTHING
        },
    ];
    let library = library(1, &rows, None);
    let sample = |attempts, seed, threads| sample_survivors(&library, "Factory", attempts, seed, threads, false).unwrap();
    let attempts = 2 * BLOCK + 5;
    assert_eq!(sample(attempts, 1, 1), sample(attempts, 1, 4));
    assert_ne!(sample(attempts, 1, 1), sample(attempts, 2, 1));
    assert!(sample(0, 1, 1).is_empty());
}

#[test]
fn an_interrupt_stops_between_batches() {
    let calls = std::cell::Cell::new(0);
    let is_interrupted = || calls.replace(calls.get() + 1) == 2;
    let library = library(1, &[], None);
    let error = sample_survivors_until(&library, "Factory", u64::MAX, 1, 1, false, is_interrupted).unwrap_err();
    assert_eq!((error.to_string().as_str(), calls.get()), ("interrupted", 3));
}

#[test]
fn every_attempt_of_several_blocks_is_counted_once() {
    let attempts = 2 * BLOCK + 5;
    let expected: Survivors = [(Flips::default(), attempts)].into_iter().collect();
    for rows in [&[][..], &[NOTHING]] {
        assert_eq!(
            sample_survivors(&library(1, rows, None), "Factory", attempts, 1, 2, false).unwrap(),
            expected
        );
    }
}

#[test]
fn flips_of_the_same_check_cancel() {
    let twice = Row {
        probability: 1.0,
        checks: &[0, 0],
        readouts: &[1],
        ..NOTHING
    };
    assert_rates(&library(1, &[twice], None), &[(&[1], &[], 1.0)]);
    assert!(intersects(&[1, 1], &[1, 1]) && intersects(&[0, 2], &[0, 3]) && !intersects(&[1, 2], &[2, 1]));
}

#[test]
fn positions_on_the_line_belong_to_attempts_and_segments() {
    let length = |probability: f64| -(1.0 - probability).ln();
    let faults = vec![vec![([1_u64], 0.25)], vec![([2], 0.125), ([4], 0.5)]];
    let line = Line::new(faults, &[7]);
    let (first, second) = (length(0.25), length(0.125));
    let total = first + length(0.625);
    let flips = |position| line.find(position).map(|segment| segment.flips[0]);
    for (position, expected) in [
        (0.0, Some(1)),
        (first * 0.999, Some(1)),
        (first * 1.001, Some(2)),
        (first + second * 0.999, Some(2)),
        (first + second * 1.001, Some(4)),
        (line.length * 0.999, Some(4)),
        (line.length, None),
        (f64::INFINITY, None),
    ] {
        assert_eq!(flips(position), expected, "{position}");
    }
    assert!((line.length - total).abs() < 1e-12);
    assert_eq!(line.skip(line.length * 0.5), (0, line.length * 0.5));
    let (attempts, position) = line.skip(line.length * 3.25);
    assert_eq!(attempts, 3);
    assert!((position - line.length * 0.25).abs() < 1e-12);
}

#[test]
fn a_full_cache_forgets_its_entries() {
    let mut known = HashMap::new();
    let mut computed = 0;
    let keys = [1, 2, 1, 2, 3, 1];
    for key in keys {
        let value = *cached(&mut known, 3, key, || {
            computed += 1;
            10 * key
        });
        assert_eq!(value, 10 * key);
    }
    // 3 is the third entry, and full counts before the next lookup.
    assert_eq!((computed, known.len()), (4, 1));
}

/// Certain errors leave only the coins of the native outcomes, which are the same on every platform.
#[test]
fn survivors_of_a_seed_are_reproducible() {
    let inverted = Row {
        probability: 1.0,
        inverted: &[0.0, 1.0, 2.0],
        ..NOTHING
    };
    let rotation = |check: f64, residual: &[f64], branch: f64| Value {
        kind: Some(Kind::StructValue(object(vec![
            ("finished", list(&[check])),
            ("unfinished", list(&[])),
            ("readouts", list(&[])),
            ("residual", list(residual)),
            ("branches", list(&[branch])),
            (
                "parity",
                Value {
                    kind: Some(Kind::BoolValue(false)),
                },
            ),
        ]))),
    };
    let values = vec![
        rotation(0.0, &[0.0], 0.0),
        rotation(0.0, &[1.0], 1.0),
        rotation(1.0, &[], 2.0),
    ];
    let rotations = Value {
        kind: Some(Kind::ListValue(ListValue { values })),
    };
    let library = library(2, &[inverted], Some(object(vec![("proxy_rotations", rotations)])));
    let survivors = sample_survivors(&library, "Factory", 1000, 1, 1, false).unwrap();
    let counts: Vec<_> = survivors
        .iter()
        .map(|(flips, &count)| (flips.residual.clone(), count))
        .collect();
    assert_eq!(counts, [(vec![], 126), (vec![0, 1], 142)]);
}

#[test]
fn unsuitable_gadgets_are_rejected() {
    let error = |library: &jit::JitLibrary, name| sample_survivors(library, name, 1, 0, 1, false).unwrap_err().to_string();
    let mut library = library(1, &[], None);
    assert!(error(&library, "Missing").contains("no gadget named Missing"));
    let base = library.gadget_types[0].base.as_mut().unwrap();
    base.inputs = base.outputs.clone();
    base.correction_propagation.as_mut().unwrap().cols = 3;
    base.readout_propagation.as_mut().unwrap().cols = 3;
    assert!(error(&library, "Factory").contains("has input ports"));
}

#[cfg(feature = "python_binding")]
#[test]
fn the_python_function_returns_a_row_for_each_combination_of_flips() {
    use prost::Message;
    let flips_all = Row {
        probability: 0.3,
        checks: &[2],
        readouts: &[1],
        residual: &[0],
        ..NOTHING
    };
    let library = library(1, &[flips_all], None);
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("library.deq.jit");
    std::fs::write(&path, library.encode_to_vec()).unwrap();
    let sample = |path, seed| pyo3::Python::attach(|py| py_sample_survivors(py, path, "Factory", 1000, seed, 1, false));
    let expected = sample_survivors(&library, "Factory", 1000, 8, 1, false).unwrap();
    let count = |flips: &Flips| expected[flips];
    let flipped = Flips {
        readouts: vec![1],
        residual: vec![0],
        unfinished: vec![1],
    };
    assert_eq!(
        sample(path, Some(8)).unwrap(),
        [
            (vec![], vec![], vec![], count(&Flips::default())),
            (vec![1], vec![0], vec![1], count(&flipped)),
        ]
    );
    assert!(sample(folder.path().join("missing"), None).is_err());
}
