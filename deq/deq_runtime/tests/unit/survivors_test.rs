use super::*;
use crate::jit::jit_gadget_type;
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
    let survivors = sample_survivors(library, "Factory", ATTEMPTS, 7, 1).unwrap();
    let expected: BTreeMap<LogicalFlips, f64> = expected
        .iter()
        .map(|&(readouts, residual, rate)| {
            let (readouts, residual) = (readouts.to_vec(), residual.to_vec());
            (LogicalFlips { readouts, residual }, rate)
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

#[test]
fn checks_of_the_gadget_and_of_its_output_reject() {
    let rows = [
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
            checks: &[2],
            ..NOTHING
        },
        Row {
            probability: 0.4,
            readouts: &[1],
            residual: &[0, 1],
            ..NOTHING
        },
    ];
    let accepted = 0.9 * 0.8 * 0.7;
    assert_rates(
        &library(2, &rows, None),
        &[(&[], &[], accepted * 0.6), (&[1], &[0, 1], accepted * 0.4)],
    );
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
    let error = sample_survivors(&library(5000, &rows, None), "Factory", 1, 0, 1).unwrap_err();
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
    let sample = |attempts, seed, threads| sample_survivors(&library, "Factory", attempts, seed, threads).unwrap();
    let attempts = 2 * BLOCK + 5;
    assert_eq!(sample(attempts, 1, 1), sample(attempts, 1, 4));
    assert_ne!(sample(attempts, 1, 1), sample(attempts, 2, 1));
    assert!(sample(0, 1, 1).is_empty());
}

#[test]
fn unsuitable_gadgets_are_rejected() {
    let error = |library: &jit::JitLibrary, name| sample_survivors(library, name, 1, 0, 1).unwrap_err().to_string();
    let mut library = library(1, &[], None);
    assert!(error(&library, "Missing").contains("no gadget named Missing"));
    let base = library.gadget_types[0].base.as_mut().unwrap();
    base.inputs = base.outputs.clone();
    base.correction_propagation.as_mut().unwrap().cols = 3;
    base.readout_propagation.as_mut().unwrap().cols = 3;
    assert!(error(&library, "Factory").contains("has input ports"));
}
