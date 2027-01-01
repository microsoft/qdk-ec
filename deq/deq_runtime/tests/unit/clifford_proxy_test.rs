use super::*;
use crate::bin;
use crate::jit::jit_gadget_type;
use prost_types::{ListValue, Value};
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

fn value(kind: Kind) -> Value {
    Value { kind: Some(kind) }
}

fn list(numbers: &[f64]) -> Value {
    let values = numbers.iter().map(|&number| value(Kind::NumberValue(number))).collect();
    value(Kind::ListValue(ListValue { values }))
}

fn object(fields: Vec<(&str, Value)>) -> Struct {
    Struct {
        fields: fields.into_iter().map(|(key, value)| (key.to_string(), value)).collect(),
    }
}

/// A rotation whose axis flips finished checks and residual columns.
fn axis(finished: &[f64], residual: &[f64], branches: &[f64], parity: bool) -> Struct {
    object(vec![
        ("finished", list(finished)),
        ("unfinished", list(&[])),
        ("readouts", list(&[])),
        ("residual", list(residual)),
        ("branches", list(branches)),
        ("parity", value(Kind::BoolValue(parity))),
    ])
}

fn magic_output(branches: &[f64], parity: bool, odd_turn_frame: &[f64]) -> Struct {
    let mut output = axis(&[], &[0.0], branches, parity);
    output.fields.insert("odd_turn_frame".into(), list(odd_turn_frame));
    output
}

fn metadata(axes: Vec<Struct>, output: Option<Struct>) -> Struct {
    let axes = axes.into_iter().map(|axis| value(Kind::StructValue(axis))).collect();
    let mut metadata = object(vec![(
        PROXY_ROTATIONS_KEY,
        value(Kind::ListValue(ListValue { values: axes })),
    )]);
    metadata
        .fields
        .extend(output.map(|output| (PROXY_OUTPUT_KEY.into(), value(Kind::StructValue(output)))));
    metadata
}

/// A gadget type with one error per entry of `inverted_by_error`, inverting those rotations.
fn gadget_type(metadata: Option<Struct>, inverted_by_error: &[&[f64]]) -> jit::JitGadgetType {
    jit::JitGadgetType {
        base: Some(bin::GadgetType {
            metadata,
            ..Default::default()
        }),
        errors: inverted_by_error
            .iter()
            .map(|rotations| jit_gadget_type::Error {
                base: Some(bin::error_model_type::Error {
                    metadata: (!rotations.is_empty()).then(|| object(vec![(INVERTED_ROTATIONS_KEY, list(rotations))])),
                    ..Default::default()
                }),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    }
}

fn parse(axes: Vec<Struct>, output: Option<Struct>, inverted_by_error: &[&[f64]]) -> CliffordProxy {
    CliffordProxy::parse(&gadget_type(Some(metadata(axes, output)), inverted_by_error), |_| true)
        .unwrap()
        .unwrap()
}

/// How often each combination of `(kind, index)` parities is flipped in 4096 draws.
fn outcomes(clifford_proxy: &CliffordProxy, fired: &[u32]) -> BTreeMap<Vec<(usize, u32)>, usize> {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(5);
    let mut counts = BTreeMap::new();
    for _ in 0..4096 {
        let mut flips = BTreeMap::<_, usize>::new();
        for effect in clifford_proxy.sample(fired, || rng.next_u64()) {
            for parity in flipped_parities(effect) {
                *flips.entry(parity).or_default() += 1;
            }
        }
        let odd = flips
            .into_iter()
            .filter(|(_, count)| count % 2 == 1)
            .map(|(parity, _)| parity);
        *counts.entry(odd.collect()).or_default() += 1;
    }
    counts
}

/// Assert that every combination in `expected` is equally likely and no other occurs.
fn assert_uniform(clifford_proxy: &CliffordProxy, fired: &[u32], expected: &[&[(usize, u32)]]) {
    let counts = outcomes(clifford_proxy, fired);
    let mut expected: Vec<Vec<(usize, u32)>> = expected.iter().map(|flips| flips.to_vec()).collect();
    expected.sort();
    assert_eq!(counts.keys().cloned().collect::<Vec<_>>(), expected);
    let mean = 4096 / expected.len();
    assert!(counts.values().all(|&count| count.abs_diff(mean) < 200), "{counts:?}");
}

const FINISHED: usize = 0;
const NONE: &[(usize, u32)] = &[];
const CHECK_0: &[(usize, u32)] = &[(FINISHED, 0)];
const CHECK_1: &[(usize, u32)] = &[(FINISHED, 1)];
const LOGICAL_Z: &[(usize, u32)] = &[(RESIDUAL, 0)];
const LOGICAL_X: &[(usize, u32)] = &[(RESIDUAL, 1)];
const LOGICAL_Y: &[(usize, u32)] = &[(RESIDUAL, 0), (RESIDUAL, 1)];

#[test]
fn one_inverted_rotation_flips_its_checks_half_of_the_time() {
    let clifford_proxy = parse(vec![axis(&[0.0, 1.0], &[], &[0.0], false)], None, &[&[0.0], &[]]);
    assert_uniform(&clifford_proxy, &[0], &[NONE, &[(FINISHED, 0), (FINISHED, 1)]]);
    assert_uniform(&clifford_proxy, &[1, 0], &[NONE, &[(FINISHED, 0), (FINISHED, 1)]]);
}

#[test]
fn errors_without_inverted_rotations_draw_nothing() {
    let clifford_proxy = parse(vec![axis(&[0.0], &[], &[0.0], false)], None, &[&[0.0], &[0.0], &[]]);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(5);
    let untouched = rng.clone();
    for fired in [&[][..], &[2], &[0, 1]] {
        assert!(clifford_proxy.sample(fired, || rng.next_u64()).is_empty());
    }
    assert_eq!(rng, untouched);
}

#[test]
fn rotations_about_the_same_axis_interfere() {
    let axes = |parities: &[bool]| parities.iter().map(|&parity| axis(&[0.0], &[], &[0.0], parity)).collect();
    let both: &[&[f64]] = &[&[0.0], &[1.0], &[0.0, 1.0, 2.0, 3.0]];
    let same = parse(axes(&[false; 4]), None, both);
    assert_uniform(&same, &[0, 1], &[CHECK_0]);
    assert_uniform(&same, &[2], &[NONE]);
    assert_uniform(&same, &[0, 1, 2], &[CHECK_0]);
    let inverse = parse(axes(&[false, true, false, false]), None, both);
    assert_uniform(&inverse, &[0, 1], &[NONE]);
    assert_uniform(&inverse, &[2], &[CHECK_0]);
    let first_inverse = parse(axes(&[true, false, false, false]), None, both);
    assert_uniform(&first_inverse, &[0, 1], &[NONE]);
}

#[test]
fn branches_add_modulo_two_within_and_across_words() {
    for branch in [1.0, 64.0] {
        let axes = vec![
            axis(&[0.0], &[], &[0.0], false),
            axis(&[1.0], &[], &[branch], false),
            axis(&[2.0], &[], &[0.0, branch], false),
        ];
        let clifford_proxy = parse(axes, None, &[&[0.0, 1.0, 2.0]]);
        let pair = |a, b| [(FINISHED, a), (FINISHED, b)];
        assert_uniform(&clifford_proxy, &[0], &[NONE, &pair(0, 1), &pair(0, 2), &pair(1, 2)]);
    }
}

#[test]
fn the_echelon_form_keeps_the_span_of_rows_of_several_words() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(6);
    let (count, columns) = (7, 100);
    for _ in 0..50 {
        let sparse = |rng: &mut Xoshiro256PlusPlus| [rng.next_u64() & rng.next_u64(), rng.next_u64() & rng.next_u64()];
        let mut rows: Vec<[u64; 2]> = (0..count).map(|_| sparse(&mut rng)).collect();
        // A dependent row, and bits behind the reduced columns only.
        rows[3] = std::array::from_fn(|word| rows[0][word] ^ rows[1][word]);
        rows[5] = [0, 1 << 40];
        let mut reduced = rows.concat();
        reduce(&mut reduced, 2, columns);
        let pivots: Vec<usize> = reduced
            .chunks(2)
            .map_while(|row| ones(row).next().filter(|&bit| bit < columns))
            .collect();
        assert!(pivots.is_sorted_by(|a, b| a < b), "{pivots:?}");
        for &pivot in &pivots {
            let others = reduced.chunks(2).filter(|row| row[pivot / 64] >> (pivot % 64) & 1 != 0);
            assert_eq!(others.count(), 1);
        }
        // Without the pivots, every original row leaves nothing in the reduced columns.
        for row in &rows {
            let mut rest = *row;
            for (&pivot, reduced) in pivots.iter().zip(reduced.chunks(2)) {
                if rest[pivot / 64] >> (pivot % 64) & 1 != 0 {
                    rest.iter_mut().zip(reduced).for_each(|(word, other)| *word ^= other);
                }
            }
            assert!(ones(&rest).all(|bit| bit >= columns));
        }
    }
}

#[test]
fn rotations_may_end_at_the_end_of_a_word() {
    // 62 branches and two rotations take 64 columns, and the marker of the output the first one of the next word.
    let axes = vec![axis(&[], &[0.0], &[61.0], false); 2];
    let clifford_proxy = parse(axes, Some(magic_output(&[61.0], true, &[0.0, 1.0])), &[&[0.0, 1.0]]);
    assert_uniform(&clifford_proxy, &[0], &[LOGICAL_Z]);
}

#[test]
fn reordered_errors_keep_their_rotations() {
    let axes = vec![axis(&[0.0], &[], &[0.0], false), axis(&[1.0], &[], &[1.0], false)];
    let mut clifford_proxy = parse(axes, None, &[&[0.0], &[1.0], &[]]);
    clifford_proxy.reorder_errors(&[2, 0, 1]);
    assert_eq!(
        [0, 1, 2].map(|error| clifford_proxy.inverted_by(error).to_vec()),
        [vec![], vec![0], vec![1]]
    );
}

#[test]
fn unrelated_axes_flip_independently() {
    let axes = vec![axis(&[0.0], &[], &[0.0], false), axis(&[1.0], &[], &[0.0, 1.0], true)];
    let clifford_proxy = parse(axes, None, &[&[0.0, 1.0]]);
    assert_uniform(
        &clifford_proxy,
        &[0],
        &[NONE, CHECK_0, CHECK_1, &[(FINISHED, 0), (FINISHED, 1)]],
    );
}

#[test]
fn only_stabilizers_revealed_by_checks_constrain_the_outcome() {
    let axes = |second: &[f64]| vec![axis(&[0.0], &[], &[0.0], false), axis(second, &[], &[0.0], false)];
    let hidden = parse(axes(&[]), None, &[&[0.0, 1.0]]);
    assert_uniform(&hidden, &[0], &[NONE, CHECK_0]);
    let revealed_by_a_product_of_checks = parse(axes(&[1.0]), None, &[&[0.0, 1.0]]);
    assert_uniform(&revealed_by_a_product_of_checks, &[0], &[CHECK_0, CHECK_1]);
}

#[test]
fn overlapping_constraints_are_solved_together() {
    let axes = vec![
        axis(&[0.0, 1.0], &[], &[0.0], false),
        axis(&[0.0, 1.0], &[], &[0.0], false),
        axis(&[0.0], &[], &[1.0], false),
        axis(&[0.0], &[], &[1.0], true),
    ];
    let clifford_proxy = parse(axes, None, &[&[0.0, 1.0, 2.0, 3.0], &[2.0, 3.0]]);
    assert_uniform(&clifford_proxy, &[0], &[&[(FINISHED, 0), (FINISHED, 1)]]);
    assert_uniform(&clifford_proxy, &[1], &[NONE]);
    assert_uniform(&clifford_proxy, &[0, 1], &[&[(FINISHED, 0), (FINISHED, 1)]]);
}

#[test]
fn branches_and_rotations_span_several_words() {
    let axes = (0..70)
        .map(|rotation| axis(&[f64::from(rotation / 2)], &[], &[f64::from(rotation / 2 * 3)], false))
        .collect();
    let rotations: Vec<f64> = (0..70).map(f64::from).collect();
    let clifford_proxy = parse(axes, None, &[&rotations, &[69.0]]);
    let every_check: Vec<(usize, u32)> = (0..35).map(|check| (FINISHED, check)).collect();
    assert_uniform(&clifford_proxy, &[0], &[&every_check]);
    assert_uniform(&clifford_proxy, &[1], &[NONE, &[(FINISHED, 34)]]);
}

#[test]
fn quarter_turns_of_a_magic_state_are_pauli_frames() {
    let axes = |count| vec![axis(&[], &[0.0], &[0.0], false); count];
    let rotations: &[&[f64]] = &[&[0.0], &[0.0, 1.0], &[0.0, 1.0, 2.0], &[0.0, 1.0, 2.0, 3.0]];
    let along_y = parse(axes(4), Some(magic_output(&[0.0], true, &[0.0, 1.0])), rotations);
    assert_uniform(&along_y, &[0], &[LOGICAL_Y]);
    assert_uniform(&along_y, &[1], &[LOGICAL_Z]);
    assert_uniform(&along_y, &[2], &[LOGICAL_X]);
    assert_uniform(&along_y, &[3], &[NONE]);
    assert_eq!(along_y.rotation_count(), 4);
    let along_x = parse(axes(4), Some(magic_output(&[0.0], false, &[1.0])), rotations);
    assert_uniform(&along_x, &[0], &[LOGICAL_Y]);
    assert_uniform(&along_x, &[1], &[LOGICAL_Z]);
}

#[test]
fn a_frame_revealed_by_a_check_is_correlated_with_it() {
    let axes = vec![axis(&[0.0], &[0.0], &[0.0], false)];
    let clifford_proxy = parse(axes, Some(magic_output(&[0.0], true, &[0.0, 1.0])), &[&[0.0]]);
    assert_uniform(&clifford_proxy, &[0], &[NONE, &[(FINISHED, 0), (RESIDUAL, 0)]]);
}

#[test]
fn an_unknown_turn_mixes_the_magic_state() {
    let axes = vec![axis(&[], &[0.0], &[1.0], false), axis(&[0.0], &[], &[2.0], false)];
    let output = magic_output(&[0.0], true, &[0.0, 1.0]);
    let clifford_proxy = parse(axes, Some(output), &[&[0.0], &[1.0]]);
    assert_uniform(&clifford_proxy, &[0], &[NONE, LOGICAL_Z]);
    assert_uniform(&clifford_proxy, &[1], &[NONE, CHECK_0]);
}

#[test]
fn gadgets_without_rotations_have_no_data() {
    let empty = |gadget_type| CliffordProxy::parse(&gadget_type, |_| true).unwrap().is_none();
    assert!(empty(jit::JitGadgetType::default()));
    assert!(empty(gadget_type(None, &[&[]])));
    assert!(empty(gadget_type(Some(metadata(vec![], None)), &[&[]])));
}

#[test]
fn malformed_rotation_data_is_rejected() {
    type Case<'a> = (Option<Struct>, &'a [&'a [f64]], &'a str);
    let with = |key: &str, replacement: Option<Value>| {
        let mut changed = axis(&[0.0], &[], &[0.0], false);
        changed.fields.remove(key);
        changed.fields.extend(replacement.map(|value| (key.to_string(), value)));
        Some(metadata(vec![changed], None))
    };
    let text = || value(Kind::StringValue("text".into()));
    let entry = |key: &str, value: Value| Some(object(vec![(key, value)]));
    let valid = || vec![axis(&[0.0], &[], &[0.0], false)];
    let cases: Vec<Case> = vec![
        (None, &[&[0.0]], "\"inverted_rotations\" refers to a missing rotation"),
        (
            Some(metadata(valid(), None)),
            &[&[1.0]],
            "\"inverted_rotations\" refers to a missing rotation",
        ),
        (
            Some(metadata(valid(), None)),
            &[&[0.0, 0.0]],
            "\"inverted_rotations\" must be strictly increasing",
        ),
        (
            Some(metadata(valid(), None)),
            &[&[-1.0]],
            "\"inverted_rotations\" must contain nonnegative integers",
        ),
        (
            Some(metadata(valid(), None)),
            &[&[0.5]],
            "\"inverted_rotations\" must contain nonnegative integers",
        ),
        (
            Some(metadata(valid(), None)),
            &[&[4.3e9]],
            "\"inverted_rotations\" must contain nonnegative integers",
        ),
        (entry(PROXY_ROTATIONS_KEY, text()), &[], "\"proxy_rotations\" must be a list"),
        (
            entry(PROXY_ROTATIONS_KEY, list(&[1.0])),
            &[],
            "each rotation must be an object",
        ),
        (with("finished", None), &[], "\"finished\" must be a list"),
        (with("unfinished", Some(text())), &[], "\"unfinished\" must be a list"),
        (with("readouts", None), &[], "\"readouts\" must be a list"),
        (with("residual", None), &[], "\"residual\" must be a list"),
        (with("branches", None), &[], "\"branches\" must be a list"),
        (with("parity", None), &[], "\"parity\" must be a boolean"),
        (
            Some(metadata(valid(), Some(axis(&[], &[0.0], &[0.0], false)))),
            &[],
            "\"odd_turn_frame\" must be a list",
        ),
    ];
    for (metadata, inverted_by_error, message) in cases {
        let error = CliffordProxy::parse(&gadget_type(metadata, inverted_by_error), |_| true)
            .err()
            .unwrap();
        assert!(error.contains(message), "{error} does not contain {message}");
    }
    let mut not_an_object = metadata(valid(), None);
    not_an_object.fields.insert(PROXY_OUTPUT_KEY.into(), text());
    let error = CliffordProxy::parse(&gadget_type(Some(not_an_object), &[]), |_| true)
        .err()
        .unwrap();
    assert_eq!(error, "each rotation must be an object");
}

#[test]
fn every_footprint_and_the_output_frame_are_checked_for_range() {
    let output = || Some(magic_output(&[0.0], false, &[0.0, 1.0]));
    let gadget_type = gadget_type(Some(metadata(vec![axis(&[3.0], &[], &[0.0], false)], output())), &[]);
    for out_of_range in [(FINISHED, 3), (RESIDUAL, 0), (RESIDUAL, 1)] {
        let is_in_range = |effect: &ErrorEffect| !flipped_parities(effect).any(|parity| parity == out_of_range);
        let error = CliffordProxy::parse(&gadget_type, is_in_range).err().unwrap();
        assert_eq!(error, "a rotation refers to a missing check, readout, or observable");
    }
    assert!(CliffordProxy::parse(&gadget_type, |_| true).unwrap().is_some());
}
