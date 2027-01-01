use super::*;
use crate::bin::gadget_type::loss_model::Loss;
use prost_types::{ListValue, Value};

fn value(kind: Kind) -> Value {
    Value { kind: Some(kind) }
}

fn metadata(key: &str, kind: Kind) -> Struct {
    Struct {
        fields: [(key.to_string(), value(kind))].into_iter().collect(),
    }
}

/// Add one link to a gadget type with three errors and two losses.
fn link(source: Row, target: Kind) -> ParseResult<Option<Row>> {
    let mut links = Links::new(3, 2);
    links.add(source, Some(&metadata(EXCLUSIVE_LINK_KEY, target)))?;
    let number = links.number(source);
    Ok(links.next[number].map(|number| links.row(number)))
}

#[test]
fn links_go_forward_to_an_existing_row() {
    let text = |text: &str| Kind::StringValue(text.into());
    for (source, target, expected) in [
        (Row::Error(0), Kind::NumberValue(2.0), Row::Error(2)),
        (Row::Loss(0), Kind::NumberValue(1.0), Row::Loss(1)),
        (Row::Error(1), text("E2"), Row::Error(2)),
        (Row::Error(2), text("L0"), Row::Loss(0)),
        (Row::Error(2), text("L1"), Row::Loss(1)),
        (Row::Loss(1), text("E0"), Row::Error(0)),
    ] {
        assert_eq!(link(source, target).unwrap(), Some(expected));
    }
    for (source, target) in [
        (Row::Error(0), Kind::NumberValue(3.0)),
        (Row::Error(0), Kind::NumberValue(1.5)),
        (Row::Error(1), Kind::NumberValue(1.0)),
        (Row::Loss(0), Kind::NumberValue(2.0)),
        (Row::Loss(1), Kind::NumberValue(0.0)),
        (Row::Error(1), text("E1")),
        (Row::Error(1), text("E0")),
        (Row::Error(1), text("E3")),
        (Row::Loss(1), text("L1")),
        (Row::Loss(1), text("L0")),
        (Row::Error(0), text("L2")),
    ] {
        let error = link(source, target.clone()).unwrap_err();
        assert!(
            error.contains("must link forward to an existing entry"),
            "{source} {target:?}: {error}"
        );
    }
    for invalid in ["", "0", "E", "L", "E+1", "E 1", "X0", "É1"] {
        let error = link(Row::Error(0), text(invalid)).unwrap_err();
        assert!(error.contains("invalid \"co\" link"), "{error}");
    }
    let error = link(Row::Error(0), Kind::BoolValue(true)).unwrap_err();
    assert!(error.contains("neither a number nor a string"), "{error}");
}

#[test]
fn chains_add_their_probabilities_up_to_one() {
    // The sum is exact.
    let most = 1.0 + 1e-9;
    for (probabilities, is_valid) in [([0.5, most - 0.5], true), ([0.5, most - 0.5 + 1e-15], false)] {
        let mut links = Links::new(2, 0);
        let next = metadata(EXCLUSIVE_LINK_KEY, Kind::NumberValue(1.0));
        links.add(Row::Error(0), Some(&next)).unwrap();
        let probability = |row: Row| match row {
            Row::Error(index) => probabilities[index],
            Row::Loss(_) => unreachable!("there is no loss"),
        };
        let events = links.events(&[], probability);
        assert_eq!(events.is_ok(), is_valid);
        if let Ok(events) = events {
            assert_eq!(events.len(), 1);
            assert_eq!((&events[0].cumulative, events[0].total), (&vec![0.5, most], 1.0));
        }
    }
}

#[test]
fn rows_with_probability_zero_are_no_event() {
    let events = Links::new(2, 0).events(&[], |row| f64::from(u8::from(row == Row::Error(1))));
    let rows: Vec<_> = events.unwrap().into_iter().map(|event| event.rows).collect();
    assert_eq!(rows, [[Row::Error(1)]]);
}

#[test]
fn indices_of_a_loss_model_are_checked() {
    let limits = Limits {
        errors: 3,
        input_qubits: 1,
        output_qubits: 1,
        measurements: 1,
    };
    let compile = |loss: Loss| {
        let model = LossModel {
            losses: vec![loss],
            ..Default::default()
        };
        LossPlan::new(&model, limits, &mut Links::new(3, 1))
    };
    let with_source = |index| Loss {
        source_errors: vec![index],
        ..Default::default()
    };
    assert_eq!(compile(with_source(2)).unwrap().nodes[0].source_errors, [2]);
    let error = compile(with_source(3)).err().unwrap();
    assert_eq!(error, "source_error index 3 out of range 0..3");

    let with_companion = |index| Loss {
        metadata: Some(metadata(EXCLUSIVE_COMPANION_PAULI_KEY, Kind::NumberValue(index))),
        ..Default::default()
    };
    assert_eq!(compile(with_companion(2.0)).unwrap().nodes[0].companion, Some(2));
    for index in [-1.0, 0.5, 3.0] {
        let error = compile(with_companion(index)).err().unwrap();
        assert_eq!(error, "loss node 0 \"co_pauli\" must be the index of an error");
    }
    let skipped = [0.0, 2.0].map(|index| value(Kind::NumberValue(index))).to_vec();
    let with_skipped = Loss {
        source_errors: vec![0, 1, 2],
        metadata: Some(metadata(
            EXCLUSIVE_SKIP_SOURCES_KEY,
            Kind::ListValue(ListValue { values: skipped }),
        )),
        ..Default::default()
    };
    assert_eq!(compile(with_skipped).unwrap().nodes[0].source_errors, [1]);
}
