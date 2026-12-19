use qodec::{Circuit, CircuitReadout, InstructionSet};

fn circuit(inputs: &str, outputs: &str, source: &str) -> Circuit {
    let isa = format!(
        "name: example\nblocks: {{q: 1, other: 1, wide: 2}}\ninstructions:\n\
         - mnemonic: pair\n  description: Test instruction\n  map: true\n  in: {inputs}\n  out: {outputs}\n  \
         action: [{{observe: Z_0}}, {{observe: X_1}}]\n  flags: [reject]\n"
    );
    Circuit {
        instruction_set: serde_yaml::from_str::<InstructionSet>(&isa).unwrap().into(),
        source: source.into(),
        format: Some("yaml".into()),
    }
}

#[test]
fn map_zips_by_position_and_records_each_stripes_outcomes_and_flags_before_the_next() {
    let source = circuit("[[q], [q]]", "[[q], [q]]", "- pair: [[0, b], [b, c]]\n- pair: [[], []]");
    let calls = source.calls().unwrap();
    let stripes = calls[0].stripes(&source.instruction_set).unwrap();
    let stripes: Vec<Vec<_>> = stripes
        .into_iter()
        .map(|stripe| stripe.iter().map(|label| label.label()).collect())
        .collect();
    assert_eq!(stripes, [["0", "b"], ["b", "c"]]);
    assert_eq!(calls[1].stripes(&source.instruction_set).unwrap().len(), 0);
    assert_eq!(source.blocks().unwrap(), ["0", "b", "c"]);
    let record: Vec<_> = source
        .readouts()
        .unwrap()
        .into_iter()
        .map(|r| match r {
            CircuitReadout::Outcome {
                instruction,
                observable,
            } => (instruction, observable.0),
            CircuitReadout::Flag { instruction, name } => (instruction, name),
        })
        .collect();
    assert_eq!(
        record,
        [
            (0, "Z_0"),
            (0, "X_1"),
            (0, "reject"),
            (0, "Z_0"),
            (0, "X_1"),
            (0, "reject")
        ]
        .map(|(i, s)| (i, s.to_owned()))
    );
}

#[test]
fn stripes_include_one_block_from_each_operand_group_in_order() {
    let source = circuit("[[q], [q], [q]]", "[[q], [q], [q]]", "- pair: [[a, b], [c, d], [e, f]]");
    let calls = source.calls().unwrap();
    let stripes = calls[0].stripes(&source.instruction_set).unwrap();
    let labels: Vec<Vec<_>> = stripes
        .into_iter()
        .map(|stripe| stripe.iter().map(|label| label.label()).collect())
        .collect();
    assert_eq!(labels, [["a", "c", "e"], ["b", "d", "f"]]);
}

#[test]
fn mapped_operand_groups_must_have_valid_shapes() {
    for (operands, message) in [
        ("[[a]]", "expected 2 operand groups"),
        ("[a, [b]]", "must be a group"),
        ("[[a, b], [c]]", "equal lengths"),
    ] {
        let source = circuit("[[q], [q]]", "[[q], [q]]", &format!("- pair: {operands}"));
        let calls = source.calls().unwrap();
        assert!(calls[0].stripes(&source.instruction_set).unwrap_err().contains(message));
        assert!(source.readouts().unwrap_err().contains(message));
    }
}

#[test]
fn readouts_reject_block_reuse_outside_retained_positions() {
    for (operands, message) in [
        ("[[7], ['7']]", "cannot be reused"),
        ("[[a, a], [a, b]]", "stripe 0, operand 1"),
    ] {
        let source = circuit("[[q], [q]]", "[[q], [q]]", &format!("- pair: {operands}"));
        let calls = source.calls().unwrap();
        assert!(calls[0].stripes(&source.instruction_set).is_ok());
        assert!(source.readouts().unwrap_err().contains(message));
    }
}

#[test]
fn map_allows_width_changes_and_does_not_broadcast() {
    for (inputs, outputs, message) in [
        ("[]", "[]", "at least one operand group"),
        ("[q]", "[[q]]", "all operands must be variadic"),
        ("[[q]]", "[[q], [missing]]", "unknown block type 'missing'"),
        ("[[q], [missing]]", "[[q]]", "unknown block type 'missing'"),
    ] {
        assert!(
            circuit(inputs, outputs, "[]")
                .instruction_set
                .validate()
                .unwrap_err()
                .contains(message)
        );
    }
    let width_change = circuit("[[q]]", "[[wide]]", "- pair: [[a, b]]");
    assert!(width_change.instruction_set.validate().is_ok());
    assert_eq!(
        width_change.readouts().unwrap().len(),
        6,
        "each stripe applies the action once even when the block width changes"
    );
    let prep = circuit("[[q]]", "[[q], [q]]", "- pair: [[a, a], [b, c]]");
    assert!(prep.readouts().is_ok());
    for (inputs, outputs) in [
        ("[]", "[[q]]"),
        ("[[q]]", "[]"),
        ("[[q]]", "[[other]]"),
        ("[[q]]", "[[wide]]"),
    ] {
        let repeated = circuit(inputs, outputs, "- pair: [[a, a]]");
        assert!(repeated.readouts().unwrap_err().contains("cannot be reused"));
        let distinct = circuit(inputs, outputs, "- pair: [[a, b]]");
        assert!(distinct.readouts().is_ok());
    }
}

#[test]
fn select_on_a_mapped_call_lists_one_pattern_per_stripe() {
    let with_select = |select: &str| {
        let source = format!("- pair: {{operands: [[a, b], [c, d]], select: {select}}}");
        circuit("[[q], [q]]", "[[q], [q]]", &source)
    };
    assert!(with_select("[[{reject: 0}, {}], [{}, {reject: 0}]]").readouts().is_ok());
    assert!(with_select("[]").readouts().is_ok());
    for (select, message) in [
        ("[[{reject: 0}, {'flags[0]': 1}]]", "unknown flag 'flags[0]'"),
        ("[{reject: 0}]", "select entry 0 must list one pattern per stripe"),
        (
            "[[{}, {}], [{reject: 0}]]",
            "select entry 1: expected 2 stripe patterns, got 1",
        ),
    ] {
        let source = with_select(select);
        let error = source.readouts().unwrap_err();
        assert!(error.contains(message), "{error}");
        assert_eq!(
            source.calls().unwrap()[0]
                .stripes(&source.instruction_set)
                .unwrap()
                .len(),
            2
        );
    }
}
