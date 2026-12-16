use super::*;

fn solve(plan: &SolvePlan, right_hand_side: &[u8], free: &mut impl FnMut() -> u8) -> Vec<u8> {
    let mut measured = vec![0; plan.pivot.len()];
    let (mut others_start, mut combination_start) = (0, 0);
    for measurement in 0..plan.pivot.len() {
        let (others_end, combination_end) = (
            plan.others_end[measurement] as usize,
            plan.combination_end[measurement] as usize,
        );
        measured[measurement] = if plan.pivot[measurement] {
            plan.others[others_start..others_end]
                .iter()
                .fold(0, |value, &other| value ^ measured[other as usize])
                ^ plan.combinations[combination_start..combination_end]
                    .iter()
                    .fold(0, |value, &index| value ^ right_hand_side[index as usize])
        } else {
            free()
        };
        (others_start, combination_start) = (others_end, combination_end);
    }
    measured
}

#[test]
fn solve_plan_satisfies_chained_and_readout_constraints() {
    let constraints = vec![vec![0, 3], vec![1, 4], vec![3, 6], vec![4, 7], vec![6, 7, 2], vec![0, 1, 5]];
    let plan = SolvePlan::new(8, &constraints);
    assert!(plan.dependencies.is_empty());
    let mut start = 0;
    for (index, &end) in plan.others_end.iter().enumerate() {
        assert!(plan.others[start..end as usize].iter().all(|&other| (other as usize) < index));
        start = end as usize;
    }
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(3);
    for _ in 0..64 {
        let right_hand_side: Vec<u8> = (0..constraints.len()).map(|_| (rng.next_u64() & 1) as u8).collect();
        let measured = solve(&plan, &right_hand_side, &mut || (rng.next_u64() & 1) as u8);
        for (row, &expected) in constraints.iter().zip(&right_hand_side) {
            assert_eq!(row.iter().fold(0, |parity, &m| parity ^ measured[m as usize]), expected);
        }
    }
}

#[test]
fn solve_plan_reports_dependent_constraints() {
    let plan = SolvePlan::new(3, &[vec![0, 1], vec![1, 2], vec![0, 2]]);
    assert_eq!(plan.dependencies.len(), 1);
    let mut dependency = plan.dependencies[0].clone();
    dependency.sort_unstable();
    assert_eq!(dependency, vec![0, 1, 2]);
}

fn assertion_metadata(rows: Vec<(Vec<f64>, bool)>) -> Vec<u8> {
    use prost_types::{ListValue, Struct, Value, value::Kind};
    let value = |kind| Value { kind: Some(kind) };
    let rows = rows
        .into_iter()
        .map(|(readouts, expected)| {
            value(Kind::StructValue(Struct {
                fields: [
                    (
                        "readouts".to_string(),
                        value(Kind::ListValue(ListValue {
                            values: readouts.into_iter().map(|index| value(Kind::NumberValue(index))).collect(),
                        })),
                    ),
                    ("value".to_string(), value(Kind::BoolValue(expected))),
                ]
                .into_iter()
                .collect(),
            }))
        })
        .collect();
    Struct {
        fields: [(ASSERTIONS_KEY.to_string(), value(Kind::ListValue(ListValue { values: rows })))]
            .into_iter()
            .collect(),
    }
    .encode_to_vec()
}

#[test]
fn assertions_are_parsed_by_pivot() {
    let parsed = parse_assertions(&assertion_metadata(vec![(vec![2.0, 9.0], true), (vec![10.0], false)]), 9, 2).unwrap();
    assert_eq!(parsed, vec![(9, vec![2], true), (10, vec![], false)]);
    assert!(parse_assertions(&[], 0, 1).unwrap().is_empty());
    assert!(
        parse_assertions(&assertion_metadata(vec![(vec![], false)]), 0, 1)
            .unwrap()
            .is_empty()
    );
    for (rows, message) in [
        (vec![(vec![], true)], "contradict"),
        (vec![(vec![4.0], true)], "not produced by this gadget"),
        (vec![(vec![0.0], true), (vec![0.0], false)], "more than one assertion"),
    ] {
        let error = parse_assertions(&assertion_metadata(rows), 0, 1).unwrap_err();
        assert!(error.contains(message), "{error}");
    }
}

fn library_with_program(gids: impl IntoIterator<Item = u64>) -> jit::JitLibrary {
    jit::JitLibrary {
        description: "library".into(),
        gadget_types: vec![jit::JitGadgetType {
            base: Some(bin::GadgetType {
                gtype: 4,
                ..Default::default()
            }),
            ..Default::default()
        }],
        program: gids
            .into_iter()
            .map(|gid| jit::JitInstruction {
                gadget: Some(bin::Gadget {
                    gtype: 4,
                    gid,
                    ..Default::default()
                }),
                ..Default::default()
            })
            .collect(),
        metadata: Some(prost_types::Struct::default()),
        ..Default::default()
    }
}

#[test]
fn stream_reads_types_then_instructions_and_skips_metadata() {
    let bytes = library_with_program(1..=3).encode_to_vec();
    let mut stream = JitProgramStream::new(bytes.as_slice()).unwrap();
    assert_eq!(stream.gadget_types.len(), 1);
    let mut gids = vec![];
    while let Some(entry) = stream.next_instruction().unwrap() {
        gids.push(StreamedInstruction::decode(entry).unwrap().gadget.unwrap().gid);
    }
    assert_eq!(gids, vec![1, 2, 3]);
}

#[test]
fn stream_rejects_types_after_the_program() {
    let library = library_with_program([1]);
    let mut bytes = jit::JitLibrary {
        program: library.program.clone(),
        ..Default::default()
    }
    .encode_to_vec();
    bytes.extend(
        jit::JitLibrary {
            gadget_types: library.gadget_types,
            ..Default::default()
        }
        .encode_to_vec(),
    );
    let mut stream = JitProgramStream::new(bytes.as_slice()).unwrap();
    assert!(stream.next_instruction().unwrap().is_some());
    let error = stream.next_instruction().unwrap_err();
    assert!(error.to_string().contains("must precede the program"), "{error}");
}

#[test]
fn bit_writer_uses_stim_b8_order_and_pads_each_shot() {
    let mut buffer = vec![];
    let mut writer = BitWriter::new(&mut buffer);
    writer.write_bits(&[1, 0, 0, 0, 0, 0, 0, 0, 0, 1]).unwrap();
    writer.pad_to_byte().unwrap();
    writer.write_bits(&[0, 1]).unwrap();
    assert_eq!(writer.finish().unwrap(), 3);
    assert_eq!(buffer, vec![0b0000_0001, 0b0000_0010, 0b0000_0010]);
}

#[test]
fn word_writes_match_bitwise_writes_at_every_alignment() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(11);
    let lengths = [0, 1, 63, 64, 65, 130, 7, 200, 64, 1];
    let mut expected = vec![];
    let mut buffer = vec![];
    let mut writer = BitWriter::new(&mut buffer);
    for length in lengths {
        let words: Vec<u64> = (0..usize::div_ceil(length, 64)).map(|_| rng.next_u64()).collect();
        expected.extend((0..length).map(|bit| (words[bit / 64] >> (bit % 64) & 1) as u8));
        writer.write_words(&words, length).unwrap();
    }
    writer.finish().unwrap();
    let written: Vec<u8> = (0..expected.len()).map(|bit| buffer[bit / 8] >> (bit % 8) & 1).collect();
    assert_eq!(written, expected);
    assert_eq!(buffer.len(), expected.len().div_ceil(8));
}

#[test]
fn geometric_countdowns_match_the_bernoulli_rate() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(9);
    let probability: f64 = 0.01;
    let log_complement = (-probability).ln_1p();
    let draws = 200_000;
    let total: u64 = (0..draws).map(|_| geometric(&mut rng, log_complement)).sum();
    let mean = total as f64 / f64::from(draws);
    let expected = (1.0 - probability) / probability;
    assert!((mean - expected).abs() < 0.02 * expected, "{mean} vs {expected}");
    assert_eq!(geometric(&mut rng, f64::NEG_INFINITY), 0);
}

#[cfg(feature = "simulator")]
#[test]
fn plain_and_multi_member_gzip_libraries_read_identically() {
    let library = library_with_program(1..=3);
    let bytes = library.encode_to_vec();
    let directory = tempfile::tempdir().unwrap();
    let plain = directory.path().join("library.deq.jit");
    std::fs::write(&plain, &bytes).unwrap();
    let compressed = directory.path().join("library.deq.jit.gz");
    let mut members = vec![];
    for part in [&bytes[..10], &bytes[10..]] {
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        encoder.write_all(part).unwrap();
        members.extend(encoder.finish().unwrap());
    }
    std::fs::write(&compressed, members).unwrap();
    for path in [&plain, &compressed] {
        assert_eq!(read_jit_library(path).unwrap(), library);
        let mut stream = JitProgramStream::new(open_jit_file(path).unwrap()).unwrap();
        let mut gids = vec![];
        while let Some(entry) = stream.next_instruction().unwrap() {
            gids.push(StreamedInstruction::decode(entry).unwrap().gadget.unwrap().gid);
        }
        assert_eq!(gids, vec![1, 2, 3]);
    }
}

#[cfg(feature = "simulator")]
#[test]
fn compressed_samples_round_trip_across_blocks_and_raw_samples_pass_through() {
    let directory = tempfile::tempdir().unwrap();
    let data: Vec<u8> = (0..COMPRESSION_BLOCK * 2 + 12345)
        .map(|index| (index * 7 % 251) as u8)
        .collect();
    for name in ["samples.b8", "samples.b8.gz"] {
        let path = directory.path().join(name);
        let mut writer = create_sample_file(&path).unwrap();
        for chunk in data.chunks(100_000) {
            writer.write_all(chunk).unwrap();
        }
        writer.flush().unwrap();
        drop(writer);
        let mut read = vec![];
        open_sample_file(&path).unwrap().read_to_end(&mut read).unwrap();
        assert_eq!(read, data);
        let stored = std::fs::read(&path).unwrap();
        assert_eq!(stored == data, !is_compressed_sample_path(&path));
    }
}

#[cfg(not(feature = "simulator"))]
#[test]
fn gzip_files_are_rejected_without_the_simulator_feature() {
    let directory = tempfile::tempdir().unwrap();
    let library = directory.path().join("library.deq.jit.gz");
    std::fs::write(&library, [0x1f, 0x8b, 0x08, 0x00]).unwrap();
    let error = open_jit_file(&library).err().unwrap().to_string();
    assert!(error.contains("`simulator` feature"), "{error}");
    let samples = directory.path().join("samples.b8.gz");
    for result in [create_sample_file(&samples).err(), open_sample_file(&samples).err()] {
        assert_eq!(result.unwrap().kind(), std::io::ErrorKind::Unsupported);
    }
}

fn meta_struct(entries: impl IntoIterator<Item = (&'static str, prost_types::Value)>) -> Option<prost_types::Struct> {
    Some(prost_types::Struct {
        fields: entries.into_iter().map(|(k, v)| (k.to_string(), v)).collect(),
    })
}

fn meta_num(value: f64) -> prost_types::Value {
    prost_types::Value {
        kind: Some(prost_types::value::Kind::NumberValue(value)),
    }
}

fn meta_str(value: &str) -> prost_types::Value {
    prost_types::Value {
        kind: Some(prost_types::value::Kind::StringValue(value.to_string())),
    }
}

fn meta_list(values: impl IntoIterator<Item = f64>) -> prost_types::Value {
    prost_types::Value {
        kind: Some(prost_types::value::Kind::ListValue(prost_types::ListValue {
            values: values.into_iter().map(meta_num).collect(),
        })),
    }
}

fn simple_correlated_loss_gadget(
    errors: Vec<jit::jit_gadget_type::Error>,
    losses: Vec<bin::gadget_type::loss_model::Loss>,
) -> jit::JitGadgetType {
    let check = |meas: u64| jit::jit_gadget_type::Check {
        base: Some(bin::check_model_type::Check::default()),
        measurements: vec![jit::jit_gadget_type::PresentMeasurement {
            input_port: None,
            measurement_index: meas,
        }],
    };
    jit::JitGadgetType {
        base: Some(bin::GadgetType {
            gtype: 1,
            name: "Corr".into(),
            measurements: vec![bin::gadget_type::Measurement::default(); 3],
            loss_model: Some(bin::gadget_type::LossModel {
                losses,
                input_losses: vec![],
                metadata: None,
            }),
            ..Default::default()
        }),
        finished_checks: vec![check(0), check(1), check(2)],
        unfinished_checks: vec![],
        errors,
    }
}

fn make_error(prob: f64, checks: Vec<u64>, metadata: Option<prost_types::Struct>) -> jit::jit_gadget_type::Error {
    jit::jit_gadget_type::Error {
        base: Some(bin::error_model_type::Error {
            probability: prob,
            metadata,
            ..Default::default()
        }),
        finished_checks: checks,
        unfinished_checks: vec![],
    }
}

#[test]
fn correlated_pauli_and_loss_chain_sampling_and_modifier() {
    let gadget = simple_correlated_loss_gadget(
        vec![
            make_error(0.2, vec![1], meta_struct([(EXCLUSIVE_LINK_KEY, meta_str("L0"))])),
            make_error(0.2, vec![1, 2], None),
            make_error(0.0, vec![1], None),
            make_error(0.0, vec![2], None),
        ],
        vec![
            bin::gadget_type::loss_model::Loss {
                probability: 0.2,
                child_losses: vec![1],
                loss_measurements: vec![0],
                metadata: meta_struct([(EXCLUSIVE_LINK_KEY, meta_num(1.0))]),
                ..Default::default()
            },
            bin::gadget_type::loss_model::Loss {
                probability: 0.2,
                source_errors: vec![2, 3],
                loss_measurements: vec![0],
                metadata: meta_struct([
                    (EXCLUSIVE_COMPANION_PAULI_KEY, meta_num(1.0)),
                    (EXCLUSIVE_SKIP_SOURCES_KEY, meta_list([2.0, 3.0])),
                ]),
                ..Default::default()
            },
        ],
    );
    let library = jit::JitLibrary {
        gadget_types: vec![gadget],
        program: vec![jit::JitInstruction {
            gadget: Some(bin::Gadget {
                gtype: 1,
                gid: 1,
                ..Default::default()
            }),
            ..Default::default()
        }],
        ..Default::default()
    };
    let dir = tempfile::tempdir().unwrap();
    let jit_path = dir.path().join("corr.deq.jit");
    let out_path = dir.path().join("out.b8");
    let loss_path = dir.path().join("loss.b8");
    std::fs::write(&jit_path, library.encode_to_vec()).unwrap();
    let summary = sample_jit_file(
        &jit_path,
        &out_path,
        &JitSampleOptions {
            seed: 42,
            shots: 800,
            fixed_gauge: true,
            threads: 1,
            loss_output: Some(loss_path.clone()),
        },
    )
    .unwrap();
    assert_eq!(summary.measurements_per_shot, 3);
    let meas_bytes = std::fs::read(&out_path).unwrap();
    let loss_bytes = std::fs::read(&loss_path).unwrap();
    let mut counts = [0_u32; 4];
    for (&m, &l) in meas_bytes.iter().zip(&loss_bytes) {
        let lost0 = l & 1 != 0;
        let m1 = (m >> 1) & 1 != 0;
        let m2 = (m >> 2) & 1 != 0;
        assert_eq!(l & !1, 0, "only m0 may be heralded lost");
        if lost0 {
            assert_eq!(m & 1, 0, "lost m0 must emit 0 placeholder");
        }
        match (lost0, m1, m2) {
            (false, false, false) => counts[0] += 1,
            (false, true, false) => counts[1] += 1,
            (true, false, false) => counts[2] += 1,
            (true, true, true) => counts[3] += 1,
            other => panic!("unexpected joint outcome (lost0, m1, m2) = {other:?}"),
        }
    }
    assert!((f64::from(counts[0]) / 800.0 - 0.4).abs() < 0.06, "{counts:?}");
    for count in &counts[1..] {
        assert!((f64::from(*count) / 800.0 - 0.2).abs() < 0.06, "{counts:?}");
    }

    let mut mod_lib = library;
    mod_lib.program[0].probability_modifier = Some(bin::ProbabilityModifier {
        sparse_indices: vec![0],
        sparse_probabilities: vec![0.6],
        ..Default::default()
    });
    let mod_jit = dir.path().join("mod.deq.jit");
    let mod_out = dir.path().join("mod.b8");
    let mod_loss = dir.path().join("mod.loss.b8");
    std::fs::write(&mod_jit, mod_lib.encode_to_vec()).unwrap();
    sample_jit_file(
        &mod_jit,
        &mod_out,
        &JitSampleOptions {
            seed: 99,
            shots: 400,
            fixed_gauge: true,
            threads: 1,
            loss_output: Some(mod_loss.clone()),
        },
    )
    .unwrap();
    let mut mod_none = 0_u32;
    let mut mod_e0 = 0_u32;
    for (&m, &l) in std::fs::read(&mod_out)
        .unwrap()
        .iter()
        .zip(&std::fs::read(&mod_loss).unwrap())
    {
        if l & 1 == 0 && (m >> 1) & 1 == 0 && (m >> 2) & 1 == 0 {
            mod_none += 1;
        } else if l & 1 == 0 && (m >> 1) & 1 != 0 {
            mod_e0 += 1;
        }
    }
    assert_eq!(mod_none, 0, "total probability 1.0 must never produce no-fault");
    assert!((f64::from(mod_e0) / 400.0 - 0.6).abs() < 0.08, "{mod_e0}");
}

#[test]
fn correlated_loss_metadata_validation_rejects_malformed_links() {
    let cases: Vec<(&str, jit::JitGadgetType, &str)> = vec![
        (
            "cycle across tables",
            simple_correlated_loss_gadget(
                vec![make_error(0.2, vec![0], meta_struct([(EXCLUSIVE_LINK_KEY, meta_str("L0"))]))],
                vec![bin::gadget_type::loss_model::Loss {
                    probability: 0.2,
                    metadata: meta_struct([(EXCLUSIVE_LINK_KEY, meta_str("E0"))]),
                    ..Default::default()
                }],
            ),
            "cycle",
        ),
        (
            "total probability exceeds 1",
            simple_correlated_loss_gadget(
                vec![make_error(0.7, vec![0], meta_struct([(EXCLUSIVE_LINK_KEY, meta_str("L0"))]))],
                vec![bin::gadget_type::loss_model::Loss {
                    probability: 0.6,
                    ..Default::default()
                }],
            ),
            "total probability",
        ),
        (
            "co_pauli also in co chain",
            simple_correlated_loss_gadget(
                vec![make_error(0.2, vec![0], meta_struct([(EXCLUSIVE_LINK_KEY, meta_str("L0"))]))],
                vec![bin::gadget_type::loss_model::Loss {
                    probability: 0.2,
                    metadata: meta_struct([(EXCLUSIVE_COMPANION_PAULI_KEY, meta_num(0.0))]),
                    ..Default::default()
                }],
            ),
            "co_pauli",
        ),
        (
            "duplicate co_pauli claim",
            simple_correlated_loss_gadget(
                vec![make_error(0.2, vec![0], None)],
                vec![
                    bin::gadget_type::loss_model::Loss {
                        probability: 0.2,
                        metadata: meta_struct([(EXCLUSIVE_COMPANION_PAULI_KEY, meta_num(0.0))]),
                        ..Default::default()
                    },
                    bin::gadget_type::loss_model::Loss {
                        probability: 0.2,
                        metadata: meta_struct([(EXCLUSIVE_COMPANION_PAULI_KEY, meta_num(0.0))]),
                        ..Default::default()
                    },
                ],
            ),
            "more than one loss node",
        ),
        (
            "non-list co_skip",
            simple_correlated_loss_gadget(
                vec![make_error(0.0, vec![0], None)],
                vec![bin::gadget_type::loss_model::Loss {
                    probability: 0.2,
                    metadata: meta_struct([(EXCLUSIVE_SKIP_SOURCES_KEY, meta_num(0.0))]),
                    ..Default::default()
                }],
            ),
            "must be a list",
        ),
        (
            "bad string co link",
            simple_correlated_loss_gadget(
                vec![make_error(0.2, vec![0], meta_struct([(EXCLUSIVE_LINK_KEY, meta_str("X0"))]))],
                vec![],
            ),
            "invalid \"co\" link",
        ),
        (
            "backward loss co link",
            simple_correlated_loss_gadget(
                vec![],
                vec![
                    bin::gadget_type::loss_model::Loss {
                        probability: 0.2,
                        ..Default::default()
                    },
                    bin::gadget_type::loss_model::Loss {
                        probability: 0.2,
                        metadata: meta_struct([(EXCLUSIVE_LINK_KEY, meta_num(0.0))]),
                        ..Default::default()
                    },
                ],
            ),
            "must link forward",
        ),
    ];
    for (label, gadget, expected) in cases {
        let err = TypePlan::new(&gadget, &HashMap::new()).err().expect(label);
        assert!(err.to_string().contains(expected), "{label}: {err}");
    }
}
