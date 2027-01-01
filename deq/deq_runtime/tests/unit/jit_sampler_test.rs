use super::*;
use crate::bin::{check_model_type, error_model_type, gadget_type};
use crate::jit::jit_gadget_type::{self, PresentMeasurement};
use crate::test_library::test_jit_library;

fn solve(plan: &SolvePlan, right_hand_side: &[u8], free: &mut impl FnMut() -> u8) -> Vec<u8> {
    let mut measured = vec![];
    for rule in &plan.rules {
        let value = rule.as_ref().map_or_else(&mut *free, |rule| {
            let others = rule.others.iter().map(|&other| measured[other as usize]);
            let constraints = rule.constraints.iter().map(|&index| right_hand_side[index as usize]);
            others.chain(constraints).fold(0, |value, other| value ^ other)
        });
        measured.push(value);
    }
    measured
}

#[test]
fn solve_plan_satisfies_chained_and_readout_constraints() {
    let constraints = vec![vec![0, 3], vec![1, 4], vec![3, 6], vec![4, 7], vec![6, 7, 2], vec![0, 1, 5]];
    let plan = SolvePlan::new(8, &constraints);
    assert!(plan.dependencies.is_empty());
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
    assert_eq!(plan.dependencies, [[0, 1, 2]]);
}

#[test]
fn solve_plan_pivots_on_the_sparsest_constraint() {
    let plan = SolvePlan::new(3, &[vec![0, 1], vec![1]]);
    // Measurement 1 is constraint 1 on its own, and measurement 0 the sum of both.
    let rule = |constraints| {
        Some(Rule {
            constraints,
            others: vec![],
        })
    };
    assert_eq!(plan.rules, [rule(vec![0, 1]), rule(vec![1]), None]);
}

#[test]
fn events_of_a_class_are_found_with_and_without_a_table() {
    let shapes = [vec![0.1, 0.2, 0.3], vec![0.3]];
    let equal = ClassEvents::new(vec![(7, 0), (10, 0), (13, 0)], &shapes);
    assert!(matches!(equal, ClassEvents::Equal { .. }));
    let mixed = ClassEvents::new(vec![(7, 0), (10, 1), (11, 0)], &shapes);
    assert!(matches!(mixed, ClassEvents::Mixed(_)));
    for (events, expected) in [(equal, [(7, 0), (10, 0), (13, 0)]), (mixed, [(7, 0), (10, 1), (11, 0)])] {
        assert_eq!([0, 1, 2].map(|index| events.get(index).unwrap()), expected);
        assert!([3, 1 << 32, u64::MAX].iter().all(|&index| events.get(index).is_none()));
    }
}

#[test]
fn sparse_row_parities_add_their_columns_modulo_two() {
    let rows = SparseRows::new(Some(&matrix(2, 3, &[(0, 0), (0, 2), (1, 1), (1, 2)])), 2, 3, "rows").unwrap();
    assert_eq!([0, 1].map(|row| rows.row_parity(row, |column| [1, 0, 1][column])), [0, 1]);
}

fn assertion_metadata(rows: Vec<(Vec<f64>, bool)>) -> Vec<u8> {
    assertion_struct(rows).encode_to_vec()
}

fn assertion_struct(rows: Vec<(Vec<f64>, bool)>) -> prost_types::Struct {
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
        (vec![(vec![0.0, 0.0], true)], "distinct"),
    ] {
        let error = parse_assertions(&assertion_metadata(rows), 0, 1).unwrap_err();
        assert!(error.contains(message), "{error}");
    }
    let repeated_other = parse_assertions(&assertion_metadata(vec![(vec![1.0, 1.0, 5.0], true)]), 5, 1).unwrap_err();
    assert!(repeated_other.contains("distinct"), "{repeated_other}");
}

#[test]
fn assertion_readouts_must_be_nonnegative_integers() {
    assert_eq!(
        assertion_rows(&assertion_struct(vec![(vec![3.0], true)])).unwrap(),
        vec![(vec![3], true)]
    );
    for readout in [-1.0, 0.5] {
        let error = assertion_rows(&assertion_struct(vec![(vec![readout], true)])).unwrap_err();
        assert_eq!(error, "assertion readouts must be nonnegative integers");
    }
}

#[test]
fn metadata_without_assertions_is_not_decoded() {
    let not_a_struct = [0x08, 0x01].repeat(ASSERTIONS_KEY.len());
    assert!(prost_types::Struct::decode(not_a_struct.as_slice()).is_err());
    assert!(parse_assertions(&not_a_struct, 0, 1).unwrap().is_empty());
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
fn bit_writer_writes_through_in_mebibyte_blocks() {
    const BUFFER: usize = BitWriter::<Vec<u8>>::BUFFER;
    let mut buffer = vec![];
    let mut writer = BitWriter::new(&mut buffer);
    writer.write_words(&[u64::MAX], 64).unwrap();
    assert!(writer.writer.is_empty());
    writer.write_words(&vec![u64::MAX; BUFFER / 8], BUFFER * 8).unwrap();
    assert_eq!(writer.writer.len(), BUFFER);
    assert_eq!(writer.finish().unwrap(), (BUFFER + 8) as u64);
    assert_eq!(buffer, vec![0xff; BUFFER + 8]);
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
        let unflushed = directory.path().join(format!("unflushed-{name}"));
        let mut writer = create_sample_file(&unflushed).unwrap();
        writer.write_all(&data[..1000]).unwrap();
        drop(writer);
        let mut read = vec![];
        open_sample_file(&unflushed).unwrap().read_to_end(&mut read).unwrap();
        assert_eq!(read, data[..1000], "dropping a sample file writes what it buffered");
        let stored = std::fs::read(&path).unwrap();
        assert_eq!(stored == data, !is_compressed_sample_path(&path));
        if is_compressed_sample_path(&path) {
            let mut members = 0;
            let mut remaining = stored.as_slice();
            while !remaining.is_empty() {
                let mut member = flate2::bufread::GzDecoder::new(remaining);
                std::io::copy(&mut member, &mut std::io::sink()).unwrap();
                remaining = member.into_inner();
                members += 1;
            }
            assert_eq!(members, 3, "one gzip member per filled compression block, then the rest");
        }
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

// ---------------------------------------------------------------------------
// End-to-end sampling of small programs
// ---------------------------------------------------------------------------

const PREPARE: u64 = 1;
const MEASURE: u64 = 2;
const IDENTITY: u64 = 4;
const IDLE: u64 = 5;
const WIDE_PREPARE: u64 = 7;
const WIDE_MEASURE: u64 = 8;
const FAULTY: u64 = 9;
const READOUT_IDLE: u64 = 10;
const TANGLED: u64 = 11;
const WIDE_PORT: u64 = 2;
const WIDE: usize = 130;
/// The checks of [`TANGLED`], as in `solve_plan_satisfies_chained_and_readout_constraints`.
const TANGLED_CHECKS: [(&[u64], bool); 6] = [
    (&[0, 3], false),
    (&[1, 4], true),
    (&[3, 6], false),
    (&[4, 7], true),
    (&[6, 7, 2], true),
    (&[0, 1, 5], false),
];

fn local(measurement_index: u64) -> PresentMeasurement {
    PresentMeasurement {
        input_port: None,
        measurement_index,
    }
}

fn incoming(port: u64, measurement_index: u64) -> PresentMeasurement {
    PresentMeasurement {
        input_port: Some(port),
        measurement_index,
    }
}

fn check(measurements: Vec<PresentMeasurement>) -> jit_gadget_type::Check {
    jit_gadget_type::Check {
        base: Some(check_model_type::Check::default()),
        measurements,
    }
}

fn flipped(mut check: jit_gadget_type::Check, naturally_flipped: bool) -> jit_gadget_type::Check {
    check.base.as_mut().unwrap().naturally_flipped = naturally_flipped;
    check
}

fn error(probability: f64, finished_checks: Vec<u64>) -> jit_gadget_type::Error {
    jit_gadget_type::Error {
        base: Some(error_model_type::Error {
            probability,
            ..Default::default()
        }),
        finished_checks,
        unfinished_checks: vec![],
    }
}

fn linked_to(mut error: jit_gadget_type::Error, target: prost_types::value::Kind) -> jit_gadget_type::Error {
    error.base.as_mut().unwrap().metadata = Some(prost_types::Struct {
        fields: [(EXCLUSIVE_LINK_KEY.to_string(), prost_types::Value { kind: Some(target) })]
            .into_iter()
            .collect(),
    });
    error
}

fn link(error: jit_gadget_type::Error, target: f64) -> jit_gadget_type::Error {
    linked_to(error, prost_types::value::Kind::NumberValue(target))
}

fn matrix(rows: u64, cols: u64, entries: &[(u64, u64)]) -> util::BitMatrix {
    util::BitMatrix {
        rows,
        cols,
        i: entries.iter().map(|&(row, _)| row).collect(),
        j: entries.iter().map(|&(_, column)| column).collect(),
    }
}

fn port(ptype: u64) -> gadget_type::Port {
    gadget_type::Port {
        ptype,
        ..Default::default()
    }
}

/// The shared test library without noise, extended with:
/// - `WIDE_PREPARE`: `WIDE` free measurements exported through a `WIDE`-stabilizer port;
/// - `WIDE_MEASURE`: `WIDE` measurements fixed by the imported stabilizers;
/// - `FAULTY`: four measurements, each fixed by a check that only its error flips;
///   errors 0 and 1 are exclusive;
/// - `READOUT_IDLE`: an idle with one free measurement, read out;
/// - `TANGLED`: eight measurements under `TANGLED_CHECKS`.
fn sampler_library() -> jit::JitLibrary {
    let mut library = test_jit_library();
    for gadget_type in &mut library.gadget_types {
        for error in &mut gadget_type.errors {
            error.base.as_mut().unwrap().probability = 0.0;
        }
    }
    library.port_types.push(jit::JitPortType {
        base: Some(bin::PortType {
            ptype: WIDE_PORT,
            ..Default::default()
        }),
        stabilizers: vec![jit::jit_port_type::Stabilizer::default(); WIDE],
        ..Default::default()
    });
    library.gadget_types.extend([
        jit::JitGadgetType {
            base: Some(bin::GadgetType {
                gtype: WIDE_PREPARE,
                name: "wide_prepare".into(),
                measurements: vec![gadget_type::Measurement::default(); WIDE],
                outputs: vec![port(WIDE_PORT)],
                ..Default::default()
            }),
            unfinished_checks: (0..WIDE as u64).map(|index| check(vec![local(index)])).collect(),
            ..Default::default()
        },
        jit::JitGadgetType {
            base: Some(bin::GadgetType {
                gtype: WIDE_MEASURE,
                name: "wide_measure".into(),
                measurements: vec![gadget_type::Measurement::default(); WIDE],
                inputs: vec![port(WIDE_PORT)],
                ..Default::default()
            }),
            finished_checks: (0..WIDE as u64)
                .map(|index| check(vec![incoming(0, index), local(index)]))
                .collect(),
            ..Default::default()
        },
        jit::JitGadgetType {
            base: Some(bin::GadgetType {
                gtype: FAULTY,
                name: "faulty".into(),
                measurements: vec![gadget_type::Measurement::default(); 4],
                ..Default::default()
            }),
            finished_checks: (0..4).map(|index| check(vec![local(index)])).collect(),
            errors: vec![
                link(error(0.1, vec![0]), 1.0),
                error(0.3, vec![1]),
                error(0.5, vec![2]),
                error(1.0, vec![3]),
            ],
            ..Default::default()
        },
        jit::JitGadgetType {
            base: Some(bin::GadgetType {
                gtype: READOUT_IDLE,
                name: "readout_idle".into(),
                measurements: vec![gadget_type::Measurement::default()],
                readouts: vec![gadget_type::Readout {
                    measurement_indices: vec![0],
                    ..Default::default()
                }],
                inputs: vec![port(1)],
                outputs: vec![port(1)],
                correction_propagation: Some(matrix(2, 3, &[(0, 0), (1, 1)])),
                ..Default::default()
            }),
            unfinished_checks: vec![check(vec![incoming(0, 0)]), check(vec![incoming(0, 1)])],
            ..Default::default()
        },
        jit::JitGadgetType {
            base: Some(bin::GadgetType {
                gtype: TANGLED,
                name: "tangled".into(),
                measurements: vec![gadget_type::Measurement::default(); 8],
                ..Default::default()
            }),
            finished_checks: TANGLED_CHECKS
                .iter()
                .map(|&(measurements, naturally_flipped)| {
                    flipped(check(measurements.iter().copied().map(local).collect()), naturally_flipped)
                })
                .collect(),
            ..Default::default()
        },
    ]);
    library
}

fn gadget_type_mut(library: &mut jit::JitLibrary, gtype: u64) -> &mut jit::JitGadgetType {
    library
        .gadget_types
        .iter_mut()
        .find(|gadget_type| gadget_type.base.as_ref().unwrap().gtype == gtype)
        .unwrap()
}

fn set_probability(library: &mut jit::JitLibrary, gtype: u64, probability: f64) {
    for error in &mut gadget_type_mut(library, gtype).errors {
        error.base.as_mut().unwrap().probability = probability;
    }
}

fn gadget(gtype: u64, gid: u64, inputs: &[u64]) -> jit::JitInstruction {
    jit::JitInstruction {
        gadget: Some(bin::Gadget {
            gtype,
            gid,
            connectors: inputs
                .iter()
                .map(|&source| bin::gadget::Connector { gid: source, port: 0 })
                .collect(),
            ..Default::default()
        }),
        probability_modifier: None,
    }
}

fn asserting(mut instruction: jit::JitInstruction, rows: Vec<(Vec<f64>, bool)>) -> jit::JitInstruction {
    instruction.gadget.as_mut().unwrap().metadata = Some(assertion_struct(rows));
    instruction
}

fn modified(mut instruction: jit::JitInstruction, modifier: bin::GadgetModifier) -> jit::JitInstruction {
    instruction.gadget.as_mut().unwrap().modifier = Some(modifier);
    instruction
}

fn referenced(mut instruction: jit::JitInstruction, references: u64) -> jit::JitInstruction {
    instruction.gadget.as_mut().unwrap().expected_remote_references = references;
    instruction
}

fn with_probabilities(mut instruction: jit::JitInstruction, probabilities: &[f64]) -> jit::JitInstruction {
    instruction.probability_modifier = Some(bin::ProbabilityModifier {
        probabilities: probabilities.to_vec(),
        ..Default::default()
    });
    instruction
}

fn remote_correction(readouts: &[(u64, u64)], correction: util::BitMatrix) -> bin::GadgetModifier {
    bin::GadgetModifier {
        remote_conditional_correction: Some(bin::RemoteConditionalCorrection {
            remote_readouts: readouts
                .iter()
                .map(|&(gid, readout_index)| bin::remote_conditional_correction::RemoteReadout { gid, readout_index })
                .collect(),
            correction: Some(correction),
        }),
        ..Default::default()
    }
}

fn with_program(program: Vec<jit::JitInstruction>) -> jit::JitLibrary {
    jit::JitLibrary {
        program,
        ..sampler_library()
    }
}

fn options(seed: u64, shots: u64, threads: usize) -> JitSampleOptions {
    JitSampleOptions {
        seed,
        shots,
        fixed_gauge: false,
        threads,
        loss_output: None,
    }
}

fn sample_file(
    library: &jit::JitLibrary,
    output_name: &str,
    options: &JitSampleOptions,
) -> Result<(JitSampleSummary, Vec<u8>)> {
    let directory = tempfile::tempdir().unwrap();
    let input = directory.path().join("program.deq.jit");
    std::fs::write(&input, library.encode_to_vec()).unwrap();
    let output = directory.path().join(output_name);
    let summary = sample_jit_file(&input, &output, options)?;
    Ok((summary, std::fs::read(&output).unwrap()))
}

/// Sample `library` and unpack each shot's measurements.
fn sample(library: &jit::JitLibrary, options: &JitSampleOptions) -> (JitSampleSummary, Vec<Vec<u8>>) {
    let (summary, bytes) = sample_file(library, "samples.b8", options).unwrap();
    let bits = usize::try_from(summary.measurements_per_shot).unwrap();
    let stride = bits.div_ceil(8);
    assert_eq!(bytes.len(), stride * usize::try_from(summary.shots).unwrap());
    let shots = bytes
        .chunks(stride)
        .map(|shot| (0..bits).map(|bit| shot[bit / 8] >> (bit % 8) & 1).collect())
        .collect();
    (summary, shots)
}

fn sample_error(library: &jit::JitLibrary) -> String {
    sample_file(library, "samples.b8", &options(1, 1, 2)).unwrap_err().to_string()
}

fn both_values_occur(bits: impl IntoIterator<Item = u8>) -> bool {
    let mut seen = [false; 2];
    for bit in bits {
        seen[usize::from(bit)] = true;
    }
    seen == [true, true]
}

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

#[test]
fn mix_is_the_splitmix64_finalizer() {
    assert_eq!(mix(0), 0xe220_a839_7b1d_cdaf);
    assert_eq!(mix(1), 0x910a_2dec_8902_5cc1);
    assert_eq!(mix(0x0123_4567_89ab_cdef), 0x157a_3807_a48f_aa9d);
}

#[test]
fn noiseless_chains_satisfy_their_checks_and_assertions() {
    let mut program = vec![gadget(PREPARE, 1, &[])];
    program.extend((2..=6).map(|gid| gadget(IDLE, gid, &[gid - 1])));
    program.push(asserting(gadget(MEASURE, 7, &[6]), vec![(vec![0.0], true)]));
    let (summary, shots) = sample(&with_program(program), &options(3, 20, 3));
    assert_eq!(
        summary,
        JitSampleSummary {
            shots: 20,
            gadgets_per_shot: 7,
            measurements_per_shot: 15,
            readouts_per_shot: 1,
            errors: 0,
            losses: 0,
            loss_measurements: 0,
            bytes_written: 40,
            stored_bytes: 40,
        }
    );
    let expected = [vec![0; 12], vec![1; 3]].concat();
    assert!(shots.iter().all(|shot| *shot == expected));
}

#[test]
fn free_readouts_are_uniform_unless_the_gauge_is_fixed() {
    let library = with_program(vec![gadget(PREPARE, 1, &[]), gadget(MEASURE, 2, &[1])]);
    let (_, shots) = sample(&library, &options(5, 64, 2));
    assert!(
        shots
            .iter()
            .all(|shot| shot[..2] == [0, 0] && shot[2] == shot[3] && shot[3] == shot[4])
    );
    let ones = shots.iter().filter(|shot| shot[2] == 1).count();
    assert!((12..=52).contains(&ones), "{ones}");
    let fixed = JitSampleOptions {
        fixed_gauge: true,
        ..options(5, 64, 2)
    };
    let (_, shots) = sample(&library, &fixed);
    assert!(shots.iter().flatten().all(|&bit| bit == 0));
}

#[test]
fn wide_ports_carry_every_free_measurement() {
    let library = with_program(vec![gadget(WIDE_PREPARE, 1, &[]), gadget(WIDE_MEASURE, 2, &[1])]);
    let (summary, shots) = sample(&library, &options(9, 8, 2));
    assert_eq!(summary.measurements_per_shot, 2 * WIDE as u64);
    for shot in &shots {
        assert_eq!(shot[..WIDE], shot[WIDE..]);
        for coins in shot[..128].chunks(64) {
            assert!(both_values_occur(coins.iter().copied()));
        }
    }
    assert_ne!(shots[0], shots[1]);
}

#[test]
fn tangled_checks_are_solved_with_random_free_measurements() {
    let library = with_program((1..=50).map(|gid| gadget(TANGLED, gid, &[])).collect());
    let (_, shots) = sample(&library, &options(13, 2, 3));
    let gadgets: Vec<&[u8]> = shots.iter().flat_map(|shot| shot.chunks(8)).collect();
    for bits in &gadgets {
        for &(measurements, naturally_flipped) in &TANGLED_CHECKS {
            let parity = measurements.iter().fold(0, |parity, &index| parity ^ bits[index as usize]);
            assert_eq!(parity, u8::from(naturally_flipped), "{bits:?}");
        }
    }
    for measurement in 0..8 {
        assert!(both_values_occur(gadgets.iter().map(|bits| bits[measurement])));
    }
}

#[test]
fn errors_flip_their_finished_and_unfinished_checks() {
    let mut library = with_program(vec![
        gadget(PREPARE, 1, &[]),
        with_probabilities(gadget(IDLE, 2, &[1]), &[1.0]),
        with_probabilities(gadget(IDLE, 3, &[2]), &[0.0]),
        asserting(gadget(MEASURE, 4, &[3]), vec![(vec![0.0], false)]),
    ]);
    set_probability(&mut library, PREPARE, 1.0);
    set_probability(&mut library, IDLE, 0.5);
    let (summary, shots) = sample(&library, &options(2, 16, 2));
    assert_eq!(summary.errors, 32);
    assert!(shots.iter().all(|shot| *shot == [0, 1, 0, 1, 0, 0, 0, 0, 0]), "{shots:?}");
}

#[test]
fn input_stabilizers_and_flipped_checks_reach_later_gadgets() {
    for (identity_flipped, expected) in [(false, [0, 0, 1, 0, 0, 1, 1]), (true, [0, 0, 1, 1, 1, 0, 1])] {
        let mut library = with_program(vec![
            gadget(PREPARE, 1, &[]),
            gadget(IDENTITY, 2, &[1]),
            gadget(IDLE, 3, &[2]),
            asserting(gadget(MEASURE, 4, &[3]), vec![(vec![0.0], false)]),
        ]);
        let prepare = gadget_type_mut(&mut library, PREPARE);
        prepare.errors[0] = jit_gadget_type::Error {
            unfinished_checks: vec![0],
            ..error(1.0, vec![])
        };
        let identity = gadget_type_mut(&mut library, IDENTITY);
        identity.unfinished_checks[1] = flipped(identity.unfinished_checks[1].clone(), identity_flipped);
        let (_, shots) = sample(&library, &options(4, 8, 2));
        assert!(shots.iter().all(|shot| *shot == expected), "{shots:?}");
    }
}

/// Assert that each of the four `FAULTY` measurements is 1 at its rate, and
/// that the exclusive errors 0 and 1 never fire together.
fn assert_fault_rates(summary: &JitSampleSummary, shots: &[Vec<u8>], rates: [f64; 4]) {
    let gadgets: Vec<&[u8]> = shots.iter().flat_map(|shot| shot.chunks(4)).collect();
    assert!(gadgets.iter().all(|bits| bits[0] & bits[1] == 0));
    let count = gadgets.len() as f64;
    for (index, rate) in rates.into_iter().enumerate() {
        let fired = gadgets.iter().filter(|bits| bits[index] == 1).count() as f64;
        let tolerance = 5.0 * (count * rate * (1.0 - rate)).sqrt() + 0.5;
        assert!((fired - count * rate).abs() <= tolerance, "error {index}: {fired} of {count}");
    }
    let ones = shots.iter().flatten().filter(|&&bit| bit == 1).count();
    assert_eq!(summary.errors, ones as u64);
}

#[test]
fn linked_errors_are_exclusive_and_keep_their_probabilities() {
    let faulty = |modifier: Option<bin::ProbabilityModifier>| {
        with_program(
            (1..=2000)
                .map(|gid| jit::JitInstruction {
                    probability_modifier: modifier.clone(),
                    ..gadget(FAULTY, gid, &[])
                })
                .collect(),
        )
    };
    let (summary, shots) = sample(&faulty(None), &options(21, 1, 4));
    assert_fault_rates(&summary, &shots, [0.1, 0.3, 0.5, 1.0]);
    let modifier = bin::ProbabilityModifier {
        probabilities: vec![0.3, 0.1, 0.9, 1.0],
        sparse_indices: vec![2],
        sparse_probabilities: vec![0.25],
    };
    let (summary, shots) = sample(&faulty(Some(modifier)), &options(22, 1, 4));
    assert_fault_rates(&summary, &shots, [0.3, 0.1, 0.25, 1.0]);
}

#[test]
fn vanishing_error_probabilities_never_fire() {
    let mut library = with_program((1..=100).map(|gid| gadget(FAULTY, gid, &[])).collect());
    let faulty = gadget_type_mut(&mut library, FAULTY);
    faulty.errors = (0..4).map(|check| error(1e-300, vec![check])).collect();
    let (summary, _) = sample(&library, &options(3, 4, 2));
    assert_eq!(summary.errors, 0);
}

#[test]
fn malformed_probability_modifiers_are_rejected() {
    for (modifier, message) in [
        (
            bin::ProbabilityModifier {
                probabilities: vec![0.5, 0.5],
                ..Default::default()
            },
            "probability modifier for prepare_z has the wrong length",
        ),
        (
            bin::ProbabilityModifier {
                sparse_indices: vec![1],
                sparse_probabilities: vec![0.5],
                ..Default::default()
            },
            "sparse probability index out of range",
        ),
    ] {
        let library = with_program(vec![jit::JitInstruction {
            probability_modifier: Some(modifier),
            ..gadget(PREPARE, 1, &[])
        }]);
        let error = sample_error(&library);
        assert!(error.contains(message), "{error}");
    }
}

#[test]
fn remote_corrections_read_their_source_readouts() {
    let library = with_program(vec![
        gadget(PREPARE, 1, &[]),
        gadget(PREPARE, 2, &[]),
        referenced(gadget(MEASURE, 3, &[1]), 1),
        modified(gadget(IDLE, 4, &[2]), remote_correction(&[(3, 0)], matrix(2, 1, &[(0, 0)]))),
        asserting(gadget(MEASURE, 5, &[4]), vec![(vec![1.0], false)]),
    ]);
    let (summary, shots) = sample(&library, &options(4, 64, 3));
    assert_eq!(summary.readouts_per_shot, 2);
    assert!(shots.iter().all(|shot| shot[4..7] == shot[9..12]));
    assert!(both_values_occur(shots.iter().map(|shot| shot[4])));
}

#[test]
fn remote_readouts_are_retained_for_their_expected_references() {
    let reference = |gid: u64, source: u64, readout_index: u64| {
        modified(
            gadget(IDLE, gid, &[gid - 1]),
            remote_correction(&[(source, readout_index)], matrix(2, 1, &[(0, 0)])),
        )
    };
    let program = |references: u64, chain: Vec<jit::JitInstruction>| {
        let mut program = vec![
            gadget(PREPARE, 1, &[]),
            referenced(gadget(MEASURE, 2, &[1]), references),
            gadget(PREPARE, 3, &[]),
        ];
        program.extend(chain);
        program
    };
    let mut twice = program(2, vec![reference(4, 2, 0), reference(5, 2, 0)]);
    twice.push(asserting(gadget(MEASURE, 6, &[5]), vec![(vec![1.0], false)]));
    let (_, shots) = sample(&with_program(twice), &options(5, 16, 2));
    assert!(shots.iter().all(|shot| shot[11..] == [0, 0, 0]));
    for (library, message) in [
        (
            program(2, vec![reference(4, 2, 0), reference(5, 2, 0), reference(6, 2, 0)]),
            "remote readout source gid 2 is not retained",
        ),
        (program(1, vec![reference(4, 2, 1)]), "remote readout index is out of range"),
        (
            program(1, vec![reference(4, 1, 0)]),
            "remote readout source gid 1 is not retained",
        ),
        (
            program(0, vec![reference(4, 2, 0)]),
            "remote readout source gid 2 is not retained",
        ),
        (
            vec![
                referenced(gadget(PREPARE, 1, &[]), 1),
                gadget(PREPARE, 2, &[]),
                reference(3, 1, 0),
            ],
            "remote readout source gid 1 is not retained",
        ),
    ] {
        let error = sample_error(&with_program(library));
        assert!(error.contains(message), "{error}");
    }
}

fn wired(gtype: u64, gid: u64, inputs: &[(u64, u64)]) -> jit::JitInstruction {
    let mut instruction = gadget(gtype, gid, &[]);
    instruction.gadget.as_mut().unwrap().connectors = inputs
        .iter()
        .map(|&(source, port)| bin::gadget::Connector { gid: source, port })
        .collect();
    instruction
}

#[test]
fn gadgets_are_wired_by_gid_and_port() {
    let library = with_program(vec![
        wired(PREPARE, 10, &[]),
        wired(PREPARE, 20, &[]),
        wired(3, 30, &[(10, 0), (20, 0)]),
        wired(IDLE, 40, &[(30, 0)]),
        wired(IDLE, 50, &[(30, 1)]),
        asserting(wired(MEASURE, 60, &[(40, 0)]), vec![(vec![0.0], true)]),
        asserting(wired(MEASURE, 70, &[(50, 0)]), vec![(vec![1.0], false)]),
    ]);
    let (_, shots) = sample(&library, &options(3, 8, 2));
    let expected = [vec![0; 8], vec![1; 3], vec![0; 3]].concat();
    assert!(shots.iter().all(|shot| *shot == expected), "{shots:?}");
}

#[test]
fn gadgets_without_gids_are_numbered_by_program_position() {
    let library = with_program(vec![
        wired(PREPARE, 0, &[]),
        wired(IDLE, 0, &[(1, 0)]),
        asserting(wired(MEASURE, 0, &[(2, 0)]), vec![(vec![0.0], true)]),
    ]);
    let (_, shots) = sample(&library, &options(3, 4, 2));
    assert!(shots.iter().all(|shot| *shot == [0, 0, 0, 0, 1, 1, 1]), "{shots:?}");
}

#[test]
fn remote_corrections_read_readouts_after_the_first_of_a_later_gadget() {
    let mut library = with_program(vec![
        gadget(12, 1, &[]),
        referenced(gadget(12, 2, &[]), 1),
        gadget(PREPARE, 3, &[]),
        modified(gadget(IDLE, 4, &[3]), remote_correction(&[(2, 1)], matrix(2, 1, &[(0, 0)]))),
        asserting(gadget(MEASURE, 5, &[4]), vec![(vec![4.0], false)]),
    ]);
    library.gadget_types.push(jit::JitGadgetType {
        base: Some(bin::GadgetType {
            gtype: 12,
            name: "pair".into(),
            measurements: vec![gadget_type::Measurement::default(); 2],
            readouts: (0..2)
                .map(|index| gadget_type::Readout {
                    measurement_indices: vec![index],
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        }),
        ..Default::default()
    });
    let (_, shots) = sample(&library, &options(6, 64, 2));
    assert!(shots.iter().all(|shot| shot[8..] == [shot[3]; 3]));
    assert!(both_values_occur(shots.iter().map(|shot| shot[3])));
}

#[test]
fn assertions_wait_for_every_readout_they_read() {
    let mut program = vec![gadget(PREPARE, 1, &[])];
    program.extend((2..=201).map(|gid| gadget(IDLE, gid, &[gid - 1])));
    program.push(gadget(MEASURE, 202, &[201]));
    for pair in 0..70 {
        let gid = 203 + 2 * pair;
        program.push(gadget(PREPARE, gid, &[]));
        program.push(gadget(MEASURE, gid + 1, &[gid]));
    }
    program.push(gadget(PREPARE, 343, &[]));
    program.push(asserting(gadget(MEASURE, 344, &[343]), vec![(vec![0.0, 71.0], true)]));
    let (summary, shots) = sample(&with_program(program), &options(6, 24, 4));
    assert_eq!(summary.readouts_per_shot, 72);
    let first = 2 + 200 * 2;
    for shot in &shots {
        assert_eq!(shot[shot.len() - 3..], [1 ^ shot[first]; 3]);
    }
    assert!(both_values_occur(shots.iter().map(|shot| shot[first])));
}

#[test]
fn gadget_modifiers_change_the_pauli_frame() {
    let toggle = |rows, cols, entries: &[(u64, u64)]| bin::BitMatrixModifier {
        toggle: Some(matrix(rows, cols, entries)),
        overwrite: None,
    };
    let shifted = bin::GadgetModifier {
        correction_propagation_mod: Some(toggle(2, 3, &[(0, 2)])),
        ..Default::default()
    };
    let overwritten = bin::GadgetModifier {
        correction_propagation_mod: Some(bin::BitMatrixModifier {
            toggle: Some(matrix(2, 3, &[(0, 2)])),
            overwrite: Some(matrix(2, 3, &[(0, 0), (1, 1)])),
        }),
        ..Default::default()
    };
    let ignores_frame = bin::GadgetModifier {
        readout_propagation_mod: Some(bin::BitMatrixModifier {
            toggle: None,
            overwrite: Some(matrix(1, 3, &[])),
        }),
        ..Default::default()
    };
    let physical = bin::GadgetModifier {
        physical_correction_mod: Some(toggle(2, 2, &[(0, 1)])),
        ..Default::default()
    };
    for (idle_modifier, measure_modifier, idle_probability, expected) in [
        (shifted.clone(), bin::GadgetModifier::default(), 0.0, 1),
        (overwritten, bin::GadgetModifier::default(), 0.0, 0),
        (shifted, ignores_frame, 0.0, 0),
        (physical, bin::GadgetModifier::default(), 1.0, 1),
    ] {
        let mut library = with_program(vec![
            gadget(PREPARE, 1, &[]),
            with_probabilities(modified(gadget(IDLE, 2, &[1]), idle_modifier), &[idle_probability]),
            modified(
                asserting(gadget(MEASURE, 3, &[2]), vec![(vec![0.0], false)]),
                measure_modifier,
            ),
        ]);
        set_probability(&mut library, IDLE, 0.5);
        let (_, shots) = sample(&library, &options(8, 8, 2));
        assert!(shots.iter().all(|shot| shot[4..] == [expected; 3]), "{shots:?}");
    }
    // The correction reads the logical readout, which the second modifier makes the opposite of its measurement.
    for (readout_propagation_mod, flip) in [(None, 0), (Some(toggle(1, 3, &[(0, 2)])), 1)] {
        let library = with_program(vec![
            gadget(PREPARE, 1, &[]),
            modified(
                gadget(READOUT_IDLE, 2, &[1]),
                bin::GadgetModifier {
                    logical_correction_mod: Some(toggle(2, 1, &[(0, 0)])),
                    readout_propagation_mod,
                    ..Default::default()
                },
            ),
            asserting(gadget(MEASURE, 3, &[2]), vec![(vec![1.0], false)]),
        ]);
        let (_, shots) = sample(&library, &options(10, 32, 2));
        assert!(shots.iter().all(|shot| shot[3..] == [shot[2] ^ flip; 3]));
        assert!(both_values_occur(shots.iter().map(|shot| shot[2])));
    }
}

#[test]
fn programs_longer_than_the_dependency_window_are_written_in_order() {
    let length = WINDOW as u64 + 4000;
    let flips = |gid: u64| gid.is_multiple_of(7);
    let mut program = vec![gadget(PREPARE, 1, &[])];
    program.extend(
        (2..=length).map(|gid| with_probabilities(gadget(IDLE, gid, &[gid - 1]), &[if flips(gid) { 1.0 } else { 0.0 }])),
    );
    program.push(asserting(gadget(MEASURE, length + 1, &[length]), vec![(vec![0.0], true)]));
    let mut library = with_program(program);
    set_probability(&mut library, IDLE, 0.5);
    let (summary, shots) = sample(&library, &options(1, 2, 4));
    assert_eq!(summary.gadgets_per_shot, length + 1);
    let mut expected = vec![0, 0];
    for gid in 2..=length {
        expected.extend([0, u8::from(flips(gid))]);
    }
    expected.extend([1, 1, 1]);
    assert!(shots.iter().all(|shot| *shot == expected));
}

/// A program using every sampled feature, with noise.
fn mixed_library() -> jit::JitLibrary {
    let mut program = vec![gadget(PREPARE, 1, &[])];
    program.extend((2..=40).map(|gid| gadget(IDLE, gid, &[gid - 1])));
    program.push(referenced(gadget(MEASURE, 41, &[40]), 1));
    program.push(gadget(PREPARE, 42, &[]));
    program.push(modified(
        gadget(READOUT_IDLE, 43, &[42]),
        remote_correction(&[(41, 0)], matrix(2, 1, &[(0, 0)])),
    ));
    program.push(asserting(gadget(MEASURE, 44, &[43]), vec![(vec![0.0, 1.0, 2.0], true)]));
    program.extend((45..=80).map(|gid| gadget(FAULTY, gid, &[])));
    program.push(with_probabilities(gadget(FAULTY, 81, &[]), &[1.0, 0.125, 0.25, 0.5]));
    program.push(gadget(WIDE_PREPARE, 82, &[]));
    program.push(gadget(WIDE_MEASURE, 83, &[82]));
    program.extend((84..=90).map(|gid| gadget(TANGLED, gid, &[])));
    let mut library = with_program(program);
    set_probability(&mut library, PREPARE, 0.2);
    set_probability(&mut library, IDLE, 0.2);
    library
}

#[test]
fn samples_do_not_depend_on_the_thread_count() {
    let library = mixed_library();
    let (summary, reference) = sample_file(&library, "samples.b8", &options(17, 30, 1)).unwrap();
    assert!(summary.errors > 0);
    for threads in [2, 5] {
        assert_eq!(
            sample_file(&library, "samples.b8", &options(17, 30, threads)).unwrap().1,
            reference
        );
    }
    assert_ne!(sample_file(&library, "samples.b8", &options(18, 30, 2)).unwrap().1, reference);
}

#[cfg(feature = "simulator")]
#[test]
fn compressed_samples_do_not_depend_on_the_thread_count() {
    let library = mixed_library();
    let (_, reference) = sample_file(&library, "samples.b8", &options(17, 30, 1)).unwrap();
    let (summary, compressed) = sample_file(&library, "samples.b8.gz", &options(17, 30, 3)).unwrap();
    let mut decompressed = vec![];
    flate2::read::MultiGzDecoder::new(compressed.as_slice())
        .read_to_end(&mut decompressed)
        .unwrap();
    assert_eq!(decompressed, reference);
    assert_eq!(summary.bytes_written, reference.len() as u64);
    assert_eq!(summary.stored_bytes, compressed.len() as u64);
}

/// Samples of a seed are reproducible. Every error probability class is 0 or 1
/// (so no logarithm is evaluated) and member choices and coins only use exact
/// arithmetic, so the bytes are the same on every platform.
#[test]
fn samples_of_a_seed_are_reproducible() {
    let mut library = mixed_library();
    set_probability(&mut library, PREPARE, 1.0);
    set_probability(&mut library, IDLE, 1.0);
    gadget_type_mut(&mut library, FAULTY).errors = vec![
        error(1.0, vec![3]),
        link(error(0.25, vec![0]), 2.0),
        error(0.75, vec![1]),
        error(0.0, vec![2]),
    ];
    let hashes: Vec<u64> = [false, true]
        .into_iter()
        .map(|fixed_gauge| {
            let options = JitSampleOptions {
                fixed_gauge,
                ..options(12345, 6, 3)
            };
            fnv1a(&sample_file(&library, "samples.b8", &options).unwrap().1)
        })
        .collect();
    assert_eq!(hashes, [0x2616_3618_f007_f298, 0xbc53_f08d_d8f7_4c71]);
}

/// As above, for rare errors, whose distances take logarithms. The last bits of these, which depend on the platform,
/// matter for hardly any seed. Version 0.9.2 wrote the same samples.
#[test]
fn samples_of_rare_errors_are_those_of_earlier_versions() {
    let mut library = mixed_library();
    let mut errors = vec![];
    for block in 0..200 {
        errors.push(error(1e-3, vec![block % 4]));
        errors.push(error(if block % 2 == 0 { 2e-4 } else { 0.01 }, vec![(block + 1) % 4]));
        // One fault with 15 exclusive alternatives.
        for alternative in 0..15 {
            let error = error(0.01 / 15.0, vec![alternative % 4]);
            let next = errors.len() + 1;
            errors.push(if alternative < 14 { link(error, next as f64) } else { error });
        }
    }
    let modified = vec![0.002 / 15.0; errors.len()];
    gadget_type_mut(&mut library, FAULTY).errors = errors;
    for instruction in &mut library.program {
        if let Some(modifier) = &mut instruction.probability_modifier {
            modifier.probabilities.clone_from(&modified);
        }
    }
    let hash = fnv1a(&sample_file(&library, "samples.b8", &options(12345, 300, 3)).unwrap().1);
    assert_eq!(hash, 0x41e0_6b85_b455_8600);
}

/// As above: losses are certain or exclusive with certainty, and their errors are coins.
#[test]
fn losses_of_a_seed_are_reproducible() {
    let loss = |probability, source_errors, metadata| bin::gadget_type::loss_model::Loss {
        probability,
        source_errors,
        metadata,
        loss_measurements: vec![0],
        ..Default::default()
    };
    let gadget = simple_correlated_loss_gadget(
        vec![
            make_error(0.0, vec![1], None),
            make_error(0.0, vec![2], None),
            make_error(0.0, vec![1, 2], None),
        ],
        vec![
            loss(1.0, vec![0], None),
            loss(0.25, vec![1], meta_struct([(EXCLUSIVE_LINK_KEY, meta_num(2.0))])),
            loss(0.75, vec![2], None),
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
    let folder = tempfile::tempdir().unwrap();
    let loss_output = Some(folder.path().join("loss.b8"));
    let options = JitSampleOptions {
        loss_output,
        ..options(12345, 200, 1)
    };
    let (summary, samples) = sample_file(&library, "samples.b8", &options).unwrap();
    assert_eq!((summary.losses, summary.loss_measurements), (400, 200));
    assert_eq!(fnv1a(&samples), 0xfe08_266e_767d_0f2b);
}

#[test]
fn samples_of_independent_shots_differ() {
    let library = with_program(vec![gadget(WIDE_PREPARE, 1, &[])]);
    let (_, shots) = sample(&library, &options(0, 3, 1));
    assert_ne!(shots[0], shots[1]);
    assert_ne!(shots[1], shots[2]);
}

/// One gadget sampled by [`ShotState::process`].
#[derive(Debug, PartialEq, Eq)]
struct Processed {
    measured: Vec<u8>,
    /// `(virtual values, observables)` of each output port.
    outputs: Vec<(Vec<u8>, Vec<u8>)>,
    readouts: Vec<u8>,
}

fn pack(values: &[u8]) -> Vec<u64> {
    let mut words = vec![0; values.len().div_ceil(64)];
    for (index, _) in values.iter().enumerate().filter(|(_, value)| **value != 0) {
        linear::toggle(&mut words, index);
    }
    words
}

/// Sample one gadget of `gadget_type` with a fixed gauge. Input `i` is the
/// port `(virtual values, observables)` of gid `100 + i`, and its readouts
/// start at `first_readout`.
fn process_gadget(
    gadget_type: &jit::JitGadgetType,
    metadata: Option<prost_types::Struct>,
    inputs: &[(&[u8], &[u8])],
    first_readout: u64,
) -> Result<Processed> {
    let library = SamplerLibrary::new(std::slice::from_ref(gadget_type), &sampler_library().port_types)?;
    let base = gadget_type.base.as_ref().unwrap();
    let ports = PortStore::new();
    for (source, &(virtual_values, observables)) in (100..).zip(inputs) {
        let state = PortState {
            ptype: 1,
            bits: pack(&[virtual_values, observables].concat()),
            lost_qubits: vec![],
        };
        ports.insert((source, 0), state);
    }
    let readouts = ReadoutStore::new();
    let readout_count = base.readouts.len() as u64;
    readouts.reserve(first_readout + readout_count)?;
    let state = ShotState {
        library: &library,
        shot_seed: 0,
        fixed_gauge: true,
        ports: &ports,
        readouts: &readouts,
        emit_loss_mask: false,
        errors: std::sync::atomic::AtomicU64::new(0),
        losses: std::sync::atomic::AtomicU64::new(0),
        loss_measurements: std::sync::atomic::AtomicU64::new(0),
    };
    let mut instruction = gadget(base.gtype, 1, &(100..100 + inputs.len() as u64).collect::<Vec<_>>());
    instruction.gadget.as_mut().unwrap().metadata = metadata;
    let job = GadgetJob {
        bytes: instruction.encode_to_vec(),
        position: 0,
        gid: 1,
        first_readout,
        remote_readouts: vec![],
    };
    let mut scratch = Scratch::default();
    let bits = state.process(&job, &mut scratch)?;
    Ok(Processed {
        measured: (0..bits).map(|index| linear::bit(&scratch.state, index)).collect(),
        outputs: (0..base.outputs.len() as u64)
            .map(|port| {
                let state = ports.take((1, port)).unwrap();
                let shape = library.types[&base.gtype].outputs[port as usize];
                let bits = |range: std::ops::Range<usize>| range.map(|index| linear::bit(&state.bits, index)).collect();
                let stored = shape.stabilizers + shape.observables;
                (bits(0..shape.stabilizers), bits(shape.stabilizers..stored))
            })
            .collect(),
        readouts: (0..readout_count)
            .map(|readout| readouts.get(first_readout + readout))
            .collect(),
    })
}

fn process_type(name: &str, measurements: usize, readouts: &[u64], inputs: usize, outputs: usize) -> jit::JitGadgetType {
    jit::JitGadgetType {
        base: Some(bin::GadgetType {
            gtype: 20,
            name: name.into(),
            measurements: vec![gadget_type::Measurement::default(); measurements],
            readouts: readouts
                .iter()
                .map(|&measurement| gadget_type::Readout {
                    measurement_indices: vec![measurement],
                    ..Default::default()
                })
                .collect(),
            inputs: vec![port(1); inputs],
            outputs: vec![port(1); outputs],
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn certain_error(
    finished_checks: Vec<u64>,
    unfinished_checks: Vec<u64>,
    readout_flips: Vec<u64>,
    residual: Vec<u64>,
) -> jit_gadget_type::Error {
    jit_gadget_type::Error {
        base: Some(error_model_type::Error {
            probability: 1.0,
            readout_flips,
            residual,
            ..Default::default()
        }),
        finished_checks,
        unfinished_checks,
    }
}

#[test]
fn finished_checks_add_input_stabilizers_and_errors_modulo_two() {
    let parity = jit::JitGadgetType {
        finished_checks: vec![
            check(vec![incoming(0, 0), incoming(0, 1), local(0)]),
            flipped(check(vec![local(1)]), true),
        ],
        errors: vec![certain_error(vec![1], vec![], vec![], vec![])],
        ..process_type("parity", 2, &[], 1, 0)
    };
    let processed = process_gadget(&parity, None, &[(&[1, 1], &[0, 0])], 0).unwrap();
    assert_eq!(processed.measured, [0, 0]);
}

#[test]
fn errors_flip_unfinished_checks_readouts_and_residuals_modulo_two() {
    let flips = jit::JitGadgetType {
        unfinished_checks: vec![check(vec![]), check(vec![])],
        errors: vec![
            certain_error(vec![], vec![0], vec![0], vec![0]),
            certain_error(vec![], vec![0], vec![0], vec![0]),
            certain_error(vec![], vec![1], vec![1], vec![1]),
        ],
        ..process_type("flips", 2, &[0, 1], 0, 1)
    };
    assert_eq!(
        process_gadget(&flips, None, &[], 0).unwrap(),
        Processed {
            measured: vec![0, 1],
            outputs: vec![(vec![0, 1], vec![0, 1])],
            readouts: vec![0, 0],
        }
    );
}

#[test]
fn inverted_rotations_add_their_flips_to_the_errors() {
    use prost_types::{ListValue, Struct, Value, value::Kind};
    let value = |kind| Value { kind: Some(kind) };
    let list = |values| value(Kind::ListValue(ListValue { values }));
    let indices = |indices: &[f64]| list(indices.iter().map(|&index| value(Kind::NumberValue(index))).collect());
    let object = |fields: Vec<(&str, Value)>| Struct {
        fields: fields.into_iter().map(|(key, value)| (key.to_string(), value)).collect(),
    };
    let rotation = |flips: &[f64]| {
        value(Kind::StructValue(object(vec![
            ("finished", indices(flips)),
            ("unfinished", indices(flips)),
            ("readouts", indices(flips)),
            ("residual", indices(flips)),
            ("branches", indices(&[])),
            ("parity", value(Kind::BoolValue(true))),
        ])))
    };
    let mut error = certain_error(vec![0], vec![0], vec![0], vec![0]);
    error.base.as_mut().unwrap().metadata = Some(object(vec![("inverted_rotations", indices(&[1.0]))]));
    let mut inverted = jit::JitGadgetType {
        finished_checks: vec![check(vec![local(0)]), check(vec![local(1)])],
        unfinished_checks: vec![check(vec![]), check(vec![])],
        errors: vec![error],
        ..process_type("inverted", 4, &[2, 3], 0, 1)
    };
    let base = inverted.base.as_mut().unwrap();
    base.metadata = Some(object(vec![(
        "proxy_rotations",
        list(vec![rotation(&[0.0]), rotation(&[1.0])]),
    )]));
    let processed = process_gadget(&inverted, None, &[], 0).unwrap();
    assert_eq!(processed.measured, [1, 1, 1, 1]);
    assert_eq!(processed.outputs, [(vec![1, 1], vec![1, 1])]);

    inverted.base.as_mut().unwrap().metadata = Some(object(vec![("proxy_rotations", list(vec![rotation(&[2.0]); 2]))]));
    let error = process_gadget(&inverted, None, &[], 0).err().unwrap().to_string();
    assert!(
        error.contains("gadget type 20 (inverted): a rotation refers to a missing check"),
        "{error}"
    );
}

#[test]
fn readout_constraints_add_values_flips_and_propagated_observables() {
    let mut readouts = jit::JitGadgetType {
        errors: vec![certain_error(vec![], vec![], vec![0], vec![])],
        ..process_type("readouts", 2, &[0, 1], 1, 0)
    };
    readouts.base.as_mut().unwrap().readout_propagation = Some(matrix(2, 3, &[(1, 2)]));
    let asserted = assertion_struct(vec![(vec![5.0], true), (vec![6.0], true)]);
    assert_eq!(
        process_gadget(&readouts, Some(asserted), &[(&[0, 0], &[0, 0])], 5).unwrap(),
        Processed {
            measured: vec![0, 0],
            outputs: vec![],
            readouts: vec![1, 1],
        }
    );
}

#[test]
fn each_output_port_gets_its_own_checks_and_observables() {
    let mut fan_out = jit::JitGadgetType {
        finished_checks: vec![flipped(check(vec![local(0)]), true), flipped(check(vec![local(1)]), true)],
        unfinished_checks: vec![
            check(vec![local(0), local(1)]),
            check(vec![incoming(0, 0), incoming(0, 1)]),
            flipped(check(vec![]), true),
            flipped(check(vec![]), true),
        ],
        errors: vec![certain_error(vec![], vec![], vec![], vec![2])],
        ..process_type("fan_out", 2, &[], 1, 2)
    };
    fan_out.base.as_mut().unwrap().correction_propagation = Some(matrix(4, 3, &[(2, 2), (3, 2)]));
    assert_eq!(
        process_gadget(&fan_out, None, &[(&[1, 1], &[0, 0])], 0).unwrap(),
        Processed {
            measured: vec![1, 1],
            outputs: vec![(vec![0, 0], vec![0, 0]), (vec![1, 1], vec![0, 1])],
            readouts: vec![],
        }
    );
}

#[test]
fn solved_measurements_add_constraints_modulo_two() {
    let eliminated = jit::JitGadgetType {
        finished_checks: vec![
            flipped(check(vec![local(0), local(1)]), true),
            flipped(check(vec![local(1)]), true),
        ],
        ..process_type("eliminated", 2, &[], 0, 0)
    };
    assert_eq!(process_gadget(&eliminated, None, &[], 0).unwrap().measured, [0, 1]);
    let redundant = jit::JitGadgetType {
        finished_checks: vec![flipped(check(vec![local(0)]), true), flipped(check(vec![local(0)]), true)],
        ..process_type("redundant", 1, &[], 0, 0)
    };
    assert_eq!(process_gadget(&redundant, None, &[], 0).unwrap().measured, [1]);
}

fn dispatcher(position: u64, outputs: &[((u64, u64), u64)]) -> Dispatcher {
    Dispatcher {
        outputs: outputs.iter().copied().collect(),
        retained: HashMap::new(),
        position,
        readouts: 0,
        prerequisites: vec![],
        remote_readouts: vec![],
        ready: vec![],
    }
}

/// Run `body` with a schedule whose gadgets before `written` are written.
fn with_schedule<T>(written: u64, failed: bool, body: impl FnOnce(&Schedule) -> T) -> T {
    let library = sampler_library();
    let library = SamplerLibrary::new(&library.gadget_types, &library.port_types).unwrap();
    let ports = PortStore::new();
    let readouts = ReadoutStore::new();
    let state = ShotState {
        library: &library,
        shot_seed: 0,
        fixed_gauge: false,
        ports: &ports,
        readouts: &readouts,
        emit_loss_mask: false,
        errors: std::sync::atomic::AtomicU64::new(0),
        losses: std::sync::atomic::AtomicU64::new(0),
        loss_measurements: std::sync::atomic::AtomicU64::new(0),
    };
    let slots: Vec<Slot> = (0..WINDOW).map(|_| Slot::default()).collect();
    let schedule = Schedule {
        state: &state,
        slots: &slots,
        written: std::sync::atomic::AtomicU64::new(written),
        awaited: std::sync::atomic::AtomicU64::new(u64::MAX),
        needed: std::sync::atomic::AtomicU64::new(0),
        failed: std::sync::atomic::AtomicBool::new(failed),
        error: std::sync::Mutex::new(None),
        writer: std::thread::current(),
    };
    body(&schedule)
}

fn batch_of(instruction: &jit::JitInstruction) -> Batch {
    let data = instruction.encode_to_vec();
    let (mut connectors, mut remote_readouts) = (vec![], vec![]);
    Batch {
        headers: vec![scan_header(&data, &mut connectors, &mut remote_readouts).unwrap()],
        ends: vec![data.len()],
        data,
        connectors,
        remote_readouts,
    }
}

/// Dispatch `instruction` once gadgets before `written` are written, and
/// return whether it was dispatched and the gadgets waiting for gadget `written`.
fn dispatch_after(
    dispatcher: &mut Dispatcher,
    instruction: &jit::JitInstruction,
    written: u64,
    failed: bool,
) -> (bool, Vec<u64>) {
    let batch = batch_of(instruction);
    with_schedule(written, failed, |schedule| {
        let dispatched = rayon::in_place_scope_fifo(|scope| dispatcher.dispatch(schedule, scope, &batch, 0)).unwrap();
        let dependents = std::mem::take(&mut schedule.slot(written).state.lock().unwrap().dependents);
        (dispatched, dependents)
    })
}

#[test]
fn writing_the_awaited_gadget_unparks_the_dispatcher() {
    with_schedule(0, false, |schedule| {
        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::scope(|threads| {
            let waiter = threads.spawn(move || sender.send(schedule.wait_written(2, || {})).unwrap());
            let dispatcher = waiter.thread().clone();
            schedule.record_written(1, &dispatcher);
            std::thread::sleep(std::time::Duration::from_millis(50));
            schedule.record_written(2, &dispatcher);
            let woken = receiver.recv_timeout(std::time::Duration::from_secs(5));
            schedule.failed.store(true, std::sync::atomic::Ordering::Release);
            dispatcher.unpark();
            assert_eq!(woken, Ok(true), "the dispatcher stayed parked after its gadget was written");
        });
    });
}

/// Finish gadget `position`, as a worker does.
fn finish(schedule: &Schedule, position: u64) {
    let mut state = schedule.slot(position).state.lock().unwrap();
    state.position = position;
    schedule.mark_ready(&mut state, position);
}

/// Run `body` while the writer waits to write gadget 0. The receiver reports when it stops waiting.
fn while_the_writer_waits(body: impl FnOnce(&Schedule, &std::sync::mpsc::Receiver<()>) + Send) {
    with_schedule(0, false, |schedule| {
        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::scope(|threads| {
            threads.spawn(move || {
                let body = std::panic::AssertUnwindSafe(|| body(schedule, &receiver));
                let outcome = std::panic::catch_unwind(body);
                schedule.failed.store(true, std::sync::atomic::Ordering::Release);
                schedule.writer.unpark();
                outcome.unwrap_or_else(|panic| std::panic::resume_unwind(panic));
            });
            schedule.wait_ready(0, || schedule.failed());
            sender.send(()).unwrap();
        });
    });
}

const STILL_WAITING: std::time::Duration = std::time::Duration::from_millis(50);
const WOKEN: std::time::Duration = std::time::Duration::from_secs(5);

#[test]
fn only_the_gadget_that_a_slot_holds_is_ready() {
    with_schedule(0, false, |schedule| {
        finish(schedule, 5);
        assert!(schedule.is_ready(5) && !schedule.is_ready(5 + WINDOW as u64));
        schedule.slot(5).state.lock().unwrap().ready = false;
        assert!(!schedule.is_ready(5));
    });
}

#[test]
fn the_writer_waits_for_a_batch_of_gadgets() {
    while_the_writer_waits(|schedule, woken| {
        (0..WAKE_BATCH - 1).for_each(|position| finish(schedule, position));
        assert!(
            woken.recv_timeout(STILL_WAITING).is_err(),
            "the writer woke before the batch was ready"
        );
        finish(schedule, WAKE_BATCH - 1);
        assert!(
            woken.recv_timeout(WOKEN).is_ok(),
            "the writer stayed parked after the batch was ready"
        );
    });
}

#[test]
fn the_writer_wakes_for_an_earlier_gadget_that_finishes_last() {
    with_schedule(0, false, |schedule| {
        finish(schedule, WAKE_BATCH - 1);
        std::thread::scope(|threads| {
            threads.spawn(|| {
                std::thread::sleep(STILL_WAITING);
                finish(schedule, 0);
            });
            let start = std::time::Instant::now();
            schedule.wait_ready(0, || start.elapsed() > WOKEN);
            assert!(schedule.is_ready(0), "the writer returned before its next gadget was ready");
        });
    });
}

#[test]
fn a_waiting_dispatcher_shortens_the_batch_of_the_writer() {
    while_the_writer_waits(|schedule, woken| {
        (0..3).for_each(|position| finish(schedule, position));
        assert!(
            woken.recv_timeout(STILL_WAITING).is_err(),
            "the writer woke before the batch was ready"
        );
        std::thread::scope(|threads| {
            let dispatcher = threads.spawn(|| schedule.wait_written(3, || {}));
            assert!(
                woken.recv_timeout(WOKEN).is_ok(),
                "the writer and the dispatcher wait for each other"
            );
            schedule.record_written(3, dispatcher.thread());
            assert!(dispatcher.join().unwrap());
        });
        assert_eq!(schedule.awaited.load(std::sync::atomic::Ordering::SeqCst), u64::MAX);
    });
}

#[test]
fn dispatch_waits_until_the_slot_it_reuses_is_written() {
    let window = WINDOW as u64;
    let prepare = gadget(PREPARE, 1, &[]);
    assert!(dispatch_after(&mut dispatcher(window - 1, &[]), &prepare, 0, true).0);
    assert!(!dispatch_after(&mut dispatcher(window, &[]), &prepare, 0, true).0);
    assert!(dispatch_after(&mut dispatcher(window, &[]), &prepare, 1, true).0);
    // If it has to wait, it waits for a batch of slots.
    let batch = batch_of(&prepare);
    with_schedule(0, true, |schedule| {
        let mut dispatcher = dispatcher(window + 2, &[]);
        rayon::in_place_scope_fifo(|scope| dispatcher.dispatch(schedule, scope, &batch, 0)).unwrap();
        let awaited = schedule.awaited.load(std::sync::atomic::Ordering::SeqCst);
        assert_eq!(awaited, 3 + WAKE_BATCH);
    });
}

#[test]
fn packed_coins_are_those_of_single_flips() {
    let coins = |fixed_gauge| Coins {
        rng: None,
        seed: 7,
        fixed_gauge,
        word: 0,
        remaining: 0,
    };
    for before in [0, 1, 5, 63, 64, 100] {
        for count in [0, 1, 27, 59, 60, 64, 100, 200] {
            let (mut single, mut packed) = (coins(false), coins(false));
            (0..before).for_each(|_| assert_eq!(single.flip(), packed.flip()));
            let mut words = vec![0; 4];
            packed.fill(count, &mut words);
            let expected: Vec<u8> = (0..256).map(|index| if index < count { single.flip() } else { 0 }).collect();
            assert_eq!((0..256).map(|index| linear::bit(&words, index)).collect::<Vec<_>>(), expected);
            assert_eq!(single.flip(), packed.flip());
        }
    }
    let mut words = vec![0; 4];
    coins(true).fill(200, &mut words);
    assert_eq!(words, [0; 4]);
}

#[test]
fn dispatched_gadgets_wait_only_for_unwritten_producers() {
    let idle = gadget(IDLE, 6, &[50]);
    let mut waiting = dispatcher(5, &[((50, 0), 3)]);
    assert_eq!(dispatch_after(&mut waiting, &idle, 3, false), (true, vec![5]));
    assert!(waiting.ready.is_empty());
    let mut ready = dispatcher(5, &[((50, 0), 2)]);
    assert_eq!(dispatch_after(&mut ready, &idle, 3, false), (true, vec![]));
    assert_eq!(ready.ready, [5]);
}

#[test]
fn malformed_libraries_are_rejected() {
    use prost_types::value::Kind;
    type Edit = Box<dyn Fn(&mut jit::JitLibrary)>;
    let edit_type = |gtype: u64, edit: fn(&mut jit::JitGadgetType)| -> Edit {
        Box::new(move |library| edit(gadget_type_mut(library, gtype)))
    };
    let edit_base = |gtype: u64, edit: fn(&mut bin::GadgetType)| -> Edit {
        Box::new(move |library| edit(gadget_type_mut(library, gtype).base.as_mut().unwrap()))
    };
    let set_link = |gtype: u64, index: usize, target: prost_types::value::Kind| -> Edit {
        Box::new(move |library| {
            let errors = &mut gadget_type_mut(library, gtype).errors;
            errors[index] = linked_to(errors[index].clone(), target.clone());
        })
    };
    let cases: Vec<(Edit, &str)> = vec![
        (
            Box::new(|library| library.port_types[0].base = None),
            "port type without base",
        ),
        (
            Box::new(|library| library.gadget_types.push(jit::JitGadgetType::default())),
            "gadget type without base",
        ),
        (edit_base(IDLE, |base| base.inputs[0].ptype = 99), "unknown port type 99"),
        (
            edit_type(IDLE, |idle| idle.finished_checks[0].measurements[0] = incoming(1, 0)),
            "check refers to missing input port 1",
        ),
        (
            edit_type(3, |cnot| cnot.finished_checks.push(check(vec![incoming(0, 2)]))),
            "check refers to a missing input stabilizer",
        ),
        (
            edit_type(IDLE, |idle| idle.finished_checks[0].measurements[1] = local(2)),
            "check refers to a missing measurement",
        ),
        (
            edit_type(IDLE, |idle| {
                idle.unfinished_checks.pop();
            }),
            "unfinished checks do not match output stabilizers",
        ),
        (
            edit_base(MEASURE, |measure| measure.readouts[0].measurement_indices = vec![3]),
            "readout refers to a missing measurement",
        ),
        (
            edit_base(PREPARE, |prepare| prepare.correction_propagation = Some(matrix(3, 1, &[]))),
            "correction_propagation is 3x1, expected 2x1",
        ),
        (
            edit_base(PREPARE, |prepare| prepare.correction_propagation = Some(matrix(2, 0, &[]))),
            "correction_propagation is 2x0, expected 2x1",
        ),
        (
            edit_base(PREPARE, |prepare| prepare.correction_propagation = Some(matrix(0, 1, &[]))),
            "correction_propagation is 0x1, expected 2x1",
        ),
        (
            edit_base(MEASURE, |measure| {
                measure.readout_propagation = Some(util::BitMatrix {
                    j: vec![],
                    ..matrix(1, 3, &[(0, 0)])
                });
            }),
            "sparse bit matrix has mismatched coordinates",
        ),
        (
            edit_base(MEASURE, |measure| measure.readout_propagation = Some(matrix(1, 3, &[(1, 0)]))),
            "sparse bit matrix entry is out of range",
        ),
        (
            edit_base(MEASURE, |measure| measure.readout_propagation = Some(matrix(1, 3, &[(0, 3)]))),
            "sparse bit matrix entry is out of range",
        ),
        (
            edit_base(MEASURE, |measure| measure.logical_correction = Some(matrix(1, 1, &[]))),
            "logical_correction is 1x1, expected 0x1",
        ),
        (
            edit_base(IDLE, |idle| idle.physical_correction = Some(matrix(2, 3, &[]))),
            "physical_correction is 2x3, expected 2x2",
        ),
        (
            edit_type(PREPARE, |prepare| prepare.errors[0].finished_checks = vec![2]),
            "error 0 refers to a missing check, readout, or observable",
        ),
        (
            edit_type(PREPARE, |prepare| prepare.errors[0].unfinished_checks = vec![2]),
            "error 0 refers to a missing check, readout, or observable",
        ),
        (
            edit_type(PREPARE, |prepare| {
                prepare.errors[0].base.as_mut().unwrap().readout_flips = vec![0]
            }),
            "error 0 refers to a missing check, readout, or observable",
        ),
        (
            edit_type(PREPARE, |prepare| prepare.errors[0].base.as_mut().unwrap().residual = vec![2]),
            "error 0 refers to a missing check, readout, or observable",
        ),
        (
            edit_type(PREPARE, |prepare| prepare.errors[0].base.as_mut().unwrap().probability = -0.1),
            "error 0 has probability -0.1 outside [0, 1]",
        ),
        (
            edit_type(PREPARE, |prepare| prepare.errors[0].base.as_mut().unwrap().probability = 1.5),
            "error 0 has probability 1.5 outside [0, 1]",
        ),
        (
            set_link(FAULTY, 0, Kind::StringValue("1".into())),
            "error 0 has an invalid \"co\" link",
        ),
        (set_link(FAULTY, 0, Kind::NumberValue(1.5)), "error 0 must link forward"),
        (set_link(FAULTY, 1, Kind::NumberValue(1.0)), "error 1 must link forward"),
        (set_link(FAULTY, 1, Kind::NumberValue(0.0)), "error 1 must link forward"),
        (set_link(FAULTY, 2, Kind::NumberValue(4.0)), "error 2 must link forward"),
        (
            Box::new(move |library| {
                set_link(FAULTY, 0, Kind::NumberValue(2.0))(library);
                set_link(FAULTY, 1, Kind::NumberValue(2.0))(library);
            }),
            "error 2 is linked from more than one entry",
        ),
        (
            edit_type(FAULTY, |faulty| {
                faulty.errors[0].base.as_mut().unwrap().probability = 0.6;
                faulty.errors[1].base.as_mut().unwrap().probability = 0.6;
            }),
            "exclusive chain starting at error 0 has total probability",
        ),
        (
            Box::new(|library| {
                let idle = gadget_type_mut(library, IDLE).clone();
                library.gadget_types.push(idle);
            }),
            "duplicate gadget type 5",
        ),
    ];
    for (edit, message) in cases {
        let mut library = sampler_library();
        edit(&mut library);
        let error = sample_error(&library);
        assert!(error.contains(message), "expected {message:?}, got {error:?}");
    }
}

#[test]
fn empty_and_exactly_full_probability_libraries_are_accepted() {
    let mut library = with_program(vec![gadget(PREPARE, 1, &[]), gadget(FAULTY, 2, &[])]);
    gadget_type_mut(&mut library, PREPARE)
        .base
        .as_mut()
        .unwrap()
        .correction_propagation = Some(matrix(0, 0, &[]));
    let faulty = gadget_type_mut(&mut library, FAULTY);
    faulty.errors[0].base.as_mut().unwrap().probability = 0.25;
    faulty.errors[1].base.as_mut().unwrap().probability = 0.75;
    faulty.errors[2].base.as_mut().unwrap().probability = 1.0;
    let (summary, _) = sample(&library, &options(1, 4, 1));
    assert_eq!(summary.errors, 4 * 3);
}

#[test]
fn malformed_programs_are_rejected() {
    let mut contradiction = sampler_library();
    contradiction.gadget_types.push(jit::JitGadgetType {
        base: Some(bin::GadgetType {
            gtype: 12,
            name: "contradiction".into(),
            measurements: vec![gadget_type::Measurement::default()],
            ..Default::default()
        }),
        finished_checks: vec![check(vec![local(0)]), flipped(check(vec![local(0)]), true)],
        ..Default::default()
    });
    contradiction.program = vec![gadget(12, 1, &[])];
    let overwritten = bin::GadgetModifier {
        correction_propagation_mod: Some(bin::BitMatrixModifier {
            toggle: None,
            overwrite: Some(matrix(1, 1, &[])),
        }),
        ..Default::default()
    };
    let toggled = bin::GadgetModifier {
        correction_propagation_mod: Some(bin::BitMatrixModifier {
            toggle: Some(matrix(2, 3, &[(5, 0)])),
            overwrite: None,
        }),
        ..Default::default()
    };
    for (library, message) in [
        (with_program(vec![gadget(99, 1, &[])]), "gid 1 uses unknown gadget type 99"),
        (
            with_program(vec![jit::JitInstruction::default()]),
            "JIT instruction without gadget",
        ),
        (
            with_program(vec![gadget(IDLE, 1, &[])]),
            "gid 1 (idle): connector count differs from input ports",
        ),
        (
            with_program(vec![gadget(PREPARE, 1, &[]), gadget(IDLE, 2, &[1]), gadget(IDLE, 3, &[1])]),
            "gid 3 (idle): input gid 1 port 0 is unknown or already consumed",
        ),
        (
            with_program(vec![gadget(WIDE_PREPARE, 1, &[]), gadget(IDLE, 2, &[1])]),
            "connected port types differ from the gadget's input ports",
        ),
        (
            contradiction,
            "gid 1 (contradiction): redundant checks or readouts cannot satisfy",
        ),
        (
            with_program(vec![
                gadget(PREPARE, 1, &[]),
                referenced(gadget(MEASURE, 2, &[1]), 1),
                gadget(PREPARE, 3, &[]),
                modified(gadget(IDLE, 4, &[3]), remote_correction(&[(2, 0)], matrix(3, 1, &[]))),
            ]),
            "remote correction is 3x1, expected 2x1",
        ),
        (
            with_program(vec![gadget(PREPARE, 1, &[]), modified(gadget(IDLE, 2, &[1]), overwritten)]),
            "overwritten matrix is 1x1, expected 2x3",
        ),
        (
            with_program(vec![gadget(PREPARE, 1, &[]), modified(gadget(IDLE, 2, &[1]), toggled)]),
            "sparse bit matrix entry is out of range",
        ),
        (
            with_program(vec![
                gadget(PREPARE, 1, &[]),
                asserting(gadget(MEASURE, 2, &[1]), vec![(vec![], true)]),
            ]),
            "the PROGRAM assertions contradict each other",
        ),
    ] {
        let error = sample_error(&library);
        assert!(error.contains(message), "expected {message:?}, got {error:?}");
    }
}

#[test]
fn headers_skip_fixed_width_fields_and_find_assertions() {
    let mut gadget_bytes = vec![0x08, 0x04];
    gadget_bytes.extend([0x49, 1, 2, 3, 4, 5, 6, 7, 8]);
    gadget_bytes.extend([0x55, 1, 2, 3, 4]);
    gadget_bytes.extend([0x28, 0x07, 0x38, 0x02]);
    let mut instruction = vec![0x0a, u8::try_from(gadget_bytes.len()).unwrap()];
    instruction.extend(&gadget_bytes);
    let (mut connectors, mut remote_readouts) = (vec![], vec![]);
    let header = scan_header(&instruction, &mut connectors, &mut remote_readouts).unwrap();
    assert_eq!((header.gtype, header.gid, header.expected_remote_references), (4, 7, 2));
    assert!(!header.asserts);

    let asserted = asserting(gadget(MEASURE, 3, &[1]), vec![(vec![0.0], true)]).encode_to_vec();
    assert!(scan_header(&asserted, &mut connectors, &mut remote_readouts).unwrap().asserts);
    assert_eq!(connectors, vec![(1, 0)]);
    let mut other_key = gadget(MEASURE, 3, &[1]);
    other_key.gadget.as_mut().unwrap().metadata = Some(prost_types::Struct {
        fields: [("label".to_string(), prost_types::Value::default())].into_iter().collect(),
    });
    assert!(
        !scan_header(&other_key.encode_to_vec(), &mut connectors, &mut remote_readouts)
            .unwrap()
            .asserts
    );

    for (bytes, message) in [
        (vec![0x0a, 0x05, 0x49, 1, 2, 3, 4], "truncated"),
        (vec![0x0a, 0x03, 0x49, 1, 2], "truncated"),
        (vec![0x0a, 0x03, 0x55, 1, 2], "truncated"),
        (vec![0x0a, 0x05], "truncated"),
        (vec![0x0b], "unsupported protobuf wire type 3"),
        (vec![0xff; 11], "varint is too long"),
        (vec![0x08, 0x01], "JIT instruction without gadget"),
    ] {
        let error = scan_header(&bytes, &mut connectors, &mut remote_readouts)
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains(message), "{bytes:?}: {error}");
    }
}

#[test]
fn library_types_are_read_without_the_program() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("library.deq.jit");
    let library = with_program(vec![gadget(PREPARE, 1, &[])]);
    std::fs::write(&path, library.encode_to_vec()).unwrap();
    let types = read_library_types(&path).unwrap();
    assert_eq!(types.gadget_types, library.gadget_types);
    assert_eq!(types.port_types, library.port_types);
    assert!(types.program.is_empty());
}

#[test]
fn summaries_and_errors_are_reported() {
    let summary = JitSampleSummary {
        shots: 1,
        gadgets_per_shot: 2,
        measurements_per_shot: 3,
        readouts_per_shot: 4,
        errors: 5,
        losses: 8,
        loss_measurements: 9,
        bytes_written: 6,
        stored_bytes: 7,
    };
    assert_eq!(
        summary.to_json(8),
        serde_json::json!({
            "seed": 8,
            "shots": 1,
            "gadgets_per_shot": 2,
            "measurements_per_shot": 3,
            "readouts_per_shot": 4,
            "errors": 5,
            "losses": 8,
            "loss_measurements": 9,
            "bytes_written": 6,
            "stored_bytes": 7,
        })
    );
    assert_eq!(
        JitSampleError::from(std::io::Error::other("disk")).to_string(),
        "I/O error: disk"
    );
    let decode = JitSampleError::from(jit::JitLibrary::decode(&[0xff_u8][..]).unwrap_err());
    assert!(decode.to_string().starts_with("invalid .deq.jit protobuf: "), "{decode}");
    assert_eq!(JitSampleError::Invalid("bad".into()).to_string(), "bad");
}

#[cfg(feature = "python_binding")]
#[test]
fn python_binding_returns_the_summary_and_its_seed() {
    let directory = tempfile::tempdir().unwrap();
    let input = directory.path().join("program.deq.jit");
    std::fs::write(
        &input,
        with_program(vec![gadget(PREPARE, 1, &[]), gadget(MEASURE, 2, &[1])]).encode_to_vec(),
    )
    .unwrap();
    let output = directory.path().join("samples.b8");
    let summary =
        pyo3::Python::attach(|py| py_sample_jit(py, input.clone(), output.clone(), Some(7), 3, true, 1, None)).unwrap();
    let reference = directory.path().join("reference.b8");
    let options = JitSampleOptions {
        seed: 7,
        shots: 3,
        fixed_gauge: true,
        threads: 1,
        loss_output: None,
    };
    let expected = sample_jit_file(&input, &reference, &options).unwrap().to_json(7);
    assert_eq!(serde_json::to_value(&summary).unwrap(), expected);
    assert_eq!(std::fs::read(&output).unwrap(), std::fs::read(&reference).unwrap());
    let error =
        pyo3::Python::attach(|py| py_sample_jit(py, directory.path().join("missing"), output, None, 1, false, 0, None))
            .unwrap_err();
    assert!(error.to_string().contains("I/O error"), "{error}");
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
                metadata: meta_struct([("co_pauli", meta_num(1.0)), ("co_skip", meta_list([2.0, 3.0]))]),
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
                    metadata: meta_struct([("co_pauli", meta_num(0.0))]),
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
                        metadata: meta_struct([("co_pauli", meta_num(0.0))]),
                        ..Default::default()
                    },
                    bin::gadget_type::loss_model::Loss {
                        probability: 0.2,
                        metadata: meta_struct([("co_pauli", meta_num(0.0))]),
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
                    metadata: meta_struct([("co_skip", meta_num(0.0))]),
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
        let err = TypePlan::new(&gadget, &HashMap::new(), &mut HashMap::new(), &mut HashMap::new())
            .err()
            .expect(label);
        assert!(err.to_string().contains(expected), "{label}: {err}");
    }
}

/// A loss passes through nodes in several words of the sets that the sampler keeps, and a second one on its way has no effect.
#[test]
fn a_loss_reaches_every_node_after_it() {
    let folder = tempfile::tempdir().unwrap();
    let last = 149;
    let losses = (0..=last)
        .map(|k| bin::gadget_type::loss_model::Loss {
            probability: f64::from(u8::from(k == 0 || k == 70)),
            source_errors: if k == 70 { vec![0] } else { vec![] },
            continuation_errors: if k == last { vec![1] } else { vec![] },
            child_losses: (k + 1..=last).take(1).collect(),
            loss_measurements: if k == last { vec![2] } else { vec![] },
            ..Default::default()
        })
        .collect();
    let gadget = simple_correlated_loss_gadget(vec![make_error(0.0, vec![0], None), make_error(0.0, vec![1], None)], losses);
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
    let options = JitSampleOptions {
        seed: 7,
        shots: 1000,
        fixed_gauge: true,
        threads: 1,
        loss_output: Some(folder.path().join("loss.b8")),
    };
    let (summary, shots) = sample(&library, &options);
    assert_eq!((summary.losses, summary.loss_measurements), (1000, 1000));
    assert!(shots.iter().all(|shot| shot[0] == 0 && shot[2] == 0), "of the second loss");
    let flips = shots.iter().filter(|shot| shot[1] != 0).count();
    assert!((400..600).contains(&flips), "{flips}");
}

fn one_loss(probability: f64) -> Vec<bin::gadget_type::loss_model::Loss> {
    vec![bin::gadget_type::loss_model::Loss {
        probability,
        loss_measurements: vec![0],
        ..Default::default()
    }]
}

#[test]
fn a_program_that_can_lose_qubits_needs_a_file_for_the_loss_mask() {
    let lossy = simple_correlated_loss_gadget(vec![], one_loss(1e-9));
    let mut lossless = simple_correlated_loss_gadget(vec![], one_loss(0.0));
    let base = lossless.base.as_mut().unwrap();
    (base.gtype, base.name) = (2, "Lossless".into());
    let folder = tempfile::tempdir().unwrap();
    let (input, output) = (folder.path().join("program.deq.jit"), folder.path().join("samples.b8"));
    for (gtypes, message) in [(vec![2, 2, 1], Some("gadget Corr can lose qubits")), (vec![2, 2], None)] {
        let library = jit::JitLibrary {
            gadget_types: vec![lossy.clone(), lossless.clone()],
            program: (1..).zip(gtypes).map(|(gid, gtype)| gadget(gtype, gid, &[])).collect(),
            ..Default::default()
        };
        std::fs::write(&input, library.encode_to_vec()).unwrap();
        // The losses are far too rare to happen.
        let result = sample_jit_file(&input, &output, &options(1, 1, 1));
        assert_eq!(result.as_ref().is_err(), message.is_some());
        if let Some(message) = message {
            let error = result.unwrap_err().to_string();
            assert!(error.contains(message) && error.contains("--loss-b8"), "{error}");
            assert!(!output.exists(), "rejected before sampling");
            let loss_output = Some(folder.path().join("loss.b8"));
            let options = JitSampleOptions {
                loss_output,
                ..options(1, 1, 1)
            };
            sample_jit_file(&input, &output, &options).unwrap();

            let samples = std::fs::read(&output).unwrap();
            let aliases = [folder.path().join("samples.b8"), folder.path().join(".").join("samples.b8")];
            for loss_output in aliases.map(Some) {
                let options = JitSampleOptions { loss_output, ..options };
                let error = sample_jit_file(&input, &output, &options).unwrap_err().to_string();
                assert!(error.contains("need different files"), "{error}");
            }
            assert_eq!(std::fs::read(&output).unwrap(), samples);
        }
    }
}

#[test]
fn paths_of_one_file_are_recognized() {
    let folder = tempfile::tempdir().unwrap();
    let [new, other] = ["new.b8", "other.b8"].map(|name| folder.path().join(name));
    std::fs::create_dir(folder.path().join("inner")).unwrap();
    let detour = folder.path().join("inner/../new.b8");
    assert!(is_same_path(&new, &detour) && !is_same_path(&new, &other));
    std::fs::write(&new, []).unwrap();
    assert!(is_same_path(&new, &detour) && !is_same_path(&new, &other));
    assert!(is_same_path(Path::new("new.b8"), Path::new("./new.b8")));
}

#[test]
fn a_loss_model_does_not_change_the_errors_of_other_gadgets() {
    let samples = |losses| {
        let mut library = mixed_library();
        let mut lossy = simple_correlated_loss_gadget(vec![], losses);
        lossy.base.as_mut().unwrap().gtype = 99;
        library.gadget_types.insert(0, lossy);
        sample_file(&library, "samples.b8", &options(5, 50, 1)).unwrap().1
    };
    // The probabilities of errors in the library, in another order.
    let of_errors = [0.5, 0.25, 0.125, 0.2];
    let losses = of_errors.iter().flat_map(|&probability| one_loss(probability)).collect();
    assert_eq!(samples(losses), samples(vec![]));
}

#[test]
fn an_assertion_about_one_of_two_equal_readouts_fixes_both() {
    let mut library = sampler_library();
    library.gadget_types.push(process_type("twice", 1, &[0, 0], 0, 0));
    library.program = vec![asserting(gadget(20, 1, &[]), vec![(vec![1.0], true)]), gadget(20, 2, &[])];
    let (_, shots) = sample(&library, &options(3, 64, 1));
    assert!(shots.iter().all(|shot| shot[0] == 1));
    assert!(both_values_occur(shots.iter().map(|shot| shot[1])));
}
