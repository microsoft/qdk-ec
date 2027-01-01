use super::*;
use crate::bin;
use crate::jit::jit_gadget_type::{self, PresentMeasurement};
use crate::jit::sampler::{JitSampleOptions, sample_jit_file};
use bin::gadget_type;
use prost::Message;

/// `Prepare` measures one random stabilizer, `Idle` and `Measure` measure it again. An error with
/// probability `flip` flips each repeated outcome, and one with probability `fail` a check of `Prepare`.
fn library(flip: f64, fail: f64) -> jit::JitLibrary {
    let port = || gadget_type::Port {
        ptype: 1,
        ..Default::default()
    };
    let local = |measurement_index| PresentMeasurement {
        measurement_index,
        input_port: None,
    };
    let incoming = PresentMeasurement {
        measurement_index: 0,
        input_port: Some(0),
    };
    let check = |measurements| jit_gadget_type::Check {
        measurements,
        ..Default::default()
    };
    let error = |probability| jit_gadget_type::Error {
        finished_checks: vec![0],
        base: Some(bin::error_model_type::Error {
            probability,
            ..Default::default()
        }),
        ..Default::default()
    };
    let gadget = |gtype, name: &str, measurements, inputs, outputs| bin::GadgetType {
        gtype,
        name: name.into(),
        measurements: vec![gadget_type::Measurement::default(); measurements],
        inputs,
        outputs,
        ..Default::default()
    };
    jit::JitLibrary {
        port_types: vec![jit::JitPortType {
            base: Some(bin::PortType {
                ptype: 1,
                ..Default::default()
            }),
            stabilizers: vec![jit::jit_port_type::Stabilizer::default()],
            ..Default::default()
        }],
        gadget_types: vec![
            jit::JitGadgetType {
                base: Some(gadget(1, "Prepare", 2, vec![], vec![port()])),
                finished_checks: vec![check(vec![local(1)])],
                unfinished_checks: vec![check(vec![local(0)])],
                errors: vec![error(fail)],
            },
            jit::JitGadgetType {
                base: Some(gadget(2, "Idle", 1, vec![port()], vec![port()])),
                finished_checks: vec![check(vec![incoming, local(0)])],
                unfinished_checks: vec![check(vec![local(0)])],
                errors: vec![error(flip)],
            },
            jit::JitGadgetType {
                base: Some(gadget(3, "Measure", 1, vec![port()], vec![])),
                finished_checks: vec![check(vec![incoming, local(0)])],
                errors: vec![error(flip)],
                ..Default::default()
            },
        ],
        ..Default::default()
    }
}

/// Apply gadgets in a chain and return the measurements of each.
fn chain(session: &mut JitSamplerSession, gadgets: &[&str]) -> Vec<u64> {
    let mut previous = vec![];
    let mut outcomes = vec![];
    for gadget in gadgets {
        let applied = session.apply(gadget, &previous, None).unwrap();
        outcomes.push(applied.words[0]);
        previous = vec![(applied.gid, 0)];
    }
    outcomes
}

#[test]
fn outcomes_follow_the_gadgets_applied_so_far() {
    let mut session = JitSamplerSession::new(&library(0.0, 0.0), 1).unwrap();
    let mut first_outcomes = [0; 2];
    for seed in 0..200 {
        session.restart(seed);
        let outcomes = chain(&mut session, &["Prepare", "Idle", "Idle", "Measure"]);
        assert!(outcomes.iter().all(|&outcome| outcome == outcomes[0]), "{outcomes:?}");
        first_outcomes[usize::try_from(outcomes[0]).unwrap()] += 1;
    }
    assert!(first_outcomes.iter().all(|&count| count > 60), "{first_outcomes:?}");
}

#[test]
fn errors_flip_checks_between_live_gadgets() {
    let mut session = JitSamplerSession::new(&library(0.25, 0.0), 1).unwrap();
    let mut gid = session.apply("Prepare", &[], None).unwrap().gid;
    let (mut previous, mut flips) = (None, 0);
    for _ in 0..10_000 {
        let applied = session.apply("Idle", &[(gid, 0)], None).unwrap();
        flips += u32::from(previous.is_some_and(|previous| previous != applied.words[0]));
        (gid, previous) = (applied.gid, Some(applied.words[0]));
    }
    assert!(flips.abs_diff(2500) < 220, "{flips}");
}

#[test]
fn a_restarted_shot_repeats_and_independent_branches_do_not_mix() {
    let mut session = JitSamplerSession::new(&library(0.3, 0.0), 5).unwrap();
    let gadgets = ["Prepare", "Idle", "Idle", "Idle", "Measure"];
    let shots: Vec<_> = (0..40)
        .map(|seed| {
            session.restart(seed);
            chain(&mut session, &gadgets)
        })
        .collect();
    assert!(shots.iter().any(|shot| *shot != shots[0]));
    session.apply("Prepare", &[], None).unwrap();
    for (seed, shot) in (0..).zip(&shots) {
        session.restart(seed);
        assert_eq!(chain(&mut session, &gadgets), *shot);
    }
}

#[test]
fn a_session_samples_what_a_written_program_does() {
    // Both draw a gadget from its shot seed and position.
    let mut written = library(0.3, 0.2);
    written.program = [(1, None), (2, Some(1)), (2, Some(2)), (3, Some(3))]
        .into_iter()
        .zip(1..)
        .map(|((gtype, source), gid)| jit::JitInstruction {
            gadget: Some(bin::Gadget {
                gtype,
                gid,
                connectors: source
                    .map(|gid| bin::gadget::Connector { gid, port: 0 })
                    .into_iter()
                    .collect(),
                ..Default::default()
            }),
            ..Default::default()
        })
        .collect();
    let folder = tempfile::tempdir().unwrap();
    let (program, samples) = (folder.path().join("p.deq.jit"), folder.path().join("p.b8"));
    std::fs::write(&program, written.encode_to_vec()).unwrap();
    let options = JitSampleOptions {
        seed: 9,
        shots: 50,
        fixed_gauge: false,
        threads: 1,
        loss_output: None,
    };
    sample_jit_file(&program, &samples, &options).unwrap();
    let mut session = JitSamplerSession::new(&written, 0).unwrap();
    for (shot, &expected) in (0..).zip(&std::fs::read(samples).unwrap()) {
        session.restart(crate::jit::sampler::shot_seed(9, shot));
        let outcomes = chain(&mut session, &["Prepare", "Idle", "Idle", "Measure"]);
        assert_eq!(
            outcomes[0] | outcomes[1] << 2 | outcomes[2] << 3 | outcomes[3] << 4,
            u64::from(expected)
        );
    }
}

#[test]
fn postselected_gadgets_are_attempted_until_their_checks_pass() {
    let mut session = JitSamplerSession::new(&library(0.0, 0.75), 3).unwrap();
    let mut attempts = 0;
    for _ in 0..5000 {
        let applied = session.apply("Prepare", &[], Some(1000)).unwrap();
        assert_eq!(applied.words[0] >> 1, 0, "the check on the second measurement must pass");
        attempts += applied.attempts;
    }
    assert!(attempts.abs_diff(20_000) < 1300, "{attempts}");
    assert_eq!(session.apply("Prepare", &[], None).unwrap().attempts, 1);

    let mut hopeless = JitSamplerSession::new(&library(0.0, 1.0), 3).unwrap();
    let error = hopeless.apply("Prepare", &[], Some(7)).err().unwrap().to_string();
    assert!(error.contains("a check failed in each of 7 attempts"), "{error}");
    let error = hopeless.apply("Prepare", &[], Some(0)).err().unwrap().to_string();
    assert!(error.contains("max_attempts must be positive"), "{error}");

    let asked = std::cell::Cell::new(0);
    let is_interrupted = || asked.replace(asked.get() + 1) == 2;
    let error = hopeless
        .sample("Prepare", &[], Some(u64::MAX), None, Some(&is_interrupted))
        .err()
        .unwrap();
    assert!(error.to_string().contains("interrupted after 768 attempts"), "{error}");
}

/// Measures qubit 0 of a closed gadget twice and a random qubit once. Every readout of qubit 0 is 0 without errors.
fn closed_library(
    probability: f64,
    checks: Vec<Vec<u64>>,
    readouts: Vec<Vec<u64>>,
    flipped: [Vec<u64>; 2],
) -> jit::JitLibrary {
    let measurement = |measurement_index| PresentMeasurement {
        measurement_index,
        input_port: None,
    };
    let [finished_checks, readout_flips] = flipped;
    jit::JitLibrary {
        gadget_types: vec![jit::JitGadgetType {
            base: Some(bin::GadgetType {
                gtype: 1,
                name: "Closed".into(),
                measurements: vec![gadget_type::Measurement::default(); 3],
                readouts: readouts
                    .into_iter()
                    .map(|measurement_indices| gadget_type::Readout {
                        measurement_indices,
                        ..Default::default()
                    })
                    .collect(),
                ..Default::default()
            }),
            finished_checks: checks
                .into_iter()
                .map(|measurements| jit_gadget_type::Check {
                    measurements: measurements.into_iter().map(measurement).collect(),
                    ..Default::default()
                })
                .collect(),
            errors: vec![jit_gadget_type::Error {
                finished_checks,
                base: Some(bin::error_model_type::Error {
                    probability,
                    readout_flips,
                    ..Default::default()
                }),
                ..Default::default()
            }],
            ..Default::default()
        }],
        ..Default::default()
    }
}

#[test]
fn readouts_that_the_checks_determine_are_not_random() {
    // The error flips both measurements of qubit 0. Readouts 0 and 2 read it, and readouts 1 and 3 the random qubit.
    let library = closed_library(
        0.5,
        vec![vec![0], vec![0, 1]],
        vec![vec![1], vec![2], vec![0], vec![0, 2]],
        [vec![0], vec![0, 2, 3]],
    );
    let mut session = JitSamplerSession::new(&library, 0).unwrap();
    let mut seen = [0; 4];
    for seed in 0..400 {
        session.restart(seed);
        let applied = session.apply("Closed", &[], None).unwrap();
        let (readouts, words) = (applied.readouts[0], applied.words[0]);
        assert!(readouts == 0 || readouts == 0b1010, "{readouts:b}");
        assert!([0, 0b011].contains(&(words & 0b011)));
        assert_eq!(words >> 2, readouts >> 1 & 1);
        seen[usize::from(readouts != 0) + 2 * usize::from(words & 1 != 0)] += 1;
    }
    assert!(seen.iter().all(|count| (60..140).contains(count)), "{seen:?}");

    // A later readout that is given determines the earlier one, too.
    for value in [false, true] {
        for seed in 0..50 {
            session.restart(seed);
            let assumed = [None, None, None, Some(value)];
            let readouts = session.apply_assuming("Closed", &[], None, &assumed).unwrap().readouts[0];
            assert_eq!(readouts, if value { 0b1010 } else { 0 });
        }
    }
    let error = session.apply_assuming("Closed", &[], None, &[Some(true), None, None, Some(false)]);
    let error = error.err().unwrap().to_string();
    assert!(
        error.contains("cannot satisfy the sampled errors and the given values of logical readouts 0, 3"),
        "{error}"
    );
}

#[test]
fn mistakes_are_reported() {
    let mut session = JitSamplerSession::new(&library(0.0, 0.0), 1).unwrap();
    let mut error = |gadget: &str, inputs: &[(u64, u64)], max_attempts| {
        session.apply(gadget, inputs, max_attempts).err().unwrap().to_string()
    };
    assert!(error("Missing", &[], None).contains("no gadget named Missing"));
    assert!(error("Idle", &[], None).contains("connected port types differ"));
    assert!(error("Idle", &[(77, 0)], None).contains("input gid 77 port 0 is unknown or already consumed"));
    let gid = session.apply("Prepare", &[], None).unwrap().gid;
    let error = session.apply("Idle", &[(gid, 0)], Some(3)).err().unwrap().to_string();
    assert!(error.contains("cannot be attempted repeatedly"), "{error}");

    let mut duplicated = library(0.0, 0.0);
    duplicated.gadget_types[1].base.as_mut().unwrap().name = "Prepare".into();
    let error = JitSamplerSession::new(&duplicated, 1).err().unwrap().to_string();
    assert!(error.contains("several gadget types are named Prepare"), "{error}");
}

#[test]
fn a_rejected_gadget_leaves_its_inputs_and_counts_as_one() {
    let mut session = JitSamplerSession::new(&library(0.0, 0.0), 1).unwrap();
    let prepared = session.apply("Prepare", &[], None).unwrap();
    let (port, outcome) = ((prepared.gid, 0), prepared.words[0]);
    for (gadget, inputs, max_attempts) in [
        ("Prepare", vec![port], None),
        ("Idle", vec![port, port], None),
        ("Idle", vec![port, (77, 0)], None),
        ("Idle", vec![port], Some(3)),
    ] {
        assert!(session.apply(gadget, &inputs, max_attempts).is_err());
    }
    let applied = session.apply("Idle", &[port], None).unwrap();
    assert_eq!((applied.gid, applied.words[0]), (6, outcome));
    let error = session.apply("Idle", &[port], None).err().unwrap().to_string();
    assert!(
        error.contains("gid 7 (Idle): input gid 1 port 0 is unknown or already consumed"),
        "{error}"
    );
}

/// [`library`], where Prepare may lose the qubit it outputs and a lost qubit is lost everywhere.
fn lossy_library(probability: f64) -> jit::JitLibrary {
    let mut library = library(0.0, 0.0);
    library.port_types[0].base.as_mut().unwrap().n = 1;
    let follow = |outputs: Vec<u64>| bin::gadget_type::LossModel {
        input_losses: vec![bin::gadget_type::loss_model::InputLoss {
            child_output_qubits: outputs,
            loss_measurements: vec![0],
            ..Default::default()
        }],
        ..Default::default()
    };
    let prepare = bin::gadget_type::LossModel {
        losses: vec![bin::gadget_type::loss_model::Loss {
            probability,
            child_output_qubits: vec![0],
            loss_measurements: vec![1],
            ..Default::default()
        }],
        ..Default::default()
    };
    for (gadget, model) in library
        .gadget_types
        .iter_mut()
        .zip([prepare, follow(vec![0]), follow(vec![])])
    {
        gadget.base.as_mut().unwrap().loss_model = Some(model);
    }
    library
}

#[test]
fn losses_follow_their_qubit_into_later_gadgets() {
    let mut session = JitSamplerSession::new(&lossy_library(0.5), 1).unwrap();
    let mut lost = 0;
    for seed in 0..400 {
        session.restart(seed);
        let prepared = session.apply("Prepare", &[], None).unwrap();
        let is_lost = prepared.loss_words[0] != 0;
        assert_eq!(prepared.loss_words, [u64::from(is_lost) << 1]);
        let idle = session.apply("Idle", &[(1, 0)], None).unwrap();
        assert_eq!(idle.loss_words, [u64::from(is_lost)]);
        assert_eq!(idle.words[0] & idle.loss_words[0], 0);
        let measured = session.apply("Measure", &[(2, 0)], None).unwrap();
        assert_eq!(measured.loss_words, [u64::from(is_lost)]);
        lost += u64::from(is_lost);
    }
    assert!((150..250).contains(&lost), "{lost}");
}

#[test]
fn a_missing_qubit_keeps_its_place_among_several_ports() {
    let mut library = lossy_library(1.0);
    // The second of two qubits gets lost.
    library.port_types[0].base.as_mut().unwrap().n = 2;
    let model = |library: &mut jit::JitLibrary, gadget: usize| {
        library.gadget_types[gadget].base.as_mut().unwrap().loss_model.take().unwrap()
    };
    let mut prepare = model(&mut library, 0);
    prepare.losses[0].child_output_qubits = vec![1];
    library.gadget_types[0].base.as_mut().unwrap().loss_model = Some(prepare);
    let mut measure = model(&mut library, 2);
    measure
        .input_losses
        .insert(0, bin::gadget_type::loss_model::InputLoss::default());
    library.gadget_types[2].base.as_mut().unwrap().loss_model = Some(measure);
    let mut intact = library.gadget_types[0].clone();
    let base = intact.base.as_mut().unwrap();
    (base.gtype, base.name, base.loss_model) = (4, "PrepareIntact".into(), None);
    // Exchange two ports without a measurement.
    let port = |input_port| PresentMeasurement {
        measurement_index: 0,
        input_port: Some(input_port),
    };
    let goes_to = |output| bin::gadget_type::loss_model::InputLoss {
        child_output_qubits: vec![output],
        ..Default::default()
    };
    let mut swap = library.gadget_types[1].clone();
    let base = swap.base.as_mut().unwrap();
    (base.gtype, base.name, base.measurements) = (5, "Swap".into(), vec![]);
    base.inputs = vec![base.inputs[0].clone(); 2];
    base.outputs = base.inputs.clone();
    base.loss_model.as_mut().unwrap().input_losses = [2, 3, 0, 1].map(goes_to).to_vec();
    swap.finished_checks.clear();
    swap.errors.clear();
    swap.unfinished_checks = [1, 0]
        .map(|input| jit_gadget_type::Check {
            measurements: vec![port(input)],
            ..Default::default()
        })
        .to_vec();
    library.gadget_types.extend([intact, swap]);
    let mut session = JitSamplerSession::new(&library, 1).unwrap();
    for missing_first in [true, false] {
        let missing = session.apply("Prepare", &[], None).unwrap().gid;
        let intact = session.apply("PrepareIntact", &[], None).unwrap().gid;
        let inputs = if missing_first { [missing, intact] } else { [intact, missing] };
        let swapped = session.apply("Swap", &inputs.map(|gid| (gid, 0)), None).unwrap().gid;
        for (port, is_missing) in [(0, !missing_first), (1, missing_first)] {
            let measured = session.apply("Measure", &[(swapped, port)], None).unwrap();
            assert_eq!(measured.loss_words, [u64::from(is_missing)]);
        }
    }
}

#[test]
fn gadgets_with_a_loss_model_cannot_be_post_selected() {
    let library = lossy_library(0.5);
    let mut session = JitSamplerSession::new(&library, 1).unwrap();
    let error = session.apply("Prepare", &[], Some(10)).err().unwrap().to_string();
    assert!(
        error.contains("a gadget with a loss model cannot be post-selected"),
        "{error}"
    );
    let error = crate::jit::sampler::survivors::sample_survivors(&library, "Prepare", 10, 1, 1, false)
        .err()
        .unwrap()
        .to_string();
    assert!(error.contains("has a loss model"), "{error}");
}

#[test]
fn a_caller_can_assume_readouts_and_the_others_are_random() {
    // Prepare reads out its unchecked measurement, which an error with probability 0.3 flips.
    let mut library = library(0.0, 0.0);
    let prepare = library.gadget_types[0].base.as_mut().unwrap();
    prepare.readouts = vec![gadget_type::Readout {
        measurement_indices: vec![0],
        ..Default::default()
    }];
    let error = library.gadget_types[0].errors[0].base.as_mut().unwrap();
    error.probability = 0.3;
    error.readout_flips = vec![0];
    library.gadget_types[0].errors[0].finished_checks.clear();
    let mut session = JitSamplerSession::new(&library, 1).unwrap();
    for (assumed, expected_ones) in [(None, 5000), (Some(false), 0), (Some(true), 10_000)] {
        let (mut ones, mut flips) = (0, 0);
        for _ in 0..10_000 {
            let prepared = session.apply_assuming("Prepare", &[], None, &[assumed]).unwrap();
            ones += prepared.readouts[0];
            flips += (prepared.words[0] ^ prepared.readouts[0]) & 1;
        }
        let tolerance = if assumed.is_none() { 250 } else { 0 };
        assert!(ones.abs_diff(expected_ones) <= tolerance, "{assumed:?}: {ones}");
        assert!(flips.abs_diff(3000) < 250, "{assumed:?}: {flips}");
    }
    let gid = session.apply("Prepare", &[], None).unwrap().gid;
    assert!(
        session
            .apply_assuming("Measure", &[(gid, 0)], None, &[])
            .unwrap()
            .readouts
            .is_empty()
    );
    let error = session.apply_assuming("Prepare", &[], None, &[]).err().unwrap();
    assert!(
        error
            .to_string()
            .contains("0 assumed values for a gadget with 1 logical readouts"),
        "{error}"
    );
}

#[test]
fn a_port_of_another_type_is_rejected() {
    let mut library = library(0.0, 0.0);
    library.port_types.push(library.port_types[0].clone());
    library.port_types[1].base.as_mut().unwrap().ptype = 2;
    library.gadget_types[2].base.as_mut().unwrap().inputs[0].ptype = 2;
    let mut session = JitSamplerSession::new(&library, 3).unwrap();
    let gid = session.apply("Prepare", &[], None).unwrap().gid;
    let error = session.apply("Measure", &[(gid, 0)], None).err().unwrap().to_string();
    assert!(error.contains("connected port types differ"), "{error}");
}

#[cfg(feature = "python_binding")]
#[test]
fn the_python_class_returns_what_the_session_samples() {
    // Prepare has 10 measurements, more than one byte, and reads out the first one.
    let mut library = lossy_library(0.5);
    let prepare = library.gadget_types[0].base.as_mut().unwrap();
    prepare.measurements = vec![gadget_type::Measurement::default(); 10];
    prepare.loss_model.as_mut().unwrap().losses[0].loss_measurements = vec![1, 9];
    prepare.readouts = vec![gadget_type::Readout {
        measurement_indices: vec![0],
        ..Default::default()
    }];
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("library.deq.jit");
    std::fs::write(&path, library.encode_to_vec()).unwrap();
    let mut session = PyJitSamplerSession::py_new(path.clone(), Some(3)).unwrap();
    let mut expected = JitSamplerSession::new(&library, 3).unwrap();
    for (seed, readouts) in [(3, None), (4, Some(vec![Some(true)])), (5, None), (6, Some(vec![None]))] {
        let applied = match &readouts {
            Some(readouts) => expected.apply_assuming("Prepare", &[], None, readouts),
            None => expected.apply("Prepare", &[], None),
        }
        .unwrap();
        let bytes = |word: u64| word.to_le_bytes()[..2].to_vec();
        let (words, lost) = (bytes(applied.words[0]), bytes(applied.loss_words[0]));
        let readout = applied.readouts[0] == 1;
        pyo3::Python::attach(|py| {
            let applied = session.apply(py, "Prepare", vec![], None, readouts).unwrap();
            let bytes = |bytes: &pyo3::Py<pyo3::types::PyBytes>| bytes.as_bytes(py).to_vec();
            assert_eq!((applied.gid, bytes(&applied.measurements), applied.attempts), (1, words, 1));
            assert_eq!((applied.measurement_count, bytes(&applied.loss_mask)), (10, lost));
            assert_eq!(applied.readouts, [readout]);
            let text = applied.__repr__(py);
            let readout = u8::from(readout);
            assert!(text.starts_with("AppliedGadget(gid=1, measurements=b'"), "{text}");
            assert!(text.ends_with(&format!(", readouts=\"{readout}\", attempts=1)")), "{text}");

            let error = session.apply(py, "Idle", vec![], None, None).err().unwrap().to_string();
            assert!(error.contains("connected port types differ"), "{error}");
        });
        session.restart(Some(seed + 1));
        expected.restart(seed + 1);
    }
    assert!(PyJitSamplerSession::py_new(folder.path().join("missing"), None).is_err());
}
