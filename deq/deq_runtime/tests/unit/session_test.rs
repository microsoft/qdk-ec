use super::*;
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
