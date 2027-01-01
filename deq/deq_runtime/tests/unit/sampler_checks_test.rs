use super::*;
use crate::bin;
use crate::jit::jit_gadget_type::PresentMeasurement;
use crate::jit::sampler::session::JitSamplerSession;
use crate::jit::{JitPortType, jit_port_type};
use rand::{RngExt as _, SeedableRng as _};

type Rng = rand_xoshiro::Xoshiro256StarStar;

/// Measurements, `(port, stabilizer)` pairs, and whether the check is naturally flipped.
type Parity = (Vec<u64>, Vec<(u64, u64)>, bool);

fn check((measurements, stabilizers, naturally_flipped): &Parity) -> Check {
    let own = measurements.iter().map(|&index| (None, index));
    let incoming = stabilizers.iter().map(|&(port, index)| (Some(port), index));
    Check {
        measurements: own
            .chain(incoming)
            .map(|(input_port, measurement_index)| PresentMeasurement {
                input_port,
                measurement_index,
            })
            .collect(),
        base: Some(bin::check_model_type::Check {
            naturally_flipped: *naturally_flipped,
            ..Default::default()
        }),
    }
}

fn gadget(gtype: u64, measurements: usize, inputs: &[u64], outputs: &[u64], checks: [&[Parity]; 2]) -> JitGadgetType {
    let ports = |ptypes: &[u64]| {
        let port = |&ptype| bin::gadget_type::Port {
            ptype,
            ..Default::default()
        };
        ptypes.iter().map(port).collect()
    };
    JitGadgetType {
        base: Some(bin::GadgetType {
            gtype,
            name: format!("G{gtype}"),
            measurements: vec![bin::gadget_type::Measurement::default(); measurements],
            inputs: ports(inputs),
            outputs: ports(outputs),
            ..Default::default()
        }),
        finished_checks: checks[0].iter().map(check).collect(),
        unfinished_checks: checks[1].iter().map(check).collect(),
        ..Default::default()
    }
}

/// A library with these numbers of stabilizers for the port types 1, 2, ...
fn library(stabilizers: &[usize], gadget_types: Vec<JitGadgetType>) -> JitLibrary {
    let port_types = (1..).zip(stabilizers).map(|(ptype, &count)| JitPortType {
        base: Some(bin::PortType {
            ptype,
            ..Default::default()
        }),
        stabilizers: vec![jit_port_type::Stabilizer::default(); count],
        ..Default::default()
    });
    JitLibrary {
        port_types: port_types.collect(),
        gadget_types,
        ..Default::default()
    }
}

fn bit(words: &[u64], index: u64) -> bool {
    words[usize::try_from(index / 64).unwrap()] >> (index % 64) & 1 != 0
}

fn random_words(rng: &mut Rng, bits: usize) -> Vec<u64> {
    let mut words: Vec<u64> = (0..bits.div_ceil(64)).map(|_| rng.random()).collect();
    if let (Some(last), true) = (words.last_mut(), !bits.is_multiple_of(64)) {
        *last &= (1 << (bits % 64)) - 1;
    }
    words
}

#[test]
fn checks_and_stabilizers_are_the_parities_of_the_library() {
    let mut rng = Rng::seed_from_u64(1);
    let sizes = [70, 3];
    let (inputs, outputs) = ([1, 2, 1], [2, 1]);
    for round in 0..40 {
        let measurements = [5, 64, 200][round % 3];
        let finished_count = [0, 1, 64, 150][round % 4];
        let parity = |rng: &mut Rng| {
            let own = (0..rng.random_range(0..4))
                .map(|_| rng.random_range(0..measurements))
                .collect();
            let incoming = (0..rng.random_range(0..3)).map(|_| {
                let port = rng.random_range(0..inputs.len());
                let size = sizes[usize::try_from(inputs[port]).unwrap() - 1];
                (port as u64, rng.random_range(0..size))
            });
            (own, incoming.collect(), rng.random())
        };
        let finished: Vec<Parity> = (0..finished_count).map(|_| parity(&mut rng)).collect();
        let unfinished: Vec<Parity> = (0..73).map(|_| parity(&mut rng)).collect();
        let measurement_count = usize::try_from(measurements).unwrap();
        let gadget = gadget(7, measurement_count, &inputs, &outputs, [&finished, &unfinished]);
        let plans = CheckPlans::new(&library(&sizes.map(|size| usize::try_from(size).unwrap()), vec![gadget])).unwrap();
        let (mut scratch, mut found) = (CheckScratch::default(), vec![]);
        for _ in 0..5 {
            let words = random_words(&mut rng, measurement_count);
            let values = inputs.map(|ptype| StabilizerValues {
                ptype,
                words: random_words(&mut rng, usize::try_from(sizes[usize::try_from(ptype).unwrap() - 1]).unwrap()),
            });
            let value = |(own, incoming, is_flipped): &Parity| {
                let own = own.iter().map(|&index| bit(&words, index));
                let incoming = incoming
                    .iter()
                    .map(|&(port, index)| bit(&values[usize::try_from(port).unwrap()].words, index));
                own.chain(incoming).fold(*is_flipped, |parity, bit| parity ^ bit)
            };
            let fired = plans
                .evaluate(7, &words, &values.each_ref(), &mut found, &mut scratch)
                .unwrap();
            let expected: Vec<usize> = (0..finished.len()).filter(|&index| value(&finished[index])).collect();
            assert_eq!(fired, expected);
            let found_values: Vec<bool> = [(0, 3), (1, 70)]
                .iter()
                .flat_map(|&(port, size)| (0..size).map(move |index| (port, index)))
                .map(|(port, index): (usize, u64)| bit(found[port].words(), index))
                .collect();
            assert_eq!(found_values, unfinished.iter().map(value).collect::<Vec<_>>());
            assert_eq!(
                found.iter().map(|port| (port.ptype, port.words.len())).collect::<Vec<_>>(),
                [(2, 1), (1, 2)]
            );
        }
    }
}

/// A chain of gadgets that measure 70 stabilizers again and again, where an error flips outcome `k` with probability `p`.
fn chain(probability: f64) -> JitLibrary {
    let values: Vec<Parity> = (0..70).map(|index| (vec![index], vec![], false)).collect();
    let compared: Vec<Parity> = (0..70).map(|index| (vec![index], vec![(0, index)], false)).collect();
    let mut repeat = gadget(2, 70, &[1], &[1], [&compared, &values]);
    repeat.errors = (0..70)
        .map(|index| crate::jit::jit_gadget_type::Error {
            finished_checks: vec![index],
            base: Some(bin::error_model_type::Error {
                probability,
                ..Default::default()
            }),
            ..Default::default()
        })
        .collect();
    library(&[70], vec![gadget(1, 70, &[], &[1], [&[], &values]), repeat])
}

#[test]
fn only_errors_make_checks_fire() {
    for (probability, expected) in [(0.0, vec![]), (1.0, (0..70).collect())] {
        let library = chain(probability);
        let mut session = JitSamplerSession::new(&library, 3).unwrap();
        let plans = CheckPlans::new(&library).unwrap();
        let (mut scratch, mut values) = (CheckScratch::default(), vec![]);
        for (gid, gtype) in [1, 2, 2, 2].into_iter().enumerate() {
            let inputs = [(gid as u64, 0)];
            let applied = session.apply(&format!("G{gtype}"), &inputs[..gid.min(1)], None).unwrap();
            let before = std::mem::take(&mut values);
            let before: Vec<_> = before.iter().collect();
            let fired = plans
                .evaluate(gtype, applied.words, &before, &mut values, &mut scratch)
                .unwrap();
            assert_eq!(fired, if gtype == 1 { &[] } else { &expected[..] });
        }
    }
}

#[test]
fn what_does_not_fit_is_refused_and_changes_nothing() {
    let plans = CheckPlans::new(&chain(0.0)).unwrap();
    let mut scratch = CheckScratch::default();
    let mut values = vec![];
    plans.evaluate(1, &[5, 1], &[], &mut values, &mut scratch).unwrap();
    assert_eq!(values[0].words(), [5, 1]);
    let first = values.clone();
    let other = |ptype, words| StabilizerValues { ptype, words };
    let (other_type, other_size) = (other(2, vec![0; 2]), other(1, vec![0]));
    let mut refusal = |gtype, measurements: &[u64], inputs: &[&StabilizerValues]| {
        let error = plans.evaluate(gtype, measurements, inputs, &mut values, &mut scratch);
        let message = error.unwrap_err().to_string();
        assert_eq!(values, first);
        message
    };
    assert_eq!(refusal(9, &[0, 0], &[]), "unknown gadget type 9");
    assert_eq!(refusal(1, &[0], &[]), "G1: wrong number of measurements");
    for inputs in [&[][..], &[&other_type], &[&other_size], &[&first[0], &first[0]]] {
        assert_eq!(refusal(2, &[0, 0], inputs), "G2: the values are not those of its input ports");
    }
}

#[test]
fn malformed_libraries_are_refused() {
    let refusal = |library: &JitLibrary| CheckPlans::new(library).err().unwrap().to_string();
    let of = |measurements, inputs: &[u64], outputs: &[u64], finished: Parity| {
        refusal(&library(
            &[2],
            vec![gadget(4, measurements, inputs, outputs, [&[finished], &[]])],
        ))
    };
    let nothing = || (vec![], vec![], false);
    assert_eq!(of(1, &[8], &[], nothing()), "gadget type 4 (G4): unknown port type");
    assert_eq!(of(1, &[], &[8], nothing()), "gadget type 4 (G4): unknown port type");
    let missing = "gadget type 4 (G4): check refers to a missing ";
    assert_eq!(of(1, &[1], &[], (vec![1], vec![], false)), format!("{missing}measurement"));
    for stabilizer in [(0, 2), (1, 0)] {
        let message = of(1, &[1], &[], (vec![], vec![stabilizer], false));
        assert_eq!(message, format!("{missing}input stabilizer"));
    }
    let message = "gadget type 4 (G4): unfinished checks do not match output stabilizers";
    assert_eq!(of(1, &[], &[1], nothing()), message);
    let twice = vec![gadget(4, 1, &[], &[], [&[], &[]]); 2];
    assert_eq!(refusal(&library(&[], twice)), "duplicate gadget type 4");
    assert_eq!(
        refusal(&library(&[], vec![JitGadgetType::default()])),
        "gadget type without base"
    );
}
