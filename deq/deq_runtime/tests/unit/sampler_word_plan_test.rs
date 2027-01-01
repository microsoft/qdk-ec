use super::*;
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

/// Stabilizers measured in every round.
const WIDTH: usize = 40;
const ROUNDS: usize = 12;

/// `ROUNDS` rounds that measure the same stabilizers, the last one also by readouts.
///
/// Check `(round, k)` is the parity of stabilizer `k` in all rounds up to this one, so an error before a round flips
/// every second later check.
fn rounds() -> (Vec<CheckTerms>, Vec<CheckTerms>, SolvePlan, Vec<ErrorEffect>) {
    let measurement = |round: usize, k: usize| (round * WIDTH + k) as u32;
    let finished: Vec<CheckTerms> = (0..(ROUNDS - 1) * WIDTH)
        .map(|index| CheckTerms {
            local: (0..=index / WIDTH).map(|round| measurement(round, index % WIDTH)).collect(),
            inputs: vec![(index % WIDTH) as u32],
            flipped: u8::from(index % 7 == 0),
        })
        .collect();
    let unfinished: Vec<CheckTerms> = (0..WIDTH)
        .map(|k| CheckTerms {
            local: vec![measurement(ROUNDS - 1, k)],
            ..CheckTerms::default()
        })
        .collect();
    let mut constraints: Vec<Vec<u32>> = finished.iter().map(|check| check.local.clone()).collect();
    constraints.extend((0..WIDTH).map(|k| vec![measurement(ROUNDS - 1, k)]));
    let mut errors = vec![];
    for (round, k) in (0..ROUNDS).flat_map(|round| (0..WIDTH).map(move |k| (round, k))) {
        // Two neighboring stabilizers change, from this round on.
        let stabilizers = [k, (k + 1) % WIDTH].map(|k| k as u32);
        let checks = (round..ROUNDS - 1).step_by(2);
        errors.push(ErrorEffect {
            finished: checks
                .flat_map(|round| stabilizers.map(|k| (round * WIDTH) as u32 + k))
                .collect(),
            readouts: stabilizers.to_vec(),
            ..ErrorEffect::default()
        });
    }
    (finished, unfinished, SolvePlan::new(ROUNDS * WIDTH, &constraints), errors)
}

#[test]
fn measurements_satisfy_checks_over_many_rounds() {
    let (finished, unfinished, solve, errors) = rounds();
    assert!(solve.rules.iter().all(Option::is_some));
    let port = PortShape {
        ptype: 1,
        stabilizers: WIDTH,
        observables: 0,
        qubits: 0,
    };
    let empty = |rows, columns| SparseRows::new(None, rows, columns, "").unwrap();
    let plan = WordPlan::new(
        (&[port], &[port]),
        &finished,
        &unfinished,
        &solve,
        &errors,
        [&empty(0, 1), &empty(WIDTH, 1), &empty(0, WIDTH), &empty(0, ROUNDS * WIDTH)],
    );

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(1);
    for _ in 0..20 {
        let fired: Vec<u32> = (0..5).map(|_| (rng.next_u64() % errors.len() as u64) as u32).collect();
        let input = [rng.next_u64() & ((1 << WIDTH) - 1)];
        let readouts = [rng.next_u64() & ((1 << WIDTH) - 1)];
        let mut state = vec![];
        plan.start(&mut state);
        plan.apply_errors(&fired, &mut vec![], &mut state);
        state[plan.layout.inputs[0].clone()].copy_from_slice(&input);
        // One of the readouts gets its value by a flip.
        state[plan.layout.readouts.clone()].copy_from_slice(&[readouts[0] ^ 1 << 5]);
        plan.toggle_readout(5, &mut state);
        plan.finish(&mut state);

        let flips = |list: fn(&ErrorEffect) -> &Vec<u32>, index: usize| {
            let lists = fired.iter().flat_map(|&error| list(&errors[error as usize]));
            lists.filter(|&&other| other as usize == index).count() % 2 == 1
        };
        let parity = |indices: &[u32]| {
            indices
                .iter()
                .fold(0, |sum, &index| sum ^ linear::bit(&state, index as usize))
        };
        for (index, check) in finished.iter().enumerate() {
            let expected = check.flipped
                ^ linear::bit(&input, check.inputs[0] as usize)
                ^ u8::from(flips(|error| &error.finished, index));
            assert_eq!(parity(&check.local), expected);
        }
        for k in 0..WIDTH {
            let last = linear::bit(&state, (ROUNDS - 1) * WIDTH + k);
            let expected = linear::bit(&readouts, k) ^ u8::from(flips(|error| &error.readouts, k));
            assert_eq!(last, expected);
            assert_eq!(linear::bit(&state, plan.layout.output_stabilizers[k]), last);
        }
    }
}

#[test]
fn footprints_of_every_length_toggle_their_bits() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(2);
    let (words, spare) = (5, 5 * 64);
    for longest in [4, 5, 9] {
        let mut below = |limit: usize| usize::try_from(rng.next_u64()).unwrap() % limit;
        let sets: Vec<Vec<u32>> = (0..200)
            .map(|error| linear::cancel_pairs((0..error % (longest + 1)).map(|_| below(words * 64) as u32).collect()))
            .collect();
        let footprints = Footprints::new(sets.len(), |error, set| set.extend(&sets[error]), spare);
        let errors: Vec<u32> = (0..300).map(|_| below(sets.len()) as u32).collect();
        let mut bits = vec![0; words + 1];
        footprints.apply(&errors, &mut vec![[7; 4]], &mut bits);
        let mut expected = vec![0; words];
        for &bit in errors.iter().flat_map(|&error| &sets[error as usize]) {
            linear::toggle(&mut expected, bit as usize);
        }
        assert_eq!(bits[..words], expected);
        assert_eq!(footprints.long.is_empty(), longest == 4);
    }
}
