use super::*;
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

fn random_words(rng: &mut Xoshiro256PlusPlus, count: usize) -> Vec<u64> {
    (0..count).map(|_| rng.next_u64()).collect()
}

/// Apply `stages` bit by bit, and compare with the map and with its portable version.
fn assert_maps(stages: &[Vec<(usize, usize)>], start: &[u64]) -> BitMap {
    let mut expected = start.to_vec();
    let mut map = BitMap::default();
    for terms in stages {
        let source = expected.clone();
        for &(target, _) in terms.iter().filter(|&&(_, s)| bit(&source, s) != 0) {
            toggle(&mut expected, target);
        }
        map.then(terms.iter().copied());
    }
    let (mut words, mut portable) = (start.to_vec(), start.to_vec());
    map.apply(&mut words);
    map.apply_with(&mut portable, transfer);
    assert_eq!((&words, &portable), (&expected, &expected));
    map
}

#[test]
fn maps_xor_every_term_of_one_stage_after_the_other() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(1);
    for count in [0, 1, 5, 70, 400, 3000] {
        // Each stage reads only bits below those that it writes, and has some terms twice.
        let stages: Vec<Vec<(usize, usize)>> = (1..5)
            .map(|stage| {
                let mut below = |limit: usize| usize::try_from(rng.next_u64()).unwrap() % limit;
                let mut terms: Vec<_> = (0..count).map(|_| (200 * stage + below(200), below(200 * stage))).collect();
                terms.extend_from_within(..count / 3);
                terms
            })
            .collect();
        assert_maps(&stages, &random_words(&mut rng, 16));
    }
}

#[test]
fn a_bit_with_many_terms_takes_one_parity() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(2);
    for (count, parities, moves) in [(15, 0, 15), (16, 1, 0), (300, 1, 0)] {
        let terms: Vec<_> = (0..count).map(|k| (500, 130 + k)).collect();
        for _ in 0..8 {
            let map = assert_maps(std::slice::from_ref(&terms), &random_words(&mut rng, 8));
            assert_eq!((map.stages[0].parities.len(), map.stages[0].moves.len()), (parities, moves));
        }
    }
}

#[test]
fn an_order_preserving_map_takes_one_move_per_pair_of_words() {
    let words = random_words(&mut Xoshiro256PlusPlus::seed_from_u64(3), 4);
    let moves = |terms: Vec<(usize, usize)>| assert_maps(&[terms], &words).stages[0].moves.len();
    assert_eq!(moves((0..64).map(|k| (128 + k, 2 * k)).collect()), 2);
    assert_eq!(moves((0..64).map(|k| (128 + 63 - k, k)).collect()), 64);
    // Two targets take the same source, and two sources go to the same target.
    assert_eq!(moves(vec![(128, 0), (129, 0), (130, 1)]), 2);
    assert_eq!(moves(vec![(128, 0), (128, 1), (129, 2)]), 2);
}

#[test]
fn rows_of_bits_shift_a_word_at_a_time() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(4);
    let words = random_words(&mut rng, 40);
    let shifts = |terms: Vec<(usize, usize)>| -> (Vec<usize>, usize) {
        let map = assert_maps(&[terms], &words);
        let stage = &map.stages[0];
        (
            stage.shifts.iter().map(|shift| shift.masks.len()).collect(),
            stage.moves.len(),
        )
    };
    let row = |target: usize, distance: usize, count: usize| (target..target + count).map(move |bit| (bit, bit - distance));
    for distance in [448, 454, 511, 512, 700] {
        // Words 15 to 20, without a few bits.
        assert_eq!(
            shifts(row(960, distance, 384).filter(|(bit, _)| bit % 11 > 0).collect()),
            (vec![6], 0)
        );
    }
    // One word without bits does not end a shift, two do.
    assert_eq!(shifts(row(960, 500, 128).chain(row(1152, 500, 128)).collect()).0, [5]);
    assert_eq!(shifts(row(960, 500, 128).chain(row(1216, 500, 128)).collect()).0, [2, 2]);
    // 16 bits for each word are enough, one less is not.
    assert_eq!(shifts(row(960, 500, 16).chain(row(1024, 500, 16)).collect()), (vec![2], 0));
    assert_eq!(shifts(row(960, 500, 16).chain(row(1024, 500, 15)).collect()).0.len(), 0);
    // There is no word before the first one, and bits that go back are moved one by one.
    assert_eq!(shifts(row(128, 128, 64).collect()), (vec![], 1));
    assert_eq!(shifts(row(192, 128, 64).collect()), (vec![1], 0));
    assert_eq!(shifts((0..64).map(|bit| (bit, 640 + bit)).collect()), (vec![], 1));
}

#[test]
fn rounds_that_overlap_within_words_shift_one_after_the_other() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(5);
    for round in [70, 224, 464, 1000] {
        let stages: Vec<Vec<_>> = (1..5)
            .map(|k| (k * round..(k + 1) * round).map(|bit| (bit, bit - round)).collect())
            .collect();
        assert_maps(&stages, &random_words(&mut rng, (5 * round).div_ceil(64)));
    }
}

#[test]
fn equal_items_cancel_in_pairs() {
    assert_eq!(cancel_pairs(vec![3, 1, 3, 2, 3, 1]), [2, 3]);
}
