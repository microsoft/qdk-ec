use super::*;
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

fn naive(terms: &[(usize, usize)], source: &[u64], target: &mut [u64]) {
    for &(t, s) in terms {
        if bit(source, s) != 0 {
            toggle(target, t);
        }
    }
}

fn random_terms(rng: &mut Xoshiro256PlusPlus, count: usize, bits: u64) -> Vec<(usize, usize)> {
    let mut draw = || usize::try_from(rng.next_u64() % bits).unwrap();
    (0..count).map(|_| (draw(), draw())).collect()
}

#[test]
fn maps_xor_every_term_even_repeated_ones() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(1);
    for count in [0, 1, 5, 70, 400, 3000] {
        let mut terms = random_terms(&mut rng, count, 200);
        terms.extend_from_within(..count / 3);
        let source: Vec<u64> = (0..4).map(|_| rng.next_u64()).collect();
        let mut expected: Vec<u64> = (0..4).map(|_| rng.next_u64()).collect();
        let mut target = expected.clone();
        naive(&terms, &source, &mut expected);
        BitMap::new(terms).apply(&source, &mut target);
        assert_eq!(target, expected);
    }
}

#[test]
fn maps_within_a_buffer_run_in_sequence() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(2);
    // Each stage reads only bits below those it writes, like measurements that depend on earlier ones.
    let stages: Vec<Vec<(usize, usize)>> = (1..6)
        .map(|stage| {
            random_terms(&mut rng, 80, 40)
                .iter()
                .map(|&(t, s)| (40 * stage + t, (40 * (stage - 1)) + s))
                .collect()
        })
        .collect();
    let mut words: Vec<u64> = (0..4).map(|_| rng.next_u64()).collect();
    let mut expected = words.clone();
    let mut map = BitMap::default();
    for stage in &stages {
        let source = expected.clone();
        naive(stage, &source, &mut expected);
        map.then(BitMap::new(stage.iter().copied()));
    }
    map.apply_within(&mut words);
    assert_eq!(words, expected);
}

#[test]
fn an_order_preserving_map_takes_one_move_per_pair_of_words() {
    let map = BitMap::new((0..64).map(|k| (k, 2 * k)));
    assert_eq!(map.moves.len(), 2);
    assert_eq!(BitMap::new((0..64).map(|k| (63 - k, k))).moves.len(), 64);
}

#[test]
fn the_portable_transfer_matches_the_processor_instructions() {
    assert_eq!(transfer(0b1010, 0b1110, 0b1_0001_0001), 0b1_0000_0001);
    assert_eq!(transfer(u64::MAX, 1 << 63, 1), 1);
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("bmi2") {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(3);
        for _ in 0..1000 {
            let (word, from, to) = (rng.next_u64(), rng.next_u64(), rng.next_u64());
            let count = from.count_ones().min(to.count_ones());
            let lowest = |mask: u64| {
                (0..64)
                    .filter(|&k| mask >> k & 1 != 0)
                    .take(count as usize)
                    .fold(0, |sum, k| sum | 1 << k)
            };
            let step = Move {
                source: 0,
                target: 0,
                from: lowest(from),
                to: lowest(to),
            };
            let mut target = [0];
            // SAFETY: the CPU supports BMI2.
            unsafe { bmi2::apply(&[step], &[word], &mut target) };
            assert_eq!(target[0], transfer(word, step.from, step.to));
        }
    }
}
