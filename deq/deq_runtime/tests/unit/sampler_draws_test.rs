use super::*;
use rand::SeedableRng;

const PROBABILITIES: [f64; 11] = [1e-300, 1e-19, 3e-18, 1e-13, 1e-6, 6.7e-5, 3.3e-4, 0.01, 0.3, 0.9, 1.0];

/// Words whose distance is as close as possible to an integer, for some of them.
fn words(rate: Rate) -> Vec<u64> {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(5);
    let mut words = vec![0, u64::MAX, 1 << 11, u64::MAX - (1 << 11), 1 << 63, (1 << 63) - 1];
    words.extend((0..20_000).map(|_| rng.next_u64()));
    words.extend((0..2000).map(|_| rng.next_u64() >> (rng.next_u64() % 53)));
    for distance in (1..200).map(f64::from) {
        let boundary = -(distance * rate.log_complement).exp_m1() * (1_u64 << 53) as f64;
        if boundary < (1_u64 << 53) as f64 {
            words.extend((-3..=3).map(|step| (boundary as u64).saturating_add_signed(step).min((1 << 53) - 1) << 11));
        }
    }
    words
}

#[test]
fn approximate_logarithms_do_not_change_a_draw() {
    for probability in PROBABILITIES {
        let rate = Rate::new(probability);
        let mut words = words(rate);
        let mut settled = 0;
        words.truncate(words.len() / BATCH * BATCH);
        for batch in words.as_chunks::<BATCH>().0 {
            for logs in [logs(batch), logs_portable(batch)] {
                for (&word, log) in batch.iter().zip(logs) {
                    let exact = (1.0 - uniform(word)).ln();
                    assert!((log - exact).abs() <= exact.abs() * TOLERANCE / 4.0, "{word:x} {log} {exact}");
                    if !rate.is_certain() {
                        let distance = rate.exact(word);
                        assert!(distance <= u64::MAX / 2, "{probability} {word:x}");
                        let approximate = rate.approximate(log);
                        settled += usize::from(approximate.is_some());
                        assert_eq!(approximate.unwrap_or(distance), distance, "{probability} {word:x}");
                    }
                }
            }
        }
        // The exact logarithm decides only the close cases that `words` adds, except for huge distances.
        if (1e-6..1.0).contains(&probability) {
            assert!(settled > 2 * words.len() * 9 / 10, "{probability} {settled}");
        }
    }
}

#[test]
fn draws_are_the_numbers_of_the_generator_in_order() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(6);
    let mut draws = Draws::new(rng.clone());
    for turn in 0..1000 {
        let rate = Rate::new(PROBABILITIES[turn % PROBABILITIES.len()]);
        assert_eq!(draws.failures(rate), rate.failures(&mut rng));
        if turn % 3 == 0 {
            assert_eq!(draws.word(), rng.next_u64());
        }
    }
}

#[test]
fn failures_match_the_bernoulli_rate() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(9);
    let probability: f64 = 0.01;
    let rate = Rate::new(probability);
    let draws = 200_000;
    let total: u64 = (0..draws).map(|_| rate.failures(&mut rng)).sum();
    let mean = total as f64 / f64::from(draws);
    let expected = (1.0 - probability) / probability;
    assert!((mean - expected).abs() < 0.02 * expected, "{mean} vs {expected}");
    assert_eq!(Rate::new(1.0).failures(&mut rng), 0);
}

#[test]
fn a_draw_chooses_the_first_alternative_whose_cumulative_probability_exceeds_it() {
    for (draw, expected) in [(0.0, 0), (0.24, 0), (0.25, 2), (0.74, 2), (0.75, 2), (0.9, 2)] {
        assert_eq!(choose(&[0.25, 0.25, 0.75], draw), expected, "{draw}");
        let happening = |probabilities: [f64; 3]| happening(probabilities.into_iter(), draw);
        assert_eq!(happening([0.25, 0.0, 0.5]), (draw < 0.75).then_some(expected), "{draw}");
        assert_eq!(happening([f64::NAN, 1.0, 1.0]), None);
    }
    assert_eq!(choose(&[0.5], 0.7), 0);
}
