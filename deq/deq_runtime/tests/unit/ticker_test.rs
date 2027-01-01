use super::*;

#[test]
fn a_counter_that_drifts_is_corrected_in_every_period() {
    for sign in [-1_i64, 1] {
        let counter = Counter::new();
        let mut comparisons = vec![];
        for exact in (0..10 * Counter::PERIOD.cast_signed()).step_by(100) {
            // It started 5 us earlier, and 1 us in 10 ms is too much or too little.
            let shown = (5000 + exact + sign * exact / 10_000).cast_unsigned();
            let found = counter.corrected(shown, || {
                comparisons.push(exact);
                (exact + 20, shown + 40)
            });
            assert!((found - exact).abs() <= 30, "{found} instead of {exact}");
        }
        assert!((9..=10).contains(&comparisons.len()), "{comparisons:?}");
    }
}

#[test]
fn a_comparison_with_an_interruption_does_not_count() {
    let counter = Counter::new();
    assert_eq!(counter.corrected(100, || (7100, 100 + 151)), 7100);
    assert_eq!(counter.corrected(200, || (1200, 200 + 150)), 1200);
    // Now there is an offset, for one period after the comparison.
    let last = 350 + Counter::PERIOD;
    let unused = || -> (i64, u64) { panic!("the offset is valid") };
    assert_eq!(counter.corrected(last - 1, unused), (last - 1).cast_signed() + 1200 - 275);
    assert_eq!(counter.corrected(last, || (5, last)), 5);
}

#[test]
fn a_counter_that_jumps_is_compared_again() {
    let period = Counter::PERIOD.cast_signed();
    for jump in [-9_000_000_000, -2 * period - 1, period, 9_000_000_000] {
        let counter = Counter::new();
        assert_eq!(counter.corrected(10_000_000_000, || (70, 10_000_000_000)), 70);
        let shown = (10_000_000_000 + jump).cast_unsigned();
        assert_eq!(counter.corrected(shown, || (1070, shown)), 1070);
        // From now on, this one counts.
        let unused = || -> (i64, u64) { panic!("the offset is valid") };
        assert_eq!(counter.corrected(shown + 5, unused), 1075);
        // A thread that has read the counter a moment ago does not have to compare it.
        assert_eq!(counter.corrected(shown - Counter::PERIOD, unused), 1070 - period);
    }
}

/// The thread compares, loses its processor for 90 ms, in which the counter drifts by 2 us and others compare, and goes on.
#[test]
fn a_thread_that_was_interrupted_does_not_bring_back_an_old_offset() {
    let counter = Counter::new();
    let found = counter.corrected(10_000_000, || {
        assert_eq!(counter.corrected(100_000_000, || (100_002_000, 100_000_000)), 100_002_000);
        (10_000_000, 10_000_000)
    });
    assert_eq!(found, 10_000_000);
    let unused = || -> (i64, u64) { panic!("the offset is valid") };
    assert_eq!(counter.corrected(100_000_100, unused), 100_002_100);
}

/// While one thread writes an offset, nobody else uses or writes one.
#[test]
fn an_offset_that_is_being_written_is_not_used() {
    let counter = Counter::new();
    counter.valid.store(Counter::WRITING, Ordering::Relaxed);
    assert_eq!(counter.corrected(5000, || (70, 5000)), 70);
    assert_eq!(counter.corrected(5000, || (71, 5000)), 71);
    assert_eq!(counter.valid.load(Ordering::Relaxed), Counter::WRITING);
}

#[test]
fn it_shows_the_time_with_and_without_a_counter() {
    let start = Instant::now();
    for counter in [Some(Counter::new()), None] {
        let ticker = Ticker { counter };
        let begin = Instant::now();
        while begin.elapsed() < Duration::from_millis(5) {
            let before = exact(start);
            let between = ticker.elapsed(start);
            let after = exact(start);
            assert!(
                (before - 5000..=after + 5000).contains(&between),
                "{between} between {before} and {after}"
            );
        }
        assert!(ticker.elapsed(start) >= 5_000_000 - 5000);
    }
}

#[test]
fn the_counter_is_used_where_the_system_trusts_it() {
    let ticker = Ticker::new();
    assert_eq!(ticker.counter.is_some(), fastant::is_tsc_available());
    assert_eq!(format!("{ticker:?}").contains("Some(Counter)"), ticker.counter.is_some());
}

#[test]
fn the_time_before_the_start_is_negative() {
    let hour = Duration::from_hours(1);
    assert!((-3_600_000_000_000..-3_500_000_000_000).contains(&exact(Instant::now() + hour)));
}
