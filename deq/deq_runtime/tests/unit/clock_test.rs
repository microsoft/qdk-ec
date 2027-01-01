use super::*;
use std::sync::atomic::{AtomicBool, Ordering};

const CYCLE: Duration = Duration::from_micros(3);

fn ago(duration: Duration) -> Instant {
    Instant::now().checked_sub(duration).unwrap()
}

#[test]
fn a_manual_clock_moves_only_forward_and_for_all_its_clones() {
    let clock = Clock::manual(CYCLE);
    let other = clock.clone();
    assert_eq!((clock.now(), clock.next(), clock.late(0)), (0, 0, Duration::ZERO));
    clock.advance_to(0);
    assert_eq!((other.now(), other.next(), other.late(0)), (0, 1, Duration::ZERO));
    other.advance_to(7);
    clock.advance_to(4);
    assert_eq!((clock.now(), clock.next()), (7, 8));
    assert_eq!(
        [5, 7, 9].map(|over| clock.late(over)),
        [2 * CYCLE, Duration::ZERO, Duration::ZERO]
    );
}

#[test]
fn a_manual_clock_wakes_those_who_wait() {
    let clock = Clock::manual(CYCLE);
    clock.advance_to(2);
    clock.wait(2);
    std::thread::scope(|scope| {
        let waits: Vec<_> = [3, 4]
            .map(|over| {
                let clock = clock.clone();
                scope.spawn(move || {
                    clock.wait(over);
                    clock.now()
                })
            })
            .into();
        clock.advance_to(3);
        clock.advance_to(4);
        let seen: Vec<_> = waits.into_iter().map(|wait| wait.join().unwrap()).collect();
        assert!(seen[0] >= 3 && seen[1] == 4, "{seen:?}");
    });
}

#[test]
fn a_cycle_is_over_when_its_time_is() {
    let clock = Clock::paced(ago(Duration::from_secs(1000)), Duration::from_secs(100));
    assert_eq!((clock.now(), clock.next()), (10, 11));
    let late = clock.late(9);
    assert!(
        late >= Duration::from_secs(100) && late < Duration::from_secs(190),
        "{late:?}"
    );
    assert_eq!(clock.late(11), Duration::ZERO);
}

#[test]
fn nothing_has_begun_before_the_start() {
    let clock = Clock::paced(Instant::now() + Duration::from_secs(1000), CYCLE);
    assert_eq!((clock.now(), clock.next(), clock.late(0)), (0, 0, Duration::ZERO));
}

#[test]
fn waiting_ends_after_the_cycle_and_never_before() {
    let cycle = Duration::from_millis(1);
    for wait in [Clock::wait, Clock::spin] {
        let start = Instant::now() + cycle;
        let clock = Clock::paced(start, cycle);
        for over in [0, 2] {
            wait(&clock, over);
            assert!(clock.now() >= over);
            // Another clock may differ by less than a microsecond.
            assert!(Instant::now() + Duration::from_micros(1) >= start + Duration::from_millis(over));
        }
    }
}

#[test]
fn a_thread_sleeps_until_shortly_before_the_end() {
    let window = DeadlineTimer::BLOCKING_PRECISION_WINDOW;
    let minute = Duration::from_secs(60);
    let clock = Clock::paced(ago(minute), minute);
    let (one, three) = (clock.rest(1), clock.rest(3));
    assert_eq!(one, Duration::ZERO);
    assert!(
        three <= 2 * minute - window && three > 2 * minute - window - Duration::from_secs(30),
        "{three:?}"
    );
    let later = Clock::paced(Instant::now() + minute, minute).rest(1);
    assert!(
        later <= 2 * minute && later > 2 * minute - Duration::from_secs(30),
        "{later:?}"
    );
    assert!(!Clock::manual(CYCLE).rest(5).is_zero());
    assert_eq!(Clock::unpaced().rest(5), Duration::ZERO);
}

#[test]
fn a_thread_can_park_for_cycles_or_until_something_happens() {
    let clock = Clock::manual(CYCLE);
    let has_happened = AtomicBool::new(false);
    let happens = || has_happened.load(Ordering::Relaxed);
    std::thread::scope(|scope| {
        let forever = scope.spawn(|| {
            clock.park(None, happens);
            happens()
        });
        let long = scope.spawn(|| {
            clock.park(Some(100), happens);
            happens() && clock.now() == 3
        });
        let cycles = scope.spawn(|| {
            clock.park(Some(3), || false);
            clock.now()
        });
        std::thread::sleep(Duration::from_millis(5));
        assert!(!cycles.is_finished() && !forever.is_finished() && !long.is_finished());
        clock.advance_to(3);
        assert_eq!(cycles.join().unwrap(), 3);
        has_happened.store(true, Ordering::Relaxed);
        for thread in [&forever, &long] {
            thread.thread().unpark();
        }
        assert!(forever.join().unwrap() && long.join().unwrap());
    });
}

#[test]
fn without_a_clock_everything_is_over_and_nothing_is_late() {
    let clock = Clock::unpaced();
    assert_eq!((clock.now(), clock.next(), clock.late(0)), (Cycle::MAX, 0, Duration::ZERO));
    clock.wait(Cycle::MAX);
    clock.spin(Cycle::MAX);
}

#[test]
fn times_beyond_the_range_saturate() {
    let clock = Clock::manual(Duration::from_secs(1));
    clock.advance_to(Cycle::MAX);
    assert_eq!((clock.now(), clock.next()), (Cycle::MAX - 1, Cycle::MAX));
    assert_eq!(clock.late(0), Duration::from_nanos(u64::MAX));
}

#[test]
#[should_panic(expected = "only a manual clock can be advanced")]
fn a_running_clock_cannot_be_advanced() {
    Clock::paced(Instant::now(), CYCLE).advance_to(1);
}

#[test]
#[should_panic(expected = "a cycle takes time")]
fn a_cycle_takes_time() {
    let _ = Clock::manual(Duration::ZERO);
}

#[test]
fn a_stopped_clock_runs_from_its_start_on() {
    let clock = Clock::stopped(Duration::from_millis(1));
    let sleeper = clock.clone();
    let waiting = std::thread::spawn(move || {
        sleeper.wait(3);
        Instant::now()
    });
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!((clock.now(), clock.next(), clock.late(0)), (0, 0, Duration::ZERO));
    assert!(!waiting.is_finished() && !clock.is_over(0));
    let start = Instant::now() + Duration::from_millis(5);
    clock.start(start);
    assert_eq!(clock.next(), 0);
    let end = waiting.join().unwrap();
    assert!(end + Duration::from_micros(1) >= start + Duration::from_millis(3));
    assert!(clock.now() >= 3);
}

#[test]
fn only_a_stopped_clock_can_be_started() {
    let cycle = Duration::from_millis(1);
    let refuses = |clock: Clock| std::panic::catch_unwind(move || clock.start(Instant::now())).is_err();
    assert!(!refuses(Clock::stopped(cycle)));
    assert!(refuses(Clock::paced(Instant::now(), cycle)) && refuses(Clock::manual(cycle)) && refuses(Clock::unpaced()));
}

/// Real time, as [`Instant`] shows it before and after, for threads that read the clock all the time, sometimes, or after a pause
/// that is much longer than a comparison of the counter is valid.
#[test]
fn all_threads_see_real_time() {
    let begin = Instant::now();
    let clock = Clock::paced(begin, Duration::from_nanos(1));
    let pauses = [0, 0, 0, 10, 300, 1_100, 2_500, 20_000];
    std::thread::scope(|scope| {
        for (index, pause) in pauses.into_iter().enumerate() {
            // Whether threads share a clock or have clones makes no difference.
            let (shared, own) = (&clock, clock.clone());
            scope.spawn(move || {
                let clock = if index % 2 == 0 { shared } else { &own };
                let nanoseconds = || u64::try_from(begin.elapsed().as_nanos()).unwrap();
                let mut last = 0;
                while begin.elapsed() < Duration::from_millis(400) {
                    let before = nanoseconds();
                    let now = clock.now();
                    let after = nanoseconds();
                    assert!(
                        now + 2000 >= before && now <= after + 2000,
                        "{now} between {before} and {after}, with pauses of {pause} us"
                    );
                    assert!(now + 2000 >= last, "{now} after {last}");
                    last = now;
                    if pause > 0 {
                        std::thread::sleep(Duration::from_micros(pause));
                    }
                }
            });
        }
    });
}
