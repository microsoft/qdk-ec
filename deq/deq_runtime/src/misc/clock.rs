//! The clock of a simulated machine, in cycles.
//!
//! Cycle `c` begins when `c` cycles are over. Everything that the machine does begins and ends with a cycle, so threads that
//! share a [`Clock`] agree on what has happened without talking to each other.
//!
//! ```
//! use deq_runtime::misc::clock::Clock;
//! use std::time::Duration;
//!
//! let clock = Clock::manual(Duration::from_micros(1));
//! assert_eq!((clock.now(), clock.next()), (0, 0));
//! clock.advance_to(5);
//! // Five cycles are over. The sixth, which is cycle 5, has begun, so the next one is cycle 6.
//! assert_eq!((clock.now(), clock.next()), (5, 6));
//! assert_eq!(clock.late(3), Duration::from_micros(2));
//! ```

use crate::misc::deadline::DeadlineTimer;
use crate::misc::ticker::Ticker;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

/// A number of cycles, or the cycle that begins after that many.
pub type Cycle = u64;

/// Counts the cycles of a machine. Clones show the same time.
#[derive(Clone, Debug)]
pub struct Clock {
    cycle_ns: u64,
    pace: Pace,
}

#[derive(Clone, Debug)]
enum Pace {
    /// The start is empty until somebody starts it. Every clone has a ticker of its own.
    Paced(Arc<OnceLock<Instant>>, Box<Ticker>),
    Manual(Arc<Manual>),
    Unpaced,
}

#[derive(Debug, Default)]
struct Manual {
    /// How many cycles have begun.
    begun: Mutex<Cycle>,
    advanced: Condvar,
}

impl Manual {
    fn begun(&self) -> MutexGuard<'_, Cycle> {
        self.begun.lock().unwrap()
    }
}

impl Clock {
    /// A clock that runs by itself. Cycle 0 begins at `start`, and every cycle takes `cycle`.
    ///
    /// It does not wait for anyone: if the machine or the program needs longer to get ready, they begin with a delay. See
    /// [`Self::stopped`] for a clock that is started when everything is ready.
    ///
    /// # Panics
    /// Panics if `cycle` is zero or longer than 2^64 - 1 nanoseconds.
    #[must_use]
    pub fn paced(start: Instant, cycle: Duration) -> Self {
        let clock = Self::stopped(cycle);
        clock.start(start);
        clock
    }

    /// A clock that stands still, before cycle 0, until [`Self::start`] and then runs like [`Self::paced`].
    ///
    /// # Panics
    /// Panics like [`Self::paced`].
    #[must_use]
    pub fn stopped(cycle: Duration) -> Self {
        Self::new(cycle, Pace::Paced(Arc::default(), Box::new(Ticker::new())))
    }

    /// Let cycle 0 begin at `start`, for all clones. Threads that sleep until an early cycle can need a tenth of a millisecond to
    /// see it, so it is better if `start` is a little later than now.
    ///
    /// # Panics
    /// Panics if this clock was started before or is not one of [`Self::stopped`].
    pub fn start(&self, start: Instant) {
        let Pace::Paced(started, _) = &self.pace else {
            panic!("only a clock that runs by itself can be started");
        };
        assert!(started.set(start).is_ok(), "the clock runs already");
    }

    /// A clock that stands still, before cycle 0, until [`Self::advance_to`] moves it. `cycle` only matters for
    /// [`Self::late`].
    ///
    /// # Panics
    /// Panics like [`Self::paced`].
    #[must_use]
    pub fn manual(cycle: Duration) -> Self {
        Self::new(cycle, Pace::Manual(Arc::default()))
    }

    /// No clock: whatever is ready counts as over, and nothing is ever late.
    #[must_use]
    pub fn unpaced() -> Self {
        Self {
            cycle_ns: 1,
            pace: Pace::Unpaced,
        }
    }

    fn new(cycle: Duration, pace: Pace) -> Self {
        assert!(!cycle.is_zero(), "a cycle takes time");
        Self {
            cycle_ns: u64::try_from(cycle.as_nanos()).expect("a cycle of fewer than 2^64 nanoseconds"),
            pace,
        }
    }

    /// Let `over` cycles be over, unless more are already, so that cycle `over` begins.
    ///
    /// # Panics
    /// Panics if this is not a [`Self::manual`] clock.
    pub fn advance_to(&self, over: Cycle) {
        let Pace::Manual(manual) = &self.pace else {
            panic!("only a manual clock can be advanced");
        };
        let mut begun = manual.begun();
        *begun = (*begun).max(over.saturating_add(1));
        manual.advanced.notify_all();
    }

    /// How many cycles are over; [`Cycle::MAX`] for [`Self::unpaced`].
    #[must_use]
    pub fn now(&self) -> Cycle {
        match self.pace {
            Pace::Unpaced => Cycle::MAX,
            _ => self.next().saturating_sub(1),
        }
    }

    /// The first cycle that has not begun, which is the earliest one that a decision made now can affect; always 0 for
    /// [`Self::unpaced`].
    #[must_use]
    pub fn next(&self) -> Cycle {
        match &self.pace {
            Pace::Paced(start, ticker) => {
                elapsed(start, ticker).map_or(0, |elapsed| (elapsed / self.cycle_ns).saturating_add(1))
            }
            Pace::Manual(manual) => *manual.begun(),
            Pace::Unpaced => 0,
        }
    }

    /// For how long `over` cycles have been over; zero if they are not.
    #[must_use]
    pub fn late(&self, over: Cycle) -> Duration {
        match &self.pace {
            Pace::Paced(start, ticker) => {
                let elapsed = elapsed(start, ticker).unwrap_or(0);
                Duration::from_nanos(elapsed.saturating_sub(self.nanoseconds(over)))
            }
            Pace::Manual(_) => self.duration(self.now().saturating_sub(over)),
            Pace::Unpaced => Duration::ZERO,
        }
    }

    /// Wait until `over` cycles are over. Sleeps, except for a short time before the end, which keeps the delay low.
    ///
    /// Do not call this from an async task.
    ///
    /// # Panics
    /// Panics if another thread has panicked while it advanced the clock.
    pub fn wait(&self, over: Cycle) {
        if let Pace::Manual(manual) = &self.pace {
            let begun = manual.begun();
            drop(manual.advanced.wait_while(begun, |begun| *begun <= over).unwrap());
        } else {
            self.park(Some(over), || false);
        }
    }

    /// Like [`Self::wait`], or forever if `over` is `None`, but only until `is_enough`. Whoever makes that true has to unpark the
    /// thread afterwards.
    pub(crate) fn park(&self, over: Option<Cycle>, is_enough: impl Fn() -> bool) {
        while !is_enough() && !over.is_some_and(|over| self.is_over(over)) {
            match over.map(|over| self.rest(over)) {
                None => std::thread::park(),
                Some(Duration::ZERO) => std::hint::spin_loop(),
                Some(rest) => std::thread::park_timeout(rest),
            }
        }
    }

    /// For how long a thread can sleep that waits until `over` cycles are over, as it takes some time to wake up.
    fn rest(&self, over: Cycle) -> Duration {
        let elapsed = match &self.pace {
            Pace::Paced(start, ticker) => start.get().map(|&start| ticker.elapsed(start)),
            Pace::Manual(_) => None,
            Pace::Unpaced => return Duration::ZERO,
        };
        let Some(elapsed) = elapsed else {
            // Whoever moves or starts the clock does not know this thread, so it has to look now and then.
            return Duration::from_micros(100);
        };
        let left = self.nanoseconds(over).saturating_add_signed(-elapsed);
        Duration::from_nanos(left).saturating_sub(DeadlineTimer::BLOCKING_PRECISION_WINDOW)
    }

    /// Like [`Self::wait`], but without sleeping, for a thread with a CPU of its own: a sleeping thread wakes up late.
    pub fn spin(&self, over: Cycle) {
        while !self.is_over(over) {
            std::hint::spin_loop();
        }
    }

    /// Whether `over` cycles are over, which is so for 0 once the clock has started.
    fn is_over(&self, over: Cycle) -> bool {
        matches!(self.pace, Pace::Unpaced) || self.next() > over
    }

    /// How long so many cycles take.
    pub(crate) fn duration(&self, cycles: Cycle) -> Duration {
        Duration::from_nanos(self.nanoseconds(cycles))
    }

    fn nanoseconds(&self, cycles: Cycle) -> u64 {
        cycles.saturating_mul(self.cycle_ns)
    }
}

/// Nanoseconds since the start, if it is over.
fn elapsed(start: &OnceLock<Instant>, ticker: &Ticker) -> Option<u64> {
    u64::try_from(ticker.elapsed(*start.get()?)).ok()
}

#[cfg(test)]
#[path = "../../tests/unit/clock_test.rs"]
mod tests;
