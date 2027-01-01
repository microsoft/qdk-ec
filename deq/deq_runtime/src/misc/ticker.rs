//! The time since an instant; with the feature `live`, from the processor's time stamp counter where the system trusts it.
//!
//! Reading the counter takes a third of the time of [`Instant::now`], but both drift apart: the counter is calibrated only roughly,
//! and where a time service corrects the system's clock, `Instant` can run faster or slower by a thousandth for some seconds. A
//! [`Ticker`] therefore compares them every 100 microseconds. Everything that reads the same ticker, or `Instant`, then agrees up
//! to less than a microsecond.
//!
//! Every clone compares them for itself. If threads shared the result, all of them would wait for its cache line whenever it changes.

#[cfg(feature = "live")]
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// The processor's counter, and how it is corrected.
#[cfg(feature = "live")]
struct Counter {
    anchor: fastant::Anchor,
    /// The time since the start minus the time that the counter shows, in nanoseconds.
    offset: AtomicI64,
    /// Until the counter shows this time.
    valid: AtomicU64,
}

#[cfg(feature = "live")]
impl std::fmt::Debug for Counter {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("Counter")
    }
}

#[cfg(feature = "live")]
impl Counter {
    /// How long an offset is used. In this time, both drift apart by a few nanoseconds, or 100 while the system's clock is corrected.
    const PERIOD: u64 = 100_000;
    /// If a comparison takes longer, something came between, and it is not exact.
    const PATIENCE: u64 = 150;
    /// In `valid` while a thread writes `offset`; the others use the exact time until it is done.
    const WRITING: u64 = 0;

    fn new() -> Self {
        Self {
            anchor: fastant::Anchor::new(),
            offset: AtomicI64::new(0),
            valid: AtomicU64::new(1),
        }
    }

    /// In nanoseconds since any time.
    fn read(&self) -> u64 {
        // The way over a `Duration` would take half as long as to read the counter.
        fastant::Instant::now().as_unix_nanos(&self.anchor)
    }

    /// The time since the start when the counter shows `first`. `compare` reads the exact time, and then the counter again.
    fn corrected(&self, first: u64, compare: impl FnOnce() -> (i64, u64)) -> i64 {
        // An offset is for the time around its comparison. A counter can jump, for example if a virtual machine moves.
        let valid = self.valid.load(Ordering::Acquire);
        if (1..=2 * Self::PERIOD).contains(&valid.wrapping_sub(first)) {
            let offset = self.offset.load(Ordering::Acquire);
            // Otherwise the offset can be that of another comparison, if this thread was interrupted.
            if self.valid.load(Ordering::Relaxed) == valid {
                return first.cast_signed() + offset;
            }
        }
        let (exact, last) = compare();
        // Only one thread writes, and only if nobody has compared since: an interrupted thread has an old offset.
        if last.abs_diff(first) <= Self::PATIENCE
            && valid != Self::WRITING
            && self
                .valid
                .compare_exchange(valid, Self::WRITING, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
        {
            // Whoever sees this offset sees that `valid` has changed.
            self.offset
                .store(exact - first.midpoint(last).cast_signed(), Ordering::Release);
            self.valid.store(last + Self::PERIOD, Ordering::Release);
        }
        exact
    }
}

/// In cache lines of its own, as it changes.
#[repr(align(128))]
#[derive(Debug)]
pub(super) struct Ticker {
    /// Nothing if it is not reliable or not supported.
    #[cfg(feature = "live")]
    counter: Option<Counter>,
}

impl Clone for Ticker {
    fn clone(&self) -> Self {
        Self::new()
    }
}

impl Ticker {
    pub(super) fn new() -> Self {
        Self {
            #[cfg(feature = "live")]
            counter: fastant::is_tsc_available().then(Counter::new),
        }
    }

    /// Nanoseconds since `start`, which is the same in every call; negative before it.
    pub(super) fn elapsed(&self, start: Instant) -> i64 {
        #[cfg(feature = "live")]
        if let Some(counter) = &self.counter {
            return counter.corrected(counter.read(), || (exact(start), counter.read()));
        }
        exact(start)
    }
}

fn exact(start: Instant) -> i64 {
    let now = Instant::now();
    let nanoseconds = |duration: Duration| i64::try_from(duration.as_nanos()).unwrap_or(i64::MAX);
    let since = now.checked_duration_since(start).map(nanoseconds);
    since.unwrap_or_else(|| -nanoseconds(start.duration_since(now)))
}

#[cfg(all(test, feature = "live"))]
#[path = "../../tests/unit/ticker_test.rs"]
mod tests;
