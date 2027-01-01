//! The time since an instant.

use std::time::{Duration, Instant};

#[derive(Debug)]
pub(super) struct Ticker {
    pub(super) start: Instant,
}

impl Ticker {
    pub(super) fn new(start: Instant) -> Self {
        Self { start }
    }

    /// Nanoseconds since the start; negative before it.
    pub(super) fn elapsed(&self) -> i64 {
        let now = Instant::now();
        let nanoseconds = |duration: Duration| i64::try_from(duration.as_nanos()).unwrap_or(i64::MAX);
        let since = now.checked_duration_since(self.start).map(nanoseconds);
        since.unwrap_or_else(|| -nanoseconds(self.start.duration_since(now)))
    }
}

#[cfg(test)]
#[path = "../../tests/unit/ticker_test.rs"]
mod tests;
