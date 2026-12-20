//! Latency histograms with a fixed relative precision at every scale.
//!
//! Latencies below 16 ns are counted exactly; above, each power of two is
//! split into 16 equal buckets, so a bucket spans at most 6.25% of its values
//! and latencies 10% apart fall in different buckets, from nanoseconds to
//! hours, in under 1,000 buckets.

/// Buckets per power of two, as a power of two.
const SUB_BUCKET_BITS: u32 = 4;
const SUB_BUCKETS: u64 = 1 << SUB_BUCKET_BITS;
const BUCKETS: usize = (64 - SUB_BUCKET_BITS as usize + 1) << SUB_BUCKET_BITS;

/// The bucket counting `nanoseconds`.
fn bucket(nanoseconds: u64) -> usize {
    if nanoseconds >> SUB_BUCKET_BITS == 0 {
        return usize::try_from(nanoseconds).unwrap();
    }
    let exponent = nanoseconds.ilog2();
    let offset = (nanoseconds >> (exponent - SUB_BUCKET_BITS)) & (SUB_BUCKETS - 1);
    usize::try_from(u64::from(exponent - SUB_BUCKET_BITS + 1) * SUB_BUCKETS + offset).unwrap()
}

/// The smallest and largest latency, in nanoseconds, counted in `bucket`.
fn bounds(bucket: usize) -> (u64, u64) {
    let bucket = u64::try_from(bucket).unwrap();
    if bucket >> SUB_BUCKET_BITS == 0 {
        return (bucket, bucket);
    }
    let shift = bucket / SUB_BUCKETS - 1;
    let offset = bucket % SUB_BUCKETS;
    let lower = u128::from(SUB_BUCKETS + offset) << shift;
    let upper = (u128::from(SUB_BUCKETS + offset + 1) << shift) - 1;
    (u64::try_from(lower).unwrap(), u64::try_from(upper).unwrap_or(u64::MAX))
}

/// Weighted latencies, in nanoseconds, with their exact mean and maximum.
#[derive(Clone, Debug)]
pub struct LogHistogram {
    counts: Vec<u64>,
    count: u64,
    total_ns: u128,
    max_ns: u64,
}

impl Default for LogHistogram {
    fn default() -> Self {
        Self {
            counts: vec![0; BUCKETS],
            count: 0,
            total_ns: 0,
            max_ns: 0,
        }
    }
}

impl LogHistogram {
    /// Count `weight` latencies of `nanoseconds`.
    pub fn add(&mut self, nanoseconds: u64, weight: u64) {
        self.counts[bucket(nanoseconds)] += weight;
        self.count += weight;
        self.total_ns += u128::from(nanoseconds) * u128::from(weight);
        self.max_ns = self.max_ns.max(nanoseconds);
    }

    /// Count every latency of `other` as well.
    pub fn merge(&mut self, other: &Self) {
        for (target, &count) in self.counts.iter_mut().zip(&other.counts) {
            *target += count;
        }
        self.count += other.count;
        self.total_ns += other.total_ns;
        self.max_ns = self.max_ns.max(other.max_ns);
    }

    /// Forget every latency, keeping the table.
    pub fn clear(&mut self) {
        self.counts.fill(0);
        self.count = 0;
        self.total_ns = 0;
        self.max_ns = 0;
    }

    /// The number of latencies counted.
    #[must_use]
    pub fn count(&self) -> u64 {
        self.count
    }

    /// The exact mean latency in microseconds; NaN when empty.
    #[must_use]
    pub fn mean_us(&self) -> f64 {
        if self.count == 0 {
            return f64::NAN;
        }
        #[allow(clippy::cast_precision_loss)]
        let mean = self.total_ns as f64 / self.count as f64 / 1e3;
        mean
    }

    /// The largest latency of the bucket holding quantile `quantile`, at most
    /// the largest latency counted, in microseconds; NaN when empty.
    #[must_use]
    pub fn quantile_us(&self, quantile: f64) -> f64 {
        if self.count == 0 {
            return f64::NAN;
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_precision_loss)]
        let rank = ((quantile * self.count as f64).ceil() as u64).clamp(1, self.count);
        let mut seen = 0;
        for (bucket, &count) in self.counts.iter().enumerate() {
            seen += count;
            if seen >= rank {
                #[allow(clippy::cast_precision_loss)]
                return bounds(bucket).1.min(self.max_ns) as f64 / 1e3;
            }
        }
        unreachable!("the counts sum to the count")
    }

    /// Summary statistics and every nonempty bucket, as
    /// `[smallest_ns, largest_ns, count]`.
    #[must_use]
    pub fn to_json(&self) -> serde_json::Value {
        let buckets: Vec<[u64; 3]> = self
            .counts
            .iter()
            .enumerate()
            .filter(|&(_, &count)| count > 0)
            .map(|(bucket, &count)| {
                let (lower, upper) = bounds(bucket);
                [lower, upper, count]
            })
            .collect();
        #[allow(clippy::cast_precision_loss)]
        let maximum = self.max_ns as f64 / 1e3;
        serde_json::json!({
            "samples": self.count,
            "mean_us": self.mean_us(),
            "median_us": self.quantile_us(0.5),
            "p90_us": self.quantile_us(0.9),
            "p99_us": self.quantile_us(0.99),
            "p999_us": self.quantile_us(0.999),
            "p9999_us": self.quantile_us(0.9999),
            "max_us": if self.count == 0 { f64::NAN } else { maximum },
            "buckets": buckets,
        })
    }
}

#[cfg(test)]
#[path = "../../tests/unit/log_histogram_test.rs"]
mod tests;
