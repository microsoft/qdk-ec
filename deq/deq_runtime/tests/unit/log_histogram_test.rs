use super::*;

#[test]
fn buckets_tile_the_latencies_within_a_sixteenth() {
    let mut next = 0;
    for bucket in 0..BUCKETS {
        let (lower, upper) = bounds(bucket);
        assert_eq!(lower, next, "bucket {bucket} leaves a gap");
        assert!(upper >= lower);
        #[allow(clippy::cast_precision_loss)]
        let width = (upper - lower) as f64 / lower.max(1) as f64;
        assert!(width <= 1.0 / 16.0, "bucket {bucket} spans {lower}..={upper}");
        assert_eq!(super::bucket(lower), bucket);
        assert_eq!(super::bucket(upper), bucket);
        if upper == u64::MAX {
            assert_eq!(bucket, BUCKETS - 1);
            return;
        }
        next = upper + 1;
    }
    panic!("the buckets end before u64::MAX");
}

#[test]
fn quantiles_separate_latencies_ten_percent_apart_and_merge() {
    let mut fast = LogHistogram::default();
    fast.add(1_000_000, 99);
    let mut slow = LogHistogram::default();
    slow.add(1_100_000, 1);
    fast.merge(&slow);
    assert_eq!(fast.count(), 100);
    assert!(fast.quantile_us(0.99) < 1_000.0 * 1.0625);
    assert!((fast.quantile_us(1.0) - 1_100.0).abs() < 1e-9);
    assert!((fast.mean_us() - 1_001.0).abs() < 1e-9);
    let json = fast.to_json();
    assert_eq!(json["max_us"], 1_100.0);
    let buckets = json["buckets"].as_array().unwrap();
    assert_eq!(buckets.len(), 2);
    assert_eq!(buckets.iter().map(|bucket| bucket[2].as_u64().unwrap()).sum::<u64>(), 100);
    fast.clear();
    assert_eq!(fast.count(), 0);
    assert!(fast.quantile_us(0.5).is_nan());
}
