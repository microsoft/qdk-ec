use super::*;

#[test]
fn the_time_before_the_start_is_negative() {
    let ticker = Ticker::new(Instant::now() + Duration::from_hours(1));
    assert!((-3_600_000_000_000..-3_500_000_000_000).contains(&ticker.elapsed()));
}
