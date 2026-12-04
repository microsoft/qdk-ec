//! Latency over time: the `from_latest_input` latency of each run of a fixed
//! number of consecutive readouts, written as one JSON line per run.
//!
//! The readout thread, whose timing is measured, only counts each latency into
//! a small histogram; a writer thread computes the statistics, writes them, and
//! hands the cleared histogram back.

use crate::misc::log_histogram::LogHistogram;
use std::io::Write as _;
use std::path::Path;
use std::sync::mpsc;
use std::time::Duration;

/// A run of readouts to summarize.
struct Run {
    shot: usize,
    /// Readouts of the shot up to the end of the run.
    readouts: u64,
    /// Arrival of the run's last readout, since the shot's time zero.
    elapsed: Duration,
    histogram: LogHistogram,
}

pub(super) struct LatencySeries {
    per_run: u64,
    current: LogHistogram,
    runs: Option<mpsc::Sender<Run>>,
    recycled: mpsc::Receiver<LogHistogram>,
    writer: Option<std::thread::JoinHandle<Result<(), String>>>,
}

impl LatencySeries {
    /// Write a line to `path` for every `per_run` readouts.
    pub fn create(path: &Path, per_run: u64) -> Result<Self, String> {
        if per_run == 0 {
            return Err("latency_series_readouts must be positive".into());
        }
        let file = std::fs::File::create(path).map_err(|error| format!("{}: {error}", path.display()))?;
        let (runs, received) = mpsc::channel::<Run>();
        let (recycle, recycled) = mpsc::channel();
        let writer = std::thread::Builder::new()
            .name("deq-latency-series".into())
            .spawn(move || {
                let mut file = std::io::BufWriter::new(file);
                for mut run in received {
                    let mut line = run.histogram.to_json();
                    line["shot"] = serde_json::json!(run.shot);
                    line["readouts"] = serde_json::json!(run.readouts);
                    line["elapsed_s"] = serde_json::json!(run.elapsed.as_secs_f64());
                    writeln!(file, "{line}")
                        .and_then(|()| file.flush())
                        .map_err(|error| error.to_string())?;
                    run.histogram.clear();
                    let _ = recycle.send(run.histogram);
                }
                Ok(())
            })
            .map_err(|error| error.to_string())?;
        Ok(Self {
            per_run,
            current: LogHistogram::default(),
            runs: Some(runs),
            recycled,
            writer: Some(writer),
        })
    }

    /// Count a readout's latency; `readouts` counts the shot's readouts so far.
    pub fn add(&mut self, shot: usize, latency_ns: u64, weight: u64, readouts: u64, elapsed: Duration) {
        self.current.add(latency_ns, weight);
        if self.current.count() >= self.per_run {
            self.end_run(shot, readouts, elapsed);
        }
    }

    /// Summarize the readouts counted since the last line, if any.
    pub fn end_run(&mut self, shot: usize, readouts: u64, elapsed: Duration) {
        if self.current.count() == 0 {
            return;
        }
        let fresh = self.recycled.try_recv().unwrap_or_default();
        let histogram = std::mem::replace(&mut self.current, fresh);
        if let Some(runs) = &self.runs {
            let _ = runs.send(Run {
                shot,
                readouts,
                elapsed,
                histogram,
            });
        }
    }

    /// Write every pending line.
    pub fn finish(mut self) -> Result<(), String> {
        self.runs.take();
        self.writer.take().map_or(Ok(()), |writer| {
            writer.join().map_err(|_| "the latency series writer panicked".to_string())?
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_run_reports_its_own_readouts() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("series.jsonl");
        let mut series = LatencySeries::create(&path, 100).unwrap();
        for index in 0..250_u64 {
            // The second run is ten times slower than the first.
            let latency = if index < 100 { 1_000 } else { 10_000 };
            series.add(0, latency, 1, index + 1, Duration::from_millis(index));
        }
        series.end_run(0, 250, Duration::from_millis(250));
        series.finish().unwrap();
        let lines: Vec<serde_json::Value> = std::fs::read_to_string(&path)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[0]["readouts"], 100);
        assert_eq!(lines[0]["samples"], 100);
        assert!((lines[0]["mean_us"].as_f64().unwrap() - 1.0).abs() < 1e-9);
        assert!((lines[1]["p9999_us"].as_f64().unwrap() - 10.0).abs() < 0.1);
        assert_eq!(lines[2]["samples"], 50);
        assert_eq!(lines[2]["readouts"], 250);
    }
}
