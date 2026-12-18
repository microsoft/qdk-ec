//! The latency breakdown of a shot's readouts when diagnostics are enabled,
//! recorded by the owner and the CPU workers and reported by the owner.
//!
//! Each readout is timed from the arrival of the latest input it depends on
//! (its frame's `required_input`) to its frame's completion. Each task records
//! what made it ready: an input's arrival, another task's completion, or its
//! own registration (a planner that lags the inputs). Walking those causes
//! back from the readout's frame to that arrival gives its critical path,
//! whose tasks' times from ready to done are summed by kind.

use super::constants::{FRAME, PROFILE_ARRIVALS, SYNDROME, WINDOW};
use std::time::{Duration, Instant};

#[derive(Clone, Copy)]
pub(super) enum Cause {
    Input,
    Task(usize),
    Register,
}

const PARTS: [&str; 7] = [
    "total",
    "syndrome tasks",
    "quiet window tasks",
    "decoded window tasks",
    "frame tasks",
    "before the path (registration or earlier input)",
    "path decoder solves",
];

pub(super) struct Profile {
    /// Each recent gadget's input arrival time, by gid.
    arrived: Vec<Option<(usize, Instant)>>,
    released: Vec<[Option<(Instant, Cause)>; 3]>,
    completed: Vec<[Option<Instant>; 3]>,
    solve: Vec<Option<Duration>>,
    parts: [Vec<u32>; 7],
    decodes_on_path: Vec<u32>,
    path_lengths: Vec<u32>,
    registered_starts: usize,
    solves: Vec<u32>,
    /// Each owner phase's total and longest time over passes that did work.
    phases: [(Duration, Duration); 3],
    busy: (Duration, u64, Duration),
    current: [Duration; 3],
}

fn nanoseconds(duration: Duration) -> u32 {
    u32::try_from(duration.as_nanos()).unwrap_or(u32::MAX)
}

impl Profile {
    pub fn new(slots: usize) -> Self {
        Self {
            arrived: vec![None; PROFILE_ARRIVALS],
            released: vec![[None; 3]; slots],
            completed: vec![[None; 3]; slots],
            solve: vec![None; slots],
            parts: Default::default(),
            decodes_on_path: Vec::new(),
            path_lengths: Vec::new(),
            registered_starts: 0,
            solves: Vec::new(),
            phases: [(Duration::ZERO, Duration::ZERO); 3],
            busy: (Duration::ZERO, 0, Duration::ZERO),
            current: [Duration::ZERO; 3],
        }
    }

    pub fn register(&mut self, slot: usize) {
        self.released[slot] = [None; 3];
        self.completed[slot] = [None; 3];
        self.solve[slot] = None;
    }

    /// Account the owner's time since `started` to `phase`, restarting it.
    pub fn phase(&mut self, phase: usize, started: &mut Instant) {
        let now = Instant::now();
        self.current[phase] = now - *started;
        *started = now;
    }

    /// Account an owner pass that started at `started`, if it did work.
    pub fn pass(&mut self, progressed: bool, started: Instant) {
        let current = std::mem::take(&mut self.current);
        if progressed {
            for (phase, elapsed) in self.phases.iter_mut().zip(current) {
                phase.0 += elapsed;
                phase.1 = phase.1.max(elapsed);
            }
            let elapsed = started.elapsed();
            self.busy.0 += elapsed;
            self.busy.1 += 1;
            self.busy.2 = self.busy.2.max(elapsed);
        }
    }

    pub fn arrive(&mut self, gid: usize) {
        self.arrived[gid % PROFILE_ARRIVALS] = Some((gid, Instant::now()));
    }

    pub fn ready(&mut self, task: usize, cause: Cause) {
        self.released[task / 3][task % 3] = Some((Instant::now(), cause));
    }

    /// Record the decoder solve of window `task`.
    pub fn solved(&mut self, task: usize, solve: Duration) {
        self.solve[task / 3] = Some(solve);
        self.solves.push(nanoseconds(solve));
    }

    pub fn complete(&mut self, task: usize) {
        self.completed[task / 3][task % 3] = Some(Instant::now());
    }

    /// Record the `readouts` readouts of the gadget in `slot`, whose frame just
    /// completed and depends on the input of gadget `input`; gadgets without
    /// readouts are not profiled.
    pub fn readout(&mut self, slot: usize, input: usize, readouts: usize) {
        if readouts == 0 {
            return;
        }
        let Some((_, origin)) = self.arrived[input % PROFILE_ARRIVALS].filter(|&(gid, _)| gid == input) else {
            return;
        };
        let Some(done) = self.completed[slot][FRAME] else {
            return;
        };
        let mut parts = [Duration::ZERO; 7];
        parts[0] = done - origin;
        let mut decodes = 0;
        let mut length = 0;
        let mut task = 3 * slot + FRAME;
        loop {
            let slot = task / 3;
            let kind = task % 3;
            let (Some((released, cause)), Some(completed)) = (self.released[slot][kind], self.completed[slot][kind]) else {
                break;
            };
            if completed <= origin {
                break;
            }
            length += 1;
            let start = released.max(origin);
            let late = released.saturating_duration_since(origin);
            let part = match kind {
                SYNDROME => 1,
                WINDOW if self.solve[slot].is_some() => {
                    decodes += 1;
                    parts[6] += self.solve[slot].unwrap_or_default();
                    3
                }
                WINDOW => 2,
                _ => 4,
            };
            parts[part] += completed - start;
            match cause {
                Cause::Task(previous) if !late.is_zero() => task = previous,
                Cause::Register if !late.is_zero() => {
                    self.registered_starts += 1;
                    parts[5] += late;
                    break;
                }
                _ => {
                    parts[5] += late;
                    break;
                }
            }
        }
        for (samples, part) in self.parts.iter_mut().zip(parts) {
            samples.push(nanoseconds(part));
        }
        self.decodes_on_path.push(decodes);
        self.path_lengths.push(length);
    }

    /// The profile's summary, with `most_live` gadgets live at most.
    #[must_use]
    pub fn report(&mut self, most_live: usize) -> String {
        fn summarize(name: &str, samples: &mut [u32], scale: f64) -> String {
            if samples.is_empty() {
                return format!("{name}: none");
            }
            samples.sort_unstable();
            let quantile = |q: f64| {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_precision_loss)]
                let index = ((samples.len() - 1) as f64 * q).round() as usize;
                f64::from(samples[index]) / scale
            };
            #[allow(clippy::cast_precision_loss)]
            let mean = samples.iter().map(|&value| f64::from(value)).sum::<f64>() / samples.len() as f64 / scale;
            format!(
                "{name}: mean {mean:.1} p50 {:.1} p90 {:.1} p99 {:.1} max {:.1}",
                quantile(0.5),
                quantile(0.9),
                quantile(0.99),
                quantile(1.0)
            )
        }
        let count = self.parts[0].len();
        let mut lines = vec![format!(
            "[block profile] {count} readout gadgets, microseconds from their last input; critical path by task kind \
             ({} paths started at registration)",
            self.registered_starts
        )];
        for (name, samples) in PARTS.iter().zip(self.parts.iter_mut()) {
            lines.push(format!("  {}", summarize(name, samples, 1e3)));
        }
        lines.push(format!(
            "  {}",
            summarize("decoder calls on the path", &mut self.decodes_on_path, 1.0)
        ));
        lines.push(format!("  {}", summarize("tasks on the path", &mut self.path_lengths, 1.0)));
        let calls = self.solves.len();
        lines.push(format!(
            "  {} ({calls} calls)",
            summarize("all decoder solves", &mut self.solves, 1e3)
        ));
        lines.push(format!(
            "  owner busy {:?} over {} passes (longest {:?}); at most {most_live} gadgets live",
            self.busy.0, self.busy.1, self.busy.2
        ));
        let names = ["decodes", "inputs", "entries"];
        lines.push(format!(
            "  owner: {}",
            names
                .iter()
                .zip(&self.phases)
                .map(|(name, (total, longest))| format!("{name} {total:?} (longest {longest:?})"))
                .collect::<Vec<_>>()
                .join(", ")
        ));
        lines.join("\n")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Let the clock advance, so that each recorded event is later than the previous one.
    fn pause() {
        std::thread::sleep(Duration::from_millis(2));
    }

    /// Run `kind`'s task of `slot`, readied by `cause`.
    fn run(profile: &mut Profile, slot: usize, kind: usize, cause: Cause) -> usize {
        profile.ready(3 * slot + kind, cause);
        pause();
        profile.complete(3 * slot + kind);
        3 * slot + kind
    }

    /// The statistics of the summary line starting with `name`.
    fn statistics(report: &str, name: &str) -> Vec<f64> {
        let line = report
            .lines()
            .find(|line| line.trim_start().starts_with(&format!("{name}:")))
            .unwrap_or_else(|| panic!("no {name} line in {report}"));
        line.split_whitespace().filter_map(|word| word.parse().ok()).collect()
    }

    #[test]
    fn readouts_are_attributed_along_their_critical_paths() {
        let mut profile = Profile::new(4);
        for slot in 0..4 {
            profile.register(slot);
        }
        // A decoded window between the input's syndrome and the readout's frame.
        profile.arrive(5);
        pause();
        let syndrome = run(&mut profile, 2, SYNDROME, Cause::Input);
        profile.solved(3 * 2 + WINDOW, Duration::from_micros(5));
        let window = run(&mut profile, 2, WINDOW, Cause::Task(syndrome));
        run(&mut profile, 2, FRAME, Cause::Task(window));
        profile.readout(2, 5, 1);
        // A frame registered only after its input arrived.
        profile.arrive(6);
        pause();
        run(&mut profile, 1, FRAME, Cause::Register);
        profile.readout(1, 6, 2);
        // A quiet window, readied by its input.
        profile.arrive(7);
        pause();
        let window = run(&mut profile, 3, WINDOW, Cause::Input);
        run(&mut profile, 3, FRAME, Cause::Task(window));
        profile.readout(3, 7, 1);
        // Gadgets without readouts, readouts of unknown inputs, of unfinished
        // frames, and of reused slots are skipped.
        profile.readout(3, 7, 0);
        profile.readout(3, 8, 1);
        profile.register(3);
        profile.readout(3, 7, 1);
        run(&mut profile, 0, WINDOW, Cause::Input);
        profile.readout(0, 7, 1);

        let mut started = Instant::now();
        pause();
        profile.phase(0, &mut started);
        profile.pass(true, started);
        profile.pass(false, started);
        profile.pass(true, started);
        let report = profile.report(9);
        assert!(report.starts_with("[block profile] 3 readout gadgets"), "{report}");
        assert!(report.contains("(1 paths started at registration)"), "{report}");
        assert_eq!(statistics(&report, "tasks on the path"), [2.0, 2.0, 3.0, 3.0, 3.0]);
        let decodes = statistics(&report, "decoder calls on the path");
        assert_eq!(decodes[1..], [0.0, 1.0, 1.0, 1.0]);
        assert!((decodes[0] - 1.0 / 3.0).abs() < 0.1);
        assert_eq!(statistics(&report, "all decoder solves"), [5.0; 5]);
        assert!(report.contains("(1 calls)"), "{report}");
        assert_eq!(statistics(&report, "path decoder solves")[1..], [0.0, 5.0, 5.0, 5.0]);
        // Each part a single path's task contributes to holds at least that task's pause.
        let pause = 2e3;
        for part in ["syndrome tasks", "quiet window tasks", "decoded window tasks"] {
            let values = statistics(&report, part);
            assert_eq!(values[1], 0.0, "{part}");
            assert!(values[4] >= pause, "{part}: {report}");
        }
        assert!(statistics(&report, "frame tasks")[1] >= pause);
        assert!(statistics(&report, "before the path (registration or earlier input)")[1] >= pause);
        assert!(statistics(&report, "total")[1] >= 2.0 * pause);
        assert!(report.contains("over 2 passes"), "{report}");
        assert!(report.contains("at most 9 gadgets live"), "{report}");
        assert!(!report.contains("decodes 0ns"), "{report}");
    }

    #[test]
    fn paths_start_at_the_input_when_their_tasks_were_readied_before_it() {
        let mut profile = Profile::new(2);
        for slot in 0..2 {
            profile.register(slot);
        }
        // A frame registered before its input arrived.
        profile.ready(3 + FRAME, Cause::Register);
        pause();
        profile.arrive(5);
        pause();
        profile.complete(3 + FRAME);
        profile.readout(1, 5, 1);
        // A frame readied before its input arrived by a window that finished after it.
        profile.ready(FRAME, Cause::Task(WINDOW));
        pause();
        profile.arrive(6);
        pause();
        run(&mut profile, 0, WINDOW, Cause::Input);
        profile.complete(FRAME);
        profile.readout(0, 6, 1);

        let report = profile.report(2);
        assert!(report.starts_with("[block profile] 2 readout gadgets"), "{report}");
        assert!(report.contains("(0 paths started at registration)"), "{report}");
        assert_eq!(statistics(&report, "tasks on the path"), [1.0; 5]);
    }

    #[test]
    fn empty_profiles_report_no_samples() {
        let report = Profile::new(1).report(0);
        assert!(report.starts_with("[block profile] 0 readout gadgets"), "{report}");
        for name in PARTS {
            assert!(report.contains(&format!("{name}: none")), "{report}");
        }
        assert!(report.contains("all decoder solves: none (0 calls)"), "{report}");
    }
}
