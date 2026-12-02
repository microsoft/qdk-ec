//! The latency breakdown of a shot's readouts when diagnostics are enabled,
//! recorded by the owner and the CPU workers and reported by the owner.
//!
//! Each readout is timed from the arrival of the latest input it depends on
//! (its frame's `required_input`) to its frame's completion. Each task records
//! what made it ready: an input's arrival, another task's completion, or its
//! own registration (a planner that lags the inputs). Walking those causes
//! back from the readout's frame to that arrival gives its critical path,
//! whose tasks' times from ready to done are summed by kind.

use super::tasks::{FRAME, SYNDROME, WINDOW};
use std::time::{Duration, Instant};

/// Whether the shot records a profile: with `DEQ_TRACE_DIAGNOSTICS=1`.
pub(super) fn enabled() -> bool {
    #[cfg(feature = "cli")]
    return crate::misc::fastrace::system_diagnostics_enabled();
    #[cfg(not(feature = "cli"))]
    false
}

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

/// Recent gadgets whose input arrival times are kept, by gid.
const ARRIVALS: usize = 1 << 20;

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
            arrived: vec![None; ARRIVALS],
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
        self.arrived[gid % ARRIVALS] = Some((gid, Instant::now()));
    }

    pub fn ready(&mut self, task: usize, cause: Cause) {
        self.released[task / 3][task % 3] = Some((Instant::now(), cause));
    }

    pub fn solved(&mut self, slot: usize, solve: Duration) {
        self.solve[slot] = Some(solve);
        self.solves.push(nanoseconds(solve));
    }

    pub fn complete(&mut self, slot: usize, kind: usize) {
        self.completed[slot][kind] = Some(Instant::now());
    }

    /// Record the readouts of the gadget in `slot`, whose frame just completed
    /// and depends on the input of gadget `input`.
    pub fn readout(&mut self, slot: usize, input: usize) {
        let Some((_, origin)) = self.arrived[input % ARRIVALS].filter(|&(gid, _)| gid == input) else {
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
                Cause::Task(previous) if released > origin => task = previous,
                Cause::Register if released > origin => {
                    self.registered_starts += 1;
                    parts[5] += released - origin;
                    break;
                }
                _ => {
                    parts[5] += start - origin;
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

    pub fn report(&mut self, most_live: usize) {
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
        eprintln!("{}", lines.join("\n"));
    }
}
