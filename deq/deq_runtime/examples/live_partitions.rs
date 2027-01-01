//! A factory for magic states on a thread of its own, which hands its patch over for each state that has passed its checks.
//!
//! One partition has the logical qubit and keeps it alive. The other one has the factory, which fails most of the time, so nobody
//! knows when the next state is ready. Still, the program does the same however fast the two threads are: this example runs it
//! several times and compares all outcomes.
//!
//! ```sh
//! cd deq/documents/tutorial/examples/live-machine
//! deq transpile toy.deq --mako p=0.003 --out toy.deq.jit
//! cargo run --release --features live --example live_partitions -- toy.deq.jit 1000
//! ```

use deq_runtime::jit::JitLibrary;
use deq_runtime::jit::sampler::checks::{CheckPlans, CheckScratch};
use deq_runtime::jit::sampler::read_library_types;
use deq_runtime::live::{GadgetLibrary, Layout, Operation, Partition, Qubit};
use deq_runtime::misc::clock::{Clock, Cycle};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::task::Poll;
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
/// By operation.
type Outcomes = BTreeMap<u64, Vec<u64>>;

const CYCLE: Duration = Duration::from_micros(5);
/// The logical qubit, and the patch for magic states.
const Q: Qubit = Qubit(0);
const M: Qubit = Qubit(1);
/// The partitions.
const LOGIC: usize = 0;
const FACTORY: usize = 1;

/// A partition with the outcomes that it has received.
struct Site {
    partition: Partition,
    outcomes: Outcomes,
}

impl Site {
    /// What a partition has to do again and again, whatever its program waits for.
    fn turn(&mut self) -> Result<()> {
        if !self.partition.turn()? {
            std::thread::yield_now();
        }
        self.partition.receive(|delivery| {
            if delivery.is_complete {
                self.outcomes.insert(delivery.placed.id, delivery.words.to_vec());
            }
        });
        Ok(())
    }

    /// Ask for a gadget that begins with `start`. Returns its id.
    fn apply(&mut self, library: &GadgetLibrary, gadget: &str, qubits: &[Qubit], start: Cycle) -> Result<u64> {
        while !self.partition.has_room(1) {
            self.turn()?;
        }
        let operation = Operation {
            start: Some(start),
            ..Operation::new(library.gadget(gadget)?, qubits)
        };
        Ok(self.partition.apply(&operation)?.id)
    }

    /// Whether the patch `M` is here in this cycle, in which the program is now.
    fn has_arrived(&mut self, from: usize, cycle: Cycle) -> Result<bool> {
        self.partition.reach(cycle);
        loop {
            match self.partition.arrival(M, from, cycle)? {
                Poll::Ready(arrival) => return Ok(arrival.is_some()),
                // The other partition is at an earlier cycle.
                Poll::Pending => self.turn()?,
            }
        }
    }

    fn finish(mut self) -> Result<Outcomes> {
        while self.partition.is_busy() {
            self.turn()?;
        }
        Ok(self.outcomes)
    }
}

/// Keep the logical qubit alive, and consume `count` states.
fn logic(mut site: Site, library: &GadgetLibrary, count: usize) -> Result<Outcomes> {
    site.apply(library, "PrepareZ", &[Q], 0)?;
    let mut now = 1;
    for _ in 0..count {
        // Nobody knows for how long, so the program asks before each cycle.
        while !site.has_arrived(FACTORY, now)? {
            site.apply(library, "Idle", &[Q], now)?;
            now += 1;
        }
        site.apply(library, "Merge", &[Q, M], now)?;
        now += 3;
        // The end is certain. Then the factory can begin again, with an empty place.
        site.partition.hand_over(M, FACTORY, now)?;
    }
    site.apply(library, "MeasureZ", &[Q], now)?;
    site.finish()
}

/// Try until the checks pass, and hand the state over, `count` times.
fn factory(mut site: Site, library: &GadgetLibrary, checks: &CheckPlans, count: usize) -> Result<Outcomes> {
    let cultivate = library.gadget_type(library.gadget("Cultivate")?);
    let (mut now, mut stabilizers, mut scratch) = (0, vec![], CheckScratch::default());
    for _ in 0..count {
        loop {
            let id = site.apply(library, "Cultivate", &[M], now)?;
            now += 2;
            while !site.outcomes.contains_key(&id) {
                site.turn()?;
            }
            let fired = checks.evaluate(cultivate, &site.outcomes[&id], &[], &mut stabilizers, &mut scratch)?;
            if fired.is_empty() {
                break;
            }
            site.partition.reach(now);
        }
        // What is decided in this cycle counts from the next one on. Until then, the patch idles.
        site.partition.reach(now);
        now += 1;
        site.partition.hand_over(M, LOGIC, now)?;
        while !site.has_arrived(LOGIC, now)? {
            now += 1;
        }
    }
    site.finish()
}

fn run(jit: &JitLibrary, count: usize, cycle: Option<Duration>) -> Result<Outcomes> {
    let mut library = GadgetLibrary::new(jit, 1)?;
    library.describe("Cultivate", &[12, 6], &[0])?;
    library.describe("Merge", &[13, 13, 20], &[0])?;
    library.idle_with("Idle")?;
    let (library, checks) = (Arc::new(library), CheckPlans::new(jit)?);
    let layout = Layout::new(vec![vec![Q], vec![M]]);
    let clock = cycle.map_or_else(Clock::unpaced, Clock::stopped);
    let partitions = Partition::divide(&layout, &clock, |_| (Arc::clone(&library), ()))?;
    let mut sites = partitions.into_iter().map(|partition| Site {
        partition,
        outcomes: Outcomes::new(),
    });
    let (first, second) = (sites.next().ok_or("two partitions")?, sites.next().ok_or("two partitions")?);
    if cycle.is_some() {
        clock.start(Instant::now());
    }
    std::thread::scope(|scope| {
        let factory = scope.spawn(|| factory(second, &library, &checks, count));
        let mut outcomes = logic(first, &library, count)?;
        outcomes.extend(factory.join().map_err(|_| "the factory has panicked")??);
        Ok(outcomes)
    })
}

fn main() -> Result<()> {
    let mut arguments = std::env::args().skip(1);
    let usage = "usage: live_partitions LIBRARY.deq.jit [STATES]";
    let jit = read_library_types(arguments.next().ok_or(usage)?)?;
    let count = arguments.next().map_or(Ok(1000), |count| count.parse())?;
    let expected = run(&jit, count, None)?;
    println!("{count} states in {} gadgets", expected.len());
    for cycle in [None, None, None, Some(CYCLE), Some(CYCLE)] {
        let begin = Instant::now();
        let is_same = run(&jit, count, cycle)? == expected;
        println!(
            "with cycles of {cycle:?}: the same outcomes: {is_same}, {:?}",
            begin.elapsed()
        );
    }
    Ok(())
}
