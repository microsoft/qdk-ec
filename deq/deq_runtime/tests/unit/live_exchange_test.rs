use super::super::fixture::live_library;
use super::*;
use crate::live::{GadgetLibrary, Layout, Operation, Partition};
use crate::misc::clock::Clock;
use rand::{RngExt as _, SeedableRng as _};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap};
use std::time::{Duration, Instant};

type Rng = rand_xoshiro::Xoshiro256StarStar;

const Q: Qubit = Qubit(1);

fn exchanges(partitions: usize) -> Vec<Exchange> {
    Exchange::all(partitions, 2).collect()
}

fn place(free: Cycle) -> Place {
    let mut place = Place::default();
    place.free = free;
    place
}

#[test]
fn a_qubit_arrives_in_its_cycle_however_fast_the_others_are() {
    for is_fast in [true, false] {
        let mut all = exchanges(3);
        let [owner, other, third] = &mut all[..] else { unreachable!() };
        other.reach(6);
        // The owner could still decide about cycle 5.
        owner.reach(4);
        assert_eq!(other.arrival(Q, 0, 4).unwrap(), Poll::Ready(None));
        assert_eq!(other.arrival(Q, 0, 5).unwrap(), Poll::Pending);
        owner.hand_over(Q, 1, 7, place(6)).unwrap();
        owner.reach(if is_fast { 100 } else { 5 });
        assert_eq!(other.arrival(Q, 0, 5).unwrap(), Poll::Ready(None));
        let early = other.arrival(Q, 0, 6).unwrap();
        assert_eq!(early, if is_fast { Poll::Ready(None) } else { Poll::Pending });
        owner.reach(8);
        // It is for somebody else.
        third.reach(8);
        assert_eq!(third.arrival(Q, 0, 8).unwrap(), Poll::Ready(None));
        other.reach(9);
        assert_eq!(other.arrival(Qubit(0), 0, 8).unwrap(), Poll::Ready(None));
        // Whoever asks late gets the cycle, too.
        assert_eq!(other.arrival(Q, 0, 8).unwrap(), Poll::Ready(Some((7, place(6)))));
        assert_eq!(other.arrival(Q, 0, 8).unwrap(), Poll::Ready(None));
        // It can come back.
        other.hand_over(Q, 0, 10, place(8)).unwrap();
        other.reach(200);
        owner.reach(200);
        assert_eq!(owner.arrival(Q, 1, 200).unwrap(), Poll::Ready(Some((10, place(8)))));
    }
}

/// So the one that has decided least never waits.
#[test]
fn a_partition_asks_only_about_what_it_has_decided() {
    let mut pair = exchanges(2);
    pair[0].reach(20);
    pair[1].reach(5);
    let error = pair[1].arrival(Q, 0, 6).unwrap_err().to_string();
    assert_eq!(
        error,
        "who asks about cycle 6 has to decide up to it first, and not only to cycle 5"
    );
    assert_eq!(pair[1].arrival(Q, 0, 5).unwrap(), Poll::Ready(None));
    assert_eq!(pair[0].arrival(Q, 1, 6).unwrap(), Poll::Pending);
}

/// Two threads pass a qubit to and fro and look for it all the time. It never arrives in an earlier cycle than it should.
#[test]
fn a_qubit_arrives_in_its_cycle_in_threads() {
    const TURNS: u64 = 100_000;
    let begin = Instant::now();
    let mut pair = exchanges(2);
    std::thread::scope(|scope| {
        for (index, mut own) in pair.drain(..).enumerate() {
            scope.spawn(move || {
                // Both know when it changes: after one to four cycles.
                let (mut now, mut expected) = (0, 0);
                for turn in 0..TURNS {
                    let other = 1 - index;
                    let is_owner = turn % 2 == index as u64;
                    let next = expected + 1 + turn * turn % 4;
                    if is_owner {
                        now = expected;
                        own.reach(now);
                        own.hand_over(Q, other, next, place(turn)).unwrap();
                    } else {
                        loop {
                            now += 1;
                            own.reach(now);
                            let mut arrival = own.arrival(Q, other, now).unwrap();
                            while arrival.is_pending() {
                                assert!(begin.elapsed() < Duration::from_secs(60), "they wait for each other");
                                std::thread::yield_now();
                                arrival = own.arrival(Q, other, now).unwrap();
                            }
                            if arrival != Poll::Ready(None) {
                                assert_eq!((now, arrival), (next, Poll::Ready(Some((next, place(turn))))), "turn {turn}");
                                break;
                            }
                            assert!(now < next, "turn {turn}");
                        }
                    }
                    expected = next;
                }
                own.reach(Cycle::MAX);
            });
        }
    });
}

#[test]
fn a_partition_does_not_go_back() {
    let mut pair = exchanges(2);
    pair[0].reach(5);
    pair[0].reach(3);
    pair[1].reach(5);
    assert_eq!(pair[1].arrival(Q, 0, 5).unwrap(), Poll::Ready(None));
    for at in [3, 5] {
        let error = pair[0].hand_over(Q, 1, at, place(0)).unwrap_err().to_string();
        assert_eq!(
            error,
            format!("qubit 1 cannot arrive in cycle {at}, as everything is decided up to cycle 5")
        );
    }
    pair[0].hand_over(Q, 1, 6, place(0)).unwrap();
}

/// How soon the program learns of its mistake depends on the others, but it never gets the qubit.
#[test]
fn a_qubit_does_not_come_from_somebody_else() {
    for is_fast in [true, false] {
        let mut all = exchanges(3);
        let [first, second, third] = &mut all[..] else {
            unreachable!()
        };
        first.hand_over(Q, 1, 1, place(1)).unwrap();
        first.reach(20);
        second.reach(10);
        assert_eq!(second.arrival(Q, 0, 10).unwrap(), Poll::Ready(Some((1, place(1)))));
        third.reach(20);
        if !is_fast {
            assert_eq!(third.arrival(Q, 0, 20).unwrap(), Poll::Ready(None));
        }
        second.hand_over(Q, 2, 11, place(11)).unwrap();
        second.reach(20);
        let error = third.arrival(Q, 0, 20).unwrap_err().to_string();
        assert_eq!(error, "qubit 1 comes from partition 1, and not from partition 0");
        assert_eq!(third.arrival(Q, 1, 20).unwrap(), Poll::Ready(Some((11, place(11)))));
    }
}

#[test]
fn only_another_partition_can_have_or_get_a_qubit() {
    let mut pair = exchanges(2);
    for index in [0, 2] {
        let expected = format!("{index} is not another partition");
        assert_eq!(pair[0].hand_over(Q, index, 1, place(0)).unwrap_err().to_string(), expected);
        assert_eq!(pair[0].arrival(Q, index, 0).unwrap_err().to_string(), expected);
    }
}

#[test]
fn a_patch_is_sampled_by_its_new_partition_once_the_old_one_has_left_it() {
    let library = Arc::new(live_library(false));
    let layout = Layout::new(vec![vec![Qubit(0)], vec![Qubit(1)]]);
    let mut partitions = Partition::divide(&layout, &Clock::unpaced(), |_| (Arc::clone(&library), ())).unwrap();
    let [owner, other] = &mut partitions[..] else { unreachable!() };
    let apply = |partition: &mut Partition, gadget: &str, qubit, start| {
        let qubits = [Qubit(qubit)];
        let operation = Operation {
            start: Some(start),
            ..Operation::new(library.gadget(gadget).unwrap(), &qubits)
        };
        partition.apply(&operation).map(|_| ())
    };
    assert_eq!(owner.unsampled(), None);
    apply(owner, "Prepare", 0, 4).unwrap();
    assert_eq!(owner.unsampled(), Some(4));
    let refusal = owner.hand_over(Qubit(0), 1, 4).unwrap_err().to_string();
    assert_eq!(refusal, "qubit 0 is busy until cycle 5");
    owner.hand_over(Qubit(0), 1, 5).unwrap();
    for error in [apply(owner, "Idle", 0, 5), owner.hand_over(Qubit(0), 1, 6)] {
        assert_eq!(error.unwrap_err().to_string(), "qubit 0 belongs to another partition");
    }
    owner.reach(5);
    other.reach(5);
    assert_eq!(other.arrival(Qubit(0), 0, 5).unwrap(), Poll::Ready(Some(5)));
    apply(other, "Idle", 0, 9).unwrap();
    assert!(!other.turn().unwrap());
    assert_eq!(other.unsampled(), Some(9));
    apply(other, "Prepare", 1, 7).unwrap();
    assert_eq!(other.unsampled(), Some(7));
    // What waits for a patch is not a reason to sample what begins later.
    assert!(!other.turn_until(6).unwrap() && other.turn_until(7).unwrap() && !other.turn().unwrap());
    assert_eq!(other.unsampled(), Some(9));
    assert!(owner.turn().unwrap() && !other.turn_until(8).unwrap());
    while owner.turn().unwrap() || other.turn().unwrap() {}
    assert_eq!(other.unsampled(), None);
}

// A program on pairs of qubits ---------------------------------------------------------------------------------------

/// Pairs of qubits that go through a gadget together, in an order that is known, and the partition that does it. For how long a
/// qubit then has to rest depends on the outcomes. A qubit that waits for its partner idles.
struct Pairs {
    pairs: Vec<([Qubit; 2], usize)>,
    qubits: usize,
    /// The program does not ask for idling, so qubits are handed over while they wait in gadgets that are inserted, and some of
    /// them rest for very long.
    is_lazy: bool,
}

impl Pairs {
    fn random(rng: &mut Rng, qubits: u32, count: usize, is_lazy: bool) -> Self {
        let pairs = (0..count).map(|_| {
            let first = rng.random_range(0..qubits);
            let second = (first + rng.random_range(1..qubits)) % qubits;
            ([first, second].map(Qubit), 0)
        });
        Self {
            pairs: pairs.collect(),
            qubits: qubits as usize,
            is_lazy,
        }
    }

    fn divided(&self, mut partition: impl FnMut(usize) -> usize) -> Self {
        let pairs = self.pairs.iter().enumerate();
        Self {
            pairs: pairs.map(|(index, (qubits, _))| (*qubits, partition(index))).collect(),
            ..*self
        }
    }

    /// The pair of a qubit after number `index`, or its first one.
    fn next(&self, qubit: Qubit, index: Option<usize>) -> Option<usize> {
        let first = index.map_or(0, |index| index + 1);
        (first..self.pairs.len()).find(|&index| self.pairs[index].0.contains(&qubit))
    }

    /// The partition of the pair before.
    fn from(&self, qubit: Qubit, index: usize) -> usize {
        let before = (0..index).rev().find(|&index| self.pairs[index].0.contains(&qubit));
        self.partition(before.expect("a pair before"))
    }

    fn partition(&self, index: usize) -> usize {
        self.pairs[index].1
    }

    fn rest(&self, random: u64) -> Cycle {
        match random & 7 {
            7 if self.is_lazy => 300,
            few if self.is_lazy => 3 * few * few,
            few => few,
        }
    }

    fn layout(&self, partitions: usize) -> Layout {
        let mut parts = vec![vec![]; partitions];
        for qubit in (0..self.qubits as u32).map(Qubit) {
            parts[self.next(qubit, None).map_or(0, |index| self.partition(index))].push(qubit);
        }
        Layout::new(parts)
    }
}

/// What happens in a cycle, in this order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Event {
    /// A pair is done.
    End(usize),
    /// Look for a qubit for a pair, or know that it has rested.
    Look(Qubit, usize),
    Rested(Qubit, usize),
    /// Begin with the pair, or idle.
    Wait(Qubit, usize),
}

/// The program of one partition.
struct Runner<'a> {
    pairs: &'a Pairs,
    index: usize,
    library: Arc<GadgetLibrary>,
    partition: Partition,
    events: BinaryHeap<Reverse<(Cycle, Event)>>,
    /// The qubits that are here, for the pair that they wait for.
    present: HashMap<Qubit, usize>,
    begun: HashMap<usize, u64>,
    outcomes: BTreeMap<u64, Vec<u64>>,
}

/// For how many cycles after its end nothing can happen with a pair, as the program needs them to react.
const REACTION: Cycle = 3;

impl<'a> Runner<'a> {
    fn new(pairs: &'a Pairs, index: usize, library: Arc<GadgetLibrary>, partition: Partition) -> Self {
        let mut runner = Self {
            pairs,
            index,
            library,
            partition,
            events: BinaryHeap::new(),
            present: HashMap::new(),
            begun: HashMap::new(),
            outcomes: BTreeMap::new(),
        };
        for qubit in (0..pairs.qubits as u32).map(Qubit) {
            let Some(first) = pairs.next(qubit, None) else { continue };
            if pairs.partition(first) == index {
                runner.apply("Prepare", &[qubit], 0);
                runner.at(1, Event::Rested(qubit, first));
            } else {
                runner.look(qubit, first, 0);
            }
        }
        runner
    }

    fn at(&mut self, cycle: Cycle, event: Event) {
        self.events.push(Reverse((cycle, event)));
    }

    fn apply(&mut self, gadget: &str, qubits: &[Qubit], start: Cycle) -> u64 {
        let operation = Operation {
            start: Some(start),
            ..Operation::new(self.library.gadget(gadget).unwrap(), qubits)
        };
        self.partition.apply(&operation).unwrap().id
    }

    /// Look for a qubit that leaves for the pair `index`, or is somewhere else from the beginning, once it comes back.
    fn look(&mut self, qubit: Qubit, mut index: usize, cycle: Cycle) {
        while let Some(next) = self.pairs.next(qubit, Some(index)) {
            index = next;
            if self.pairs.partition(next) == self.index {
                return self.at(cycle, Event::Look(qubit, next));
            }
        }
    }

    fn receive(&mut self) -> bool {
        let outcomes = &mut self.outcomes;
        let received = self.partition.receive(|delivery| {
            if delivery.is_complete {
                outcomes.insert(delivery.placed.id, delivery.words.to_vec());
            }
        });
        received.deliveries > 0
    }

    /// Let the next event happen, if it can.
    fn go_on(&mut self) -> bool {
        let Some(&Reverse((cycle, event))) = self.events.peek() else {
            self.partition.reach(Cycle::MAX);
            return false;
        };
        assert!(cycle < 200_000, "a qubit never comes");
        self.partition.reach(cycle + REACTION);
        // There is room for all that an event can need.
        let has_happened = self.partition.has_room(12) && self.run(cycle, event);
        if has_happened {
            self.events.retain(|other| *other != Reverse((cycle, event)));
        }
        has_happened
    }

    fn is_done(&self) -> bool {
        self.events.is_empty() && !self.partition.is_busy()
    }

    /// Do everything up to the next thing that has to wait for another partition.
    fn step(&mut self) {
        loop {
            while self.partition.turn().unwrap() {}
            self.receive();
            if !self.go_on() {
                return;
            }
        }
    }

    /// Do one thing at most. Returns whether there was anything to do.
    fn poke(&mut self, rng: &mut Rng) -> bool {
        match rng.random_range(0..3) {
            0 => self.partition.turn().unwrap(),
            1 => self.receive(),
            _ => self.go_on(),
        }
    }

    /// Returns whether the event has happened.
    fn run(&mut self, now: Cycle, event: Event) -> bool {
        match event {
            Event::End(index) => {
                let Some(words) = self.outcomes.get(&self.begun[&index]) else {
                    return false;
                };
                let rests = [words[0], words[0] >> 3].map(|random| self.pairs.rest(random));
                for (qubit, rest) in self.pairs.pairs[index].0.into_iter().zip(rests) {
                    self.present.remove(&qubit);
                    let Some(next) = self.pairs.next(qubit, Some(index)) else {
                        continue;
                    };
                    // The same rule for a qubit that stays.
                    let (to, at) = (self.pairs.partition(next), now + 1 + REACTION + rest);
                    if to == self.index {
                        self.at(at, Event::Rested(qubit, next));
                    } else {
                        self.partition.hand_over(qubit, to, at).unwrap();
                        self.look(qubit, next, now + 1);
                    }
                }
            }
            Event::Look(qubit, index) => match self.partition.arrival(qubit, self.pairs.from(qubit, index), now).unwrap() {
                Poll::Pending => return false,
                Poll::Ready(Some(cycle)) => {
                    assert_eq!(cycle, now);
                    self.at(now, Event::Rested(qubit, index));
                }
                Poll::Ready(None) => self.at(now + 1, Event::Look(qubit, index)),
            },
            Event::Rested(qubit, index) => {
                self.present.insert(qubit, index);
                let free = self.partition.free(qubit).unwrap();
                for cycle in (free..now).filter(|_| !self.pairs.is_lazy) {
                    self.apply("Idle", &[qubit], cycle);
                }
                self.at(now, Event::Wait(qubit, index));
            }
            Event::Wait(qubit, index) => {
                if self.begun.contains_key(&index) {
                    return true;
                }
                let qubits = self.pairs.pairs[index].0;
                if qubits.iter().all(|qubit| self.present.get(qubit) == Some(&index)) {
                    let id = self.apply("Pair", &qubits, now);
                    self.begun.insert(index, id);
                    self.at(now + 2, Event::End(index));
                } else {
                    if !self.pairs.is_lazy {
                        self.apply("Idle", &[qubit], now);
                    }
                    self.at(now + 1, Event::Wait(qubit, index));
                }
            }
        }
        true
    }
}

fn runners<'a>(pairs: &'a Pairs, layout: &Layout, clock: &Clock) -> Vec<Runner<'a>> {
    let library = Arc::new(live_library(pairs.is_lazy));
    let machine = Partition::divide(layout, clock, |_| (Arc::clone(&library), ()));
    let parts = machine.unwrap().into_iter().enumerate();
    parts
        .map(|(index, partition)| Runner::new(pairs, index, Arc::clone(&library), partition))
        .collect()
}

/// What the program does in a single partition.
fn expected(pairs: &Pairs) -> BTreeMap<u64, Vec<u64>> {
    let mut alone = runners(pairs, &pairs.layout(1), &Clock::unpaced());
    alone[0].step();
    assert!(alone[0].is_done());
    alone.remove(0).outcomes
}

/// Partitions that do one thing at a time, in a random order, some of them more often than others, and with little room. Nobody may
/// wait in vain, and the outcomes have to be the same.
#[test]
fn outcomes_do_not_depend_on_partitions_or_on_which_is_faster() {
    for seed in 0..200 {
        let mut rng = Rng::seed_from_u64(seed);
        let pairs = Pairs::random(&mut rng, 6, 30, seed % 4 == 3);
        let partitions = rng.random_range(2..6);
        let divided = pairs.divided(|_| rng.random_range(0..partitions));
        let layout = Layout {
            capacity: rng.random_range(12..15),
            ..divided.layout(partitions)
        };
        let clock = Clock::manual(Duration::from_micros(1));
        let mut runners = runners(&divided, &layout, &clock);
        let weights: Vec<u32> = (0..partitions).map(|_| 1 << rng.random_range(0..5)).collect();
        let mut in_vain = 0;
        while !runners.iter().all(Runner::is_done) {
            let index = rng.random_range(0..partitions);
            let pokes = rng.random_range(0..=weights[index]);
            let did_something = (0..pokes).filter(|_| runners[index].poke(&mut rng)).count() > 0;
            in_vain = if did_something { 0 } else { in_vain + 1 };
            assert!(in_vain < 5000, "seed {seed}: {partitions} partitions wait for each other");
            if rng.random_range(0..8) == 0 {
                clock.advance_to(clock.now() + rng.random_range(0..20));
            }
        }
        let found: BTreeMap<_, _> = runners.into_iter().flat_map(|runner| runner.outcomes).collect();
        assert_eq!(found, expected(&pairs), "{partitions} partitions, seed {seed}");
    }
}

#[test]
fn partitions_run_on_threads() {
    for is_lazy in [false, true] {
        run_on_threads(&Pairs::random(&mut Rng::seed_from_u64(1), 8, 300, is_lazy));
    }
}

fn run_on_threads(pairs: &Pairs) {
    let divided = pairs.divided(|index| index % 4);
    let found: BTreeMap<_, _> = std::thread::scope(|scope| {
        let threads: Vec<_> = runners(&divided, &divided.layout(4), &Clock::unpaced())
            .into_iter()
            .map(|mut runner| {
                scope.spawn(move || {
                    let begin = Instant::now();
                    while !runner.is_done() {
                        runner.step();
                        assert!(
                            begin.elapsed() < Duration::from_secs(20),
                            "the partitions wait for each other"
                        );
                        std::thread::yield_now();
                    }
                    runner.outcomes
                })
            })
            .collect();
        threads.into_iter().flat_map(|thread| thread.join().unwrap()).collect()
    });
    assert_eq!(found, expected(pairs));
}

#[test]
fn a_partition_that_is_gone_hands_over_nothing_more_or_stops_the_others() {
    let library = Arc::new(live_library(false));
    let pair = || {
        let layout = Layout::new(vec![vec![Qubit(0)], vec![Qubit(1)]]);
        let mut pair = Partition::divide(&layout, &Clock::unpaced(), |_| (Arc::clone(&library), ())).unwrap();
        pair[1].reach(9);
        assert!(pair[1].arrival(Qubit(0), 0, 9).unwrap().is_pending());
        (pair.pop().unwrap(), pair.pop().unwrap())
    };
    let prepare = Operation::new(library.gadget("Prepare").unwrap(), &[Qubit(0)]);

    let (mut other, mut first) = pair();
    first.apply(&prepare).unwrap();
    assert!(first.turn().unwrap());
    drop(first);
    let never = other.arrival(Qubit(0), 0, 9).unwrap_err().to_string();
    assert_eq!(
        never,
        "the machine has stopped: partition 0 has ended and never hands over qubit 0"
    );
    assert!(!other.turn().unwrap());

    // What it has decided before its end counts, however long this is ago. Only what it has not decided is an error.
    let (mut other, mut first) = pair();
    first.reach(9);
    drop(first);
    assert_eq!(other.arrival(Qubit(0), 0, 9).unwrap(), Poll::Ready(None));
    other.hand_over(Qubit(1), 0, 20).unwrap();
    other.reach(10);
    assert_eq!(other.arrival(Qubit(0), 0, 10).unwrap_err().to_string(), never);

    // What it has handed over arrives.
    let (mut other, mut first) = pair();
    first.hand_over(Qubit(0), 1, 11).unwrap();
    drop(first);
    for cycle in 9..12 {
        other.reach(cycle);
        assert_eq!(
            other.arrival(Qubit(0), 0, cycle).unwrap(),
            Poll::Ready((cycle == 11).then_some(11))
        );
    }

    let unsampled = "the machine has stopped: a partition has ended with operations that it had not sampled";
    let panicked = "the machine has stopped: the thread of a partition has panicked";
    for (reason, panics) in [(unsampled, false), (panicked, true)] {
        let (mut other, mut first) = pair();
        first.apply(&prepare).unwrap();
        let end = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _first = first;
            assert!(!panics, "on purpose");
        }));
        assert_eq!(end.is_err(), panics);
        let answers = [
            other.arrival(Qubit(0), 0, 9).map(|_| ()),
            other.turn().map(|_| ()),
            other.hand_over(Qubit(1), 0, 20),
        ];
        for answer in answers {
            assert_eq!(answer.unwrap_err().to_string(), reason);
        }
    }
}
