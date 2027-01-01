use super::super::fixture::{Reference, Step, jit_library, live_library, random_program};
use super::*;
use crate::jit::sampler::session::{Applied, JitSamplerSession};
use crate::live::Patch;
use rand::{RngExt as _, SeedableRng as _};
use std::collections::BTreeMap;
use std::time::Duration;

type Rng = rand_xoshiro::Xoshiro256StarStar;

const CYCLE: Duration = Duration::from_micros(1);

fn one<O: Observer>(qubits: u32, clock: &Clock, library: GadgetLibrary, observer: O) -> Partition<O> {
    let layout = Layout::new(vec![(0..qubits).map(Qubit).collect()]);
    let (library, mut observer) = (Arc::new(library), Some(observer));
    let equip = |_| (Arc::clone(&library), observer.take().unwrap());
    Partition::divide(&layout, clock, equip).unwrap().remove(0)
}

fn apply<O: Observer>(partition: &mut Partition<O>, name: &str, qubits: &[u32], start: Option<Cycle>) -> Result<Placed> {
    let qubits: Vec<Qubit> = qubits.iter().copied().map(Qubit).collect();
    let operation = Operation {
        start,
        ..Operation::new(partition.library.gadget(name).unwrap(), &qubits)
    };
    partition.apply(&operation).cloned()
}

fn sample_all<O: Observer>(partition: &mut Partition<O>) {
    while partition.turn().unwrap() {}
}

/// What has arrived of every operation, and how it came.
#[derive(Default)]
struct Inbox {
    words: BTreeMap<u64, Vec<u64>>,
    complete: Vec<u64>,
}

impl Inbox {
    /// Take everything that is due, and check that nothing else comes.
    fn receive<O: Observer>(&mut self, partition: &mut Partition<O>, clock: &Clock) {
        let (library, now) = (Arc::clone(&partition.library), clock.now());
        partition.receive(|delivery| {
            let Placed { id, gadget, cycles, .. } = delivery.placed;
            let gadget = library.get(*gadget).unwrap();
            let round = gadget.rounds.iter().find(|round| round.outcomes == delivery.new).unwrap();
            assert!(cycles.start + round.end <= now, "operation {id} is early");
            let (words, count) = (self.words.entry(*id).or_default(), gadget.measurements);
            assert_eq!(delivery.words.len(), count.div_ceil(64));
            for outcome in 0..count {
                let bit = |words: &[u64]| words[outcome / 64] >> (outcome % 64) & 1;
                if outcome < delivery.new.start {
                    assert_eq!(bit(delivery.words), bit(words), "outcomes stay");
                } else if outcome >= delivery.new.end {
                    assert_eq!(bit(delivery.words), 0, "a later outcome of operation {id} is visible");
                }
            }
            *words = delivery.words.to_vec();
            assert_eq!(delivery.is_complete, round.end == gadget.cycles);
            assert!(!self.complete.contains(id));
            if delivery.is_complete {
                self.complete.push(*id);
            }
        });
    }
}

#[test]
fn outcomes_are_those_of_the_program_in_its_order_and_never_early() {
    for seed in 0..60 {
        let mut rng = Rng::seed_from_u64(seed);
        let program = random_program(&mut rng, 5, 60);
        let clock = Clock::manual(CYCLE);
        let mut partition = one(5, &clock, live_library(seed % 2 == 0), ());
        let (mut reference, mut inbox) = (Reference::new(seed % 2 == 0), Inbox::default());
        let mut expected = BTreeMap::new();
        let mut steps = program.iter();
        let mut next = steps.next();
        while next.is_some() || partition.is_busy() {
            match rng.random_range(0..4) {
                0 | 1 => {
                    if let Some(Step {
                        name,
                        qubits,
                        readouts,
                        home,
                        pause,
                    }) = next
                    {
                        let free = qubits.iter().map(|&qubit| partition.free(qubit).unwrap()).max().unwrap();
                        let operation = Operation {
                            gadget: partition.library.gadget(name).unwrap(),
                            qubits,
                            start: pause.map(|pause| free + pause),
                            home: *home,
                            readouts,
                            tag: 0,
                        };
                        let before: Vec<_> = partition.work.placed().map(|placed| placed.id).collect();
                        let id = partition.apply(&operation).unwrap().id;
                        let mut new: Vec<Placed> = partition.work.placed().collect();
                        new.retain(|placed| !before.contains(&placed.id));
                        new.sort_by_key(|placed| (!placed.is_inserted, placed.cycles.start));
                        assert_eq!(new.last().unwrap().id, id);
                        for placed in new {
                            let readouts = if placed.is_inserted { &[][..] } else { readouts };
                            let words = reference.sample(&placed, readouts);
                            assert!(expected.insert(placed.id, words).is_none(), "two operations have the same id");
                        }
                        next = steps.next();
                    }
                }
                2 => drop(partition.turn().unwrap()),
                _ => {
                    clock.advance_to(clock.now() + rng.random_range(0..3));
                    inbox.receive(&mut partition, &clock);
                }
            }
        }
        assert_eq!(inbox.words, expected);
        assert_eq!(inbox.complete.len(), expected.len());
    }
}

#[test]
fn outcomes_arrive_cycle_by_cycle_in_the_order_of_their_cycles() {
    let clock = Clock::manual(CYCLE);
    let mut partition = one(2, &clock, live_library(false), ());
    let mut ids = vec![];
    for (name, qubit) in [
        ("Prepare", 0),
        ("Idle4", 0),
        ("Prepare", 1),
        ("Idle", 1),
        ("Frame", 1),
        ("Idle", 1),
    ] {
        ids.push(apply(&mut partition, name, &[qubit], None).unwrap().id);
    }
    sample_all(&mut partition);
    let receive = |partition: &mut Partition, over| {
        clock.advance_to(over);
        let mut seen = vec![];
        let received = partition.receive(|delivery| {
            let operation = ids.iter().position(|&id| id == delivery.placed.id).unwrap();
            seen.push((operation, delivery.new.clone(), delivery.is_complete));
        });
        let deliveries = seen.len();
        assert_eq!(received, Received { over, deliveries });
        seen
    };
    assert_eq!(receive(&mut partition, 0), []);
    assert_eq!(receive(&mut partition, 1), [(0, 0..2, true), (2, 0..2, true)]);
    assert_eq!(receive(&mut partition, 1), []);
    // The gadget that takes no time is over when it begins.
    assert_eq!(
        receive(&mut partition, 2),
        [(1, 0..2, false), (3, 0..2, true), (4, 0..0, true)]
    );
    assert!(partition.is_busy());
    let rest = [(1, 2..4, false), (5, 0..2, true), (1, 4..6, false), (1, 6..8, true)];
    assert_eq!(receive(&mut partition, 9), rest);
    assert!(!partition.is_busy());
}

#[test]
fn cycles_can_end_anywhere_in_a_word() {
    let mut jit = jit_library();
    let prepare = jit.gadget_types[0].base.as_mut().unwrap();
    prepare.measurements.resize(150, prepare.measurements[0].clone());
    let mut library = GadgetLibrary::new(&jit, 1).unwrap();
    library.describe("Prepare", &[3, 61, 6, 75, 5], &[0]).unwrap();
    let clock = Clock::manual(CYCLE);
    let mut partition = one(1, &clock, library, ());
    apply(&mut partition, "Prepare", &[0], None).unwrap();
    sample_all(&mut partition);
    let mut inbox = Inbox::default();
    for cycle in 1..=5 {
        clock.advance_to(cycle);
        inbox.receive(&mut partition, &clock);
    }
    let ones: Vec<u32> = inbox.words[&1].iter().map(|word| word.count_ones()).collect();
    assert!(ones[0].min(ones[1]) > 16 && ones[2] > 4, "{ones:?}");
    assert_eq!(inbox.complete, [1]);
}

#[test]
fn losses_arrive_with_their_cycle() {
    use crate::bin::gadget_type::{LossModel, loss_model::Loss};
    let mut jit = jit_library();
    for port in &mut jit.port_types {
        port.base.as_mut().unwrap().n = 1;
    }
    // The first and the last outcome of two cycles with two outcomes each can be lost.
    let loss = |outcome| Loss {
        probability: 0.5,
        loss_measurements: vec![outcome],
        ..Default::default()
    };
    jit.gadget_types[6].base.as_mut().unwrap().loss_model = Some(LossModel {
        losses: vec![loss(0), loss(3)],
        ..Default::default()
    });
    let mut library = GadgetLibrary::new(&jit, 3).unwrap();
    library.describe("Seed", &[2, 2], &[0]).unwrap();
    let clock = Clock::manual(CYCLE);
    let mut partition = one(1, &clock, library, ());
    let mut found = [0; 4];
    for cycle in 0..200 {
        if cycle % 2 == 0 {
            apply(&mut partition, "Seed", &[0], Some(cycle)).unwrap();
            sample_all(&mut partition);
        }
        clock.advance_to(cycle + 1);
        partition.receive(|delivery| {
            let lost = delivery.lost[0];
            assert_eq!(lost & !(if delivery.is_complete { 0b1001 } else { 0b0001 }), 0);
            // What is lost reads 0.
            assert_eq!(lost & delivery.words[0], 0);
            if delivery.is_complete {
                found[(lost & 1 | lost >> 2) as usize] += 1;
            }
        });
    }
    assert!(
        found.iter().sum::<u32>() == 100 && found.iter().all(|&count| count > 10),
        "{found:?}"
    );
}

#[test]
fn outcomes_say_how_late_they_were_sampled() {
    let clock = Clock::manual(CYCLE);
    let mut partition = one(1, &clock, live_library(false), ());
    let late = |partition: &mut Partition| {
        let mut late = vec![];
        partition.receive(|delivery| late.push(delivery.late));
        late
    };
    apply(&mut partition, "Prepare", &[0], None).unwrap();
    apply(&mut partition, "Idle4", &[0], None).unwrap();
    partition.turn().unwrap();
    // The idling begins in cycle 1. Nobody samples it before three of its cycles are over.
    clock.advance_to(4);
    partition.turn().unwrap();
    // That it is received even later does not count.
    clock.advance_to(8);
    assert_eq!(late(&mut partition), [0, 2, 1, 0, 0].map(|cycles| cycles * CYCLE));
    // An operation may begin in the past. The next ones keep their cycles.
    assert_eq!(apply(&mut partition, "Idle", &[0], Some(5)).unwrap().cycles, 5..6);
    assert_eq!(apply(&mut partition, "Idle", &[0], Some(6)).unwrap().cycles, 6..7);
    assert_eq!(apply(&mut partition, "Idle", &[0], None).unwrap().cycles, 9..10);
    sample_all(&mut partition);
    clock.advance_to(10);
    assert_eq!(late(&mut partition), [2, 1, 0].map(|cycles| cycles * CYCLE));
}

#[test]
fn a_patch_idles_until_its_next_operation_if_the_library_says_how() {
    for idles in [true, false] {
        let clock = Clock::manual(CYCLE);
        let mut partition = one(3, &clock, live_library(idles), ());
        for qubit in 0..3 {
            apply(&mut partition, "Prepare", &[qubit], Some(u64::from(qubit))).unwrap();
        }
        let merge = apply(&mut partition, "Merge", &[2, 0, 1], Some(7)).unwrap();
        assert_eq!((merge.cycles.clone(), merge.gap), (7..11, if idles { 0 } else { 4 + 6 + 5 }));
        sample_all(&mut partition);
        clock.advance_to(7);
        let mut idle = vec![];
        partition.receive(|delivery| {
            let Placed { qubits, cycles, .. } = delivery.placed;
            if delivery.placed.is_inserted && delivery.is_complete {
                idle.push((qubits[0].0, cycles.clone()));
            }
        });
        idle.sort_by_key(|(qubit, cycles)| (*qubit, cycles.start));
        let expected = [(0, 1..5), (0, 5..6), (0, 6..7), (1, 2..6), (1, 6..7), (2, 3..7)];
        assert_eq!(idle, if idles { &expected[..] } else { &[] });
        // A patch that is replaced does not idle before.
        apply(&mut partition, "Prepare", &[2], Some(30)).unwrap();
        assert_eq!(partition.work.len(), 2);
        assert!(!partition.work.placed().any(|placed| placed.is_inserted));
    }
}

/// Keeps the order in which operations are sampled, and their inputs.
#[derive(Default)]
struct Order(Vec<(u64, usize, bool)>);

impl Observer for Order {
    fn before(&mut self, placed: &Placed, inputs: &[Patch]) {
        self.0.push((placed.id, inputs.len(), false));
    }

    fn after(&mut self, placed: &Placed, applied: &Applied<'_>) {
        let last = self.0.last_mut().unwrap();
        assert_eq!((placed.id, applied.gid), (last.0, last.0));
        last.2 = true;
    }
}

/// Keeps the first word of every input and of the outcomes.
#[derive(Default)]
struct Truth {
    patches: Vec<u64>,
    outcomes: Vec<u64>,
}

impl Observer for Truth {
    fn before(&mut self, _: &Placed, inputs: &[Patch]) {
        self.patches.extend(inputs.iter().map(|patch| patch.words()[0]));
    }

    fn after(&mut self, _: &Placed, applied: &Applied<'_>) {
        self.outcomes.push(applied.words[0]);
    }
}

#[test]
fn an_observer_sees_the_true_state_of_a_patch() {
    // Either no error happens or all of them do, which flip the two stabilizers and the observable after every gadget.
    for (probability, flips) in [(0.0, [0b000, 0b000]), (1.0, [0b111, 0b011])] {
        let mut jit = jit_library();
        for error in jit.gadget_types.iter_mut().flat_map(|gadget_type| &mut gadget_type.errors) {
            error.base.as_mut().unwrap().probability = probability;
        }
        let library = GadgetLibrary::new(&jit, 1).unwrap();
        let mut partition = one(1, &Clock::unpaced(), library, Truth::default());
        for gadget in ["Prepare", "Idle", "Measure"] {
            apply(&mut partition, gadget, &[0], None).unwrap();
        }
        sample_all(&mut partition);
        let Truth { patches, outcomes } = partition.observer();
        assert_eq!(patches[..], [0, 1].map(|index| outcomes[index] ^ flips[index]));
    }
}

#[test]
fn outcomes_come_with_the_tag_of_their_operation() {
    let mut partition = one(1, &Clock::unpaced(), live_library(true), ());
    let idle = partition.library.gadget("Idle").unwrap();
    apply(&mut partition, "Prepare", &[0], None).unwrap();
    let operation = Operation {
        start: Some(3),
        tag: 77,
        ..Operation::new(idle, &[Qubit(0)])
    };
    assert_eq!(partition.apply(&operation).unwrap().tag, 77);
    sample_all(&mut partition);
    let mut tags = vec![];
    partition.receive(|delivery| tags.push((delivery.placed.is_inserted, delivery.placed.tag)));
    assert_eq!(tags, [(false, 0), (true, 0), (true, 0), (false, 77)]);
}

#[test]
fn what_begins_first_is_sampled_first() {
    let clock = Clock::manual(CYCLE);
    let mut partition = one(3, &clock, live_library(false), Order::default());
    let late = apply(&mut partition, "Prepare", &[0], Some(5)).unwrap().id;
    let early = apply(&mut partition, "Prepare", &[1], Some(3)).unwrap().id;
    let same = apply(&mut partition, "Prepare", &[2], Some(5)).unwrap().id;
    let after = apply(&mut partition, "Idle", &[1], None).unwrap().id;
    assert_eq!(partition.unsampled(), Some(3));
    assert!(partition.turn().unwrap());
    assert_eq!(partition.unsampled(), Some(4));
    sample_all(&mut partition);
    assert_eq!(partition.unsampled(), None);
    let expected = [(early, 0, true), (after, 1, true), (late, 0, true), (same, 0, true)];
    assert_eq!(partition.observer().0, expected);
    partition.observer_mut().0.clear();
    assert!(partition.observer().0.is_empty());
}

#[test]
fn a_refused_operation_changes_nothing() {
    let clock = Clock::manual(CYCLE);
    let layout = Layout {
        capacity: 4,
        ..Layout::new(vec![vec![Qubit(0), Qubit(2)], vec![Qubit(1)]])
    };
    let library = Arc::new(live_library(true));
    let mut partitions = Partition::divide(&layout, &clock, |_| (Arc::clone(&library), ())).unwrap();
    let partition = &mut partitions[0];
    apply(partition, "Prepare", &[0], None).unwrap();
    let before = (partition.places.clone(), partition.work.len());
    for (name, qubit, start, message) in [
        ("Idle", 1, None, "qubit 1 belongs to another partition"),
        ("Idle", 2, None, "qubit 2 has no patch for Idle"),
        ("Idle", 3, None, "the machine has no qubit 3"),
        ("Idle", 0, Some(0), "qubit 0 is busy until cycle 1"),
    ] {
        assert_eq!(apply(partition, name, &[qubit], start).unwrap_err().to_string(), message);
        assert_eq!((partition.places.clone(), partition.work.len()), before);
    }
    assert!(partition.has_room(3) && !partition.has_room(4));
    // The idle gadgets before it do not count.
    apply(partition, "Idle", &[0], Some(1 + 4 + 1)).unwrap();
    for _ in 0..2 {
        assert!(partition.has_room(1));
        apply(partition, "Prepare", &[2], None).unwrap();
    }
    assert!(matches!(apply(partition, "Prepare", &[2], None), Err(LiveError::Full)));
    sample_all(partition);
    clock.advance_to(1);
    partition.receive(|_| ());
    assert!(partition.has_room(2) && !partition.has_room(3));
    apply(partition, "Prepare", &[2], None).unwrap();
    for (qubit, free) in [(0, Some(7)), (1, None), (2, Some(3)), (3, None)] {
        assert_eq!(partition.free(Qubit(qubit)).ok(), free);
    }
}

#[test]
fn an_error_stops_all_partitions() {
    let mut jit = jit_library();
    let base = jit.gadget_types[5].base.as_mut().unwrap();
    let readout = base.readouts[0].clone();
    base.readouts.push(readout);
    base.readout_propagation = None;
    let library = Arc::new(GadgetLibrary::new(&jit, 1).unwrap());
    let layout = Layout::new(vec![vec![Qubit(0)], vec![Qubit(1)]]);
    let clock = Clock::unpaced();
    let mut partitions = Partition::divide(&layout, &clock, |_| (Arc::clone(&library), ())).unwrap();
    let [first, second] = &mut partitions[..] else {
        unreachable!()
    };
    apply(first, "Prepare", &[0], None).unwrap();
    let contradiction = Operation {
        readouts: &[Some(true), Some(false)],
        ..Operation::new(library.gadget("Measure").unwrap(), &[Qubit(0)])
    };
    first.apply(&contradiction).unwrap();
    assert!(first.turn().unwrap() && !second.turn().unwrap());
    let error = first.turn().unwrap_err();
    assert!(matches!(error, LiveError::Sampler(_)));
    for partition in [first, second] {
        let refusals = [partition.turn().unwrap_err(), partition.apply(&contradiction).unwrap_err()];
        for refusal in refusals {
            assert_eq!(refusal.to_string(), format!("the machine has stopped: {error}"));
        }
    }
}

#[test]
fn records_are_used_again() {
    let clock = Clock::unpaced();
    let mut partition = one(1, &clock, live_library(false), ());
    apply(&mut partition, "Prepare", &[0], None).unwrap();
    for _ in 0..20 {
        apply(&mut partition, "Idle", &[0], None).unwrap();
        apply(&mut partition, "Idle4", &[0], None).unwrap();
        sample_all(&mut partition);
        let received = partition.receive(|delivery| assert_eq!(delivery.late, Duration::ZERO));
        assert!(received.deliveries > 0);
    }
    assert_eq!(partition.work.capacity(), 3);
}

#[test]
fn an_operation_with_too_high_a_number_is_refused() {
    let mut partition = one(5, &Clock::unpaced(), live_library(true), ());
    apply(&mut partition, "Prepare", &[2], None).unwrap();
    // Every gadget in between takes four cycles.
    let most = 1 + 4 * (Cycle::MAX / 5 - 3);
    let refusal = apply(&mut partition, "Idle", &[2], Some(most + 4)).unwrap_err().to_string();
    assert_eq!(refusal, "there cannot be so many operations on a qubit");
    assert_eq!((partition.free(Qubit(2)).unwrap(), partition.work.len()), (1, 1));
    let last = apply(&mut partition, "Idle", &[2], Some(most)).unwrap();
    assert!(last.id > Cycle::MAX - 20, "{}", last.id);
    assert_eq!(apply(&mut partition, "Idle", &[2], None).unwrap_err().to_string(), refusal);
    // It would never end.
    drop(partition);
}

/// The ids of what is sampled until there is nothing more to do without the clock.
fn sampled(partition: &mut Partition<Order>) -> Vec<u64> {
    sample_all(partition);
    while partition.receive(|_| ()).deliveries > 0 {
        sample_all(partition);
    }
    std::mem::take(&mut partition.observer_mut().0)
        .iter()
        .map(|one| one.0)
        .collect()
}

#[test]
fn a_long_wait_takes_neither_memory_nor_time_from_others() {
    let clock = Clock::manual(CYCLE);
    let mut partition = one(3, &clock, live_library(true), Order::default());
    apply(&mut partition, "Prepare", &[0], Some(0)).unwrap();
    apply(&mut partition, "Prepare", &[2], Some(0)).unwrap();
    // A minute.
    let now = 60_000_000;
    clock.advance_to(now);
    sample_all(&mut partition);
    partition.receive(|_| ());
    let measure = apply(&mut partition, "Measure", &[0], None).unwrap();
    assert_eq!(measure.id - 1, 3 * (1 + 15_000_000));
    let begin = apply(&mut partition, "Prepare", &[1], Some(now)).unwrap();
    partition.observer_mut().0.clear();
    assert!(partition.turn().unwrap());
    assert_eq!(partition.observer().0[0].0, begin.id);
    let mut last = 1;
    for round in 0..3000 {
        for _ in 0..1 + round % 3 {
            assert!(partition.turn().unwrap());
        }
        partition.receive(|delivery| {
            if delivery.placed.qubits == [Qubit(0)] && delivery.is_complete {
                assert_eq!(
                    (delivery.placed.inputs[0].0, delivery.placed.cycles.start),
                    (last, last / 3 * 4 + 1)
                );
                last = delivery.placed.id;
            }
        });
        assert_eq!(partition.unsampled().map(|cycle| cycle % 4), Some(1));
    }
    // What begins later is in time, too.
    clock.advance_to(now + 1);
    let next = apply(&mut partition, "Idle", &[1], Some(now + 1)).unwrap();
    partition.observer_mut().0.clear();
    assert!(partition.turn().unwrap());
    assert_eq!(partition.observer().0[0].0, next.id);
    partition.receive(|_| ());
    assert!(partition.work.capacity() < 16, "{}", partition.work.capacity());
    // If nobody takes the outcomes, it stops.
    sample_all(&mut partition);
    let limit = Work::AHEAD as usize * 4;
    assert!(
        (limit..limit + 16).contains(&partition.work.capacity()),
        "{}",
        partition.work.capacity()
    );
    partition.receive(|_| ());
    assert!(partition.turn().unwrap());
}

#[test]
fn a_patch_does_not_idle_far_ahead_of_the_clock() {
    let clock = Clock::manual(CYCLE);
    let mut partition = one(1, &clock, live_library(true), Order::default());
    apply(&mut partition, "Prepare", &[0], None).unwrap();
    let measure = apply(&mut partition, "Measure", &[0], Some(1 + 4 * 1000)).unwrap();
    // Those that begin with cycle 1, 5, and so on up to 253.
    assert_eq!(sampled(&mut partition), (0..=64).map(|index| index + 1).collect::<Vec<_>>());
    assert_eq!(partition.unsampled(), Some(257));
    clock.advance_to(1);
    assert_eq!(sampled(&mut partition), [66]);
    clock.advance_to(4000);
    let rest = sampled(&mut partition);
    assert_eq!((rest.len(), *rest.last().unwrap()), (1000 - 65 + 1, measure.id));
    assert_eq!(partition.unsampled(), None);
}

#[test]
fn a_program_can_ask_for_any_number_of_waits_at_once() {
    let clock = Clock::manual(CYCLE);
    let mut partition = one(1, &clock, live_library(true), Order::default());
    apply(&mut partition, "Prepare", &[0], None).unwrap();
    // More waits than gadgets that are sampled ahead, each of 4 cycles.
    let last = 1000;
    for index in 0..last {
        apply(&mut partition, "Idle4", &[0], Some(5 + 8 * index)).unwrap();
    }
    clock.advance_to(5 + 8 * last);
    let mut delivered = 0;
    while sampled(&mut partition).len() + partition.receive(|_| delivered += 1).deliveries > 0 {}
    assert!(!partition.is_busy(), "{delivered} deliveries");
}

/// Otherwise, the time for a gadget would grow with the length of the program behind it.
#[test]
fn only_the_next_operation_of_every_qubit_is_a_candidate() {
    let mut partition = one(3, &Clock::manual(CYCLE), live_library(true), Order::default());
    for qubit in 0..3 {
        apply(&mut partition, "Prepare", &[qubit], None).unwrap();
    }
    // A wait or this pair comes first on each of them, whatever comes later.
    apply(&mut partition, "Pair", &[0, 1], Some(9)).unwrap();
    for index in 0..25 {
        for qubit in 0..3 {
            apply(&mut partition, "Idle4", &[qubit], Some(20 + 8 * index)).unwrap();
        }
    }
    assert_eq!(partition.work.candidates(), 3);
    while partition.turn().unwrap() {
        assert!(partition.work.candidates() <= 3);
    }
    assert_eq!((partition.work.candidates(), partition.unsampled()), (0, None));
}

#[test]
fn a_thread_can_sample_only_what_begins_by_a_cycle() {
    let clock = Clock::manual(CYCLE);
    let mut partition = one(2, &clock, live_library(true), Order::default());
    apply(&mut partition, "Prepare", &[0], Some(3)).unwrap();
    // After idle gadgets that begin with the cycles 4 and 8.
    apply(&mut partition, "Measure", &[0], Some(12)).unwrap();
    apply(&mut partition, "Prepare", &[1], Some(8)).unwrap();
    let mut by_cycle = vec![];
    for cycle in [2, 3, 4, 7, 8, 11, 12] {
        while partition.turn_until(cycle).unwrap() {}
        by_cycle.push((cycle, std::mem::take(&mut partition.observer_mut().0).len()));
    }
    assert_eq!(by_cycle, [(2, 0), (3, 1), (4, 1), (7, 0), (8, 2), (11, 0), (12, 1)]);
    assert!(!partition.turn().unwrap());
}

#[test]
fn outcomes_of_one_cycle_arrive_in_the_order_of_the_program() {
    let mut partition = one(3, &Clock::unpaced(), live_library(false), ());
    for qubits in [[0, 1, 2], [2, 0, 1], [1, 0, 2]] {
        for qubit in qubits {
            apply(&mut partition, "Prepare", &[qubit], None).unwrap();
        }
        sample_all(&mut partition);
        let mut order = vec![];
        partition.receive(|delivery| order.push(delivery.placed.qubits[0].0));
        assert_eq!(order, qubits);
    }
}

#[test]
fn one_qubit_has_the_outcomes_of_a_session() {
    for seed in 0..10 {
        let library = GadgetLibrary::new(&jit_library(), seed).unwrap();
        let mut partition = one(1, &Clock::unpaced(), library, ());
        let mut session = JitSamplerSession::new(&jit_library(), seed).unwrap();
        let gadgets = ["Prepare", "Idle", "Idle4", "Idle", "Measure"];
        for (last, gadget) in (0..).zip(gadgets) {
            let inputs: Vec<_> = (last > 0).then_some((last, 0)).into_iter().collect();
            let expected = session.apply(gadget, &inputs, None).unwrap();
            assert_eq!(apply(&mut partition, gadget, &[0], None).unwrap().id, expected.gid);
            sample_all(&mut partition);
            partition.receive(|delivery| assert_eq!(delivery.words, expected.words));
        }
    }
}

#[test]
fn a_layout_has_every_qubit_once() {
    let library = Arc::new(live_library(false));
    let divide = |partitions: &[&[u32]]| {
        let partitions = partitions.iter().map(|qubits| qubits.iter().copied().map(Qubit).collect());
        let layout = Layout::new(partitions.collect());
        Partition::divide(&layout, &Clock::unpaced(), |_| (Arc::clone(&library), ())).map(|partitions| partitions.len())
    };
    assert_eq!(divide(&[&[2, 0], &[], &[1]]).unwrap(), 3);
    for wrong in [&[&[0, 2][..]][..], &[&[0], &[0]], &[&[1]]] {
        let message = "the partitions need the qubits from 0 on, each of them once";
        assert_eq!(divide(wrong).unwrap_err().to_string(), message);
    }
}
