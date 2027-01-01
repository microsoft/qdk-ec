use super::super::fixture::{Reference, Step, jit_library, live_library, random_program};
use super::*;
use rand::SeedableRng as _;
use std::time::Instant;

type Rng = rand_xoshiro::Xoshiro256StarStar;

const CYCLE: Duration = Duration::from_micros(20);

fn start(partitions: &[&[u32]], clock: &Clock, idles: bool) -> Machine {
    let partitions = partitions.iter().map(|part| part.iter().copied().map(Qubit).collect());
    let options = MachineOptions {
        partitions: partitions.collect(),
        ..MachineOptions::new(0)
    };
    Machine::start(Arc::new(live_library(idles)), clock.clone(), &options).unwrap()
}

/// What a future returns, which has to be there soon.
fn block_on<T>(future: impl Future<Output = T>) -> T {
    let runtime = tokio::runtime::Builder::new_current_thread().enable_time().build().unwrap();
    let soon = async { tokio::time::timeout(Duration::from_secs(20), future).await };
    runtime.block_on(soon).expect("somebody waits in vain")
}

/// Nothing takes longer, even on a busy computer.
const SOON: Duration = Duration::from_secs(20);

fn until(is_so: impl Fn() -> bool) {
    let begin = Instant::now();
    while !is_so() {
        assert!(begin.elapsed() < SOON, "it never happens");
        std::thread::yield_now();
    }
}

/// The machine does everything that it has to do without the clock, in the thread of the partition. Only a check that something
/// does not happen may depend on this.
fn settle() {
    std::thread::sleep(Duration::from_millis(20));
}

#[test]
fn outcomes_are_those_of_the_program_for_any_partitions_and_clock() {
    let divisions: [&[&[u32]]; 3] = [&[&[0, 1, 2, 3, 4]], &[&[3, 0], &[1, 4, 2]], &[&[4], &[3], &[2], &[1], &[0]]];
    for seed in 0..12 {
        let mut rng = Rng::seed_from_u64(seed);
        let program = random_program(&mut rng, 5, 60);
        for partitions in divisions {
            for clock in [Clock::unpaced(), Clock::paced(Instant::now(), CYCLE)] {
                let machine = start(partitions, &clock, true);
                let mut reference = Reference::new(true);
                let mut pending = vec![];
                for Step {
                    name,
                    qubits,
                    readouts,
                    home,
                    pause,
                } in &program
                {
                    let free = qubits.iter().map(|&qubit| machine.free(qubit).unwrap()).max().unwrap();
                    let operation = Operation {
                        gadget: machine.library().gadget(name).unwrap(),
                        qubits,
                        start: pause.map(|pause| free + pause),
                        home: *home,
                        readouts,
                        tag: 0,
                    };
                    pending.push((machine.submit(&operation).unwrap(), readouts));
                }
                let (mut inserted, mut gap) = (0, 0);
                for (pending, readouts) in pending {
                    let placed = pending.placed().clone();
                    let outcomes = pending.wait().unwrap();
                    assert!(clock.now() >= placed.cycles.end);
                    assert_eq!(outcomes.placed, placed);
                    for idle in outcomes.inserted.iter().flat_map(Idling::iter) {
                        assert!(idle.placed.is_inserted && idle.placed.cycles.end <= placed.cycles.start);
                        assert_eq!(idle.words, reference.sample(&idle.placed, &[]));
                    }
                    inserted += outcomes.idles();
                    // No gadget of the library keeps the other type of port.
                    gap += placed.gap;
                    assert_eq!(outcomes.words, reference.sample(&placed, readouts));
                }
                let statistics = machine.stop().unwrap();
                let Statistics { operations, .. } = statistics;
                assert_eq!((operations, statistics.inserted, statistics.gap), (60, inserted, gap));
            }
        }
    }
}

#[test]
fn outcomes_come_when_their_cycle_is_over_and_say_how_late_they_are() {
    let clock = Clock::manual(CYCLE);
    let machine = start(&[&[0, 1]], &clock, false);
    let mut long = machine.apply("Prepare", &[Qubit(0)]).unwrap();
    let mut idle = machine.apply("Idle4", &[Qubit(0)]).unwrap();
    assert_eq!((long.placed().cycles.clone(), idle.placed().cycles.clone()), (0..1, 1..5));
    settle();
    assert!(long.try_take().unwrap().is_none());
    clock.advance_to(1);
    let outcomes = block_on(&mut long).unwrap();
    assert_eq!((outcomes.late, outcomes.inserted.len()), (Duration::ZERO, 0));
    clock.advance_to(4);
    settle();
    assert!(idle.try_take().unwrap().is_none());
    clock.advance_to(5);
    assert_eq!(block_on(&mut idle).unwrap().late, Duration::ZERO);
    assert!(matches!(idle.try_take(), Err(LiveError::Taken)));
    assert!(matches!(block_on(&mut idle), Err(LiveError::Taken)));
    assert!(matches!(idle.wait(), Err(LiveError::Taken)));

    clock.advance_to(10);
    let operation = Operation {
        start: Some(6),
        ..Operation::new(machine.library().gadget("Idle4").unwrap(), &[Qubit(0)])
    };
    // Its cycles end at 7, 8, 9 and 10.
    assert_eq!(machine.submit(&operation).unwrap().wait().unwrap().late, 3 * CYCLE);
    let statistics = machine.stop().unwrap();
    let expected = Statistics {
        operations: 3,
        inserted: 0,
        late: 1,
        latest: 3 * CYCLE,
        gap: 1,
    };
    assert_eq!(statistics, expected);
}

#[test]
fn operations_take_place_in_the_order_of_their_requests() {
    let clock = Clock::manual(CYCLE);
    let machine = start(&[&[0], &[1]], &clock, true);
    let prepare = machine.apply("Prepare", &[Qubit(0)]).unwrap();
    let dropped = machine.apply("Idle", &[Qubit(0)]).unwrap();
    let measure = machine.apply("Measure", &[Qubit(0)]).unwrap();
    assert_eq!(dropped.placed().inputs, [(prepare.placed().id, 0)]);
    assert_eq!(measure.placed().inputs, [(dropped.placed().id, 0)]);
    drop(dropped);
    clock.advance_to(3);
    assert_eq!(block_on(measure).unwrap().placed.cycles, 2..3);
    assert_eq!(block_on(prepare).unwrap().placed.cycles, 0..1);
    assert_eq!(machine.stop().unwrap().operations, 3);
}

#[test]
fn a_patch_idles_until_a_late_caller_comes() {
    let clock = Clock::manual(CYCLE);
    let machine = start(&[&[0]], &clock, true);
    drop(machine.apply("Prepare", &[Qubit(0)]).unwrap());
    // Cycle 7 has begun.
    clock.advance_to(7);
    let measure = machine.apply("Measure", &[Qubit(0)]).unwrap();
    assert_eq!(measure.placed().cycles, 8..9);
    clock.advance_to(9);
    let outcomes = block_on(measure).unwrap();
    let idle: Vec<_> = outcomes
        .inserted
        .iter()
        .flat_map(Idling::iter)
        .map(|idle| idle.placed.cycles)
        .collect();
    assert_eq!(idle, [1..5, 5..6, 6..7, 7..8]);
    assert_eq!(machine.stop().unwrap().inserted, 4);
}

#[test]
fn a_gadget_without_cycles_gets_its_idle_gadgets_too() {
    let clock = Clock::unpaced();
    let machine = start(&[&[0]], &clock, true);
    drop(machine.apply("Prepare", &[Qubit(0)]).unwrap());
    let frame = Operation {
        start: Some(3),
        ..Operation::new(machine.library().gadget("Frame").unwrap(), &[Qubit(0)])
    };
    let outcomes = machine.submit(&frame).unwrap().wait().unwrap();
    assert_eq!((outcomes.placed.cycles.clone(), outcomes.idles()), (3..3, 2));
}

#[test]
fn a_program_can_wait_for_cycles_and_for_room() {
    let clock = Clock::manual(CYCLE);
    let machine = start(&[&[0], &[1]], &clock, false);
    block_on(machine.wait(0)).unwrap_or_else(|_| panic!("before the clock has started, 0 cycles are over"));
    let waits = async {
        let order = std::cell::RefCell::new(vec![]);
        let wait = async |over| {
            machine.wait(over).await.unwrap();
            assert!(clock.now() >= over);
            order.borrow_mut().push(over);
        };
        let moves = async {
            for over in 1..=4 {
                tokio::time::sleep(Duration::from_millis(5)).await;
                clock.advance_to(over);
            }
        };
        futures_util::join!(wait(4), wait(2), wait(2), wait(1), moves);
        order.into_inner()
    };
    assert_eq!(block_on(waits), [1, 2, 2, 4]);

    drop(machine.apply("Prepare", &[Qubit(1)]).unwrap());
    for _ in 0..5 {
        drop(machine.apply("Idle4", &[Qubit(1)]).unwrap());
    }
    let free = machine.free(Qubit(1)).unwrap();
    assert_eq!((free, machine.free(Qubit(0)).unwrap()), (26, 0));
    block_on(machine.room(&[Qubit(0)], 0)).unwrap();
    block_on(machine.room(&[Qubit(0), Qubit(1)], 22)).unwrap();
    block_on(async {
        let mut room = std::pin::pin!(machine.room(&[Qubit(1), Qubit(0)], 21));
        assert!(tokio::time::timeout(Duration::from_millis(20), &mut room).await.is_err());
        clock.advance_to(5);
        room.await.unwrap();
    });
    let missing = block_on(machine.room(&[Qubit(2)], 0)).unwrap_err();
    assert_eq!(missing.to_string(), "the machine has no qubit 2");
}

#[test]
fn a_rejected_operation_changes_nothing() {
    let clock = Clock::manual(CYCLE);
    let options = MachineOptions {
        capacity: 3,
        ..MachineOptions::new(2)
    };
    let machine = Machine::start(Arc::new(live_library(true)), clock.clone(), &options).unwrap();
    let refusal = |gadget: &str, qubits: &[u32], start| {
        let qubits: Vec<_> = qubits.iter().copied().map(Qubit).collect();
        let operation = Operation {
            start,
            ..Operation::new(machine.library().gadget(gadget).unwrap(), &qubits)
        };
        let places = [0, 1].map(|qubit| machine.free(Qubit(qubit)).unwrap());
        let error = machine.submit(&operation).unwrap_err().to_string();
        assert_eq!(places, [0, 1].map(|qubit| machine.free(Qubit(qubit)).unwrap()));
        error
    };
    assert_eq!(refusal("Idle", &[0], None), "qubit 0 has no patch for Idle");
    assert_eq!(refusal("Prepare", &[2], None), "the machine has no qubit 2");
    assert_eq!(refusal("Pair", &[0, 0], None), "qubit 0 is given twice");
    let first = machine.apply("Prepare", &[Qubit(0)]).unwrap();
    assert_eq!(refusal("Idle", &[0], Some(0)), "qubit 0 is busy until cycle 1");
    let full = "too many operations are on their way";
    let second = machine.apply("Idle", &[Qubit(0)]).unwrap();
    let third = machine.apply("Idle", &[Qubit(0)]).unwrap();
    assert_eq!(refusal("Idle", &[0], None), full);
    assert_eq!(
        (second.placed().inputs[0].0, third.placed().inputs[0].0),
        (first.placed().id, second.placed().id)
    );
    clock.advance_to(1);
    block_on(first).unwrap();
    drop(machine.apply("Idle", &[Qubit(0)]).unwrap());
    assert_eq!(
        machine.apply("Nothing", &[]).unwrap_err().to_string(),
        "no gadget named Nothing"
    );
}

#[test]
fn a_tester_hears_every_operation_and_states_the_readouts_that_are_left_open() {
    let (tell, told) = std::sync::mpsc::channel();
    let library = Arc::new(live_library(true));
    let (own, mut measured) = (Arc::clone(&library), 0);
    // True, false, nothing, and then true.
    let tester = Box::new(move |placed: &Placed| {
        tell.send(placed.clone()).unwrap();
        if own.name(placed.gadget) != "Measure" {
            return vec![];
        }
        measured += 1;
        [vec![Some(true)], vec![Some(false)], vec![], vec![Some(true)]][measured - 1].clone()
    });
    let machine = Machine::start_tested(library, Clock::unpaced(), &MachineOptions::new(1), tester).unwrap();
    let mut reference = Reference::new(true);
    let mut expected = vec![];
    let mut run = |name: &str, start: Option<Cycle>, stated: &[Option<bool>], truth: &[Option<bool>]| {
        let operation = Operation {
            start,
            readouts: stated,
            ..Operation::new(machine.library().gadget(name).unwrap(), &[Qubit(0)])
        };
        let outcomes = machine.submit(&operation)?.wait()?;
        for idle in outcomes.inserted.iter().flat_map(Idling::iter) {
            reference.sample(&idle.placed, &[]);
        }
        assert_eq!(outcomes.words, reference.sample(&outcomes.placed, truth));
        expected.push(outcomes.placed);
        Ok::<_, LiveError>(())
    };
    run("Prepare", None, &[], &[]).unwrap();
    run("Measure", None, &[], &[Some(true)]).unwrap();
    run("Prepare", None, &[], &[]).unwrap();
    // The caller knows better.
    run("Measure", None, &[Some(true)], &[Some(true)]).unwrap();
    run("Prepare", None, &[], &[]).unwrap();
    // It hears nothing of the idle gadgets in between.
    let error = run("Measure", Some(7), &[], &[]).unwrap_err().to_string();
    assert_eq!(error, "the tester states 0 values for the 1 logical readouts of Measure");
    // As nothing has changed, it hears the same again.
    run("Measure", Some(7), &[], &[Some(true)]).unwrap();
    expected.insert(5, expected[5].clone());
    assert_eq!(told.try_iter().collect::<Vec<_>>(), expected);
}

#[test]
fn an_error_ends_all_waits() {
    let mut jit = jit_library();
    let base = jit.gadget_types[5].base.as_mut().unwrap();
    let readout = base.readouts[0].clone();
    base.readouts.push(readout);
    base.readout_propagation = None;
    let library = Arc::new(GadgetLibrary::new(&jit, 1).unwrap());
    let options = MachineOptions {
        partitions: vec![vec![Qubit(0)], vec![Qubit(1)]],
        ..MachineOptions::new(0)
    };
    let machine = Machine::start(library, Clock::manual(CYCLE), &options).unwrap();
    let mut other = machine.apply("Prepare", &[Qubit(1)]).unwrap();
    drop(machine.apply("Prepare", &[Qubit(0)]).unwrap());
    let contradiction = Operation {
        readouts: &[Some(true), Some(false)],
        ..Operation::new(machine.library().gadget("Measure").unwrap(), &[Qubit(0)])
    };
    let clone = machine.clone();
    let waiting = std::thread::spawn(move || block_on(clone.wait(1000)).unwrap_err().to_string());
    let error = machine.submit(&contradiction).unwrap().wait().unwrap_err().to_string();
    assert!(
        error.starts_with("the machine has stopped: ") && error.contains("cannot satisfy"),
        "{error}"
    );
    assert_eq!(block_on(&mut other).unwrap_err().to_string(), error);
    assert_eq!(waiting.join().unwrap(), error);
    for refusal in [
        machine.submit(&contradiction).unwrap_err(),
        machine.apply("Prepare", &[Qubit(1)]).unwrap_err(),
        block_on(machine.wait(0)).unwrap_err(),
    ] {
        assert_eq!(refusal.to_string(), error);
    }
    // The thread itself knows best.
    assert!(matches!(machine.stop().unwrap_err(), LiveError::Sampler(_)));
}

#[test]
fn everything_requested_takes_place_after_the_last_handle_is_gone() {
    let clock = Clock::manual(CYCLE);
    let machine = start(&[&[0], &[1]], &clock, false);
    let pending = machine.apply("Prepare", &[Qubit(1)]).unwrap();
    let (shared, clone) = (Arc::downgrade(&machine.handle.shared), machine.clone());
    drop(machine);
    let second = clone.apply("Idle", &[Qubit(1)]).unwrap();
    drop(clone);
    settle();
    assert!(shared.upgrade().is_some());
    clock.advance_to(2);
    assert_eq!(block_on(pending).unwrap().placed.cycles, 0..1);
    assert_eq!(block_on(second).unwrap().placed.cycles, 1..2);
    // No thread is left.
    until(|| shared.strong_count() == 0);
}

#[test]
fn a_machine_that_was_stopped_refuses_requests_of_its_clones() {
    let clock = Clock::manual(CYCLE);
    let machine = start(&[&[0], &[1]], &clock, false);
    let clone = machine.clone();
    let pending = machine.apply("Prepare", &[Qubit(0)]).unwrap();
    let stopping = std::thread::spawn(move || machine.stop());
    until(|| clone.handle.shared.parts.iter().all(|part| part.lock().is_closed));
    let told = "the machine has stopped: it was told to";
    assert_eq!(clone.apply("Prepare", &[Qubit(0)]).unwrap_err().to_string(), told);
    assert_eq!(block_on(clone.wait(5)).unwrap_err().to_string(), told);
    assert!(!stopping.is_finished());
    clock.advance_to(1);
    assert_eq!(stopping.join().unwrap().unwrap().operations, 1);
    block_on(pending).unwrap();
    assert_eq!(clone.stop().unwrap().operations, 1);
}

#[test]
fn everyone_who_stops_a_machine_waits_for_its_end() {
    let clock = Clock::manual(CYCLE);
    let machine = start(&[&[0], &[1]], &clock, false);
    drop(machine.apply("Prepare", &[Qubit(0)]).unwrap());
    let (told, stopped) = std::sync::mpsc::channel();
    for machine in [machine.clone(), machine.clone(), machine] {
        let told = told.clone();
        std::thread::spawn(move || told.send(machine.stop().unwrap()));
    }
    assert!(stopped.recv_timeout(Duration::from_millis(50)).is_err());
    clock.advance_to(1);
    for _ in 0..3 {
        assert_eq!(stopped.recv_timeout(SOON).unwrap().operations, 1);
    }
}

#[test]
fn a_machine_does_not_go_on_for_those_who_wait_for_a_cycle() {
    let library = Arc::new(live_library(false));
    for is_cancelled in [true, false] {
        for stops in [true, false] {
            let clock = Clock::paced(Instant::now(), Duration::from_millis(1));
            let machine = Machine::start(Arc::clone(&library), clock, &MachineOptions::new(1)).unwrap();
            let shared = Arc::downgrade(&machine.handle.shared);
            let wait = machine.clone();
            let receiver = if is_cancelled {
                let limited = async { tokio::time::timeout(Duration::from_millis(10), wait.wait(1_000_000_000)).await };
                assert!(block_on(limited).is_err());
                drop(wait);
                None
            } else if stops {
                let (told, receiver) = std::sync::mpsc::channel();
                std::thread::spawn(move || told.send(block_on(wait.wait(1_000_000_000)).unwrap_err().to_string()));
                // It is on the desk, or already with the thread.
                settle();
                Some(receiver)
            } else {
                continue;
            };
            if stops {
                let (told, stopped) = std::sync::mpsc::channel();
                std::thread::spawn(move || told.send(machine.stop()));
                stopped.recv_timeout(SOON).unwrap().unwrap();
            } else {
                drop(machine);
            }
            if let Some(receiver) = receiver {
                assert_eq!(
                    receiver.recv_timeout(SOON).unwrap(),
                    "the machine has stopped: it was told to"
                );
            }
            until(|| shared.strong_count() == 0);
        }
    }
}

#[test]
fn alarms_for_which_nobody_waits_are_removed() {
    let mut alarms = Alarms::default();
    let mut waiting = vec![];
    for over in 0..10_000 {
        let (sender, receiver) = oneshot::channel();
        alarms.add(20_000 - over, sender);
        if over % 1000 == 0 {
            waiting.push((20_000 - over, receiver));
        }
        assert!(alarms.senders.len() <= 10 + 64);
    }
    assert!(alarms.next().unwrap() <= 11_000);
    alarms.ring(15_000);
    assert!(alarms.next().unwrap() > 15_000);
    for (over, receiver) in &mut waiting {
        assert_eq!(receiver.try_recv().is_ok(), *over <= 15_000);
    }
}

#[test]
fn a_patch_can_wait_for_longer_than_there_is_room() {
    let clock = Clock::manual(CYCLE);
    let options = MachineOptions {
        capacity: 1,
        ..MachineOptions::new(1)
    };
    let machine = Machine::start(Arc::new(live_library(true)), clock.clone(), &options).unwrap();
    let mut reference = Reference::new(true);
    clock.advance_to(1);
    let prepare = machine.apply("Prepare", &[Qubit(0)]).unwrap();
    clock.advance_to(20_000);
    reference.sample(&block_on(prepare).unwrap().placed, &[]);
    let measure = machine.apply("Measure", &[Qubit(0)]).unwrap();
    clock.advance_to(20_002);
    let outcomes = block_on(measure).unwrap();
    // After cycle 3, 4,999 gadgets of four cycles and two of one cycle.
    assert_eq!((outcomes.placed.cycles.clone(), outcomes.idles()), (20_001..20_002, 5001));
    assert_eq!((outcomes.inserted.len(), outcomes.inserted[0].cycles()), (2, 3..19_999));
    for one in outcomes.all() {
        assert_eq!(one.words, reference.sample(&one.placed, &[]));
    }
    let statistics = machine.stop().unwrap();
    assert_eq!((statistics.operations, statistics.inserted, statistics.gap), (2, 5001, 0));
    assert!(
        statistics.late > 4990 && statistics.latest >= 19_000 * CYCLE,
        "{statistics:?}"
    );
}

#[test]
fn a_patch_idles_until_an_operation_in_the_far_future() {
    let clock = Clock::manual(CYCLE);
    let machine = start(&[&[0], &[1]], &clock, true);
    drop(machine.apply("Prepare", &[Qubit(0)]).unwrap());
    let operation = Operation {
        start: Some(3_000),
        ..Operation::new(machine.library().gadget("Measure").unwrap(), &[Qubit(0)])
    };
    let mut measure = machine.submit(&operation).unwrap();
    assert!(format!("{measure:?}").starts_with("Pending { placed: Placed { id: "));
    clock.advance_to(2_999);
    settle();
    assert!(measure.try_take().unwrap().is_none());
    clock.advance_to(3_001);
    let outcomes = block_on(measure).unwrap();
    assert_eq!((outcomes.idles(), outcomes.late), (749 + 3, Duration::ZERO));
}

/// The time for which a thread with this name has used a CPU, in hundredths of a second.
#[cfg(target_os = "linux")]
fn cpu_time(name: &str) -> u64 {
    let tasks = std::fs::read_dir("/proc/self/task").unwrap().map(|task| task.unwrap().path());
    let stats = tasks.filter_map(|task| std::fs::read_to_string(task.join("stat")).ok());
    let own = stats.filter_map(|stat| {
        let (_, rest) = stat.split_once(&format!("({name}) "))?;
        let fields: Vec<&str> = rest.split(' ').collect();
        Some(fields[11].parse::<u64>().unwrap() + fields[12].parse::<u64>().unwrap())
    });
    own.sum()
}

#[cfg(target_os = "linux")]
#[test]
fn a_thread_sleeps_until_a_patch_has_to_idle_again() {
    // No other test has so many partitions, which give their threads the names.
    let partitions: Vec<Vec<u32>> = (0..9).map(|qubit| vec![qubit]).collect();
    let partitions: Vec<&[u32]> = partitions.iter().map(Vec::as_slice).collect();
    let machine = start(&partitions, &Clock::manual(CYCLE), true);
    drop(machine.apply("Prepare", &[Qubit(8)]).unwrap());
    let operation = Operation {
        start: Some(100_000),
        ..Operation::new(machine.library().gadget("Measure").unwrap(), &[Qubit(8)])
    };
    let pending = machine.submit(&operation).unwrap();
    settle();
    let before = cpu_time("deq-live-8");
    std::thread::sleep(Duration::from_millis(400));
    let used = cpu_time("deq-live-8") - before;
    assert!(used < 20, "{used} of 40 hundredths");
    machine.clock().advance_to(100_001);
    pending.wait().unwrap();
}

#[test]
fn a_tester_cannot_ask_its_own_machine() {
    let (own, other) = (Arc::new(OnceLock::<Machine>::new()), start(&[&[0]], &Clock::unpaced(), false));
    let (machine, asked) = (Arc::clone(&own), Arc::new(AtomicUsize::new(0)));
    let count = Arc::clone(&asked);
    let tester: Tester = Box::new(move |placed: &Placed| {
        let machine = machine.get().unwrap();
        let qubit = placed.qubits[0];
        let refusals = [
            machine.free(qubit).err(),
            machine.apply("Prepare", &[qubit]).err(),
            futures_util::FutureExt::now_or_never(machine.wait(0)).unwrap().err(),
            machine.clone().stop().err(),
        ];
        for refusal in refusals {
            assert_eq!(
                refusal.unwrap().to_string(),
                "a tester cannot ask its own machine for anything"
            );
            count.fetch_add(1, Ordering::Relaxed);
        }
        // Others are fine.
        other.apply("Prepare", &[Qubit(0)]).unwrap().wait().unwrap();
        vec![]
    });
    let library = Arc::new(live_library(false));
    let machine = Machine::start_tested(library, Clock::unpaced(), &MachineOptions::new(1), tester).unwrap();
    assert!(own.set(machine.clone()).is_ok());
    let (told, done) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        machine.apply("Prepare", &[Qubit(0)]).unwrap().wait().unwrap();
        // Later, this thread can ask again.
        told.send(machine.free(Qubit(0)).unwrap())
    });
    assert_eq!(done.recv_timeout(SOON).unwrap(), 1);
    assert_eq!(asked.load(Ordering::Relaxed), 4);
}

#[test]
fn a_panic_ends_all_waits_and_reaches_whoever_stops_the_machine() {
    let clock = Clock::manual(CYCLE);
    let machine = start(&[&[0], &[1]], &clock, false);
    let pending = machine.apply("Prepare", &[Qubit(1)]).unwrap();
    // An idle gadget for an operation that does not exist.
    let mut record = Box::new(Record::new());
    let operation = Operation::new(machine.library().gadget("Prepare").unwrap(), &[Qubit(0)]);
    record.fill(&operation, 0, machine.library(), &mut [Place::default()], 2, Some(1));
    record.before = 77;
    let part = &machine.handle.shared.parts[0];
    part.lock().requests.push(Request::Sample(record, None));
    part.call();
    clock.advance_to(1);
    let first = block_on(machine.wait(50)).unwrap_err().to_string();
    assert_eq!(first, "the machine has stopped: one of its threads has panicked");
    // This one may have come before.
    if let Err(error) = block_on(pending) {
        assert_eq!(error.to_string(), first);
    }
    let stop = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| machine.stop()));
    let panic = stop.unwrap_err();
    let message = panic.downcast_ref::<String>().map(String::as_str);
    let message = message.or_else(|| panic.downcast_ref::<&str>().copied()).unwrap();
    assert!(message.contains("ends after its idle gadgets"), "{message}");
}

#[test]
fn threads_need_valid_partitions_and_cpus() {
    let refusal = |partitions: &[&[u32]], cpus: &[usize]| {
        let partitions = partitions.iter().map(|part| part.iter().copied().map(Qubit).collect());
        let options = MachineOptions {
            partitions: partitions.collect(),
            cpus: cpus.to_vec(),
            capacity: 1,
        };
        let machine = Machine::start(Arc::new(live_library(false)), Clock::unpaced(), &options);
        machine.err().map(|error| error.to_string())
    };
    let expected = Some("the partitions need the qubits from 0 on, each of them once".to_string());
    assert_eq!(refusal(&[&[0], &[0]], &[]), expected);
    let expected = Some("a machine needs a CPU for every partition, or none".to_string());
    assert_eq!(refusal(&[&[0], &[1]], &[0]), expected);
    assert_eq!(refusal(&[&[0], &[1]], &[]), None);
    #[cfg(target_os = "linux")]
    {
        let allowed = crate::misc::topology::parse_cpus(
            std::fs::read_to_string("/proc/self/status")
                .unwrap()
                .lines()
                .find_map(|line| line.strip_prefix("Cpus_allowed_list:"))
                .unwrap()
                .trim(),
        )
        .unwrap();
        assert_eq!(refusal(&[&[0]], &allowed[..1]), None);
        let missing = refusal(&[&[0]], &[1 << 20]).unwrap();
        assert!(missing.starts_with("a thread of the machine cannot start: "), "{missing}");
    }
}
