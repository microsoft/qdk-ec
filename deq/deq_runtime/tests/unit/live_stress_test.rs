//! Programs in several threads that use a machine in every way at once, with very little room, and stop whenever they like.

use super::*;
use crate::live::fixture::{live_library, random_program};
use rand::{RngExt as _, SeedableRng as _};
use std::sync::mpsc;
use std::time::Instant;

type Rng = rand_xoshiro::Xoshiro256StarStar;

/// Longer than any of these programs takes, even on a busy computer.
const LIMIT: Duration = Duration::from_secs(60);

/// Whether a program can go on after this.
fn is_expected(error: &LiveError) -> bool {
    match error {
        LiveError::Full | LiveError::NoPatch { .. } | LiveError::Busy { .. } => true,
        LiveError::Stopped(reason) => reason == "it was told to",
        _ => false,
    }
}

/// Every operation that has its place gets its outcomes, unless this program has taken them before.
fn check(id: u64, outcomes: Result<Outcomes>) {
    match outcomes {
        Ok(outcomes) => assert_eq!(outcomes.placed.id, id),
        Err(error) => assert!(matches!(error, LiveError::Taken), "{error}"),
    }
}

async fn program(machine: Machine, seed: u64, accepted: Arc<AtomicUsize>) {
    let mut rng = Rng::seed_from_u64(seed);
    let mut pending: Vec<Pending> = vec![];
    for step in random_program(&mut rng, 6, 150) {
        // All programs use the same qubits, so a patch can be gone.
        let operation = Operation {
            readouts: &step.readouts,
            start: step.pause.map(|pause| machine.free(step.qubits[0]).unwrap() + pause),
            ..Operation::new(machine.library().gadget(step.name).unwrap(), &step.qubits)
        };
        match machine.submit(&operation) {
            Ok(one) => {
                accepted.fetch_add(1, Ordering::Relaxed);
                pending.push(one);
            }
            Err(error) => {
                assert!(is_expected(&error), "{error}");
                tokio::task::yield_now().await;
            }
        }
        let limit = Duration::from_micros(rng.random_range(0..300));
        let over = machine.clock().next() + rng.random_range(0..50);
        match rng.random_range(0..10) {
            // Waits that are given up most of the time.
            0 => drop(tokio::time::timeout(limit, machine.wait(over)).await),
            1 => drop(tokio::time::timeout(limit, machine.wait(Cycle::MAX)).await),
            2 => drop(tokio::time::timeout(limit, machine.room(&step.qubits, 1)).await),
            3 if !pending.is_empty() => {
                let one = pending.swap_remove(rng.random_range(0..pending.len()));
                let id = one.placed().id;
                if let Ok(outcomes) = tokio::time::timeout(limit, one).await {
                    check(id, outcomes);
                }
            }
            4 if !pending.is_empty() => drop(pending.swap_remove(0)),
            5 => {
                for one in &mut pending {
                    let _ = one.try_take();
                }
            }
            6 => drop(machine.clone()),
            7 => tokio::task::yield_now().await,
            _ => {}
        }
    }
    // Everything that had its place has outcomes, whatever the others do.
    for one in pending {
        let id = one.placed().id;
        check(id, one.await);
    }
}

fn run(seed: u64) {
    let mut rng = Rng::seed_from_u64(seed);
    let mut qubits: Vec<u32> = (0..6).collect();
    let mut partitions = vec![vec![]; rng.random_range(1..4)];
    while let Some(qubit) = qubits.pop() {
        let part = if qubits.len() < partitions.len() {
            qubits.len()
        } else {
            rng.random_range(0..partitions.len())
        };
        partitions[part].push(Qubit(qubit));
    }
    let options = MachineOptions {
        partitions,
        cpus: vec![],
        capacity: rng.random_range(1..6),
    };
    let clock = match seed % 3 {
        0 => Clock::unpaced(),
        1 => Clock::paced(Instant::now(), Duration::from_micros(2)),
        _ => Clock::paced(Instant::now(), Duration::from_micros(50)),
    };
    let library = Arc::new(live_library(true));
    let machine = if rng.random() {
        let own = Arc::clone(&library);
        let tester: Tester = Box::new(move |placed| vec![None; own.get(placed.gadget).unwrap().readouts]);
        Machine::start_tested(library, clock, &options, tester)
    } else {
        Machine::start(library, clock, &options)
    };
    let (machine, accepted) = (machine.unwrap(), Arc::new(AtomicUsize::new(0)));
    let shared = Arc::downgrade(&machine.handle.shared);
    let programs: Vec<_> = (0..4)
        .map(|index| {
            let (machine, accepted) = (machine.clone(), Arc::clone(&accepted));
            std::thread::spawn(move || {
                let runtime = tokio::runtime::Builder::new_current_thread().enable_time().build().unwrap();
                runtime.block_on(program(machine, 4 * seed + index, accepted));
            })
        })
        .collect();
    let stops: Vec<_> = (0..rng.random_range(0..3))
        .map(|_| {
            let (machine, pause) = (machine.clone(), Duration::from_micros(rng.random_range(0..20_000)));
            std::thread::spawn(move || {
                std::thread::sleep(pause);
                machine.stop().unwrap().operations
            })
        })
        .collect();
    drop(machine);
    for program in programs {
        program.join().unwrap();
    }
    for stop in stops {
        assert_eq!(stop.join().unwrap(), accepted.load(Ordering::Relaxed) as u64);
    }
    // No thread is left.
    while shared.strong_count() > 0 {
        std::thread::yield_now();
    }
}

#[test]
fn nobody_waits_in_vain_whatever_the_others_do() {
    for seed in 0..60 {
        let (tell, told) = mpsc::channel();
        let thread = std::thread::spawn(move || {
            run(seed);
            let _ = tell.send(());
        });
        match told.recv_timeout(LIMIT) {
            Err(mpsc::RecvTimeoutError::Timeout) => panic!("seed {seed}: somebody waits in vain"),
            // Ended, or failed.
            _ => thread.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic)),
        }
    }
}
