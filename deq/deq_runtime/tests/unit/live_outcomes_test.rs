use super::*;
use crate::live::fixture::live_library;
use crate::live::{GadgetLibrary, Machine, MachineOptions};
use crate::misc::clock::Clock;
use std::sync::Arc;

fn placed(library: &GadgetLibrary, id: u64, from: (u64, u64), cycle: Cycle) -> Placed {
    Placed {
        id,
        gadget: library.gadget("Idle4").unwrap(),
        qubits: vec![Qubit(1)],
        inputs: vec![from],
        cycles: cycle..cycle + 4,
        gap: 0,
        is_inserted: true,
        tag: 0,
    }
}

#[test]
fn a_row_of_idle_gadgets_has_each_of_them() {
    let library = live_library(false);
    let gadgets = [
        placed(&library, 5, (2, 1), 10),
        placed(&library, 8, (5, 0), 14),
        placed(&library, 11, (8, 0), 18),
    ];
    let words = [[1, 2], [3, 4], [5, 6]];
    for lost in [[[0, 0], [0, 0], [0, 0]], [[0, 0], [0, 8], [0, 0]], [[7, 0], [0, 0], [0, 9]]] {
        let mut all = vec![];
        for (index, placed) in gadgets.iter().enumerate() {
            Idling::add(
                &mut all,
                placed,
                &words[index],
                &lost[index],
                Duration::from_nanos(7 - index as u64),
                3,
            );
        }
        let [idling] = &all[..] else { panic!("one row") };
        assert_eq!((idling.qubit(), idling.cycles()), (Qubit(1), 10..22));
        assert_eq!(idling.lost.is_empty(), lost == [[0; 2]; 3]);
        let expected = (0..3).map(|index| Outcomes {
            placed: gadgets[index].clone(),
            words: words[index].to_vec(),
            lost: lost[index].to_vec(),
            late: Duration::from_nanos(7),
            inserted: vec![],
        });
        assert!(idling.iter().eq(expected));
    }
}

#[test]
fn what_does_not_follow_begins_a_new_row() {
    let library = live_library(false);
    let mut all = vec![];
    let other = Placed {
        gadget: library.gadget("Idle").unwrap(),
        ..placed(&library, 8, (5, 0), 14)
    };
    let gadgets = [
        placed(&library, 5, (2, 1), 10),
        // On another qubit, in the same cycles.
        placed(&library, 6, (3, 0), 10),
        placed(&library, 8, (5, 0), 14),
        placed(&library, 9, (6, 0), 14),
        placed(&library, 17, (14, 0), 14),
        other,
    ];
    for placed in &gadgets {
        Idling::add(&mut all, placed, &[placed.id], &[0], Duration::ZERO, 3);
    }
    let ids: Vec<Vec<u64>> = all
        .iter()
        .map(|idling| idling.iter().map(|one| one.placed.id).collect())
        .collect();
    assert_eq!(ids, [vec![5, 8], vec![6, 9], vec![17], vec![8]]);
    assert!(all.iter().flat_map(Idling::iter).all(|one| one.words == [one.placed.id]));
}

#[test]
fn outcomes_list_the_idle_gadgets_before_their_own() {
    let machine = Machine::start(Arc::new(live_library(true)), Clock::unpaced(), &MachineOptions::new(1)).unwrap();
    drop(machine.apply("Prepare", &[Qubit(0)]).unwrap());
    let operation = crate::live::Operation {
        start: Some(10),
        ..crate::live::Operation::new(machine.library().gadget("Measure").unwrap(), &[Qubit(0)])
    };
    let outcomes = machine.submit(&operation).unwrap().wait().unwrap();
    assert_eq!((outcomes.idles(), outcomes.inserted.len()), (3, 2));
    let all: Vec<Outcomes> = outcomes.all().collect();
    let cycles: Vec<_> = all.iter().map(|one| one.placed.cycles.clone()).collect();
    assert_eq!(cycles, [1..5, 5..9, 9..10, 10..11]);
    assert!(all.iter().all(|one| one.inserted.is_empty()));
    assert_eq!(all[3].words, outcomes.words);
}
