use super::super::fixture::{PATCH, SEED, jit_library};
use super::*;

const TOTAL: u64 = 10;

fn library() -> GadgetLibrary {
    let mut library = GadgetLibrary::new(&jit_library(), 1).unwrap();
    library.describe("Merge", &[6, 6, 7], &[0, 2]).unwrap();
    library
}

fn patch(free: Cycle, count: u64, last: u64, patch: (u64, u64)) -> Place {
    Place {
        free,
        count,
        last,
        patch: Some(patch),
    }
}

#[test]
fn an_operation_takes_its_place_behind_those_on_its_qubits() {
    let library = library();
    let qubits = [Qubit(7), Qubit(0), Qubit(3)];
    let mut places = [
        patch(4, 2, 11, (1, PATCH)),
        patch(9, 5, 12, (0, PATCH)),
        patch(6, 0, 13, (0, PATCH)),
    ];
    let operation = Operation {
        home: 1,
        ..Operation::new(library.gadget("Merge").unwrap(), &qubits)
    };
    let mut placed = Placed::new();
    placed.place(&operation, 10, &library, &mut places, TOTAL);
    // The sixth one that qubit 0 counts.
    let expected = Placed {
        id: 5 * TOTAL + 1,
        gadget: operation.gadget,
        qubits: qubits.to_vec(),
        inputs: vec![(11, 1), (12, 0), (13, 0)],
        cycles: 10..13,
        gap: 6 + 1 + 4,
        is_inserted: false,
        tag: 0,
    };
    assert_eq!(placed, expected);
    // The patch of the second qubit is measured.
    let last = expected.id;
    let gone = Place {
        patch: None,
        ..patch(13, 6, last, (0, 0))
    };
    assert_eq!(places, [patch(13, 2, last, (0, PATCH)), gone, patch(13, 0, last, (1, PATCH))]);
    // A new patch replaces what is there, without a gap. The old values are gone.
    let (prepare, mut places) = (library.gadget("Seed").unwrap(), [places[2]]);
    placed.place(&Operation::new(prepare, &[Qubit(3)]), 20, &library, &mut places, TOTAL);
    let expected = Placed {
        id: 4,
        gadget: prepare,
        qubits: vec![Qubit(3)],
        inputs: vec![],
        cycles: 20..21,
        gap: 0,
        is_inserted: false,
        tag: 0,
    };
    assert_eq!((placed, places), (expected, [patch(21, 1, 4, (0, SEED))]));
}

#[test]
fn an_operation_begins_when_its_qubits_are_free_and_not_in_the_past() {
    let library = library();
    let (merge, qubits) = (library.gadget("Merge").unwrap(), [0, 1, 2].map(Qubit));
    let places = [4, 9, 6].map(|free| patch(free, 0, 1, (0, PATCH)));
    let start = |start, next| {
        let operation = Operation {
            start,
            ..Operation::new(merge, &qubits)
        };
        start_of(&operation, library.get(merge).unwrap(), &places, || next).map_err(|error| error.to_string())
    };
    assert_eq!((start(None, 0), start(None, 9), start(None, 12)), (Ok(9), Ok(9), Ok(12)));
    // Who says when it begins may be late.
    assert_eq!((start(Some(9), 30), start(Some(40), 30)), (Ok(9), Ok(40)));
    assert_eq!(start(Some(8), 0), Err("qubit 1 is busy until cycle 9".into()));
    assert_eq!(start(Some(3), 0), Err("qubit 0 is busy until cycle 4".into()));
    assert_eq!(start(Some(Cycle::MAX - 3), 0), Ok(Cycle::MAX - 3));
    let message = "there is no cycle with such a high number";
    assert_eq!(start(Some(Cycle::MAX - 2), 0), Err(message.into()));
}

#[test]
fn an_operation_needs_patches_of_the_right_type() {
    let library = library();
    let refusal = |gadget: &str, place: Place| {
        let operation = Operation::new(library.gadget(gadget).unwrap(), &[Qubit(5)]);
        let gadget = library.get(operation.gadget).unwrap();
        start_of(&operation, gadget, &[place], || 0)
            .err()
            .map(|error| error.to_string())
    };
    let nothing = Place::default();
    assert_eq!(refusal("Idle", nothing), Some("qubit 5 has no patch for Idle".into()));
    assert_eq!(
        refusal("Idle", patch(0, 0, 1, (0, SEED))),
        Some("qubit 5 has no patch for Idle".into())
    );
    assert_eq!(refusal("Grow", patch(0, 0, 1, (0, SEED))), None);
    assert_eq!(refusal("Prepare", nothing), None);
}

#[test]
fn an_operation_has_to_fit_its_gadget_and_the_machine() {
    let library = library();
    let refusal = |gadget: &str, qubits: &[u32], home, readouts: &[Option<bool>]| {
        let qubits: Vec<Qubit> = qubits.iter().copied().map(Qubit).collect();
        let operation = Operation {
            home,
            readouts,
            ..Operation::new(library.gadget(gadget).unwrap(), &qubits)
        };
        gadget_of(&operation, &library, 10).err().map(|error| error.to_string())
    };
    assert_eq!(refusal("Merge", &[9, 0, 4], 2, &[]), None);
    assert_eq!(refusal("Merge", &[9, 0, 4], 0, &[None]), None);
    assert_eq!(
        refusal("Merge", &[9, 0], 0, &[]),
        Some("Merge acts on 3 qubits and not on 2".into())
    );
    assert_eq!(
        refusal("Merge", &[9, 10, 4], 0, &[]),
        Some("the machine has no qubit 10".into())
    );
    assert_eq!(refusal("Merge", &[9, 0, 9], 0, &[]), Some("qubit 9 is given twice".into()));
    let message = "the qubit that counts an operation has to be one of its own";
    assert_eq!(refusal("Merge", &[9, 0, 4], 3, &[]), Some(message.into()));
    let message = "2 values for the 1 logical readouts of Merge";
    assert_eq!(refusal("Merge", &[9, 0, 4], 0, &[None, None]), Some(message.into()));
    let operation = Operation::new(GadgetId::NONE, &[]);
    let message = "the gadget is from another library";
    assert_eq!(gadget_of(&operation, &library, 10).err().unwrap().to_string(), message);
}
