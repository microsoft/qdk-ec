use super::super::fixture::{PATCH, SEED, jit_library};
use super::*;

fn library() -> GadgetLibrary {
    GadgetLibrary::new(&jit_library(), 1).unwrap()
}

fn get<'a>(library: &'a GadgetLibrary, name: &str) -> &'a Gadget {
    library.get(library.gadget(name).unwrap()).unwrap()
}

fn rounds(gadget: &Gadget) -> Vec<(Cycle, Range<usize>)> {
    gadget
        .rounds
        .iter()
        .map(|round| (round.end, round.outcomes.clone()))
        .collect()
}

#[test]
fn without_a_description_a_gadget_takes_one_cycle() {
    let library = library();
    let merge = get(&library, "Merge");
    assert_eq!((merge.cycles, rounds(merge)), (1, vec![(1, 0..19)]));
    assert_eq!((merge.qubits(), &merge.kept[..]), (3, &[0, 1][..]));
    assert_eq!((merge.measurements, merge.readouts), (19, 1));
    assert_eq!((&merge.inputs[..], &merge.outputs[..]), (&[PATCH; 3][..], &[PATCH; 2][..]));
    // Without outcomes, too.
    let frame = get(&library, "Frame");
    assert_eq!((frame.cycles, rounds(frame)), (1, vec![(1, 0..0)]));
    assert_eq!(get(&library, "Split").qubits(), 2);
    let split = library.gadget("Split").unwrap();
    assert_eq!(
        (library.name(split), split.number(), library.gadget_type(split)),
        ("Split", 8, 9)
    );
}

#[test]
fn outcomes_arrive_in_the_cycles_that_have_some_and_the_last_cycle_counts() {
    let mut library = library();
    library.describe("Merge", &[0, 6, 0, 13, 0], &[2, 0]).unwrap();
    let merge = get(&library, "Merge");
    assert_eq!((merge.cycles, &merge.kept[..]), (5, &[2, 0][..]));
    assert_eq!(rounds(merge), [(2, 0..6), (4, 6..19), (5, 19..19)]);
    library.describe("Frame", &[], &[0]).unwrap();
    assert_eq!(
        (get(&library, "Frame").cycles, rounds(get(&library, "Frame"))),
        (0, vec![(0, 0..0)])
    );
}

#[test]
fn a_description_has_to_fit() {
    let mut library = library();
    let mut refusal =
        |gadget: &str, outcomes: &[usize], kept: &[usize]| library.describe(gadget, outcomes, kept).unwrap_err().to_string();
    assert_eq!(refusal("Nothing", &[1], &[]), "no gadget named Nothing");
    let message = "Idle: the outcomes of its cycles are not as many as its measurements";
    assert_eq!(refusal("Idle", &[1], &[0]), message);
    assert_eq!(refusal("Idle", &[], &[0]), message);
    assert_eq!(refusal("Merge", &[19], &[0]), "Merge: every output port needs a qubit");
    for kept in [[0, 3], [1, 1]] {
        let message = "Merge: the output ports need different qubits of the gadget";
        assert_eq!(refusal("Merge", &[19], &kept), message);
    }
    // Nothing has changed.
    assert_eq!(
        (get(&library, "Merge").cycles, &get(&library, "Merge").kept[..]),
        (1, &[0, 1][..])
    );
}

#[test]
fn a_patch_waits_in_the_longest_gadgets_that_fit() {
    let mut library = library();
    let names = |library: &GadgetLibrary, ptype, cycles| -> Vec<String> {
        library
            .idling(ptype, cycles)
            .flat_map(|(id, count)| (0..count).map(move |_| id))
            .map(|id| library.name(id).into())
            .collect()
    };
    assert!(names(&library, PATCH, 9).is_empty());
    library.idle_with("Idle4").unwrap();
    library.idle_with("Idle").unwrap();
    library.idle_with("Idle").unwrap();
    library.describe("Idle4", &[2; 4], &[0]).unwrap();
    assert_eq!(names(&library, PATCH, 9), ["Idle4", "Idle4", "Idle"]);
    assert_eq!(names(&library, PATCH, 4), ["Idle4"]);
    assert_eq!(names(&library, PATCH, 2), ["Idle", "Idle"]);
    assert!(names(&library, PATCH, 0).is_empty() && names(&library, SEED, 9).is_empty());
    // A gadget that takes no time fills none.
    library.describe("Frame", &[], &[0]).unwrap();
    library.idle_with("Frame").unwrap();
    assert_eq!(names(&library, PATCH, 1), ["Idle"]);
}

#[test]
fn a_gadget_that_changes_more_than_time_cannot_idle() {
    let mut library = library();
    let mut refusal = |gadget: &str| library.idle_with(gadget).unwrap_err().to_string();
    assert_eq!(refusal("Nothing"), "no gadget named Nothing");
    for gadget in ["Prepare", "Measure", "Merge", "Split"] {
        assert_eq!(
            refusal(gadget),
            format!("{gadget} cannot idle, as it does not act on a single patch")
        );
    }
    assert_eq!(refusal("Grow"), "Grow cannot idle, as it does not keep its patch");
    let mut jit = jit_library();
    let base = jit.gadget_types[1].base.as_mut().unwrap();
    base.readouts.push(crate::bin::gadget_type::Readout::default());
    base.readout_propagation = None;
    let error = GadgetLibrary::new(&jit, 1)
        .unwrap()
        .idle_with("Idle")
        .unwrap_err()
        .to_string();
    assert_eq!(error, "Idle cannot idle, as it does not keep its patch");
}

#[test]
fn malformed_libraries_are_refused() {
    let refusal = |jit: &crate::jit::JitLibrary| GadgetLibrary::new(jit, 1).err().unwrap().to_string();
    let mut jit = jit_library();
    jit.gadget_types[1].base.as_mut().unwrap().name = "Prepare".into();
    assert_eq!(refusal(&jit), "several gadget types are named Prepare");
    let mut jit = jit_library();
    jit.gadget_types[1].unfinished_checks.clear();
    assert_eq!(
        refusal(&jit),
        "gadget type 2 (Idle): unfinished checks do not match output stabilizers"
    );
}
