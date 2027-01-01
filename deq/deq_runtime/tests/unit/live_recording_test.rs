use super::super::fixture::{Step, jit_library, live_library, random_program};
use super::*;
use crate::live::{Machine, MachineOptions, Operation, Qubit};
use crate::misc::clock::Clock;
use prost_types::value::Kind;
use rand::SeedableRng as _;
use rand::seq::SliceRandom as _;

type Rng = rand_xoshiro::Xoshiro256StarStar;

const CYCLE: Duration = Duration::from_nanos(1500);

/// What happens in a program on two partitions, one element for every operation that it has asked for.
fn run(program: &[Step]) -> (Arc<GadgetLibrary>, Vec<Outcomes>) {
    let library = Arc::new(live_library(true));
    let options = MachineOptions {
        partitions: vec![vec![Qubit(3), Qubit(0)], vec![Qubit(1), Qubit(4), Qubit(2)]],
        ..MachineOptions::new(0)
    };
    let machine = Machine::start(Arc::clone(&library), Clock::unpaced(), &options).unwrap();
    let pending = program.iter().map(|step| {
        let free = step.qubits.iter().map(|&qubit| machine.free(qubit).unwrap()).max();
        let operation = Operation {
            start: step.pause.map(|pause| free.unwrap() + pause),
            home: step.home,
            readouts: &step.readouts,
            ..Operation::new(library.gadget(step.name).unwrap(), &step.qubits)
        };
        machine.submit(&operation).unwrap()
    });
    let pending: Vec<_> = pending.collect();
    let outcomes = pending.into_iter().map(|pending| pending.wait().unwrap()).collect();
    (library, outcomes)
}

fn step(name: &'static str, qubits: &[u32], home: usize) -> Step {
    Step {
        name,
        qubits: qubits.iter().copied().map(Qubit).collect(),
        home,
        readouts: vec![],
        pause: Some(0),
    }
}

/// When a gadget begins and how long it takes.
fn timing(gadget: &bin::Gadget) -> (u64, u64) {
    let Some(Kind::StructValue(timing)) = &gadget.metadata.as_ref().unwrap().fields["timing"].kind else {
        panic!("no timing");
    };
    let time = |name: &str| match &timing.fields[name].kind {
        Some(Kind::StringValue(digits)) => digits.parse().unwrap(),
        other => panic!("{name} is {other:?}"),
    };
    (time("start_ns"), time("duration_ns"))
}

fn message<T>(result: Result<T>) -> String {
    result.err().expect("an error").to_string()
}

#[test]
fn a_recording_has_every_gadget_with_its_time_and_its_outcomes() {
    for seed in 0..20 {
        let mut rng = Rng::seed_from_u64(seed);
        let (library, mut all) = run(&random_program(&mut rng, 5, 60));
        all.shuffle(&mut rng);
        let mut recording = Recording::new(Arc::clone(&library));
        for outcomes in &all {
            recording.add_outcomes(outcomes);
        }
        let RecordedRun {
            program,
            samples,
            losses,
        } = recording.export(&jit_library(), CYCLE).unwrap();
        assert_eq!(program.gadget_types, jit_library().gadget_types);
        #[cfg(feature = "simulator")]
        assert!(crate::simulator::program_timing::validate(&program).unwrap().is_some());

        let all: Vec<Outcomes> = all.iter().flat_map(Outcomes::all).collect();
        assert!(all.len() > 60 && all.len() == program.program.len());
        let (mut bit, mut last) = (0, 0);
        let mut seen = HashSet::new();
        for instruction in &program.program {
            let gadget = instruction.gadget.as_ref().unwrap();
            let outcomes = all.iter().find(|outcomes| outcomes.placed.id == gadget.gid).unwrap();
            let placed = &outcomes.placed;
            assert!(placed.cycles.end >= last);
            last = placed.cycles.end;
            assert!(placed.inputs.iter().all(|(from, _)| seen.contains(from)));
            seen.insert(gadget.gid);
            let inputs: Vec<_> = gadget.connectors.iter().map(|from| (from.gid, from.port)).collect();
            assert_eq!((gadget.gtype, &inputs), (library.gadget_type(placed.gadget), &placed.inputs));
            let length = placed.cycles.end - placed.cycles.start;
            assert_eq!(timing(gadget), (1500 * placed.cycles.start, 1500 * length));
            for index in 0..library.get(placed.gadget).unwrap().measurements {
                let value = u64::from(samples[bit / 8] >> (bit % 8) & 1);
                assert_eq!(value, outcomes.words[index / 64] >> (index % 64) & 1);
                bit += 1;
            }
        }
        assert_eq!(samples.len(), bit.div_ceil(8));
        assert_eq!(losses, vec![0; samples.len()]);
    }
}

#[test]
fn a_gadget_without_duration_comes_after_the_one_before_it() {
    let program = [
        step("Prepare", &[0], 0),
        step("Prepare", &[1], 0),
        step("Pair", &[0, 1], 1),
        step("Frame", &[0], 0),
        step("Frame", &[0], 0),
    ];
    let (library, all) = run(&program);
    let ids: Vec<u64> = all.iter().map(|outcomes| outcomes.placed.id).collect();
    // So the order of the ids would be wrong.
    assert!(ids[3] < ids[2] && all[2..].iter().all(|outcomes| outcomes.placed.cycles.end == 3));
    let mut recording = Recording::new(library);
    for outcomes in all.iter().rev() {
        recording.add_outcomes(outcomes);
    }
    let run = recording.export(&jit_library(), CYCLE).unwrap();
    let order: Vec<u64> = run
        .program
        .program
        .iter()
        .map(|instruction| instruction.gadget.as_ref().unwrap().gid)
        .collect();
    assert_eq!(order, ids);
}

#[test]
fn a_recording_has_the_losses_of_every_gadget() {
    let (library, all) = run(&[step("Prepare", &[0], 0), step("Measure", &[0], 0)]);
    let count = |outcomes: &Outcomes| library.get(outcomes.placed.gadget).unwrap().measurements;
    let (first, second) = (count(&all[0]), count(&all[1]));
    let mut recording = Recording::new(Arc::clone(&library));
    recording.add(&all[0].placed, &all[0].words, &[1 << (first - 1)]);
    recording.add(&all[1].placed, &all[1].words, &[0b101]);
    let losses = recording.export(&jit_library(), CYCLE).unwrap().losses;
    let lost: Vec<usize> = (0..8 * losses.len())
        .filter(|bit| losses[bit / 8] >> (bit % 8) & 1 == 1)
        .collect();
    assert_eq!(lost, [first - 1, first, first + 2]);
    assert_eq!(losses.len(), (first + second).div_ceil(8));
}

#[test]
fn a_recording_that_nobody_can_decode_is_refused() {
    let (library, all) = run(&[step("Prepare", &[0], 0), step("Measure", &[0], 0)]);
    let [prepare, measure] = &all[..] else {
        panic!("two operations")
    };
    let mut recording = Recording::new(Arc::clone(&library));
    recording.add_outcomes(measure);
    assert_eq!(
        message(recording.export(&jit_library(), CYCLE)),
        "operation 1 is missing, whose patch operation 6 has taken"
    );
    recording.add_outcomes(prepare);
    assert!(recording.export(&jit_library(), CYCLE).is_ok());
    // It ends after two cycles.
    let longest = Duration::from_nanos(i64::MAX.cast_unsigned() / 2);
    assert!(recording.export(&jit_library(), longest).is_ok());
    let error = message(recording.export(&jit_library(), longest + Duration::from_nanos(1)));
    assert_eq!(error, "the recording is too long");

    recording.add_outcomes(prepare);
    assert_eq!(
        message(recording.export(&jit_library(), CYCLE)),
        "operation 1 was recorded twice"
    );
}
