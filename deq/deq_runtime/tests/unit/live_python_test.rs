use super::super::fixture::{decodable_library, jit_library};
use super::*;
use crate::coordinator::Readouts;
use crate::misc::bit_vector::get_bit;
use prost::Message as _;
use std::ffi::CString;

const PRELUDE: &str = r#"
import asyncio, threading, time
from deq_runtime import LiveDecoder, LiveMachine, Runtime

def refused(error, message, call, *args, **kwargs):
    try:
        call(*args, **kwargs)
    except error as raised:
        assert message in str(raised), raised
    else:
        raise AssertionError("not refused: " + message)
"#;

/// Run a program in Python, in which `PATH` is a file with `library`, and return its variable `result`.
fn run<T>(library: &JitLibrary, program: &str) -> T
where
    T: for<'a, 'py> FromPyObject<'a, 'py, Error: Into<PyErr>>,
{
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("library.deq.jit");
    std::fs::write(&path, library.encode_to_vec()).unwrap();
    Python::attach(|py| {
        let module = PyModule::new(py, "deq_runtime").unwrap();
        crate::deq_runtime(&module).unwrap();
        let modules = py.import("sys").unwrap().getattr("modules").unwrap();
        modules.set_item("deq_runtime", module).unwrap();
        let globals = PyDict::new(py);
        globals.set_item("PATH", path).unwrap();
        let code = CString::new(format!("{PRELUDE}\n{program}")).unwrap();
        if let Err(error) = py.run(&code, Some(&globals), None) {
            error.print(py);
            panic!("the Python program has failed");
        }
        let result = globals.get_item("result").unwrap().expect("a result");
        result.extract().map_err(Into::into).unwrap()
    })
}

#[test]
fn a_gadget_takes_its_place_in_the_call_and_returns_its_outcomes() {
    let fired: usize = run(
        &jit_library(),
        r#"
async def main():
    machine = LiveMachine(PATH, 3, seed=1, cycles={"Merge": [0, 6, 0, 13], "Seed": [4, 0]}, kept={"Merge": [0, 2], "Pair": [1, 0]})
    first = [machine.apply("Prepare", [qubit]) for qubit in range(3)]
    merge = machine.apply("Merge", [2, 1, 0], start=5, readouts=[True])
    assert [machine.free(qubit) for qubit in range(3)] == [9, 9, 9]
    merge, first = await merge, [await outcomes for outcomes in first]
    assert (merge.gadget, merge.qubits, merge.cycles) == ("Merge", [2, 1, 0], (5, 9))
    assert merge.inputs == [(first[qubit].id, 0) for qubit in [2, 1, 0]] and first[2].id == 3
    assert (len(merge.measurements), merge.loss_mask, len(first[0].measurements)) == (3, bytes(3), 1)
    assert (merge.late_seconds, merge.inserted) == (0.0, [])
    assert merge.measurements[2] >> 2 & 1 == 1
    assert repr(merge) == "LiveOutcomes(Merge on [2, 1, 0], cycles 5 to 9)"
    refused(ValueError, "depend on the gadgets before it", merge.fired_checks)
    # Its second patch was measured.
    refused(ValueError, "qubit 1 has no patch for Idle", machine.apply, "Idle", [1])
    refused(ValueError, "no gadget named Nothing", machine.apply, "Nothing", [1])
    refused(ValueError, "the machine has no qubit 3", machine.free, 3)
    idle = await machine.apply("Idle", [0])
    assert idle.inputs == [(merge.id, 1)]
    await machine.apply("Pair", [0, 2])
    # Its first output port stays on its second qubit.
    assert (await machine.apply("Idle", [2])).inputs[0][1] == 0
    seeds = [await machine.apply("Seed", [1]) for _ in range(50)]
    for seed in seeds:
        [bits] = seed.measurements
        assert seed.fired_checks() == [check for check in range(2) if (bits >> check ^ bits >> check + 2) & 1]
    statistics = await machine.stop()
    assert statistics == {"operations": 57, "inserted": 0, "late": 0, "latest_seconds": 0.0, "gap": 13}, statistics
    refused(RuntimeError, "the machine has stopped", machine.apply, "Prepare", [0])
    return sum(bool(seed.fired_checks()) for seed in seeds)

result = asyncio.run(main())
"#,
    );
    assert!((1..50).contains(&fired));
}

#[test]
fn outcomes_depend_on_the_seed_and_not_on_the_partitions() {
    let results: Vec<Vec<Vec<u8>>> = run(
        &jit_library(),
        r#"
async def main(**options):
    machine = LiveMachine(PATH, 2, **options)
    gadgets = [machine.apply("Prepare", [1])] + [machine.apply("Idle", [1]) for _ in range(40)]
    return [(await outcomes).measurements for outcomes in gadgets]

result = [asyncio.run(main(**options)) for options in [{"seed": 5}, {"seed": 5, "partitions": [[1], [0]]}, {"seed": 6}]]
"#,
    );
    assert!(results[0] == results[1] && results[0] != results[2]);
}

#[test]
fn a_machine_keeps_the_pace_and_says_what_was_late() {
    run::<bool>(
        &jit_library(),
        r#"
async def main():
    machine = LiveMachine(PATH, 1, cycle_seconds=0.005, idle=["Idle"], capacity=60)
    _, free = (await machine.apply("Prepare", [0])).cycles
    await machine.wait(free + 10)
    assert machine.now() >= free + 10
    measure = await machine.apply("Measure", [0])
    first, last = measure.cycles
    assert machine.now() >= last > first >= free + 10
    idles = [(idle.gadget, idle.cycles) for idle in measure.inserted]
    assert idles == [("Idle", (cycle, cycle + 1)) for cycle in range(free, first)]
    prepare = machine.apply("Prepare", [0], start=last + 20)
    await machine.room([0], 2)
    assert machine.now() >= last + 19
    await prepare
    for _ in range(60):
        machine.apply("Prepare", [0], start=machine.free(0) + 1000)
    refused(RuntimeError, "too many operations", machine.apply, "Prepare", [0])

    machine = LiveMachine(PATH, 1, cycle_seconds=0.001)
    await machine.wait(20)
    outcomes = await machine.apply("Prepare", [0], start=0)
    assert 0.018 < outcomes.late_seconds < 10
    statistics = await machine.stop()
    assert statistics["late"] == 1 and statistics["latest_seconds"] == outcomes.late_seconds
    return True

result = asyncio.run(main())
"#,
    );
}

#[test]
fn an_exception_of_the_tester_refuses_the_gadget() {
    run::<bool>(
        &decodable_library(0.0),
        r#"
answers = iter([None, KeyError("unknown"), [True, False], ["no"], [False]])
heard = []

def tester(gadget, qubits):
    heard.append((gadget, qubits))
    answer = next(answers)
    if isinstance(answer, Exception):
        raise answer
    return answer

async def main():
    machine = LiveMachine(PATH, 2, tester=tester)
    machine.apply("Prepare", [1])
    refused(KeyError, "unknown", machine.apply, "Measure", [1])
    refused(ValueError, "states 2 values", machine.apply, "Measure", [1])
    refused(TypeError, "bool", machine.apply, "Measure", [1])
    assert machine.free(1) == 1
    measure = await machine.apply("Measure", [1])
    assert measure.measurements[0] >> 2 & 1 == 0
    assert heard == [("Prepare", [1])] + [("Measure", [1])] * 4
    return True

result = asyncio.run(main())
"#,
    );
}

#[test]
fn a_decoder_returns_the_readouts_that_the_tester_states() {
    let answers: Vec<(Vec<u8>, bool)> = run(
        &decodable_library(0.0),
        r#"
stated = []

def tester(gadget, qubits):
    if gadget == "Measure":
        stated.append(len(stated) % 3 == 0)
        return stated[-1:]

async def main():
    runtime = Runtime(decoder="naive", coordinator="window", controller="jit")
    with open(PATH, "rb") as file:
        await runtime.jit_controller.load_library(file.read())
    machine = LiveMachine(PATH, 1, tester=tester)
    decoder = LiveDecoder(runtime.jit_controller, machine)
    answers = []
    for _ in range(6):
        pending = [machine.apply(gadget, [0]) for gadget in ["Prepare", "Idle", "Measure"]]
        # In any order.
        submitted = [decoder.submit(await outcomes) for outcomes in reversed(pending)]
        answers.append((await submitted[0], stated[-1]))
    await runtime.shutdown()
    return answers

result = asyncio.run(main())
"#,
    );
    assert_eq!(answers.len(), 6);
    for (answer, stated) in answers {
        let readouts = Readouts::decode(&answer[..]).unwrap().readouts.unwrap();
        assert_eq!((readouts.size, get_bit(&readouts, 0)), (1, stated));
    }
}

#[test]
fn programs_in_several_threads_share_a_machine_and_its_tester() {
    let free: Vec<u64> = run(
        &jit_library(),
        r#"
def tester(gadget, qubits):
    # Lets another thread run, which then asks for the tester, too.
    time.sleep(0.0001)
    return [True] if gadget == "Measure" else None

machine = LiveMachine(PATH, 4, tester=tester)

async def program(qubit):
    for _ in range(50):
        machine.apply("Prepare", [qubit])
        await machine.apply("Measure", [qubit])

threads = [threading.Thread(target=lambda qubit=qubit: asyncio.run(program(qubit))) for qubit in range(4)]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
result = [machine.free(qubit) for qubit in range(4)]
"#,
    );
    assert_eq!(free, [100; 4]);
}

/// If a thread waits for the machine without giving the interpreter to others, no timeout in Python can end this. So another
/// process would hang; here, the watchdog of Python ends it.
const WATCHDOG: &str = "
import faulthandler
faulthandler.dump_traceback_later(60, exit=True)
";

#[test]
fn a_thread_can_ask_for_free_cycles_while_the_tester_is_called() {
    let free: u64 = run(
        &jit_library(),
        &format!(
            "{WATCHDOG}{}",
            r#"
def tester(gadget, qubits):
    time.sleep(0.0001)
    return [True] if gadget == "Measure" else None

machine = LiveMachine(PATH, 1, tester=tester)
is_done = False

def watch():
    while not is_done:
        machine.free(0)

async def program():
    for _ in range(50):
        machine.apply("Prepare", [0])
        await machine.apply("Measure", [0])

thread = threading.Thread(target=watch)
thread.start()
asyncio.run(program())
is_done = True
thread.join()
faulthandler.cancel_dump_traceback_later()
result = machine.free(0)
"#
        ),
    );
    assert_eq!(free, 100);
}

#[test]
fn a_tester_that_asks_its_machine_gets_an_error() {
    run::<bool>(
        &jit_library(),
        &format!(
            "{WATCHDOG}{}",
            r#"
def tester(gadget, qubits):
    if gadget == "Measure":
        machine.free(0)

async def main():
    global machine
    machine = LiveMachine(PATH, 1, tester=tester)
    await machine.apply("Prepare", [0])
    refused(ValueError, "a tester cannot ask its own machine for anything", machine.apply, "Measure", [0])
    assert machine.free(0) == 1
    return True

result = asyncio.run(main())
faulthandler.cancel_dump_traceback_later()
"#
        ),
    );
}

#[test]
fn a_wait_that_was_cancelled_does_not_keep_the_machine() {
    run::<bool>(
        &jit_library(),
        r#"
async def main():
    machine = LiveMachine(PATH, 1, cycle_seconds=0.001)
    try:
        await asyncio.wait_for(machine.wait(1_000_000_000), 0.02)
    except asyncio.TimeoutError:
        pass
    waiting = asyncio.ensure_future(machine.wait(1_000_000_000))
    await asyncio.sleep(0.02)
    await asyncio.wait_for(machine.stop(), 20)
    try:
        await waiting
    except RuntimeError as error:
        return "it was told to" in str(error)

result = asyncio.run(main())
assert result
"#,
    );
}

#[test]
fn errors_say_what_is_wrong_and_change_nothing() {
    run::<bool>(
        &jit_library(),
        r#"
for options, message in [
    ({"cycle_seconds": 0.0}, "cycle_seconds must be at least a nanosecond"),
    ({"cycle_seconds": float("nan")}, "cycle_seconds must be at least a nanosecond"),
    ({"cycles": {"Idle": [1]}}, "Idle: the outcomes of its cycles"),
    ({"kept": {"Idle": [1]}}, "Idle: the output ports need different qubits"),
    ({"idle": ["Nothing"]}, "no gadget named Nothing"),
    ({"partitions": [[0]]}, "the partitions must have every qubit once"),
    ({"partitions": [[0], [0]]}, "each of them once"),
]:
    refused(ValueError, message, LiveMachine, PATH, 2, **options)
machine = LiveMachine(PATH, 1)
refused(RuntimeError, "no running event loop", machine.apply, "Prepare", [0])
result = machine.free(0) == 0
assert result
"#,
    );
}
