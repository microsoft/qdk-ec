//! How often does a toy operating system for one logical qubit return a wrong result?
//!
//! The operating system sees a machine and a decoder, and decides what to do next while the machine runs. It supports Clifford and
//! T gates, for which a second patch has to hold a magic state. The chapter "A program that decides as it runs" of the tutorial
//! explains it.
//!
//! ```sh
//! cd deq/documents/tutorial/examples/live-machine
//! deq transpile toy.deq --mako p=0.001 --out toy.deq.jit
//! cargo run --release --features live,mwpf --example toy_operating_system -- toy.deq.jit 1000
//! ```
//!
//! With another argument `NAME`, the last run is written to `NAME.deq.jit` and `NAME.b8`, for `deq simulate timing`.

use deq_runtime::controller::JitController;
use deq_runtime::coordinator::{CoordinatorClient, DynCoordinator, Readouts, WindowCoordinator};
use deq_runtime::decoder::DecoderType;
use deq_runtime::jit::JitLibrary;
use deq_runtime::jit::sampler::checks::{CheckPlans, CheckScratch};
use deq_runtime::jit::sampler::read_library_types;
use deq_runtime::live::{GadgetLibrary, LiveDecoder, Machine, MachineOptions, Outcomes, Placed, Qubit, Recording, Tester};
use deq_runtime::misc::bit_vector::get_bit;
use deq_runtime::misc::clock::Clock;
use prost::Message as _;
use rand::{RngExt as _, SeedableRng as _};
use rand_xoshiro::Xoshiro256PlusPlus;
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, FRAC_PI_4};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::spawn;
use tokio::task::JoinHandle;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

const CYCLE: Duration = Duration::from_micros(200);
/// The patch with the logical qubit, and the one for magic states.
const Q: Qubit = Qubit(0);
const M: Qubit = Qubit(1);

#[derive(Clone, Copy)]
enum Gate {
    Clifford(&'static str),
    T,
    Measure,
}

#[tokio::main]
async fn main() -> Result<()> {
    let mut arguments = std::env::args().skip(1);
    let usage = "usage: toy_operating_system LIBRARY.deq.jit [RUNS [NAME]]";
    let jit = read_library_types(arguments.next().ok_or(usage)?)?;
    let runs = arguments.next().map_or(Ok(1000), |runs| runs.parse())?;
    let name = arguments.next();

    // Four T gates are a Z, which the two H turn into an X, so the right result is 1.
    let (h, t) = (Gate::Clifford("H"), Gate::T);
    let program = [h, t, t, t, t, h, Gate::Measure];
    let mut wrong = 0;
    for seed in 1..=runs {
        let library = Arc::new(describe(&jit, seed)?);
        let clock = Clock::stopped(CYCLE);
        // The machine knows the tester, but the operating system does not.
        let tester = tester(&library, seed);
        let machine = Machine::start_tested(Arc::clone(&library), clock, &MachineOptions::new(2), tester)?;
        let decoder = Decoder {
            live: LiveDecoder::new(controller(&jit).await, Arc::clone(&library)),
            recording: Arc::new(Mutex::new(Recording::new(library))),
        };
        // Everything is ready.
        machine.clock().start(Instant::now());
        let results = toy_operating_system(&machine, &decoder, &jit, &program).await?;
        wrong += u32::from(results != [true]);
        if let Some(name) = name.as_ref().filter(|_| seed == runs) {
            let run = decoder.recording.lock().unwrap().export(&jit, CYCLE)?;
            std::fs::write(format!("{name}.deq.jit"), run.program.encode_to_vec())?;
            std::fs::write(format!("{name}.b8"), run.samples)?;
        }
    }
    println!("{wrong} of {runs} results are wrong");
    Ok(())
}

/// The system under test.
async fn toy_operating_system(
    machine: &Machine,
    decoder: &Decoder,
    jit: &JitLibrary,
    program: &[Gate],
) -> Result<Vec<bool>> {
    let checks = Arc::new(CheckPlans::new(jit)?);
    // Starts a gadget at once, and later submits its outcomes to the decoder. Returns a handle for the decoder's answer, but does
    // not wait for it.
    let run = |gadget: &str, qubits: &[Qubit]| {
        let (outcomes, decoder) = (machine.apply(gadget, qubits), decoder.clone());
        async move { Result::Ok(decoder.submit(outcomes?.await?)) }
    };
    drop(spawn(run("PrepareZ", &[Q])));
    let mut results = vec![];
    for gate in program {
        match gate {
            // No decision depends on a Clifford gate, so do not wait for it, except to stay close to the machine.
            Gate::Clifford(name) => {
                machine.room(&[Q], 8).await?;
                drop(spawn(run(name, &[Q])));
            }
            Gate::T => {
                // A factory for a magic state. It ends once the checks pass, and does not wait for the decoder.
                let (machine, decoder, checks) = (machine.clone(), decoder.clone(), Arc::clone(&checks));
                let factory = spawn(async move {
                    loop {
                        let outcomes = machine.apply("Cultivate", &[M])?.await?;
                        if passes(&checks, machine.library(), &outcomes)? {
                            decoder.submit(outcomes);
                            return Result::Ok(());
                        }
                    }
                });
                // Meanwhile, the logical qubit needs error correction.
                while !factory.is_finished() {
                    run("Idle", &[Q]).await?;
                }
                factory.await??;
                let parity = run("Merge", &[Q, M]).await?;
                // The decoder may need later cycles of the logical qubit before it answers.
                while !parity.is_finished() {
                    run("Idle", &[Q]).await?;
                }
                if is_odd(&parity.await??) {
                    drop(spawn(run("S", &[Q])));
                }
            }
            Gate::Measure => {
                let result = run("MeasureZ", &[Q]).await?;
                results.push(is_odd(&result.await??));
            }
        }
    }
    Ok(results)
}

/// The decoding system, which keeps everything that it gets.
#[derive(Clone)]
struct Decoder {
    live: LiveDecoder,
    recording: Arc<Mutex<Recording>>,
}

impl Decoder {
    fn submit(&self, outcomes: Outcomes) -> JoinHandle<std::result::Result<Readouts, tonic::Status>> {
        self.recording.lock().unwrap().add_outcomes(&outcomes);
        self.live.submit(outcomes)
    }
}

/// The first logical readout, after correction.
fn is_odd(readouts: &Readouts) -> bool {
    readouts.readouts.as_ref().is_some_and(|readouts| get_bit(readouts, 0))
}

/// Whether no check has fired in a gadget without inputs.
fn passes(checks: &CheckPlans, library: &GadgetLibrary, outcomes: &Outcomes) -> Result<bool> {
    let gtype = library.gadget_type(outcomes.placed.gadget);
    let (mut stabilizers, mut scratch) = (vec![], CheckScratch::default());
    let fired = checks.evaluate(gtype, &outcomes.words, &[], &mut stabilizers, &mut scratch)?;
    Ok(fired.is_empty())
}

/// How long the gadgets of toy.deq take. All others take one cycle.
fn describe(jit: &JitLibrary, seed: u64) -> Result<GadgetLibrary> {
    let mut library = GadgetLibrary::new(jit, seed)?;
    library.describe("Cultivate", &[12, 6], &[0])?;
    // The first patch stays, and the second one is measured.
    library.describe("Merge", &[13, 13, 20], &[0])?;
    library.idle_with("Idle")?;
    Ok(library)
}

/// The decoder's server: windows of three gadgets, each decoded by MWPF.
async fn controller(jit: &JitLibrary) -> Arc<JitController> {
    let decoder = DecoderType::BlackBoxMwpf.create(serde_json::json!({"cluster_node_limit": 10}));
    let coordinator = WindowCoordinator::new(serde_json::json!({"buffer_radius": 1}), decoder);
    let controller = JitController::new_from_library(jit.clone());
    let client = CoordinatorClient::Local(DynCoordinator::Window(coordinator.into_shared()));
    controller.start(client).await;
    controller
}

/// Follows the logical qubit without errors, and so knows its true readouts.
fn tester(library: &Arc<GadgetLibrary>, seed: u64) -> Tester {
    let library = Arc::clone(library);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut qubit = LogicalQubit([[1.0, 0.0], [0.0, 0.0]]);
    Box::new(move |placed: &Placed| {
        match library.name(placed.gadget) {
            "H" => qubit.hadamard(),
            "S" => qubit.turn(FRAC_PI_2),
            "Merge" => {
                // Both readouts are random. The first one says whether the gate was a T or its inverse.
                let (is_inverse, other) = (rng.random(), rng.random());
                qubit.turn(if is_inverse { -FRAC_PI_4 } else { FRAC_PI_4 });
                return vec![Some(is_inverse), Some(other)];
            }
            "MeasureZ" => return vec![Some(rng.random::<f64>() < qubit.probability())],
            _ => {}
        }
        vec![]
    })
}

/// The amplitudes of |0> and |1>, each with its real and imaginary part.
struct LogicalQubit([[f64; 2]; 2]);

impl LogicalQubit {
    fn hadamard(&mut self) {
        let [zero, one] = self.0;
        self.0 = [1.0, -1.0].map(|sign| [0, 1].map(|part| FRAC_1_SQRT_2 * (zero[part] + sign * one[part])));
    }

    /// Turn the phase of |1>.
    fn turn(&mut self, angle: f64) {
        let ([real, imaginary], (sin, cos)) = (self.0[1], angle.sin_cos());
        self.0[1] = [real * cos - imaginary * sin, real * sin + imaginary * cos];
    }

    /// Of measuring 1.
    fn probability(&self) -> f64 {
        self.0[1].iter().map(|part| part * part).sum()
    }
}
