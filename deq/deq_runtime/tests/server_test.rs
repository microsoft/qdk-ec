#![cfg(all(feature = "cli", feature = "stim"))]

use deq_runtime::jit::{self, JitLibrary};
use deq_runtime::{bin, simulator::SimulatorTrace};
use prost::Message;
use std::fs;
use std::path::Path;
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

fn simulate(script: &str) -> (Output, Vec<u8>) {
    simulate_with_transport(script, false)
}

fn simulate_with_transport(script: &str, remote: bool) -> (Output, Vec<u8>) {
    simulate_with_controller(script, remote, "jit")
}

fn simulate_with_controller(script: &str, remote: bool, controller: &str) -> (Output, Vec<u8>) {
    let directory = tempfile::tempdir().unwrap();
    let circuit = directory.path().join("circuit.stim");
    let library = directory.path().join("library.deq.jit");
    let trace = directory.path().join("trace.pb");
    fs::write(&circuit, format!("#!rhai\n# {script}\nR 0\n")).unwrap();
    fs::write(&library, JitLibrary::default().encode_to_vec()).unwrap();
    let config = serde_json::json!({
        "filepath": circuit,
        "circuit_sampler": {"type": "stim"},
        "jit_library_filepath": library,
        "shots": 1,
        "errors": 0,
        "seed": 1,
        "strict_timing": true
    });
    let mut command = Command::new(env!("CARGO_BIN_EXE_deq-runtime-cli"));
    command.args([
        "server",
        "--addr",
        "127.0.0.1:0",
        "--controller",
        controller,
        "--coordinator",
        "window",
        "--simulator",
        "jit-static",
        "--simulator-config",
        &config.to_string(),
    ]);
    if remote {
        command.arg("--simulator-use-remote-client");
    }
    command.arg("--trace").arg(&trace);
    (wait_for_exit(&mut command, directory.path()), fs::read(trace).unwrap())
}

fn wait_for_exit(command: &mut Command, directory: &Path) -> Output {
    let stdout = directory.join("stdout");
    let stderr = directory.join("stderr");
    let mut child = command
        .stdout(Stdio::from(fs::File::create(&stdout).unwrap()))
        .stderr(Stdio::from(fs::File::create(&stderr).unwrap()))
        .spawn()
        .unwrap();
    let started = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        if started.elapsed() > Duration::from_secs(30) {
            child.kill().unwrap();
            child.wait().unwrap();
            panic!(
                "simulator did not terminate:\n{}\n{}",
                fs::read_to_string(&stdout).unwrap(),
                fs::read_to_string(&stderr).unwrap()
            );
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    Output {
        status,
        stdout: fs::read(stdout).unwrap(),
        stderr: fs::read(stderr).unwrap(),
    }
}

/// A static library whose program runs one single-measurement gadget, so every
/// decoded shot yields exactly one readout, for gid 1.
fn single_gadget_static_library(path: &Path) {
    use deq_runtime::misc::bit_matrix::zeros;
    let library = JitLibrary {
        gadget_types: vec![jit::JitGadgetType {
            base: Some(bin::GadgetType {
                gtype: 1,
                measurements: vec![bin::gadget_type::Measurement::default()],
                correction_propagation: Some(zeros(0, 1)),
                readout_propagation: Some(zeros(0, 1)),
                logical_correction: Some(zeros(0, 0)),
                physical_correction: Some(zeros(0, 1)),
                ..Default::default()
            }),
            ..Default::default()
        }],
        program: vec![jit::JitInstruction {
            gadget: Some(bin::Gadget {
                gtype: 1,
                gid: 1,
                ..Default::default()
            }),
            ..Default::default()
        }],
        ..Default::default()
    };
    let compiled = tokio::runtime::Runtime::new()
        .unwrap()
        .block_on(jit::static_jit_compile(library));
    fs::write(path, compiled.encode_to_vec()).unwrap();
}

fn simulate_static_library(simulator: &str, remote: bool) -> (Output, SimulatorTrace) {
    let directory = tempfile::tempdir().unwrap();
    let circuit = directory.path().join("circuit.stim");
    let library = directory.path().join("library.deq");
    let simulator_trace = directory.path().join("simulator_trace.pb");
    fs::write(
        &circuit,
        "#!rhai\n# fn is_logical_error(shot, readouts, measurements) { false }\nR 0\nM 0\n",
    )
    .unwrap();
    single_gadget_static_library(&library);
    let mut config = serde_json::json!({
        "filepath": circuit,
        "shots": 2,
        "errors": 0,
        "seed": 1,
        "simulator_trace_output": simulator_trace,
    });
    if simulator == "static" {
        config["circuit_sampler"] = serde_json::json!({"type": "stim"});
    }
    if simulator == "python" {
        let sampler = directory.path().join("sampler.py");
        fs::write(
            &sampler,
            "class Sampler:\n    def __init__(self, circuit_text, config):\n        pass\n\n    def sample(self):\n        return \"0\"\n",
        )
        .unwrap();
        config["sampler"] = serde_json::json!(sampler);
        config["name"] = serde_json::json!("Sampler");
    }
    let controller_config = serde_json::json!({ "filepath": library }).to_string();
    let mut command = Command::new(env!("CARGO_BIN_EXE_deq-runtime-cli"));
    command.args([
        "server",
        "--addr",
        "127.0.0.1:0",
        "--controller",
        "static",
        "--controller-config",
        &controller_config,
        "--coordinator",
        "naive",
        "--coordinator-config",
        "{\"disable_random_readouts\":true}",
        "--simulator",
        simulator,
        "--simulator-config",
        &config.to_string(),
    ]);
    if remote {
        command.arg("--simulator-use-remote-client");
    }
    let output = wait_for_exit(&mut command, directory.path());
    let trace = fs::read(&simulator_trace).map_or_else(
        |_| SimulatorTrace::default(),
        |bytes| SimulatorTrace::decode(bytes.as_slice()).unwrap(),
    );
    (output, trace)
}

#[test]
fn missing_controller_fails_the_process_for_both_transports() {
    for remote in [false, true] {
        let (output, trace) =
            simulate_with_controller("fn is_logical_error(shot, readouts, measurements) { false }", remote, "none");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success(), "remote={remote}: {stdout}\n{stderr}");
        assert!(!stdout.contains("=== Simulation Complete ==="), "{stdout}");
        if remote {
            assert!(stderr.contains("Failed to reset client"), "{stderr}");
            assert!(!trace.is_empty(), "reset failure must flush the completed shot's trace");
        } else {
            assert!(stderr.contains("Failed to initialize client"), "{stderr}");
        }
    }
}

#[test]
fn spawned_simulator_startup_panic_is_a_failed_process() {
    let (output, _) = simulate("fn is_logical_error( {");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stdout.contains("server running on"), "{stdout}");
    assert!(stderr.contains("Failed to compile Rhai script"), "{stderr}");
    assert!(!output.status.success(), "{stdout}\n{stderr}");
    assert!(stderr.contains("simulator task failed"), "{stderr}");
    assert!(!stdout.contains("=== Simulation Complete ==="), "{stdout}");
}

#[test]
fn spawned_simulator_runtime_panic_flushes_trace_before_failing() {
    let (output, trace) = simulate("fn is_logical_error(shot, readouts, measurements) { throw \"simulator-regression\"; }");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("Rhai is_logical_error() failed"), "{stderr}");
    assert!(!output.status.success(), "{stdout}\n{stderr}");
    assert!(stderr.contains("simulator task failed"), "{stderr}");
    assert!(!stdout.contains("=== Simulation Complete ==="), "{stdout}");
    assert!(!trace.is_empty(), "the failed shot's trace must be flushed");
}

#[test]
fn successful_simulation_exits_successfully() {
    for remote in [false, true] {
        let (output, _) = simulate_with_transport("fn is_logical_error(shot, readouts, measurements) { false }", remote);
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        assert!(stdout.contains("=== Simulation Complete ==="), "{stdout}");
        assert!(stdout.contains("Shots: 1/1"), "{stdout}");
        assert!(stdout.contains("Logical errors: 0"), "{stdout}");
        assert!(stdout.contains("Failed shots: 0"), "{stdout}");
    }
}

#[test]
fn valid_logical_errors_are_successful_simulation_results() {
    let (output, _) = simulate("fn is_logical_error(shot, readouts, measurements) { true }");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    assert!(stdout.contains("=== Simulation Complete ==="), "{stdout}");
    assert!(stdout.contains("Logical errors: 1"), "{stdout}");
    assert!(stdout.contains("Failed shots: 0"), "{stdout}");
}

#[test]
fn static_controller_simulators_decode_every_shot_over_both_transports() {
    let mut simulators = vec!["static", "preselect"];
    if cfg!(feature = "python") {
        simulators.push("python");
    }
    for simulator in simulators {
        for remote in [false, true] {
            let (output, trace) = simulate_static_library(simulator, remote);
            let stdout = String::from_utf8_lossy(&output.stdout);
            let context = format!(
                "{simulator} remote={remote}:\n{stdout}\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(output.status.success(), "{context}");
            assert!(stdout.contains("Shots: 2/2"), "{context}");
            assert!(stdout.contains("Failed shots: 0"), "{context}");
            let gids: Vec<Vec<u64>> = trace
                .shots
                .iter()
                .map(|shot| shot.gadget_readouts.iter().map(|readout| readout.gid).collect())
                .collect();
            assert_eq!(gids, [[1], [1]], "{context}");
        }
    }
}
