//! Compile a C caller and a layout probe against the generated header.

#![cfg(any(target_os = "linux", target_os = "macos", target_env = "msvc"))]

use std::path::{Path, PathBuf};
use std::process::Command;

fn profile_directory(executable: &Path) -> &Path {
    // Cargo 1.100 puts tests under build/<crate>/<hash>/out instead of deps.
    executable
        .ancestors()
        .find(|path| path.file_name().is_some_and(|name| name == "deps" || name == "build"))
        .and_then(Path::parent)
        .expect("test executable must be beneath a Cargo profile's deps or build directory")
}

#[test]
fn finds_the_profile_in_both_cargo_test_layouts() {
    for target in [
        PathBuf::from("target"),
        PathBuf::from("custom-target").join("aarch64-unknown-linux-gnu"),
    ] {
        for profile in ["debug", "release", "ci-test"] {
            let directory = target.join(profile);
            for relative in ["deps/c_smoke_test-123", "build/qodec-c/123/out/c_smoke_test-123"] {
                assert_eq!(profile_directory(&directory.join(relative)), directory);
            }
        }
    }
}

#[cfg(not(target_env = "msvc"))]
fn c_compiler(output: &Path) -> Command {
    let mut cc = Command::new(std::env::var_os("CC").unwrap_or_else(|| "cc".into()));
    cc.args(["-std=c11", "-Wall", "-Wextra", "-Werror", "-pedantic", "-o"])
        .arg(output)
        .arg("-I");
    cc
}

#[cfg(target_env = "msvc")]
fn c_compiler(output: &Path) -> Command {
    let mut cl = find_msvc_tools::find(std::env::consts::ARCH, "cl.exe").expect("find the native MSVC compiler");
    cl.args(["/nologo", "/std:c11", "/W3", "/WX"])
        .arg(format!("/Fe{}", output.display()))
        .arg("/I");
    cl
}

fn compile_c(source: &str, directory: &Path, link: impl FnOnce(&mut Command)) -> PathBuf {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let source = manifest.join(source);
    let binary = directory
        .join(source.file_stem().unwrap())
        .with_extension(std::env::consts::EXE_EXTENSION);
    let mut cc = c_compiler(&binary);
    cc.current_dir(directory).arg(manifest.join("include")).arg(&source);
    link(&mut cc);
    let output = cc.output().expect("run the C compiler");
    assert!(
        output.status.success(),
        "{cc:?} failed:\n{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    binary
}

#[test]
fn a_c_program_can_drive_the_abi() {
    let directory = tempfile::tempdir().unwrap();
    let executable = std::env::current_exe().expect("locate test executable");
    let profile = profile_directory(&executable);
    let binary = compile_c("examples/demo.c", directory.path(), |cc| {
        #[cfg(not(target_env = "msvc"))]
        cc.arg(profile.join("libqodec_c.a"));
        #[cfg(target_os = "linux")]
        cc.args(["-lpthread", "-ldl", "-lm"]);
        #[cfg(target_env = "msvc")]
        {
            std::fs::copy(profile.join("qodec_c.dll"), directory.path().join("qodec_c.dll"))
                .expect("copy the built DLL next to the demo");
            cc.arg(profile.join("qodec_c.dll.lib"));
        }
    });
    assert_demo_reads_protocol(&binary);
    assert_demo_preserves_argument_shapes(&binary);
    let mapped = successful_output(run_demo(&binary, "tests/fixtures/mapped.qodec.yaml"));
    assert!(
        mapped
            .lines()
            .any(|line| line.trim() == "pair [q7 seven] [x q0] select[{reject=0} {}]"),
        "{mapped}"
    );
    assert!(
        mapped.lines().any(|line| line.trim() == "pair [] [] select[]"),
        "{mapped}"
    );
    assert_demo_reports_unparsable_circuit(&binary);
    assert_demo_rejects_directory(&binary);
}

fn run_demo(binary: &Path, fixture: &str) -> std::process::Output {
    Command::new(binary)
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join(fixture))
        .output()
        .expect("run C demo")
}

fn successful_output(run: std::process::Output) -> String {
    let stdout = String::from_utf8(run.stdout).expect("UTF-8 demo output");
    assert!(
        run.status.success(),
        "demo exited with {:?}:\nstdout: {stdout}\nstderr: {}",
        run.status.code(),
        String::from_utf8_lossy(&run.stderr)
    );
    stdout
}

fn assert_demo_reads_protocol(binary: &Path) {
    let stdout = successful_output(run_demo(binary, "../../examples/repetition3/repetition3.qodec.yaml"));
    assert!(stdout.contains("layers: 2"), "got: {stdout}");
    assert!(stdout.contains("repetition3"), "got: {stdout}");
    assert!(stdout.contains("unknown mnemonic rejected:"), "got: {stdout}");
    // Traversing the tree must render real values, which only works if every
    // struct layout agrees between the header and the library.
    assert!(stdout.contains("circuit.readouts["), "got: {stdout}");
    assert!(stdout.contains("in[0].stabilizers["), "got: {stdout}");
    assert!(stdout.contains("code repetition3"), "got: {stdout}");
    assert!(stdout.contains("Z_0 Z_1"), "got: {stdout}");
    // The action tagged union, across three of its five shapes.
    assert!(stdout.contains("action[0]: stabilize Z_0"), "got: {stdout}");
    assert!(stdout.contains("action[0]: observe Z_0"), "got: {stdout}");
    assert!(stdout.contains("action[0]: rotate Z_0 by <theta>"), "got: {stdout}");
    assert!(
        stdout.contains("circuit did not parse: No source parser registered for '.stim'"),
        "got: {stdout}"
    );
    assert!(stdout.contains("circuit targets stim+rz (stim)"), "got: {stdout}");
    assert!(stdout.trim_end().ends_with("ok"), "got: {stdout}");
}

fn assert_demo_preserves_argument_shapes(binary: &Path) {
    let stdout = successful_output(run_demo(
        binary,
        "tests/fixtures/argument-shapes/argument-shapes.qodec.yaml",
    ));
    assert!(
        stdout.contains("probe q0 angle=0.5 count=-1 gated=rec[0] label=tag names=[alpha beta] targets=[q1 q2]"),
        "got: {stdout}"
    );
    assert!(stdout.contains("program: 6 calls"), "got: {stdout}");
    assert!(stdout.contains("select q0 select=-2 select{select=0}"), "got: {stdout}");
    assert!(
        stdout.lines().any(|line| line.trim() == "select q0 select=-3"),
        "got: {stdout}"
    );
    assert!(
        stdout.contains("boolean q0 disabled=false one=1 select=true zero=0 select{select=1}"),
        "got: {stdout}"
    );
    assert!(
        stdout
            .lines()
            .any(|line| line.trim() == "boolean q0 disabled=true one=1 select=false zero=0"),
        "got: {stdout}"
    );
}

fn assert_demo_reports_unparsable_circuit(binary: &Path) {
    let stdout = successful_output(run_demo(binary, "tests/fixtures/unparsable-body/unparsable.qodec.yaml"));
    assert!(
        stdout.contains("circuit did not parse: No source parser registered for '.openqasm'"),
        "got: {stdout}"
    );
}

fn assert_demo_rejects_directory(binary: &Path) {
    let directory = run_demo(binary, "../../examples/c4c6");
    let stderr = String::from_utf8_lossy(&directory.stderr);
    assert_eq!(directory.status.code(), Some(1), "got: {stderr}");
    assert!(stderr.contains("expected a manifest file path"), "got: {stderr}");
}

#[test]
fn argument_layout_matches_between_c_and_rust() {
    let directory = tempfile::tempdir().unwrap();
    let binary = compile_c("tests/argument_layout.c", directory.path(), |_| {});
    let run = Command::new(&binary).output().expect("run argument layout checks");
    assert!(run.status.success());
    let stdout = String::from_utf8_lossy(&run.stdout);
    assert_eq!(stdout.trim(), rust_argument_layout());
    eprintln!("ABI 2 argument layout: {}", stdout.trim());
}

fn rust_argument_layout() -> String {
    use qodec_c::{
        QodecArgument, QodecArgumentValue, QodecBlockLabel, QodecBlockLabels, QodecGadget, QodecInstruction,
        QodecSelect, QodecSelectChoice,
    };
    use std::mem::{align_of, offset_of, size_of};
    let argument = QodecArgumentValue::Boolean { value: true };
    let QodecArgumentValue::Boolean { value } = &argument else {
        unreachable!("constructed a Boolean");
    };
    let payload_offset = std::ptr::from_ref(value).addr() - std::ptr::from_ref(&argument).addr();
    let tag = unsafe { *std::ptr::from_ref(&argument).cast::<u8>() };
    assert_eq!(tag, 7);
    format!(
        "value size={} align={} payload={payload_offset}; argument size={} align={} value={}; Boolean tag={tag}; \
         label size={} align={} name={} index={}; group size={} align={} count={} items={}; \
         select size={} items={}; choice size={} per_stripe={} count={} total={}; \
         instruction size={} map={}; gadget size={}",
        size_of::<QodecArgumentValue>(),
        align_of::<QodecArgumentValue>(),
        size_of::<QodecArgument>(),
        align_of::<QodecArgument>(),
        offset_of!(QodecArgument, value),
        size_of::<QodecBlockLabel>(),
        align_of::<QodecBlockLabel>(),
        offset_of!(QodecBlockLabel, name),
        offset_of!(QodecBlockLabel, index),
        size_of::<QodecBlockLabels>(),
        align_of::<QodecBlockLabels>(),
        offset_of!(QodecBlockLabels, count),
        offset_of!(QodecBlockLabels, items),
        size_of::<QodecSelect>(),
        offset_of!(QodecSelect, items),
        size_of::<QodecSelectChoice>(),
        offset_of!(QodecSelectChoice, per_stripe),
        offset_of!(QodecSelectChoice, count),
        offset_of!(QodecSelectChoice, total),
        size_of::<QodecInstruction>(),
        offset_of!(QodecInstruction, map),
        size_of::<QodecGadget>(),
    )
}
