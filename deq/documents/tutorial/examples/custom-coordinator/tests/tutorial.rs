use std::process::Command;

#[test]
fn example_starts_the_controller_and_reports_memory_stats() {
    let output = Command::new(env!("CARGO_BIN_EXE_custom-coordinator-example"))
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    assert!(
        String::from_utf8_lossy(&output.stdout).contains("Started JitController with custom coordinator: MemoryStats")
    );
}
