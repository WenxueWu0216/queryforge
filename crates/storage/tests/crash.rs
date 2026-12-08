//! Short version of the crash harness (`src/bin/crashtest.rs`) for CI. The long version
//! runs locally: `cargo run --release -p queryforge-storage --bin crashtest -- --iterations 10000`.

#[test]
fn crash_and_recover_many_times() {
    let iterations = std::env::var("QF_CRASH_ITERATIONS").unwrap_or_else(|_| "150".into());
    let dir = tempfile::tempdir().unwrap();
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_crashtest"))
        .args([
            "--iterations",
            &iterations,
            "--seed",
            "7",
            "--corrupt",
            "20",
            "--dir",
        ])
        .arg(dir.path().join("run"))
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    println!("{stdout}");
    assert!(
        out.status.success(),
        "crash test failed:\n{stdout}\n{stderr}"
    );
    assert!(stdout.contains("all present"), "{stdout}");
}
