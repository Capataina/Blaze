//! Layer 2 CLI integration tests against the real compiled `blaze-bench` binary.

use std::process::Command;

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_blaze-bench"))
}

#[test]
fn help_and_train_help_exit_cleanly_and_expose_new_architectures() {
    let root = bin()
        .arg("--help")
        .output()
        .expect("run blaze-bench --help");
    assert!(
        root.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&root.stderr)
    );
    let stdout = String::from_utf8_lossy(&root.stdout);
    assert!(stdout.contains("train"));
    assert!(stdout.contains("runtime"));

    let train = bin()
        .args(["train", "--help"])
        .output()
        .expect("run blaze-bench train --help");
    assert!(train.status.success());
    let train_out = String::from_utf8_lossy(&train.stdout);
    assert!(train_out.contains("--steps"));
    assert!(train_out.contains("--window-seconds"));
    assert!(train_out.contains("--veto-boundaries"));
}

#[test]
fn invalid_architecture_and_conflicting_flags_fail_with_clear_diagnostics() {
    let bad_arch = bin()
        .args(["train", "not_a_real_arch", "--smoke"])
        .output()
        .expect("run blaze-bench with bad arch");
    assert!(!bad_arch.status.success());
    let err = String::from_utf8_lossy(&bad_arch.stderr);
    assert!(
        err.contains("not_a_real_arch") || err.contains("unknown architecture"),
        "expected unknown architecture error, got: {err}"
    );

    let conflict_len = bin()
        .args(["train", "mlp", "--steps", "10", "--window-seconds", "5"])
        .output()
        .expect("run blaze-bench with conflicting length flags");
    assert!(!conflict_len.status.success());

    let conflict_veto = bin()
        .args([
            "train",
            "mlp",
            "--smoke",
            "--veto-mask",
            "0x1",
            "--veto-boundaries",
            "2,4",
        ])
        .output()
        .expect("run blaze-bench with conflicting veto flags");
    assert!(!conflict_veto.status.success());
}

#[test]
fn legacy_double_dash_train_flag_normalises_to_train_subcommand() {
    let legacy = bin()
        .args(["--train", "--help"])
        .output()
        .expect("run blaze-bench --train --help");
    assert!(
        legacy.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&legacy.stderr)
    );
    let stdout = String::from_utf8_lossy(&legacy.stdout);
    assert!(stdout.contains("--window-seconds"));
}
