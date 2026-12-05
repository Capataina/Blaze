//! Embeds a deterministic content fingerprint of the Burn patch and planner
//! sources so any code or patch change automatically invalidates persisted
//! `.blaze/plans.json` contracts without requiring manual version bumps.

use std::fs;
use std::path::Path;

fn fnv1a_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
    }
    hash
}

fn main() {
    let tracked = [
        "Cargo.toml",
        "src/define_planner_state.rs",
        "src/schedule_live_selection.rs",
        "src/verify_settled_plan.rs",
        "src/persist_plan_cache.rs",
        "../../patches/burn.patch",
    ];

    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for rel in tracked {
        println!("cargo:rerun-if-changed={rel}");
        let path = Path::new(rel);
        if let Ok(bytes) = fs::read(path) {
            hash = fnv1a_update(hash, rel.as_bytes());
            hash = fnv1a_update(hash, &bytes);
        }
    }

    println!("cargo:rustc-env=BLAZE_PLANNER_FINGERPRINT={hash:016x}");
}
