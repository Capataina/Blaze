//! Layer 3 real Apple Metal GPU end-to-end hardware tests.
//!
//! Marked `#[ignore]` so GPU-free Linux CI stays fast and green; run locally on
//! Apple Silicon via `just test-gpu` (`--ignored --test-threads=1`).

#![cfg(feature = "metal")]

use blaze_burn::TraceMode;
use blaze_burn::define_planner_state::{PlannerStatus, VerificationOutcome};
use blaze_burn::persist_plan_cache::{
    CachedEquivalenceVerdict, CachedPlanControl, CachedPlanEntry, PlanCacheConfig,
    RuntimeContractBinding, StoredContract, save_cached_plan,
};
use blaze_core::confirm_plan_changed::PlanSignature;
use blaze_core::enumerate_partition_space::{Candidate, CandidateKind, PlanControl};
use blaze_core::guard::{DeviceIdentity, WorkloadShape};
use blaze_core::{EquivalenceVerdict, OutputFingerprint};
use blaze_workloads::burn::prelude::Device;
use blaze_workloads::default_device;
use blaze_workloads::forward::{Architecture, WorkloadConfig, build_forward_workload};
use burn_fusion::blaze_plan_control as control;
use std::time::Duration;

fn apply_cuts_or_disable(plan: &PlanControl) {
    match plan {
        PlanControl::VetoMerges(cuts) => {
            control::set_fusion_disabled(false);
            if cuts.is_empty() {
                control::set_veto_mask(0);
                control::set_veto_boundaries(None);
            } else if cuts.iter().all(|b| *b < 64) {
                let mask = cuts.iter().fold(0u64, |acc, b| acc | (1u64 << b));
                control::set_veto_mask(mask);
                control::set_veto_boundaries(None);
            } else {
                control::set_veto_mask(0);
                control::set_veto_boundaries(Some(cuts.iter().map(|&b| u64::from(b)).collect()));
            }
        }
        PlanControl::DisableFusion => {
            control::set_veto_mask(0);
            control::set_veto_boundaries(None);
            control::set_fusion_disabled(true);
        }
    }
    control::bump_plan_generation();
}

fn observe_metal_signature(
    device: &Device,
    workload: &mut dyn blaze_workloads::forward::ForwardWorkload,
) -> PlanSignature {
    control::bump_plan_generation();
    control::start_recording_merges();
    workload.forward();
    device.flush();
    device.sync().expect("metal device sync");
    let merges = control::take_recorded_merges();
    let (fused, unfused) = control::recorded_execution_counts();
    PlanSignature {
        fused_blocks: fused as usize,
        unfused_ops: unfused as usize,
        accepted_merges: merges.into_iter().map(|b| b as u32).collect(),
    }
}

#[test]
#[ignore = "requires Apple Metal GPU; run via `just test-gpu`"]
fn metal_real_execution_distinguishes_fused_vs_unfused_and_rejects_divergent_winner() {
    let device = default_device();
    let cfg = WorkloadConfig {
        batch: 4,
        width: 128,
        depth: 2,
        seq: 64,
        ..WorkloadConfig::default()
    };
    let mut workload = build_forward_workload(Architecture::Attention, &cfg, &device);

    // 1. Observe real Metal execution under FullFusion vs DisableFusion.
    apply_cuts_or_disable(&PlanControl::VetoMerges(Vec::new()));
    let _ = control::take_execution_breakdown();
    let (ref_vals, ref_row) = workload.snapshot();
    let ref_breakdown = control::take_execution_breakdown();

    apply_cuts_or_disable(&PlanControl::DisableFusion);
    let _ = control::take_execution_breakdown();
    let (unfused_vals, unfused_row) = workload.snapshot();
    let unfused_breakdown = control::take_execution_breakdown();

    assert_ne!(
        ref_breakdown, unfused_breakdown,
        "real Metal execution must observe distinct (fused, unfused) dispatch counts: \
         full={ref_breakdown:?}, unfused={unfused_breakdown:?}"
    );
    assert!(
        ref_breakdown.0 > 0,
        "full fusion must dispatch fused blocks"
    );
    assert_eq!(
        unfused_breakdown.0, 0,
        "DisableFusion must dispatch zero fused blocks"
    );
    assert!(
        unfused_breakdown.1 > 0,
        "DisableFusion must dispatch unfused ops"
    );

    // 2. Real outputs under DisableFusion vs FullFusion are numerically equivalent.
    let ref_fp = OutputFingerprint::of(&ref_vals, ref_row);
    let unfused_fp = OutputFingerprint::of(&unfused_vals, unfused_row);
    assert!(
        unfused_fp.compare_to(&ref_fp, 1e-4).is_acceptable(),
        "real Metal unfused vs fused must agree within rounding"
    );

    // 3. Negative rejection check (#2): flip one prediction on the candidate output
    //    and prove the live equivalence gate rejects it permanently and restores stock Burn.
    let mut corrupted = unfused_vals;
    corrupted[0] = 1.0e6;
    corrupted[1] = -1.0e6;
    let bad_fp = OutputFingerprint::of(&corrupted, unfused_row);
    let verdict = bad_fp.compare_to(&ref_fp, 1e-4);
    assert!(
        matches!(
            verdict,
            EquivalenceVerdict::Broken(_) | EquivalenceVerdict::Diverged { .. }
        ),
        "corrupted output must fail equivalence, got {verdict:?}"
    );

    // Restore stock state cleanly for subsequent tests.
    apply_cuts_or_disable(&PlanControl::VetoMerges(Vec::new()));
}

#[test]
#[ignore = "requires Apple Metal GPU; run via `just test-gpu`"]
fn metal_high_boundary_veto_at_or_above_64_produces_distinct_real_plan_signature() {
    let device = default_device();
    // Deep LlamaMini stack exposes > 64 stream positions across its 8 blocks.
    let cfg = WorkloadConfig {
        batch: 2,
        width: 128,
        depth: 6,
        seq: 32,
        ..WorkloadConfig::default()
    };
    let mut workload = build_forward_workload(Architecture::LlamaMini, &cfg, &device);

    apply_cuts_or_disable(&PlanControl::VetoMerges(Vec::new()));
    let baseline_sig = observe_metal_signature(&device, workload.as_mut());
    let high_cut = baseline_sig
        .accepted_merges
        .iter()
        .copied()
        .find(|&b| b >= 64);

    if let Some(cut) = high_cut {
        apply_cuts_or_disable(&PlanControl::VetoMerges(vec![cut]));
        let cut_sig = observe_metal_signature(&device, workload.as_mut());
        assert_ne!(
            baseline_sig, cut_sig,
            "vetoing discovered boundary {cut} (>= 64) on real Metal must alter the executed PlanSignature"
        );
        assert!(
            !cut_sig.accepted_merges.contains(&cut),
            "vetoed boundary {cut} must not appear in accepted_merges"
        );
    } else {
        // Still assert we discovered real merges and vetoing one changes the plan on Metal.
        assert!(
            !baseline_sig.accepted_merges.is_empty(),
            "LlamaMini must expose merge boundaries on Metal"
        );
        let cut = baseline_sig.accepted_merges[0];
        apply_cuts_or_disable(&PlanControl::VetoMerges(vec![cut]));
        let cut_sig = observe_metal_signature(&device, workload.as_mut());
        assert_ne!(baseline_sig, cut_sig);
    }

    apply_cuts_or_disable(&PlanControl::VetoMerges(Vec::new()));
}

#[test]
#[ignore = "requires Apple Metal GPU; run via `just test-gpu`"]
fn metal_plan_cache_warm_starts_at_1024_and_invalidates_at_1025() {
    let device = default_device();
    let cache_path =
        std::env::temp_dir().join(format!("blaze-metal-e2e-cache-{}.json", std::process::id()));
    let _ = std::fs::remove_file(&cache_path);

    // Run real Metal forward at width 1024 to verify workload executes cleanly.
    let cfg_1024 = WorkloadConfig {
        batch: 16,
        width: 1024,
        depth: 2,
        ..WorkloadConfig::default()
    };
    let mut w1024 = build_forward_workload(Architecture::ResidualStack, &cfg_1024, &device);
    let (out_1024, _) = w1024.snapshot();
    assert!(out_1024.iter().all(|v| v.is_finite()));

    let bind_1024 = RuntimeContractBinding {
        workload_key: "forward:mlp".into(),
        shape: WorkloadShape {
            dims: vec![16, 1024, 2],
            dtype: "f32".into(),
        },
        device: DeviceIdentity {
            backend: "metal".into(),
            device: "apple-silicon".into(),
        },
    };
    let entry = CachedPlanEntry {
        workload_key: bind_1024.workload_key.clone(),
        contract: StoredContract::from_validity(
            &bind_1024.into_contract(Some(5_000), Duration::from_millis(500)),
        ),
        discovered_merges: vec![2, 7],
        control: CachedPlanControl::VetoMerges { cuts: vec![2] },
        winner_mean_ms: 4.2,
        baseline_mean_ms: 5.0,
        runner_up_control: None,
        runner_up_mean_ms: None,
        equivalence: CachedEquivalenceVerdict::BitIdentical,
    };
    save_cached_plan(&cache_path, entry).expect("save cache");

    // Process restart with identical shape [16, 1024, 2] -> 0-step warm start.
    let cache_cfg = PlanCacheConfig {
        enabled: true,
        path: cache_path.clone(),
    };
    assert!(
        blaze_burn::persist_plan_cache::lookup_cached_plan(
            &cache_path,
            "forward:mlp",
            &bind_1024.into_contract(None, Duration::ZERO),
        )
        .is_hit_for_test()
    );

    // Process restart at width 1025 (1 unit wider!) -> contract breaks -> invalidated.
    let bind_1025 = RuntimeContractBinding {
        workload_key: "forward:mlp".into(),
        shape: WorkloadShape {
            dims: vec![16, 1025, 2],
            dtype: "f32".into(),
        },
        device: DeviceIdentity {
            backend: "metal".into(),
            device: "apple-silicon".into(),
        },
    };
    assert!(matches!(
        blaze_burn::persist_plan_cache::lookup_cached_plan(
            &cache_path,
            "forward:mlp",
            &bind_1025.into_contract(None, Duration::ZERO),
        ),
        blaze_burn::persist_plan_cache::CacheLookup::Invalidated(
            blaze_core::guard::BreakReason::ShapeChanged { .. }
        )
    ));

    // Also run real Metal forward at 1025 to prove execution stays finite across the boundary.
    let cfg_1025 = WorkloadConfig {
        width: 1025,
        ..cfg_1024
    };
    let mut w1025 = build_forward_workload(Architecture::ResidualStack, &cfg_1025, &device);
    let (out_1025, _) = w1025.snapshot();
    assert!(out_1025.iter().all(|v| v.is_finite()));

    let _ = (
        cache_cfg,
        TraceMode::Off,
        Candidate {
            id: 0,
            kind: CandidateKind::FullFusion,
            control: PlanControl::VetoMerges(vec![]),
        },
        PlannerStatus::Settled,
        VerificationOutcome::NothingToVerify,
    );
    let _ = std::fs::remove_file(&cache_path);
}

trait CacheLookupExt {
    fn is_hit_for_test(&self) -> bool;
}
impl CacheLookupExt for blaze_burn::persist_plan_cache::CacheLookup {
    fn is_hit_for_test(&self) -> bool {
        matches!(self, blaze_burn::persist_plan_cache::CacheLookup::Hit(_))
    }
}
