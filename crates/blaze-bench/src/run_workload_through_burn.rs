//! Bridges `blaze-core::WorkloadRunner` to a Burn `ForwardWorkload`.

use blaze_core::enumerate_partition_space::{Candidate, PlanControl};
use blaze_core::{OutputFingerprint, PlanSignature, WorkloadRunner};
use blaze_workloads::burn::prelude::Device;
use blaze_workloads::forward::ForwardWorkload;

/// Forward passes per timed iteration (matches `blaze-baseline`).
pub const PASSES_PER_ITERATION: usize = 5;

/// Drives a [`ForwardWorkload`] on behalf of `blaze-core`.
pub struct BurnWorkloadRunner {
    device: Device,
    workload: Box<dyn ForwardWorkload>,
}

impl BurnWorkloadRunner {
    pub fn new(device: Device, workload: Box<dyn ForwardWorkload>) -> Self {
        Self { device, workload }
    }

    fn record_merges(&mut self) -> Vec<u64> {
        burn_fusion::blaze_plan_control::bump_plan_generation();
        burn_fusion::blaze_plan_control::start_recording_merges();
        self.workload.forward();
        self.sync();
        burn_fusion::blaze_plan_control::take_recorded_merges()
    }
}

impl WorkloadRunner for BurnWorkloadRunner {
    fn apply(&mut self, candidate: &Candidate) {
        match &candidate.control {
            PlanControl::VetoMerges(cuts) => {
                burn_fusion::blaze_plan_control::set_fusion_disabled(false);
                if cuts.is_empty() {
                    burn_fusion::blaze_plan_control::set_veto_mask(0);
                    burn_fusion::blaze_plan_control::set_veto_boundaries(None);
                } else if cuts.iter().all(|b| *b < 64) {
                    let mask = cuts.iter().fold(0u64, |acc, b| acc | (1u64 << b));
                    burn_fusion::blaze_plan_control::set_veto_mask(mask);
                    burn_fusion::blaze_plan_control::set_veto_boundaries(None);
                } else {
                    burn_fusion::blaze_plan_control::set_veto_mask(0);
                    let list = cuts.iter().map(|&b| u64::from(b)).collect();
                    burn_fusion::blaze_plan_control::set_veto_boundaries(Some(list));
                }
            }
            PlanControl::DisableFusion => {
                burn_fusion::blaze_plan_control::set_veto_mask(0);
                burn_fusion::blaze_plan_control::set_veto_boundaries(None);
                burn_fusion::blaze_plan_control::set_fusion_disabled(true);
            }
        }
        burn_fusion::blaze_plan_control::bump_plan_generation();
    }

    fn run_once(&mut self) {
        for _ in 0..PASSES_PER_ITERATION {
            self.workload.forward();
        }
    }

    fn sync(&mut self) {
        self.device.flush();
        self.device
            .sync()
            .expect("device sync failed — measurement is invalid");
    }

    fn observe_plan(&mut self) -> PlanSignature {
        let merges = self.record_merges();
        let (fused, unfused) = burn_fusion::blaze_plan_control::recorded_execution_counts();
        PlanSignature {
            fused_blocks: fused as usize,
            unfused_ops: unfused as usize,
            accepted_merges: merges.into_iter().map(|b| b as u32).collect(),
        }
    }

    fn discover_cut_points(&mut self) -> Vec<u32> {
        burn_fusion::blaze_plan_control::set_veto_mask(0);
        burn_fusion::blaze_plan_control::set_veto_boundaries(None);
        burn_fusion::blaze_plan_control::set_fusion_disabled(false);
        let mut merges = self.record_merges();
        merges.sort_unstable();
        merges.dedup();
        merges.into_iter().map(|b| b as u32).collect()
    }

    fn fingerprint(&mut self) -> OutputFingerprint {
        let (values, row_len) = self.workload.snapshot();
        OutputFingerprint::of(&values, row_len)
    }

    fn describe(&self) -> String {
        self.workload.describe()
    }
}
