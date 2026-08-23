//! Connecting blaze-core to a real Burn workload.
//!
//! blaze-core knows nothing about Burn — it asks for a plan to be applied, a
//! workload to run, a device to be synchronised, and evidence of what actually
//! executed. This module is the entire translation layer between those requests
//! and the framework, and it is deliberately the only place in the bench that
//! touches `blaze_plan_control`.

use blaze_core::enumerate_partition_space::{Candidate, PlanControl};
use blaze_core::{OutputFingerprint, PlanSignature, WorkloadRunner};
use burn::prelude::*;

/// One architecture, in the form the runner needs it.
///
/// Two methods rather than one because they have different costs. `forward`
/// runs the graph and leaves the result on the device; `snapshot` additionally
/// reads it back to the host, which is expensive and would dominate a timing
/// loop if it happened on every iteration. Separating them keeps the readback
/// out of the measured path — it is only paid once per candidate during
/// verification.
pub trait BenchWorkload {
    /// Execute one forward pass. Must not read anything back to the host.
    fn forward(&mut self);

    /// Execute one forward pass and return the output, flattened, with the
    /// length of one logical row so a per-row argmax means something.
    fn snapshot(&mut self) -> (Vec<f32>, usize);

    fn describe(&self) -> String;
}

/// Forward passes per timed iteration.
///
/// One pass is too small a unit on the cheaper workloads: the fixed
/// per-iteration overhead — the flush, the sync, the dispatch round trip — is a
/// visible fraction of it, which dilutes exactly the differences being
/// resolved. Measured: the elementwise chain timed at one pass per iteration
/// came back with a ±12.6% band, against ±0.2% when several passes were
/// batched. Five keeps the measured work clear of the floor while keeping each
/// sample short enough that a thermal excursion spoils one sample rather than a
/// whole round.
const PASSES_PER_ITERATION: usize = 5;

/// Drives a [`BenchWorkload`] on behalf of blaze-core.
pub struct BurnWorkloadRunner {
    device: Device,
    workload: Box<dyn BenchWorkload>,
}

impl BurnWorkloadRunner {
    pub fn new(device: Device, workload: Box<dyn BenchWorkload>) -> Self {
        Self { device, workload }
    }

    /// Run once with merge recording armed, and return what the engine accepted.
    ///
    /// The plan generation is bumped first. Without it Burn serves the plan it
    /// cached the first time it saw this graph and never re-explores, so no
    /// merges are recorded and every candidate looks identical — which is
    /// exactly the failure that made three earlier controls report tidy numbers
    /// about nothing.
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
                let mask = cuts
                    .iter()
                    .filter(|b| **b < 64)
                    .fold(0u64, |acc, b| acc | (1u64 << b));
                burn_fusion::blaze_plan_control::set_veto_mask(mask);
            }
            PlanControl::DisableFusion => {
                burn_fusion::blaze_plan_control::set_veto_mask(0);
                burn_fusion::blaze_plan_control::set_fusion_disabled(true);
            }
        }
        // Setting the control is only half of it. Burn caches the plan it chose
        // for a graph and will keep serving it, so the generation bump is what
        // actually makes the next execution reconsider.
        burn_fusion::blaze_plan_control::bump_plan_generation();
    }

    fn run_once(&mut self) {
        for _ in 0..PASSES_PER_ITERATION {
            self.workload.forward();
        }
    }

    fn sync(&mut self) {
        // Both calls are load-bearing and neither is sufficient. `flush` pushes
        // Burn's buffered fusion queue out for execution; `sync` waits for the
        // device to finish it. Without the first, work may still be sitting in
        // the fusion buffer when the clock stops; without the second, it may be
        // in flight on the GPU.
        self.device.flush();
        self.device
            .sync()
            .expect("device sync failed — this makes the measurement invalid, not slow");
    }

    fn observe_plan(&mut self) -> PlanSignature {
        let merges = self.record_merges();
        // Execution counts, not just merges. The merge set alone cannot tell
        // "refuse every merge" from "do not fuse at all" — both accept zero —
        // and conflating them made the planner discard the unfused endpoint as
        // a duplicate before timing it, losing a 19% win on the residual MLP.
        let (fused, unfused) = burn_fusion::blaze_plan_control::recorded_execution_counts();
        PlanSignature {
            fused_blocks: fused as usize,
            unfused_ops: unfused as usize,
            accepted_merges: merges.into_iter().map(|m| m as u32).collect(),
        }
    }

    fn fingerprint(&mut self) -> OutputFingerprint {
        let (values, row_len) = self.workload.snapshot();
        OutputFingerprint::of(&values, row_len)
    }

    fn discover_cut_points(&mut self) -> Vec<u32> {
        // Discovered from a baseline run, never guessed. An earlier version
        // guessed boundaries by position modulus on the assumption they were
        // spread across the graph's several hundred operations; the real ones
        // were {2, 7, 9, 11, 12}, all small, so the guess almost never landed
        // on a real decision and produced five "different" plans that were the
        // same plan.
        burn_fusion::blaze_plan_control::set_fusion_disabled(false);
        burn_fusion::blaze_plan_control::set_veto_mask(0);

        // Warm up first. The fusion engine explores for the first few
        // executions before it settles, so a single run can catch it
        // mid-exploration and report a boundary set that never recurs.
        for _ in 0..3 {
            burn_fusion::blaze_plan_control::bump_plan_generation();
            self.workload.forward();
            self.sync();
        }

        let mut merges = self.record_merges();
        merges.sort_unstable();
        merges.dedup();
        merges.into_iter().map(|m| m as u32).collect()
    }

    fn describe(&self) -> String {
        self.workload.describe()
    }
}
