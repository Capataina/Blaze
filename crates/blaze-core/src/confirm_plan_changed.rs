//! Positive proof that a candidate is genuinely a different plan.
//!
//! # Why this exists, and why it runs before timing rather than after
//!
//! Timing two identical things and reporting the difference is the defining
//! failure mode of this project. It has happened three times, and each time it
//! produced a plausible number rather than an error:
//!
//! ```text
//!   the stride veto      five "different" plans, fused-block counts
//!                        262 / 264 / 264 / 264 / 264 — reported four
//!                        intermediate wins at ~1.2%, all fictitious
//!
//!   max_blocks = 1       byte-identical partition to the default on the
//!                        small MLP — same score=410, same 3 ops
//!
//!   in-process mask flip four phases, mask alternating, plan never changed
//!                        because the cache was never invalidated
//! ```
//!
//! None of those announced themselves. Each produced tidy numbers with tight
//! bands, and two of them were nearly written up as findings. The only reliable
//! defence is refusing to time anything until execution has been *observed* to
//! differ, which is what this module enforces.
//!
//! # What counts as proof
//!
//! Not the candidate that was requested — that is the thing under suspicion.
//! The evidence must come from watching what actually ran: how many fused
//! blocks were produced, how many operations stayed unfused, and which merges
//! the engine accepted. Two candidates whose signatures match are the same
//! plan, whatever their masks say.

use crate::WorkloadRunner;
use crate::enumerate_partition_space::Candidate;

/// What actually executed, as observed rather than as requested.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PlanSignature {
    /// Fused kernels produced.
    pub fused_blocks: usize,
    /// Operations that ran unfused.
    pub unfused_ops: usize,
    /// The merges the engine accepted, by cut point. Sorted so two signatures
    /// are comparable regardless of discovery order.
    pub accepted_merges: Vec<u32>,
}

impl PlanSignature {
    pub fn describe(&self) -> String {
        format!(
            "{} fused, {} unfused, {} merges",
            self.fused_blocks,
            self.unfused_ops,
            self.accepted_merges.len()
        )
    }
}

/// A candidate that has been proven distinct, paired with what it produced.
#[derive(Debug, Clone)]
pub struct ConfirmedCandidate {
    pub candidate: Candidate,
    pub signature: PlanSignature,
}

/// A candidate that turned out to be a duplicate of one already seen.
#[derive(Debug, Clone)]
pub struct DuplicateCandidate {
    pub candidate: Candidate,
    pub signature: PlanSignature,
    /// The id of the candidate it is identical to.
    pub same_as: usize,
}

#[derive(Debug, Clone, Default)]
pub struct ConfirmationResult {
    pub distinct: Vec<ConfirmedCandidate>,
    pub duplicates: Vec<DuplicateCandidate>,
}

impl ConfirmationResult {
    /// The share of the enumerated space that collapsed into duplicates.
    ///
    /// Worth reporting rather than hiding: a high rate means the control has
    /// poor resolution over this graph, which is exactly the condition that
    /// produced the stride veto's fictitious wins. A reader seeing "28 of 33
    /// candidates were duplicates" knows to distrust a narrow result; a reader
    /// shown only the survivors does not.
    pub fn duplicate_rate(&self) -> f64 {
        let total = self.distinct.len() + self.duplicates.len();
        if total == 0 {
            return 0.0;
        }
        self.duplicates.len() as f64 / total as f64
    }
}

/// Apply each candidate, observe what actually ran, and keep only the ones
/// that produced a plan nothing else already produced.
///
/// The baseline is always kept even if something later matches it, since it is
/// the reference every comparison is made against.
pub fn confirm_all<R: WorkloadRunner>(
    runner: &mut R,
    candidates: &[Candidate],
) -> ConfirmationResult {
    let mut result = ConfirmationResult::default();

    for candidate in candidates {
        runner.apply(candidate);

        // A single run is enough to make the engine commit to a plan, and the
        // sync is what guarantees it has actually done so rather than left the
        // work buffered.
        runner.run_once();
        runner.sync();

        let signature = runner.observe_plan();

        let existing = result
            .distinct
            .iter()
            .find(|c| c.signature == signature)
            .map(|c| c.candidate.id);

        match existing {
            // The baseline is never discarded as a duplicate: without it there
            // is nothing to measure a speedup against.
            Some(same_as) if !candidate.is_baseline() => {
                result.duplicates.push(DuplicateCandidate {
                    candidate: candidate.clone(),
                    signature,
                    same_as,
                });
            }
            _ => {
                result.distinct.push(ConfirmedCandidate {
                    candidate: candidate.clone(),
                    signature,
                });
            }
        }
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enumerate_partition_space::{PlanControl, enumerate};
    use crate::{OutputFingerprint, SelectionBudget};

    /// A runner that reports the same signature no matter what is asked of it —
    /// the exact pathology that produced three false results in this project.
    struct AlwaysIdenticalRunner;

    impl WorkloadRunner for AlwaysIdenticalRunner {
        fn apply(&mut self, _c: &Candidate) {}
        fn run_once(&mut self) {}
        fn sync(&mut self) {}
        fn observe_plan(&mut self) -> PlanSignature {
            PlanSignature {
                fused_blocks: 264,
                unfused_ops: 860,
                accepted_merges: vec![2, 7],
            }
        }
        fn fingerprint(&mut self) -> OutputFingerprint {
            OutputFingerprint::default()
        }
        fn discover_cut_points(&mut self) -> Vec<u32> {
            vec![2, 7]
        }
        fn describe(&self) -> String {
            "fake".into()
        }
    }

    #[test]
    fn a_control_that_changes_nothing_collapses_to_one_candidate() {
        let candidates = enumerate(&[2, 7]);
        let mut runner = AlwaysIdenticalRunner;
        let result = confirm_all(&mut runner, &candidates);

        // Only the baseline survives; everything else is exposed as a duplicate
        // rather than being timed and reported as a finding.
        assert_eq!(result.distinct.len(), 1);
        assert!(result.distinct[0].candidate.is_baseline());
        assert!(result.duplicate_rate() > 0.75);
        let _ = SelectionBudget::default();
        let _ = PlanControl::DisableFusion;
    }
}
