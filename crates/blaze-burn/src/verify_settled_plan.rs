//! Numerical equivalence verification for a settled live plan.
//!
//! Verification runs on the application's thread outside the sync hook, with
//! the planner lock released across probe calls and `verifying = true` making
//! the hook a complete no-op while the two probes execute.

use crate::define_planner_state::{
    AdaptivePlanner, EquivalenceState, PlannerStatus, VerificationOutcome, equivalence_rtol,
    restore_stock_plan_control,
};
use crate::install_burn_plan_hook::with_planner;
use crate::persist_plan_cache::CachedEquivalenceVerdict;
use blaze_core::{EquivalenceVerdict, OutputFingerprint};
use burn_fusion::blaze_plan_control as control;

impl AdaptivePlanner {
    pub(crate) fn record_settled_choice(&mut self, chosen: usize) {
        self.winner = Some(chosen);
        self.equivalence = if self.candidates.get(chosen).is_some_and(|c| c.is_baseline()) {
            EquivalenceState::Vacuous
        } else {
            EquivalenceState::Unverified
        };
    }

    pub(crate) fn needs_verification(&self) -> bool {
        self.status == PlannerStatus::Settled && self.equivalence == EquivalenceState::Unverified
    }

    pub(crate) fn begin_verification(&mut self) -> Option<usize> {
        if self.verifying {
            return None;
        }
        let winner = self.winner?;
        self.verifying = true;
        Some(winner)
    }

    pub(crate) fn conclude_verification(
        &mut self,
        winner: usize,
        verdict: EquivalenceVerdict,
        plans_observed_distinct: bool,
        winner_dispatches: u64,
        reference_dispatches: u64,
    ) -> VerificationOutcome {
        if self.candidates.get(winner).is_none() {
            return self.abandon_verification("the candidate set changed mid-verification");
        }

        if !verdict.is_acceptable() && !plans_observed_distinct {
            return self.abandon_verification(format!(
                "the probe is not a deterministic function of fixed state — its output \
                 changed ({}) while the two plans were never observed to execute \
                 differently, so this says nothing about the plan",
                verdict.describe()
            ));
        }

        let outcome = if verdict.is_acceptable() {
            self.apply(winner);
            VerificationOutcome::Accepted {
                verdict: verdict.clone(),
                plans_observed_distinct,
            }
        } else {
            self.fall_back(format!("winner rejected — {}", verdict.describe()));
            VerificationOutcome::Rejected(verdict.clone())
        };
        let cached_verdict = if plans_observed_distinct {
            CachedEquivalenceVerdict::from_verified(&verdict)
        } else {
            None
        };
        self.equivalence = EquivalenceState::Judged {
            verdict,
            plans_observed_distinct,
            winner_dispatches,
            reference_dispatches,
        };
        self.finish_verification();
        if matches!(outcome, VerificationOutcome::Accepted { .. }) {
            // Persist non-baseline winners ONLY when equivalence is acceptable AND
            // execution was positively observed to differ (never persist inconclusive results).
            if let Some(verified) = cached_verdict {
                self.persist_settled_plan(verified);
            }
            self.emit_settled_board(true);
        }
        outcome
    }

    pub(crate) fn abandon_verification(&mut self, why: impl Into<String>) -> VerificationOutcome {
        let why = why.into();
        self.fall_back(format!("verification abandoned — {why}"));
        self.finish_verification();
        VerificationOutcome::Failed(why)
    }

    pub(crate) fn finish_verification(&mut self) {
        self.verifying = false;
        self.last_fired = None;
    }
}

fn apply_reference_plan() {
    restore_stock_plan_control();
}

/// Restores the planner to a clean fallback if a caller-supplied probe panics.
struct VerificationEpisode {
    armed: bool,
}

impl Drop for VerificationEpisode {
    fn drop(&mut self) {
        if self.armed {
            with_planner(|p| p.abandon_verification("the probe panicked"));
        }
    }
}

/// Prove the settled choice computes what Burn's default plan computes, and
/// reject it permanently if it diverges.
pub fn verify_settled_choice(probe: &mut dyn FnMut() -> OutputFingerprint) -> VerificationOutcome {
    let Some(winner) = with_planner(|p| {
        if p.needs_verification() {
            p.begin_verification()
        } else {
            None
        }
    })
    .flatten() else {
        return VerificationOutcome::NothingToVerify;
    };

    let mut episode = VerificationEpisode { armed: true };

    let _ = control::take_execution_breakdown();
    let under_winner = probe();
    let winner_breakdown = control::take_execution_breakdown();
    let dispatches_under_winner = winner_breakdown.0.saturating_add(winner_breakdown.1);

    apply_reference_plan();
    let under_reference = probe();
    let reference_breakdown = control::take_execution_breakdown();
    let dispatches_under_reference = reference_breakdown.0.saturating_add(reference_breakdown.1);

    let plans_observed_distinct = winner_breakdown != reference_breakdown;
    let verdict = under_winner.compare_to(&under_reference, equivalence_rtol());

    episode.armed = false;
    with_planner(|p| {
        p.conclude_verification(
            winner,
            verdict,
            plans_observed_distinct,
            dispatches_under_winner,
            dispatches_under_reference,
        )
    })
    .unwrap_or_else(|| VerificationOutcome::Failed("the planner was not installed".into()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::install_burn_plan_hook::{
        describe_choice, install_for_test, settled_choice_needs_verification, status,
    };
    use blaze_core::enumerate_partition_space::enumerate_forward_round;
    use blaze_core::track_selection_drift::DriftTracker;
    use burn_std::config::fusion::TraceMode;
    use std::sync::Mutex;

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    fn fingerprint(values: &[f32]) -> OutputFingerprint {
        OutputFingerprint::of(values, 2)
    }

    fn planner_settled_on(chosen: usize) -> AdaptivePlanner {
        let mut planner = AdaptivePlanner::new(TraceMode::Off);
        planner.candidates = enumerate_forward_round(&[], &[4], true);
        planner.discovered_merges = vec![4];
        planner.samples = vec![Vec::new(); planner.candidates.len()];
        planner.dropped = vec![None; planner.candidates.len()];
        planner.observed_signatures = vec![None; planner.candidates.len()];
        planner.status = PlannerStatus::Settled;
        planner.record_settled_choice(chosen);
        planner
    }

    #[test]
    fn running_probe_makes_hook_a_complete_no_op_while_sampling() {
        let mut planner = planner_settled_on(1);
        planner.status = PlannerStatus::Sampling;
        planner.pass = 1;
        planner.verifying = true;

        for _ in 0..50 {
            planner.on_execution();
        }

        assert_eq!(planner.executions_on_active, 0);
        assert!(planner.last_fired.is_none());
        assert!(planner.samples.iter().all(|by_pass| by_pass.is_empty()));
        assert_eq!(planner.status, PlannerStatus::Sampling);
    }

    #[test]
    fn running_probe_does_not_let_drift_reopen_selection() {
        let mut planner = planner_settled_on(1);
        planner.drift = DriftTracker::new(1);
        planner.verifying = true;

        planner.on_execution();
        assert_eq!(planner.status, PlannerStatus::Settled);

        planner.verifying = false;
        planner.on_execution();
        assert_eq!(planner.status, PlannerStatus::Sampling);
    }

    #[test]
    fn re_settle_reopens_equivalence_question() {
        let mut planner = planner_settled_on(1);
        planner.equivalence = EquivalenceState::Judged {
            verdict: EquivalenceVerdict::BitIdentical,
            plans_observed_distinct: true,
            winner_dispatches: 10,
            reference_dispatches: 12,
        };
        assert!(!planner.needs_verification());

        planner.record_settled_choice(1);
        assert_eq!(planner.equivalence, EquivalenceState::Unverified);
        assert!(planner.needs_verification());
    }

    #[test]
    fn identical_probe_accepts_winner_and_marks_unobserved_distinctness_honestly() {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        install_for_test(planner_settled_on(1));

        let mut probe = || fingerprint(&[1.0, 2.0, 3.0, 4.0]);
        let outcome = verify_settled_choice(&mut probe);

        assert_eq!(
            outcome,
            VerificationOutcome::Accepted {
                verdict: EquivalenceVerdict::BitIdentical,
                plans_observed_distinct: false,
            }
        );
        assert_eq!(status(), Some(PlannerStatus::Settled));
        let described = describe_choice().unwrap();
        assert!(described.contains("inconclusive") && described.contains("bit-identical"));
    }

    #[test]
    fn agreement_between_observably_distinct_plans_reads_as_verified() {
        let mut planner = planner_settled_on(1);
        let outcome =
            planner.conclude_verification(1, EquivalenceVerdict::BitIdentical, true, 41, 58);

        assert_eq!(
            outcome,
            VerificationOutcome::Accepted {
                verdict: EquivalenceVerdict::BitIdentical,
                plans_observed_distinct: true,
            }
        );
        assert!(planner.describe_choice().contains("equivalence verified"));
    }

    #[test]
    fn rounding_scale_drift_is_accepted() {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        install_for_test(planner_settled_on(1));

        let mut call = 0;
        let mut probe = || {
            call += 1;
            if call == 1 {
                fingerprint(&[1.0000001, 2.0, 3.0, 4.0])
            } else {
                fingerprint(&[1.0, 2.0, 3.0, 4.0])
            }
        };
        let outcome = verify_settled_choice(&mut probe);

        assert!(matches!(
            outcome,
            VerificationOutcome::Accepted {
                verdict: EquivalenceVerdict::WithinRounding { .. },
                ..
            }
        ));
        assert_eq!(status(), Some(PlannerStatus::Settled));
    }

    #[test]
    fn flipped_prediction_without_distinct_dispatches_indicts_probe_and_falls_back() {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        install_for_test(planner_settled_on(1));

        let mut call = 0;
        let mut probe = || {
            call += 1;
            if call == 1 {
                fingerprint(&[1.0, 2.0, 3.0001, 3.0000])
            } else {
                fingerprint(&[1.0, 2.0, 3.0000, 3.0001])
            }
        };
        let outcome = verify_settled_choice(&mut probe);

        assert!(matches!(outcome, VerificationOutcome::Failed(_)));
        assert_eq!(status(), Some(PlannerStatus::FellBack));
        let described = describe_choice().unwrap();
        assert!(described.contains("not a deterministic function"));
        assert!(!described.contains("winner rejected"));
    }

    #[test]
    fn flipped_prediction_between_distinct_plans_rejects_winner_permanently() {
        let mut planner = planner_settled_on(1);
        let changed = EquivalenceVerdict::Broken(
            "1 of 2 predictions changed — the plan changed the answer".into(),
        );
        let outcome = planner.conclude_verification(1, changed, true, 41, 58);

        assert!(matches!(outcome, VerificationOutcome::Rejected(_)));
        assert_eq!(planner.status(), PlannerStatus::FellBack);
        let described = planner.describe_choice();
        assert!(described.contains("rejected") && described.contains("predictions changed"));
    }

    #[test]
    fn panicking_probe_triggers_drop_guard_and_restores_stock_fallback() {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        install_for_test(planner_settled_on(1));

        let panicked = std::panic::catch_unwind(|| {
            let mut probe = || -> OutputFingerprint { panic!("simulated GPU readback fault") };
            let _ = verify_settled_choice(&mut probe);
        });
        assert!(panicked.is_err());
        assert_eq!(status(), Some(PlannerStatus::FellBack));
        let (verifying, fallback) =
            with_planner(|p| (p.verifying, p.fallback_reason().map(str::to_owned))).unwrap();
        assert!(!verifying, "drop guard must clear verifying flag on panic");
        assert!(
            fallback
                .as_deref()
                .is_some_and(|r| r.contains("probe panicked")),
            "unexpected fallback reason: {fallback:?}"
        );
    }

    #[test]
    fn diverged_verdict_rejects_winner_and_never_persists_to_cache() {
        let tmp =
            std::env::temp_dir().join(format!("blaze-diverged-cache-{}.json", std::process::id()));
        let _ = std::fs::remove_file(&tmp);

        let mut planner = AdaptivePlanner::new_with_cache(
            TraceMode::Off,
            crate::persist_plan_cache::PlanCacheConfig {
                enabled: true,
                path: tmp.clone(),
            },
        );
        planner.candidates = enumerate_forward_round(&[], &[4], true);
        planner.discovered_merges = vec![4];
        planner.samples = vec![Vec::new(); planner.candidates.len()];
        planner.dropped = vec![None; planner.candidates.len()];
        planner.observed_signatures = vec![None; planner.candidates.len()];
        planner.status = PlannerStatus::Settled;
        planner.record_settled_choice(1);

        let outcome = planner.conclude_verification(
            1,
            EquivalenceVerdict::Diverged {
                worst_relative: 2.5e-2,
            },
            true,
            12,
            24,
        );
        assert!(matches!(
            outcome,
            VerificationOutcome::Rejected(EquivalenceVerdict::Diverged { .. })
        ));
        assert_eq!(planner.status(), PlannerStatus::FellBack);
        assert!(
            !tmp.exists(),
            "a numerically diverged plan must never be persisted to disk"
        );
    }

    #[test]
    fn inconclusive_verification_without_distinct_dispatches_is_never_persisted_to_cache() {
        let tmp = std::env::temp_dir().join(format!(
            "blaze-inconclusive-cache-{}.json",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&tmp);

        let mut planner = AdaptivePlanner::new_with_cache(
            TraceMode::Off,
            crate::persist_plan_cache::PlanCacheConfig {
                enabled: true,
                path: tmp.clone(),
            },
        );
        planner.contract_binding = Some(crate::persist_plan_cache::RuntimeContractBinding {
            workload_key: "forward:mlp".into(),
            shape: blaze_core::guard::WorkloadShape {
                dims: vec![128, 1024],
                dtype: "f32".into(),
            },
            device: blaze_core::guard::DeviceIdentity {
                backend: "metal".into(),
                device: "m5".into(),
            },
        });
        planner.candidates = enumerate_forward_round(&[], &[4], true);
        planner.discovered_merges = vec![4];
        planner.samples = vec![Vec::new(); planner.candidates.len()];
        planner.dropped = vec![None; planner.candidates.len()];
        planner.observed_signatures = vec![None; planner.candidates.len()];
        planner.status = PlannerStatus::Settled;
        planner.record_settled_choice(1);

        let outcome =
            planner.conclude_verification(1, EquivalenceVerdict::BitIdentical, false, 10, 10);
        assert!(matches!(
            outcome,
            VerificationOutcome::Accepted {
                plans_observed_distinct: false,
                ..
            }
        ));
        assert!(
            !tmp.exists(),
            "inconclusive equivalence without observed distinctness must never be cached as verified"
        );
    }

    #[test]
    fn verdict_is_not_sought_twice_for_one_settle() {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        install_for_test(planner_settled_on(1));

        assert!(settled_choice_needs_verification());

        let calls = std::cell::Cell::new(0);
        let mut probe = || {
            calls.set(calls.get() + 1);
            fingerprint(&[1.0, 2.0, 3.0, 4.0])
        };
        verify_settled_choice(&mut probe);
        assert_eq!(calls.get(), 2);

        assert!(!settled_choice_needs_verification());
        assert_eq!(
            verify_settled_choice(&mut probe),
            VerificationOutcome::NothingToVerify
        );
        assert_eq!(calls.get(), 2);
    }

    #[test]
    fn vacuous_choice_is_never_probed() {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        install_for_test(planner_settled_on(0));

        let mut calls = 0;
        let mut probe = || {
            calls += 1;
            fingerprint(&[1.0, 2.0, 3.0, 4.0])
        };

        assert!(!settled_choice_needs_verification());
        assert_eq!(
            verify_settled_choice(&mut probe),
            VerificationOutcome::NothingToVerify
        );
        assert_eq!(calls, 0);
    }

    #[test]
    fn unsettled_planner_is_never_probed() {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut planner = planner_settled_on(1);
        planner.status = PlannerStatus::Sampling;
        install_for_test(planner);

        let mut calls = 0;
        let mut probe = || {
            calls += 1;
            fingerprint(&[1.0, 2.0, 3.0, 4.0])
        };

        assert!(!settled_choice_needs_verification());
        assert_eq!(
            verify_settled_choice(&mut probe),
            VerificationOutcome::NothingToVerify
        );
        assert_eq!(calls, 0);
    }

    #[test]
    fn second_episode_cannot_open_while_one_is_in_flight() {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        install_for_test(planner_settled_on(1));

        let inner: std::cell::RefCell<Option<VerificationOutcome>> = std::cell::RefCell::new(None);
        let mut probe = || {
            if inner.borrow().is_none() {
                let mut reentrant = || fingerprint(&[1.0, 2.0, 3.0, 4.0]);
                let nested = verify_settled_choice(&mut reentrant);
                *inner.borrow_mut() = Some(nested);
            }
            fingerprint(&[1.0, 2.0, 3.0, 4.0])
        };
        let outcome = verify_settled_choice(&mut probe);

        assert_eq!(
            inner.into_inner(),
            Some(VerificationOutcome::NothingToVerify)
        );
        assert!(matches!(outcome, VerificationOutcome::Accepted { .. }));
    }

    #[test]
    fn candidate_set_replaced_mid_episode_fails_cleanly() {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        install_for_test(planner_settled_on(1));

        let mut probe = || {
            with_planner(|p| p.candidates.clear());
            fingerprint(&[1.0, 2.0, 3.0, 4.0])
        };
        let outcome = verify_settled_choice(&mut probe);

        assert!(matches!(outcome, VerificationOutcome::Failed(_)));
        assert_eq!(status(), Some(PlannerStatus::FellBack));
        let verifying = with_planner(|p| p.verifying).unwrap();
        assert!(!verifying);
    }

    #[test]
    fn planner_is_reopened_after_episode_whatever_the_verdict() {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

        for flip in [false, true] {
            install_for_test(planner_settled_on(1));
            let mut call = 0;
            let mut probe = || {
                call += 1;
                if flip && call == 1 {
                    fingerprint(&[1.0, 2.0, 3.0001, 3.0000])
                } else {
                    fingerprint(&[1.0, 2.0, 3.0000, 3.0001])
                }
            };
            verify_settled_choice(&mut probe);

            let (verifying, clock) =
                with_planner(|p| (p.verifying, p.last_fired.is_some())).unwrap();
            assert!(!verifying, "flip={flip}");
            assert!(!clock);
        }
    }
}
