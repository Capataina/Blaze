//! Layer 1 integration tests for `blaze-core`'s end-to-end selection pipeline
//! (`confirm_all → verify_all → measure_all → select`, `TimingSamples`, and `select_best_plan`).

use blaze_core::confirm_plan_changed::{ConfirmedCandidate, DuplicateCandidate, confirm_all};
use blaze_core::enumerate_partition_space::{Candidate, CandidateKind, PlanControl, enumerate};
use blaze_core::measure_candidate_plans::{MeasurementResult, TimedCandidate, measure_all};
use blaze_core::select_winning_plan::{RejectReason, select};
use blaze_core::summarise_timing_samples::{Significance, TimingSamples};
use blaze_core::verify_plan_equivalence::{
    EquivalenceVerdict, OutputFingerprint, VerificationResult, VerifiedCandidate, verify_all,
};
use blaze_core::{PlanSignature, SelectionBudget, WorkloadRunner, select_best_plan};
use std::time::Duration;

fn durations_ms(values: &[f64]) -> Vec<Duration> {
    values
        .iter()
        .map(|ms| Duration::from_secs_f64(ms / 1e3))
        .collect()
}

fn make_timed(id: usize, kind: CandidateKind, cuts: Vec<u32>, ms: &[f64]) -> TimedCandidate {
    let candidate = Candidate {
        id,
        kind,
        control: PlanControl::VetoMerges(cuts.clone()),
    };
    let confirmed = ConfirmedCandidate {
        candidate,
        signature: PlanSignature {
            fused_blocks: 10 + id,
            unfused_ops: 2,
            accepted_merges: cuts,
        },
    };
    TimedCandidate {
        verified: VerifiedCandidate {
            confirmed,
            verdict: EquivalenceVerdict::BitIdentical,
        },
        samples: TimingSamples::new(format!("cand-{id}"), durations_ms(ms)),
    }
}

#[test]
fn select_enforces_wider_band_rejects_slower_and_picks_fastest_winner() {
    // Baseline has a ±5% spread around 100 ms; candidate 1 is -3% (inside the wider band!);
    // candidate 2 is +12% (slower); candidate 3 is -18% (genuinely faster past the band).
    let baseline = make_timed(
        0,
        CandidateKind::FullFusion,
        vec![],
        &[95.0, 97.0, 99.0, 100.0, 100.0, 101.0, 103.0, 105.0],
    );
    let inside_band_quiet = make_timed(
        1,
        CandidateKind::Intermediate,
        vec![2],
        &[97.0, 97.0, 97.0, 97.0, 97.0, 97.0, 97.0, 97.0],
    );
    let slower = make_timed(
        2,
        CandidateKind::Intermediate,
        vec![5],
        &[112.0, 112.1, 112.0, 111.9, 112.0, 112.0, 112.2, 111.8],
    );
    let real_winner = make_timed(
        3,
        CandidateKind::Intermediate,
        vec![2, 5],
        &[82.0, 82.1, 81.9, 82.0, 82.0, 82.1, 81.9, 82.0],
    );

    let report = select(
        MeasurementResult {
            timed: vec![baseline, inside_band_quiet, slower, real_winner],
            rejected: vec![],
            duplicates: vec![DuplicateCandidate {
                candidate: Candidate {
                    id: 4,
                    kind: CandidateKind::NoFusion,
                    control: PlanControl::DisableFusion,
                },
                signature: PlanSignature {
                    fused_blocks: 10,
                    unfused_ops: 2,
                    accepted_merges: vec![],
                },
                same_as: 0,
            }],
        },
        Duration::from_millis(500),
    );

    let winner = report.winner.as_ref().expect("candidate 3 must win");
    assert_eq!(winner.id, 3);
    assert!(report.speedup_pct.unwrap() > 17.0);
    assert_eq!(report.duplicate_count, 1);
    assert!(report.break_even().is_some());
    assert!(report.signal_to_noise().unwrap() > 3.0);

    // Candidate 1 must be InsideBand (quiet challenger cannot beat noisy baseline's wider band).
    let cand1 = report
        .outcomes
        .iter()
        .find(|o| o.candidate.id == 1)
        .unwrap();
    assert!(matches!(
        cand1.reject,
        Some(RejectReason::InsideBand { .. })
    ));

    let cand2 = report
        .outcomes
        .iter()
        .find(|o| o.candidate.id == 2)
        .unwrap();
    assert!(matches!(cand2.reject, Some(RejectReason::Slower { .. })));

    let cand4 = report
        .outcomes
        .iter()
        .find(|o| o.candidate.id == 4)
        .unwrap();
    assert!(matches!(cand4.reject, Some(RejectReason::IdenticalTo(0))));
}

#[test]
fn select_without_baseline_declines_to_name_winner() {
    let only_challenger = make_timed(1, CandidateKind::Intermediate, vec![2], &[10.0, 10.0, 10.0]);
    let report = select(
        MeasurementResult {
            timed: vec![only_challenger],
            rejected: vec![],
            duplicates: vec![],
        },
        Duration::from_millis(100),
    );
    assert!(report.winner.is_none());
    assert!(report.baseline_ms.is_none());
    assert_eq!(report.outcomes.len(), 1);
}

#[test]
fn timing_samples_handles_empty_even_and_zero_durations_safely() {
    let empty = TimingSamples::new("empty", vec![]);
    assert!(empty.median_ms().is_nan());
    assert!(empty.robust_band_pct().is_nan());
    assert_eq!(empty.beats(&empty), Significance::Unknown);

    let even = TimingSamples::new("even", durations_ms(&[10.0, 20.0, 30.0, 40.0]));
    assert!((even.median_ms() - 25.0).abs() < 1e-6);
    assert!(even.iqr_pct() > 0.0);
    assert!(even.peak_band_pct() > 0.0);

    let zeros = TimingSamples::new("zeros", vec![Duration::ZERO, Duration::ZERO]);
    assert!(zeros.robust_band_pct().is_nan());
    assert_eq!(even.beats(&zeros), Significance::Unknown);
}

#[test]
fn verify_all_rejects_diverged_size_mismatch_and_missing_baseline() {
    struct DivergentRunner {
        active: usize,
    }
    impl WorkloadRunner for DivergentRunner {
        fn apply(&mut self, c: &Candidate) {
            self.active = c.id;
        }
        fn run_once(&mut self) {}
        fn sync(&mut self) {}
        fn observe_plan(&mut self) -> PlanSignature {
            PlanSignature {
                fused_blocks: self.active + 1,
                unfused_ops: 0,
                accepted_merges: vec![self.active as u32],
            }
        }
        fn fingerprint(&mut self) -> OutputFingerprint {
            match self.active {
                0 => OutputFingerprint::of(&[1.0, 2.0, 3.0, 4.0], 2),
                // Rounding-only drift: must pass.
                1 => OutputFingerprint::of(&[1.0000001, 2.0, 3.0, 4.0], 2),
                // Output length changed: must be Broken.
                2 => OutputFingerprint::of(&[1.0, 2.0], 2),
                // Diverged magnitude: must be Diverged.
                _ => OutputFingerprint::of(&[1.0, 2.0, 3.0, 9.5], 2),
            }
        }
        fn discover_cut_points(&mut self) -> Vec<u32> {
            vec![2, 7]
        }
        fn describe(&self) -> String {
            "divergent".into()
        }
    }

    let mut runner = DivergentRunner { active: 0 };
    let candidates = enumerate(&[2, 7]);
    let confirmed = confirm_all(&mut runner, &candidates);
    let verified = verify_all(&mut runner, confirmed, 1e-4);

    assert_eq!(verified.accepted.len(), 2, "baseline + rounding candidate");
    assert_eq!(verified.rejected.len(), candidates.len() - 2);
    assert!(
        verified
            .rejected
            .iter()
            .any(|r| matches!(r.verdict, EquivalenceVerdict::Broken(_)))
    );
    assert!(
        verified
            .rejected
            .iter()
            .any(|r| matches!(r.verdict, EquivalenceVerdict::Diverged { .. }))
    );

    // Missing baseline must reject every candidate cleanly.
    let no_base = blaze_core::confirm_plan_changed::ConfirmationResult {
        distinct: vec![verified.accepted[1].confirmed.clone()],
        duplicates: vec![],
    };
    let no_base_res = verify_all(&mut runner, no_base, 1e-4);
    assert!(no_base_res.accepted.is_empty());
    assert_eq!(no_base_res.rejected.len(), 1);
}

#[test]
fn measure_all_rotates_order_across_rounds_and_always_syncs() {
    struct RecordingRunner {
        active: usize,
        apply_order: Vec<usize>,
        runs: usize,
        syncs: usize,
    }
    impl WorkloadRunner for RecordingRunner {
        fn apply(&mut self, c: &Candidate) {
            self.active = c.id;
            self.apply_order.push(c.id);
        }
        fn run_once(&mut self) {
            self.runs += 1;
        }
        fn sync(&mut self) {
            self.syncs += 1;
        }
        fn observe_plan(&mut self) -> PlanSignature {
            PlanSignature::default()
        }
        fn fingerprint(&mut self) -> OutputFingerprint {
            OutputFingerprint::default()
        }
        fn discover_cut_points(&mut self) -> Vec<u32> {
            vec![]
        }
        fn describe(&self) -> String {
            "recording".into()
        }
    }

    let mut runner = RecordingRunner {
        active: 0,
        apply_order: vec![],
        runs: 0,
        syncs: 0,
    };
    let accepted: Vec<VerifiedCandidate> = (0..3)
        .map(|id| VerifiedCandidate {
            confirmed: ConfirmedCandidate {
                candidate: Candidate {
                    id,
                    kind: if id == 0 {
                        CandidateKind::FullFusion
                    } else {
                        CandidateKind::Intermediate
                    },
                    control: PlanControl::VetoMerges(if id == 0 {
                        vec![]
                    } else {
                        vec![id as u32]
                    }),
                },
                signature: PlanSignature {
                    fused_blocks: id + 1,
                    unfused_ops: 0,
                    accepted_merges: vec![],
                },
            },
            verdict: EquivalenceVerdict::BitIdentical,
        })
        .collect();

    let budget = SelectionBudget {
        warmup_time: Duration::ZERO,
        measure_time: Duration::ZERO,
        min_warmup: 1,
        min_samples: 2,
        max_samples: 2,
        rounds: 3,
        equivalence_rtol: 1e-4,
    };
    let result = measure_all(
        &mut runner,
        &VerificationResult {
            accepted,
            rejected: vec![],
            duplicates: vec![],
        },
        &budget,
    );

    assert_eq!(result.timed.len(), 3);
    assert!(result.timed.iter().all(|t| t.samples.len() == 6));
    assert_eq!(runner.runs, runner.syncs, "every timed run must sync");
    // Pilot uses id 0, then rounds rotate: [0,1,2], [1,2,0], [2,0,1].
    assert_eq!(runner.apply_order, vec![0, 0, 1, 2, 1, 2, 0, 2, 0, 1]);
}

#[test]
fn select_best_plan_pipeline_filters_duplicates_and_broken_fast_plans() {
    struct EndToEndSyntheticRunner {
        active_id: usize,
    }
    impl WorkloadRunner for EndToEndSyntheticRunner {
        fn apply(&mut self, c: &Candidate) {
            self.active_id = c.id;
        }
        fn run_once(&mut self) {
            // Candidate 1 is ultra-fast (20us) but numerically broken.
            // Candidate 2 is duplicate of baseline.
            // Candidate 3 is genuinely faster (100us vs baseline 600us) and numerically identical.
            // Spin-wait rather than OS sleep so macOS/Linux timer slack never widens the band.
            let target_us = match self.active_id {
                0 => 600,
                1 => 20,
                2 => 600,
                3 => 100,
                _ => 900,
            };
            let start = std::time::Instant::now();
            while start.elapsed() < Duration::from_micros(target_us) {
                std::hint::spin_loop();
            }
        }
        fn sync(&mut self) {}
        fn observe_plan(&mut self) -> PlanSignature {
            match self.active_id {
                // Candidate 2 mimics baseline's exact signature -> collapsed before timing.
                0 | 2 => PlanSignature {
                    fused_blocks: 10,
                    unfused_ops: 0,
                    accepted_merges: vec![2, 7],
                },
                id => PlanSignature {
                    fused_blocks: 10 + id,
                    unfused_ops: id,
                    accepted_merges: vec![id as u32],
                },
            }
        }
        fn fingerprint(&mut self) -> OutputFingerprint {
            if self.active_id == 1 {
                // Flipped argmax on row 0 despite being the fastest candidate.
                OutputFingerprint::of(&[5.0, 1.0, 3.0, 4.0], 2)
            } else {
                OutputFingerprint::of(&[1.0, 5.0, 3.0, 4.0], 2)
            }
        }
        fn discover_cut_points(&mut self) -> Vec<u32> {
            vec![2, 7]
        }
        fn describe(&self) -> String {
            "synthetic-e2e".into()
        }
    }

    let mut runner = EndToEndSyntheticRunner { active_id: 0 };
    let budget = SelectionBudget {
        warmup_time: Duration::ZERO,
        measure_time: Duration::ZERO,
        min_warmup: 1,
        min_samples: 3,
        max_samples: 3,
        rounds: 2,
        equivalence_rtol: 1e-4,
    };
    let report = select_best_plan(&mut runner, &budget);
    assert!(report.exhaustive);
    assert_eq!(report.duplicate_count, 1);
    let winner = report
        .winner
        .as_ref()
        .expect("candidate 3 must win after broken candidate 1 is rejected");
    assert_eq!(winner.id, 3);
    assert!(
        report.outcomes.iter().any(
            |o| o.candidate.id == 1 && matches!(o.reject, Some(RejectReason::NotEquivalent(_)))
        )
    );
}
