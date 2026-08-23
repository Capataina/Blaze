//! Picking the winner, and recording everything that lost.
//!
//! # The band gate
//!
//! A candidate wins only by beating the baseline by more than the measurement
//! noise. That threshold is not decoration: three candidate wins in this
//! project's history — at 1.81%, 1.55% and 1.20% — looked real, were reported,
//! and evaporated on reproduction. Anything inside the band is recorded as
//! *unmeasured* rather than as a tie, because the two are different claims and
//! only one of them is honest.
//!
//! The comparison uses the **wider** of the two bands deliberately. Using the
//! challenger's own band would let a suspiciously quiet run manufacture
//! significance against a noisy baseline.
//!
//! # Why losers are kept
//!
//! The report carries every candidate, including duplicates and rejects, with
//! the reason each one is not the winner. A planner that reports only its
//! winner cannot be debugged, and cannot distinguish "the space was searched
//! and nothing beat the baseline" from "the search was broken".

use crate::confirm_plan_changed::DuplicateCandidate;
use crate::enumerate_partition_space::{Candidate, CandidateKind, CutPoint};
use crate::measure_candidate_plans::MeasurementResult;
use crate::verify_plan_equivalence::EquivalenceVerdict;
use std::time::Duration;

/// Why a candidate is not the winner.
#[derive(Debug, Clone)]
pub enum RejectReason {
    /// Executed identically to another candidate — the control did not reach it.
    IdenticalTo(usize),
    /// Failed the numerical gate.
    NotEquivalent(EquivalenceVerdict),
    /// Slower than the baseline by more than the band.
    Slower { by_pct: f64 },
    /// Faster or slower, but inside the band. Not a tie — unmeasured.
    InsideBand { by_pct: f64, band_pct: f64 },
}

impl RejectReason {
    pub fn describe(&self) -> String {
        match self {
            RejectReason::IdenticalTo(id) => {
                format!("identical plan to candidate {id} — control did not reach it")
            }
            RejectReason::NotEquivalent(v) => format!("numerics: {}", v.describe()),
            RejectReason::Slower { by_pct } => format!("slower by {by_pct:.2}%"),
            RejectReason::InsideBand { by_pct, band_pct } => {
                format!("{by_pct:+.2}% is inside the ±{band_pct:.2}% band — unmeasured")
            }
        }
    }
}

/// One candidate's complete story.
#[derive(Debug, Clone)]
pub struct CandidateOutcome {
    pub candidate: Candidate,
    pub median_ms: Option<f64>,
    pub band_pct: Option<f64>,
    pub delta_vs_baseline_pct: Option<f64>,
    pub equivalence: Option<EquivalenceVerdict>,
    pub plan_summary: Option<String>,
    pub reject: Option<RejectReason>,
}

impl CandidateOutcome {
    pub fn is_winner(&self) -> bool {
        self.reject.is_none() && !self.candidate.is_baseline()
    }
}

/// Everything the planner learned, in a form a report can render without
/// re-deriving anything.
#[derive(Debug, Clone, Default)]
pub struct SelectionReport {
    pub workload: String,
    pub cut_points: Vec<CutPoint>,
    pub exhaustive: bool,
    /// The chosen plan. `None` means the baseline was never beaten, which is a
    /// legitimate and reportable outcome rather than a failure.
    pub winner: Option<Candidate>,
    pub winner_kind: Option<CandidateKind>,
    pub baseline_ms: Option<f64>,
    pub winner_ms: Option<f64>,
    pub speedup_pct: Option<f64>,
    pub band_pct: Option<f64>,
    pub equivalence: Option<EquivalenceVerdict>,
    pub selection_cost: Duration,
    pub outcomes: Vec<CandidateOutcome>,
    pub duplicate_count: usize,
}

impl SelectionReport {
    /// How long training must run before selection pays for itself.
    pub fn break_even(&self) -> Option<Duration> {
        match (self.baseline_ms, self.winner_ms) {
            (Some(b), Some(w)) => crate::break_even(self.selection_cost, b, w),
            _ => None,
        }
    }

    /// Signal-to-noise on the headline claim. A speedup at 1.2× the band and
    /// one at 12× are different findings and should not read the same.
    pub fn signal_to_noise(&self) -> Option<f64> {
        match (self.speedup_pct, self.band_pct) {
            (Some(s), Some(b)) if b > 0.0 => Some(s.abs() / b),
            _ => None,
        }
    }
}

/// Choose the fastest verified candidate that clears the band.
pub fn select(measurement: MeasurementResult, selection_cost: Duration) -> SelectionReport {
    let mut report = SelectionReport {
        selection_cost,
        duplicate_count: measurement.duplicates.len(),
        ..Default::default()
    };

    let baseline = measurement
        .timed
        .iter()
        .find(|t| t.verified.confirmed.candidate.is_baseline());

    let (baseline_ms, baseline_band) = match baseline {
        Some(b) => (b.samples.median_ms(), b.samples.robust_band_pct()),
        None => {
            // Without a baseline there is nothing to be faster *than*. Report
            // the candidates and decline to name a winner rather than picking
            // the fastest absolute time, which would be meaningless.
            report.outcomes = measurement
                .timed
                .iter()
                .map(|t| CandidateOutcome {
                    candidate: t.verified.confirmed.candidate.clone(),
                    median_ms: Some(t.samples.median_ms()),
                    band_pct: Some(t.samples.robust_band_pct()),
                    delta_vs_baseline_pct: None,
                    equivalence: Some(t.verified.verdict.clone()),
                    plan_summary: Some(t.verified.confirmed.signature.describe()),
                    reject: None,
                })
                .collect();
            return report;
        }
    };
    report.baseline_ms = Some(baseline_ms);

    let mut best: Option<(f64, &crate::measure_candidate_plans::TimedCandidate)> = None;

    for timed in &measurement.timed {
        let median = timed.samples.median_ms();
        let band = timed.samples.robust_band_pct().max(baseline_band);
        let delta = (median - baseline_ms) / baseline_ms * 100.0;
        let candidate = timed.verified.confirmed.candidate.clone();

        let reject = if candidate.is_baseline() {
            None
        } else if delta < -band {
            None // a genuine win
        } else if delta > band {
            Some(RejectReason::Slower { by_pct: delta })
        } else {
            Some(RejectReason::InsideBand {
                by_pct: delta,
                band_pct: band,
            })
        };

        if reject.is_none() && !candidate.is_baseline() {
            match best {
                Some((best_ms, _)) if best_ms <= median => {}
                _ => best = Some((median, timed)),
            }
        }

        report.outcomes.push(CandidateOutcome {
            candidate,
            median_ms: Some(median),
            band_pct: Some(timed.samples.robust_band_pct()),
            delta_vs_baseline_pct: Some(delta),
            equivalence: Some(timed.verified.verdict.clone()),
            plan_summary: Some(timed.verified.confirmed.signature.describe()),
            reject,
        });
    }

    // Candidates that never reached timing still belong in the report, with the
    // reason they did not.
    for rejected in &measurement.rejected {
        report.outcomes.push(CandidateOutcome {
            candidate: rejected.confirmed.candidate.clone(),
            median_ms: None,
            band_pct: None,
            delta_vs_baseline_pct: None,
            equivalence: Some(rejected.verdict.clone()),
            plan_summary: Some(rejected.confirmed.signature.describe()),
            reject: Some(RejectReason::NotEquivalent(rejected.verdict.clone())),
        });
    }
    for dup in &measurement.duplicates {
        report.outcomes.push(duplicate_outcome(dup));
    }

    if let Some((winner_ms, timed)) = best {
        let candidate = timed.verified.confirmed.candidate.clone();
        report.speedup_pct = Some((baseline_ms - winner_ms) / baseline_ms * 100.0);
        report.band_pct = Some(timed.samples.robust_band_pct().max(baseline_band));
        report.winner_kind = Some(candidate.kind);
        report.equivalence = Some(timed.verified.verdict.clone());
        report.winner = Some(candidate);
        report.winner_ms = Some(winner_ms);
    } else {
        // The baseline held. A real outcome, and one that was measured three
        // times out of four in this project's own workloads.
        report.winner_ms = Some(baseline_ms);
    }

    report
}

fn duplicate_outcome(dup: &DuplicateCandidate) -> CandidateOutcome {
    CandidateOutcome {
        candidate: dup.candidate.clone(),
        median_ms: None,
        band_pct: None,
        delta_vs_baseline_pct: None,
        equivalence: None,
        plan_summary: Some(dup.signature.describe()),
        reject: Some(RejectReason::IdenticalTo(dup.same_as)),
    }
}
