//! Does the plan that won early still win later?
//!
//! # The assumption this exists to stop trusting
//!
//! A one-shot selection assumes the ordering measured at step 30 still holds at
//! step 30,000. That is an assumption, and it is currently **unmeasured**.
//! Three mechanisms could break it:
//!
//! - **Thermal throttling**, which may punish a higher-occupancy plan harder
//!   than a lighter one, so the ordering could invert as the device heats.
//! - **Autotune still warming**, so an early selection is made against kernels
//!   that have not yet been tuned.
//! - **Allocator fragmentation** accumulating differently for plans that hold
//!   more intermediates live.
//!
//! What existing evidence says: across 12 alternating rounds — roughly 4,000
//! forward passes — the attention winner held a 0.46–0.56% round-to-round band
//! and the ordering never wobbled. That is real evidence of steady-state
//! stability, and it is **forward-only, with no backward pass, no optimiser and
//! no weight updates**, so it says little about a real training loop.
//!
//! # The response: re-check cheaply, and back off
//!
//! ```text
//!   step 0..N        select — measure all candidates
//!   step N           lock in the winner
//!   step 2N, 4N, 8N  re-measure winner vs runner-up ONLY — two candidates,
//!                    not the whole space
//!                    ordering flipped → re-open full selection
//! ```
//!
//! Re-checking two candidates rather than the space is what makes this
//! affordable enough to leave on. Exponential backoff means a stable workload
//! converges towards paying nothing, while a drifting one keeps being caught.

use std::time::Duration;

/// Tracks when the current choice should next be questioned.
#[derive(Debug, Clone)]
pub struct DriftTracker {
    /// Steps executed since the winner was chosen.
    steps_since_selection: u64,
    /// The step count at which to re-check.
    next_check_at: u64,
    /// Interval growth per clean check. Two means each clean re-check doubles
    /// the quiet period.
    backoff: u64,
    /// Re-checks that found the ordering intact.
    clean_checks: u32,
    /// Re-checks that found it inverted, which is the number worth reporting:
    /// if it stays zero across long runs, drift is not real here and the
    /// backoff can widen further.
    flips: u32,
}

impl DriftTracker {
    /// `first_check_after` is measured in workload executions.
    pub fn new(first_check_after: u64) -> Self {
        Self {
            steps_since_selection: 0,
            next_check_at: first_check_after,
            backoff: 2,
            clean_checks: 0,
            flips: 0,
        }
    }

    /// Record one executed step. Returns true when a re-check is due.
    pub fn observe_step(&mut self) -> bool {
        self.steps_since_selection += 1;
        self.steps_since_selection >= self.next_check_at
    }

    /// Record the outcome of a re-check.
    ///
    /// A clean check widens the interval; a flip resets it, because a workload
    /// that has drifted once is a workload worth watching more closely.
    pub fn record_check(&mut self, ordering_held: bool) -> DriftAction {
        self.steps_since_selection = 0;
        if ordering_held {
            self.clean_checks += 1;
            self.next_check_at = self.next_check_at.saturating_mul(self.backoff);
            DriftAction::Continue
        } else {
            self.flips += 1;
            self.next_check_at = (self.next_check_at / 2).max(1);
            DriftAction::Reselect
        }
    }

    pub fn flips(&self) -> u32 {
        self.flips
    }

    pub fn clean_checks(&self) -> u32 {
        self.clean_checks
    }

    pub fn next_check_at(&self) -> u64 {
        self.next_check_at
    }

    /// A one-line summary for the report. Says plainly when drift has never
    /// been observed, since that is the finding that would let the whole
    /// mechanism be relaxed.
    pub fn summary(&self) -> String {
        if self.clean_checks == 0 && self.flips == 0 {
            return "not yet re-checked".into();
        }
        if self.flips == 0 {
            format!(
                "{} re-checks, ordering never flipped — no drift observed",
                self.clean_checks
            )
        } else {
            format!(
                "{} re-checks, {} flips — the winner is not stable on this workload",
                self.clean_checks + self.flips,
                self.flips
            )
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DriftAction {
    /// Keep the current winner.
    Continue,
    /// The ordering inverted; re-open selection.
    Reselect,
}

/// A before-and-after pair for one candidate, which is what a drift claim
/// needs — a single median cannot show drift at all.
#[derive(Debug, Clone)]
pub struct DriftSample {
    pub label: String,
    pub first_ms: f64,
    pub later_ms: f64,
    pub after_steps: u64,
}

impl DriftSample {
    pub fn drift_pct(&self) -> f64 {
        if self.first_ms <= 0.0 {
            return f64::NAN;
        }
        (self.later_ms - self.first_ms) / self.first_ms * 100.0
    }
}

/// Did the ordering survive?
///
/// Compares the *gap* rather than the absolute timings, because both candidates
/// drifting together by the same amount is thermal behaviour and changes
/// nothing about which to pick. Only a change in their relative order matters.
pub fn ordering_held(winner: &DriftSample, runner_up: &DriftSample) -> bool {
    let first_gap = runner_up.first_ms - winner.first_ms;
    let later_gap = runner_up.later_ms - winner.later_ms;
    first_gap.signum() == later_gap.signum() || later_gap > 0.0
}

/// Render a drift table for the report.
pub fn render(samples: &[DriftSample], elapsed: Option<Duration>) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    if samples.is_empty() {
        return out;
    }
    let _ = writeln!(
        out,
        "\n  drift check{}:",
        match elapsed {
            Some(d) => format!(" after {:.0}s", d.as_secs_f64()),
            None => String::new(),
        }
    );
    let _ = writeln!(
        out,
        "  {:<24}{:>11}{:>14}{:>9}",
        "candidate", "first", "later", "drift"
    );
    for s in samples {
        let _ = writeln!(
            out,
            "  {:<24}{:>8.3} ms{:>11.3} ms{:>8.2}%",
            s.label,
            s.first_ms,
            s.later_ms,
            s.drift_pct()
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(label: &str, first: f64, later: f64) -> DriftSample {
        DriftSample {
            label: label.into(),
            first_ms: first,
            later_ms: later,
            after_steps: 500,
        }
    }

    #[test]
    fn both_drifting_together_is_not_a_flip() {
        // Thermal drift moves everything. The winner is still the winner.
        let w = sample("winner", 41.3, 42.0);
        let r = sample("runner-up", 43.1, 43.8);
        assert!(ordering_held(&w, &r));
    }

    #[test]
    fn an_inversion_is_a_flip() {
        let w = sample("winner", 41.3, 44.0);
        let r = sample("runner-up", 43.1, 42.0);
        assert!(!ordering_held(&w, &r));
    }

    #[test]
    fn clean_checks_back_off_and_a_flip_tightens() {
        let mut t = DriftTracker::new(100);
        assert_eq!(t.record_check(true), DriftAction::Continue);
        assert_eq!(t.next_check_at, 200);
        assert_eq!(t.record_check(true), DriftAction::Continue);
        assert_eq!(t.next_check_at, 400);
        assert_eq!(t.record_check(false), DriftAction::Reselect);
        assert_eq!(t.next_check_at, 200);
        assert_eq!(t.flips(), 1);
    }
}
