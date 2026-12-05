//! Proving a faster plan is still the same computation.
//!
//! # Why byte equality is the wrong bar
//!
//! Fusion changes *where intermediate values live*, not what is computed. A
//! fused kernel may keep a value in a register where an unfused one rounds it
//! into memory, so outputs can differ by roughly 1e-7 relative in f32. That
//! difference has no preferred direction — change the seed and it flips sign —
//! and rejecting it would throw away correct plans.
//!
//! Measured on the attention stack: every winning intermediate came back
//! *bit-identical* to the framework's own pick, while the fully-unfused
//! endpoint differed by 1.54e-7 relative, which is essentially f32 machine
//! epsilon at 1.19e-7. Both are acceptable. What is not acceptable is a plan
//! that is faster because it is doing something different, and those diverge by
//! orders of magnitude more, or produce non-finite values, or change the
//! answer.
//!
//! # The gate that is not a tolerance
//!
//! Summary statistics get a relative tolerance. **Predictions are compared
//! exactly**, because they are the application-visible output. Rounding may
//! move a logit; it must never move the argmax. A candidate that changes a
//! single prediction is rejected however fast it is — this is a hard gate, and
//! it runs on *every* candidate rather than only the winner, so a numerically
//! broken plan can never win on speed and be discovered afterwards.

use crate::WorkloadRunner;
use crate::confirm_plan_changed::{ConfirmationResult, ConfirmedCandidate};

/// A compact summary of one execution, comparable across candidates.
///
/// Several fields rather than one hash, deliberately: a single checksum would
/// say *that* something differed while saying nothing about whether it was
/// rounding or a broken kernel, and that distinction is the entire decision.
#[derive(Debug, Clone, Default)]
pub struct OutputFingerprint {
    /// Sum of all outputs. Moves with any change, rounding included.
    pub sum: f64,
    /// Mean absolute output. Insensitive to sign cancellation, so it catches
    /// changes that happen to leave the sum intact.
    pub mean_abs: f64,
    /// Largest absolute output. A kernel that overflows or drops a term moves
    /// this long before it moves the mean.
    pub max_abs: f64,
    /// Per-row argmax. The application-visible answer.
    pub predictions: Vec<i64>,
    /// Whether every value was finite. A NaN means broken, not different.
    pub all_finite: bool,
}

impl OutputFingerprint {
    /// Build a fingerprint from a flat output buffer.
    ///
    /// Framework-agnostic by design: what is being compared is the numbers a
    /// plan produced, not the shape of the model that produced them.
    pub fn of(values: &[f32], row_len: usize) -> Self {
        let mut sum = 0.0f64;
        let mut abs_sum = 0.0f64;
        let mut max_abs = 0.0f64;
        let mut all_finite = true;

        for v in values {
            let v = *v as f64;
            if !v.is_finite() {
                all_finite = false;
                continue;
            }
            sum += v;
            abs_sum += v.abs();
            if v.abs() > max_abs {
                max_abs = v.abs();
            }
        }

        let row_len = row_len.max(1);
        let mut predictions = Vec::with_capacity(values.len() / row_len);
        for row in values.chunks(row_len) {
            let mut best = 0usize;
            for (i, v) in row.iter().enumerate() {
                if v > &row[best] {
                    best = i;
                }
            }
            predictions.push(best as i64);
        }

        Self {
            sum,
            mean_abs: abs_sum / values.len().max(1) as f64,
            max_abs,
            predictions,
            all_finite,
        }
    }

    /// Compare against a reference.
    pub fn compare_to(&self, reference: &OutputFingerprint, rtol: f64) -> EquivalenceVerdict {
        if !self.all_finite || !reference.all_finite {
            return EquivalenceVerdict::Broken("non-finite values present".into());
        }
        if self.predictions.len() != reference.predictions.len() {
            return EquivalenceVerdict::Broken(format!(
                "output size changed: {} vs {}",
                self.predictions.len(),
                reference.predictions.len()
            ));
        }
        if self.predictions != reference.predictions {
            let changed = self
                .predictions
                .iter()
                .zip(&reference.predictions)
                .filter(|(a, b)| a != b)
                .count();
            return EquivalenceVerdict::Broken(format!(
                "{changed} of {} predictions changed — the plan changed the answer",
                self.predictions.len()
            ));
        }

        let rel = |a: f64, b: f64| {
            let scale = a.abs().max(b.abs()).max(1e-12);
            (a - b).abs() / scale
        };
        let worst = rel(self.sum, reference.sum)
            .max(rel(self.mean_abs, reference.mean_abs))
            .max(rel(self.max_abs, reference.max_abs));

        if worst == 0.0 {
            EquivalenceVerdict::BitIdentical
        } else if worst <= rtol {
            EquivalenceVerdict::WithinRounding {
                worst_relative: worst,
            }
        } else {
            EquivalenceVerdict::Diverged {
                worst_relative: worst,
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum EquivalenceVerdict {
    /// Identical to the last bit. The strongest result and, measured, the
    /// common one for intermediate plans.
    BitIdentical,
    /// Differs only at rounding scale, consistent with a reordered
    /// accumulation. Acceptable.
    WithinRounding { worst_relative: f64 },
    /// Differs by more than rounding explains. Not necessarily a framework bug,
    /// but the plan cannot be accepted on timing alone.
    Diverged { worst_relative: f64 },
    /// Non-finite values, a changed prediction, or a changed output shape.
    Broken(String),
}

impl EquivalenceVerdict {
    /// Whether a candidate carrying this verdict may be selected.
    pub fn is_acceptable(&self) -> bool {
        matches!(
            self,
            EquivalenceVerdict::BitIdentical | EquivalenceVerdict::WithinRounding { .. }
        )
    }

    pub fn describe(&self) -> String {
        match self {
            EquivalenceVerdict::BitIdentical => "bit-identical".into(),
            EquivalenceVerdict::WithinRounding { worst_relative } => {
                format!("within rounding ({worst_relative:.2e} rel)")
            }
            EquivalenceVerdict::Diverged { worst_relative } => {
                format!("DIVERGED ({worst_relative:.2e} rel)")
            }
            EquivalenceVerdict::Broken(why) => format!("BROKEN — {why}"),
        }
    }
}

/// A candidate that passed both the confirm and verify gates.
#[derive(Debug, Clone)]
pub struct VerifiedCandidate {
    pub confirmed: ConfirmedCandidate,
    pub verdict: EquivalenceVerdict,
}

/// The outcome of verifying the whole confirmed set.
#[derive(Debug, Clone, Default)]
pub struct VerificationResult {
    pub accepted: Vec<VerifiedCandidate>,
    pub rejected: Vec<VerifiedCandidate>,
    pub duplicates: Vec<crate::confirm_plan_changed::DuplicateCandidate>,
}

/// Fingerprint every confirmed candidate against the baseline and split them.
///
/// The baseline defines correctness here rather than some external oracle: the
/// question is not whether the framework is right, it is whether an alternative
/// plan computes the *same thing* the framework already computes.
pub fn verify_all<R: WorkloadRunner>(
    runner: &mut R,
    confirmation: ConfirmationResult,
    rtol: f64,
) -> VerificationResult {
    let mut result = VerificationResult {
        duplicates: confirmation.duplicates,
        ..Default::default()
    };

    // The baseline's fingerprint is the reference, so it is taken first.
    let baseline = confirmation
        .distinct
        .iter()
        .find(|c| c.candidate.is_baseline())
        .cloned();

    let reference = match baseline {
        Some(ref b) => {
            runner.apply(&b.candidate);
            runner.run_once();
            runner.sync();
            Some(runner.fingerprint())
        }
        None => None,
    };

    for confirmed in confirmation.distinct {
        let verdict = match &reference {
            None => EquivalenceVerdict::Broken("no baseline to compare against".into()),
            Some(reference) => {
                if confirmed.candidate.is_baseline() {
                    // The reference is trivially equivalent to itself, and
                    // re-running it would only add noise.
                    EquivalenceVerdict::BitIdentical
                } else {
                    runner.apply(&confirmed.candidate);
                    runner.run_once();
                    runner.sync();
                    runner.fingerprint().compare_to(reference, rtol)
                }
            }
        };

        let entry = VerifiedCandidate { confirmed, verdict };
        if entry.verdict.is_acceptable() {
            result.accepted.push(entry);
        } else {
            result.rejected.push(entry);
        }
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fp(values: &[f32]) -> OutputFingerprint {
        OutputFingerprint::of(values, 2)
    }

    #[test]
    fn identical_output_is_bit_identical() {
        let a = fp(&[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(a.compare_to(&a, 1e-4), EquivalenceVerdict::BitIdentical);
    }

    #[test]
    fn rounding_scale_difference_is_accepted() {
        // The unfused endpoint measured 1.54e-7 relative against the baseline,
        // which is f32 machine epsilon and must not be rejected.
        let a = fp(&[1.0, 2.0, 3.0, 4.0]);
        let b = fp(&[1.0000001, 2.0, 3.0, 4.0]);
        assert!(a.compare_to(&b, 1e-4).is_acceptable());
    }

    #[test]
    fn a_changed_prediction_is_rejected_however_small_the_numbers() {
        // Two rows; the second row's argmax flips. The magnitudes barely move,
        // so a tolerance-only check would wave this through.
        let a = fp(&[1.0, 2.0, 3.0000, 3.0001]);
        let b = fp(&[1.0, 2.0, 3.0001, 3.0000]);
        let verdict = a.compare_to(&b, 1e-2);
        assert!(!verdict.is_acceptable(), "got {verdict:?}");
        assert!(matches!(verdict, EquivalenceVerdict::Broken(_)));
    }

    #[test]
    fn non_finite_is_broken_not_merely_different() {
        let a = fp(&[1.0, 2.0, 3.0, 4.0]);
        let b = fp(&[1.0, f32::NAN, 3.0, 4.0]);
        assert!(matches!(
            a.compare_to(&b, 1e-4),
            EquivalenceVerdict::Broken(_)
        ));
    }

    #[test]
    fn a_large_difference_diverges() {
        let a = fp(&[1.0, 2.0, 3.0, 4.0]);
        let b = fp(&[1.0, 2.0, 3.0, 4.5]);
        assert!(matches!(
            a.compare_to(&b, 1e-6),
            EquivalenceVerdict::Diverged { .. }
        ));
    }
}
