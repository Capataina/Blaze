//! Turning a pile of durations into numbers a decision can rest on.
//!
//! Split out from the timing itself deliberately: *how* a sample is taken and
//! *what a set of samples means* are different questions, and the second one
//! is where the measurement quietly goes wrong.
//!
//! The governing idea is that **every summary here exists to be compared
//! against a gap**. A median on its own decides nothing; a median plus the
//! spread around it decides whether an observed difference is a result or an
//! artefact. So the band is a first-class output, not a diagnostic.

use std::time::Duration;

/// A completed set of timings for one configuration.
///
/// Keeps the raw samples alongside the summary. A summary that has discarded
/// its samples cannot be re-interrogated when a later result makes you doubt
/// an earlier one, and that doubt arrives regularly.
#[derive(Debug, Clone)]
pub struct TimingSamples {
    pub label: String,
    pub durations: Vec<Duration>,
}

impl TimingSamples {
    pub fn new(label: impl Into<String>, durations: Vec<Duration>) -> Self {
        Self {
            label: label.into(),
            durations,
        }
    }

    pub fn len(&self) -> usize {
        self.durations.len()
    }

    pub fn is_empty(&self) -> bool {
        self.durations.is_empty()
    }

    fn sorted_ms(&self) -> Vec<f64> {
        let mut v: Vec<f64> = self
            .durations
            .iter()
            .map(|d| d.as_secs_f64() * 1e3)
            .collect();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v
    }

    /// Median, never mean.
    ///
    /// One thermal spike moves a mean and does not move a median, and on a
    /// laptop under sustained GPU load thermal spikes are not an edge case,
    /// they are the normal operating condition.
    pub fn median_ms(&self) -> f64 {
        let v = self.sorted_ms();
        if v.is_empty() {
            return f64::NAN;
        }
        let mid = v.len() / 2;
        if v.len().is_multiple_of(2) {
            (v[mid - 1] + v[mid]) / 2.0
        } else {
            v[mid]
        }
    }

    pub fn percentile_ms(&self, p: f64) -> f64 {
        let v = self.sorted_ms();
        if v.is_empty() {
            return f64::NAN;
        }
        let idx = ((p / 100.0) * (v.len() - 1) as f64).round() as usize;
        v[idx.min(v.len() - 1)]
    }

    pub fn min_ms(&self) -> f64 {
        self.sorted_ms().first().copied().unwrap_or(f64::NAN)
    }

    pub fn max_ms(&self) -> f64 {
        self.sorted_ms().last().copied().unwrap_or(f64::NAN)
    }

    /// The band every comparison is judged against: half the p5–p95 spread as
    /// a percentage of the median.
    ///
    /// Min/max was tried first and rejected on evidence. With a few dozen
    /// samples the extremes are unstable — one descheduled iteration moves
    /// `max` — and the resulting "band" reported +/-8.5% on a run whose
    /// interquartile spread was 1.5%. A threshold that swings by 5x on
    /// re-measurement cannot gate a decision. p5–p95 covers 90% of samples and
    /// is stable across repeats, which is the property a threshold needs.
    pub fn robust_band_pct(&self) -> f64 {
        let med = self.median_ms();
        if med <= 0.0 {
            return f64::NAN;
        }
        (self.percentile_ms(95.0) - self.percentile_ms(5.0)) / 2.0 / med * 100.0
    }

    /// Interquartile spread as a percentage of the median — the typical case,
    /// reported beside the band so a wide band driven by two outliers is
    /// visibly distinguishable from a genuinely noisy instrument.
    pub fn iqr_pct(&self) -> f64 {
        let med = self.median_ms();
        if med <= 0.0 {
            return f64::NAN;
        }
        (self.percentile_ms(75.0) - self.percentile_ms(25.0)) / med * 100.0
    }

    /// Worst-case peak-to-peak band. Kept for visibility, never for decisions.
    pub fn peak_band_pct(&self) -> f64 {
        let med = self.median_ms();
        if med <= 0.0 {
            return f64::NAN;
        }
        (self.max_ms() - self.min_ms()) / 2.0 / med * 100.0
    }

    /// Percentage difference of this set against a baseline. Negative means
    /// this configuration is faster.
    pub fn delta_pct_against(&self, baseline: &TimingSamples) -> f64 {
        let b = baseline.median_ms();
        if b <= 0.0 {
            return f64::NAN;
        }
        (self.median_ms() - b) / b * 100.0
    }

    /// Whether a difference against `baseline` is large enough to be a result
    /// rather than an artefact.
    ///
    /// The comparison uses the *wider* of the two bands, deliberately. Using
    /// this set's own band would let a suspiciously quiet run manufacture
    /// significance against a noisy one.
    pub fn beats(&self, baseline: &TimingSamples) -> Significance {
        let gap = self.delta_pct_against(baseline);
        let band = self.robust_band_pct().max(baseline.robust_band_pct());
        if !gap.is_finite() || !band.is_finite() {
            Significance::Unknown
        } else if gap < -band {
            Significance::Faster(-gap)
        } else if gap > band {
            Significance::Slower(gap)
        } else {
            Significance::InsideBand
        }
    }
}

/// The verdict on one comparison. `InsideBand` is deliberately not called
/// "equal" — the two may well differ, but this instrument did not show it,
/// and recording that distinction is the difference between a measurement and
/// a claim.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Significance {
    Faster(f64),
    Slower(f64),
    InsideBand,
    Unknown,
}

impl Significance {
    pub fn describe(&self) -> String {
        match self {
            Significance::Faster(p) => format!("faster by {p:.2}%"),
            Significance::Slower(p) => format!("slower by {p:.2}%"),
            Significance::InsideBand => "inside the band — unmeasured".into(),
            Significance::Unknown => "no data".into(),
        }
    }
}
