//! The wobble that makes a simulated training curve look like a training curve.
//!
//! **What is measured and what is not.** Each arm carries a `noise_band_pct` in the
//! bundled data file: half the p5-p95 spread of the samples the bench actually took.
//! That number is evidence. The particular sequence of ups and downs drawn here is
//! not: it is deterministic value noise, scaled so it lives inside the measured band.
//! The band is the claim; the jiggle is illustration of the claim. Every label in the
//! app that touches these numbers says so, and `provenance.noise_note` in the data
//! file carries the same sentence to anyone reading the data instead of the code.
//!
//! **Why a hash instead of a random number generator.** The app has to be verifiable
//! headlessly, which means two runs of `--headless` on the same architecture must
//! print the same digits. A generator with state cannot promise that once a chart
//! starts sampling at whatever resolution the window happens to be, because the
//! sequence would then depend on how many times it was asked. Hashing `(arm, step)`
//! makes the wobble a *function* of the step: any caller, at any sample spacing, in
//! any order, gets the same value. That is the same discipline the flame runs on, so
//! this module borrows the flame's `value_noise` rather than growing a second hash
//! beside it.
//!
//! **Two frequencies, two jobs.** Per-step latency is nearly uncorrelated between
//! neighbouring steps, so [`per_step_noise`] is dominated by a fast octave. Cumulative
//! time is the running sum of those, and a sum wanders slowly, so
//! [`cumulative_wobble_seconds`] uses periods two orders of magnitude longer.

use crate::flame::sample_flame_noise::value_noise;

/// Turns the flame's `[0, 1)` value noise into a signed `[-1, 1)` one.
fn signed(x: f64, lane: f64) -> f64 {
    2.0 * f64::from(value_noise(x, 0.0, lane)) - 1.0
}

/// Weighted octaves of value noise, in `[-1, 1]`. The weights sum to one, so the
/// result cannot escape the interval however many octaves are listed.
fn fractal(lane: f64, step: f64, octaves: &[(f64, f64)]) -> f64 {
    let total: f64 = octaves.iter().map(|(_, w)| w).sum();
    octaves
        .iter()
        .map(|(period, weight)| signed(step / period, lane) * weight)
        .sum::<f64>()
        / total
}

/// How much this step's latency deviates from the arm's rate, as a fraction of the
/// measured band. Result is in `[-1, 1]`.
///
/// The three octaves are a step-to-step jitter, a slow drift and a slower one. Real
/// step times behave like that: mostly independent frame to frame, with a thermal
/// tide underneath that shows up over hundreds of steps.
pub fn per_step_noise(lane: f64, step: f64) -> f64 {
    fractal(lane, step, &[(2.0, 0.55), (7.0, 0.28), (23.0, 0.17)])
}

/// Milliseconds this step cost, given the arm's exact rate and its measured band.
pub fn noisy_step_ms(exact_ms: f64, band_pct: f64, lane: f64, step: f64) -> f64 {
    exact_ms * (1.0 + band_pct / 100.0 * per_step_noise(lane, step))
}

/// The longest run the wobble's envelope keeps growing over.
///
/// Cumulative deviation is a random walk, so its natural envelope is proportional to
/// the square root of the step count, and the square root of forever is forever. The
/// run here has no step cap, so an uncapped envelope would eventually grow past the
/// selection fee, and a jagged line would cross a line the arithmetic says it can
/// never cross. That would not be a cosmetic bug: three of the four architectures
/// have no crossover at all, and the whole honest half of this project's claim is
/// that Blaze stays behind the lucky guess by exactly the fee, forever.
///
/// Fifty thousand steps holds the worst case comfortably. The residual MLP is the
/// tightest: a 97.3 ms rate at a 1.64% band gives a per-step deviation of 1.60 ms, so
/// the envelope tops out at 1.60 ms x sqrt(50000) = 0.357 s on each of two arms,
/// against a selection fee of about 1.5 s. `the_wobble_can_never_manufacture_a_win`
/// re-derives that from the data file rather than trusting this paragraph.
const ENVELOPE_STEP_CAP: f64 = 50_000.0;

/// Seconds to add to an arm's exact cumulative time so the line reads as a walk
/// rather than a ruler.
///
/// `rate_ms` is the arm's typical per-step cost and `band_pct` its measured spread,
/// so `rate * band` is the standard deviation of one step. A walk of `n` such steps
/// deviates by about that times the square root of `n`, which is where the envelope
/// comes from: it is the arithmetic of the thing being drawn, not an amplitude picked
/// because it looked right.
pub fn cumulative_wobble_seconds(rate_ms: f64, band_pct: f64, lane: f64, step: f64) -> f64 {
    if step <= 0.0 {
        // Every arm starts at exactly zero. A chart whose lines begin at different
        // heights would be reporting time spent before the run began.
        return 0.0;
    }
    let per_step_sd_seconds = rate_ms / 1000.0 * band_pct / 100.0;
    let envelope = per_step_sd_seconds * step.min(ENVELOPE_STEP_CAP).sqrt();
    // Slow periods: this is the integral of the per-step noise, and an integral is
    // smoother than what it integrates. Fast octaves here would draw a line that
    // vibrates rather than one that wanders.
    envelope * fractal(lane + 500.0, step, &[(37.0, 0.5), (130.0, 0.3), (410.0, 0.2)])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_noise_is_a_function_of_the_step_and_nothing_else() {
        // The property that makes headless output reproducible and testable. Asking
        // in a different order, or asking twice, must not change an answer.
        let forwards: Vec<f64> = (0..500).map(|s| per_step_noise(0.0, f64::from(s))).collect();
        let backwards: Vec<f64> = (0..500)
            .rev()
            .map(|s| per_step_noise(0.0, f64::from(s)))
            .collect();
        for (i, want) in forwards.iter().enumerate() {
            assert_eq!(
                *want,
                backwards[499 - i],
                "step {i} answered differently depending on when it was asked"
            );
            assert_eq!(*want, per_step_noise(0.0, i as f64), "step {i} is not stable");
        }
    }

    #[test]
    fn the_noise_never_escapes_its_band() {
        // A wobble outside the band would be the app claiming more variability than
        // the machine showed, which is the one thing this module must not do.
        for lane in [0.0, 1000.0, 2000.0] {
            for step in 0..20_000 {
                let n = per_step_noise(lane, f64::from(step));
                assert!(
                    (-1.0..=1.0).contains(&n),
                    "per-step noise reached {n} at step {step} on lane {lane}"
                );
            }
        }
    }

    #[test]
    fn the_noise_actually_moves_rather_than_sitting_near_the_middle() {
        // A fractal sum of bounded octaves can average itself into a flat line, which
        // would pass the bound test above and draw the ruler this module exists to
        // replace. This is the test that the wobble is visible.
        let values: Vec<f64> = (0..2000).map(|s| per_step_noise(0.0, f64::from(s))).collect();
        let low = values.iter().cloned().fold(f64::INFINITY, f64::min);
        let high = values.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        assert!(low < -0.5, "the noise never went meaningfully low: {low}");
        assert!(high > 0.5, "the noise never went meaningfully high: {high}");
        // And it must change between neighbouring steps rather than plateauing.
        let jumps = values
            .windows(2)
            .filter(|w| (w[0] - w[1]).abs() > 0.1)
            .count();
        assert!(jumps > 500, "only {jumps} of 2000 steps moved appreciably");
    }

    #[test]
    fn a_zero_band_produces_a_perfectly_exact_line() {
        // The escape hatch: an architecture whose band was never measured can carry
        // zero and get the old ruler back, rather than an invented wobble.
        for step in [0.0, 1.0, 900.0, 500_000.0] {
            assert_eq!(noisy_step_ms(43.6, 0.0, 0.0, step), 43.6);
            assert_eq!(cumulative_wobble_seconds(43.6, 0.0, 0.0, step), 0.0);
        }
    }

    #[test]
    fn the_cumulative_envelope_stops_growing_and_stays_bounded_forever() {
        // The uncapped version of this function grows without limit, and the run has
        // no step cap, so this is the assertion that stands between the decoration
        // and a false claim. See ENVELOPE_STEP_CAP.
        let ceiling = 97.3 / 1000.0 * 1.64 / 100.0 * ENVELOPE_STEP_CAP.sqrt();
        for step in [1.0, 1e3, 1e5, 1e7, 1e9] {
            let w = cumulative_wobble_seconds(97.3, 1.64, 0.0, step);
            assert!(
                w.abs() <= ceiling + 1e-9,
                "at step {step} the wobble reached {w}, past the {ceiling} envelope"
            );
        }
    }

    #[test]
    fn every_arm_starts_at_exactly_zero_seconds() {
        for lane in [0.0, 1000.0, 2000.0] {
            assert_eq!(cumulative_wobble_seconds(43.6, 1.64, lane, 0.0), 0.0);
            assert_eq!(cumulative_wobble_seconds(43.6, 1.64, lane, -5.0), 0.0);
        }
    }

    #[test]
    fn the_three_arms_do_not_wobble_in_lockstep() {
        // Identical wobble on all three would read as a shared clock glitch rather
        // than as three machines each having their own bad luck.
        let a: Vec<f64> = (0..400).map(|s| per_step_noise(0.0, f64::from(s))).collect();
        let b: Vec<f64> = (0..400).map(|s| per_step_noise(1000.0, f64::from(s))).collect();
        let agreements = a.iter().zip(&b).filter(|(x, y)| (*x - *y).abs() < 1e-9).count();
        assert!(agreements < 20, "{agreements} of 400 steps wobbled identically");
    }
}
