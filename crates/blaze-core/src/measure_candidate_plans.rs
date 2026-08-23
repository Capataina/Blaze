//! Timing the survivors.
//!
//! This module is the one part of the planner that must not drift. Numbers
//! taken under a different protocol cannot be compared with numbers taken under
//! this one, so it changes with the same care as a public API.
//!
//! Three rules it enforces, each of which produces a confident wrong number
//! rather than an obvious failure when skipped:
//!
//! 1. **Synchronise before stopping the clock.** Fusion backends buffer
//!    operations to build their optimisations, and GPU execution is
//!    asynchronous on top of that. A timer closed without both measures how
//!    fast the host enqueues work — about a thousand times faster than the
//!    work.
//! 2. **Warm up.** The first iterations pay kernel compilation and autotune
//!    cache fill, both enormous next to a steady-state pass.
//! 3. **Interleave, and rotate the order.** Measuring `A×100` then `B×100` on a
//!    laptop measures the thermal curve: whichever runs second is punished by
//!    heat the first generated, and on sustained GPU load that penalty is
//!    comfortably larger than the effects being hunted.
//!
//! Rotation is used rather than a shuffle because it is deterministic, and a
//! deterministic order is one fewer thing that differs when a surprising result
//! has to be reproduced.

use crate::summarise_timing_samples::TimingSamples;
use crate::verify_plan_equivalence::{VerificationResult, VerifiedCandidate};
use crate::{SelectionBudget, WorkloadRunner};
use std::time::{Duration, Instant};

/// A candidate that has been confirmed distinct, verified equivalent, and timed.
#[derive(Debug, Clone)]
pub struct TimedCandidate {
    pub verified: VerifiedCandidate,
    pub samples: TimingSamples,
}

#[derive(Debug, Clone, Default)]
pub struct MeasurementResult {
    pub timed: Vec<TimedCandidate>,
    pub rejected: Vec<VerifiedCandidate>,
    pub duplicates: Vec<crate::confirm_plan_changed::DuplicateCandidate>,
}

/// Time one iteration, with the device genuinely finished before the clock stops.
#[inline]
fn time_one<R: WorkloadRunner>(runner: &mut R) -> Duration {
    let start = Instant::now();
    runner.run_once();
    runner.sync();
    start.elapsed()
}

/// Discard iterations until compilation and autotune warming are paid for.
pub fn warm_up<R: WorkloadRunner>(runner: &mut R, iterations: usize) {
    for _ in 0..iterations {
        let _ = time_one(runner);
    }
}

/// Measure every accepted candidate, interleaved across rounds.
///
/// The interleaving is per *round* rather than per sample. Switching a plan is
/// not free — it invalidates the plan cache and forces a re-exploration — so
/// alternating on every single sample would measure re-exploration as much as
/// execution. A round of samples per candidate, with the order rotated between
/// rounds, spreads thermal drift evenly while paying the switch cost once per
/// candidate per round.
pub fn measure_all<R: WorkloadRunner>(
    runner: &mut R,
    verification: &VerificationResult,
    budget: &SelectionBudget,
) -> MeasurementResult {
    let accepted = &verification.accepted;
    let mut collected: Vec<Vec<Duration>> = vec![Vec::new(); accepted.len()];

    // Pilot: one timed iteration on the baseline, used to derive how many
    // warm-up and sample iterations the target durations actually buy. Fixed
    // counts would give a 0.2 ms workload and a 120 ms one wildly different
    // statistical power and wildly different wall-clock, which is exactly what
    // makes a sweep across architectures incomparable.
    //
    // Taken on the baseline rather than per candidate on purpose: a candidate
    // that happens to be slow would otherwise be granted fewer samples for
    // being slow, which is a bias in favour of whichever plan is already
    // winning.
    let pilot = if let Some(first) = accepted.first() {
        runner.apply(&first.confirmed.candidate);
        warm_up(runner, budget.min_warmup);
        time_one(runner)
    } else {
        Duration::from_millis(1)
    };
    let (warmup_iters, sample_iters) = budget.iterations_for(pilot);

    for round in 0..budget.rounds {
        for offset in 0..accepted.len() {
            // Rotate so no candidate permanently owns the coldest slot of a
            // round, which would otherwise hand it a systematic advantage.
            let i = (round + offset) % accepted.len();
            let entry = &accepted[i];

            runner.apply(&entry.confirmed.candidate);
            warm_up(runner, warmup_iters);

            for _ in 0..sample_iters {
                let d = time_one(runner);
                collected[i].push(d);
            }
        }
    }

    let timed = accepted
        .iter()
        .zip(collected)
        .map(|(verified, durations)| TimedCandidate {
            verified: verified.clone(),
            samples: TimingSamples::new(
                format!("candidate-{}", verified.confirmed.candidate.id),
                durations,
            ),
        })
        .collect();

    MeasurementResult {
        timed,
        rejected: verification.rejected.clone(),
        duplicates: verification.duplicates.clone(),
    }
}
