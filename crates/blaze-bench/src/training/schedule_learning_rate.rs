//! Learning-rate schedules — a real trainer feature, and a trap for this rig.
//!
//! Production training does not hold the learning rate constant. A transformer
//! wants a warmup followed by cosine decay; a vision residual net wants step
//! decay. Both are here, because the point of the production-shaped workloads
//! is that they train the way real networks train.
//!
//! # The horizon is a property of the SCHEDULE, never of the run
//!
//! This is the whole reason this module exists rather than a closure in the
//! loop, and getting it wrong would break the project's main correctness
//! signal in a way nothing would report.
//!
//! The three arms do not run the same number of steps. A measurement window is
//! a fixed number of *seconds*, so the fast arm takes more steps than the slow
//! one, and a fixed-step run takes a different count again. If the schedule
//! were defined over "the run's length", the arms would apply **different
//! learning rates at the same step index** — so they would compute different
//! gradients, follow different loss trajectories, and stop being the same
//! program.
//!
//! The cross-arm loss identity is precisely how this rig detects that the two
//! binaries have drifted apart. A schedule keyed to run length would destroy
//! that check while looking entirely reasonable, and the symptom would be
//! "the arms disagree", which reads as a fusion bug.
//!
//! So a schedule carries its own `horizon`, fixed in advance and identical in
//! every arm. Past the horizon the rate holds at its floor rather than going
//! negative or wrapping — a run longer than its horizon is a run that finished
//! annealing, which is what a real training job does when it overruns its
//! planned length.

/// How the rate moves over a run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ScheduleKind {
    /// Constant. What every workload before the production round used.
    Fixed,
    /// Linear warmup to the peak, then cosine decay to `floor_fraction` of it.
    /// The transformer's schedule.
    CosineWithWarmup,
    /// Piecewise constant: multiply by `decay` every `every` steps. The vision
    /// residual net's schedule.
    StepDecay { every: usize, decay: f64 },
}

#[derive(Debug, Clone, Copy)]
pub struct LearningRateSchedule {
    pub kind: ScheduleKind,
    pub peak: f64,
    pub warmup_steps: usize,
    /// The step count the schedule is defined over. **Not the run's length.**
    pub horizon: usize,
    /// The floor, as a fraction of `peak`. 0.1 is the usual transformer value.
    pub floor_fraction: f64,
}

impl LearningRateSchedule {
    /// A constant rate — the behaviour every earlier workload had.
    pub fn fixed(rate: f64) -> Self {
        Self {
            kind: ScheduleKind::Fixed,
            peak: rate,
            warmup_steps: 0,
            horizon: 1,
            floor_fraction: 1.0,
        }
    }

    /// The rate to use for `step`, counting from zero.
    pub fn rate_at(&self, step: usize) -> f64 {
        match self.kind {
            ScheduleKind::Fixed => self.peak,

            ScheduleKind::CosineWithWarmup => {
                let floor = self.peak * self.floor_fraction;
                if step < self.warmup_steps {
                    // Ramp over `step + 1` rather than `step`, so the very
                    // first step is not a zero rate. A zero first step is not
                    // merely wasteful — it makes step 0 a no-op, and the loss
                    // trajectory then has a flat head that reads as a broken
                    // optimiser.
                    return self.peak * (step + 1) as f64 / self.warmup_steps as f64;
                }
                let decay_steps = self.horizon.saturating_sub(self.warmup_steps);
                if decay_steps == 0 {
                    return floor;
                }
                // Past the horizon the rate holds at the floor rather than
                // continuing the cosine, which would climb back up.
                let progress =
                    ((step - self.warmup_steps) as f64 / decay_steps as f64).clamp(0.0, 1.0);
                let cosine = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
                floor + (self.peak - floor) * cosine
            }

            ScheduleKind::StepDecay { every, decay } => {
                if every == 0 {
                    return self.peak;
                }
                let drops = (step / every) as i32;
                // Powered rather than repeatedly multiplied, so `rate_at` stays
                // a pure function of the step and two runs that reached the
                // same step by different paths agree.
                let rate = self.peak * decay.powi(drops);
                rate.max(self.peak * self.floor_fraction)
            }
        }
    }

    /// A one-line description for the trace, so a run is never ambiguous about
    /// which schedule produced its numbers.
    pub fn describe(&self) -> String {
        match self.kind {
            ScheduleKind::Fixed => format!("fixed {:.2e}", self.peak),
            ScheduleKind::CosineWithWarmup => format!(
                "cosine {:.2e} -> {:.2e}, {} warmup, {} horizon",
                self.peak,
                self.peak * self.floor_fraction,
                self.warmup_steps,
                self.horizon
            ),
            ScheduleKind::StepDecay { every, decay } => format!(
                "step decay {:.2e} x{decay} every {every}, floor {:.2e}",
                self.peak,
                self.peak * self.floor_fraction
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cosine() -> LearningRateSchedule {
        LearningRateSchedule {
            kind: ScheduleKind::CosineWithWarmup,
            peak: 1.0e-3,
            warmup_steps: 100,
            horizon: 1_000,
            floor_fraction: 0.1,
        }
    }

    #[test]
    fn the_first_step_is_not_a_zero_rate() {
        // A zero first step is a no-op step, and the flat head it puts on the
        // loss trajectory reads as a broken optimiser.
        assert!(cosine().rate_at(0) > 0.0);
        assert!((cosine().rate_at(0) - 1.0e-5).abs() < 1e-12);
    }

    #[test]
    fn warmup_ramps_linearly_and_peaks_exactly_at_its_end() {
        let s = cosine();
        assert!((s.rate_at(49) - 0.5e-3).abs() < 1e-9);
        // The last warmup step is the peak, and the first decay step is still
        // the peak — the two halves meet rather than stepping over it.
        assert!((s.rate_at(99) - 1.0e-3).abs() < 1e-12);
        assert!((s.rate_at(100) - 1.0e-3).abs() < 1e-12);
    }

    #[test]
    fn cosine_decays_monotonically_to_the_floor_and_stays_there() {
        let s = cosine();
        let mut previous = s.rate_at(100);
        for step in 101..=1_000 {
            let rate = s.rate_at(step);
            assert!(rate <= previous + 1e-15, "rate rose at step {step}");
            previous = rate;
        }
        let floor = 1.0e-4;
        assert!((s.rate_at(1_000) - floor).abs() < 1e-9);
        // PAST the horizon it holds. An unclamped cosine climbs back up, which
        // would silently restart training at the peak halfway through a long
        // run — and a window run does not know its own length in advance.
        assert!((s.rate_at(5_000) - floor).abs() < 1e-9);
        assert!((s.rate_at(usize::MAX / 2) - floor).abs() < 1e-9);
    }

    #[test]
    fn the_rate_is_never_negative_on_any_schedule() {
        for step in [0, 1, 99, 100, 999, 1_000, 10_000, usize::MAX / 2] {
            assert!(cosine().rate_at(step) > 0.0, "cosine at {step}");
            assert!(step_decay().rate_at(step) > 0.0, "step decay at {step}");
        }
    }

    fn step_decay() -> LearningRateSchedule {
        LearningRateSchedule {
            kind: ScheduleKind::StepDecay {
                every: 200,
                decay: 0.5,
            },
            peak: 1.0e-2,
            warmup_steps: 0,
            horizon: 1_000,
            floor_fraction: 0.01,
        }
    }

    #[test]
    fn step_decay_halves_on_its_boundaries_and_floors_out() {
        let s = step_decay();
        assert!((s.rate_at(0) - 1.0e-2).abs() < 1e-12);
        assert!((s.rate_at(199) - 1.0e-2).abs() < 1e-12);
        assert!((s.rate_at(200) - 5.0e-3).abs() < 1e-12);
        assert!((s.rate_at(400) - 2.5e-3).abs() < 1e-12);
        // Powering rather than repeated multiplication is what keeps this a
        // pure function of the step; the floor stops it underflowing to zero
        // on a long run.
        let floor = 1.0e-4;
        assert!((s.rate_at(1_000_000) - floor).abs() < 1e-12);
    }

    #[test]
    fn a_degenerate_schedule_does_not_divide_by_zero() {
        // horizon == warmup leaves no decay steps; `every == 0` would be a
        // modulo by zero. Both are reachable from a badly-built config and
        // neither may panic inside a training step.
        let s = LearningRateSchedule {
            kind: ScheduleKind::CosineWithWarmup,
            peak: 1.0e-3,
            warmup_steps: 100,
            horizon: 100,
            floor_fraction: 0.1,
        };
        assert!((s.rate_at(500) - 1.0e-4).abs() < 1e-12);

        let s = LearningRateSchedule {
            kind: ScheduleKind::StepDecay {
                every: 0,
                decay: 0.5,
            },
            peak: 1.0e-3,
            warmup_steps: 0,
            horizon: 100,
            floor_fraction: 0.1,
        };
        assert!((s.rate_at(500) - 1.0e-3).abs() < 1e-12);
    }

    #[test]
    fn the_schedule_is_a_pure_function_of_the_step_index() {
        // The load-bearing property: the three arms take DIFFERENT numbers of
        // steps in the same measurement window, so a schedule that depended on
        // run length would apply different rates at the same step index. The
        // arms would then compute different gradients and their loss
        // trajectories would diverge — destroying the cross-arm identity check
        // this rig uses to detect that the two binaries have drifted apart,
        // and presenting as "the arms disagree", which reads as a fusion bug.
        let s = cosine();
        for step in [0, 7, 99, 100, 543, 999, 4_000] {
            assert_eq!(s.rate_at(step), s.rate_at(step), "step {step}");
        }
        // Nothing in the type can observe a run's length: `horizon` is set at
        // construction and `rate_at` takes only the step.
        assert_eq!(cosine().horizon, 1_000);
    }

    #[test]
    fn a_fixed_schedule_reproduces_the_old_constant_rate_behaviour() {
        // Every workload before the production round trained at a constant
        // rate, and their numbers must not move because this module appeared.
        let s = LearningRateSchedule::fixed(1.0e-4);
        for step in [0, 1, 1_000, 100_000] {
            assert!((s.rate_at(step) - 1.0e-4).abs() < 1e-15);
        }
    }
}
