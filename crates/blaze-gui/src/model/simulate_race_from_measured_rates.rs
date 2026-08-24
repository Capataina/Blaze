//! The simulator. Every number the app shows is computed here, as arithmetic over
//! the bundled measured rates. Nothing in this file allocates a tensor, touches a
//! GPU, or knows that egui exists.
//!
//! Two properties are load-bearing and are what the tests at the bottom defend.
//!
//! **It stores no time series.** Each arm's cumulative time is a closed-form
//! piecewise-linear function of the step, so a chart evaluates it across whatever
//! domain is on screen and the run can go on forever without the model growing.
//! The only mutable state a caller keeps is the current step.
//!
//! **The GUI and the headless pilot call the same functions.** The fork between
//! "draw it" and "print it" happens after every number exists, which is what makes
//! `--headless` a real check on what a viewer sees rather than a parallel
//! implementation that can drift.

use crate::theme::design_tokens::{GLYPH_CROSSOVER, GLYPH_CULL, GLYPH_SETTLED, GLYPH_TRYING};
use crate::model::load_measured_rates::Architecture;

/// One racing column.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Arm {
    /// The framework fusing everything, which is what Burn ships.
    StockFull,
    /// Fusion switched off entirely, the other setting a user can pick.
    StockNone,
    /// The adaptive planner: warms, samples candidates, commits to the winner.
    Blaze,
}

impl Arm {
    pub const ALL: [Arm; 3] = [Arm::StockFull, Arm::StockNone, Arm::Blaze];

    /// Stable machine-readable name, used in JSONL output and nowhere in the UI.
    pub fn key(self) -> &'static str {
        match self {
            Arm::StockFull => "stock_full",
            Arm::StockNone => "stock_none",
            Arm::Blaze => "blaze",
        }
    }

    /// The column heading a viewer reads.
    pub fn title(self) -> &'static str {
        match self {
            Arm::StockFull => "STOCK · FULL FUSION",
            Arm::StockNone => "STOCK · NO FUSION",
            Arm::Blaze => "BLAZE · ADAPTIVE",
        }
    }

    pub fn badge(self) -> &'static str {
        match self {
            Arm::StockFull => "what Burn ships",
            Arm::StockNone => "the other setting",
            Arm::Blaze => "measures, then commits",
        }
    }

    /// Distinguishes the noise stream per arm so the three arms do not wobble in
    /// lockstep, which would read as one shared clock glitch rather than as three
    /// machines each having their own luck.
    fn noise_lane(self) -> f64 {
        match self {
            Arm::StockFull => 0.0,
            Arm::StockNone => 1000.0,
            Arm::Blaze => 2000.0,
        }
    }
}

/// What phase the adaptive arm is in at a given step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlannerPhase {
    /// Waiting for the silicon to warm. No candidate is judged cold.
    Warming,
    /// Rotating through candidate partitions on real training steps.
    Sampling,
    /// Committed to the winner; paying the settled rate from here on.
    Settled,
}

/// Renders a partition as bracket groups of ASCII "o"s: nine operations cut at
/// {2, 5} become `[oo][ooo][oooo]`. The owner's requested notation, verbatim: the
/// log should show WHAT the planner is trying, not which cut indices it vetoed.
/// ASCII on purpose - every face in the bundle carries it, so the glyph guard has
/// nothing to say.
pub fn partition_brackets(op_count: usize, cuts: &[usize]) -> String {
    let op_count = op_count.max(1);
    let mut out = String::new();
    let mut start = 0usize;
    let mut boundaries: Vec<usize> = cuts.iter().copied().filter(|c| *c < op_count).collect();
    boundaries.sort_unstable();
    boundaries.dedup();
    for cut in boundaries.into_iter().chain(std::iter::once(op_count)) {
        if cut > start {
            out.push('[');
            out.push_str(&"o".repeat(cut - start));
            out.push(']');
            start = cut;
        }
    }
    out
}

/// A line the planner narrates into its log pane.
#[derive(Debug, Clone, PartialEq)]
pub struct PlannerEvent {
    pub step: u64,
    pub kind: PlannerEventKind,
    pub text: String,
    /// The cut set a CandidateSwitch or Settled event is about, carried structurally
    /// so the plan strip never parses it back out of the rendered text. That parse
    /// was a recorded defect: the strip broke the moment the narration's format
    /// changed, which is exactly what a rendered string invites.
    pub cuts: Option<Vec<usize>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlannerEventKind {
    WarmConverged,
    PilotCull,
    CandidateSwitch,
    Settled,
    CrossoverRepaid,
}

impl PlannerEventKind {
    pub fn key(self) -> &'static str {
        match self {
            PlannerEventKind::WarmConverged => "warm_converged",
            PlannerEventKind::PilotCull => "pilot_cull",
            PlannerEventKind::CandidateSwitch => "candidate_switch",
            PlannerEventKind::Settled => "settled",
            PlannerEventKind::CrossoverRepaid => "crossover_repaid",
        }
    }

    /// Whether the line is a milestone worth highlighting rather than routine narration.
    pub fn is_milestone(self) -> bool {
        matches!(
            self,
            PlannerEventKind::Settled | PlannerEventKind::CrossoverRepaid
        )
    }
}

/// One rendered trainer log line. The numbers are decorated with jitter so the pane
/// reads like real stdout; the clocks and charts never use these.
#[derive(Debug, Clone, PartialEq)]
pub struct TrainerLogLine {
    pub step: u64,
    pub step_ms: f64,
    pub loss: f64,
    pub accuracy: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
}

impl TrainerLogLine {
    /// Fixed-width so the three panes align column for column, which is most of
    /// what makes the identical loss across arms visible at a glance.
    pub fn render(&self) -> String {
        // Separated with interpuncts rather than run together: the owner's verdict on
        // the first cut was that the pane read as cramped soup. Same columns - they
        // are the ones the design asked for - at a rhythm a scrolling eye can parse.
        format!(
            "{:>5}  {:>6.1} ms \u{b7} loss {:.3} \u{b7} acc {:.1} \u{b7} p95 {:.1} \u{b7} p99 {:.1}",
            self.step, self.step_ms, self.loss, self.accuracy, self.p95_ms, self.p99_ms
        )
    }
}

/// How often a log line is emitted, in steps. Shared by the GUI pane and the
/// headless sample stream so the two describe the same run at the same cadence.
pub const LOG_EVERY_STEPS: u64 = 8;

/// The race, derived from one architecture's measured rates.
pub struct RaceModel {
    arch: Architecture,
    events: Vec<PlannerEvent>,
}

impl RaceModel {
    pub fn new(arch: Architecture) -> Self {
        let mut model = Self {
            arch,
            events: Vec::new(),
        };
        model.events = model.build_event_timeline();
        model
    }

    pub fn architecture(&self) -> &Architecture {
        &self.arch
    }

    /// Milliseconds a single step costs on this arm at this point in the run.
    pub fn step_ms(&self, arm: Arm, step: f64) -> f64 {
        match arm {
            Arm::StockFull => self.arch.stock_full_ms,
            Arm::StockNone => self.arch.stock_none_ms,
            Arm::Blaze => match self.planner_phase(step) {
                // The warm-up runs on the framework's own plan, so it costs what
                // the framework costs. Blaze is not behind yet at this point.
                PlannerPhase::Warming => self.arch.stock_full_ms,
                PlannerPhase::Sampling => self.arch.blaze.sampling_avg_ms,
                PlannerPhase::Settled => self.arch.blaze.settled_ms,
            },
        }
    }

    pub fn planner_phase(&self, step: f64) -> PlannerPhase {
        let warm = self.arch.blaze.warm_end_step as f64;
        let settle = self.arch.blaze.settle_step as f64;
        if step <= warm {
            PlannerPhase::Warming
        } else if step <= settle {
            PlannerPhase::Sampling
        } else {
            PlannerPhase::Settled
        }
    }

    /// Total wall-clock seconds this arm has spent after `step` steps.
    ///
    /// Piecewise linear with two knots for the adaptive arm and none for the stock
    /// arms. Continuous at both knots by construction, which the tests check
    /// rather than assume: a discontinuity here would put a step in the chart that
    /// no measurement supports.
    pub fn cumulative_seconds(&self, arm: Arm, step: f64) -> f64 {
        let step = step.max(0.0);
        match arm {
            Arm::StockFull => step * self.arch.stock_full_ms / 1000.0,
            Arm::StockNone => step * self.arch.stock_none_ms / 1000.0,
            Arm::Blaze => {
                let b = &self.arch.blaze;
                let warm = b.warm_end_step as f64;
                let settle = b.settle_step as f64;
                let ms = if step <= warm {
                    step * self.arch.stock_full_ms
                } else if step <= settle {
                    warm * self.arch.stock_full_ms + (step - warm) * b.sampling_avg_ms
                } else {
                    warm * self.arch.stock_full_ms
                        + (settle - warm) * b.sampling_avg_ms
                        + (step - settle) * b.settled_ms
                };
                ms / 1000.0
            }
        }
    }

    /// The measured run-to-run spread of this arm, as a percentage. Half the p5-p95
    /// spread of the bench's own samples; see the data file's `noise_note` for which
    /// of these were measured on the workload in question and which were substituted.
    pub fn noise_band_pct(&self, arm: Arm) -> f64 {
        let b = &self.arch.noise_band_pct;
        match arm {
            Arm::StockFull => b.stock_full,
            Arm::StockNone => b.stock_none,
            Arm::Blaze => b.blaze,
        }
    }

    /// What this step actually cost, band-scaled noise included.
    ///
    /// A real training step does not cost the same milliseconds every time, and a
    /// chart drawn from [`step_ms`](Self::step_ms) alone claims that it does: the
    /// slope is identical at every point, which is exactly the flatness a viewer
    /// notices as fake. This is the number to draw. [`step_ms`](Self::step_ms) stays
    /// the number to reason with.
    pub fn noisy_step_ms(&self, arm: Arm, step: f64) -> f64 {
        crate::model::sample_step_time_noise::noisy_step_ms(
            self.step_ms(arm, step),
            self.noise_band_pct(arm),
            arm.noise_lane(),
            step,
        )
    }

    /// Cumulative seconds with the walk's own wander added.
    ///
    /// Charts draw this; clocks, crossovers, fees and verdicts all use the exact
    /// [`cumulative_seconds`](Self::cumulative_seconds). The split is deliberate and
    /// is the honesty line in this file: a number a viewer could quote back is exact,
    /// and only the shape of the line is decorated.
    pub fn noisy_cumulative_seconds(&self, arm: Arm, step: f64) -> f64 {
        self.cumulative_seconds(arm, step)
            + crate::model::sample_step_time_noise::cumulative_wobble_seconds(
                self.rate_ms(arm),
                self.noise_band_pct(arm),
                arm.noise_lane(),
                step.max(0.0),
            )
    }

    /// Seconds Blaze is ahead of the best stock setting, as the noisy lines show it.
    /// The difference of two walks, so it wanders roughly twice as much as either.
    pub fn noisy_advantage_seconds(&self, step: f64) -> f64 {
        self.noisy_cumulative_seconds(self.best_stock_arm(), step)
            - self.noisy_cumulative_seconds(Arm::Blaze, step)
    }

    /// The stock setting a lucky user would have guessed: whichever is faster.
    /// A fixed arm rather than a per-step minimum, because the stock rates are
    /// constant and naming the arm lets the chart label it honestly.
    pub fn best_stock_arm(&self) -> Arm {
        if self.arch.stock_full_ms <= self.arch.stock_none_ms {
            Arm::StockFull
        } else {
            Arm::StockNone
        }
    }

    pub fn rate_ms(&self, arm: Arm) -> f64 {
        match arm {
            Arm::StockFull => self.arch.stock_full_ms,
            Arm::StockNone => self.arch.stock_none_ms,
            Arm::Blaze => self.arch.blaze.settled_ms,
        }
    }

    /// What selection cost, in seconds, measured against one stock arm at the moment
    /// the planner commits. This is the whole debt Blaze has to repay.
    pub fn selection_fee_seconds_vs(&self, arm: Arm) -> f64 {
        let settle = self.arch.blaze.settle_step as f64;
        self.cumulative_seconds(Arm::Blaze, settle) - self.cumulative_seconds(arm, settle)
    }

    pub fn selection_fee_seconds(&self) -> f64 {
        self.selection_fee_seconds_vs(self.best_stock_arm())
    }

    /// The step at which Blaze's cumulative time crosses this stock arm's.
    ///
    /// `None` when the settled rate does not actually beat that arm's rate, which is
    /// the case on three of the four measured architectures: there the planner
    /// correctly picks the same plan the lucky guess would have picked, matches its
    /// rate exactly, and therefore stays behind by the fee forever. Returning a
    /// number there would be a division by roughly zero dressed up as a forecast.
    pub fn crossover_step_vs(&self, arm: Arm) -> Option<f64> {
        let rate_gain_ms = self.rate_ms(arm) - self.arch.blaze.settled_ms;
        if rate_gain_ms <= 1e-9 {
            return None;
        }
        let fee_ms = self.selection_fee_seconds_vs(arm) * 1000.0;
        if fee_ms <= 0.0 {
            // Already ahead at the moment of committing; nothing to repay.
            return Some(self.arch.blaze.settle_step as f64);
        }
        Some(self.arch.blaze.settle_step as f64 + fee_ms / rate_gain_ms)
    }

    pub fn crossover_step_vs_best_stock(&self) -> Option<f64> {
        self.crossover_step_vs(self.best_stock_arm())
    }

    /// Seconds Blaze is ahead of the best stock setting. Negative while the fee is
    /// still outstanding, which is the honest half of the story and is why the
    /// advantage chart draws below its zero line before it draws above it.
    pub fn advantage_seconds(&self, step: f64) -> f64 {
        self.cumulative_seconds(self.best_stock_arm(), step)
            - self.cumulative_seconds(Arm::Blaze, step)
    }

    /// How many milliseconds of advantage each further step adds once settled.
    /// Zero when Blaze merely matched the best stock plan.
    pub fn advantage_gain_ms_per_step(&self) -> f64 {
        (self.rate_ms(self.best_stock_arm()) - self.arch.blaze.settled_ms).max(0.0)
    }

    /// Whichever arm has spent the least time so far.
    pub fn leader(&self, step: f64) -> Arm {
        let mut best = Arm::StockFull;
        let mut best_t = f64::INFINITY;
        for arm in Arm::ALL {
            let t = self.cumulative_seconds(arm, step);
            if t < best_t {
                best_t = t;
                best = arm;
            }
        }
        best
    }

    // ── the trainer log ────────────────────────────────────────────────────────

    /// Training loss at this step. A function of the step and nothing else, so it
    /// is bit-identical across all three arms. That identity is the point rather
    /// than a shortcut: fusion changes how long a step takes, never what it computes.
    pub fn loss_at(&self, step: u64) -> f64 {
        let s = step as f64;
        2.31 * (-s / 520.0).exp() + 0.342 + 0.012 * (s / 37.0).sin()
    }

    /// Training accuracy at this step. Also a function of the step alone.
    pub fn accuracy_at(&self, step: u64) -> f64 {
        let s = step as f64;
        (31.0 + 66.0 * (1.0 - (-s / 430.0).exp())).min(97.4)
    }

    pub fn log_line(&self, arm: Arm, step: u64) -> TrainerLogLine {
        // This used to decorate the rate with a flat 1.8% wobble, a number nothing
        // measured. It now uses the arm's own recorded band, so the spread a viewer
        // reads in the log pane is the spread the bench saw, and the log agrees with
        // the charts because both call the same function.
        let jittered = self.noisy_step_ms(arm, step as f64);
        TrainerLogLine {
            step,
            step_ms: jittered,
            loss: self.loss_at(step),
            accuracy: self.accuracy_at(step),
            p95_ms: jittered * 1.028,
            p99_ms: jittered * 1.061,
        }
    }

    // ── planner narration ──────────────────────────────────────────────────────

    /// Every planner event of the run, in step order. Finite by construction: the
    /// last one is the crossover, and everything after settling is just arithmetic.
    pub fn events(&self) -> &[PlannerEvent] {
        &self.events
    }

    /// Events falling in the half-open interval `(after, upto]`, which is how a
    /// caller advancing the clock drains them exactly once each.
    pub fn events_between(&self, after: f64, upto: f64) -> Vec<PlannerEvent> {
        self.events()
            .iter()
            .filter(|e| {
                let s = e.step as f64;
                s > after && s <= upto
            })
            .cloned()
            .collect()
    }

    /// The step the pilot rotation finishes and full sampling windows begin.
    ///
    /// Scaled to the architecture rather than fixed at the mockup's 40 steps: the
    /// CNN settles at step 60, so a fixed pilot would have swallowed the entire
    /// sampling phase and the log would have narrated nothing.
    fn pilot_end_step(&self) -> u64 {
        let warm = self.arch.blaze.warm_end_step;
        let settle = self.arch.blaze.settle_step;
        let span = settle.saturating_sub(warm);
        warm + 40.min(span / 3)
    }

    fn build_event_timeline(&self) -> Vec<PlannerEvent> {
        const CUT_SETS: [&[usize]; 7] = [&[2], &[5], &[2, 5], &[4], &[7], &[4, 7], &[3]];
        let b = &self.arch.blaze;
        let mut events = Vec::new();

        events.push(PlannerEvent {
            step: b.warm_end_step,
            kind: PlannerEventKind::WarmConverged,
            text: format!(
                "── warm · windows converged · discovering {} cut points",
                self.arch.op_count.saturating_sub(1)
            ),
            cuts: None,
        });

        let pilot_end = self.pilot_end_step();
        let candidates = self.arch.op_count.max(2);
        events.push(PlannerEvent {
            step: pilot_end,
            kind: PlannerEventKind::PilotCull,
            text: format!(
                "{GLYPH_CULL} pilot done · 0 dropped (all within 50%) · {candidates} candidates go to rounds"
            ),
            cuts: None,
        });

        // Spread the candidate narration across whatever sampling window this
        // architecture actually has, instead of the mockup's hardcoded steps.
        let span = b.settle_step.saturating_sub(pilot_end);
        if span > 4 {
            let switches = ((span / 70).clamp(2, 5)) as usize;
            for i in 0..switches {
                let step = pilot_end + span * (i as u64 + 1) / (switches as u64 + 1);
                let cuts = CUT_SETS[i % CUT_SETS.len()];
                let round = if i * 2 < switches { 1 } else { 2 };
                let label = partition_brackets(self.arch.op_count, cuts);
                events.push(PlannerEvent {
                    step,
                    kind: PlannerEventKind::CandidateSwitch,
                    text: format!("{GLYPH_TRYING} trying {label} · round {round}"),
                    cuts: Some(cuts.to_vec()),
                });
            }
        }

        let settled_delta = {
            let best = self.rate_ms(self.best_stock_arm());
            (best - b.settled_ms) / best * 100.0
        };
        events.push(PlannerEvent {
            step: b.settle_step,
            kind: PlannerEventKind::Settled,
            text: format!(
                "{GLYPH_SETTLED} picked {} · {} · {}",
                partition_brackets(self.arch.op_count, &b.winning_cuts),
                b.winning_cut_label,
                crate::model::format_measurements::milliseconds_per_step(b.settled_ms)
            ),
            cuts: Some(b.winning_cuts.clone()),
        });
        events.push(PlannerEvent {
            step: b.settle_step,
            kind: PlannerEventKind::Settled,
            text: if settled_delta > 0.05 {
                format!(
                    "{GLYPH_SETTLED} output bit-identical to the framework's plan · {settled_delta:.1}% faster than either endpoint"
                )
            } else {
                format!("{GLYPH_SETTLED} output bit-identical · the framework's own plan was already the winner")
            },
            cuts: None,
        });

        if let Some(n) = self.crossover_step_vs_best_stock() {
            events.push(PlannerEvent {
                step: n.ceil() as u64,
                kind: PlannerEventKind::CrossoverRepaid,
                text: format!(
                    "{GLYPH_CROSSOVER} crossover · fee repaid at step {} · every step from here is profit",
                    n.ceil() as u64
                ),
                cuts: None,
            });
        }

        events.sort_by_key(|e| e.step);
        events
    }

    /// A plain-prose verdict for the run so far, in the register the lane uses.
    pub fn verdict_sentence(&self, step: f64) -> String {
        let adv = self.advantage_seconds(step);
        let best = self.best_stock_arm();
        let best_name = if best == Arm::StockFull {
            "full fusion"
        } else {
            "no fusion"
        };
        match self.crossover_step_vs_best_stock() {
            Some(n) if step < n => format!(
                "behind by {:.2} s, repaid at step {}. The fee buys a plan no setting of the framework can express.",
                -adv,
                n.ceil() as u64
            ),
            Some(_) => format!(
                "ahead by {:.2} s and gaining {:.1} ms every step.",
                adv,
                self.advantage_gain_ms_per_step()
            ),
            None => format!(
                "matched the best stock setting ({best_name}) and stays {:.2} s behind it, which is the selection fee and nothing else. Against a user who does not already know that setting, the A/B to find it costs more.",
                -adv
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::load_measured_rates::MeasuredRates;

    fn model(key: &str) -> RaceModel {
        let rates = MeasuredRates::load_embedded();
        RaceModel::new(
            rates
                .architecture(key)
                .expect("architecture in bundle")
                .clone(),
        )
    }

    #[test]
    fn cumulative_time_is_continuous_at_both_planner_knots() {
        for key in ["attention", "mlp1025", "chain", "cnn"] {
            let m = model(key);
            let b = &m.architecture().blaze;
            for knot in [b.warm_end_step as f64, b.settle_step as f64] {
                let before = m.cumulative_seconds(Arm::Blaze, knot - 1e-6);
                let after = m.cumulative_seconds(Arm::Blaze, knot + 1e-6);
                assert!(
                    (before - after).abs() < 1e-6,
                    "{key}: cumulative time jumps at step {knot}: {before} then {after}"
                );
            }
        }
    }

    #[test]
    fn cumulative_time_never_goes_backwards_on_any_arm() {
        for key in ["attention", "mlp1025", "chain", "cnn"] {
            let m = model(key);
            for arm in Arm::ALL {
                let mut previous = -1.0;
                let mut step = 0.0;
                while step <= 3000.0 {
                    let now = m.cumulative_seconds(arm, step);
                    assert!(now >= previous, "{key}/{:?} went backwards at {step}", arm);
                    previous = now;
                    step += 0.5;
                }
            }
        }
    }

    #[test]
    fn a_negative_step_is_clamped_rather_than_producing_negative_time() {
        let m = model("attention");
        for arm in Arm::ALL {
            assert_eq!(m.cumulative_seconds(arm, -50.0), 0.0);
        }
    }

    #[test]
    fn attention_crosses_over_where_the_fee_and_the_rate_gain_say_it_should() {
        let m = model("attention");
        // fee = 430 ms of sampling overhead; gain = 43.6 - 41.7 = 1.9 ms per step.
        let fee = m.selection_fee_seconds();
        assert!(
            (fee - 0.430).abs() < 1e-6,
            "fee was {fee} s, expected 0.430 s"
        );
        let n = m
            .crossover_step_vs_best_stock()
            .expect("attention does cross over");
        assert!(
            (n - 672.3).abs() < 0.5,
            "crossover was step {n}, expected about 672"
        );
        // And the definition holds: the two arms are level there.
        let a = m.cumulative_seconds(Arm::Blaze, n);
        let b = m.cumulative_seconds(m.best_stock_arm(), n);
        assert!(
            (a - b).abs() < 1e-6,
            "arms not level at the crossover: {a} vs {b}"
        );
    }

    #[test]
    fn the_other_three_architectures_have_no_crossover_and_do_not_fake_one() {
        // On these the planner picks the same plan the lucky guess would have, so it
        // matches the rate exactly and never repays the fee. A number here would be
        // a division by roughly zero presented as a forecast.
        for key in ["mlp1025", "chain", "cnn"] {
            let m = model(key);
            assert!(
                m.crossover_step_vs_best_stock().is_none(),
                "{key} claimed a crossover it cannot have"
            );
            assert_eq!(
                m.advantage_gain_ms_per_step(),
                0.0,
                "{key} claimed a per-step gain"
            );
            let late = m.advantage_seconds(100_000.0);
            let fee = m.selection_fee_seconds();
            assert!(
                (late + fee).abs() < 1e-6,
                "{key}: the gap should stay exactly the fee, was {late} against a fee of {fee}"
            );
        }
    }

    #[test]
    fn blaze_is_never_slower_than_the_best_stock_arm_once_settled() {
        for key in ["attention", "mlp1025", "chain", "cnn"] {
            let m = model(key);
            assert!(
                m.rate_ms(Arm::Blaze) <= m.rate_ms(m.best_stock_arm()) + 1e-9,
                "{key}"
            );
        }
    }

    #[test]
    fn loss_and_accuracy_are_identical_across_arms_because_fusion_changes_only_time() {
        let m = model("attention");
        for step in [0, 1, 7, 100, 446, 1999, 50_000] {
            let lines: Vec<_> = Arm::ALL.iter().map(|a| m.log_line(*a, step)).collect();
            for line in &lines[1..] {
                assert_eq!(line.loss, lines[0].loss, "loss diverged at step {step}");
                assert_eq!(
                    line.accuracy, lines[0].accuracy,
                    "accuracy diverged at step {step}"
                );
            }
            // The step times, by contrast, must genuinely differ.
            assert!(
                (lines[0].step_ms - lines[1].step_ms).abs() > 1e-9,
                "the two stock arms reported the same step time at {step}"
            );
        }
    }

    #[test]
    fn the_event_stream_is_deterministic_and_ordered() {
        let a = model("attention");
        let b = model("attention");
        assert_eq!(a.events(), b.events());
        assert!(a.events().windows(2).all(|w| w[0].step <= w[1].step));
        // Drained exactly once each: the half-open windows must partition the run.
        let mut drained = Vec::new();
        let mut cursor = 0.0;
        while cursor < 2000.0 {
            drained.extend(a.events_between(cursor, cursor + 8.0));
            cursor += 8.0;
        }
        assert_eq!(
            drained.len(),
            a.events().len(),
            "an event was dropped or double-counted"
        );
    }

    #[test]
    fn every_architecture_narrates_something_between_warming_and_settling() {
        // The CNN settles at step 60. A fixed 40-step pilot would have eaten the whole
        // window and left the log silent, which is the degenerate case this guards.
        for key in ["attention", "mlp1025", "chain", "cnn"] {
            let m = model(key);
            let b = &m.architecture().blaze;
            assert!(
                m.pilot_end_step() < b.settle_step,
                "{key}: the pilot does not finish before the planner settles"
            );
            let kinds: Vec<_> = m.events().iter().map(|e| e.kind).collect();
            for required in [
                PlannerEventKind::WarmConverged,
                PlannerEventKind::PilotCull,
                PlannerEventKind::Settled,
            ] {
                assert!(
                    kinds.contains(&required),
                    "{key} never narrates {:?}",
                    required
                );
            }
        }
    }

    #[test]
    fn the_leader_changes_hands_on_attention_exactly_at_the_crossover() {
        let m = model("attention");
        let n = m.crossover_step_vs_best_stock().unwrap();
        assert_ne!(
            m.leader(n - 5.0),
            Arm::Blaze,
            "blaze led before it had repaid the fee"
        );
        assert_eq!(
            m.leader(n + 5.0),
            Arm::Blaze,
            "blaze did not take the lead after crossing"
        );
    }

    #[test]
    fn a_logged_step_time_stays_inside_the_arms_measured_band() {
        // The log pane is where a viewer reads a per-step cost, so the spread it
        // shows has to be the spread the bench recorded rather than a decorative one.
        for key in ["attention", "mlp1025", "chain", "cnn"] {
            let m = model(key);
            for arm in Arm::ALL {
                let band = m.noise_band_pct(arm) / 100.0;
                for step in (0u64..3000).step_by(7) {
                    let exact = m.step_ms(arm, step as f64);
                    let shown = m.log_line(arm, step).step_ms;
                    let deviation = (shown - exact).abs() / exact;
                    assert!(
                        deviation <= band + 1e-12,
                        "{key}/{} at step {step} showed {shown:.4} against an exact {exact:.4}, a {:.3}% deviation past the {:.3}% band",
                        arm.key(),
                        deviation * 100.0,
                        band * 100.0
                    );
                }
            }
        }
    }

    #[test]
    fn the_wobble_can_never_manufacture_a_win_that_the_arithmetic_denies() {
        // The load-bearing one. On three of the four architectures the planner picks
        // the same plan a lucky guess would, matches its rate exactly, and therefore
        // stays behind by the selection fee forever: `crossover_step_vs_best_stock`
        // returns None precisely there. A cumulative wobble whose envelope kept
        // growing would eventually push the drawn Blaze line above the drawn stock
        // line, and the picture would be claiming something the record explicitly
        // disavows. The envelope is capped for this reason; this re-derives the
        // consequence from the data file rather than trusting the cap's comment.
        for key in ["mlp1025", "chain", "cnn"] {
            let m = model(key);
            assert!(
                m.crossover_step_vs_best_stock().is_none(),
                "{key} grew a crossover, so this test is now checking the wrong thing"
            );
            // The invariant keys off the exact curve rather than off a step number,
            // because the two are not the same test. Wherever the arithmetic puts
            // Blaze behind, the drawing must agree. Where the arithmetic has them
            // exactly level - the early warm-up on an architecture whose best stock
            // setting is the one Blaze warms on - a tie is honest and is free to
            // wobble either way, so long as it stays inside what one step costs.
            let mut step = 1.0f64;
            while step <= 1e7 {
                let exact = m.advantage_seconds(step);
                let drawn = m.noisy_advantage_seconds(step);
                if exact < 0.0 {
                    assert!(
                        drawn < 0.0,
                        "{key} drew itself {drawn:.4}s AHEAD at step {step} against an exact {exact:.4}s, which the arithmetic says can never happen"
                    );
                } else {
                    let one_step = m.rate_ms(Arm::StockFull) / 1000.0;
                    assert!(
                        drawn.abs() < one_step,
                        "{key} opened a {drawn:.4}s gap at step {step} while exactly level, more than a whole step costs"
                    );
                }
                step = (step + 1.0).max(step * 1.15);
            }
        }
    }

    #[test]
    fn a_noisy_clock_never_runs_backwards() {
        // Cumulative time is time spent. A wobble large enough to exceed the rate
        // between two samples would draw a line that dips, which reads as a training
        // run un-spending a second.
        for key in ["attention", "mlp1025", "chain", "cnn"] {
            let m = model(key);
            for arm in Arm::ALL {
                let mut previous = 0.0;
                let mut step = 0.0;
                while step <= 5000.0 {
                    let now = m.noisy_cumulative_seconds(arm, step);
                    assert!(
                        now >= previous - 1e-12,
                        "{key}/{} went backwards at step {step}: {previous:.6} then {now:.6}",
                        arm.key()
                    );
                    previous = now;
                    step += 1.0;
                }
            }
        }
    }

    #[test]
    fn the_noisy_and_exact_curves_never_drift_far_apart() {
        // The wobble decorates the exact model; it must not replace it. A drawn line
        // that wandered a visible fraction away from the arithmetic would make the
        // chart disagree with the clock beside it.
        for key in ["attention", "mlp1025", "chain", "cnn"] {
            let m = model(key);
            for arm in Arm::ALL {
                for step in [10.0, 500.0, 5_000.0, 100_000.0, 1e7] {
                    let exact = m.cumulative_seconds(arm, step);
                    let drawn = m.noisy_cumulative_seconds(arm, step);
                    if exact > 1.0 {
                        let relative = (drawn - exact).abs() / exact;
                        assert!(
                            relative < 0.05,
                            "{key}/{} at step {step} drew {drawn:.3}s against an exact {exact:.3}s",
                            arm.key()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn the_headless_pilot_and_the_window_would_print_the_same_wobble() {
        // Reproducibility across run modes, which is what makes --headless a check on
        // what a viewer sees rather than a parallel implementation.
        let m = model("attention");
        for step in [0u64, 1, 17, 446, 1200, 99_999] {
            for arm in Arm::ALL {
                assert_eq!(
                    m.noisy_step_ms(arm, step as f64),
                    m.noisy_step_ms(arm, step as f64)
                );
                assert_eq!(
                    m.noisy_cumulative_seconds(arm, step as f64),
                    m.noisy_cumulative_seconds(arm, step as f64)
                );
            }
        }
    }

    #[test]
    fn a_zero_step_run_is_a_dead_heat_rather_than_a_panic() {
        let m = model("attention");
        for arm in Arm::ALL {
            assert_eq!(m.cumulative_seconds(arm, 0.0), 0.0);
        }
        assert_eq!(m.advantage_seconds(0.0), 0.0);
        assert!(!m.verdict_sentence(0.0).is_empty());
    }
}

#[cfg(test)]
mod rendered_text_is_drawable_tests {
    use super::*;
    use crate::model::load_measured_rates::MeasuredRates;

    /// egui's bundled fonts do not carry these, so any one of them reaching a string
    /// the app draws is an empty box on screen. The mockup used all five.
    const TOFU: [char; 5] = ['★', '✂', '✓', '✗', '⚙'];

    /// Every non-ASCII character the log and verdict strings are allowed to contain.
    const ALLOWED_NON_ASCII: [char; 6] = ['·', '─', '→', '◈', '◆', '»'];

    #[test]
    fn no_generated_string_contains_a_character_the_bundled_fonts_cannot_draw() {
        let rates = MeasuredRates::load_embedded();
        for arch in &rates.architectures {
            let m = RaceModel::new(arch.clone());
            let mut strings: Vec<String> = m.events().iter().map(|e| e.text.clone()).collect();
            strings.push(m.verdict_sentence(50.0));
            strings.push(m.verdict_sentence(100_000.0));
            for arm in Arm::ALL {
                strings.push(m.log_line(arm, 128).render());
                strings.push(arm.title().to_string());
                strings.push(arm.badge().to_string());
            }
            for s in strings {
                for c in s.chars() {
                    assert!(
                        !TOFU.contains(&c),
                        "{}: {s:?} contains tofu {c:?}",
                        arch.key
                    );
                    assert!(
                        c.is_ascii() || ALLOWED_NON_ASCII.contains(&c),
                        "{}: {s:?} contains unvetted non-ASCII {c:?}",
                        arch.key
                    );
                }
            }
        }
    }

    #[test]
    fn no_generated_string_contains_an_em_dash() {
        // A hard copy rule for this project, and the mockup this app is ported from
        // is full of them.
        let rates = MeasuredRates::load_embedded();
        for arch in &rates.architectures {
            let m = RaceModel::new(arch.clone());
            for e in m.events() {
                assert!(!e.text.contains('\u{2014}'), "em dash in {:?}", e.text);
            }
            assert!(!m.verdict_sentence(9000.0).contains('\u{2014}'));
        }
    }
}
