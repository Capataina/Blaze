//! Live-step selection state machine (`Discovering → Warming → Sampling → Settled`).
//!
//! Selection rides on ordinary application synchronisations without a separate
//! benchmark phase: warm up on Burn's default plan while recording accepted
//! merges, run a short pilot pass to drop catastrophic plans (`>50%` slower),
//! rotate full passes over survivors, settle when `3σ` + majority (or `5σ`
//! unanimous early) clears the noise band, and refine greedily across rounds.

use crate::define_planner_state::{
    AdaptivePlanner, DECIDE_SIGMA, DROP_IF_BEHIND_PCT, DropReason, EARLY_DECIDE_SIGMA,
    EXECUTIONS_PER_CANDIDATE, EXPLORE_SIGMA, INITIAL_DRIFT_HORIZON, PILOT_EXECUTIONS,
    PlannerStatus, SAMPLING_PASSES, SETTLE_AFTER_SWITCH, WARMUP_MAX_STEPS, WARMUP_TOLERANCE_PCT,
    WARMUP_WINDOW,
};
use crate::render_live_terminal_trace::{
    BoardSnapshot, CandidateRowSnapshot, plain_candidate_label, render_kernel_map,
};
use blaze_core::enumerate_partition_space::{PlanControl, enumerate_forward_round};
use blaze_core::track_selection_drift::DriftTracker;
use burn_fusion::blaze_plan_control as control;
use std::time::{Duration, Instant};

struct CandidateStats {
    mean_ms: f64,
    se_ms: f64,
    pass_means: Vec<Option<f64>>,
}

impl AdaptivePlanner {
    /// Called once per Burn `Fusion::sync` hook firing.
    pub(crate) fn on_execution(&mut self) {
        if self.verifying {
            return;
        }

        match self.status {
            PlannerStatus::Settled | PlannerStatus::FellBack => {
                if self.status == PlannerStatus::Settled && self.drift.observe_step() {
                    self.status = PlannerStatus::Sampling;
                    self.pass = 0;
                    self.round_number = 1;
                    self.samples = vec![Vec::new(); self.candidates.len()];
                    self.dropped = vec![None; self.candidates.len()];
                    self.finalist_round = false;
                    self.sampling_steps_paid = 0;
                    self.sampling_started_at = Some(Instant::now());
                    self.sampling_elapsed_ms = 0.0;
                    self.stock_baseline_ms = None;
                    self.tracer.emit_drift_reopen();
                    self.apply(0);
                    self.emit_live_board();
                }
            }
            PlannerStatus::Discovering => {
                self.last_fired = Some(Instant::now());
                self.status = PlannerStatus::Warming;
                self.tracer.emit_warmup_started();
            }
            PlannerStatus::Warming => self.warm(),
            PlannerStatus::Sampling => self.sample(),
        }
    }

    fn warm(&mut self) {
        let now = Instant::now();
        if let Some(previous) = self.last_fired {
            self.warm_intervals
                .push(now.duration_since(previous).as_secs_f64());
        }
        self.last_fired = Some(now);

        let n = self.warm_intervals.len();
        let mean = |xs: &[f64]| xs.iter().sum::<f64>() / xs.len() as f64;
        let stable = n >= WARMUP_WINDOW * 2 && {
            let last = mean(&self.warm_intervals[n - WARMUP_WINDOW..]);
            let previous = mean(&self.warm_intervals[n - 2 * WARMUP_WINDOW..n - WARMUP_WINDOW]);
            previous > 0.0 && ((last - previous).abs() / previous * 100.0) < WARMUP_TOLERANCE_PCT
        };

        if stable || n >= WARMUP_MAX_STEPS {
            let mut merges = control::take_recorded_merges();
            merges.sort_unstable();
            merges.dedup();
            self.discovered_merges = merges.iter().map(|m| *m as u32).collect();

            self.round_base.clear();
            self.round_number = 1;
            self.candidates =
                enumerate_forward_round(&self.round_base, &self.discovered_merges, true);
            if self.candidates.len() < 2 {
                self.fall_back("no alternative partitions exist for this graph");
                return;
            }
            self.samples = vec![Vec::new(); self.candidates.len()];
            self.dropped = vec![None; self.candidates.len()];
            self.finalist_round = false;
            self.status = PlannerStatus::Sampling;
            self.pass = 0;
            self.sampling_steps_paid = 0;
            self.sampling_started_at = Some(Instant::now());
            self.sampling_elapsed_ms = 0.0;
            self.stock_baseline_ms = None;

            self.tracer.emit_warmup_complete(
                n,
                self.discovered_merges.len(),
                self.candidates.len(),
            );
            self.apply(0);
            self.emit_live_board();
        }
    }

    fn next_live_candidate(&self, from: usize) -> Option<usize> {
        (from..self.candidates.len()).find(|i| self.dropped.get(*i).copied().flatten().is_none())
    }

    fn window_for_pass(&self) -> u64 {
        if self.pass == 0 {
            PILOT_EXECUTIONS
        } else {
            EXECUTIONS_PER_CANDIDATE
        }
    }

    fn drop_hopeless_candidates(&mut self) {
        let pilot_mean = |by_pass: &Vec<Vec<Duration>>| -> Option<f64> {
            let pilot = by_pass.first()?;
            if pilot.is_empty() {
                return None;
            }
            Some(pilot.iter().map(|d| d.as_secs_f64()).sum::<f64>() / pilot.len() as f64)
        };

        let Some(best) = self
            .samples
            .iter()
            .filter_map(pilot_mean)
            .min_by(|a, b| a.total_cmp(b))
        else {
            return;
        };

        let cutoff = best * (1.0 + DROP_IF_BEHIND_PCT / 100.0);
        for (i, by_pass) in self.samples.iter().enumerate() {
            if self.candidates.get(i).is_some_and(|c| c.is_baseline()) {
                continue;
            }
            if let Some(mean) = pilot_mean(by_pass)
                && mean > cutoff
                && let Some(slot) = self.dropped.get_mut(i)
            {
                *slot = Some(DropReason::PilotCull);
            }
        }
    }

    fn sample(&mut self) {
        let now = Instant::now();
        self.executions_on_active += 1;
        self.sampling_steps_paid += 1;
        if let Some(started) = self.sampling_started_at {
            self.sampling_elapsed_ms = now.duration_since(started).as_secs_f64() * 1e3;
        }

        if let Some(previous) = self.last_fired
            && self.executions_on_active > SETTLE_AFTER_SWITCH
            && let Some(by_pass) = self.samples.get_mut(self.active)
        {
            let elapsed = now.duration_since(previous);
            let pass = self.pass as usize;
            while by_pass.len() <= pass {
                by_pass.push(Vec::new());
            }
            by_pass[pass].push(elapsed);
        }
        self.last_fired = Some(now);

        if self.executions_on_active < self.window_for_pass() {
            return;
        }

        // Candidate window finished — safe boundary to repaint telemetry before switching plans.
        if let Some(next) = self.next_live_candidate(self.active + 1) {
            self.apply(next);
            self.emit_live_board();
            return;
        }

        if self.pass == 0 {
            self.drop_hopeless_candidates();
        }
        self.pass += 1;
        let last_pass = self.total_passes();
        if self.pass <= last_pass {
            if self.pass >= 2 && !self.finalist_round && self.settle(true) {
                return;
            }
            match self.next_live_candidate(0) {
                Some(first) => {
                    self.apply(first);
                    self.emit_live_board();
                }
                None => self.fall_back("every candidate was dropped, baseline included"),
            }
            return;
        }
        self.settle(false);
    }

    fn settle(&mut self, early: bool) -> bool {
        let baseline_index = self
            .candidates
            .iter()
            .position(|c| c.is_baseline())
            .unwrap_or(0);

        let Some(base) = self.samples.get(baseline_index).and_then(|s| stats_for(s)) else {
            self.fall_back("baseline collected no samples");
            return true;
        };
        if self.round_number == 1 && self.stock_baseline_ms.is_none() {
            self.stock_baseline_ms = Some(base.mean_ms);
        }

        let passes_agree = |c: &CandidateStats| -> bool {
            let mut wins = 0i32;
            let mut losses = 0i32;
            for (cm, bm) in c.pass_means.iter().zip(base.pass_means.iter()) {
                if let (Some(cm), Some(bm)) = (cm, bm) {
                    if cm < bm {
                        wins += 1;
                    } else {
                        losses += 1;
                    }
                }
            }
            if early {
                wins > 0 && losses == 0
            } else {
                wins > losses
            }
        };
        let decide_sigma = if early {
            EARLY_DECIDE_SIGMA
        } else {
            DECIDE_SIGMA
        };

        let mut best: Option<(usize, f64, f64)> = None;
        let mut marginal: Option<(usize, f64)> = None;
        for (i, by_pass) in self.samples.iter().enumerate() {
            if i == baseline_index || self.dropped.get(i).copied().flatten().is_some() {
                continue;
            }
            let Some(c) = stats_for(by_pass) else {
                continue;
            };
            if !c.mean_ms.is_finite() || base.mean_ms <= 0.0 {
                continue;
            }
            let delta_pct = (c.mean_ms - base.mean_ms) / base.mean_ms * 100.0;
            let se_diff_pct = (c.se_ms.powi(2) + base.se_ms.powi(2)).sqrt() / base.mean_ms * 100.0;
            if delta_pct >= 0.0 || !se_diff_pct.is_finite() {
                continue;
            }
            let sigma = if se_diff_pct > 0.0 {
                -delta_pct / se_diff_pct
            } else {
                f64::INFINITY
            };
            if -delta_pct > decide_sigma * se_diff_pct && passes_agree(&c) {
                match best {
                    Some((_, best_ms, _)) if best_ms <= c.mean_ms => {}
                    _ => best = Some((i, c.mean_ms, sigma)),
                }
            } else if !early && -delta_pct > EXPLORE_SIGMA * se_diff_pct {
                match marginal {
                    Some((_, m_ms)) if m_ms <= c.mean_ms => {}
                    _ => marginal = Some((i, c.mean_ms)),
                }
            }
        }

        if early && best.is_none() {
            return false;
        }

        if best.is_none()
            && !self.finalist_round
            && let Some((finalist, _)) = marginal
        {
            self.finalist_round = true;
            for (i, slot) in self.dropped.iter_mut().enumerate() {
                if i != baseline_index && i != finalist && slot.is_none() {
                    *slot = Some(DropReason::FinalistEliminated);
                }
            }
            match self.next_live_candidate(0) {
                Some(first) => {
                    self.apply(first);
                    self.emit_live_board();
                }
                None => self.fall_back("finalist round emptied the candidate set"),
            }
            return true;
        }

        let (chosen, chosen_ms, chosen_sigma) = match best {
            Some((i, ms, sigma)) => (i, ms, Some(sigma)),
            None => (baseline_index, base.mean_ms, None),
        };

        if chosen != baseline_index
            && let Some(winner) = self.candidates.get(chosen)
            && matches!(winner.control, PlanControl::VetoMerges(_))
        {
            let new_base = winner.cuts();
            let cuts_remain = self.discovered_merges.iter().any(|c| !new_base.contains(c));
            if cuts_remain {
                let completed_round = self.round_number;
                let winner_label = plain_candidate_label(winner);
                let delta_pct = (chosen_ms - base.mean_ms) / base.mean_ms * 100.0;

                self.round_base = new_base;
                self.round_number += 1;
                self.candidates =
                    enumerate_forward_round(&self.round_base, &self.discovered_merges, false);
                self.samples = vec![Vec::new(); self.candidates.len()];
                self.dropped = vec![None; self.candidates.len()];
                self.finalist_round = false;
                self.pass = 0;

                self.tracer.emit_round_advanced(
                    completed_round,
                    &winner_label,
                    delta_pct,
                    self.candidates.len(),
                );
                self.apply(0);
                self.emit_live_board();
                return true;
            }
        }

        let stock_ms = self.stock_baseline_ms.unwrap_or(base.mean_ms);
        if let Some(started) = self.sampling_started_at {
            self.sampling_elapsed_ms = started.elapsed().as_secs_f64() * 1e3;
        }
        self.settled_baseline_ms = Some(stock_ms);
        self.settled_winner_ms = Some(chosen_ms);
        self.settled_sigma = chosen_sigma;
        self.record_settled_choice(chosen);
        self.apply(chosen);
        self.status = PlannerStatus::Settled;
        self.drift = DriftTracker::new(INITIAL_DRIFT_HORIZON);
        let finalize = !self.needs_verification();
        self.emit_settled_board(finalize);
        true
    }

    pub(crate) fn total_passes(&self) -> u32 {
        if self.finalist_round {
            SAMPLING_PASSES * 2
        } else {
            SAMPLING_PASSES
        }
    }

    pub(crate) fn build_board_snapshot(&self, settled: bool) -> BoardSnapshot {
        let total_passes = self.total_passes();
        let total_measured_steps = (PILOT_EXECUTIONS - SETTLE_AFTER_SWITCH)
            + (total_passes as u64) * (EXECUTIONS_PER_CANDIDATE - SETTLE_AFTER_SWITCH);

        let rows = self
            .candidates
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let by_pass = self.samples.get(i);
                let completed_steps = by_pass
                    .map(|passes| passes.iter().map(|p| p.len() as u64).sum())
                    .unwrap_or(0);
                let mean_ms = by_pass.and_then(|s| stats_for(s)).map(|s| s.mean_ms);
                CandidateRowSnapshot {
                    index: i,
                    label: plain_candidate_label(c),
                    kernel_map: render_kernel_map(c, &self.discovered_merges),
                    is_baseline: c.is_baseline(),
                    is_active: !settled && self.active == i,
                    dropped: self.dropped.get(i).copied().flatten(),
                    completed_steps,
                    total_steps: total_measured_steps,
                    mean_ms,
                }
            })
            .collect();

        BoardSnapshot {
            round_number: self.round_number,
            merge_boundary_count: self.discovered_merges.len(),
            pass: self.pass,
            total_passes,
            finalist_round: self.finalist_round,
            settled,
            winner_index: self.winner,
            rows,
            sampling_steps_paid: self.sampling_steps_paid,
            sampling_elapsed_ms: self.sampling_elapsed_ms,
            baseline_mean_ms: self.settled_baseline_ms.or(self.stock_baseline_ms),
            winner_mean_ms: self.settled_winner_ms,
            winner_sigma: self.settled_sigma,
            equivalence: self.equivalence.clone(),
            next_drift_check_step: INITIAL_DRIFT_HORIZON,
        }
    }

    pub(crate) fn emit_live_board(&mut self) {
        if !self.tracer.is_enabled() {
            return;
        }
        let snapshot = self.build_board_snapshot(false);
        self.tracer.emit_board_update(&snapshot);
    }

    pub(crate) fn emit_settled_board(&mut self, finalize: bool) {
        if !self.tracer.is_enabled() {
            return;
        }
        let snapshot = self.build_board_snapshot(true);
        self.tracer.emit_settled_board(&snapshot, finalize);
    }
}

fn stats_for(by_pass: &[Vec<Duration>]) -> Option<CandidateStats> {
    let all: Vec<f64> = by_pass
        .iter()
        .flatten()
        .map(|d| d.as_secs_f64() * 1e3)
        .collect();
    if all.is_empty() {
        return None;
    }
    let n = all.len() as f64;
    let mean = all.iter().sum::<f64>() / n;
    let var = all.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
    let se = (var / n).sqrt();
    let pass_means = by_pass
        .iter()
        .skip(1)
        .map(|pass| {
            if pass.is_empty() {
                None
            } else {
                Some(pass.iter().map(|d| d.as_secs_f64() * 1e3).sum::<f64>() / pass.len() as f64)
            }
        })
        .collect();
    Some(CandidateStats {
        mean_ms: mean,
        se_ms: se,
        pass_means,
    })
}
