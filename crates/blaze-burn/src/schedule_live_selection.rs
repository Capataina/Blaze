//! Live-step selection state machine (`Discovering → Warming → Sampling → Settled`).
//!
//! Selection rides on ordinary application synchronisations without a separate
//! benchmark phase: warm up on Burn's default plan while recording accepted
//! merges, confirm each candidate executes a distinct `PlanSignature` (`#1`),
//! cull catastrophic plans (`>50%` slower) in a short pilot pass, rotate full
//! passes over survivors using trimmed steady-state statistics with a
//! cross-pass degradation guard, refine greedily across rounds, and monitor
//! long runs with a cheap two-arm winner-vs-runner-up drift check.

use crate::define_planner_state::{
    AdaptivePlanner, DECIDE_SIGMA, DRIFT_RECHECK_PASSES, DROP_IF_BEHIND_PCT, DropReason,
    EARLY_DECIDE_SIGMA, EXECUTIONS_PER_CANDIDATE, EXPLORE_SIGMA, INITIAL_DRIFT_HORIZON,
    MAX_TRAJECTORY_DEGRADATION, PILOT_EXECUTIONS, PlannerStatus, SAMPLING_PASSES,
    SETTLE_AFTER_SWITCH, WARMUP_MAX_STEPS, WARMUP_TOLERANCE_PCT, WARMUP_WINDOW,
};
use crate::persist_plan_cache::fallback_binding_from_merges;
use crate::render_live_terminal_trace::{
    BoardSnapshot, CandidateRowSnapshot, plain_candidate_label, render_kernel_map,
};
use blaze_core::confirm_plan_changed::PlanSignature;
use blaze_core::enumerate_partition_space::{PlanControl, enumerate_forward_round};
use blaze_core::track_selection_drift::{DriftAction, DriftSample, DriftTracker, ordering_held};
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
        self.on_execution_at(Instant::now());
    }

    /// Deterministic clock-injected entrypoint used by both live runs and L1 tests.
    pub(crate) fn on_execution_at(&mut self, now: Instant) {
        if self.verifying {
            return;
        }

        match self.status {
            PlannerStatus::Settled => {
                if self.drift.observe_step() {
                    self.start_drift_check(now);
                }
            }
            PlannerStatus::FellBack => {}
            PlannerStatus::Discovering => {
                self.last_fired = Some(now);
                self.status = PlannerStatus::Warming;
                self.tracer.emit_warmup_started();
            }
            PlannerStatus::Warming => self.warm_at(now),
            PlannerStatus::Sampling => self.sample_at(now),
        }
    }

    fn start_drift_check(&mut self, now: Instant) {
        if let Some((winner, runner_up)) = self.drift_pair
            && winner != runner_up
            && winner < self.candidates.len()
            && runner_up < self.candidates.len()
        {
            self.drift_recheck = true;
            self.status = PlannerStatus::Sampling;
            self.pass = 1;
            self.samples = vec![Vec::new(); self.candidates.len()];
            self.tracer.emit_drift_recheck();
            self.apply(winner);
            return;
        }

        self.reopen_full_selection(now);
    }

    fn reopen_full_selection(&mut self, now: Instant) {
        if self.discovered_merges.is_empty() {
            self.status = PlannerStatus::Discovering;
            self.warm_intervals.clear();
            self.last_fired = Some(now);
            control::start_recording_merges();
            self.tracer.emit_drift_reopen();
            return;
        }

        self.drift_recheck = false;
        self.status = PlannerStatus::Sampling;
        self.pass = 0;
        self.round_base.clear();
        self.round_number = 1;
        self.candidates = enumerate_forward_round(&self.round_base, &self.discovered_merges, true);
        if self.candidates.len() < 2 {
            self.fall_back("no alternative partitions exist for this graph");
            return;
        }
        self.samples = vec![Vec::new(); self.candidates.len()];
        self.dropped = vec![None; self.candidates.len()];
        self.observed_signatures = vec![None; self.candidates.len()];
        self.finalist_round = false;
        self.sampling_steps_paid = 0;
        self.sampling_started_at = Some(now);
        self.sampling_elapsed_ms = 0.0;
        self.stock_baseline_ms = None;
        self.tracer.emit_drift_reopen();
        self.apply(0);
        self.emit_live_board();
    }

    fn warm_at(&mut self, now: Instant) {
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
            if self.discovered_merges.is_empty() {
                self.discovered_merges = merges.iter().map(|m| *m as u32).collect();
            }

            // For zero-code `burn.toml` users without an explicit shape binding,
            // consult `.blaze/plans.json` keyed by the discovered merge graph.
            if self.contract_binding.is_none() && self.cache_config.enabled {
                let fallback = fallback_binding_from_merges(&self.discovered_merges);
                if self.try_warm_start_for_binding(&fallback) {
                    return;
                }
            }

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
            self.observed_signatures = vec![None; self.candidates.len()];
            self.finalist_round = false;
            self.drift_recheck = false;
            self.status = PlannerStatus::Sampling;
            self.pass = 0;
            self.sampling_steps_paid = 0;
            self.sampling_started_at = Some(now);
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
        if self.pass == 0 && !self.drift_recheck {
            PILOT_EXECUTIONS
        } else {
            EXECUTIONS_PER_CANDIDATE
        }
    }

    /// Capture the observed `PlanSignature` for `self.active` right after the
    /// settle window in pass 0 and collapse duplicates before timing them (`#1`).
    ///
    /// Returns `true` if the active candidate was dropped as a duplicate.
    fn check_active_signature_distinctness(&mut self) -> bool {
        let idx = self.active;
        let Some(candidate) = self.candidates.get(idx) else {
            return false;
        };
        if self
            .observed_signatures
            .get(idx)
            .is_some_and(Option::is_some)
        {
            return false;
        }

        let signature = self.capture_active_signature(idx);
        let is_non_empty = signature.fused_blocks > 0
            || signature.unfused_ops > 0
            || !signature.accepted_merges.is_empty();
        if !is_non_empty {
            return false;
        }

        let duplicate_of_earlier = !candidate.is_baseline()
            && self
                .observed_signatures
                .iter()
                .enumerate()
                .any(|(j, existing)| {
                    j != idx
                        && self.dropped.get(j).copied().flatten().is_none()
                        && existing.as_ref() == Some(&signature)
                });

        if let Some(slot) = self.observed_signatures.get_mut(idx) {
            *slot = Some(signature);
        }

        if duplicate_of_earlier {
            if let Some(slot) = self.dropped.get_mut(idx) {
                *slot = Some(DropReason::DuplicatePlan);
            }
            return true;
        }
        false
    }

    fn capture_active_signature(&self, idx: usize) -> PlanSignature {
        #[cfg(test)]
        if let Some(sigs) = &self.test_signatures
            && let Some(sig) = sigs.get(idx)
        {
            return sig.clone();
        }
        let _ = idx;
        let merges = control::take_recorded_merges();
        let (fused, unfused) = control::recorded_execution_counts();
        PlanSignature {
            fused_blocks: fused as usize,
            unfused_ops: unfused as usize,
            accepted_merges: merges.into_iter().map(|b| b as u32).collect(),
        }
    }

    fn drop_hopeless_candidates(&mut self) {
        let pilot_mean = |by_pass: &Vec<Vec<Duration>>| -> Option<f64> {
            let pilot = by_pass.first()?;
            if pilot.is_empty() {
                return None;
            }
            let ms: Vec<f64> = pilot.iter().map(|d| d.as_secs_f64() * 1e3).collect();
            Some(trimmed_mean_and_se(&ms).0)
        };

        let Some(best) = self
            .samples
            .iter()
            .enumerate()
            .filter(|(i, _)| self.dropped.get(*i).copied().flatten().is_none())
            .filter_map(|(_, s)| pilot_mean(s))
            .min_by(f64::total_cmp)
        else {
            return;
        };

        let cutoff = best * (1.0 + DROP_IF_BEHIND_PCT / 100.0);
        for (i, by_pass) in self.samples.iter().enumerate() {
            if self.candidates.get(i).is_some_and(|c| c.is_baseline())
                || self.dropped.get(i).copied().flatten().is_some()
            {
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

    fn sample_at(&mut self, now: Instant) {
        self.executions_on_active += 1;
        if !self.drift_recheck {
            self.sampling_steps_paid += 1;
            if let Some(started) = self.sampling_started_at {
                self.sampling_elapsed_ms = now.duration_since(started).as_secs_f64() * 1e3;
            }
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

        // Observe execution distinctness right after the settle steps on pass 0 (#1).
        if self.pass == 0
            && !self.drift_recheck
            && self.executions_on_active == SETTLE_AFTER_SWITCH
            && self.check_active_signature_distinctness()
        {
            self.advance_after_candidate(now);
            return;
        }

        if self.executions_on_active < self.window_for_pass() {
            return;
        }

        if self.drift_recheck {
            self.advance_drift_recheck(now);
            return;
        }

        self.advance_after_candidate(now);
    }

    fn advance_drift_recheck(&mut self, now: Instant) {
        let Some((winner, runner_up)) = self.drift_pair else {
            self.reopen_full_selection(now);
            return;
        };

        // Rotate arm order between pass 1 (`winner → runner_up`) and pass 2 (`runner_up → winner`).
        let (first, second) = if self.pass % 2 == 1 {
            (winner, runner_up)
        } else {
            (runner_up, winner)
        };

        if self.active == first {
            self.apply(second);
            return;
        }

        self.pass += 1;
        if self.pass <= DRIFT_RECHECK_PASSES {
            let next_first = if self.pass % 2 == 1 {
                winner
            } else {
                runner_up
            };
            self.apply(next_first);
            return;
        }

        self.conclude_drift_recheck(winner, runner_up, now);
    }

    fn conclude_drift_recheck(&mut self, winner: usize, runner_up: usize, now: Instant) {
        let Some(w_later) = self.samples.get(winner).and_then(|s| stats_for(s)) else {
            self.reopen_full_selection(now);
            return;
        };
        let Some(r_later) = self.samples.get(runner_up).and_then(|s| stats_for(s)) else {
            self.reopen_full_selection(now);
            return;
        };
        let (w_first, r_first) = self
            .drift_baseline_ms
            .unwrap_or((w_later.mean_ms, r_later.mean_ms));

        let w_sample = DriftSample {
            label: "winner".into(),
            first_ms: w_first,
            later_ms: w_later.mean_ms,
            after_steps: self.drift.next_check_at(),
        };
        let r_sample = DriftSample {
            label: "runner-up".into(),
            first_ms: r_first,
            later_ms: r_later.mean_ms,
            after_steps: self.drift.next_check_at(),
        };

        let held = ordering_held(&w_sample, &r_sample);
        match self.drift.record_check(held) {
            DriftAction::Continue => {
                self.drift_recheck = false;
                self.drift_baseline_ms = Some((w_later.mean_ms, r_later.mean_ms));
                self.settled_winner_ms = Some(w_later.mean_ms);
                self.status = PlannerStatus::Settled;
                self.apply(winner);
                self.tracer.emit_drift_held(self.drift.next_check_at());
            }
            DriftAction::Reselect => {
                self.reopen_full_selection(now);
            }
        }
    }

    fn advance_after_candidate(&mut self, now: Instant) {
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
            if self.pass >= 2 && !self.finalist_round && self.settle(true, now) {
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
        self.settle(false, now);
    }

    fn settle(&mut self, early: bool, now: Instant) -> bool {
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
        let mut runner_up_challenger: Option<(usize, f64)> = None;
        let mut degrading_indices: Vec<usize> = Vec::new();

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
            match runner_up_challenger {
                Some((_, best_ms)) if best_ms <= c.mean_ms => {}
                _ => runner_up_challenger = Some((i, c.mean_ms)),
            }

            let delta_pct = (c.mean_ms - base.mean_ms) / base.mean_ms * 100.0;
            let se_diff_pct = (c.se_ms.powi(2) + base.se_ms.powi(2)).sqrt() / base.mean_ms * 100.0;
            if delta_pct >= 0.0 || !se_diff_pct.is_finite() {
                continue;
            }
            if !trajectory_is_stable(&c, &base) {
                if !early {
                    degrading_indices.push(i);
                }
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

        for idx in degrading_indices {
            if let Some(slot) = self.dropped.get_mut(idx) {
                *slot = Some(DropReason::DegradingTrajectory);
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
                self.observed_signatures = vec![None; self.candidates.len()];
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
            self.sampling_elapsed_ms = now.duration_since(started).as_secs_f64() * 1e3;
        }
        self.settled_baseline_ms = Some(stock_ms);
        self.settled_winner_ms = Some(chosen_ms);
        self.settled_sigma = chosen_sigma;

        // Track the fastest non-winner arm for cheap two-arm drift checks.
        let runner_up = if chosen == baseline_index {
            runner_up_challenger
        } else {
            Some((baseline_index, base.mean_ms))
        };
        if let Some((r_idx, r_ms)) = runner_up
            && r_idx != chosen
        {
            self.drift_pair = Some((chosen, r_idx));
            self.drift_baseline_ms = Some((chosen_ms, r_ms));
        } else {
            self.drift_pair = None;
            self.drift_baseline_ms = None;
        }

        self.record_settled_choice(chosen);
        self.apply(chosen);
        self.status = PlannerStatus::Settled;
        self.restored_from_cache = false;
        let next_horizon = if self.drift.flips() > 0 {
            self.drift.next_check_at().max(1)
        } else {
            INITIAL_DRIFT_HORIZON
        };
        self.drift = DriftTracker::new(next_horizon);

        let finalize = !self.needs_verification();
        if finalize {
            // Baseline (vacuous) settles require no equivalence probe and can be cached right away.
            self.persist_settled_plan(true);
        }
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
            next_drift_check_step: self.drift.next_check_at(),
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

/// Trimmed mean and standard error resistant to isolated thermal or OS spikes.
///
/// Drops the single highest and lowest observation when `n >= 5` (scaling to
/// 10% per tail for `n >= 20`). Falls back to the plain mean when `n < 5`.
fn trimmed_mean_and_se(raw_ms: &[f64]) -> (f64, f64) {
    let mut sorted: Vec<f64> = raw_ms.iter().copied().filter(|x| x.is_finite()).collect();
    if sorted.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    sorted.sort_by(f64::total_cmp);
    let trim = if sorted.len() >= 5 {
        (sorted.len() / 10).max(1)
    } else {
        0
    };
    let core = &sorted[trim..sorted.len() - trim];
    let n = core.len() as f64;
    let mean = core.iter().sum::<f64>() / n;
    let var = core.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
    let se = (var / n).sqrt();
    (mean, se)
}

/// Reject candidates that start fast on early passes and degrade relative to
/// baseline across later passes ("fast at step 1, slow at step 100").
///
/// Uniform thermal throttling slows both baseline and candidate proportionally
/// (leaving `cand / base` stable) and is *not* flagged; only relative widening
/// of `cand / base` fails this gate.
fn trajectory_is_stable(candidate: &CandidateStats, baseline: &CandidateStats) -> bool {
    let pairs: Vec<(f64, f64)> = candidate
        .pass_means
        .iter()
        .zip(baseline.pass_means.iter())
        .filter_map(|(c, b)| match (c, b) {
            (Some(cm), Some(bm)) if cm.is_finite() && bm.is_finite() && *bm > 0.0 => {
                Some((*cm, *bm))
            }
            _ => None,
        })
        .collect();

    if pairs.len() < 2 {
        return true;
    }

    let (first_c, first_b) = pairs[0];
    let (last_c, last_b) = pairs[pairs.len() - 1];

    // If the candidate has already lost on the most recent pass, do not let an
    // early-pass advantage carry it across the line.
    if last_c >= last_b {
        return false;
    }

    let first_ratio = first_c / first_b;
    let last_ratio = last_c / last_b;
    let relative_worsening = last_ratio - first_ratio;
    if relative_worsening > MAX_TRAJECTORY_DEGRADATION && last_ratio + relative_worsening >= 1.0 {
        return false;
    }

    true
}

fn stats_for(by_pass: &[Vec<Duration>]) -> Option<CandidateStats> {
    let full_pass_samples: Vec<f64> = by_pass
        .iter()
        .skip(1)
        .flatten()
        .map(|d| d.as_secs_f64() * 1e3)
        .collect();
    let pooled: Vec<f64> = if !full_pass_samples.is_empty() {
        full_pass_samples
    } else {
        by_pass
            .iter()
            .flatten()
            .map(|d| d.as_secs_f64() * 1e3)
            .collect()
    };
    if pooled.is_empty() {
        return None;
    }
    let (mean_ms, se_ms) = trimmed_mean_and_se(&pooled);
    let pass_means = by_pass
        .iter()
        .skip(1)
        .map(|pass| {
            if pass.is_empty() {
                None
            } else {
                let ms: Vec<f64> = pass.iter().map(|d| d.as_secs_f64() * 1e3).collect();
                Some(trimmed_mean_and_se(&ms).0)
            }
        })
        .collect();
    Some(CandidateStats {
        mean_ms,
        se_ms,
        pass_means,
    })
}
