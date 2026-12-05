//! Property-based (`proptest`) contract invariants for `blaze-core`.
//!
//! `proptest` lives strictly in `[dev-dependencies]`, keeping `blaze-core`
//! zero-dependency at runtime while locking its statistical, budget, and
//! equivalence invariants against arbitrary inputs.

use blaze_core::enumerate_partition_space::{CandidateKind, enumerate, enumerate_forward_round};
use blaze_core::{
    EquivalenceVerdict, OutputFingerprint, SelectionBudget, TimingSamples, break_even,
};
use proptest::prelude::*;
use std::time::Duration;

proptest! {
    #[test]
    fn timing_samples_percentiles_are_ordered_and_band_is_non_negative(
        micros in prop::collection::vec(10u64..1_000_000, 3..64)
    ) {
        let durations: Vec<Duration> = micros.into_iter().map(Duration::from_micros).collect();
        let samples = TimingSamples::new("prop", durations);
        let p5 = samples.percentile_ms(5.0);
        let med = samples.median_ms();
        let p95 = samples.percentile_ms(95.0);

        prop_assert!(p5 <= med + 1e-9, "p5={p5} > med={med}");
        prop_assert!(med <= p95 + 1e-9, "med={med} > p95={p95}");
        prop_assert!(samples.robust_band_pct() >= 0.0);
        prop_assert!(samples.iqr_pct() >= 0.0);
    }

    #[test]
    fn selection_budget_respects_floor_ceiling_and_is_monotone_in_pilot_time(
        fast_us in 50u64..50_000,
        extra_us in 0u64..200_000
    ) {
        let budget = SelectionBudget::default();
        let slow_us = fast_us + extra_us;
        let (w_fast, s_fast) = budget.iterations_for(Duration::from_micros(fast_us));
        let (w_slow, s_slow) = budget.iterations_for(Duration::from_micros(slow_us));

        prop_assert!(s_fast >= budget.min_samples && s_fast <= budget.max_samples);
        prop_assert!(s_slow >= budget.min_samples && s_slow <= budget.max_samples);
        prop_assert!(w_fast >= budget.min_warmup && w_slow >= budget.min_warmup);
        prop_assert!(s_fast >= s_slow, "slower pilot must never request more samples");
    }

    #[test]
    fn break_even_is_none_unless_winner_is_strictly_faster(
        cost_ms in 1u64..100_000,
        base_ms in 1.0f64..1_000.0,
        winner_ms in 1.0f64..1_000.0
    ) {
        let res = break_even(Duration::from_millis(cost_ms), base_ms, winner_ms);
        if winner_ms >= base_ms {
            prop_assert!(res.is_none());
        } else {
            let d = res.expect("strictly faster winner must have finite break-even");
            prop_assert!(d.as_secs_f64().is_finite() && d.as_secs_f64() > 0.0);
        }
    }

    #[test]
    fn enumeration_always_places_full_fusion_baseline_at_index_zero(
        mut cuts in prop::collection::vec(0u32..500, 0..12)
    ) {
        cuts.sort_unstable();
        cuts.dedup();

        let offline = enumerate(&cuts);
        prop_assert!(!offline.is_empty());
        prop_assert!(offline[0].is_baseline());
        prop_assert_eq!(offline[0].kind, CandidateKind::FullFusion);

        let online = enumerate_forward_round(&[], &cuts, true);
        prop_assert!(!online.is_empty());
        prop_assert!(online[0].is_baseline());
    }

    #[test]
    fn finite_fingerprint_is_bit_identical_to_itself(
        values in prop::collection::vec(-1e4f32..1e4f32, 4..64)
    ) {
        let row_len = 4;
        let trimmed = &values[..(values.len() / row_len) * row_len];
        let fp = OutputFingerprint::of(trimmed, row_len);
        let verdict = fp.compare_to(&fp, 1e-4);
        prop_assert_eq!(verdict, EquivalenceVerdict::BitIdentical);
    }
}
