//! One precision policy per kind of measurement, for the whole app.
//!
//! **The app used to format the same quantity four different ways**, and because no two
//! of the formatters were ever visible in one glance, the inconsistency was invisible
//! from any screenshot. A signed percentage alone had three implementations:
//!
//! ```text
//!   the landing page   whole numbers collapse, otherwise one decimal
//!                      -4.22  ->  "-4.2%"
//!   the matrix page    two decimals under 100, none over — with a doc comment
//!                      claiming it matched the landing page, which it did not
//!                      -4.22  ->  "-4.22%"
//!   the horizon model  precision scaled DOWN as the figure shrinks, so a fee
//!                      worn to hundredths of a per cent stays visible
//!                      0.388  ->  "+0.39%"
//! ```
//!
//! Each was locally right. The third one's reasoning is the one worth keeping: a
//! *fixed* precision is wrong for a quantity whose interesting magnitude spans five
//! orders (this project quotes both `+1411%` and a fee of `+0.005%`), because it either
//! rounds the small figures to nothing or pads the large ones with noise digits.
//!
//! **So the one policy is significance, not a decimal count.** Precision scales with
//! magnitude, and trailing zeros are stripped afterwards — which is what collapses a
//! whole number to `+4%` without needing the landing page's separate special case, and
//! what makes `+3.5%` print as `+3.5%` rather than `+3.50%`. The result agrees with the
//! project's own record at every figure it quotes: `+1411%`, `-14.8%`, `-4.22%`,
//! `+3.5%`, `-1.5%`.
//!
//! **A live clock is a different role from a quoted figure, and is not folded in.** A
//! magnitude-scaled clock would change its own precision as it counts up, so a viewer
//! would watch `9.99 s` become `10.0 s` and the digits would shift under the eye every
//! time a power of ten went past. [`clock_seconds`] is therefore fixed-width by
//! contract, and [`seconds`] is for a figure quoted in prose. Both live here so that
//! the distinction is a documented decision rather than an accident of which file the
//! call sat in.
//!
//! Nothing here is egui-aware; this is `model/` for the same reason the rest of it is.

/// A signed percentage at a precision its own magnitude earns.
///
/// The sign is always present, including for zero, because every caller is quoting a
/// *change* and an unsigned change reads as an absolute value.
///
/// ```text
///   +1411        ->  "+1411%"     no decimals are meaningful at this size
///     -14.8      ->  "-14.8%"
///      -4.22     ->  "-4.22%"
///      +4.0      ->  "+4%"        the trailing zeros go, so a whole number
///                                 collapses without a special case
///      +0.388    ->  "+0.39%"
///      +0.005    ->  "+0.005%"    a fee worn this thin is the point being made
/// ```
pub fn signed_percent(value: f64) -> String {
    let magnitude = value.abs();
    // Precision by significance. The bands are chosen so that roughly three significant
    // figures survive at every scale, which is the most any measurement in this project
    // was taken to.
    let decimals = if magnitude >= 100.0 {
        0
    } else if magnitude >= 10.0 {
        1
    } else if magnitude >= 0.01 {
        2
    } else {
        3
    };
    // The sign is taken from the value rather than from `{:+}` so that a value which
    // rounds to zero from below still reads as a decrease rather than flipping to "+0".
    let sign = if value < 0.0 { '-' } else { '+' };
    format!("{sign}{}%", trim_trailing_zeros(&format!("{magnitude:.decimals$}")))
}

/// Seconds, as a figure quoted in prose: a selection fee, a total, a saving.
///
/// Same significance rule as [`signed_percent`], in the range seconds actually occur in
/// here — a sub-second fee keeps its hundredths, a minute-scale total does not pretend
/// to know its own tenths.
///
/// ```text
///    0.388  ->  "0.39 s"
///   17.675  ->  "17.7 s"
///   52.51   ->  "53 s"
/// ```
///
/// The space before the unit is not optional. One call site wrote `{seconds:.2}s`,
/// which renders `0.39s`, and it was the only place in the app that did.
pub fn seconds(value: f64) -> String {
    let magnitude = value.abs();
    let decimals = if magnitude < 1.0 {
        2
    } else if magnitude < 20.0 {
        1
    } else {
        0
    };
    format!("{value:.decimals$} s")
}

/// Seconds as a signed change — a gap, an advantage, a distance behind.
///
/// Fixed at two decimals rather than magnitude-scaled, and deliberately: these are read
/// off a chart or a live readout where the figure moves, so the same argument that
/// makes [`clock_seconds`] fixed applies. What this replaces is the two guessed-a-
/// setting lanes quoting the same gap at `{:+.2}` and `{:+.1}` three lines apart in one
/// function.
pub fn signed_seconds(value: f64) -> String {
    format!("{value:+.2} s")
}

/// A running clock, in seconds, at a precision that does not move.
///
/// **Fixed width is the whole contract.** These are drawn in the mono face precisely so
/// that a changing digit does not reflow the line beside it, and a magnitude-scaled
/// clock would defeat that at every power of ten it crossed.
pub fn clock_seconds(value: f64) -> String {
    format!("{value:.2} s")
}

/// A per-step rate, in milliseconds.
///
/// Two decimals everywhere, which is the precision the project's own record quotes
/// these at (`43.65` against `44.49` on attention) and is not spare: the whole argument
/// on that workload is the `0.84 ms/step` between them, and at one decimal that
/// difference loses a significant figure to rounding. Six call sites used one decimal
/// and one used two before this existed.
pub fn milliseconds_per_step(value: f64) -> String {
    format!("{value:.2} ms/step")
}

/// Drops a decimal point's trailing zeros, and the point with them when nothing is
/// left. `"4.00"` becomes `"4"`, `"3.50"` becomes `"3.5"`, `"1411"` is untouched.
fn trim_trailing_zeros(rendered: &str) -> String {
    if !rendered.contains('.') {
        return rendered.to_string();
    }
    rendered.trim_end_matches('0').trim_end_matches('.').to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The three inputs that rendered differently in three different files before this
    /// module existed. Any future formatter added beside these has to agree here.
    #[test]
    fn the_three_figures_that_used_to_disagree_now_render_one_way() {
        assert_eq!(signed_percent(-4.22), "-4.22%");
        assert_eq!(signed_percent(4.0), "+4%");
        assert_eq!(signed_percent(0.388), "+0.39%");
    }

    #[test]
    fn precision_scales_with_magnitude_rather_than_being_fixed() {
        assert_eq!(signed_percent(1411.0), "+1411%");
        assert_eq!(signed_percent(-19.0), "-19%");
        assert_eq!(signed_percent(-14.8), "-14.8%");
        assert_eq!(signed_percent(3.5), "+3.5%");
        assert_eq!(signed_percent(-1.5), "-1.5%");
        // The reason the horizon formatter existed: a fee this small is the claim.
        assert_eq!(signed_percent(0.005), "+0.005%");
    }

    /// Every one of these appears in the project's own record, so the app and the
    /// written result cannot disagree about how a number looks.
    #[test]
    fn the_figures_the_project_record_quotes_render_exactly_as_the_record_writes_them() {
        for (value, expected) in [
            (-4.22, "-4.22%"),
            (1411.0, "+1411%"),
            (-14.8, "-14.8%"),
            (3.5, "+3.5%"),
            (-1.5, "-1.5%"),
            (21.5, "+21.5%"),
        ] {
            assert_eq!(signed_percent(value), expected, "for {value}");
        }
    }

    #[test]
    fn a_sign_is_always_present_including_at_the_boundaries() {
        assert_eq!(signed_percent(0.0), "+0%");
        // A value that rounds to nothing still says which way it went. `{:+.3}` would
        // print "-0.000" here; the sign is taken from the value instead.
        assert_eq!(signed_percent(-0.0001), "-0%");
        assert_eq!(signed_percent(0.0001), "+0%");
    }

    #[test]
    fn seconds_keep_hundredths_below_one_and_drop_them_above_twenty() {
        assert_eq!(seconds(0.388), "0.39 s");
        assert_eq!(seconds(0.0), "0.00 s");
        assert_eq!(seconds(17.675), "17.7 s");
        assert_eq!(seconds(52.51), "53 s");
        // The unit is separated by a space at every magnitude. One call site was
        // missing it, which is the only way that defect could occur.
        for value in [0.0, 0.5, 5.0, 500.0] {
            assert!(seconds(value).ends_with(" s"), "no space before the unit in {}", seconds(value));
        }
    }

    #[test]
    fn a_clock_never_changes_its_own_width_as_it_counts_past_a_power_of_ten() {
        assert_eq!(clock_seconds(9.994), "9.99 s");
        assert_eq!(clock_seconds(10.0), "10.00 s");
        assert_eq!(clock_seconds(100.0), "100.00 s");
        // Two decimals at every magnitude is the property; the integer part may grow.
        for value in [0.0, 9.99, 10.0, 999.99] {
            let rendered = clock_seconds(value);
            let decimals = rendered.trim_end_matches(" s").split('.').nth(1).unwrap();
            assert_eq!(decimals.len(), 2, "clock changed precision at {value}");
        }
    }

    #[test]
    fn a_signed_gap_always_carries_its_direction() {
        assert_eq!(signed_seconds(-0.3888), "-0.39 s");
        assert_eq!(signed_seconds(24.79), "+24.79 s");
        assert_eq!(signed_seconds(0.0), "+0.00 s");
    }

    /// The rate precision is not spare. Attention's whole argument is the difference
    /// between these two figures, and one decimal rounds a significant digit out of it.
    #[test]
    fn a_rate_keeps_enough_precision_to_show_the_difference_the_project_claims() {
        assert_eq!(milliseconds_per_step(43.65), "43.65 ms/step");
        assert_eq!(milliseconds_per_step(44.49), "44.49 ms/step");
        let blaze = milliseconds_per_step(43.65);
        let stock = milliseconds_per_step(44.49);
        assert_ne!(blaze, stock, "the two rates the project compares render identically");
    }

    #[test]
    fn trailing_zeros_go_but_significant_ones_stay() {
        assert_eq!(trim_trailing_zeros("4.00"), "4");
        assert_eq!(trim_trailing_zeros("3.50"), "3.5");
        assert_eq!(trim_trailing_zeros("1411"), "1411");
        assert_eq!(trim_trailing_zeros("0.005"), "0.005");
        // A zero that is not after a decimal point is part of the number.
        assert_eq!(trim_trailing_zeros("100"), "100");
        assert_eq!(trim_trailing_zeros("10.0"), "10");
    }

    /// A formatter is only useful if it is total. Non-finite input reaches these from
    /// the model in exactly one case — a crossover that does not exist — and it must
    /// not panic on the way to being drawn.
    #[test]
    fn non_finite_input_produces_a_string_rather_than_a_panic() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let _ = signed_percent(value);
            let _ = seconds(value);
            let _ = signed_seconds(value);
            let _ = clock_seconds(value);
            let _ = milliseconds_per_step(value);
        }
    }
}
