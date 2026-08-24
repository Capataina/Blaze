//! One eased hover curve, for every hover in the app.
//!
//! **What this replaces is not a duplicated constant but three different behaviours.**
//! Before this existed, a pointer moving across the app met hovers that behaved in
//! three incompatible ways, and the inconsistency was invisible in any single
//! screenshot:
//!
//! ```text
//!   instant     buttons, the rail's nav rows       state flipped between two frames
//!   linear      the landing cards, the fusion      eased in time, but on a straight
//!               panels, the diverging bars         line, so it starts and stops at
//!                                                  full speed
//!   absent      the speed selector's segments      no hover feedback at all
//! ```
//!
//! The mock has exactly one hover behaviour — `transition:.18s` on a CSS easing curve
//! — and the curve is the half that the eye actually reads. `Context::animate_bool_with_time`
//! interpolates **linearly**, which is why routing everything through it was not enough
//! on its own: same duration, wrong shape. This is the same correction the rail's width
//! curve already carries, generalised to every other hover rather than left as one
//! page's fix.
//!
//! **Reduced motion is deliberately not honoured here, and the precedent was split.**
//! The rail's width respects the flag; the fusion panels' border warmth never did. The
//! rule this settles on: *motion that moves something* respects reduced motion, because
//! travel across the screen is what the setting exists to suppress, while *a hover
//! tint responding to the pointer* does not, because it is feedback about where the
//! pointer is rather than movement, and suppressing it makes the interface feel broken
//! rather than calm.
//!
//! **One known gap in that rule, stated rather than assumed away.** `draw_button` moves
//! geometry on hover — the mock's `translateY(-1px)` — and does *not* gate it on
//! reduced motion, because `draw_button` takes no such parameter and never has. The
//! lift is one point and predates this module, so nothing regressed when the hover
//! became eased; what is true is that the app currently applies the "motion that moves"
//! half of this rule at the rail and nowhere else. Closing it means threading
//! `reduced_motion` through `draw_button`'s signature to all of its call sites, which is
//! a wider change than the motion unification it was found during. An earlier draft of
//! this paragraph claimed the button already did this; it did not, and a false safety
//! claim in a doc comment is worse than the gap it was describing.

use crate::theme::design_tokens::{MOTION_HOVER_SECONDS, RAIL_EASING, ease};
use egui::Ui;

/// How far into its hover a thing is, in `0..=1`, on the app's shared curve and tempo.
///
/// `id` must be stable across frames and unique to the hovered thing; `ui.id().with(..)`
/// is the usual source. The returned value is `0.0` at rest and `1.0` fully hovered,
/// and every value between is a real interpolation rather than a step — pass it
/// straight to [`crate::theme::design_tokens::lerp_colour`] or scale an offset by it.
///
/// Easing an *out* transition uses the same curve as easing in. CSS's `transition`
/// shorthand does exactly that, and the alternative — a separate reverse curve — is a
/// refinement no call site in this app has asked for.
pub fn hover_t(ui: &Ui, id: egui::Id, hovered: bool) -> f32 {
    let linear = ui
        .ctx()
        .animate_bool_with_time(id, hovered, MOTION_HOVER_SECONDS);
    ease(RAIL_EASING, linear)
}

/// The eased curve for a hover whose state is read from the *previous* frame's
/// rectangle rather than from a `Response`.
///
/// Several call sites cannot use a `Response`, because the thing that reacts to the
/// hover — a `Frame`'s border colour — has to be chosen *before* the contents that
/// determine its rectangle are laid out. Those sites store last frame's rect and test
/// the pointer against it, which costs one frame of latency on a
/// [`MOTION_HOVER_SECONDS`] ease and is not perceptible. This wrapper exists so they
/// share the curve rather than reimplementing the read.
pub fn hover_t_from_previous_rect(ui: &Ui, id: egui::Id) -> f32 {
    let previous: Option<egui::Rect> = ui.ctx().memory(|m| m.data.get_temp(id));
    let pointer = ui.ctx().pointer_hover_pos();
    let hovered = matches!((previous, pointer), (Some(r), Some(p)) if r.contains(p));
    hover_t(ui, id.with("hover-ease"), hovered)
}

/// Stores this frame's rectangle for [`hover_t_from_previous_rect`] to read next frame.
pub fn remember_hover_rect(ui: &Ui, id: egui::Id, rect: egui::Rect) {
    ui.ctx().memory_mut(|m| m.data.insert_temp(id, rect));
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Context, Id, RawInput, Rect, Pos2, Vec2};

    const DT: f32 = 0.016;

    /// Runs one frame per entry in `schedule`, using that entry as the hovered state,
    /// and returns what each frame reported. A real `Context` is used rather than a
    /// stub because the whole behaviour under test lives in egui's animation state.
    ///
    /// **Every schedule here starts with at least one unhovered frame**, and that is
    /// not incidental. `animate_bool_with_time` initialises an id it has never seen to
    /// its target value rather than animating toward it, so a probe that is hovered on
    /// its very first frame legitimately reports `1.0` — there is no previous state to
    /// ease from. Any test that skipped the resting frame would be measuring that
    /// initialisation instead of the curve, and would report "no easing" against a
    /// perfectly good implementation.
    fn run(schedule: &[bool]) -> Vec<f32> {
        let ctx = Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(200.0, 100.0));
        let mut seen = Vec::new();
        for hovered in schedule {
            let mut out = ctx.run_ui(
                RawInput {
                    screen_rect: Some(screen),
                    predicted_dt: DT,
                    ..Default::default()
                },
                |ui| seen.push(hover_t(ui, Id::new("probe"), *hovered)),
            );
            out.textures_delta.clear();
        }
        seen
    }

    /// A schedule of one resting frame followed by `frames` hovered ones.
    fn entering(frames: usize) -> Vec<f32> {
        let mut schedule = vec![false];
        schedule.extend(std::iter::repeat_n(true, frames));
        run(&schedule)
    }

    #[test]
    fn a_hover_starts_at_rest_and_reaches_full_warmth() {
        let seen = entering(40);
        assert_eq!(seen[0], 0.0, "the resting frame was already warm");
        // One frame in, the curve has barely left the ground. The bound is the
        // *linear* position at the same instant (0.016/0.18 = 0.089): an eased-out
        // curve starts slower than the straight line, so a first hovered frame at or
        // past the linear position would mean the easing is not being applied.
        assert!(
            seen[1] > 0.0 && seen[1] < DT / MOTION_HOVER_SECONDS,
            "the first hovered frame reported {}, which is not below the linear ramp's {}",
            seen[1],
            DT / MOTION_HOVER_SECONDS
        );
        assert_eq!(
            *seen.last().unwrap(),
            1.0,
            "the hover never reached full warmth within {MOTION_HOVER_SECONDS}s"
        );
    }

    #[test]
    fn an_unhovered_thing_stays_completely_cold() {
        assert!(run(&[false; 20]).iter().all(|t| *t == 0.0));
    }

    /// Leaving eases too, rather than the tint being dropped the moment the pointer
    /// moves off. This is the half a `if hovered { A } else { B }` implementation
    /// always misses.
    #[test]
    fn leaving_a_hover_eases_back_out_rather_than_snapping() {
        let mut schedule = vec![false];
        schedule.extend(std::iter::repeat_n(true, 40));
        schedule.extend(std::iter::repeat_n(false, 40));
        let seen = run(&schedule);
        assert_eq!(seen[40], 1.0, "the hover never reached full warmth to leave from");
        assert!(
            seen[42] > 0.0 && seen[42] < 1.0,
            "leaving snapped rather than easing: {} two frames after the pointer left",
            seen[42]
        );
        assert_eq!(*seen.last().unwrap(), 0.0, "the hover never finished cooling");
    }

    /// The reason this module exists rather than a bare `animate_bool_with_time` call.
    /// A linear ramp's samples are evenly spaced; an eased one's are not, and the
    /// difference is what separates the mock's motion from the port's.
    /// The reason this module exists rather than a bare `animate_bool_with_time` call.
    /// A linear ramp's samples are evenly spaced; an eased one's are not, and the
    /// difference is what separates the mock's motion from the port's.
    #[test]
    fn the_curve_is_eased_rather_than_linear() {
        let seen = entering(40);
        assert!(
            seen.iter().any(|t| *t > 0.0 && *t < 1.0),
            "the hover reached full warmth in a single frame, so nothing was eased"
        );
        // Every sample is compared against the straight line it would have followed
        // under the linear implementation. `RAIL_EASING` starts slow and overshoots
        // the line in the middle, so the two ramps must part company measurably
        // somewhere — an assertion a linear implementation cannot pass, because for it
        // the gap is zero at every sample.
        let biggest_gap = seen
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let elapsed = i.saturating_sub(1) as f32 * DT;
                let linear = (elapsed / MOTION_HOVER_SECONDS).clamp(0.0, 1.0);
                (t - linear).abs()
            })
            .fold(0.0f32, f32::max);
        assert!(
            biggest_gap > 0.05,
            "the ramp stays within {biggest_gap} of linear, so the easing curve is not being applied"
        );
    }

    #[test]
    fn the_curve_never_leaves_the_unit_interval_or_moves_backwards() {
        let seen = entering(40);
        for pair in seen.windows(2) {
            assert!((0.0..=1.0).contains(&pair[1]), "hover left 0..=1 at {}", pair[1]);
            assert!(
                pair[1] >= pair[0] - 1e-6,
                "the hover went backwards, {} then {}",
                pair[0],
                pair[1]
            );
        }
    }

    /// A remembered rectangle is what the deferred-frame call sites read, so the pair
    /// has to round-trip. With no pointer in the input there is no hover, which is the
    /// case that must not warm anything.
    #[test]
    fn a_remembered_rectangle_with_no_pointer_over_it_reports_no_hover() {
        let ctx = Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(200.0, 100.0));
        let id = Id::new("deferred");
        let mut seen = 1.0;
        for _ in 0..3 {
            let mut out = ctx.run_ui(
                RawInput { screen_rect: Some(screen), ..Default::default() },
                |ui| {
                    seen = hover_t_from_previous_rect(ui, id);
                    remember_hover_rect(ui, id, Rect::from_min_size(Pos2::ZERO, Vec2::new(50.0, 20.0)));
                },
            );
            out.textures_delta.clear();
        }
        assert_eq!(seen, 0.0);
    }
}
