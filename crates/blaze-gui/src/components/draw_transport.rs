//! The transport: play/pause, speed, restart — one control group for every page that
//! drives a simulated clock.
//!
//! **Three pages hand-rolled this, and they disagreed about the app's own speeds.** The
//! headline lane and both guessed-a-setting lanes offered `1x / 5x / 25x`; the
//! experiment designer offered `1x / 5x / 12x / 25x`. So the same interface element
//! gave a viewer a different set of choices depending which page they were on, and the
//! most useful middle speed existed on exactly one of the four pages that has a
//! transport.
//!
//! [`SPEEDS`] settles that at four everywhere. Nothing loses an option: the lanes gain
//! `12x`, which is the speed at which a 1200-step race is watchable without becoming a
//! blur, and the designer is unchanged.
//!
//! **A page keeps its own row, and that is deliberate.** The three call sites sit in
//! genuinely different layouts — the headline lane pins a forecast readout to the right
//! edge through `place_row`, the guessed lanes trail a truncating verdict sentence, the
//! designer stacks the group under a heading in a wrapping row — and none of that is
//! transport behaviour. This component draws the three controls into whatever layout
//! the caller has already opened; the caller owns everything around them.
//!
//! **Restart is returned rather than taken as a callback.** The obvious signature takes
//! an `on_restart: impl FnOnce()`, and it cannot be used: every caller's `playing` and
//! `speed` are fields of the same state struct the restart closure would have to borrow
//! mutably, so the closure form is a borrow conflict at all three call sites. Returning
//! a flag lets the caller act after the borrows end, and it is the shape that composes
//! with `&mut self` state.

use crate::components::draw_button::{self, ButtonKind, draw_button};
use crate::components::draw_speed_selector::draw_speed_selector;
use egui::Ui;

/// The app's speed choices, in display order.
///
/// `12x` is the one that was missing from three of the four pages. Below it a
/// thousand-step race takes long enough that a viewer stops watching; above it the
/// planner's settle passes too fast to see, which is the event the lanes exist to show.
pub const SPEEDS: [(f64, &str); 4] = [(1.0, "1x"), (5.0, "5x"), (12.0, "12x"), (25.0, "25x")];

/// The height the transport row needs, measured from the real font rather than assumed.
///
/// A literal here is a claim about a typeface, and this crate has already had every
/// hardcoded height reserve in the app called in at once by a font swap — the recorded
/// trap names `CONTROLS_HEIGHT: f32 = 40.0` specifically. The floor is a minimum, not
/// the answer.
pub fn transport_height(ui: &Ui) -> f32 {
    draw_button::button_height(ui, ButtonKind::Compact).max(24.0)
}

/// Draws pause/play, the speed selector and restart, in that order, and reports whether
/// restart was pressed this frame.
///
/// `playing` and `speed` are updated in place. The order is the mock's own and is now
/// the same on every page: the designer used to draw restart before the speed selector,
/// which put the destructive control between the two that are adjusted constantly.
pub fn draw_transport(ui: &mut Ui, playing: &mut bool, speed: &mut f64) -> bool {
    let label = if *playing { "Pause" } else { "Play" };
    if draw_button(ui, label, ButtonKind::Compact).clicked() {
        *playing = !*playing;
    }
    ui.add_space(8.0);
    if let Some(picked) = draw_speed_selector(ui, &SPEEDS, *speed) {
        *speed = picked;
    }
    ui.add_space(8.0);
    draw_button(ui, "Restart", ButtonKind::Compact).clicked()
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Context, Event, PointerButton, Pos2, RawInput, Rect, Vec2};

    /// Draws the transport across two frames with an optional click on the second, and
    /// returns the state afterwards plus whether restart fired.
    fn interact(
        mut playing: bool,
        mut speed: f64,
        click_at: Option<Pos2>,
    ) -> (bool, f64, bool) {
        let ctx = Context::default();
        crate::theme::design_tokens::install(&ctx);
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(600.0, 100.0));
        let mut restarted = false;

        let mut first = ctx.run_ui(
            RawInput { screen_rect: Some(screen), ..Default::default() },
            |ui| {
                ui.horizontal(|ui| {
                    draw_transport(ui, &mut playing, &mut speed);
                });
            },
        );
        first.textures_delta.clear();

        let events = match click_at {
            Some(pos) => vec![
                Event::PointerMoved(pos),
                Event::PointerButton {
                    pos,
                    button: PointerButton::Primary,
                    pressed: true,
                    modifiers: Default::default(),
                },
                Event::PointerButton {
                    pos,
                    button: PointerButton::Primary,
                    pressed: false,
                    modifiers: Default::default(),
                },
            ],
            None => Vec::new(),
        };
        let mut second = ctx.run_ui(
            RawInput { screen_rect: Some(screen), events, ..Default::default() },
            |ui| {
                ui.horizontal(|ui| {
                    restarted = draw_transport(ui, &mut playing, &mut speed);
                });
            },
        );
        second.textures_delta.clear();
        (playing, speed, restarted)
    }

    /// The whole reason this component exists: one speed list, everywhere.
    #[test]
    fn the_shared_speed_list_carries_the_middle_speed_the_lanes_were_missing() {
        let values: Vec<f64> = SPEEDS.iter().map(|(v, _)| *v).collect();
        assert_eq!(values, vec![1.0, 5.0, 12.0, 25.0]);
        assert!(values.contains(&12.0), "the designer's middle speed did not survive");
    }

    #[test]
    fn the_speeds_are_ordered_and_their_labels_match_their_values() {
        for pair in SPEEDS.windows(2) {
            assert!(pair[0].0 < pair[1].0, "the speed list is not ascending");
        }
        for (value, label) in SPEEDS {
            assert_eq!(
                label,
                format!("{}x", value as u64),
                "the label and the value disagree"
            );
        }
    }

    /// A click on the leftmost control toggles play, and nothing else moves.
    #[test]
    fn clicking_pause_toggles_play_without_touching_the_speed() {
        let (playing, speed, restarted) = interact(true, 5.0, Some(Pos2::new(20.0, 10.0)));
        assert!(!playing, "pause did not stop the race");
        assert_eq!(speed, 5.0, "pausing changed the speed");
        assert!(!restarted, "pausing reported a restart");
    }

    #[test]
    fn a_frame_with_no_click_changes_nothing() {
        let (playing, speed, restarted) = interact(true, 5.0, None);
        assert!(playing);
        assert_eq!(speed, 5.0);
        assert!(!restarted);
    }

    /// Restart is reported rather than performed, so a caller holding `&mut state` can
    /// act on it after the field borrows have ended.
    #[test]
    fn restart_is_reported_to_the_caller_when_its_button_is_pressed() {
        // Restart is the last control. Sweep across the row to find it rather than
        // asserting a pixel, since its position depends on the measured font.
        let found = (0..60).map(|i| 20.0 + i as f32 * 10.0).any(|x| {
            let (_, _, restarted) = interact(true, 5.0, Some(Pos2::new(x, 10.0)));
            restarted
        });
        assert!(found, "no point along the transport row reported a restart");
    }

    /// A click past every control does nothing, which is what proves the sweep above
    /// found a real button rather than an over-wide hit box.
    #[test]
    fn a_click_past_the_whole_row_reports_nothing() {
        let (playing, speed, restarted) = interact(true, 5.0, Some(Pos2::new(580.0, 10.0)));
        assert!(playing);
        assert_eq!(speed, 5.0);
        assert!(!restarted);
    }

    /// The reserved height is measured, not asserted, so a typeface change moves it.
    #[test]
    fn the_reserved_height_comes_from_the_font_and_clears_the_floor() {
        let ctx = Context::default();
        crate::theme::design_tokens::install(&ctx);
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(600.0, 100.0));
        let mut height = 0.0;
        let mut out = ctx.run_ui(
            RawInput { screen_rect: Some(screen), ..Default::default() },
            |ui| height = transport_height(ui),
        );
        out.textures_delta.clear();
        assert!(height >= 24.0, "the transport height fell below its own floor: {height}");
        assert!(height < 80.0, "the transport height is implausibly large: {height}");
    }
}
