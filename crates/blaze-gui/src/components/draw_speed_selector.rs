//! The transport's segmented speed control: `.speed`, one bordered container holding
//! borderless segments — not three separate buttons that happen to sit beside each
//! other.
//!
//! **What this replaces.** `render_lane_cockpit` drew the 1x/5x/25x row as three
//! independent `ui.selectable_label` calls, each with its own implicit hit box and no
//! shared border. The mock's `.speed{border:1px solid var(--line);border-radius:8px;
//! overflow:hidden}` is one container; only the selected segment gets a fill
//! (`rgba(246,130,31,.15)`, [`design_tokens::ACCENT_TINT_15`]).
//!
//! **Known simplification.** The container's own rounded corners are not used to clip
//! the selected segment's fill, so a fill on the leftmost or rightmost segment can
//! draw very slightly past the container's rounded corner. The mock's `overflow:
//! hidden` does this for free in CSS; egui has no per-shape clip-to-rounded-rect
//! primitive cheap enough to reach for here, and the visible difference is under a
//! point at [`design_tokens::BUTTON_RADIUS`]. Revisit if a future pass adds a general
//! rounded-clip helper for another component that needs it more.

use crate::components::ease_hover::hover_t;
use crate::theme::design_tokens::{
    ACCENT_TINT_15, BLAZE, BUTTON_RADIUS, HAIRLINE, MUTED, lerp_colour, mono, with_opacity,
};
use egui::{Align2, Color32, CornerRadius, Pos2, Rect, Sense, Stroke, StrokeKind, Ui, Vec2};

const PADDING: Vec2 = Vec2::new(13.0, 7.0);

/// How strong a hovered segment's tint is, against the selected segment's own fill.
///
/// Deliberately well below 1.0: at full strength a hovered segment is indistinguishable
/// from the selected one, so a pointer resting on the control would make it look as
/// though two speeds were active at once. Roughly half reads clearly as a hover while
/// leaving the selection unambiguous.
const HOVER_TINT_STRENGTH: f32 = 0.45;

/// Draws the segmented control and returns the value that was clicked, if any.
///
/// `options` is `(value, label)` pairs in display order; `selected` is the value
/// currently active. Comparing `f64` by exact equality is safe here because every
/// caller passes the same literal it stores, never a value computed by arithmetic.
pub fn draw_speed_selector(ui: &mut Ui, options: &[(f64, &str)], selected: f64) -> Option<f64> {
    let font = mono(11.5);
    let row_height = ui.painter().fonts_mut(|f| f.row_height(&font));
    let widths: Vec<f32> = options
        .iter()
        .map(|(_, label)| {
            ui.painter()
                .layout_no_wrap((*label).to_string(), font.clone(), Color32::WHITE)
                .size()
                .x
                + PADDING.x * 2.0
        })
        .collect();
    let total_width: f32 = widths.iter().sum();
    let height = row_height + PADDING.y * 2.0;
    let (rect, _outer_response) = ui.allocate_exact_size(Vec2::new(total_width, height), Sense::hover());

    let mut picked = None;
    if ui.is_rect_visible(rect) {
        let mut x = rect.left();
        for ((value, label), width) in options.iter().zip(widths.iter()) {
            let seg_rect = Rect::from_min_size(Pos2::new(x, rect.top()), Vec2::new(*width, rect.height()));
            let seg_response =
                ui.interact(seg_rect, ui.id().with(("speed-segment", *label)), Sense::click());
            let is_selected = (*value - selected).abs() < f64::EPSILON;

            // An unselected segment warms on hover, which it previously did not do at
            // all — this was the one interactive component in the app with no hover
            // feedback whatsoever, so a pointer moving across the transport got a
            // response from the buttons either side of it and nothing from the speed
            // control between them. The tint is the selected segment's own fill at
            // partial strength, so hovering reads as previewing the selection rather
            // than as a separate state, and the text warms toward Blaze with it.
            let warmth = hover_t(ui, seg_response.id.with("hover"), seg_response.hovered());
            let painter = ui.painter();
            if is_selected {
                painter.rect_filled(seg_rect, CornerRadius::ZERO, ACCENT_TINT_15);
            } else if warmth > 0.0 {
                painter.rect_filled(
                    seg_rect,
                    CornerRadius::ZERO,
                    with_opacity(ACCENT_TINT_15, warmth * HOVER_TINT_STRENGTH),
                );
            }
            let text_colour = if is_selected {
                BLAZE
            } else {
                lerp_colour(MUTED, BLAZE, warmth)
            };
            painter.text(seg_rect.center(), Align2::CENTER_CENTER, *label, font.clone(), text_colour);

            if seg_response.clicked() {
                picked = Some(*value);
            }
            x += width;
        }
        // The shared border, painted last so it sits over any segment fill rather
        // than under it.
        ui.painter().rect(
            rect,
            CornerRadius::same(BUTTON_RADIUS),
            Color32::TRANSPARENT,
            Stroke::new(1.0, HAIRLINE),
            StrokeKind::Inside,
        );
    }
    picked
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Context, Event, PointerButton, RawInput};

    const OPTIONS: [(f64, &str); 3] = [(1.0, "1x"), (5.0, "5x"), (25.0, "25x")];

    /// Draws the control across two frames, with a click at `click_at` landing on the
    /// second, and returns whatever the second frame's draw reported.
    fn click(selected: f64, click_at: Option<Pos2>) -> Option<f64> {
        let ctx = Context::default();
        crate::theme::design_tokens::install(&ctx);
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(400.0, 100.0));
        let mut picked = None;

        let mut first = ctx.run_ui(RawInput { screen_rect: Some(screen), ..Default::default() }, |ui| {
            draw_speed_selector(ui, &OPTIONS, selected);
        });
        first.textures_delta.clear();

        let events = match click_at {
            Some(pos) => vec![
                Event::PointerMoved(pos),
                Event::PointerButton { pos, button: PointerButton::Primary, pressed: true, modifiers: Default::default() },
                Event::PointerButton { pos, button: PointerButton::Primary, pressed: false, modifiers: Default::default() },
            ],
            None => Vec::new(),
        };
        let mut second = ctx.run_ui(RawInput { screen_rect: Some(screen), events, ..Default::default() }, |ui| {
            picked = draw_speed_selector(ui, &OPTIONS, selected);
        });
        second.textures_delta.clear();
        picked
    }

    #[test]
    fn a_click_on_the_middle_segment_reports_its_value() {
        // The three segments sit left to right from x=0; the widest label ("25x")
        // makes each roughly 45-55pt wide, so a click near y=10 and well inside the
        // second segment lands on "5x" for any reasonable font metrics.
        let picked = click(1.0, Some(Pos2::new(60.0, 10.0)));
        assert_eq!(picked, Some(5.0), "a click in the middle segment did not select 5x");
    }

    #[test]
    fn clicking_the_already_selected_segment_still_reports_it() {
        // Every option is independently clickable, including the one already active,
        // which matters because the caller (not this widget) decides whether that is
        // a no-op.
        let picked = click(1.0, Some(Pos2::new(15.0, 10.0)));
        assert_eq!(picked, Some(1.0));
    }

    #[test]
    fn a_click_past_the_control_selects_nothing() {
        let picked = click(1.0, Some(Pos2::new(390.0, 10.0)));
        assert_eq!(picked, None);
    }

    #[test]
    fn no_click_leaves_the_selection_untouched() {
        let picked = click(5.0, None);
        assert_eq!(picked, None);
    }
}
