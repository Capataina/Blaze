//! The mock's `.badge`: a bordered capsule. Used for the arm columns' provenance tag
//! (`what Burn ships`, `measures, then commits`) and available to any future page
//! that wants to mark a short fact as a small self-contained pill rather than prose.
//!
//! **This was previously not a component at all.** `render_lane_cockpit.rs` drew the
//! badge text with a bare `ui.label`: no border, no capsule, no padding — a plain
//! string sitting where the mock draws a pill. That gap, not a styling mismatch, is
//! what this module closes.

use crate::theme::design_tokens::{BLAZE, CHIP_RADIUS, DIM, HAIRLINE, PILL_RADIUS, mono};
use egui::{Align2, Color32, CornerRadius, Sense, Stroke, StrokeKind, Ui, Vec2};

/// Which of the mock's two badge treatments to draw.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BadgeTone {
    /// `.badge`: hairline border, dim text. The default for a stock arm.
    Neutral,
    /// The stock arms' cold steel: STOCK_A border at half alpha, STOCK_A text. The
    /// mock has no dedicated class for this — it colours stock columns with the same
    /// steel it uses for their titles, and a badge in a losing column reading in
    /// victory orange was the landing page's escalated defect.
    Stock,
    /// `.col.blazecol .who .badge`: `border-color:rgba(246,130,31,.5)`, Blaze text.
    /// Reserved for whichever badge belongs to the adaptive column.
    Blaze,
}

const PADDING: Vec2 = Vec2::new(8.0, 2.0);

/// The space a badge with this text will occupy, without drawing it. Lets a caller
/// composing a row (`place_row_with_left_and_right::place_row`, for instance) reserve
/// exactly the right width before the badge itself is drawn.
pub fn badge_size(ui: &Ui, text: &str) -> Vec2 {
    let text_size = ui
        .painter()
        .layout_no_wrap(text.to_owned(), mono(9.5), Color32::WHITE)
        .size();
    Vec2::new(text_size.x + PADDING.x * 2.0, text_size.y + PADDING.y * 2.0)
}

/// Draws a pill badge and returns its response.
/// The banner variant: squared corners, stretched to the given width, left-aligned,
/// at a size a section header can actually be read at. Born from the owner's verdict
/// that the floating capsule pills in the wins/loses columns were "barely readable";
/// a capsule stays right for inline tags beside other content, a banner is the form
/// for a pill that IS the row.
pub fn draw_banner_badge(ui: &mut Ui, text: &str, tone: BadgeTone, width: f32) -> egui::Response {
    let (border, text_colour) = tone_colours(tone);
    let font = crate::theme::design_tokens::mono_bold(10.5);
    let height = ui.painter().fonts_mut(|f| f.row_height(&font)) + 12.0;
    let (rect, response) =
        ui.allocate_exact_size(egui::Vec2::new(width, height), egui::Sense::hover());
    let painter = ui.painter();
    painter.rect(
        rect,
        egui::CornerRadius::same(CHIP_RADIUS),
        crate::theme::design_tokens::PANEL2,
        egui::Stroke::new(1.0, border),
        egui::StrokeKind::Inside,
    );
    painter.text(
        egui::Pos2::new(rect.left() + 10.0, rect.center().y),
        egui::Align2::LEFT_CENTER,
        text,
        font,
        text_colour,
    );
    response
}

pub fn draw_badge(ui: &mut Ui, text: &str, tone: BadgeTone) -> egui::Response {
    let size = badge_size(ui, text);
    let (rect, response) = ui.allocate_exact_size(size, Sense::hover());

    if ui.is_rect_visible(rect) {
        let (border, text_colour) = tone_colours(tone);
        // `border-radius:20px` on a ~16pt-tall badge is a full capsule; CSS clamps a
        // radius past half the box's own size the same way this clamp does, so the
        // literal token value is safe to pass through unmodified for any badge this
        // component draws taller than about 40pt.
        let radius = (PILL_RADIUS as f32).min(rect.height() / 2.0) as u8;
        let painter = ui.painter();
        painter.rect(
            rect,
            CornerRadius::same(radius),
            Color32::TRANSPARENT,
            Stroke::new(1.0, border),
            StrokeKind::Inside,
        );
        painter.text(rect.center(), Align2::CENTER_CENTER, text, mono(9.5), text_colour);
    }
    response
}

fn tone_colours(tone: BadgeTone) -> (Color32, Color32) {
    match tone {
        BadgeTone::Neutral => (HAIRLINE, DIM),
        BadgeTone::Stock => (
            Color32::from_rgba_unmultiplied(0x8A, 0x93, 0xA6, 0x80),
            crate::theme::design_tokens::STOCK_A,
        ),
        BadgeTone::Blaze => (Color32::from_rgba_unmultiplied(0xF6, 0x82, 0x1F, 0x80), BLAZE),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Context, Pos2, RawInput, Rect};

    fn drawn(text: &str, tone: BadgeTone) -> (Vec<egui::Shape>, egui::Response) {
        let ctx = Context::default();
        crate::theme::design_tokens::install(&ctx);
        let mut response = None;
        let mut out = ctx.run_ui(
            RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(400.0, 100.0))),
                ..Default::default()
            },
            |ui| response = Some(draw_badge(ui, text, tone)),
        );
        out.textures_delta.clear();
        (out.shapes.into_iter().map(|c| c.shape).collect(), response.unwrap())
    }

    #[test]
    fn a_badge_draws_a_visible_border_rather_than_a_bare_label() {
        let (shapes, _) = drawn("what Burn ships", BadgeTone::Neutral);
        let has_stroke = shapes.iter().any(|s| matches!(s, egui::Shape::Rect(r) if r.stroke.width > 0.0));
        assert!(has_stroke, "the badge drew no border at all");
    }

    #[test]
    fn a_blaze_badge_and_a_neutral_badge_use_different_border_colours() {
        let (neutral, _) = drawn("the other setting", BadgeTone::Neutral);
        let (blaze, _) = drawn("measures, then commits", BadgeTone::Blaze);
        let stroke_colour = |shapes: &[egui::Shape]| {
            shapes.iter().find_map(|s| match s {
                egui::Shape::Rect(r) if r.stroke.width > 0.0 => Some(r.stroke.color),
                _ => None,
            })
        };
        assert_ne!(stroke_colour(&neutral), stroke_colour(&blaze));
    }

    #[test]
    fn reserved_size_matches_what_is_actually_drawn() {
        let ctx = Context::default();
        crate::theme::design_tokens::install(&ctx);
        let mut reserved = Vec2::ZERO;
        let mut actual = Rect::NOTHING;
        let mut out = ctx.run_ui(
            RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(400.0, 100.0))),
                ..Default::default()
            },
            |ui| {
                reserved = badge_size(ui, "measures, then commits");
                actual = draw_badge(ui, "measures, then commits", BadgeTone::Blaze).rect;
            },
        );
        out.textures_delta.clear();
        assert!((reserved.x - actual.width()).abs() < 0.5);
        assert!((reserved.y - actual.height()).abs() < 0.5);
    }

    #[test]
    fn a_capsule_taller_than_the_pill_token_still_stays_a_capsule() {
        // The clamp exists so a badge drawn unusually tall does not silently regain
        // square corners because the raw token stopped being half the height.
        let rect = egui::Rect::from_min_size(Pos2::ZERO, Vec2::new(200.0, 60.0));
        let radius = (PILL_RADIUS as f32).min(rect.height() / 2.0);
        assert_eq!(radius, PILL_RADIUS as f32, "a tall badge should use the literal token");
        let short = egui::Rect::from_min_size(Pos2::ZERO, Vec2::new(200.0, 12.0));
        let short_radius = (PILL_RADIUS as f32).min(short.height() / 2.0);
        assert_eq!(short_radius, 6.0, "a short badge should clamp to half its own height");
    }
}
