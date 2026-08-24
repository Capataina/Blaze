//! A string drawn glyph by glyph with extra space after each one, standing in for
//! CSS `letter-spacing`, which egui has no primitive for.
//!
//! The mock uses it on every uppercase mono label: the landing page's kicker
//! (`.kick{letter-spacing:.22em}`), the chart headers (`.ch-head h3{.08em}`), the arm
//! columns' title row (`.col .who{.05em}`), and the rail's wordmark
//! (`.mark .word{.14em}`). Left un-ported, every one of those reads as visibly
//! cramped next to the mock: at 11pt mono, `.22em` alone is a spacing of about
//! 2.4pt after every character, which is close to a whole glyph's width again.

use egui::{Align, Align2, Color32, FontId, Painter, Pos2, Rect, Sense, Ui, Vec2};

/// The extra space to insert between glyphs for a CSS `em` value at a given font
/// size, matching how the mock expresses every letter-spacing rule it uses.
pub fn em_spacing(font_size: f32, em: f32) -> f32 {
    font_size * em
}

/// Draws `text` with `extra_spacing` points inserted after every glyph, anchored at
/// `pos` the way [`Painter::text`] anchors an ordinary string.
///
/// Returns the total width consumed (every glyph's own advance, plus the inserted
/// spacing between them), so a caller reserving layout space for a letter-spaced
/// label has a real number instead of a guess.
pub fn draw_letter_spaced_text(
    painter: &Painter,
    pos: Pos2,
    anchor: Align2,
    text: &str,
    font: FontId,
    colour: Color32,
    extra_spacing: f32,
) -> f32 {
    let chars: Vec<char> = text.chars().collect();
    if chars.is_empty() {
        return 0.0;
    }
    let widths: Vec<f32> = painter.fonts_mut(|f| chars.iter().map(|c| f.glyph_width(&font, *c)).collect());
    let total_width: f32 = widths.iter().sum::<f32>() + extra_spacing * (chars.len() - 1) as f32;

    let start_x = match anchor.x() {
        Align::Min => pos.x,
        Align::Center => pos.x - total_width / 2.0,
        Align::Max => pos.x - total_width,
    };
    // Every glyph is painted left-anchored at its own computed x; only the block's
    // vertical placement inherits the caller's anchor.
    let per_glyph_anchor = Align2([Align::Min, anchor.y()]);
    let mut x = start_x;
    for (c, w) in chars.iter().zip(widths.iter()) {
        painter.text(Pos2::new(x, pos.y), per_glyph_anchor, c.to_string(), font.clone(), colour);
        x += w + extra_spacing;
    }
    total_width
}

/// The width [`draw_letter_spaced_text`] would consume, without drawing anything.
/// Lets a caller reserve layout space (a row's `right_width`, a clip rect) before the
/// label itself is painted.
pub fn letter_spaced_width(painter: &Painter, text: &str, font: FontId, extra_spacing: f32) -> f32 {
    let chars: Vec<char> = text.chars().collect();
    if chars.is_empty() {
        return 0.0;
    }
    let sum: f32 = painter.fonts_mut(|f| chars.iter().map(|c| f.glyph_width(&font, *c)).sum());
    sum + extra_spacing * (chars.len() - 1) as f32
}

/// Draws a left-anchored, vertically centred letter-spaced label as a self-contained
/// widget: it allocates its own space and paints itself, the way `ui.label` does for
/// an ordinary string. Every call site that only wants "a letter-spaced label, here,
/// in the normal flow" goes through this rather than repeating the
/// allocate-then-paint pair by hand.
pub fn draw_letter_spaced_label(
    ui: &mut Ui,
    text: &str,
    font: FontId,
    colour: Color32,
    extra_spacing: f32,
) -> egui::Response {
    let width = letter_spaced_width(ui.painter(), text, font.clone(), extra_spacing);
    let height = ui.painter().fonts_mut(|f| f.row_height(&font));
    let (rect, response) = ui.allocate_exact_size(Vec2::new(width, height), Sense::hover());
    if ui.is_rect_visible(rect) {
        draw_letter_spaced_text(ui.painter(), rect.left_center(), Align2::LEFT_CENTER, text, font, colour, extra_spacing);
    }
    response
}

/// The same widget, truncated to `max_width` rather than reserving its full natural
/// width.
///
/// **Why this exists as a separate function rather than a clip on the one above.** A
/// letter-spaced run cannot wrap, so a label wider than the row it sits in would
/// otherwise paint straight over whatever comes after it — the arm columns' title
/// does exactly that against its own badge at the narrowest supported window. The
/// fix needs a real numeric bound, and `ui.max_rect()` is not reliably one: inside an
/// auto-growing `Layout::top_down` container (`render_research_page::column`, among
/// others) it can report a rect that has not grown to its content yet, and clipping
/// to that silently erases the label instead of merely truncating it — the defect
/// this function replaced. So the bound is a plain `f32` the caller already knows
/// (`inner` minus whatever else shares the row), never inferred from the `Ui`.
pub fn draw_letter_spaced_label_bounded(
    ui: &mut Ui,
    text: &str,
    font: FontId,
    colour: Color32,
    extra_spacing: f32,
    max_width: f32,
) -> egui::Response {
    let natural_width = letter_spaced_width(ui.painter(), text, font.clone(), extra_spacing);
    let width = natural_width.min(max_width.max(0.0));
    let height = ui.painter().fonts_mut(|f| f.row_height(&font));
    let (rect, response) = ui.allocate_exact_size(Vec2::new(width, height), Sense::hover());
    if ui.is_rect_visible(rect) {
        let clip = Rect::from_min_size(rect.left_top(), Vec2::new(width, rect.height().max(height)));
        let painter = ui.painter().with_clip_rect(clip);
        draw_letter_spaced_text(&painter, rect.left_center(), Align2::LEFT_CENTER, text, font, colour, extra_spacing);
    }
    response
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Context, RawInput, Rect, Vec2};

    fn measure(text: &str, font: FontId, extra_spacing: f32) -> (f32, Vec<(String, Rect)>) {
        let ctx = Context::default();
        let mut width = 0.0;
        let mut out = ctx.run_ui(
            RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(400.0, 100.0))),
                ..Default::default()
            },
            |ui| {
                width = draw_letter_spaced_text(
                    ui.painter(),
                    Pos2::new(0.0, 20.0),
                    Align2::LEFT_TOP,
                    text,
                    font.clone(),
                    Color32::WHITE,
                    extra_spacing,
                );
            },
        );
        let mut found = Vec::new();
        collect_text(&out.shapes.iter().map(|c| c.shape.clone()).collect::<Vec<_>>(), &mut found);
        out.textures_delta.clear();
        (width, found)
    }

    fn collect_text(shapes: &[egui::Shape], out: &mut Vec<(String, Rect)>) {
        for shape in shapes {
            match shape {
                egui::Shape::Vec(children) => collect_text(children, out),
                egui::Shape::Text(t) => out.push((t.galley.text().to_string(), Rect::from_min_size(t.pos, t.galley.size()))),
                _ => {}
            }
        }
    }

    #[test]
    fn zero_extra_spacing_draws_the_same_number_of_glyphs_as_the_string() {
        let (_, drawn) = measure("BLAZE", egui::FontId::monospace(12.0), 0.0);
        assert_eq!(drawn.len(), 5, "expected one shape per glyph, got {}", drawn.len());
    }

    #[test]
    fn extra_spacing_widens_the_total_beyond_a_zero_spaced_draw() {
        let (tight, _) = measure("BLAZE", egui::FontId::monospace(12.0), 0.0);
        let (spaced, _) = measure("BLAZE", egui::FontId::monospace(12.0), 3.0);
        assert!(spaced > tight, "spaced ({spaced}) should exceed tight ({tight})");
        // Four gaps between five glyphs, at 3pt each.
        assert!((spaced - tight - 12.0).abs() < 0.5, "spaced - tight = {}", spaced - tight);
    }

    #[test]
    fn glyphs_are_drawn_left_to_right_in_increasing_x() {
        let (_, drawn) = measure("KICK", egui::FontId::monospace(11.5), em_spacing(11.5, 0.22));
        let mut xs: Vec<f32> = drawn.iter().map(|(_, r)| r.left()).collect();
        xs.sort_by(|a, b| a.total_cmp(b));
        for w in xs.windows(2) {
            assert!(w[1] > w[0] - 0.01, "glyphs are not strictly increasing in x: {xs:?}");
        }
    }

    #[test]
    fn an_empty_string_draws_nothing_and_reports_zero_width() {
        let (width, drawn) = measure("", egui::FontId::monospace(11.0), 5.0);
        assert_eq!(width, 0.0);
        assert!(drawn.is_empty());
    }

    #[test]
    fn em_spacing_scales_with_font_size() {
        assert_eq!(em_spacing(10.0, 0.1), 1.0);
        assert_eq!(em_spacing(20.0, 0.1), 2.0);
    }

    #[test]
    fn the_reserved_width_helper_agrees_with_what_drawing_actually_returns() {
        let ctx = Context::default();
        let font = egui::FontId::monospace(11.5);
        let mut reserved = 0.0;
        let mut drawn = 0.0;
        let mut out = ctx.run_ui(
            RawInput { screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(400.0, 100.0))), ..Default::default() },
            |ui| {
                reserved = letter_spaced_width(ui.painter(), "STOCK", font.clone(), 0.5);
                drawn = draw_letter_spaced_text(
                    ui.painter(),
                    Pos2::ZERO,
                    Align2::LEFT_TOP,
                    "STOCK",
                    font.clone(),
                    Color32::WHITE,
                    0.5,
                );
            },
        );
        out.textures_delta.clear();
        assert_eq!(reserved, drawn);
    }
}
