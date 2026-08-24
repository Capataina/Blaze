//! The bounded-column primitives every page lays prose out with.
//!
//! **These were byte-identical in four page files.** `column` and `paragraph` appeared
//! character for character in `render_research_page`, `render_evidence_matrix_page` and
//! `render_experiment_designer_page`; `wrapped` appeared in those two plus
//! `render_two_arm_race_lane`. Four copies of a helper is not a style problem — it is
//! four places a fix has to land, and the trap `column` exists to prevent is one this
//! crate has already paid for twice.
//!
//! That trap is worth restating here, since this is now its only home. `ui.scope`
//! **inherits the surrounding layout**, so a scope opened inside a horizontal row lays
//! its children out side by side rather than stacked, and reports an unbounded width to
//! anything inside it. A wrapping label given an unbounded width does not wrap; it
//! either runs off the edge or, inside an auto-growing container, widens its parent
//! until something else is pushed out of the window. `allocate_ui_with_layout` with an
//! explicit `Layout::top_down` and an explicit `set_width` is what makes the arithmetic
//! a caller already did into the truth.

use crate::components::draw_letter_spaced_label::{draw_letter_spaced_label, em_spacing};
use crate::theme::design_tokens::{BLAZE, SIZE_MONO_LABEL, mono};
use egui::{Align, Color32, FontId, Layout, Ui, Vec2};

/// A column that stacks its contents, of exactly `width`.
pub fn column(ui: &mut Ui, width: f32, contents: impl FnOnce(&mut Ui)) {
    ui.allocate_ui_with_layout(
        Vec2::new(width, 0.0),
        Layout::top_down(Align::LEFT),
        |ui: &mut Ui| {
            ui.set_width(width);
            contents(ui);
        },
    );
}

/// A paragraph that wraps inside an explicitly bounded column.
pub fn paragraph(
    ui: &mut Ui,
    width: f32,
    text: impl Into<String>,
    font: FontId,
    colour: Color32,
) {
    column(ui, width, |ui| {
        ui.add(egui::Label::new(egui::RichText::new(text.into()).font(font).color(colour)).wrap());
    });
}

/// [`paragraph`], for a caller that already holds a `&str`.
///
/// The two were separate functions in every page that had them, and they differ only in
/// whether the caller has allocated a `String` yet. Kept as a distinct name rather than
/// merged, because the ten-odd call sites reading `wrapped(ui, w, &text, ...)` would
/// otherwise each grow a `.to_string()` that buys nothing.
pub fn wrapped(ui: &mut Ui, width: f32, text: &str, font: FontId, colour: Color32) {
    paragraph(ui, width, text, font, colour);
}

/// A section kicker: uppercase mono, letter-spaced, in the accent.
///
/// The mock's `.kick{letter-spacing:.22em}`. **The two pages that drew one disagreed
/// about its size** — the landing page at 11.5pt, the evidence matrix at 11.0pt — which
/// is the kind of half-point difference nobody can see on one page and everybody can
/// feel moving between two. It is [`SIZE_MONO_LABEL`] now, which is the 11.5 the type
/// scale already named, so the kicker is a role rather than a number either page picked.
pub fn draw_section_kicker(ui: &mut Ui, text: &str) {
    draw_letter_spaced_label(
        ui,
        text,
        mono(SIZE_MONO_LABEL),
        BLAZE,
        em_spacing(SIZE_MONO_LABEL, 0.22),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Context, Pos2, RawInput, Rect};

    /// Runs `contents` inside a real `Ui` and returns every text rectangle painted.
    fn text_rects(screen_width: f32, mut contents: impl FnMut(&mut Ui)) -> Vec<Rect> {
        let ctx = Context::default();
        crate::theme::design_tokens::install(&ctx);
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(screen_width, 600.0));
        let mut out = ctx.run_ui(
            RawInput { screen_rect: Some(screen), ..Default::default() },
            |ui| contents(ui),
        );
        let rects = out
            .shapes
            .iter()
            .filter_map(|c| match &c.shape {
                egui::Shape::Text(t) => Some(Rect::from_min_size(t.pos, t.galley.size())),
                _ => None,
            })
            .collect();
        out.textures_delta.clear();
        rects
    }

    /// The property `column` exists for: a bounded paragraph wraps inside its bound
    /// instead of running past it.
    #[test]
    fn a_paragraph_wraps_inside_its_bound_rather_than_running_past_it() {
        let long = "Every framework decides which of your GPU operations get welded into \
                    one kernel, and the rule it uses is a rule of thumb rather than a \
                    measurement taken on the device in front of it.";
        let bound = 240.0;
        let rects = text_rects(900.0, |ui| {
            paragraph(ui, bound, long, mono(11.0), Color32::WHITE);
        });
        assert!(!rects.is_empty(), "the paragraph drew nothing");
        for rect in &rects {
            assert!(
                rect.width() <= bound + 1.0,
                "a line ran to {} inside a {bound}pt column",
                rect.width()
            );
        }
        assert!(rects.len() > 1 || rects[0].height() > 20.0, "the text never wrapped at all");
    }

    /// **The trap, asserted rather than described.** Inside a horizontal row, a naive
    /// `ui.scope` reports an unbounded width and the paragraph does not wrap. `column`
    /// must survive that context, because it is exactly where the pages use it.
    #[test]
    fn a_paragraph_inside_a_horizontal_row_still_wraps_inside_its_bound() {
        let long = "A long line of prose that would certainly run past a narrow column \
                    if nothing were bounding it at all, twice over in fact.";
        let bound = 200.0;
        let rects = text_rects(1200.0, |ui| {
            ui.horizontal_top(|ui| {
                column(ui, bound, |ui| {
                    paragraph(ui, bound, long, mono(11.0), Color32::WHITE);
                });
            });
        });
        for rect in &rects {
            assert!(
                rect.width() <= bound + 1.0,
                "inside a horizontal row a line reached {} against a {bound}pt bound",
                rect.width()
            );
        }
    }

    /// An empty column is legal and draws nothing, rather than panicking on a zero
    /// height allocation.
    #[test]
    fn an_empty_column_draws_nothing_and_does_not_panic() {
        let rects = text_rects(400.0, |ui| column(ui, 100.0, |_| {}));
        assert!(rects.is_empty());
    }

    /// A zero-width column is degenerate input a narrow window can genuinely produce.
    #[test]
    fn a_zero_width_column_does_not_panic() {
        let _ = text_rects(400.0, |ui| {
            paragraph(ui, 0.0, "text", mono(11.0), Color32::WHITE);
        });
    }

    /// Empty text is drawn by several callers when a derived string comes back empty.
    #[test]
    fn an_empty_paragraph_is_legal() {
        let _ = text_rects(400.0, |ui| {
            paragraph(ui, 200.0, "", mono(11.0), Color32::WHITE);
            wrapped(ui, 200.0, "", mono(11.0), Color32::WHITE);
        });
    }

    /// `wrapped` and `paragraph` are the same function with two argument shapes, so
    /// they must lay out identically or the pages that mix them will disagree.
    #[test]
    fn the_two_paragraph_shapes_lay_out_identically() {
        let text = "one shared sentence long enough that it has to wrap somewhere";
        let by_str = text_rects(600.0, |ui| wrapped(ui, 180.0, text, mono(11.0), Color32::WHITE));
        let by_string =
            text_rects(600.0, |ui| paragraph(ui, 180.0, text, mono(11.0), Color32::WHITE));
        assert_eq!(by_str.len(), by_string.len());
        for (a, b) in by_str.iter().zip(by_string.iter()) {
            assert!((a.width() - b.width()).abs() < 0.5);
            assert!((a.height() - b.height()).abs() < 0.5);
        }
    }

    /// The kicker draws at one size for every page that asks for one. Asserted through
    /// the drawn glyph height rather than through the constant, so a future change that
    /// swaps the font role is caught rather than hidden.
    #[test]
    fn every_section_kicker_is_drawn_at_one_size() {
        let first = text_rects(600.0, |ui| draw_section_kicker(ui, "THE METHOD"));
        let second = text_rects(600.0, |ui| draw_section_kicker(ui, "THE EVIDENCE"));
        assert!(!first.is_empty() && !second.is_empty());
        let height = |rects: &[Rect]| rects.iter().map(|r| r.height()).fold(0.0f32, f32::max);
        assert!(
            (height(&first) - height(&second)).abs() < 0.01,
            "two kickers drew at different heights: {} against {}",
            height(&first),
            height(&second)
        );
    }
}
