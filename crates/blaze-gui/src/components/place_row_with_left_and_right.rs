//! One layout helper: a row of known width with content pinned to its left edge and
//! content pinned to its right edge.
//!
//! **Why this is not done with egui's own right-to-left layout.** Three separate
//! attempts placed the right-hand content at the wrong x: `with_layout` inside a
//! horizontal reserved no space at all, `Sides` measured the enclosing row rather
//! than the column, and `allocate_ui_with_layout` still resolved "right" against a
//! rectangle wider than the one requested. Measured with the layout inspector, each
//! attempt put a column's badge somewhere between 15 and 140 points past its own
//! card's right edge, and one of them landed it on top of the next column's title.
//!
//! Pinning both rectangles explicitly removes the question. The row is allocated at
//! an exact size, split at a computed x, and each half is given a `UiBuilder` with
//! its `max_rect` fixed, so "right" can only mean the right edge of the half it was
//! handed.

use egui::{Align, Layout, Pos2, Rect, Sense, Ui, UiBuilder, Vec2};

/// Draws `left` against the row's left edge and `right` against its right edge.
///
/// `right_width` is how much room the right-hand content needs. It is clamped so the
/// left half always survives, which means a long right-hand string shrinks rather
/// than pushing the left-hand content off the row.
pub fn place_row(
    ui: &mut Ui,
    width: f32,
    height: f32,
    right_width: f32,
    left: impl FnOnce(&mut Ui),
    right: impl FnOnce(&mut Ui),
) {
    // Explicit closure types: `scope_builder` is generic over the return value, so an
    // inline closure whose body only calls `ui.label` leaves it unconstrained.
    let (row, _) = ui.allocate_exact_size(Vec2::new(width, height), Sense::hover());
    let right_width = right_width.clamp(0.0, (width - 40.0).max(0.0));
    let split = row.right() - right_width;

    let left_rect = Rect::from_min_max(row.left_top(), Pos2::new(split - 6.0, row.bottom()));
    if left_rect.width() > 0.0 {
        ui.scope_builder(
            UiBuilder::new()
                .max_rect(left_rect)
                .layout(Layout::left_to_right(Align::Center)),
            |ui: &mut Ui| left(ui),
        );
    }

    // Left to right inside a rectangle that *starts* where the right-hand content
    // should start. Measured directly: `Layout::right_to_left` places an item's left
    // edge at the rectangle's right edge and grows outward from there, so a 35pt
    // string in a row ending at x=400 was drawn across 400..435. Right-alignment is
    // therefore done by choosing the origin, which needs no layout trickery at all
    // and is exact whenever `right_width` is measured rather than guessed.
    let right_rect = Rect::from_min_max(Pos2::new(split, row.top()), row.right_bottom());
    if right_rect.width() > 0.0 {
        ui.scope_builder(
            UiBuilder::new()
                .max_rect(right_rect)
                .layout(Layout::left_to_right(Align::Center)),
            |ui: &mut Ui| right(ui),
        );
    }
}

/// Width of a string in a given font, so a row can reserve exactly what it needs
/// rather than a guessed constant that goes stale the moment the copy changes.
pub fn text_width(ui: &Ui, text: &str, font: egui::FontId) -> f32 {
    ui.painter()
        .layout_no_wrap(text.to_owned(), font, egui::Color32::WHITE)
        .size()
        .x
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Context, RawInput};

    /// Runs one frame containing a single row and returns every drawn string with its
    /// rectangle. This is the primitive the whole layout rests on, so it is measured
    /// directly rather than only through the pages that use it.
    fn row_positions(row_width: f32, right_width: f32) -> Vec<(String, Rect)> {
        let ctx = Context::default();
        let mut found = Vec::new();
        for _ in 0..2 {
            let mut out = ctx.run_ui(
                RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1000.0, 200.0))),
                    ..Default::default()
                },
                |ui| {
                    ui.vertical(|ui| {
                        place_row(
                            ui,
                            row_width,
                            20.0,
                            right_width,
                            |ui: &mut Ui| {
                                ui.label("LEFT");
                            },
                            |ui: &mut Ui| {
                                ui.label("RIGHT");
                            },
                        );
                    });
                },
            );
            found.clear();
            collect_text(&out.shapes.iter().map(|c| c.shape.clone()).collect::<Vec<_>>(), &mut found);
            out.textures_delta.clear();
        }
        found
    }

    fn collect_text(shapes: &[egui::Shape], out: &mut Vec<(String, Rect)>) {
        for shape in shapes {
            match shape {
                egui::Shape::Vec(children) => collect_text(children, out),
                egui::Shape::Text(t) => {
                    let text = t.galley.text().trim().to_string();
                    if !text.is_empty() {
                        out.push((text, Rect::from_min_size(t.pos, t.galley.size())));
                    }
                }
                _ => {}
            }
        }
    }

    #[test]
    fn the_right_hand_content_ends_at_the_rows_right_edge() {
        // The reservation must be the measured width of the content. Right alignment
        // here is achieved by choosing the origin, so reserving more than the content
        // needs leaves it sitting short of the edge by exactly the surplus, which is
        // correct behaviour and is what the second test covers.
        let row_width = 400.0;
        let measured = {
            let ctx = Context::default();
            let mut w = 0.0;
            let mut out = ctx.run_ui(RawInput::default(), |ui| {
                w = text_width(ui, "RIGHT", egui::TextStyle::Body.resolve(&ui.style()));
            });
            out.textures_delta.clear();
            w
        };
        let found = row_positions(row_width, measured);
        let left = found.iter().find(|(t, _)| t == "LEFT").expect("left content drawn");
        let right = found.iter().find(|(t, _)| t == "RIGHT").expect("right content drawn");

        // The row starts at the layout origin, so its right edge is its width.
        let row_right = row_width;
        assert!(
            (right.1.right() - row_right).abs() < 4.0,
            "right content ends at x={:.0}, but the row ends at x={:.0}",
            right.1.right(),
            row_right
        );
        assert!(
            left.1.left() < 20.0,
            "left content starts at x={:.0} rather than the row's left edge",
            left.1.left()
        );
        assert!(
            left.1.right() < right.1.left(),
            "left content (ends x={:.0}) runs into right content (starts x={:.0})",
            left.1.right(),
            right.1.left()
        );
    }

    #[test]
    fn a_right_hand_string_too_wide_for_the_row_shrinks_rather_than_pushing_the_left_out() {
        let found = row_positions(200.0, 1000.0);
        let left = found.iter().find(|(t, _)| t == "LEFT").expect("left content still drawn");
        assert!(left.1.left() < 20.0, "an oversized right side pushed the left content away");
    }

    #[test]
    fn over_reserving_leaves_the_right_content_short_of_the_edge_rather_than_past_it() {
        // The failure this whole helper exists to prevent is content drawn *past* the
        // edge. Sitting short is cosmetic; sitting past is a defect.
        let found = row_positions(400.0, 120.0);
        let right = found.iter().find(|(t, _)| t == "RIGHT").expect("right content drawn");
        assert!(right.1.right() <= 400.0 + 1.0, "right content escaped the row");
    }
}
