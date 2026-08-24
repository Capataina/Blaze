//! A bar chart anchored at zero, extending right for a gain and left for a loss.
//!
//! **The shape is the honesty.** A one-sided bar chart can only draw magnitudes, so a
//! loss has to be signalled some other way: a different colour, a minus sign, a
//! caption. All three are easy to skim past, and the result is a picture where the
//! wins are the shape and the losses are a footnote. Anchoring at zero makes a loss
//! occupy exactly as much of the eye's attention as a win of the same size, in the
//! opposite direction, with no reading required.
//!
//! That matters here more than it usually would. Blaze loses on three of the four
//! measured architectures once the selection fee is charged against a user who
//! already guessed the right setting, and the app is supposed to say so as plainly as
//! it says the win. A chart that could not draw a loss would have quietly done the
//! opposite.
//!
//! Two scales, because two different questions get asked of the same widget. A set of
//! percentages within an order of magnitude of each other is drawn linearly, where
//! bar length is proportional to the number. The value of the framework's fusion rule
//! spans from +1411% to -19%, three orders of magnitude, and drawn linearly every bar
//! but one is a hairline; that set is drawn on a signed logarithmic scale, and its
//! caption says so.

use crate::components::ease_hover::hover_t;
use crate::theme::design_tokens::{
    BLAZE, CHIP_RADIUS, DIM, FLAME_1, HAIRLINE_BRIGHT, MUTED, PANEL2, STOCK_A, TEXT, mono,
    with_opacity,
};
use egui::{Align2, Color32, CornerRadius, Pos2, Rect, Sense, Stroke, Ui, Vec2};

/// One row: something measured, and what it was worth.
pub struct DivergingRow {
    /// What the row is about, on the left.
    pub label: String,
    /// Positive draws right, negative draws left. The caller decides what the sign
    /// means and says so in the caption.
    pub percent: f64,
    /// The number as words, on the right. Carries the units and any qualifier.
    pub annotation: String,
    /// Whether this row is the one the section is really about.
    pub emphasis: bool,
    /// The exact figures behind the bar, revealed while the row is hovered.
    ///
    /// The chart's job is the comparison, so its resting state stays a shape rather
    /// than a table of numbers. Someone who wants the arithmetic asks for it by
    /// pointing at the row, which is what a hover is for, and gets the seconds the
    /// percentage was computed from rather than a restatement of the percentage.
    pub detail: String,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum BarScale {
    /// Bar length proportional to the value. Right when the values are comparable.
    Linear,
    /// Bar length proportional to `log10(1 + |value|)`, keeping the sign. The only
    /// honest way to put +1411% and -4.2% in one picture and still see the second.
    SignedLogarithmic,
}

const LABEL_WIDTH: f32 = 108.0;
const ANNOTATION_WIDTH: f32 = 178.0;
const ROW_HEIGHT: f32 = 20.0;
const BAR_HEIGHT: f32 = 13.0;

/// Draws the rows and returns nothing; the caller owns the caption beneath.
pub fn draw(ui: &mut Ui, width: f32, rows: &[DivergingRow], scale: BarScale) {
    if rows.is_empty() {
        return;
    }
    let track_width = (width - LABEL_WIDTH - ANNOTATION_WIDTH - 16.0).max(60.0);

    // One scale for every row, from the largest magnitude present, so two bars in the
    // same chart are always comparable with each other. A per-row scale would make a
    // small loss look like a large one.
    let widest = rows
        .iter()
        .map(|r| transform(r.percent, scale).abs())
        .fold(0.0f64, f64::max)
        .max(f64::EPSILON);

    for row in rows {
        let (response, painter) =
            ui.allocate_painter(Vec2::new(width, ROW_HEIGHT), Sense::hover());
        let rect = response.rect;
        let hovered = response.hovered();

        painter.text(
            Pos2::new(rect.left(), rect.center().y),
            Align2::LEFT_CENTER,
            &row.label,
            mono(11.0),
            if row.emphasis || hovered { TEXT } else { MUTED },
        );

        let track = Rect::from_min_size(
            Pos2::new(rect.left() + LABEL_WIDTH, rect.center().y - BAR_HEIGHT * 0.5),
            Vec2::new(track_width, BAR_HEIGHT),
        );
        painter.rect_filled(track, CornerRadius::same(CHIP_RADIUS), PANEL2);

        // The zero line runs down the middle of the track and is drawn for every row,
        // so the eye has a continuous axis to read both directions against.
        let centre_x = track.center().x;
        painter.line_segment(
            [
                Pos2::new(centre_x, track.top() - 2.0),
                Pos2::new(centre_x, track.bottom() + 2.0),
            ],
            Stroke::new(1.0, HAIRLINE_BRIGHT),
        );

        let fraction = (transform(row.percent, scale) / widest) as f32;
        let half = track_width * 0.5;
        // A non-zero value always gets at least a sliver, or a genuine but tiny
        // result reads as no result at all.
        let length = (fraction.abs() * half).clamp(
            if row.percent.abs() > f64::EPSILON { 2.0 } else { 0.0 },
            half,
        );
        if length > 0.0 {
            let bar = if row.percent >= 0.0 {
                Rect::from_min_size(
                    Pos2::new(centre_x, track.top()),
                    Vec2::new(length, BAR_HEIGHT),
                )
            } else {
                Rect::from_min_size(
                    Pos2::new(centre_x - length, track.top()),
                    Vec2::new(length, BAR_HEIGHT),
                )
            };
            let colour = bar_colour(row.percent, row.emphasis);
            painter.rect_filled(bar, CornerRadius::same(CHIP_RADIUS), colour);
        }

        // Hovering swaps the annotation for the exact figures behind it, in place, so
        // the row neither grows nor moves and the bars stay aligned while a reader
        // moves down them. A tooltip would cover the neighbouring rows, which are the
        // things the hovered row is being compared against.
        //
        // The swap is a crossfade rather than an instant replacement, on the owner's
        // note that values "immediately transform" with no transition: the two strings
        // draw at complementary opacities on the app's shared hover curve, so the
        // figures arrive rather than teleport. It used to say it eased "over the same
        // 0.18s the cards' hover already uses" while calling `animate_bool_with_time`
        // directly, which is the same duration on a *linear* ramp rather than the same
        // motion — the claim is true now because both go through `hover_t`.
        let reveal = hover_t(
            ui,
            response.id.with("detail-reveal"),
            hovered && !row.detail.is_empty(),
        );
        let resting_colour = if row.emphasis { FLAME_1 } else { DIM };
        if reveal < 1.0 {
            painter.text(
                Pos2::new(rect.right(), rect.center().y),
                Align2::RIGHT_CENTER,
                &row.annotation,
                mono(10.5),
                with_opacity(resting_colour, 1.0 - reveal),
            );
        }
        if reveal > 0.0 {
            // An opaque backdrop behind the revealed figures: a hover detail is often
            // wider than the annotation it replaces, and without the backdrop it
            // painted straight across the bar (owner-reported overlap). The chip
            // makes the reveal read as a surface on top rather than a collision.
            // The reveal is single-line by contract; a multi-line detail is collapsed
            // rather than trusted, because a two-line galley centred on an 18pt row
            // overflows it in both directions (measured: the matrix spread passed the
            // full multi-line provenance here and every hovered row read as broken).
            let detail = row.detail.replace('\n', " · ");
            let galley = painter.layout_no_wrap(detail.clone(), mono(10.5), TEXT);
            let pad = egui::vec2(6.0, 3.0);
            let backdrop = egui::Rect::from_min_max(
                Pos2::new(
                    rect.right() - galley.size().x - pad.x * 2.0,
                    rect.center().y - galley.size().y / 2.0 - pad.y,
                ),
                Pos2::new(rect.right(), rect.center().y + galley.size().y / 2.0 + pad.y),
            );
            painter.rect_filled(
                backdrop,
                CornerRadius::same(CHIP_RADIUS),
                with_opacity(crate::theme::design_tokens::PANEL2, reveal),
            );
            painter.text(
                Pos2::new(rect.right() - pad.x, rect.center().y),
                Align2::RIGHT_CENTER,
                &detail,
                mono(10.5),
                with_opacity(TEXT, reveal),
            );
        }
    }
}

/// Warm for a gain, cold for a loss, and the emphasised row is the brightest thing in
/// the chart. Only Blaze is ever warm anywhere in this app, so a warm bar already
/// means "this is the direction Blaze wins in" before anything is read.
fn bar_colour(percent: f64, emphasis: bool) -> Color32 {
    if percent >= 0.0 {
        if emphasis { FLAME_1 } else { BLAZE }
    } else {
        STOCK_A
    }
}

/// Value to bar length, before scaling to the widest row.
fn transform(percent: f64, scale: BarScale) -> f64 {
    match scale {
        BarScale::Linear => percent,
        // `log10(1 + x)` rather than `log10(x)`, so a value of zero maps to zero
        // instead of negative infinity and small values compress smoothly rather
        // than falling off a cliff.
        BarScale::SignedLogarithmic => percent.signum() * (1.0 + percent.abs()).log10(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_gain_and_a_loss_of_equal_size_get_bars_of_equal_length() {
        // The property the whole widget exists for. If these ever differ, the chart
        // has started flattering one direction.
        let up = transform(4.0, BarScale::Linear);
        let down = transform(-4.0, BarScale::Linear);
        assert_eq!(up, -down);

        let up = transform(4.0, BarScale::SignedLogarithmic);
        let down = transform(-4.0, BarScale::SignedLogarithmic);
        assert_eq!(up, -down);
    }

    #[test]
    fn zero_maps_to_zero_on_both_scales() {
        // The logarithmic scale is the one that could quietly send a zero to minus
        // infinity and draw a full-width bar for "no difference".
        assert_eq!(transform(0.0, BarScale::Linear), 0.0);
        assert_eq!(transform(0.0, BarScale::SignedLogarithmic), 0.0);
    }

    #[test]
    fn the_logarithmic_scale_keeps_three_orders_of_magnitude_visible_together() {
        // The reason the scale exists. Drawn linearly against +1411%, a -4.2% bar is
        // 0.3% of the half-track: on a 300pt track that is under a pixel. The whole
        // point of the four-architecture spread is that you can see all four.
        let values: [f64; 4] = [1411.0, 141.0, 4.0, -19.0];
        let widest_linear = values.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        let widest_log = values
            .iter()
            .map(|v| transform(*v, BarScale::SignedLogarithmic).abs())
            .fold(0.0f64, f64::max);

        let smallest_linear = 4.0f64 / widest_linear;
        let smallest_log = transform(4.0, BarScale::SignedLogarithmic).abs() / widest_log;
        assert!(
            smallest_linear < 0.01,
            "the linear scale was expected to bury the smallest bar, but it got {smallest_linear}"
        );
        assert!(
            smallest_log > 0.15,
            "the log scale buried the smallest bar too, at {smallest_log} of the track"
        );
        // And the ordering must survive the transform, or the picture lies about
        // which architecture fusion is worth most on.
        let mut transformed: Vec<f64> = values
            .iter()
            .map(|v| transform(*v, BarScale::SignedLogarithmic))
            .collect();
        let original = transformed.clone();
        transformed.sort_by(|a, b| b.partial_cmp(a).unwrap());
        assert_eq!(original, transformed, "the log transform reordered the rows");
    }

    #[test]
    fn the_transform_is_monotonic_across_the_sign_change() {
        // A scale that is not monotonic through zero would draw a smaller loss as a
        // longer bar somewhere, which no reader would ever suspect.
        let mut previous = f64::NEG_INFINITY;
        let mut v = -200.0;
        while v <= 200.0 {
            let t = transform(v, BarScale::SignedLogarithmic);
            assert!(t > previous, "the transform went backwards at {v}");
            previous = t;
            v += 0.5;
        }
    }
}
