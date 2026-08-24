//! Small drawing primitives the two charts share: axis furniture, dashed lines and
//! tick spacing. Kept here rather than duplicated so the charts cannot drift apart
//! visually, and so a later page can draw a third chart that already matches.

use crate::theme::design_tokens::{
    DIM, HAIRLINE, HAIRLINE_BRIGHT, MUTED, PANEL2, TEXT, mono,
};
use egui::{Align2, Color32, CornerRadius, Painter, Pos2, Rect, Stroke, StrokeKind, Vec2};

/// The vertical rule and value panel a chart shows under the pointer.
///
/// **Every figure passed in here is the exact model, never a drawn value.** The charts
/// decorate their lines to read like real training, and a readout is precisely the
/// thing a viewer would quote back, so it has to agree with the clocks rather than with
/// the wobble. That split is the crate's standing invariant and this is the widget most
/// able to break it.
///
/// The panel flips to the other side of the rule near the plot's right edge, and is
/// clamped vertically, so it is never drawn off its own chart.
pub fn draw_hover_readout(
    painter: &Painter,
    plot: Rect,
    x: f32,
    header: &str,
    rows: &[(Color32, String)],
) {
    if !plot.x_range().contains(x) {
        return;
    }
    painter.line_segment(
        [Pos2::new(x, plot.top()), Pos2::new(x, plot.bottom())],
        Stroke::new(1.0, HAIRLINE_BRIGHT),
    );

    let font = mono(9.5);
    let row_height = painter.fonts_mut(|f| f.row_height(&font));
    // Measured galleys, not character counts. The old byte-count estimate had two
    // faults at once: a non-ASCII character inflated it (len() counts bytes), and —
    // the one that showed — it reserved nothing for the swatch indent the rows are
    // actually drawn at, so every panel was structurally 12pt narrower than its own
    // text and the row ends seeped past the border (owner screenshot, 2026-08-24).
    let text_width = |text: &str| {
        painter
            .layout_no_wrap(text.to_string(), font.clone(), TEXT)
            .size()
            .x
    };
    let widest_row = rows
        .iter()
        .map(|(_, text)| text_width(text))
        .fold(0.0f32, f32::max);
    let header_width = text_width(header);
    // Header starts at +9; rows start at +21 after their swatch; both end 9pt short
    // of the right edge.
    let panel_width = (widest_row + 30.0).max(header_width + 18.0);
    let panel_height = row_height * (rows.len() + 1) as f32 + 10.0;

    let left = if x + 10.0 + panel_width <= plot.right() {
        x + 10.0
    } else {
        x - 10.0 - panel_width
    };
    let top = (plot.top() + 6.0).min(plot.bottom() - panel_height);
    let panel = Rect::from_min_size(Pos2::new(left, top), Vec2::new(panel_width, panel_height));

    painter.rect(
        panel,
        CornerRadius::same(5),
        PANEL2,
        Stroke::new(1.0, HAIRLINE),
        StrokeKind::Inside,
    );
    painter.text(
        panel.left_top() + Vec2::new(9.0, 5.0),
        Align2::LEFT_TOP,
        header,
        font.clone(),
        MUTED,
    );
    for (i, (colour, text)) in rows.iter().enumerate() {
        let y = panel.top() + 5.0 + row_height * (i + 1) as f32;
        painter.line_segment(
            [Pos2::new(panel.left() + 9.0, y + row_height * 0.5), Pos2::new(panel.left() + 17.0, y + row_height * 0.5)],
            Stroke::new(2.0, *colour),
        );
        painter.text(
            Pos2::new(panel.left() + 21.0, y),
            Align2::LEFT_TOP,
            text,
            font.clone(),
            TEXT,
        );
    }
}

/// Maps a value range onto a pixel range. Degenerate ranges collapse to the middle
/// of the target rather than dividing by zero, which happens on the first frame of
/// a run when every arm still reads zero.
pub fn map_range(value: f64, from: (f64, f64), to: (f32, f32)) -> f32 {
    let span = from.1 - from.0;
    if span.abs() < f64::EPSILON {
        return (to.0 + to.1) * 0.5;
    }
    let t = ((value - from.0) / span) as f32;
    to.0 + (to.1 - to.0) * t
}

/// A tick step that lands on 1, 2 or 5 times a power of ten, so labels read as round
/// numbers at every zoom level as the x-domain grows through the run.
pub fn nice_tick_step(span: f64, target_ticks: f64) -> f64 {
    if span <= 0.0 || target_ticks <= 0.0 {
        return 1.0;
    }
    let rough = span / target_ticks;
    let magnitude = 10f64.powf(rough.log10().floor());
    let normalised = rough / magnitude;
    let step = if normalised <= 1.0 {
        1.0
    } else if normalised <= 2.0 {
        2.0
    } else if normalised <= 5.0 {
        5.0
    } else {
        10.0
    };
    step * magnitude
}

/// Draws a polyline as dashes. Used for the forecast half of every series, which is
/// the model extended past the live head: dashing it is what keeps the promise that
/// a prediction is visibly a prediction until the solid line reaches it.
pub fn dashed_polyline(painter: &Painter, points: &[Pos2], stroke: Stroke, dash: f32, gap: f32) {
    if points.len() < 2 {
        return;
    }
    let mut carried = 0.0f32;
    let mut drawing = true;
    for pair in points.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        let length = a.distance(b);
        if length <= f32::EPSILON {
            continue;
        }
        let direction = (b - a) / length;
        let mut travelled = 0.0;
        while travelled < length {
            let segment = if drawing { dash } else { gap };
            let remaining = segment - carried;
            let take = remaining.min(length - travelled);
            if drawing {
                painter.line_segment(
                    [a + direction * travelled, a + direction * (travelled + take)],
                    stroke,
                );
            }
            travelled += take;
            carried += take;
            if carried >= segment - f32::EPSILON {
                carried = 0.0;
                drawing = !drawing;
            }
        }
    }
}

/// The L-shaped axis frame, drawn inside `plot`.
pub fn draw_axis_frame(painter: &Painter, plot: Rect) {
    let stroke = Stroke::new(1.0, HAIRLINE);
    painter.line_segment([plot.left_top(), plot.left_bottom()], stroke);
    painter.line_segment([plot.left_bottom(), plot.right_bottom()], stroke);
}

/// A step-count label under the x axis.
pub fn draw_x_tick(painter: &Painter, plot: Rect, x: f32, label: &str) {
    painter.line_segment(
        [Pos2::new(x, plot.bottom()), Pos2::new(x, plot.bottom() + 3.0)],
        Stroke::new(1.0, HAIRLINE),
    );
    painter.text(
        Pos2::new(x, plot.bottom() + 5.0),
        Align2::CENTER_TOP,
        label,
        mono(9.5),
        DIM,
    );
}

/// A value label to the left of the y axis, with an optional faint gridline.
pub fn draw_y_tick(painter: &Painter, plot: Rect, y: f32, label: &str, gridline: bool) {
    if gridline {
        painter.line_segment(
            [Pos2::new(plot.left(), y), Pos2::new(plot.right(), y)],
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(0x26, 0x28, 0x2E, 0x80)),
        );
    }
    painter.text(
        Pos2::new(plot.left() - 6.0, y),
        Align2::RIGHT_CENTER,
        label,
        mono(9.5),
        DIM,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_degenerate_range_maps_to_the_middle_rather_than_dividing_by_zero() {
        // The state of every arm on the first frame of a run.
        let v = map_range(0.0, (0.0, 0.0), (10.0, 110.0));
        assert!(v.is_finite(), "mapping a zero-width range produced {v}");
        assert_eq!(v, 60.0);
    }

    #[test]
    fn mapping_hits_both_ends_and_stays_linear_between_them() {
        assert_eq!(map_range(0.0, (0.0, 100.0), (0.0, 200.0)), 0.0);
        assert_eq!(map_range(100.0, (0.0, 100.0), (0.0, 200.0)), 200.0);
        assert_eq!(map_range(50.0, (0.0, 100.0), (0.0, 200.0)), 100.0);
        // Values outside the domain extend rather than clamp, which is what lets a
        // forecast be drawn past the live head.
        assert_eq!(map_range(150.0, (0.0, 100.0), (0.0, 200.0)), 300.0);
    }

    #[test]
    fn tick_steps_are_always_round_numbers_at_every_scale() {
        for span in [3.0, 40.0, 600.0, 2_500.0, 91_000.0, 4_000_000.0] {
            let step = nice_tick_step(span, 5.0);
            assert!(step > 0.0 && step.is_finite(), "span {span} gave step {step}");
            let mantissa = step / 10f64.powf(step.log10().floor());
            assert!(
                [1.0, 2.0, 5.0, 10.0].iter().any(|m| (mantissa - m).abs() < 1e-9),
                "span {span} gave a step of {step}, whose mantissa {mantissa} is not round"
            );
            // And it must actually divide the span into a usable number of ticks.
            let count = span / step;
            assert!((1.0..=25.0).contains(&count), "span {span} gave {count} ticks");
        }
    }

    #[test]
    fn a_zero_or_negative_span_does_not_hang_or_return_zero() {
        assert_eq!(nice_tick_step(0.0, 5.0), 1.0);
        assert_eq!(nice_tick_step(-10.0, 5.0), 1.0);
        assert_eq!(nice_tick_step(100.0, 0.0), 1.0);
    }
}
