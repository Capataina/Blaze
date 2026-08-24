//! One row of operation blocks, grouped into kernels — the app's single op-block dialect.
//!
//! **This picture is the app's most-repeated visual idea and it was drawn three
//! different ways.** Nine squares in a row, grouped by gaps, is how this application
//! says what a fusion plan *is*: on the landing page's hero panels, on its three-step
//! method strip, and on the headline lane's explanation cards. The hero's version was
//! the faithful one; the other two were page-local reimplementations that each dropped
//! the same three things.
//!
//! ```text
//!                      corner rule        fill                block sizing
//!   hero panels        outside-only       interpolated cold    fixed 20x18, the
//!   (the authority)    per kernel run     -> hot, with a       mock's own .op rule
//!                                         warming border
//!   method strip       all four corners   flat, one colour     clamped 6..18
//!   lane pictograms    all four corners   flat, one colour     clamped 5..15
//! ```
//!
//! **The corner rule is the load-bearing one**, and it is the whole reason the picture
//! reads at all. The mock rounds only the corners on the *outside* of a kernel, so four
//! welded operations render as one rounded shape with three seams down it rather than as
//! four separate pills sitting close together. A copy that rounds every corner is
//! drawing a row of chips, and a row of chips cannot express "these four are one
//! kernel" — which is the single thing the diagram exists to say. Both copies rounded
//! every corner, so on both of them the grouping was carried by gap width alone.
//!
//! So this module owns the corner rule, the fill treatment and block fitting, and the
//! three call sites keep only what is genuinely theirs.
//!
//! **What callers keep, deliberately.** The *gaps* are a caller's own business, because
//! that is where the animation lives: the method strip pipes `gaps_at()` straight
//! through, so its partitions keep sliding between legal groupings on the mock's own
//! curve. Freezing them into this module would have turned the strip's real animation
//! into a static picture, which is the opposite of the fix. Callers also keep their own
//! decorations — the hero's travelling sweep line, the lane's breathing cut marker —
//! since those are one page's argument rather than part of the shared vocabulary.
//!
//! Alignment is a parameter rather than a rule. The mock's `.op{flex:none}` makes the
//! hero's row a fixed-size run at the left of its panel, and the two pictogram copies
//! centre theirs inside a narrow card. Both are legitimate composition, so both survive;
//! what is unified is how a block is *drawn*, not where the row sits.

use crate::theme::design_tokens::{BLAZE, HAIRLINE, OP_RADIUS, PANEL2, lerp_colour};
use egui::{Color32, CornerRadius, Painter, Pos2, Rect, Stroke, StrokeKind, Vec2};

/// The fill a fully-lit block reaches. A warm brown-orange rather than the accent
/// itself, so the Blaze-coloured border still reads against it.
const HOT_FILL: Color32 = Color32::from_rgb(0x4A, 0x2E, 0x14);

/// The block height the mock's own `OP_RADIUS` was measured against
/// (`.op{width:20px;height:18px}`), so the radius can be scaled from it.
///
/// The radius itself is [`OP_RADIUS`] rather than a second `4.0` written here. That was
/// a real miss caught in review: this module exists to end duplicated corner-rounding
/// logic, and its first version reinvented the one number the token layer already names
/// for exactly this shape — the same mistake it was built to fix, one layer up. The two
/// agreed, which is why nothing failed.
const RADIUS_MEASURED_AT_HEIGHT: f32 = 18.0;

/// Where the row sits inside the rectangle it is given.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RowAlign {
    /// The mock's own `flex:none`: a fixed-size run starting at the left edge.
    Left,
    /// Centred, which is what a pictogram inside a narrow card wants.
    Centre,
}

/// How one row of blocks is drawn. Sizes are *desired* — a block shrinks if the
/// rectangle cannot hold the row at full size.
pub struct OperationRowStyle {
    /// The block's desired size, before any fitting.
    pub block: Vec2,
    /// A gap wider than this is a kernel boundary; anything narrower is a seam inside
    /// one kernel. It decides which corners round, so it belongs between a caller's
    /// welded gap and its cut gap — at the midpoint, a gap sliding between the two
    /// flips the rounding halfway through the slide rather than at either end.
    pub seam_gap: f32,
    pub align: RowAlign,
}

impl OperationRowStyle {
    /// The corner radius proportional to the block's own height.
    ///
    /// A fixed 4pt is right at the mock's 18pt block and wrong at a 12pt pictogram one,
    /// where it rounds a third of the block's height away and the seam stops reading as
    /// a seam. The floor of 2 keeps a small block from becoming a hard rectangle.
    fn radius(&self) -> u8 {
        let full = f32::from(OP_RADIUS);
        ((self.block.y * full / RADIUS_MEASURED_AT_HEIGHT).round() as u8).clamp(2, OP_RADIUS)
    }
}

/// Draws `gaps.len() + 1` operation blocks into `rect`, grouped by `gaps`, and returns
/// the width the row actually occupied.
///
/// `heat` is asked, per block, how lit it is in `0..=1`. A cold block is the panel's own
/// fill with a hairline; a lit one is warm with a Blaze border; everything between is a
/// real interpolation rather than a choice between the two, which is what a CSS
/// transition would give and what makes a travelling light read as travelling rather
/// than as blinking.
///
/// The returned width is what a caller needs to position a decoration along the row —
/// the hero's sweep line is drawn from it — and it excludes any trailing gap.
pub fn draw_operation_row(
    painter: &Painter,
    rect: Rect,
    gaps: &[f32],
    style: &OperationRowStyle,
    heat: impl Fn(usize) -> f32,
) -> f32 {
    let count = gaps.len() + 1;
    let gap_total: f32 = gaps.iter().sum();

    // The blocks are fixed-size in the mock and shrinking is a fallback for a rectangle
    // too narrow to hold them, rather than the normal case. The floor is derived from
    // the space actually available rather than asserted as a constant: a hardcoded lower
    // bound panics the moment a caller is narrower than the constant claimed it could
    // ever be, which is a trap this crate has already walked into once.
    let available = (rect.width() - gap_total).max(0.0);
    let block_w = style.block.x.min((available / count as f32).max(1.0));
    let span = block_w * count as f32 + gap_total;

    let mut x = match style.align {
        RowAlign::Left => rect.left(),
        RowAlign::Centre => rect.left() + (rect.width() - span) * 0.5,
    };
    let top = rect.center().y - style.block.y * 0.5;
    let radius = style.radius();

    for block in 0..count {
        let heat = heat(block).clamp(0.0, 1.0);
        let square = Rect::from_min_size(Pos2::new(x, top), Vec2::new(block_w, style.block.y));

        // The corner rule. A block's left corners round only when the gap *before* it is
        // a real kernel boundary, and its right corners only when the gap after it is —
        // so a welded run is one rounded shape with square-cornered seams inside it. The
        // ends of the row always round, because the row's own ends are boundaries.
        let opens_left = block == 0 || gaps.get(block - 1).is_some_and(|g| *g > style.seam_gap);
        let opens_right =
            block == count - 1 || gaps.get(block).is_some_and(|g| *g > style.seam_gap);
        painter.rect(
            square,
            CornerRadius {
                nw: if opens_left { radius } else { 0 },
                sw: if opens_left { radius } else { 0 },
                ne: if opens_right { radius } else { 0 },
                se: if opens_right { radius } else { 0 },
            },
            lerp_colour(PANEL2, HOT_FILL, heat),
            Stroke::new(1.0, lerp_colour(HAIRLINE, BLAZE, heat)),
            StrokeKind::Inside,
        );

        x += block_w + gaps.get(block).copied().unwrap_or(0.0);
    }

    span
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Context, RawInput};

    const WELD: f32 = 1.0;
    const CUT: f32 = 11.0;
    const SEAM: f32 = (WELD + CUT) * 0.5;

    fn style(align: RowAlign) -> OperationRowStyle {
        OperationRowStyle { block: Vec2::new(20.0, 18.0), seam_gap: SEAM, align }
    }

    /// Runs the painter against a real `Context` and returns the rectangles drawn, in
    /// draw order, paired with the corner radii they were given.
    fn drawn(gaps: &[f32], style: &OperationRowStyle, width: f32) -> Vec<(Rect, CornerRadius)> {
        let ctx = Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(width, 60.0));
        let mut shapes = Vec::new();
        let mut out = ctx.run_ui(
            RawInput { screen_rect: Some(screen), ..Default::default() },
            |ui| {
                let rect = Rect::from_min_size(Pos2::new(0.0, 0.0), Vec2::new(width, 40.0));
                draw_operation_row(ui.painter(), rect, gaps, style, |_| 0.0);
            },
        );
        for clipped in &out.shapes {
            if let egui::Shape::Rect(r) = &clipped.shape {
                shapes.push((r.rect, r.corner_radius));
            }
        }
        out.textures_delta.clear();
        shapes
    }

    /// **The rule the two page copies were missing.** A welded run must round only at
    /// its own two ends; every seam inside it stays square, or the run reads as separate
    /// chips rather than as one kernel.
    #[test]
    fn a_welded_run_rounds_only_at_its_outside_corners() {
        // Four operations welded, then a cut, then four welded: [0 1 2 3][4 5 6 7].
        let gaps = [WELD, WELD, WELD, CUT, WELD, WELD, WELD];
        let shapes = drawn(&gaps, &style(RowAlign::Left), 400.0);
        assert_eq!(shapes.len(), 8);

        let opens_left: Vec<bool> = shapes.iter().map(|(_, r)| r.nw > 0).collect();
        let opens_right: Vec<bool> = shapes.iter().map(|(_, r)| r.ne > 0).collect();

        assert_eq!(
            opens_left,
            [true, false, false, false, true, false, false, false],
            "a block rounded its left corners inside a welded run"
        );
        assert_eq!(
            opens_right,
            [false, false, false, true, false, false, false, true],
            "a block rounded its right corners inside a welded run"
        );
        // Top and bottom corners always agree on a side; only left/right varies.
        for (_, r) in &shapes {
            assert_eq!(r.nw, r.sw);
            assert_eq!(r.ne, r.se);
        }
    }

    /// Every operation its own kernel: every block rounds on all four corners, which is
    /// the one case where the copies' behaviour was accidentally correct.
    #[test]
    fn a_fully_split_row_rounds_every_block_completely() {
        let gaps = [CUT; 8];
        for (_, r) in drawn(&gaps, &style(RowAlign::Left), 400.0) {
            assert!(r.nw > 0 && r.ne > 0, "a lone operation did not round both ends");
        }
    }

    /// One kernel: only the row's own two ends round, and the seven seams inside it stay
    /// square. This is the picture that reads as an anonymous bar when done wrong.
    #[test]
    fn a_fully_welded_row_is_one_shape_with_seams() {
        let shapes = drawn(&[WELD; 8], &style(RowAlign::Left), 400.0);
        assert!(shapes[0].1.nw > 0 && shapes[0].1.ne == 0, "the first block is not a left end");
        assert!(shapes[8].1.ne > 0 && shapes[8].1.nw == 0, "the last block is not a right end");
        for (i, (_, r)) in shapes.iter().enumerate().take(8).skip(1) {
            assert_eq!((r.nw, r.ne), (0, 0), "block {i} rounded a corner mid-run");
        }
    }

    /// The rounding flips at the halfway point of a slide rather than at either end, so
    /// a reshuffling partition never shows a gap that is visually open with square
    /// corners, or closed with round ones.
    #[test]
    fn a_gap_sliding_between_welded_and_cut_flips_its_corners_at_the_midpoint() {
        let just_under = [SEAM - 0.01, WELD];
        let just_over = [SEAM + 0.01, WELD];
        assert_eq!(drawn(&just_under, &style(RowAlign::Left), 200.0)[0].1.ne, 0);
        assert!(drawn(&just_over, &style(RowAlign::Left), 200.0)[0].1.ne > 0);
    }

    #[test]
    fn a_centred_row_sits_in_the_middle_and_a_left_row_starts_at_the_edge() {
        let gaps = [WELD; 8];
        let width = 400.0;
        let left = drawn(&gaps, &style(RowAlign::Left), width);
        let centred = drawn(&gaps, &style(RowAlign::Centre), width);

        assert!((left[0].0.left() - 0.0).abs() < 0.5, "a left row did not start at the edge");

        let span = centred[8].0.right() - centred[0].0.left();
        let left_margin = centred[0].0.left();
        let right_margin = width - centred[8].0.right();
        assert!(
            (left_margin - right_margin).abs() < 1.0,
            "the centred row is off-centre: {left_margin} against {right_margin} (span {span})"
        );
    }

    /// The recorded clamp trap, in its new home. A row narrower than its own blocks
    /// must shrink rather than panic, and the offscreen capture instrument renders the
    /// lane at 320x240 specifically to drive sizes nothing is meant to look good at.
    #[test]
    fn a_row_far_too_narrow_for_its_blocks_shrinks_instead_of_panicking() {
        for width in [1.0, 5.0, 20.0, 60.0] {
            let shapes = drawn(&[WELD; 8], &style(RowAlign::Left), width);
            assert_eq!(shapes.len(), 9, "blocks went missing at width {width}");
            for (rect, _) in &shapes {
                assert!(rect.width() > 0.0, "a block collapsed to nothing at width {width}");
            }
        }
    }

    /// A block with no gaps at all is one operation, which is a legal row and used to be
    /// the shape that indexed past the end of the gap slice.
    #[test]
    fn a_single_operation_with_no_gaps_is_a_legal_row() {
        let shapes = drawn(&[], &style(RowAlign::Left), 100.0);
        assert_eq!(shapes.len(), 1);
        assert!(shapes[0].1.nw > 0 && shapes[0].1.ne > 0, "a lone block did not round both ends");
    }

    /// The radius follows the block's height, so a pictogram block is not rounded into a
    /// pill by a constant measured against a block twice its size.
    #[test]
    fn the_corner_radius_scales_with_the_block_rather_than_being_fixed() {
        let big = OperationRowStyle { block: Vec2::new(20.0, 18.0), seam_gap: SEAM, align: RowAlign::Left };
        let small = OperationRowStyle { block: Vec2::new(12.0, 12.0), seam_gap: SEAM, align: RowAlign::Left };
        assert_eq!(big.radius(), 4, "the mock's own block lost its own radius");
        assert!(small.radius() < big.radius(), "a smaller block kept the larger radius");
        assert!(small.radius() >= 2, "a small block rounded down to a hard rectangle");
    }

    /// The returned span is what a caller draws a decoration against, so it has to match
    /// the geometry actually painted rather than the geometry requested.
    #[test]
    fn the_returned_span_matches_the_row_that_was_actually_drawn() {
        let gaps = [WELD; 8];
        let ctx = Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(400.0, 60.0));
        let mut span = 0.0;
        let mut out = ctx.run_ui(
            RawInput { screen_rect: Some(screen), ..Default::default() },
            |ui| {
                let rect = Rect::from_min_size(Pos2::ZERO, Vec2::new(400.0, 40.0));
                span = draw_operation_row(ui.painter(), rect, &gaps, &style(RowAlign::Left), |_| 0.0);
            },
        );
        out.textures_delta.clear();
        let shapes = drawn(&gaps, &style(RowAlign::Left), 400.0);
        let painted = shapes[8].0.right() - shapes[0].0.left();
        assert!(
            (span - painted).abs() < 0.5,
            "the reported span {span} does not match the painted {painted}"
        );
    }

    /// Heat is a continuous interpolation, not a two-state choice. A half-lit block must
    /// be a colour neither endpoint has, or the travelling light blinks.
    #[test]
    fn a_part_lit_block_is_genuinely_between_the_two_states() {
        let cold = lerp_colour(PANEL2, HOT_FILL, 0.0);
        let hot = lerp_colour(PANEL2, HOT_FILL, 1.0);
        let half = lerp_colour(PANEL2, HOT_FILL, 0.5);
        assert_eq!(cold, PANEL2);
        assert_eq!(hot, HOT_FILL);
        assert_ne!(half, cold);
        assert_ne!(half, hot);
    }

    /// Heat outside `0..=1` is clamped rather than producing a colour off either end of
    /// the ramp — a caller computing heat from a sine or a decay can overshoot.
    #[test]
    fn heat_outside_the_unit_interval_is_clamped_rather_than_extrapolated() {
        let ctx = Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(400.0, 60.0));
        let mut out = ctx.run_ui(
            RawInput { screen_rect: Some(screen), ..Default::default() },
            |ui| {
                let rect = Rect::from_min_size(Pos2::ZERO, Vec2::new(400.0, 40.0));
                draw_operation_row(ui.painter(), rect, &[WELD; 8], &style(RowAlign::Left), |i| {
                    if i % 2 == 0 { 5.0 } else { -5.0 }
                });
            },
        );
        let fills: Vec<Color32> = out
            .shapes
            .iter()
            .filter_map(|c| match &c.shape {
                egui::Shape::Rect(r) => Some(r.fill),
                _ => None,
            })
            .collect();
        out.textures_delta.clear();
        for fill in fills {
            assert!(fill == PANEL2 || fill == HOT_FILL, "heat extrapolated past an endpoint: {fill:?}");
        }
    }
}
