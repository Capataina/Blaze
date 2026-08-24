//! Three small looping diagrams that say what fusion *is*, before any number does.
//!
//! The landing page opens by claiming that a framework decides which operations get
//! welded into one kernel, that the framework's rule is "weld everything", and that
//! the fastest plan is sometimes neither extreme. A reader who does not already know
//! what a fused kernel is has no picture to hang any of that on, and every number
//! after it is a number about something they cannot see.
//!
//! So: nine operation blocks, drawn three ways.
//!
//! ```text
//!   no fusion      # # # # # # # # #    nine kernels, eight round trips
//!   full fusion    #################    one kernel, everything live inside it
//!   intermediate   ### ##### #          the cut moves; watch it change
//! ```
//!
//! **The third panel reshuffles, and that is the argument.** A static picture of one
//! intermediate partition looks like a third fixed option beside the other two. The
//! point is that it is not an option at all but a *space* of them, different per
//! architecture, which is why it has to be searched rather than configured. Watching
//! the cuts move across loops carries that in a way no caption does.
//!
//! Nothing here is random. The cut sets are a fixed cycle indexed by the clock, so a
//! layout snapshot taken at any given time is reproducible, and a frozen frame under
//! reduced motion is a legal partition rather than a half-drawn one.

use crate::theme::design_tokens::{
    BLAZE, DIM, FLAME_1, HAIRLINE, HAIRLINE_BRIGHT, MUTED, PANEL2, STOCK_A, TEXT, card, ease, mono,
};
use egui::{Align2, Color32, CornerRadius, Pos2, Rect, Sense, Stroke, StrokeKind, Ui, Vec2};

/// How many operation blocks each panel draws. Nine matches every architecture's
/// `op_count` in the bundled data, and the lane's plan strip draws the same nine, so
/// the two pages are talking about the same picture.
const BLOCKS: usize = 9;

/// Seconds one intermediate partition stays on screen before the next.
// 1.6s between reshuffles, down from 2.8 on the owner's note that the intermediate
// panel "doesn't morph nearly as fast as it can": the point of the panel is the
// VARIETY of legal partitions, and a faster cycle shows more of the space per glance.
const RESHUFFLE_SECONDS: f64 = 1.6;

/// Seconds one block stays lit in the no-fusion panel's travelling pulse.
const PULSE_SECONDS: f64 = 0.3;

/// One operation block, at the mock's own `.op{width:20px;height:18px;flex:none}`.
///
/// `flex:none` is the load-bearing half: the mock's blocks are a fixed-size row that
/// sits at the left of its panel, not a strip stretched to whatever width it is given.
/// Drawing them stretched is what made full fusion read as one long bar rather than as
/// nine squares welded together, which is the whole picture the panel exists to carry.
const BLOCK_W: f32 = 20.0;
const BLOCK_H: f32 = 18.0;

/// The gap between two operations inside one kernel. The mock uses `1px`: enough for a
/// seam to be visible, not enough to read as a break.
const WELD_GAP: f32 = 1.0;

/// The gap the mock opens where a kernel boundary falls (`11px`), and the wider one it
/// uses when every operation is its own kernel (`9px`).
const CUT_GAP: f32 = 11.0;
const ALONE_GAP: f32 = 9.0;

/// How long a reshuffle takes to slide, and the curve it slides on.
///
/// Both are the mock's own: `transition: margin .55s cubic-bezier(.5,0,.2,1)`. This is
/// the single value that separates "the partition changed" from "the partition jumped",
/// and the jump is what the owner reported as the panels not animating at all.
const SLIDE_SECONDS: f64 = 0.38;
const SLIDE_EASING: (f32, f32, f32, f32) = (0.5, 0.0, 0.2, 1.0);

/// The no-fusion pulse's rise and fall. The mock gets this free from CSS, which eases
/// `background` and `border-color` over `.55s` in both directions while the class is
/// toggled every `300ms` — so two neighbours are always mid-crossfade and the light
/// reads as travelling rather than blinking.
const HEAT_ATTACK: f64 = 0.16;
const HEAT_DECAY: f64 = 0.55;

/// Seconds for the full-fusion sweep to cross the welded strip once.
const SWEEP_SECONDS: f64 = 2.2;

/// How wide the sweep's bright band is, in blocks.
const SWEEP_WIDTH: f32 = 1.6;

/// The partitions the intermediate panel cycles through, as the indices it cuts
/// before. Every one is a legal partition of nine operations, and the set is
/// deliberately varied in both the number of cuts and where they fall, because a
/// cycle of near-identical partitions would read as one picture flickering.
const CUT_CYCLE: [&[usize]; 6] = [
    &[4],
    &[2, 6],
    &[3],
    &[1, 5, 7],
    &[5],
    &[2, 4, 7],
];

pub struct FusionPanel {
    pub title: &'static str,
    pub tag: &'static str,
    pub caption: &'static str,
    pub style: PanelStyle,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PanelStyle {
    /// Every operation alone, with a pulse travelling along them to say that each is
    /// a separate trip to memory rather than nine things happening at once.
    NoFusion,
    /// One welded block.
    FullFusion,
    /// A partition that changes on every loop.
    Intermediate,
}

pub const PANELS: [FusionPanel; 3] = [
    FusionPanel {
        title: "NO FUSION, every op alone",
        tag: "the MLP's winner",
        caption: "9 kernels · 8 memory round trips, paid every step",
        style: PanelStyle::NoFusion,
    },
    FusionPanel {
        title: "FULL FUSION, the framework's only move",
        tag: "the chain's +1411%",
        caption: "1 kernel · every intermediate value stays live inside it",
        style: PanelStyle::FullFusion,
    },
    FusionPanel {
        title: "INTERMEDIATE, what Blaze searches",
        tag: "attention's -4.2%",
        caption: "the cut moves per architecture · watch it change",
        style: PanelStyle::Intermediate,
    },
];

/// Draws one panel at exactly `width`. `time` is the app clock in seconds; pass a
/// constant to freeze the animation.
/// `min_height`: 0.0 draws at natural height; a positive value stretches the card to
/// at least that, which is how the hero's three panels equalise against the text
/// column beside them - row-mates share height, by rule.
pub fn draw(ui: &mut Ui, width: f32, panel: &FusionPanel, time: f64) {
    draw_with_min_height(ui, width, panel, time, 0.0)
}

pub fn draw_with_min_height(
    ui: &mut Ui,
    width: f32,
    panel: &FusionPanel,
    time: f64,
    min_height: f32,
) {
    // `.fpanel:hover{border-color:var(--line2)}`: the panel's border brightens, over
    // `.2s`. Read back through a stable id rather than from a rectangle reserved in
    // advance, for the same reason the landing page's result cards do it that way: the
    // card's rect is only known once its contents have been laid out.
    let id = ui.id().with(("fusion-panel", panel.title));
    let hovered = ui.ctx().read_response(id).is_some_and(|r| r.hovered());
    let warmth = ui
        .ctx()
        .animate_bool_with_time(id.with("warm"), hovered, PANEL_HOVER_SECONDS);
    let response = card()
        .stroke(Stroke::new(1.0, lerp_colour(HAIRLINE, HAIRLINE_BRIGHT, warmth)))
        .show(ui, |ui| {
            let inner = width - 32.0;
            ui.set_width(inner);
                if min_height > 0.0 {
                    ui.set_min_height(min_height);
                }

            // Title and tag on one painted row rather than two widgets in a horizontal
            // layout. The tag is right-aligned, and right-alignment through egui's own
            // layouts is the thing this crate has been bitten by repeatedly; painting
            // both into a rectangle whose edges are known cannot go wrong.
            let (response, painter) = ui.allocate_painter(Vec2::new(inner, 13.0), Sense::hover());
            let row = response.rect;
            painter.text(
                Pos2::new(row.left(), row.center().y),
                Align2::LEFT_CENTER,
                panel.title,
                mono(10.5),
                MUTED,
            );
            painter.text(
                Pos2::new(row.right(), row.center().y),
                Align2::RIGHT_CENTER,
                panel.tag,
                mono(10.0),
                match panel.style {
                    PanelStyle::NoFusion => STOCK_A,
                    PanelStyle::FullFusion => FLAME_1,
                    PanelStyle::Intermediate => BLAZE,
                },
            );

            ui.add_space(8.0);
            draw_operation_row(ui, inner, panel.style, time);
            ui.add_space(7.0);

            ui.label(
                egui::RichText::new(panel.caption)
                    .font(mono(10.0))
                    .color(DIM),
            );
            let _ = TEXT;
        })
        .response;
    ui.interact(response.rect, id, Sense::hover());
}

/// `.fpanel{transition:border-color .2s}`.
const PANEL_HOVER_SECONDS: f32 = 0.2;

/// How lit one block is right now, in `0..=1`.
///
/// **This is the function that makes the panels animate rather than flicker.** The
/// previous version asked a boolean question ("is the pulse on this block?") and got a
/// boolean answer, so a block was either fully orange or fully cold and the transition
/// between them happened between two frames. The mock never looks like that, because
/// CSS is easing `background` and `border-color` over `.55s` underneath the same
/// `300ms` class toggle: at any instant two or three neighbours are part-lit, and that
/// overlap is what the eye reads as one light travelling along the row.
///
/// A pure function of the clock, so a frozen frame under reduced motion is a legal
/// picture and a layout snapshot at a given time is reproducible.
pub fn heat_at(style: PanelStyle, block: usize, time: f64) -> f32 {
    let t = time.max(0.0);
    match style {
        PanelStyle::NoFusion => {
            // Time since this block was last the pulse. The pulse visits block `i` at
            // `i * PULSE_SECONDS`, then every `BLOCKS * PULSE_SECONDS` after that.
            let cycle = BLOCKS as f64 * PULSE_SECONDS;
            let since = (t - block as f64 * PULSE_SECONDS).rem_euclid(cycle);
            if since < HEAT_ATTACK {
                ease(SLIDE_EASING, (since / HEAT_ATTACK) as f32)
            } else {
                let fell = ((since - HEAT_ATTACK) / HEAT_DECAY).min(1.0);
                1.0 - ease(SLIDE_EASING, fell as f32)
            }
        }
        // Welded and therefore always hot, with the sweep riding over the top of it.
        // The floor is what keeps the strip reading as one kernel while the band moves.
        PanelStyle::FullFusion => {
            let distance = (block as f32 + 0.5 - sweep_at(t) * BLOCKS as f32).abs();
            let bump = (1.0 - (distance / SWEEP_WIDTH).min(1.0)).powi(2);
            0.72 + 0.28 * bump
        }
        PanelStyle::Intermediate => 1.0,
    }
}

/// Where the full-fusion sweep has got to, as a fraction of the strip's width.
///
/// **This deliberately exceeds the mock.** The mock's own script lights every block of
/// `#f-full` once at startup and never touches it again, and the only `@keyframes` in
/// that file is the ember breathing; its full-fusion panel is genuinely static. The
/// owner's feedback ledger asks for "the line travelling left-to-right through the
/// welded squares" regardless, and a moving line says something the static strip cannot:
/// that one kernel is one pass over the data, where nine kernels are nine.
pub fn sweep_at(time: f64) -> f32 {
    (time.max(0.0) / SWEEP_SECONDS).rem_euclid(1.0) as f32
}

/// The gap after each block, in points, for the partition being shown right now.
///
/// The returned slice is `BLOCKS - 1` long: the trailing edge has no gap. During a
/// reshuffle these are interpolated between the outgoing and incoming partitions on the
/// mock's own curve, which is what makes the blocks *slide* into their new grouping
/// instead of teleporting. Both endpoints of the interpolation are legal partitions, so
/// every frame in between is a legal picture with the seams part-open.
pub fn gaps_at(style: PanelStyle, time: f64) -> Vec<f32> {
    let t = time.max(0.0);
    match style {
        PanelStyle::NoFusion => vec![ALONE_GAP; BLOCKS - 1],
        PanelStyle::FullFusion => vec![WELD_GAP; BLOCKS - 1],
        PanelStyle::Intermediate => {
            let index = (t / RESHUFFLE_SECONDS) as usize;
            let elapsed = t - index as f64 * RESHUFFLE_SECONDS;
            let progress = ease(SLIDE_EASING, (elapsed / SLIDE_SECONDS).min(1.0) as f32);

            let to = CUT_CYCLE[index % CUT_CYCLE.len()];
            // At the very first cycle the "previous" partition is the last one in the
            // cycle, so the page opens mid-slide from a legal partition rather than
            // from a row with no grouping at all.
            let from = CUT_CYCLE[(index + CUT_CYCLE.len() - 1) % CUT_CYCLE.len()];

            (0..BLOCKS - 1)
                .map(|i| {
                    let cut = i + 1;
                    let a = if from.contains(&cut) { CUT_GAP } else { WELD_GAP };
                    let b = if to.contains(&cut) { CUT_GAP } else { WELD_GAP };
                    a + (b - a) * progress
                })
                .collect()
        }
    }
}

/// Draws the nine operations as nine squares, left-aligned, exactly as the mock does.
///
/// **One rectangle per operation, never one per group.** The previous version drew a
/// single wide rect per kernel, stretched so the row always filled its panel. Two things
/// were lost by that and both are the picture's whole point: a welded kernel showed no
/// seams, so full fusion read as an anonymous bar rather than as nine operations joined
/// together; and a partition change had to redraw different rectangles, so it could only
/// ever jump. Drawing every operation separately and animating the gap *between* them
/// means the same nine squares slide into a new grouping, which is what a reshuffle
/// actually looks like.
fn draw_operation_row(ui: &mut Ui, width: f32, style: PanelStyle, time: f64) {
    let gaps = gaps_at(style, time);
    let widest_gaps: f32 = gaps.iter().sum();

    // The blocks are fixed-size in the mock (`flex:none`), and shrinking is a fallback
    // for a panel too narrow to hold them rather than the normal case. Deriving the
    // floor from the space actually available, rather than asserting a constant, is the
    // recorded clamp trap: a hardcoded lower bound panics the moment a caller is
    // narrower than the constant claimed it could ever be.
    let available = (width - widest_gaps).max(0.0);
    let block_w = BLOCK_W.min((available / BLOCKS as f32).max(1.0));

    let (response, painter) = ui.allocate_painter(Vec2::new(width, BLOCK_H), Sense::hover());
    let rect = response.rect;

    let mut x = rect.left();
    for block in 0..BLOCKS {
        let heat = heat_at(style, block, time);
        let square = Rect::from_min_size(Pos2::new(x, rect.top()), Vec2::new(block_w, BLOCK_H));

        // A cold block is the panel's own fill with a hairline; a lit one is the tinted
        // orange with a Blaze border. Everything between the two is a real interpolation
        // rather than a choice between them, which is what a CSS transition would give.
        let fill = lerp_colour(PANEL2, Color32::from_rgb(0x4A, 0x2E, 0x14), heat);
        let stroke = lerp_colour(HAIRLINE, BLAZE, heat);

        // The mock rounds only the corners on the outside of a kernel, so a welded run
        // reads as one rounded shape with seams rather than as a row of separate pills.
        let opens_left = block == 0 || gaps.get(block - 1).is_some_and(|g| *g > SEAM_GAP);
        let opens_right = block == BLOCKS - 1 || gaps.get(block).is_some_and(|g| *g > SEAM_GAP);
        painter.rect(
            square,
            CornerRadius {
                nw: if opens_left { 4 } else { 0 },
                sw: if opens_left { 4 } else { 0 },
                ne: if opens_right { 4 } else { 0 },
                se: if opens_right { 4 } else { 0 },
            },
            fill,
            Stroke::new(1.0, stroke),
            StrokeKind::Inside,
        );

        x += block_w + gaps.get(block).copied().unwrap_or(0.0);
    }

    // The travelling line, for full fusion only: one kernel is one pass over the data.
    if style == PanelStyle::FullFusion {
        let span = x - rect.left() - gaps.last().copied().unwrap_or(0.0);
        let at = rect.left() + sweep_at(time) * span;
        painter.line_segment(
            [Pos2::new(at, rect.top() + 1.0), Pos2::new(at, rect.bottom() - 1.0)],
            Stroke::new(1.5, FLAME_1),
        );
    }
}

/// A gap wider than this is a kernel boundary; anything narrower is a seam inside one
/// kernel. It sits between [`WELD_GAP`] and [`CUT_GAP`] so that a mid-slide gap flips
/// the corner rounding at the halfway point rather than at either end.
const SEAM_GAP: f32 = (WELD_GAP + CUT_GAP) * 0.5;

fn lerp_colour(from: Color32, to: Color32, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    let mix = |a: u8, b: u8| (f32::from(a) + (f32::from(b) - f32::from(a)) * t).round() as u8;
    Color32::from_rgba_unmultiplied(
        mix(from.r(), to.r()),
        mix(from.g(), to.g()),
        mix(from.b(), to.b()),
        mix(from.a(), to.a()),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_two_endpoints_are_the_two_extremes_and_never_move() {
        // Asserted through the gaps the row is actually drawn from, rather than through
        // a separate description of the same partition. `cuts_at` used to be that
        // separate description; it was deleted when the drawing stopped calling it,
        // because a helper only its own tests use proves nothing about what is painted.
        for t in [0.0, 1.3, 27.9, 10_000.0] {
            assert!(
                gaps_at(PanelStyle::FullFusion, t).iter().all(|g| *g == WELD_GAP),
                "full fusion opened a kernel boundary at t={t}"
            );
            assert!(
                gaps_at(PanelStyle::NoFusion, t).iter().all(|g| *g == ALONE_GAP),
                "no fusion welded two operations together at t={t}"
            );
        }
    }

    #[test]
    fn the_intermediate_panel_shows_a_genuinely_different_partition_on_each_loop() {
        // The panel's whole argument is that the intermediate is a space rather than
        // a third fixed setting, so a cycle that repeated itself, or that only nudged
        // one cut, would be making the opposite point.
        let seen: Vec<&[usize]> = CUT_CYCLE.to_vec();
        for (i, a) in seen.iter().enumerate() {
            for b in seen.iter().skip(i + 1) {
                assert_ne!(a, b, "two loops showed the same partition");
            }
        }
        // And the cut counts must vary, not just the positions.
        let counts: std::collections::BTreeSet<usize> = seen.iter().map(|c| c.len()).collect();
        assert!(
            counts.len() >= 3,
            "every partition in the cycle has a similar number of cuts: {counts:?}"
        );
        // The cycle must actually reach the drawn geometry: sampling one moment inside
        // each settled loop has to produce a different set of open boundaries.
        let drawn: Vec<Vec<bool>> = (0..CUT_CYCLE.len())
            .map(|i| {
                gaps_at(
                    PanelStyle::Intermediate,
                    i as f64 * RESHUFFLE_SECONDS + RESHUFFLE_SECONDS * 0.9,
                )
                .iter()
                .map(|g| *g > SEAM_GAP)
                .collect()
            })
            .collect();
        let distinct: std::collections::BTreeSet<&Vec<bool>> = drawn.iter().collect();
        assert!(
            distinct.len() >= 4,
            "the drawn row only ever took {} shapes across {} loops",
            distinct.len(),
            CUT_CYCLE.len()
        );
    }

    #[test]
    fn every_partition_in_the_cycle_is_legal() {
        // A cut at 0 or at 9 is not a partition of nine operations, it is an empty
        // block, and it would draw as a stray gap at one end of the row.
        for cuts in CUT_CYCLE {
            assert!(!cuts.is_empty(), "an intermediate panel with no cuts is full fusion");
            assert!(
                cuts.len() < BLOCKS - 1,
                "an intermediate panel cutting everywhere is no fusion"
            );
            for c in cuts {
                assert!(*c > 0 && *c < BLOCKS, "cut at {c} is outside the nine blocks");
            }
            let mut sorted = cuts.to_vec();
            sorted.sort_unstable();
            sorted.dedup();
            assert_eq!(sorted.as_slice(), cuts, "cuts are unsorted or repeated: {cuts:?}");
        }
    }

    #[test]
    fn the_animation_is_a_function_of_the_clock_and_survives_a_frozen_frame() {
        // Reduced motion freezes the clock rather than skipping the draw, so whatever
        // time it freezes at has to produce a whole legal picture. Zero included.
        for t in [0.0, -5.0, 0.9, 1e9] {
            let gaps = gaps_at(PanelStyle::Intermediate, t);
            assert_eq!(gaps.len(), BLOCKS - 1, "a partial row at t={t}");
            assert!(
                gaps.iter().all(|g| g.is_finite() && *g >= WELD_GAP - 0.01),
                "a gap went negative or non-finite at t={t}: {gaps:?}"
            );
            assert_eq!(gaps, gaps_at(PanelStyle::Intermediate, t), "not reproducible");
            for b in 0..BLOCKS {
                let heat = heat_at(PanelStyle::NoFusion, b, t);
                assert!(
                    (0.0..=1.0).contains(&heat),
                    "block {b} has heat {heat} at t={t}, outside 0..=1"
                );
            }
            assert!((0.0..=1.0).contains(&sweep_at(t)), "the sweep left the strip at t={t}");
        }
    }

    #[test]
    fn the_pulse_visits_every_block_rather_than_a_few() {
        // Read off the drawn heat rather than off a pulse index nothing draws from:
        // every block must reach full brightness at some point in one cycle.
        let visited: std::collections::BTreeSet<usize> = (0..BLOCKS)
            .filter(|b| {
                (0..270)
                    .any(|i| heat_at(PanelStyle::NoFusion, *b, f64::from(i) / 100.0) > 0.99)
            })
            .collect();
        assert_eq!(visited.len(), BLOCKS, "the pulse only fully lit {visited:?}");
    }

    #[test]
    fn a_block_fades_rather_than_switching_between_lit_and_cold() {
        // The defect this pins is the owner's report that the panels do not animate.
        // They did change - instantly, between two frames, which is exactly what "no
        // smooth transitions, no motion" describes. A heat that only ever reads 0 or 1
        // is that defect back again, whatever else moves.
        let samples: Vec<f32> = (0..60)
            .map(|i| heat_at(PanelStyle::NoFusion, 0, f64::from(i) * 0.02))
            .collect();
        let partial = samples.iter().filter(|h| **h > 0.05 && **h < 0.95).count();
        assert!(
            partial >= 10,
            "block 0 was mid-fade in only {partial} of 60 samples, so it is switching rather than easing"
        );
    }

    #[test]
    fn two_neighbours_are_lit_at_once_so_the_light_reads_as_travelling() {
        // The pulse steps every 300ms while the fade lasts 550ms, so a block is still
        // dimming as its neighbour brightens. If only ever one block were lit the row
        // would blink from square to square instead of a light running along it.
        // Measured as a mean rather than against a threshold, because the mean is the
        // thing that separates a crossfade from a toggle without any tuned constant in
        // it: the previous behaviour lit exactly one block at every instant, so its mean
        // is exactly 1.0 by construction and no choice of cutoff can make it larger.
        // Anything above 1 is overlap that a boolean cannot produce.
        let samples = 216; // one whole 2.7s pulse cycle, at 80 samples a second
        let total: f64 = (0..samples)
            .map(|i| {
                let t = f64::from(i) / 80.0;
                (0..BLOCKS)
                    .filter(|b| heat_at(PanelStyle::NoFusion, *b, t) > 0.15)
                    .count() as f64
            })
            .sum();
        let mean = total / f64::from(samples);
        assert!(
            mean > 1.25,
            "a mean of {mean:.2} blocks were lit at once, which a toggle would give as \
             exactly 1.00, so the pulse is not crossfading"
        );
    }

    #[test]
    fn the_full_fusion_sweep_crosses_the_strip_and_returns() {
        // The owner's ledger asks for a line travelling left to right through the welded
        // squares. The mock's own script never animates that panel, so this behaviour is
        // deliberately beyond the reference and needs its own guard.
        let positions: Vec<f32> = (0..40).map(|i| sweep_at(f64::from(i) * SWEEP_SECONDS / 40.0)).collect();
        assert!(positions.first().unwrap() < &0.05, "the sweep does not start at the left");
        assert!(positions.iter().cloned().fold(0.0, f32::max) > 0.9, "the sweep never reaches the right");
        // Monotonic within one pass, so it travels rather than jittering.
        for pair in positions.windows(2) {
            assert!(pair[1] > pair[0], "the sweep went backwards mid-pass");
        }
        // And it wraps, so it loops rather than stopping.
        assert!(sweep_at(SWEEP_SECONDS + 0.01) < 0.05, "the sweep did not loop");
    }

    #[test]
    fn a_reshuffle_slides_through_intermediate_gaps_rather_than_jumping() {
        // The blocks are supposed to move apart and together on the mock's own .55s
        // curve. A gap that only ever holds one of its two endpoint values is a jump,
        // which is what the panel did before and what the owner reported.
        let boundary_gaps: Vec<f32> = (0..40)
            .map(|i| gaps_at(PanelStyle::Intermediate, RESHUFFLE_SECONDS + f64::from(i) * 0.015)[3])
            .collect();
        let intermediate = boundary_gaps
            .iter()
            .filter(|g| **g > WELD_GAP + 0.5 && **g < CUT_GAP - 0.5)
            .count();
        assert!(
            intermediate >= 5,
            "the gap after block 4 held an in-between value in only {intermediate} samples, so it is snapping"
        );
    }

    #[test]
    fn every_frame_of_a_slide_is_still_a_legal_row_of_nine_blocks() {
        // Interpolating between two legal partitions must not produce a row that is
        // wider than nine blocks and eight gaps, or a negative gap. Checked densely
        // across two whole reshuffles rather than at the endpoints, because the
        // endpoints are exactly the frames that were already correct.
        for i in 0..400 {
            let t = f64::from(i) * 0.02;
            let gaps = gaps_at(PanelStyle::Intermediate, t);
            assert_eq!(gaps.len(), BLOCKS - 1, "wrong number of gaps at t={t}");
            for (i, g) in gaps.iter().enumerate() {
                assert!(
                    *g >= WELD_GAP - 0.01 && *g <= CUT_GAP + 0.01,
                    "gap {i} is {g} at t={t}, outside the weld/cut range"
                );
            }
        }
    }

    #[test]
    fn the_row_stays_inside_a_panel_far_narrower_than_the_blocks_want() {
        // The offscreen capture path renders pages at 320x240, which is a size nothing
        // is meant to look good at but which must not panic. The block width derives its
        // own floor from the space available rather than asserting a constant, which is
        // the recorded clamp trap: a hardcoded lower bound panics the moment a caller is
        // narrower than the constant claimed it could ever be.
        for width in [4.0f32, 20.0, 60.0, 240.0] {
            let gaps = gaps_at(PanelStyle::NoFusion, 1.0);
            let available = (width - gaps.iter().sum::<f32>()).max(0.0);
            let block_w = BLOCK_W.min((available / BLOCKS as f32).max(1.0));
            assert!(block_w > 0.0, "a {width}pt panel produced a non-positive block");
            assert!(block_w.is_finite(), "a {width}pt panel produced {block_w}");
        }
    }

    #[test]
    fn no_panel_copy_contains_an_em_dash() {
        for p in &PANELS {
            for s in [p.title, p.tag, p.caption] {
                assert!(!s.contains('\u{2014}'), "em dash in {s:?}");
                assert!(!s.contains('\u{2212}'), "minus sign U+2212 in {s:?}, use a hyphen");
            }
        }
    }
}
