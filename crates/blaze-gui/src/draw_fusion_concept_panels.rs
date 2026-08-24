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

use crate::design_tokens::{
    BLAZE, DIM, FLAME_1, HAIRLINE, MUTED, PANEL2, STOCK_A, TEXT, card, mono,
};
use egui::{Align2, Color32, CornerRadius, Pos2, Rect, Sense, Stroke, StrokeKind, Ui, Vec2};

/// How many operation blocks each panel draws. Nine matches every architecture's
/// `op_count` in the bundled data, and the lane's plan strip draws the same nine, so
/// the two pages are talking about the same picture.
const BLOCKS: usize = 9;

/// Seconds one intermediate partition stays on screen before the next.
const RESHUFFLE_SECONDS: f64 = 2.8;

/// Seconds one block stays lit in the no-fusion panel's travelling pulse.
const PULSE_SECONDS: f64 = 0.3;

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
pub fn draw(ui: &mut Ui, width: f32, panel: &FusionPanel, time: f64) {
    card().show(ui, |ui| {
        let inner = width - 32.0;
        ui.set_width(inner);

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
    });
}

/// The cuts a panel shows at this moment. Separated from the drawing so the tests can
/// interrogate the animation without a `Ui`.
pub fn cuts_at(style: PanelStyle, time: f64) -> Vec<usize> {
    match style {
        // Nine separate kernels means a cut before every operation.
        PanelStyle::NoFusion => (1..BLOCKS).collect(),
        PanelStyle::FullFusion => Vec::new(),
        PanelStyle::Intermediate => {
            let index = (time.max(0.0) / RESHUFFLE_SECONDS) as usize % CUT_CYCLE.len();
            CUT_CYCLE[index].to_vec()
        }
    }
}

/// Which block the travelling pulse is on, for the no-fusion panel.
fn pulse_index(time: f64) -> usize {
    (time.max(0.0) / PULSE_SECONDS) as usize % BLOCKS
}

fn draw_operation_row(ui: &mut Ui, width: f32, style: PanelStyle, time: f64) {
    let height = 18.0;
    let (response, painter) = ui.allocate_painter(Vec2::new(width, height), Sense::hover());
    let rect = response.rect;

    let cuts = cuts_at(style, time);
    // Group consecutive operations into the blocks the cuts leave behind. Same
    // grouping the lane's plan strip does, deliberately: the two pictures have to
    // agree or the page teaches one thing and the cockpit shows another.
    let mut groups: Vec<(usize, usize)> = Vec::new();
    let mut start = 0usize;
    for cut in cuts.iter().copied().filter(|c| *c > 0 && *c < BLOCKS) {
        groups.push((start, cut));
        start = cut;
    }
    groups.push((start, BLOCKS));

    let gap = 5.0;
    let total_gap = gap * (groups.len().saturating_sub(1)) as f32;
    let per_op = ((rect.width() - total_gap) / BLOCKS as f32).max(2.0);
    let pulse = pulse_index(time);

    let mut x = rect.left();
    for (from, to) in &groups {
        let w = per_op * (to - from) as f32;
        let block = Rect::from_min_size(Pos2::new(x, rect.top()), Vec2::new(w, height));
        let hot = match style {
            // The pulse walks the row, so each kernel is momentarily the one running.
            PanelStyle::NoFusion => pulse >= *from && pulse < *to,
            PanelStyle::FullFusion | PanelStyle::Intermediate => true,
        };
        let (fill, stroke) = if hot {
            (
                Color32::from_rgba_unmultiplied(0xF6, 0x82, 0x1F, 0x2E),
                Stroke::new(1.0, BLAZE),
            )
        } else {
            (PANEL2, Stroke::new(1.0, HAIRLINE))
        };
        painter.rect(block, CornerRadius::same(3), fill, stroke, StrokeKind::Inside);
        x += w + gap;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_two_endpoints_are_the_two_extremes_and_never_move() {
        for t in [0.0, 1.3, 27.9, 10_000.0] {
            assert_eq!(cuts_at(PanelStyle::FullFusion, t), Vec::<usize>::new());
            assert_eq!(
                cuts_at(PanelStyle::NoFusion, t),
                (1..BLOCKS).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn the_intermediate_panel_shows_a_genuinely_different_partition_on_each_loop() {
        // The panel's whole argument is that the intermediate is a space rather than
        // a third fixed setting, so a cycle that repeated itself, or that only nudged
        // one cut, would be making the opposite point.
        let seen: Vec<Vec<usize>> = (0..CUT_CYCLE.len())
            .map(|i| cuts_at(PanelStyle::Intermediate, i as f64 * RESHUFFLE_SECONDS + 0.1))
            .collect();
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
            let cuts = cuts_at(PanelStyle::Intermediate, t);
            assert!(!cuts.is_empty() && cuts.iter().all(|c| *c > 0 && *c < BLOCKS));
            assert_eq!(cuts, cuts_at(PanelStyle::Intermediate, t), "not reproducible");
            assert!(pulse_index(t) < BLOCKS, "the pulse left the row at t={t}");
        }
    }

    #[test]
    fn the_pulse_visits_every_block_rather_than_a_few() {
        let visited: std::collections::BTreeSet<usize> = (0..200)
            .map(|i| pulse_index(f64::from(i) * PULSE_SECONDS))
            .collect();
        assert_eq!(visited.len(), BLOCKS, "the pulse only reached {visited:?}");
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
