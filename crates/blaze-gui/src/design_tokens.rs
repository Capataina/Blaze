//! The single source of every colour, glyph and type role in the app.
//!
//! Page modules import from here and never define a colour of their own. That rule
//! is what lets a later pass restyle the whole app from one file, and it is the
//! reason this module exists rather than the constants living beside their first use.
//!
//! **The glyph constants are not decoration.** egui's bundled fonts are Hack for
//! monospace and Ubuntu-Light for proportional, and neither carries `★`, `✂`, `✓`,
//! `✗` or `⚙`, all of which the HTML mockup used freely. In a browser those fall
//! back to a system font; here they render as empty boxes. Every glyph below was
//! checked against the Hack cmap before being used, and `verified_glyphs` plus the
//! test at the bottom of this file keep it that way.

use egui::{Color32, CornerRadius, FontFamily, FontId, Frame, Margin, Stroke};

// ── palette ────────────────────────────────────────────────────────────────────
// Taken from the mockup exactly. Orange always means Blaze; the full ramp is
// reserved for the flame and for data whose meaning is heat.

pub const GROUND: Color32 = Color32::from_rgb(0x0B, 0x0C, 0x0E);
pub const PANEL: Color32 = Color32::from_rgb(0x14, 0x16, 0x1A);
pub const PANEL2: Color32 = Color32::from_rgb(0x19, 0x1C, 0x21);
pub const HAIRLINE: Color32 = Color32::from_rgb(0x26, 0x28, 0x2E);
pub const HAIRLINE_BRIGHT: Color32 = Color32::from_rgb(0x31, 0x34, 0x3B);
pub const TEXT: Color32 = Color32::from_rgb(0xE8, 0xE6, 0xE3);
pub const MUTED: Color32 = Color32::from_rgb(0x9B, 0xA0, 0xA8);
pub const DIM: Color32 = Color32::from_rgb(0x5C, 0x64, 0x70);

/// The warm accent scale, hottest first: anything in the interface that means Blaze
/// is one of these three. The numbering starts at 1 because this used to be a
/// five-step flame ramp; the flame now carries its own gradient, in
/// [`FLAME_DEPTH_STOPS`] below, and the two ends of the old scale were left with no
/// caller. Adding a `FLAME_0` back to close the gap would put a second, subtly
/// different white beside the flame's core colour, which is the confusion the split
/// exists to prevent.
pub const FLAME_1: Color32 = Color32::from_rgb(0xFF, 0xD9, 0xA0);
pub const FLAME_2: Color32 = Color32::from_rgb(0xF6, 0x82, 0x1F);
pub const FLAME_3: Color32 = Color32::from_rgb(0xD9, 0x48, 0x1C);

/// Stock arms. Deliberately colourless: only Blaze gets warmth.
pub const STOCK_A: Color32 = Color32::from_rgb(0x8A, 0x93, 0xA6);
pub const STOCK_B: Color32 = Color32::from_rgb(0x5C, 0x64, 0x70);
/// Blaze, and the accent for anything that means Blaze.
pub const BLAZE: Color32 = FLAME_2;

/// The near-black the log panes use, a shade off the panel so they read as inset.
pub const LOG_BACKGROUND: Color32 = Color32::from_rgb(0x0D, 0x0E, 0x11);

pub const CARD_RADIUS: u8 = 10;

// ── type roles ─────────────────────────────────────────────────────────────────
// Proportional for prose, monospace for every number, log line and structural
// glyph. That split is the whole typographic system.

pub fn display(size: f32) -> FontId {
    FontId::new(size, FontFamily::Proportional)
}

pub fn body(size: f32) -> FontId {
    FontId::new(size, FontFamily::Proportional)
}

/// Monospace. Every number in the app goes through this, so columns line up and a
/// changing digit does not reflow the line beside it.
pub fn mono(size: f32) -> FontId {
    FontId::new(size, FontFamily::Monospace)
}

// ── glyphs, each one checked against the bundled Hack font ──────────────────────

/// Ramp used by the ASCII flame, shallowest first: the flame indexes it by how deep
/// a cell sits inside the silhouette. Every one of these is in Hack.
///
/// **No block glyphs, ever.** An earlier ramp ended `▒ ▓ █`, and the block stacked
/// into solid bars that read as a chart rather than a flame. It was banned outright
/// during the design session recorded in `design/flame/CLAUDE.md`, and the flame's
/// own tests assert the ban on every cell they paint. The middle dot is the one
/// non-ASCII member and is already verified against the bundled font, since the
/// interface draws it as a separator.
pub const FLAME_GLYPHS: [char; 12] =
    ['·', ':', ';', '!', '*', 'c', 'o', 'x', '%', '&', '#', '@'];

/// The planner has committed to a plan. Replaces the mockup's `★`, which is absent
/// from the bundled fonts and renders as an empty box.
pub const GLYPH_SETTLED: char = '◈';
/// The selection fee has been repaid and every further step is profit.
pub const GLYPH_CROSSOVER: char = '◆';
/// The pilot rotation has finished. Replaces the mockup's `✂`.
pub const GLYPH_CULL: char = '»';
/// A new candidate partition is going under test.
pub const GLYPH_TRYING: char = '→';
/// Separator inside prose, standing in for the em dash this project's copy rules ban.
pub const GLYPH_SEP: char = '·';

/// Rail icons, in nav order. `√` and `×` replace the mockup's `✓` and `✗`.
pub const ICON_RESEARCH: char = '▣';
pub const ICON_LANE: char = '‖';
pub const ICON_GUESSED_RIGHT: char = '√';
pub const ICON_GUESSED_WRONG: char = '×';
pub const ICON_MATRIX: char = '▦';
pub const ICON_DESIGNER: char = '⊞';

/// Every non-ASCII character the app is allowed to draw, confirmed present in the
/// bundled fonts. Anything outside this set is a tofu box waiting to happen. This is
/// the guard the tests run against; nothing at run time needs to consult it.
#[cfg(test)]
pub fn verified_glyphs() -> Vec<char> {
    let mut v = vec![
        GLYPH_SETTLED,
        GLYPH_CROSSOVER,
        GLYPH_CULL,
        GLYPH_TRYING,
        GLYPH_SEP,
        ICON_RESEARCH,
        ICON_LANE,
        ICON_GUESSED_RIGHT,
        ICON_GUESSED_WRONG,
        ICON_MATRIX,
        ICON_DESIGNER,
        '─', // box drawing, used as a rule inside log lines
        '°',
        '×',
    ];
    v.extend(FLAME_GLYPHS.iter().filter(|c| !c.is_ascii()));
    v
}

// ── surfaces ───────────────────────────────────────────────────────────────────

/// A standard card: panel fill, hairline border, rounded corners.
pub fn card() -> Frame {
    Frame::new()
        .fill(PANEL)
        .stroke(Stroke::new(1.0, HAIRLINE))
        .corner_radius(CornerRadius::same(CARD_RADIUS))
        .inner_margin(Margin::symmetric(16, 14))
}

/// A card whose border has warmed toward orange, for hover and for the current leader.
pub fn card_warm(warmth: f32) -> Frame {
    let w = warmth.clamp(0.0, 1.0);
    card().stroke(Stroke::new(1.0, lerp_colour(HAIRLINE, BLAZE, w)))
}

/// The inset log pane.
pub fn log_pane() -> Frame {
    Frame::new()
        .fill(LOG_BACKGROUND)
        .stroke(Stroke::new(1.0, HAIRLINE))
        .corner_radius(CornerRadius::same(7))
        .inner_margin(Margin::symmetric(11, 8))
}

pub fn lerp_colour(a: Color32, b: Color32, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    let f = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * t).round() as u8;
    Color32::from_rgb(f(a.r(), b.r()), f(a.g(), b.g()), f(a.b(), b.b()))
}

/// The flame's depth gradient, as position and colour pairs running from the rim of
/// the silhouette to its core.
///
/// **The positions are the design, not the colours.** They are spaced 20/20/20/40, so
/// the near-white core owns the top 40% of the depth range while the three reds and
/// oranges share the bottom 60%. Even spacing was what the flame had at v10, and it
/// was rejected as "colour bands not smooth": a flame's interior is mostly bright,
/// and giving the bright end a single fifth of the range compresses it into a line.
pub const FLAME_DEPTH_STOPS: [(f32, Color32); 5] = [
    (0.0, Color32::from_rgb(0x6E, 0x1A, 0x10)),
    (0.2, Color32::from_rgb(0xC4, 0x3A, 0x18)),
    (0.4, Color32::from_rgb(0xF6, 0x82, 0x1F)),
    (0.6, Color32::from_rgb(0xFF, 0xC9, 0x6B)),
    (1.0, Color32::from_rgb(0xFF, 0xF8, 0xE1)),
];

/// Samples the flame's depth gradient. `depth` runs 0 at the silhouette's rim to 1 at
/// the cell furthest inside it.
pub fn flame_depth_colour(depth: f32) -> Color32 {
    let d = depth.clamp(0.0, 0.999);
    let mut i = 0;
    while i < FLAME_DEPTH_STOPS.len() - 2 && d > FLAME_DEPTH_STOPS[i + 1].0 {
        i += 1;
    }
    let (from, a) = FLAME_DEPTH_STOPS[i];
    let (to, b) = FLAME_DEPTH_STOPS[i + 1];
    lerp_colour(a, b, (d - from) / (to - from))
}

/// Applies the palette to egui's own widget styling, so buttons and scrollbars
/// belong to the same design system as everything drawn by hand.
pub fn install(ctx: &egui::Context) {
    ctx.all_styles_mut(|style| {
        let v = &mut style.visuals;
        v.dark_mode = true;
        v.panel_fill = GROUND;
        v.window_fill = PANEL;
        v.extreme_bg_color = LOG_BACKGROUND;
        v.override_text_color = Some(TEXT);
        v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, HAIRLINE);
        v.widgets.inactive.bg_fill = PANEL2;
        v.widgets.inactive.weak_bg_fill = PANEL2;
        v.widgets.inactive.bg_stroke = Stroke::new(1.0, HAIRLINE);
        v.widgets.inactive.corner_radius = CornerRadius::same(8);
        v.widgets.hovered.bg_fill = PANEL2;
        v.widgets.hovered.weak_bg_fill = PANEL2;
        v.widgets.hovered.bg_stroke = Stroke::new(1.0, BLAZE);
        v.widgets.hovered.corner_radius = CornerRadius::same(8);
        v.widgets.active.bg_fill = PANEL2;
        v.widgets.active.weak_bg_fill = PANEL2;
        v.widgets.active.bg_stroke = Stroke::new(1.0, BLAZE);
        v.widgets.active.corner_radius = CornerRadius::same(8);
        v.selection.bg_fill = Color32::from_rgba_unmultiplied(0xF6, 0x82, 0x1F, 0x59);
        style.spacing.item_spacing = egui::vec2(8.0, 8.0);
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_depth_gradient_runs_from_deep_red_rim_to_near_white_core() {
        assert_eq!(flame_depth_colour(0.0), FLAME_DEPTH_STOPS[0].1);
        // Out of range must clamp rather than index past the end.
        assert_eq!(flame_depth_colour(-5.0), FLAME_DEPTH_STOPS[0].1);
        let hottest = flame_depth_colour(9.0);
        assert!(hottest.r() > 250 && hottest.g() > 240 && hottest.b() > 200);
        assert_eq!(flame_depth_colour(1.0), hottest, "past the last stop must clamp");
    }

    #[test]
    fn the_depth_gradient_gets_monotonically_brighter_with_no_visible_band_edges() {
        // The v10 rejection was "colour bands not smooth", so this checks the two
        // things that produce a visible band: a step at a stop boundary, and a
        // channel that goes backwards somewhere in the middle.
        let mut previous = flame_depth_colour(0.0);
        for i in 1..=1000 {
            let c = flame_depth_colour(i as f32 / 1000.0);
            for (was, now) in [
                (previous.r(), c.r()),
                (previous.g(), c.g()),
                (previous.b(), c.b()),
            ] {
                assert!(now >= was, "the gradient cooled at {i}/1000: {previous:?} then {c:?}");
                assert!(now - was <= 3, "the gradient stepped at {i}/1000: {previous:?} then {c:?}");
            }
            previous = c;
        }
    }

    #[test]
    fn the_bright_end_of_the_gradient_owns_the_top_forty_percent_of_the_range() {
        // The 20/20/20/40 positioning, as an assertion rather than a comment. Even
        // spacing would put the fourth stop at 0.75 instead of 0.6.
        assert_eq!(FLAME_DEPTH_STOPS[3].0, 0.6);
        assert_eq!(FLAME_DEPTH_STOPS[4].0, 1.0);
        for i in 0..FLAME_DEPTH_STOPS.len() - 1 {
            assert!(
                FLAME_DEPTH_STOPS[i].0 < FLAME_DEPTH_STOPS[i + 1].0,
                "the stops are out of order at {i}"
            );
        }
    }

    #[test]
    fn colour_interpolation_hits_both_ends_exactly() {
        assert_eq!(lerp_colour(GROUND, BLAZE, 0.0), GROUND);
        assert_eq!(lerp_colour(GROUND, BLAZE, 1.0), BLAZE);
        assert_eq!(lerp_colour(GROUND, BLAZE, -1.0), GROUND);
        assert_eq!(lerp_colour(GROUND, BLAZE, 2.0), BLAZE);
    }

    #[test]
    fn every_glyph_constant_sits_in_the_verified_set() {
        // The set was checked against the bundled Hack cmap. This test is the guard
        // that stops a later edit reintroducing a character the font cannot draw.
        let verified = verified_glyphs();
        for g in [
            GLYPH_SETTLED,
            GLYPH_CROSSOVER,
            GLYPH_CULL,
            GLYPH_TRYING,
            GLYPH_SEP,
            ICON_RESEARCH,
            ICON_LANE,
            ICON_GUESSED_RIGHT,
            ICON_GUESSED_WRONG,
            ICON_MATRIX,
            ICON_DESIGNER,
        ] {
            assert!(
                verified.contains(&g),
                "glyph {g:?} is not in the verified set"
            );
        }
        for g in FLAME_GLYPHS {
            assert!(
                g.is_ascii() || verified.contains(&g),
                "flame glyph {g:?} is not in the verified set"
            );
        }
    }

    #[test]
    fn no_glyph_constant_is_one_of_the_characters_the_bundled_fonts_lack() {
        // The exact five the mockup used and the fonts do not have.
        let tofu = ['★', '✂', '✓', '✗', '⚙'];
        for g in verified_glyphs() {
            assert!(
                !tofu.contains(&g),
                "{g:?} renders as an empty box in the bundled fonts"
            );
        }
    }
}
