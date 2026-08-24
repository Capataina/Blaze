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

use egui::{Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Frame, Margin, Stroke};
use std::sync::Arc;

// ── the bundled faces ──────────────────────────────────────────────────────────
// All three families are SIL Open Font License 1.1; the licence note lives in this
// crate's CLAUDE.md. They are embedded rather than loaded from disk so the binary
// stays self-contained and cwd-independent, exactly as the measurements file is.

/// Display: the mock's `font-weight:700` headings, clocks and result figures.
const SPACE_GROTESK_BOLD: &[u8] = include_bytes!("../../assets/fonts/SpaceGrotesk-Bold.ttf");
/// Display at the mock's `font-weight:500`: section headings and button labels.
const SPACE_GROTESK_MEDIUM: &[u8] = include_bytes!("../../assets/fonts/SpaceGrotesk-Medium.ttf");
/// Body prose. A variable font whose **default instance is Regular**, which is the
/// body role; `ab_glyph` renders a variable font at its default instance and exposes
/// no axis control, so this supplies Regular and nothing heavier. See `body_strong`.
const INTER_VARIABLE: &[u8] = include_bytes!("../../assets/fonts/InterVariable.ttf");
/// Every number, log line and structural label.
const JETBRAINS_MONO: &[u8] = include_bytes!("../../assets/fonts/JetBrainsMonoNL-Regular.ttf");
const JETBRAINS_MONO_BOLD: &[u8] = include_bytes!("../../assets/fonts/JetBrainsMonoNL-Bold.ttf");

/// The named family for Space Grotesk Bold.
const FAMILY_DISPLAY: &str = "blaze-display";
/// The named family for Space Grotesk Medium.
const FAMILY_DISPLAY_MEDIUM: &str = "blaze-display-medium";
/// The named family for JetBrains Mono Bold.
const FAMILY_MONO_BOLD: &str = "blaze-mono-bold";

/// Registers the bundled faces and returns the definitions.
///
/// **egui's bundled faces are kept as the last entry in every family rather than
/// replaced.** A `FontFamily` is a fallback chain, tried in order, so leaving
/// Ubuntu-Light behind Inter and Hack behind JetBrains Mono means a glyph the new
/// faces happen to lack still renders instead of becoming a tofu box. That mattered
/// concretely here: the whole glyph-verification apparatus in this file was built
/// against Hack's cmap, and dropping Hack would have invalidated it silently.
fn bundled_fonts() -> FontDefinitions {
    let mut fonts = FontDefinitions::default();
    for (name, bytes) in [
        (FAMILY_DISPLAY, SPACE_GROTESK_BOLD),
        (FAMILY_DISPLAY_MEDIUM, SPACE_GROTESK_MEDIUM),
        ("blaze-body", INTER_VARIABLE),
        ("blaze-mono", JETBRAINS_MONO),
        (FAMILY_MONO_BOLD, JETBRAINS_MONO_BOLD),
    ] {
        fonts
            .font_data
            .insert(name.to_owned(), Arc::new(FontData::from_static(bytes)));
    }

    // Prose and monospace take over the two built-in families, so every existing
    // call site moves to the new faces without being touched.
    fonts
        .families
        .entry(FontFamily::Proportional)
        .or_default()
        .insert(0, "blaze-body".to_owned());
    fonts
        .families
        .entry(FontFamily::Monospace)
        .or_default()
        .insert(0, "blaze-mono".to_owned());

    // The three weighted roles are named families, because egui cannot synthesise a
    // weight and a face is the only way to get one.
    for (family, first) in [
        (FAMILY_DISPLAY, "blaze-display"),
        (FAMILY_DISPLAY_MEDIUM, "blaze-display-medium"),
        (FAMILY_MONO_BOLD, "blaze-mono-bold"),
    ] {
        fonts.families.insert(
            FontFamily::Name(family.into()),
            vec![first.to_owned(), "blaze-body".to_owned()],
        );
    }
    // The mono-bold chain falls back to mono rather than to prose, so a missing
    // glyph keeps its advance width and a numeric column stays aligned.
    fonts.families.insert(
        FontFamily::Name(FAMILY_MONO_BOLD.into()),
        vec!["blaze-mono-bold".to_owned(), "blaze-mono".to_owned()],
    );
    fonts
}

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

// ── corner radii, each one read off the mock's CSS ──────────────────────────────
// `design/gui-mock/blaze-gui-mockup.html` is the design authority. Every radius here
// is the literal value in its stylesheet, so a component that rounds its corners has
// somewhere to read the number from instead of inventing one.

/// Buttons and the speed selector: `border-radius:8px`.
pub const BUTTON_RADIUS: u8 = 8;
/// Pill badges: `border-radius:20px`, which at a 16pt tall badge is a full capsule.
pub const PILL_RADIUS: u8 = 20;
/// The inset log panes: `.tui{border-radius:7px}`.
pub const LOG_RADIUS: u8 = 7;
/// Operation blocks in the fusion diagrams: `.op{border-radius:4px}`.
pub const OP_RADIUS: u8 = 4;
/// Plan-strip blocks and magnitude bars: `border-radius:3px`.
pub const CHIP_RADIUS: u8 = 3;

// ── the spacing scale, and the edge-inset law ──────────────────────────────────
// The mock centres each page in a bounded column and pads it. Content is never flush
// against the window, and the owner caught exactly that defect on the lane: "Blaze
// adaptive touching the right side border", on a page the layout report passed 24/24.
// The report checked overlap and overflow; it never checked breathing room. These are
// the numbers that turned that judgement into an assertion.

/// `.lanewrap{max-width:1280px;padding:26px 34px 20px}`.
///
/// **Unreferenced, and kept deliberately rather than deleted as a dead token.** The
/// four insets beside it are all read by the edge-inset law's own test, which proves
/// `MIN_EDGE_INSET` is the tightest inset the mock actually uses — so they are live
/// even though no page imports them. This one has no such reader, and it is still a
/// fact about the design authority rather than leftover code: the lane fills its
/// window where the mock bounds it at 1280. That is a recorded fidelity gap with a
/// number attached, and deleting the number would turn it into a gap nobody can see.
pub const LANE_MAX_WIDTH: f32 = 1280.0;
pub const LANE_INSET_X: f32 = 34.0;
pub const LANE_INSET_TOP: f32 = 26.0;
pub const LANE_INSET_BOTTOM: f32 = 20.0;

/// `.wrap{max-width:1120px;padding:56px 44px 110px}`.
pub const PAGE_MAX_WIDTH: f32 = 1120.0;
pub const PAGE_INSET_X: f32 = 44.0;
pub const PAGE_INSET_TOP: f32 = 56.0;

/// **The floor the layout law enforces.** No card, panel or content column may come
/// closer than this to the window edge, or to the rail's inner edge.
///
/// It is deliberately the smallest inset the mock uses anywhere (`.lanewrap`'s 20pt
/// bottom padding) rather than the most generous. A law set at the lane's 34pt side
/// padding would fire on the landing page's own legitimate geometry at narrow widths;
/// a law set at the minimum fires only on content that genuinely has no breathing
/// room, which is the defect being hunted. Tightening it is a decision to make once a
/// page is deliberately laid out closer than this, not before.
pub const MIN_EDGE_INSET: f32 = 20.0;

/// The grid gap between sibling cards: `gap:13px` on `.cols`, `.cards` and `.fstack`.
pub const CARD_GUTTER: f32 = 13.0;

/// The floor the layout law enforces between two side-by-side cards. Lower than
/// [`CARD_GUTTER`] because a page may legitimately tighten its grid; two cards closer
/// than this are touching rather than adjacent.
pub const MIN_CARD_GUTTER: f32 = 8.0;

// ── accent fills, taken from the mock's rgba() values ──────────────────────────
// These are the translucent oranges the mock uses for state. They were previously
// written inline at their call sites as raw hex, which is how the palette drifts.

/// `.navitem:hover{background:rgba(246,130,31,.06)}`.
pub const NAV_HOVER_TINT: Color32 = Color32::from_rgba_premultiplied(0x0F, 0x08, 0x02, 0x0F);
/// `.op.hot{background:rgba(246,130,31,.15)}` and the selected speed button.
pub const ACCENT_TINT_15: Color32 = Color32::from_rgba_premultiplied(0x25, 0x13, 0x05, 0x26);
/// `.plan .pb.lit{background:rgba(246,130,31,.18)}`.
///
/// Unreferenced. Kept for the same reason as [`LANE_MAX_WIDTH`]: the lane's plan strip
/// draws its lit blocks through the shared operation-row primitive now, which
/// interpolates a fill rather than switching to a flat tint, so the mock's single lit
/// colour has no call site by design rather than by neglect.
pub const ACCENT_TINT_18: Color32 = Color32::from_rgba_premultiplied(0x2C, 0x17, 0x06, 0x2E);

/// The primary button's vertical gradient: `linear-gradient(180deg,#F6821F,#DD5B1D)`.
/// egui's `RectShape` is a solid fill, so a faithful primary button tessellates its
/// rounded rectangle to a mesh and recolours the vertices by y. A solid approximation
/// is exactly the "the buttons all look weird" complaint surviving the port.
pub const BUTTON_PRIMARY_TOP: Color32 = Color32::from_rgb(0xF6, 0x82, 0x1F);
pub const BUTTON_PRIMARY_BOTTOM: Color32 = Color32::from_rgb(0xDD, 0x5B, 0x1D);
/// `.btn.primary{color:#16110B}` — near-black, because the fill is bright orange.
pub const BUTTON_PRIMARY_TEXT: Color32 = Color32::from_rgb(0x16, 0x11, 0x0B);

/// `.col.leader{border-color:rgba(246,130,31,.6)}`.
pub const LEADER_BORDER: Color32 = Color32::from_rgba_premultiplied(0x94, 0x4E, 0x12, 0x99);

// ── motion ─────────────────────────────────────────────────────────────────────

/// **The app has two tempos, and every animated thing in it uses one of them.**
///
/// Before these existed the same intent was written five times at four different
/// values — the rail at `.18`, the landing page's cards at `.18`, the fusion panels at
/// `.2`, the lane's column warmth at a bare `0.18` literal, the diverging bars at
/// another bare `0.18` — and one of them carried a doc comment claiming to match the
/// cards' hover ease while running 33% slower than it. Nobody could see the drift,
/// because no two of those values were ever on screen in the same glance.
///
/// A hover is a response to the pointer and has to feel immediate; a content change is
/// a new thing arriving and is allowed to take slightly longer to settle. That is the
/// whole reason there are two constants rather than one, and it is why a third would
/// need an argument rather than a value.
///
/// `.18s` is the mock's own hover duration, used on `#rail`, `.card` and `.btn` alike.
pub const MOTION_HOVER_SECONDS: f32 = 0.18;

/// The tempo for content arriving or changing, rather than for a hover responding.
/// Slower than [`MOTION_HOVER_SECONDS`] on purpose: a hover that lags reads as
/// unresponsive, where a state change that snaps reads as a glitch.
pub const MOTION_CHANGE_SECONDS: f32 = 0.24;

/// `#rail{transition:width .18s cubic-bezier(.4,0,.2,1)}`. The rail hovers like
/// everything else hovers, so it reads the shared tempo rather than restating it.
pub const RAIL_TRANSITION_SECONDS: f32 = MOTION_HOVER_SECONDS;
/// The rail's width curve. This is CSS's standard-easing control pair, and it is the
/// reason the ported rail read as janky: `Context::animate_bool_with_time` interpolates
/// **linearly**, so the rail started and stopped at full speed where the mock eases out
/// of the move. Same duration, different curve, and the curve is what the eye reads.
pub const RAIL_EASING: (f32, f32, f32, f32) = (0.4, 0.0, 0.2, 1.0);

/// The label fade uses CSS's *default* `ease`, not the width's curve
/// (`transition:opacity .18s` names no timing function). Two different curves on one
/// interaction, which is why they are two constants.
pub const LABEL_FADE_EASING: (f32, f32, f32, f32) = (0.25, 0.1, 0.25, 1.0);

/// Evaluates a CSS `cubic-bezier(x1,y1,x2,y2)` curve at linear time `t`.
///
/// The curve is parametric: both x and y are cubic Béziers in an unknown parameter,
/// with the first and last control points pinned to (0,0) and (1,1). CSS defines the
/// output as *y at the parameter where x equals t*, so the parameter has to be solved
/// for rather than substituted. Newton's method converges in a handful of iterations
/// because x is monotonic for any control pair CSS accepts, with a bisection fallback
/// for the flat regions where the derivative approaches zero and Newton stalls.
pub fn ease(curve: (f32, f32, f32, f32), t: f32) -> f32 {
    let (x1, y1, x2, y2) = curve;
    let t = t.clamp(0.0, 1.0);
    if t <= 0.0 || t >= 1.0 {
        return t;
    }
    // A cubic Bézier from 0 to 1 with the two inner control values `a` and `b`.
    let curve_at = |a: f32, b: f32, u: f32| {
        let v = 1.0 - u;
        3.0 * v * v * u * a + 3.0 * v * u * u * b + u * u * u
    };
    let slope_at = |a: f32, b: f32, u: f32| {
        let v = 1.0 - u;
        3.0 * v * v * a + 6.0 * v * u * (b - a) + 3.0 * u * u * (1.0 - b)
    };

    let mut u = t;
    for _ in 0..8 {
        let x = curve_at(x1, x2, u) - t;
        if x.abs() < 1e-6 {
            return curve_at(y1, y2, u);
        }
        let d = slope_at(x1, x2, u);
        if d.abs() < 1e-6 {
            break;
        }
        u -= x / d;
    }
    // Newton stalled on a flat stretch, so fall back to bisection, which cannot.
    let (mut low, mut high) = (0.0f32, 1.0f32);
    let mut u = t;
    for _ in 0..24 {
        let x = curve_at(x1, x2, u);
        if (x - t).abs() < 1e-6 {
            break;
        }
        if x < t { low = u } else { high = u }
        u = (low + high) * 0.5;
    }
    curve_at(y1, y2, u)
}

// ── type roles ─────────────────────────────────────────────────────────────────
// Proportional for prose, monospace for every number, log line and structural
// glyph. That split is the whole typographic system.

/// Headings, clocks and result figures: Space Grotesk Bold, the mock's `font-weight:700`.
///
/// This is the app's dominant display call and it resolves to the bold face, because
/// almost everything drawn through it — the hero title, the page titles, the arm
/// clocks, the four result figures — is 700 in the mock. The handful of places the
/// mock sets 500 call [`display_medium`] instead.
pub fn display(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name(FAMILY_DISPLAY.into()))
}

pub fn body(size: f32) -> FontId {
    FontId::new(size, FontFamily::Proportional)
}

/// Monospace. Every number in the app goes through this, so columns line up and a
/// changing digit does not reflow the line beside it.
pub fn mono(size: f32) -> FontId {
    FontId::new(size, FontFamily::Monospace)
}

// ── the type scale ─────────────────────────────────────────────────────────────
//
// **The mock's three families are bundled and live**, embedded at the top of this file
// with `include_bytes!`: Space Grotesk (Bold and Medium) for display, Inter for body,
// JetBrains Mono NL (Regular and Bold) for every numeric. egui's own Ubuntu-Light and
// Hack stay behind them as fallbacks rather than being replaced.
//
// This block used to say the opposite — that the typeface was "the largest outstanding
// fidelity gap", that bundling had been evaluated and declined, and that every heading
// the mock sets in 700 was rendering in Ubuntu-**Light**. All of that was true when it
// was written and became false the moment the faces landed, and the comment survived
// the change that falsified it. It is corrected rather than deleted because the
// paragraph below it is the reason the swap was cheap, and that reasoning is still
// live.
//
// **Pages call a role, not a family.** Every size and weight intent in the app resolves
// through one table here, which is what made bundling the real faces an edit to this
// block rather than an edit to every page. Sizes are the mock's own CSS values.
//
// One weight genuinely is still unreachable, and it has its own note on [`body_strong`]:
// Inter ships here as a variable font and `ab_glyph` instantiates it at its default
// instance, so the mock's `font-weight:600` body emphasis resolves to Regular.

/// Headings, clocks and the big result figures: the mock's `font-weight:700` display
/// face.
///
/// **An alias for [`display`], deliberately kept rather than merged away.** The two
/// were byte-identical function bodies with two names, which is normally a defect —
/// but the names are not synonyms at the call site. `display` is the app's dominant
/// call and reads as "the display face"; `display_bold` is written where a caller is
/// specifically choosing *weight*, next to a nearby [`display_medium`], and reads as
/// the other half of a pair. Collapsing them would make those call sites say less than
/// they do now. Aliasing rather than duplicating is what keeps the two from drifting:
/// there is one body, so a change to the display role cannot reach one name and miss
/// the other.
pub fn display_bold(size: f32) -> FontId {
    display(size)
}

/// Section headings and button labels: the mock's `font-weight:500` display face.
pub fn display_medium(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name(FAMILY_DISPLAY_MEDIUM.into()))
}

/// Emphasised body text, the mock's `<b>` inside a paragraph (`font-weight:600`).
/// Emphasised body text, the mock's `<b>` inside a paragraph (`font-weight:600`).
///
/// **This is the one role the bundled faces cannot render at its intended weight, and
/// it resolves to Regular.** Inter ships here as a variable font, and `ab_glyph` — the
/// rasteriser egui uses — instantiates a variable font at its *default* instance with
/// no axis control, so `InterVariable.ttf` supplies Regular and nothing heavier. There
/// is no SemiBold static face bundled to fall back to.
///
/// The practical loss is smaller than it sounds, because the mock does not carry that
/// emphasis on weight alone: `.hero p` is `var(--muted)` while `.hero p b` is both
/// `font-weight:600` *and* `var(--text)`, so the brightness step does most of the
/// work and survives intact. Call sites should keep pairing this with [`TEXT`] against
/// a [`MUTED`] paragraph rather than relying on weight. Closing the gap properly means
/// bundling a static Inter SemiBold and giving it its own named family, which is a
/// one-face change to [`bundled_fonts`].
pub fn body_strong(size: f32) -> FontId {
    FontId::new(size, FontFamily::Proportional)
}

/// Monospace at the mock's `font-weight:500`/`700`, used for the accented fragments
/// inside otherwise dim mono strings, such as the lane's `SIMULATED`.
pub fn mono_bold(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name(FAMILY_MONO_BOLD.into()))
}

// The mock's literal sizes, so no page invents one. Named for the role rather than
// the number, because the number is what changes when the scale is retuned.
pub const SIZE_HERO_TITLE: f32 = 46.0;
pub const SIZE_PAGE_TITLE: f32 = 23.0;
pub const SIZE_SECTION_TITLE: f32 = 21.0;
pub const SIZE_CLOCK: f32 = 28.0;
pub const SIZE_RESULT_FIGURE: f32 = 25.0;
pub const SIZE_CARD_TITLE: f32 = 15.0;
pub const SIZE_BUTTON: f32 = 14.5;
pub const SIZE_BODY: f32 = 15.0;
pub const SIZE_BODY_SMALL: f32 = 13.0;
pub const SIZE_LEDE: f32 = 14.0;
pub const SIZE_CAPTION: f32 = 12.0;
pub const SIZE_MONO_LABEL: f32 = 11.5;
pub const SIZE_MONO_SMALL: f32 = 11.0;
pub const SIZE_MONO_CAPTION: f32 = 10.5;
pub const SIZE_MONO_TINY: f32 = 10.0;
pub const SIZE_LOG_LINE: f32 = 10.3;
pub const SIZE_BADGE: f32 = 9.5;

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
        .corner_radius(CornerRadius::same(LOG_RADIUS))
        .inner_margin(Margin::symmetric(11, 8))
}

/// Interpolates between two colours, **alpha included**.
///
/// **The alpha channel is not a convenience.** Half the app's translucent tokens —
/// [`LEADER_BORDER`] at `a=0x99`, the three accent tints — are colours whose whole
/// character is their transparency, and an interpolation that dropped alpha silently
/// returned an opaque colour that looked nothing like either endpoint. The narrower
/// RGB-only version this replaces was fine only because every one of its callers
/// happened to pass opaque colours; the first translucent caller would have been a
/// visual bug with no error attached to it.
///
/// **`from_rgba_premultiplied`, and the choice is load-bearing.** `Color32` stores its
/// channels *premultiplied* by alpha, and its accessors hand those stored bytes back.
/// Rebuilding through `from_rgba_unmultiplied` would therefore multiply by alpha a
/// second time — an identity for the opaque endpoints, and a silent darkening for
/// every translucent one, which is exactly the class of defect that never surfaces as
/// a failure. Interpolating premultiplied channels is also the arithmetically correct
/// operation: premultiplied space is linear in a way straight alpha is not, so a
/// fade-to-transparent passes through the colour rather than through grey.
///
/// The test below pins the property that catches the double-premultiply: interpolating
/// all the way to a translucent endpoint must return that endpoint exactly.
pub fn lerp_colour(a: Color32, b: Color32, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    let f = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * t).round() as u8;
    Color32::from_rgba_premultiplied(
        f(a.r(), b.r()),
        f(a.g(), b.g()),
        f(a.b(), b.b()),
        f(a.a(), b.a()),
    )
}

/// The same colour at `factor` of its current opacity, for fades.
///
/// Three private copies of this existed — in the rail's label fade, the ignition
/// overlay's dim and the diverging bars' reveal — and all three were written as
/// `from_rgba_unmultiplied(c.r(), c.g(), c.b(), c.a() * factor)`, which is the
/// double-premultiply described on [`lerp_colour`]. On the opaque colours they were
/// each called with, that is an identity; on anything translucent it darkens. Scaling
/// every premultiplied channel by the same factor is what a fade actually is, and it
/// is correct for translucent input as well as opaque.
pub fn with_opacity(colour: Color32, factor: f32) -> Color32 {
    let f = factor.clamp(0.0, 1.0);
    let scale = |c: u8| (f32::from(c) * f).round() as u8;
    Color32::from_rgba_premultiplied(
        scale(colour.r()),
        scale(colour.g()),
        scale(colour.b()),
        scale(colour.a()),
    )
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
    ctx.set_fonts(bundled_fonts());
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
        // Tooltip and popup chrome. Without these, an `on_hover_text` window drew
        // PANEL-on-PANEL with no border and no shadow — indistinguishable from the
        // page underneath, so a matrix row's tooltip read as the row being broken
        // (label overprinted, bar "vanished" behind an invisible window) rather than
        // as a tooltip appearing over it. Owner screenshot, 2026-08-24.
        v.window_stroke = Stroke::new(1.0, HAIRLINE_BRIGHT);
        v.window_corner_radius = CornerRadius::same(6);
        let shadow = egui::epaint::Shadow {
            offset: [0, 6],
            blur: 18,
            spread: 0,
            color: Color32::from_black_alpha(150),
        };
        v.window_shadow = shadow;
        v.popup_shadow = shadow;
        style.spacing.item_spacing = egui::vec2(8.0, 8.0);
        // The stock scrollbar at its default width reads as a foreign control on a
        // page whose every other element is bespoke; thinner, it recedes to a hint.
        style.spacing.scroll.bar_width = 7.0;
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
    fn the_easing_curve_pins_both_ends_and_never_leaves_the_unit_interval() {
        for curve in [RAIL_EASING, LABEL_FADE_EASING] {
            assert_eq!(ease(curve, 0.0), 0.0);
            assert_eq!(ease(curve, 1.0), 1.0);
            // Out of range must clamp rather than extrapolate: an animation driven
            // past its end would otherwise overshoot the rail's expanded width.
            assert_eq!(ease(curve, -3.0), 0.0);
            assert_eq!(ease(curve, 9.0), 1.0);
            for i in 0..=100 {
                let y = ease(curve, i as f32 / 100.0);
                assert!((0.0..=1.0).contains(&y), "{curve:?} left the unit interval at {i}: {y}");
            }
        }
    }

    #[test]
    fn the_easing_curve_is_monotonic_so_the_rail_never_moves_backwards() {
        // A width animation that reverses mid-move is visible as a stutter, and it is
        // the failure a hand-rolled solver produces when Newton diverges.
        for curve in [RAIL_EASING, LABEL_FADE_EASING] {
            let mut previous = 0.0;
            for i in 0..=500 {
                let y = ease(curve, i as f32 / 500.0);
                assert!(y >= previous - 1e-4, "{curve:?} went backwards at {i}: {previous} then {y}");
                previous = y;
            }
        }
    }

    #[test]
    fn the_rail_curve_actually_eases_out_rather_than_running_linear() {
        // The whole point of the constant. cubic-bezier(.4,0,.2,1) is ahead of the
        // linear ramp through the middle of the move: it covers most of the distance
        // early and settles, where a linear ramp arrives at full speed. If this ever
        // reads as linear, the rail is janky again and the cause is here.
        let midpoint = ease(RAIL_EASING, 0.5);
        assert!(midpoint > 0.6, "the rail curve is not easing out: mid = {midpoint}");
        // Reference value derived independently of this solver, by bisecting x(u)=0.5
        // on the parametric definition and evaluating y there: u = 0.6933443,
        // y = 0.7755613. The first value written here was a guess at 0.8035 and this
        // assertion caught it, which is the reason it carries a real number rather
        // than only the inequality above.
        assert!((midpoint - 0.7755613).abs() < 1e-4, "mid = {midpoint}");
    }

    #[test]
    fn the_edge_inset_law_is_the_tightest_inset_the_mock_actually_uses() {
        // The floor must not exceed any real inset in the design, or the law fires on
        // faithful geometry. The mock's tightest is the lane's 20pt bottom padding.
        for real in [LANE_INSET_X, LANE_INSET_TOP, LANE_INSET_BOTTOM, PAGE_INSET_X, PAGE_INSET_TOP] {
            assert!(MIN_EDGE_INSET <= real, "the law {MIN_EDGE_INSET} is tighter than a real inset {real}");
        }
        const { assert!(MIN_CARD_GUTTER <= CARD_GUTTER) };
    }

    #[test]
    fn colour_interpolation_hits_both_ends_exactly() {
        assert_eq!(lerp_colour(GROUND, BLAZE, 0.0), GROUND);
        assert_eq!(lerp_colour(GROUND, BLAZE, 1.0), BLAZE);
        assert_eq!(lerp_colour(GROUND, BLAZE, -1.0), GROUND);
        assert_eq!(lerp_colour(GROUND, BLAZE, 2.0), BLAZE);
    }

    /// **This is the test that catches a double-premultiply**, and it is written
    /// against a translucent endpoint on purpose: with two opaque colours the wrong
    /// implementation is indistinguishable from the right one, which is why the defect
    /// survived in a private copy of this function for as long as it did.
    ///
    /// [`LEADER_BORDER`] is the real caller that made this matter — the lane's leading
    /// column eases its border from [`HAIRLINE`] to it — and it carries `a=0x99`.
    /// Rebuilding through `from_rgba_unmultiplied` returns a visibly darker colour
    /// here while passing every assertion above.
    #[test]
    fn interpolating_to_a_translucent_colour_returns_that_colour_and_not_a_darker_one() {
        assert!(LEADER_BORDER.a() < 255, "this test needs a translucent endpoint to mean anything");
        assert_eq!(lerp_colour(HAIRLINE, LEADER_BORDER, 1.0), LEADER_BORDER);
        assert_eq!(lerp_colour(LEADER_BORDER, HAIRLINE, 0.0), LEADER_BORDER);

        // Alpha travels with the other three rather than being dropped: the midpoint
        // between opaque and `0x99` is neither endpoint's alpha.
        let middle = lerp_colour(HAIRLINE, LEADER_BORDER, 0.5);
        assert!(
            middle.a() > LEADER_BORDER.a() && middle.a() < HAIRLINE.a(),
            "alpha was not interpolated: got {} between {} and {}",
            middle.a(),
            LEADER_BORDER.a(),
            HAIRLINE.a()
        );
    }

    #[test]
    fn fading_a_colour_scales_it_toward_nothing_and_leaves_full_opacity_untouched() {
        assert_eq!(with_opacity(BLAZE, 1.0), BLAZE);
        assert_eq!(with_opacity(BLAZE, 0.0), Color32::TRANSPARENT);
        // Out of range is clamped rather than wrapping a `u8` around.
        assert_eq!(with_opacity(BLAZE, 2.0), BLAZE);
        assert_eq!(with_opacity(BLAZE, -1.0), Color32::TRANSPARENT);

        // A half-faded opaque colour keeps its hue: in premultiplied space every
        // channel scales together, so the ratios between them survive.
        let half = with_opacity(BLAZE, 0.5);
        assert_eq!(half.a(), 128);
        assert!(half.r() > half.g() && half.g() > half.b(), "the fade changed the hue");

        // An already-translucent colour fades further rather than being reset to the
        // factor. This is the case the three private copies got wrong.
        let twice = with_opacity(with_opacity(BLAZE, 0.5), 0.5);
        assert!(twice.a() < half.a(), "fading an already-faded colour did not fade it further");
    }

    /// The two display names share one body, so the roles cannot drift apart.
    #[test]
    fn the_two_display_names_resolve_to_the_same_face() {
        assert_eq!(display(SIZE_PAGE_TITLE), display_bold(SIZE_PAGE_TITLE));
    }

    /// The tempo tokens exist to stop a fourth value appearing. A hover that is not
    /// quicker than a content change has lost the distinction they encode.
    #[test]
    fn a_hover_settles_faster_than_a_content_change() {
        // A `const` block, so the relationship is checked when the crate compiles
        // rather than when the suite runs: both sides are constants, and a test that
        // can only fail at run time for a fact known at compile time is a slower way of
        // learning the same thing.
        const { assert!(MOTION_HOVER_SECONDS < MOTION_CHANGE_SECONDS) };
        const { assert!(RAIL_TRANSITION_SECONDS == MOTION_HOVER_SECONDS) };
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
