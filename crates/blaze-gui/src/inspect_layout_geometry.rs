//! Runs the real interface with no window and reports where everything landed.
//!
//! **Why this exists.** Every layout defect this crate has had was a geometry
//! mistake: two strings drawn over each other, a row of cards wider than the column
//! that was supposed to contain them, a wrapping label given no width to wrap inside.
//! None of those needs an eye to detect. They are arithmetic on rectangles, and a
//! screenshot is a slow, unreliable and privacy-invading way to do arithmetic.
//!
//! `egui::Context::run_ui` produces a full frame of shapes on the CPU, with the real
//! fonts, the real layout code and the real widget tree, and no GPU anywhere. This
//! module drives it, collects every drawn string and rectangle with its position, and
//! answers the questions a person would otherwise squint at:
//!
//! ```text
//! do any two strings overlap?          text rect intersection
//! is anything off the edge?            bounds against the viewport
//! did a column overflow its parent?    child extent against parent extent
//! is a label wrapping too narrow?      rect height against its font height
//! is there a huge dead gap?            vertical distance between neighbours
//! ```

use crate::design_tokens;
use crate::run_app_shell::BlazeApp;
use egui::{Color32, Context, Pos2, RawInput, Rect, Vec2};

/// One string as it was actually drawn.
#[derive(Debug, Clone)]
pub struct PlacedText {
    pub text: String,
    pub rect: Rect,
    /// Height of one line in this string's font, used to tell a wrapped label from a
    /// single-line one.
    #[allow(dead_code, reason = "read by the report and by future layout checks")]
    pub row_height: f32,
    pub rows: usize,
}

/// One rectangle as it was actually drawn, with the paint it was drawn with. The fill
/// and stroke are what let the breathing-room checks below tell a card apart from a
/// plan-strip block, a chip, or the full-window atmosphere: geometry alone cannot, and
/// guessing from size alone is exactly how the stride-veto instrument bug from the
/// bench's own history happened.
#[derive(Debug, Clone, Copy)]
pub struct PlacedRect {
    pub rect: Rect,
    pub fill: Color32,
    /// Not read by any check yet; classification here goes by fill alone, which
    /// already separates every card in this app from every plan-strip and
    /// fusion-diagram block. Carried anyway because a future card style keyed on
    /// stroke rather than fill is a one-line change away rather than a second pass
    /// over `collect()`.
    #[allow(dead_code, reason = "read by future layout checks, kept beside fill for the same reason row_height is kept beside rows")]
    pub stroke_color: Color32,
    #[allow(dead_code, reason = "read by future layout checks, kept beside fill for the same reason row_height is kept beside rows")]
    pub stroke_width: f32,
}

/// Everything drawn in one frame.
pub struct LayoutSnapshot {
    pub page: String,
    pub viewport: Rect,
    pub texts: Vec<PlacedText>,
    pub rects: Vec<PlacedRect>,
    /// How long egui was asked to wait before the next frame. `ZERO` means a
    /// continuous animation was requested; a very large value means the app went
    /// fully idle and will not advance again on its own.
    #[allow(dead_code, reason = "read by the reduced-motion layout test")]
    pub repaint_delay: std::time::Duration,
    /// Whether the page scrolls vertically.
    ///
    /// This changes what counts as a defect. On a scrolling page, content below the
    /// fold is the page working; on the cockpit, which is a fixed single screen, it is
    /// content the viewer can never reach. Horizontal overflow is a defect on both,
    /// because nothing here scrolls sideways.
    pub scrolls: bool,
}

/// Draws `page` at the given size and collects the result.
///
/// Several frames are run because egui is immediate mode with one-frame-late sizing:
/// a panel's width, a wrapped label's height and any animated value all settle after
/// the first pass. Measuring frame one measures a transient.
pub fn snapshot(page: &str, size: Vec2, frames: usize, rail_hovered: bool) -> LayoutSnapshot {
    let ctx = Context::default();
    design_tokens::install(&ctx);
    let mut app = BlazeApp::new(&ctx, true);
    assert!(app.show_page(page), "unknown page {page:?}");
    app.set_rail_hovered(rail_hovered);

    let viewport = Rect::from_min_size(Pos2::ZERO, size);
    let mut output: Option<egui::FullOutput> = None;
    for _ in 0..frames.max(1) {
        let input = RawInput {
            screen_rect: Some(viewport),
            ..Default::default()
        };
        app.set_rail_hovered(rail_hovered);
        if let Some(mut previous) = output.take() {
            // epaint panics on drop if a font atlas update was never consumed. There is
            // no renderer here to consume it, so it is discarded explicitly.
            previous.textures_delta.clear();
        }
        output = Some(ctx.run_ui(input, |ui| app.draw(ui)));
    }

    let mut texts = Vec::new();
    let mut rects = Vec::new();
    let mut output = output.expect("at least one frame ran");
    output.textures_delta.clear();
    let repaint_delay = output
        .viewport_output
        .values()
        .map(|v| v.repaint_delay)
        .min()
        .unwrap_or(std::time::Duration::MAX);
    for clipped in output.shapes {
        collect(&clipped.shape, &mut texts, &mut rects);
    }
    let scrolls = !matches!(page, "lane" | "headline");
    LayoutSnapshot { page: page.to_string(), viewport, texts, rects, scrolls, repaint_delay }
}

fn collect(shape: &egui::Shape, texts: &mut Vec<PlacedText>, rects: &mut Vec<PlacedRect>) {
    match shape {
        egui::Shape::Vec(children) => {
            for child in children {
                collect(child, texts, rects);
            }
        }
        egui::Shape::Text(text) => {
            let galley = &text.galley;
            let content = galley.text().trim().to_string();
            if content.is_empty() {
                return;
            }
            // The flame is thousands of single-glyph cells. They are decoration, they
            // are checked by their own tests, and including them here would bury every
            // real string under them.
            if content.chars().count() == 1
                && crate::design_tokens::FLAME_GLYPHS.contains(&content.chars().next().unwrap())
            {
                return;
            }
            texts.push(PlacedText {
                text: content,
                rect: Rect::from_min_size(text.pos, galley.size()),
                row_height: galley.rows.first().map(|r| r.height()).unwrap_or(0.0),
                rows: galley.rows.len(),
            });
        }
        egui::Shape::Rect(r) => {
            // Only rectangles that actually paint something. egui emits invisible
            // bookkeeping rectangles for panels and frames, and flagging those as
            // overflow would bury the visible card that genuinely escaped its column.
            let paints = r.fill.a() > 0 || (r.stroke.width > 0.0 && r.stroke.color.a() > 0);
            if paints {
                rects.push(PlacedRect {
                    rect: r.rect,
                    fill: r.fill,
                    stroke_color: r.stroke.color,
                    stroke_width: r.stroke.width,
                });
            }
        }
        _ => {}
    }
}

impl LayoutSnapshot {
    /// Rectangles drawn outside the window. Panels and cards are the things that
    /// overflow first, and they overflow silently: a card whose right edge is past the
    /// window simply loses its border, which looks like a design choice.
    pub fn rects_out_of_bounds(&self) -> Vec<Rect> {
        let allowed = self.bounds();
        self.rects
            .iter()
            .map(|pr| pr.rect)
            .filter(|r| r.is_positive() && !allowed.contains_rect(*r))
            .collect()
    }

    /// The rectangle content must stay inside, which is the window horizontally and,
    /// on a scrolling page, unbounded below.
    fn bounds(&self) -> Rect {
        let mut allowed = self.viewport.expand(1.0);
        if self.scrolls {
            allowed.max.y = f32::INFINITY;
        }
        allowed
    }

    /// Strings drawn wholly or partly outside the window.
    pub fn out_of_bounds(&self) -> Vec<&PlacedText> {
        // A one pixel tolerance: a glyph's reported box routinely sits a hair outside
        // its layout box without anything being visibly clipped. Below the fold on a
        // scrolling page is not out of bounds, it is the page scrolling.
        let allowed = self.bounds();
        self.texts
            .iter()
            .filter(|t| !allowed.contains_rect(t.rect))
            .collect()
    }

    /// Pairs of strings that are drawn on top of each other.
    ///
    /// The threshold is a fraction of the smaller rectangle rather than any overlap at
    /// all, because adjacent glyph boxes touch constantly and a shared edge is not a
    /// collision.
    pub fn overlapping_text(&self) -> Vec<(&PlacedText, &PlacedText)> {
        let mut found = Vec::new();
        for (i, a) in self.texts.iter().enumerate() {
            for b in self.texts.iter().skip(i + 1) {
                let overlap = a.rect.intersect(b.rect);
                if !overlap.is_positive() {
                    continue;
                }
                let area = overlap.width() * overlap.height();
                let smaller = (a.rect.width() * a.rect.height())
                    .min(b.rect.width() * b.rect.height())
                    .max(1.0);
                if area / smaller > 0.30 {
                    found.push((a, b));
                }
            }
        }
        found
    }

    /// Labels that wrapped so tightly they are taller than they are wide, which is the
    /// signature of a wrapping label given no width to wrap inside.
    pub fn shredded_labels(&self) -> Vec<&PlacedText> {
        self.texts
            .iter()
            .filter(|t| {
                t.rows >= 3 && t.rect.height() > t.rect.width() && t.text.chars().count() > 12
            })
            .collect()
    }

    /// The lowest point anything was drawn at, which says whether the page fills the
    /// window or leaves a dead band at the bottom.
    pub fn content_bottom(&self) -> f32 {
        self.texts
            .iter()
            .map(|t| t.rect.bottom())
            .chain(self.rects.iter().map(|pr| pr.rect.bottom()))
            .fold(0.0f32, f32::max)
    }

    pub fn content_right(&self) -> f32 {
        self.texts
            .iter()
            .map(|t| t.rect.right())
            .chain(self.rects.iter().map(|pr| pr.rect.right()))
            .fold(0.0f32, f32::max)
    }

    /// The right edge of the nav rail's own painted background, or 0.0 if nothing
    /// matched.
    ///
    /// The rail is pinned to the left window edge by design, so the left-edge inset
    /// law must not measure against x=0 — it would pass a page whose content is
    /// crushed flush against the rail, which is exactly the class of defect the owner
    /// reported once already (see `crates/blaze-gui/CLAUDE.md`'s edge-inset entry).
    /// Identified geometrically rather than by importing the rail's private width
    /// constants from `run_app_shell`: a rectangle whose left edge sits at the window
    /// edge, whose height spans the whole viewport, and whose width is well under
    /// half the window, is the rail's own background fill on every page and at every
    /// window size this crate supports (56pt collapsed, up to 240pt expanded, against
    /// a 1080pt minimum window). A full-height card flush at x=0 would be caught by
    /// this same filter and folded into the reported edge instead of being flagged in
    /// its own right, but nothing this crate draws is both full-viewport-tall and a
    /// card — the atmosphere is full height but also full width, and every real card
    /// is far shorter than the window.
    fn rail_right_edge(&self) -> f32 {
        self.rects
            .iter()
            .filter(|pr| {
                pr.rect.left() <= 1.0
                    && (pr.rect.height() - self.viewport.height()).abs() < 2.0
                    && pr.rect.width() < self.viewport.width() * 0.5
            })
            .map(|pr| pr.rect.right())
            .fold(0.0f32, f32::max)
    }

    /// Whether a rectangle is the full-window atmosphere paint (dot grid, furnace
    /// glow) rather than content. It is edge-flush by design on every side.
    fn is_full_viewport(&self, r: Rect) -> bool {
        (r.width() - self.viewport.width()).abs() < 2.0
            && (r.height() - self.viewport.height()).abs() < 2.0
    }

    /// A card, panel or column: filled with one of the two panel colours (the only
    /// fills `design_tokens::card()`, `card_warm()` and the arm-column frame use),
    /// and large enough that it cannot be a plan-strip block or a fusion-diagram
    /// operation block. Both of those are drawn with `PANEL2` too, at 15-18pt tall;
    /// the real cards on every page this crate draws are at least 60x300 or larger,
    /// so a 40pt floor on height and a 60pt floor on width separate the two classes
    /// with room on both sides rather than by a hair.
    fn is_card_class(&self, pr: &PlacedRect) -> bool {
        let card_fill = pr.fill == design_tokens::PANEL || pr.fill == design_tokens::PANEL2;
        card_fill
            && !self.is_full_viewport(pr.rect)
            && pr.rect.height() >= CARD_CLASS_MIN_HEIGHT
            && pr.rect.width() >= CARD_CLASS_MIN_WIDTH
    }

    /// Every card-class rectangle, minus any that sits fully inside a larger
    /// card-class rectangle. A card nested inside another card — a log pane sitting
    /// inside the chart card, a chip inside a panel — legitimately touches its
    /// parent's own inner padding, and counting it as a second, independent card
    /// would make the gutter law fire on a card touching itself. Nothing in this app
    /// currently nests one card-class fill inside another, so this has no effect on
    /// the numbers below; it stays because a card-inside-a-card is exactly the shape
    /// a page redesign could introduce next, and this instrument should not need a
    /// second pass to cope with it.
    fn card_class_rects(&self) -> Vec<Rect> {
        let candidates: Vec<Rect> = self
            .rects
            .iter()
            .filter(|pr| self.is_card_class(pr))
            .map(|pr| pr.rect)
            .collect();
        candidates
            .iter()
            .enumerate()
            .filter(|(i, r)| {
                !candidates.iter().enumerate().any(|(j, other)| {
                    j != *i
                        && other.contains_rect(**r)
                        && other.width() * other.height() > r.width() * r.height()
                })
            })
            .map(|(_, r)| *r)
            .collect()
    }

    /// Card-class rectangles with no breathing room against the window edge, or
    /// against the rail's inner edge on the left.
    ///
    /// The bottom edge is only checked on a non-scrolling page: below the fold on a
    /// page that scrolls is the page working, not a card with no breathing room.
    pub fn edge_inset_violations(&self) -> Vec<String> {
        let floor = design_tokens::MIN_EDGE_INSET;
        let rail_edge = self.rail_right_edge();
        let mut problems = Vec::new();
        for r in self.card_class_rects() {
            let left_gap = r.left() - rail_edge;
            if left_gap < floor - EPSILON {
                problems.push(format!(
                    "edge inset: card at x={:.0}..{:.0} y={:.0}..{:.0} sits {:.0}pt from the \
                     content area's left edge (rail ends at x={:.0}), floor is {:.0}pt",
                    r.left(), r.right(), r.top(), r.bottom(), left_gap, rail_edge, floor
                ));
            }
            let right_gap = self.viewport.right() - r.right();
            if right_gap < floor - EPSILON {
                problems.push(format!(
                    "edge inset: card at x={:.0}..{:.0} y={:.0}..{:.0} sits {:.0}pt from the \
                     right window edge (window is {:.0}pt wide), floor is {:.0}pt",
                    r.left(), r.right(), r.top(), r.bottom(), right_gap, self.viewport.width(), floor
                ));
            }
            let top_gap = r.top() - self.viewport.top();
            if top_gap < floor - EPSILON {
                problems.push(format!(
                    "edge inset: card at x={:.0}..{:.0} y={:.0}..{:.0} sits {:.0}pt from the \
                     top window edge, floor is {:.0}pt",
                    r.left(), r.right(), r.top(), r.bottom(), top_gap, floor
                ));
            }
            if !self.scrolls {
                let bottom_gap = self.viewport.bottom() - r.bottom();
                if bottom_gap < floor - EPSILON {
                    problems.push(format!(
                        "edge inset: card at x={:.0}..{:.0} y={:.0}..{:.0} sits {:.0}pt from the \
                         bottom window edge (window is {:.0}pt tall), floor is {:.0}pt",
                        r.left(), r.right(), r.top(), r.bottom(), bottom_gap, self.viewport.height(), floor
                    ));
                }
            }
        }
        problems
    }

    /// Pairs of card-class rectangles in the same row or column with less gap between
    /// them than the design's own grid gap ever goes.
    ///
    /// "Same row" and "same column" are read from real overlap, not from proximity: a
    /// pair only counts as a row if their vertical extents overlap by more than half
    /// the shorter card's height, which is what stops two cards in different sections
    /// of a scrolling page — one ending as the next begins, with plenty of vertical
    /// gap between them but a shared x-range — from being read as a crushed column.
    pub fn card_gutter_violations(&self) -> Vec<String> {
        const SIGNIFICANT_OVERLAP: f32 = 0.5;
        let floor = design_tokens::MIN_CARD_GUTTER;
        let cards = self.card_class_rects();
        let mut problems = Vec::new();
        for i in 0..cards.len() {
            for j in (i + 1)..cards.len() {
                let (a, b) = (cards[i], cards[j]);
                if a.intersects(b) {
                    // Overlapping cards are a different, worse defect than a tight
                    // gutter, and would double-count against whatever check finds it.
                    continue;
                }
                let vertical_overlap =
                    overlap_fraction(a.top(), a.bottom(), b.top(), b.bottom());
                let horizontal_overlap =
                    overlap_fraction(a.left(), a.right(), b.left(), b.right());
                if vertical_overlap > SIGNIFICANT_OVERLAP && a.right() != b.right() {
                    let gap = if a.right() <= b.left() {
                        b.left() - a.right()
                    } else {
                        a.left() - b.right()
                    };
                    if gap < floor - EPSILON {
                        problems.push(format!(
                            "card gutter: two side-by-side cards at y={:.0}..{:.0} are {:.0}pt \
                             apart (x={:.0}..{:.0} and x={:.0}..{:.0}), floor is {:.0}pt",
                            a.top().max(b.top()), a.bottom().min(b.bottom()), gap,
                            a.left(), a.right(), b.left(), b.right(), floor
                        ));
                    }
                } else if horizontal_overlap > SIGNIFICANT_OVERLAP && a.bottom() != b.bottom() {
                    let gap = if a.bottom() <= b.top() {
                        b.top() - a.bottom()
                    } else {
                        a.top() - b.bottom()
                    };
                    if gap < floor - EPSILON {
                        problems.push(format!(
                            "card gutter: two stacked cards at x={:.0}..{:.0} are {:.0}pt apart \
                             (y={:.0}..{:.0} and y={:.0}..{:.0}), floor is {:.0}pt",
                            a.left().max(b.left()), a.right().min(b.right()), gap,
                            a.top(), a.bottom(), b.top(), b.bottom(), floor
                        ));
                    }
                }
            }
        }
        problems
    }

    /// Used by the tests that assert a page actually contains what it claims to.
    #[cfg(test)]
    pub fn find(&self, needle: &str) -> Option<&PlacedText> {
        self.texts.iter().find(|t| t.text.contains(needle))
    }

    /// A human-readable dump, printed by `--layout-report`.
    pub fn report(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "page {} at {:.0}x{:.0}\n  {} strings, {} rectangles\n  content extends to x={:.0} y={:.0}\n\n",
            self.page,
            self.viewport.width(),
            self.viewport.height(),
            self.texts.len(),
            self.rects.len(),
            self.content_right(),
            self.content_bottom(),
        ));

        let mut sorted: Vec<&PlacedText> = self.texts.iter().collect();
        sorted.sort_by(|a, b| {
            a.rect
                .top()
                .partial_cmp(&b.rect.top())
                .unwrap()
                .then(a.rect.left().partial_cmp(&b.rect.left()).unwrap())
        });
        out.push_str("  y      x      w     h   rows  text\n");
        for t in sorted {
            let mut text = t.text.replace('\n', "\\n");
            if text.chars().count() > 62 {
                text = text.chars().take(59).collect::<String>() + "...";
            }
            out.push_str(&format!(
                "  {:6.0} {:6.0} {:5.0} {:4.0} {:5}  {}\n",
                t.rect.top(),
                t.rect.left(),
                t.rect.width(),
                t.rect.height(),
                t.rows,
                text
            ));
        }

        let problems = self.problems();
        out.push('\n');
        if problems.is_empty() {
            out.push_str("  no geometry problems found\n");
        } else {
            out.push_str(&format!("  {} GEOMETRY PROBLEMS\n", problems.len()));
            for p in problems {
                out.push_str(&format!("    {p}\n"));
            }
        }
        out
    }

    /// Every geometry problem, as sentences. This is what the tests assert on.
    pub fn problems(&self) -> Vec<String> {
        let mut problems = Vec::new();
        for t in self.out_of_bounds() {
            problems.push(format!(
                "off screen: {:?} at x={:.0}..{:.0} y={:.0}..{:.0}, window is {:.0}x{:.0}",
                short(&t.text),
                t.rect.left(),
                t.rect.right(),
                t.rect.top(),
                t.rect.bottom(),
                self.viewport.width(),
                self.viewport.height()
            ));
        }
        for r in self.rects_out_of_bounds() {
            problems.push(format!(
                "rectangle off screen: x={:.0}..{:.0} y={:.0}..{:.0}, window is {:.0}x{:.0}",
                r.left(),
                r.right(),
                r.top(),
                r.bottom(),
                self.viewport.width(),
                self.viewport.height()
            ));
        }
        for (a, b) in self.overlapping_text() {
            problems.push(format!(
                "overlap: {:?} and {:?} both occupy x={:.0} y={:.0}",
                short(&a.text),
                short(&b.text),
                a.rect.left().max(b.rect.left()),
                a.rect.top().max(b.rect.top())
            ));
        }
        for t in self.shredded_labels() {
            problems.push(format!(
                "shredded: {:?} wrapped into {} rows in a {:.0}pt wide box",
                short(&t.text),
                t.rows,
                t.rect.width()
            ));
        }
        problems.extend(self.edge_inset_violations());
        problems.extend(self.card_gutter_violations());
        problems
    }
}

/// The smallest a card-class rectangle gets in this app (the lane's own arm columns,
/// at 300pt tall). Well above the 15-18pt height of a plan-strip or fusion-diagram
/// operation block, and well below anything genuinely card-shaped, so the floor has
/// slack on both sides rather than sitting on a hair.
const CARD_CLASS_MIN_HEIGHT: f32 = 40.0;
/// Paired with the height floor for the same reason; nothing this app draws with a
/// panel fill and a height above 40pt is narrower than this.
const CARD_CLASS_MIN_WIDTH: f32 = 60.0;

/// Floating point tolerance for the inset and gutter floors. A rectangle at exactly
/// the floor must pass, and egui's own layout arithmetic routinely lands a fraction
/// of a point either side of an intended value.
const EPSILON: f32 = 0.5;

/// What fraction of the shorter of two 1-D ranges the two ranges overlap by. Used to
/// decide whether two rectangles are genuinely in the same row (or column) rather
/// than merely near each other on one axis while unrelated on the other.
fn overlap_fraction(a_min: f32, a_max: f32, b_min: f32, b_max: f32) -> f32 {
    let overlap = (a_max.min(b_max) - a_min.max(b_min)).max(0.0);
    let shorter = (a_max - a_min).min(b_max - b_min).max(1.0);
    overlap / shorter
}

fn short(text: &str) -> String {
    let flat = text.replace('\n', " ");
    if flat.chars().count() > 40 {
        flat.chars().take(37).collect::<String>() + "..."
    } else {
        flat
    }
}

/// Drives the app through a synthetic pointer click and returns the page it ends on.
///
/// The window checks in the brief ("skip works, rail hovers, speed controls work")
/// otherwise rest on a person clicking. This proves the plumbing end to end: a real
/// press and release at a real widget's coordinates, through the real widget tree.
#[cfg(test)]
pub fn click_and_report_transport(at: Pos2, size: Vec2) -> (bool, f64) {
    let (_, transport) = click_and_report(("lane", at, size));
    transport
}

#[cfg(test)]
pub fn click_and_report_page(start_page: &str, at: Pos2, size: Vec2) -> String {
    click_and_report((start_page, at, size)).0
}

#[cfg(test)]
fn click_and_report(args: (&str, Pos2, Vec2)) -> (String, (bool, f64)) {
    let (start_page, at, size) = args;
    use egui::{Event, PointerButton};

    let ctx = Context::default();
    design_tokens::install(&ctx);
    let mut app = BlazeApp::new(&ctx, true);
    assert!(app.show_page(start_page));
    let viewport = Rect::from_min_size(Pos2::ZERO, size);

    let frames: [Vec<Event>; 4] = [
        vec![],
        vec![Event::PointerMoved(at)],
        vec![Event::PointerButton {
            pos: at,
            button: PointerButton::Primary,
            pressed: true,
            modifiers: Default::default(),
        }],
        vec![Event::PointerButton {
            pos: at,
            button: PointerButton::Primary,
            pressed: false,
            modifiers: Default::default(),
        }],
    ];

    for events in frames {
        let mut out = ctx.run_ui(
            RawInput {
                screen_rect: Some(viewport),
                events,
                ..Default::default()
            },
            |ui| app.draw(ui),
        );
        out.textures_delta.clear();
    }
    (app.current_page_name().to_string(), app.lane_transport())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sizes the app actually gets used at: the default, and the enforced minimum.
    const SIZES: [(f32, f32); 2] = [(1440.0, 920.0), (1080.0, 720.0)];

    /// Heights tall enough to draw a scrolling page's whole content in one frame.
    ///
    /// **A scrolling page checked at window height is two thirds unchecked**, and the
    /// instrument gave no sign of it. egui culls a widget whose rectangle falls
    /// outside the current clip rectangle, so a `Label` below the fold is laid out and
    /// never painted, and a report that only collects painted shapes cannot see it.
    /// Measured on the landing page: 54 strings at a 920pt height and 65 at 1400pt,
    /// with the missing eleven being an entire section heading, its lede, its caption
    /// and both honest cards. Anything drawn with `allocate_painter` *does* appear at
    /// either height, because painting bypasses the visibility check, which is what
    /// made the gap so easy to miss: the bar charts in that section were present and
    /// only the prose around them was absent.
    ///
    /// 1800pt covers the landing page's full content with room to spare. The count is
    /// asserted stable against an even taller frame below, so this number going stale
    /// fails loudly rather than silently under-checking again.
    const SCROLLING_PAGE_HEIGHTS: [(f32, f32); 2] = [(1440.0, 1800.0), (1080.0, 1800.0)];

    /// Every size a page should be checked at, which depends on whether it scrolls.
    fn sizes_for(page: &str) -> Vec<(f32, f32)> {
        let mut sizes = SIZES.to_vec();
        if !matches!(page, "lane" | "headline") {
            sizes.extend(SCROLLING_PAGE_HEIGHTS);
        }
        sizes
    }

    /// Every page, so a page nobody is currently looking at cannot rot quietly.
    const PAGES: [&str; 6] = [
        "research",
        "lane",
        "guessed-right",
        "guessed-wrong",
        "matrix",
        "designer",
    ];

    #[test]
    fn no_page_draws_anything_outside_the_window_at_any_supported_size() {
        for page in PAGES {
            for (w, h) in sizes_for(page) {
                for rail in [false, true] {
                let snap = snapshot(page, Vec2::new(w, h), 4, rail);
                let escaped = snap.out_of_bounds();
                assert!(
                    escaped.is_empty(),
                    "{page} at {w}x{h} drew {} strings off screen, first: {:?} at {:?}",
                    escaped.len(),
                    short(&escaped[0].text),
                    escaped[0].rect
                );
                let boxes = snap.rects_out_of_bounds();
                assert!(
                    boxes.is_empty(),
                    "{page} at {w}x{h} (rail open: {rail}) drew a visible rectangle off screen: {:?}",
                    boxes[0]
                );
                }
            }
        }
    }

    #[test]
    fn no_page_draws_two_strings_on_top_of_each_other() {
        for page in PAGES {
            for (w, h) in sizes_for(page) {
                for rail in [false, true] {
                    let snap = snapshot(page, Vec2::new(w, h), 4, rail);
                    let collisions = snap.overlapping_text();
                    assert!(
                        collisions.is_empty(),
                        "{page} at {w}x{h} (rail open: {rail}): {:?} overlaps {:?}",
                        short(&collisions[0].0.text),
                        short(&collisions[0].1.text)
                    );
                }
            }
        }
    }

    #[test]
    fn no_label_is_shredded_into_a_vertical_column_of_words() {
        for page in PAGES {
            for (w, h) in sizes_for(page) {
                let snap = snapshot(page, Vec2::new(w, h), 4, false);
                let shredded = snap.shredded_labels();
                assert!(
                    shredded.is_empty(),
                    "{page} at {w}x{h}: {:?} wrapped into {} rows in {:.0}pt",
                    short(&shredded[0].text),
                    shredded[0].rows,
                    shredded[0].rect.width()
                );
            }
        }
    }

    #[test]
    fn the_expanded_rail_does_not_collide_with_the_page_beside_it() {
        for page in ["research", "lane"] {
            let snap = snapshot(page, Vec2::new(1440.0, 920.0), 4, true);
            assert!(
                snap.overlapping_text().is_empty(),
                "{page}: expanded rail overlaps the page"
            );
            assert!(
                snap.find("simulated from measured rates").is_some(),
                "{page}: the expanded rail is missing its provenance block"
            );
        }
    }

    #[test]
    fn the_lane_actually_fills_the_window_rather_than_stopping_halfway_down() {
        // Dead space at the bottom of a cockpit is the defect that makes an app look
        // unfinished even when every element is individually correct.
        let snap = snapshot("lane", Vec2::new(1440.0, 920.0), 4, false);
        let bottom = snap.content_bottom();
        assert!(
            bottom > 920.0 * 0.92,
            "the lane stops at y={bottom:.0} in a 920pt window, leaving {:.0}pt of dead space",
            920.0 - bottom
        );
    }

    #[test]
    fn clicking_a_rail_entry_actually_changes_the_page() {
        // The nav rows start below the 66pt wordmark and are 46pt tall, so the second
        // row's centre is about y=143 and the first about y=97. Both are inside the
        // collapsed rail's 56pt width.
        let size = Vec2::new(1440.0, 920.0);
        let landed = click_and_report_page("lane", Pos2::new(28.0, 97.0), size);
        assert_eq!(landed, "research", "clicking the first rail entry did not open the research page");

        let back = click_and_report_page("research", Pos2::new(28.0, 143.0), size);
        assert_eq!(back, "lane", "clicking the second rail entry did not open the lane");
    }

    #[test]
    fn clicking_pause_and_the_speed_buttons_reaches_the_lane() {
        // The controls sit on the last row of the cockpit. Coordinates come from the
        // layout report rather than from guesswork: Pause at x=88..122, the speed
        // buttons at 141, 170 and 199, all on y=874.
        let size = Vec2::new(1440.0, 920.0);

        let (playing, _) = click_and_report_transport(Pos2::new(100.0, 880.0), size);
        assert!(!playing, "clicking Pause did not stop the run");

        let (_, speed) = click_and_report_transport(Pos2::new(146.0, 880.0), size);
        assert_eq!(speed, 1.0, "clicking 1x did not change the speed");

        let (_, speed) = click_and_report_transport(Pos2::new(205.0, 880.0), size);
        assert_eq!(speed, 25.0, "clicking 25x did not change the speed");

        // And a click that lands on nothing leaves the defaults alone.
        let (playing, speed) = click_and_report_transport(Pos2::new(700.0, 700.0), size);
        assert!(playing && speed == 5.0, "a click in the chart changed the transport");
    }

    #[test]
    fn clicking_empty_space_changes_nothing() {
        let size = Vec2::new(1440.0, 920.0);
        let landed = click_and_report_page("lane", Pos2::new(700.0, 700.0), size);
        assert_eq!(landed, "lane", "a click in the page body changed the page");
    }

    #[test]
    fn no_page_draws_a_character_the_copy_rules_ban_or_the_fonts_lack() {
        // The per-module copy tests each cover the strings their own module owns,
        // which leaves the prose literals inside the render functions unguarded. This
        // catches every drawn string on every page at once, whoever wrote it: the
        // project's copy rules ban the em dash, and U+2212 is absent from the bundled
        // fonts, where it renders as an empty box rather than as a minus sign. The
        // mockup being ported from uses both freely.
        for page in PAGES {
            let snap = snapshot(page, Vec2::new(1440.0, 1800.0), 4, true);
            for text in &snap.texts {
                for (character, what) in [
                    ('\u{2014}', "an em dash, which the copy rules ban"),
                    ('\u{2013}', "an en dash, which the copy rules ban"),
                    ('\u{2212}', "U+2212, which the bundled fonts draw as an empty box"),
                ] {
                    assert!(
                        !text.text.contains(character),
                        "{page} draws {}, containing {what}",
                        short(&text.text)
                    );
                }
            }
        }
    }

    #[test]
    fn the_landing_pages_calls_to_action_actually_navigate() {
        // Wiring, proven rather than assumed. The page cannot change the page itself,
        // because it is drawn from inside a match on the very field that would have
        // to change, so it reports a destination and the shell acts on it. That
        // indirection is exactly the kind of thing that silently does nothing, and a
        // dead primary button on the landing page would be the first thing a visitor
        // touched.
        let size = Vec2::new(1440.0, 1800.0);
        let snap = snapshot("research", size, 4, false);
        for (label, expected) in [
            ("Watch the plan Burn cannot pick", "lane"),
            ("Design your own race", "designer"),
        ] {
            let button = snap
                .find(label)
                .unwrap_or_else(|| panic!("the {label:?} button was not drawn"));
            let landed = click_and_report_page("research", button.rect.center(), size);
            assert_eq!(
                landed, expected,
                "clicking {label:?} landed on {landed:?} rather than {expected:?}"
            );
        }
        // And a click on the prose between them must not navigate anywhere.
        let prose = snap.find("The compiler guesses.").expect("the headline is drawn");
        assert_eq!(
            click_and_report_page("research", prose.rect.center(), size),
            "research",
            "clicking the headline text navigated somewhere"
        );
    }

    #[test]
    fn a_tall_frame_draws_a_scrolling_pages_whole_content_and_a_taller_one_adds_nothing() {
        // The guard on SCROLLING_PAGE_HEIGHTS. If the landing page grows past 1800pt
        // the checks quietly stop covering its tail again, which is exactly the
        // failure this constant exists to prevent, so the constant is checked rather
        // than trusted.
        let at = |h: f32| snapshot("research", Vec2::new(1440.0, h), 4, false).texts.len();
        let window = at(920.0);
        let tall = at(1800.0);
        let taller = at(2600.0);
        assert!(
            tall > window,
            "a tall frame found no more content than a window-sized one ({tall} against {window}), \
             so either the page stopped scrolling or this test stopped measuring anything"
        );
        assert_eq!(
            tall, taller,
            "1800pt is no longer tall enough for the whole landing page: it drew {tall} strings \
             where 2600pt drew {taller}. Raise SCROLLING_PAGE_HEIGHTS."
        );
    }

    #[test]
    fn the_landing_page_carries_every_block_the_design_calls_for() {
        // Checked at full content height, because at window height two thirds of this
        // list is culled before it is ever painted.
        let snap = snapshot("research", Vec2::new(1440.0, 1800.0), 4, false);
        for required in [
            "A RESEARCH DEMO",
            "The compiler guesses.",
            "Blaze measures.",
            // the three fusion concept panels
            "NO FUSION, every op alone",
            "FULL FUSION, the framework's only move",
            "INTERMEDIATE, what Blaze searches",
            // the calls to action
            "Watch the plan Burn cannot pick",
            "Design your own race",
            // the honest headline, both directions
            "Against a user who already guessed right",
            "the fee, once",
            // the spread, and the honesty lists
            "No single rule survives all four",
            "Bar length is log magnitude",
            "Blaze wins when",
            "Blaze loses when",
            // the limitation the owner asked to be stated plainly
            "no NVIDIA card in it",
        ] {
            assert!(
                snap.find(required).is_some(),
                "the landing page is missing {required:?}"
            );
        }
    }

    #[test]
    fn the_landing_page_fills_its_window_rather_than_hugging_one_edge() {
        // The complaint this page was rewritten over was dead space. A centred column
        // that used less than two thirds of the width would be the old page back
        // again, so the width it actually occupies is asserted.
        for (w, _) in [(1440.0f32, 0.0f32), (1080.0, 0.0)] {
            let snap = snapshot("research", Vec2::new(w, 1800.0), 4, false);
            let leftmost = snap
                .texts
                .iter()
                .map(|t| t.rect.left())
                .fold(f32::INFINITY, f32::min);
            let used = snap.content_right() - leftmost;
            assert!(
                used > w * 0.75,
                "at {w}pt wide the page only occupies {used:.0}pt, which is the dead space this rework was for"
            );
        }
    }

    #[test]
    fn reduced_motion_stills_the_decoration_without_stopping_the_race() {
        // The defect this guards: skipping the repaint request under reduced motion
        // froze the clocks and stopped the planner from ever settling, so the app sat
        // still until the viewer moved the mouse. Reduced motion is about animation,
        // never about content refusing to progress.
        let snap = snapshot("lane", Vec2::new(1440.0, 920.0), 4, false);
        assert!(
            snap.repaint_delay <= std::time::Duration::from_millis(250),
            "under reduced motion the lane asked to wait {:?} before the next frame, which stops the race",
            snap.repaint_delay
        );
    }

    #[test]
    fn the_lane_shows_all_three_arms_and_both_charts() {
        let snap = snapshot("lane", Vec2::new(1440.0, 920.0), 4, false);
        for required in [
            "STOCK · FULL FUSION",
            "STOCK · NO FUSION",
            "BLAZE · ADAPTIVE",
            "CUMULATIVE TRAINING TIME",
            "BLAZE VS THE BEST STOCK SETTING",
            "The plan Burn cannot pick",
            "SIMULATED from rates measured",
            // The honesty contract for the jagged lines. It is one painted string on
            // one chart, which makes it exactly the kind of thing a later layout pass
            // deletes without noticing, so it is pinned here.
            "the band is measured, the wobble inside it is not",
            "exact model",
        ] {
            assert!(
                snap.find(required).is_some(),
                "the lane is missing {required:?}"
            );
        }
    }

    // ── the edge-inset and card-gutter checks ───────────────────────────────────
    //
    // The instrument reported the lane 24/24 clean while the owner could see Blaze's
    // adaptive column touching the right window border. The tests below pin the fix
    // in both directions: the lane's real defect must now be caught, by name, and
    // nothing this instrument was already trusting to be clean may start failing for
    // the wrong reason.

    /// Builds a snapshot with no text and the given rectangles, for testing the
    /// classification and measurement logic directly rather than through a real page.
    fn synthetic_snapshot(viewport: Rect, rects: Vec<PlacedRect>, scrolls: bool) -> LayoutSnapshot {
        LayoutSnapshot {
            page: "synthetic".to_string(),
            viewport,
            texts: Vec::new(),
            rects,
            repaint_delay: std::time::Duration::ZERO,
            scrolls,
        }
    }

    fn card_rect(rect: Rect) -> PlacedRect {
        PlacedRect {
            rect,
            fill: design_tokens::PANEL,
            stroke_color: design_tokens::HAIRLINE,
            stroke_width: 1.0,
        }
    }

    /// The owner's own words, reproduced as a regression test on the actual defect
    /// rather than a paraphrase of it. The report used to pass this page 24/24; it
    /// must now fail, and fail naming the right edge.
    #[test]
    fn the_lane_reports_exactly_the_known_right_edge_defect_and_nothing_else_new() {
        for (w, h) in SIZES {
            for rail in [false, true] {
                let snap = snapshot("lane", Vec2::new(w, h), 4, rail);
                let inset_problems = snap.edge_inset_violations();
                assert_eq!(
                    inset_problems.len(),
                    1,
                    "lane at {w}x{h} (rail open: {rail}): expected exactly the known \
                     right-edge defect, got {inset_problems:?}"
                );
                assert!(
                    inset_problems[0].contains("right window edge"),
                    "lane at {w}x{h} (rail open: {rail}): the known defect is on the \
                     right edge, got {:?}",
                    inset_problems[0]
                );
                // No other new class of problem rides along with it. Overlap,
                // off-screen and shredded labels are unaffected by this change and
                // were already asserted clean elsewhere; this confirms the gutter law
                // specifically stays silent on the plan strip's 3pt-apart blocks and
                // the leader column's 13pt gutters.
                assert!(
                    snap.card_gutter_violations().is_empty(),
                    "lane at {w}x{h} (rail open: {rail}): the gutter law fired on the \
                     lane's own legitimate column gaps or plan-strip blocks: {:?}",
                    snap.card_gutter_violations()
                );
            }
        }
    }

    /// A page with real breathing room reports none of the new problems, at every
    /// size and rail state this app supports. This is the other half of the pinned
    /// regression: a law tight enough to catch the lane must not be so tight that it
    /// buries the one real finding under false ones on a page that is actually fine.
    #[test]
    fn a_page_with_real_breathing_room_reports_no_edge_or_gutter_problems() {
        for page in ["guessed-right", "guessed-wrong", "matrix", "designer"] {
            for (w, h) in sizes_for(page) {
                for rail in [false, true] {
                    let snap = snapshot(page, Vec2::new(w, h), 4, rail);
                    assert!(
                        snap.edge_inset_violations().is_empty(),
                        "{page} at {w}x{h} (rail open: {rail}) has no card in it and \
                         should never trip the edge-inset law: {:?}",
                        snap.edge_inset_violations()
                    );
                    assert!(
                        snap.card_gutter_violations().is_empty(),
                        "{page} at {w}x{h} (rail open: {rail}) has at most one card and \
                         should never trip the gutter law: {:?}",
                        snap.card_gutter_violations()
                    );
                }
            }
        }
    }

    #[test]
    fn the_full_viewport_atmosphere_paint_is_exempt_from_the_edge_inset_law() {
        let viewport = Rect::from_min_size(Pos2::ZERO, Vec2::new(1440.0, 920.0));
        // A rect the exact size of the window, filled with PANEL, would be flush
        // against all four edges by construction. If the atmosphere exemption did not
        // exist every single page would report four permanent violations.
        let atmosphere = card_rect(viewport);
        let snap = synthetic_snapshot(viewport, vec![atmosphere], false);
        assert!(
            snap.edge_inset_violations().is_empty(),
            "a full-viewport rect must be exempt, as the atmosphere layer is: {:?}",
            snap.edge_inset_violations()
        );
    }

    #[test]
    fn a_rect_too_small_to_be_a_card_is_exempt_from_both_laws() {
        let viewport = Rect::from_min_size(Pos2::ZERO, Vec2::new(1440.0, 920.0));
        // 30pt tall, PANEL2-filled, flush at every edge: exactly what a plan-strip or
        // fusion-diagram operation block looks like, at 15-18pt tall in the real app
        // and given generous headroom here so the test does not ride the exact floor.
        let block = PlacedRect {
            rect: Rect::from_min_size(Pos2::ZERO, Vec2::new(30.0, 30.0)),
            fill: design_tokens::PANEL2,
            stroke_color: design_tokens::DIM,
            stroke_width: 1.0,
        };
        let neighbour = PlacedRect {
            rect: Rect::from_min_size(Pos2::new(31.0, 0.0), Vec2::new(30.0, 30.0)),
            ..block
        };
        let snap = synthetic_snapshot(viewport, vec![block, neighbour], false);
        assert!(
            snap.edge_inset_violations().is_empty(),
            "a block below the card-class size floor must not trip the edge law: {:?}",
            snap.edge_inset_violations()
        );
        assert!(
            snap.card_gutter_violations().is_empty(),
            "two blocks 1pt apart must not trip the gutter law once they are below the \
             card-class size floor: {:?}",
            snap.card_gutter_violations()
        );
    }

    #[test]
    fn two_cards_closer_than_the_gutter_floor_are_flagged_and_the_floor_itself_passes() {
        let viewport = Rect::from_min_size(Pos2::ZERO, Vec2::new(1440.0, 920.0));
        let a = card_rect(Rect::from_min_size(Pos2::new(100.0, 100.0), Vec2::new(200.0, 150.0)));
        // 3pt gap: tighter than MIN_CARD_GUTTER (8pt), and the exact spacing the plan
        // strip uses between its own blocks - except these two are card-sized.
        let too_close = card_rect(Rect::from_min_size(
            Pos2::new(303.0, 100.0),
            Vec2::new(200.0, 150.0),
        ));
        let snap = synthetic_snapshot(viewport, vec![a, too_close], false);
        let problems = snap.card_gutter_violations();
        assert_eq!(problems.len(), 1, "a 3pt gutter must be flagged: {problems:?}");
        assert!(problems[0].contains("3pt"), "got: {:?}", problems[0]);

        // The same pair, moved apart to exactly the design's own 13pt grid gap, must
        // pass. The design_tokens test already asserts MIN_CARD_GUTTER <= CARD_GUTTER;
        // this is the geometry check making good on that promise.
        let at_design_gap = card_rect(Rect::from_min_size(
            Pos2::new(100.0 + 200.0 + design_tokens::CARD_GUTTER, 100.0),
            Vec2::new(200.0, 150.0),
        ));
        let snap = synthetic_snapshot(viewport, vec![a, at_design_gap], false);
        assert!(
            snap.card_gutter_violations().is_empty(),
            "the design's own {}pt grid gap must not trip its own {}pt floor: {:?}",
            design_tokens::CARD_GUTTER,
            design_tokens::MIN_CARD_GUTTER,
            snap.card_gutter_violations()
        );
    }

    #[test]
    fn cards_in_different_rows_with_overlapping_x_ranges_are_not_a_crushed_gutter() {
        // Two cards stacked in a scrolling page's flow, one ending as the next
        // section begins, share an x-range but are nowhere near each other
        // vertically. Reading that as a horizontal gutter would fire constantly on
        // every scrolling page's own natural stacking.
        let viewport = Rect::from_min_size(Pos2::ZERO, Vec2::new(1440.0, 3000.0));
        let top = card_rect(Rect::from_min_size(Pos2::new(100.0, 100.0), Vec2::new(400.0, 60.0)));
        let bottom = card_rect(Rect::from_min_size(
            Pos2::new(100.0, 800.0),
            Vec2::new(400.0, 60.0),
        ));
        let snap = synthetic_snapshot(viewport, vec![top, bottom], true);
        assert!(
            snap.card_gutter_violations().is_empty(),
            "two cards far apart vertically must not be read as a crushed row: {:?}",
            snap.card_gutter_violations()
        );
    }

    #[test]
    fn a_card_nested_inside_a_larger_card_is_not_a_second_adjacent_card() {
        let viewport = Rect::from_min_size(Pos2::ZERO, Vec2::new(1440.0, 920.0));
        let outer = card_rect(Rect::from_min_size(Pos2::new(50.0, 50.0), Vec2::new(500.0, 400.0)));
        // Flush against the outer card's own inner edge, the way a log pane sits
        // against the card that contains it, and card-sized in its own right.
        let inner = PlacedRect {
            rect: Rect::from_min_size(Pos2::new(60.0, 60.0), Vec2::new(200.0, 100.0)),
            fill: design_tokens::PANEL,
            stroke_color: design_tokens::HAIRLINE,
            stroke_width: 1.0,
        };
        let snap = synthetic_snapshot(viewport, vec![outer, inner], false);
        assert!(
            snap.card_gutter_violations().is_empty(),
            "a card-class rect nested inside another must not be treated as a \
             neighbour touching it: {:?}",
            snap.card_gutter_violations()
        );
    }

    #[test]
    fn the_left_inset_is_measured_against_the_rail_not_against_the_window_edge() {
        let viewport = Rect::from_min_size(Pos2::ZERO, Vec2::new(1440.0, 920.0));
        // A synthetic rail: flush at x=0, full viewport height, well under half the
        // window's width - exactly the shape `rail_right_edge` looks for.
        let rail = PlacedRect {
            rect: Rect::from_min_size(Pos2::ZERO, Vec2::new(200.0, 920.0)),
            fill: Color32::from_rgb(0x0B, 0x0C, 0x0E),
            stroke_color: Color32::TRANSPARENT,
            stroke_width: 0.0,
        };
        // 200pt from the WINDOW edge (which alone would pass any window-relative
        // check) but only 5pt from the RAIL's own right edge.
        let crushed = card_rect(Rect::from_min_size(
            Pos2::new(205.0, 100.0),
            Vec2::new(300.0, 150.0),
        ));
        let snap = synthetic_snapshot(viewport, vec![rail, crushed], false);
        let problems = snap.edge_inset_violations();
        assert!(
            problems.iter().any(|p| p.contains("left edge")),
            "a card 5pt from the rail's own right edge must fail the left-inset law \
             even though it sits 200pt from x=0: {problems:?}"
        );

        // The same card moved to a real 25pt gap from the rail passes.
        let comfortable = card_rect(Rect::from_min_size(
            Pos2::new(225.0, 100.0),
            Vec2::new(300.0, 150.0),
        ));
        let snap = synthetic_snapshot(viewport, vec![rail, comfortable], false);
        assert!(
            snap.edge_inset_violations().is_empty(),
            "25pt from the rail's right edge clears the {}pt floor: {:?}",
            design_tokens::MIN_EDGE_INSET,
            snap.edge_inset_violations()
        );
    }

    #[test]
    fn a_scrolling_pages_bottom_edge_is_never_checked() {
        // Content ending well above the bottom of a tall scrolling frame is the page
        // working, not a card with no breathing room - the frame is far taller than
        // the content on purpose (SCROLLING_PAGE_HEIGHTS is set from the tallest page
        // plus headroom). A fixed page like the lane has no such headroom and must
        // still be checked, which `no_page_draws_anything_outside_the_window...`
        // already covers via a different law; this test is about the edge-inset law
        // specifically not double-dipping into that territory.
        let viewport = Rect::from_min_size(Pos2::ZERO, Vec2::new(1440.0, 3000.0));
        // Flush against the bottom of the (very tall) frame: exactly the shape a
        // scrolling page's content legitimately takes, and exactly what a fixed page
        // must never do.
        let card = card_rect(Rect::from_min_size(Pos2::new(100.0, 2700.0), Vec2::new(400.0, 290.0)));
        let scrolling = synthetic_snapshot(viewport, vec![card], true);
        assert!(
            scrolling.edge_inset_violations().is_empty(),
            "a card flush against the bottom of a scrolling frame is the page working, \
             not a bottom-inset defect: {:?}",
            scrolling.edge_inset_violations()
        );

        let fixed = synthetic_snapshot(viewport, vec![card], false);
        assert!(
            !fixed.edge_inset_violations().is_empty(),
            "the same geometry on a non-scrolling page must fail the bottom inset"
        );
    }
}
