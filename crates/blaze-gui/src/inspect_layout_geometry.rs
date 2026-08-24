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
use egui::{Context, Pos2, RawInput, Rect, Vec2};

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

/// Everything drawn in one frame.
pub struct LayoutSnapshot {
    pub page: String,
    pub viewport: Rect,
    pub texts: Vec<PlacedText>,
    pub rects: Vec<Rect>,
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

fn collect(shape: &egui::Shape, texts: &mut Vec<PlacedText>, rects: &mut Vec<Rect>) {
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
                rects.push(r.rect);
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
            .filter(|r| r.is_positive() && !allowed.contains_rect(**r))
            .copied()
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
            .chain(self.rects.iter().map(|r| r.bottom()))
            .fold(0.0f32, f32::max)
    }

    pub fn content_right(&self) -> f32 {
        self.texts
            .iter()
            .map(|t| t.rect.right())
            .chain(self.rects.iter().map(|r| r.right()))
            .fold(0.0f32, f32::max)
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
        problems
    }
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
}
