//! The application shell: the hover navigation rail, page routing, the background
//! atmosphere, and the ignition overlay that covers everything at launch.
//!
//! **The app opens on the landing page rather than the headline lane**, as of
//! 2026-08-24. It opens on its strongest material either way; what changed is which
//! page that is. The landing page is the abstract, and it now ends in the call to
//! action that opens the lane, so a viewer arrives at the demonstration having been
//! told what it demonstrates. [`LAUNCH_PAGE`] carries the same fact for the tests that
//! need it, rather than each of them restating it.

use crate::design_tokens::{
    self, BLAZE, DIM, HAIRLINE, ICON_DESIGNER, ICON_GUESSED_RIGHT, ICON_GUESSED_WRONG, ICON_LANE,
    ICON_MATRIX, ICON_RESEARCH, LABEL_FADE_EASING, MUTED, RAIL_EASING, RAIL_TRANSITION_SECONDS,
    TEXT, body, ease, mono,
};
use crate::draw_atmosphere_layers::AtmosphereLayers;
use crate::draw_letter_spaced_label::{draw_letter_spaced_text, em_spacing};
use crate::draw_organic_ascii_flame::OrganicAsciiFlame;
use crate::load_measured_rates::MeasuredRates;
use crate::render_lane_cockpit::{self, LaneCockpitState};
use crate::render_research_page;
use crate::render_stub_page::{self, StubPage};
use crate::show_ignition_overlay::IgnitionOverlay;
use crate::simulate_race_from_measured_rates::RaceModel;
use egui::{Align2, Color32, CornerRadius, Frame, Margin, Pos2, Rect, Sense, Stroke, Ui, Vec2};

/// `#rail{width:58px}`.
const RAIL_COLLAPSED: f32 = 58.0;
/// `#rail:hover{width:248px}`.
const RAIL_EXPANDED: f32 = 248.0;
/// `.navitem{padding:13px 0 13px 17px}` around a two-line label block: 26pt of
/// vertical padding plus the label's own line-height gives roughly this, and it is
/// what makes a row read as two lines of breathing room rather than one cramped one.
/// `pub(crate)` so the layout inspector's click tests can derive a target position
/// from it instead of hardcoding a pixel that silently goes stale the next time this
/// number moves.
pub(crate) const NAV_ROW_HEIGHT: f32 = 58.0;
/// `#rail .mark{height:66px}`. Unchanged from the mock; recorded as a constant here
/// (rather than left as the `66.0` literal below) only so the click-test derivation
/// in the layout inspector has one thing to import instead of two.
pub(crate) const WORDMARK_HEIGHT: f32 = 66.0;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Page {
    Research,
    HeadlineLane,
    GuessedRight,
    GuessedWrong,
    Matrix,
    Designer,
}

struct NavEntry {
    page: Page,
    icon: char,
    label: &'static str,
    description: &'static str,
}

const NAV: [NavEntry; 6] = [
    NavEntry {
        page: Page::Research,
        icon: ICON_RESEARCH,
        label: "The research",
        description: "what Blaze is, in one scroll",
    },
    NavEntry {
        page: Page::HeadlineLane,
        icon: ICON_LANE,
        label: "The plan Burn can't pick",
        description: "full · none · adaptive",
    },
    NavEntry {
        page: Page::GuessedRight,
        icon: ICON_GUESSED_RIGHT,
        label: "You guessed right",
        description: "Blaze loses, honestly",
    },
    NavEntry {
        page: Page::GuessedWrong,
        icon: ICON_GUESSED_WRONG,
        label: "You guessed wrong",
        description: "the gap never closes",
    },
    NavEntry {
        page: Page::Matrix,
        icon: ICON_MATRIX,
        label: "The evidence matrix",
        description: "every measured workload",
    },
    NavEntry {
        page: Page::Designer,
        icon: ICON_DESIGNER,
        label: "Design your own",
        description: "your shape, your race",
    },
];

pub struct BlazeApp {
    rates: MeasuredRates,
    page: Page,
    lane: LaneCockpitState,
    atmosphere: AtmosphereLayers,
    ignition: IgnitionOverlay,
    rail_flame: OrganicAsciiFlame,
    /// Last frame's hover state. A panel's width has to be decided before its contents
    /// are laid out, so the rail expands one frame after the pointer arrives, which is
    /// well inside the animation's own duration and therefore invisible.
    rail_hovered: bool,
    reduced_motion: bool,
}

impl BlazeApp {
    pub fn new(ctx: &egui::Context, reduced_motion: bool) -> Self {
        design_tokens::install(ctx);
        let rates = MeasuredRates::load_embedded();
        let attention = rates
            .architecture("attention")
            .expect("the bundled measurements must carry the attention architecture")
            .clone();
        Self {
            // The app opens on the landing page, which is the abstract: what the
            // framework does today, what Blaze does instead, and where each wins. The
            // lane is the demonstration that argument earns, and it is one click away
            // through the landing page's own primary call to action. This reverses an
            // earlier decision to open on the lane, whose recorded revival condition was
            // the owner deciding the landing page had become the stronger opening.
            page: Page::Research,
            lane: LaneCockpitState::new(RaceModel::new(attention), rates.provenance.measured.clone()),
            atmosphere: AtmosphereLayers::new(),
            ignition: IgnitionOverlay::new(),
            rail_flame: OrganicAsciiFlame::new(17, 19, 0xB1A2E),
            rail_hovered: false,
            reduced_motion,
            rates,
        }
    }
}

impl eframe::App for BlazeApp {
    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
        let g = design_tokens::GROUND;
        [
            g.r() as f32 / 255.0,
            g.g() as f32 / 255.0,
            g.b() as f32 / 255.0,
            1.0,
        ]
    }

    fn ui(&mut self, ui: &mut Ui, _frame: &mut eframe::Frame) {
        self.draw(ui);
    }
}

/// The page the app opens on, by name.
///
/// Exposed rather than restated, because two of the screenshot instrument's own tests
/// capture the ignition overlay and compare it against whatever page sits underneath.
/// Written out as a literal there, those tests pin the launch default by accident, and
/// changing the default breaks them for a reason that has nothing to do with what they
/// are checking.
pub const LAUNCH_PAGE: &str = "research";

impl BlazeApp {
    /// Selects a page by name. Used by the layout inspector, which has to reach every
    /// page without a pointer.
    pub fn show_page(&mut self, name: &str) -> bool {
        let page = match name {
            "research" => Page::Research,
            "lane" | "headline" => Page::HeadlineLane,
            "guessed-right" => Page::GuessedRight,
            "guessed-wrong" => Page::GuessedWrong,
            "matrix" => Page::Matrix,
            "designer" => Page::Designer,
            _ => return false,
        };
        self.page = page;
        true
    }

    /// The page currently showing, by the same name `show_page` accepts. Lets a test
    /// assert that a synthetic click actually changed the page.
    #[allow(dead_code, reason = "read by the rail-navigation tests")]
    pub fn current_page_name(&self) -> &'static str {
        match self.page {
            Page::Research => "research",
            Page::HeadlineLane => "lane",
            Page::GuessedRight => "guessed-right",
            Page::GuessedWrong => "guessed-wrong",
            Page::Matrix => "matrix",
            Page::Designer => "designer",
        }
    }

    /// The lane's transport state, so a test can prove a click on Pause or a speed
    /// button reached it.
    #[cfg(test)]
    pub fn lane_transport(&self) -> (bool, f64) {
        (self.lane.playing, self.lane.speed)
    }

    /// Sets whether the rail is drawn expanded, so the inspector can measure both
    /// states without simulating a pointer hover.
    pub fn set_rail_hovered(&mut self, hovered: bool) {
        self.rail_hovered = hovered;
    }

    /// Jumps the ignition overlay straight to its finished state.
    ///
    /// The overlay covers the entire window for its first few seconds, so a
    /// screenshot of a page wants the page underneath, not the launch moment — the
    /// offscreen capture instrument calls this before drawing every page except the
    /// one request that deliberately names "ignition" and wants the overlay itself.
    pub fn skip_ignition(&mut self) {
        self.ignition.skip_immediately();
    }

    /// The whole frame, separated from the `eframe::App` impl so it can be driven by
    /// `Context::run_ui` with no window, no GPU and no screenshot. Every layout defect
    /// this crate has had was a geometry mistake, and geometry is checkable.
    pub fn draw(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        let dt = ctx.input(|i| i.stable_dt).min(0.25);
        let screen = ui.max_rect();

        self.atmosphere.advance(dt);
        // Reduced motion holds the mark on a static frame. Not advancing is the whole
        // mechanism: the constructor leaves a settled flame, so a mark that is never
        // advanced is a finished drawing rather than a half-lit one.
        if !self.reduced_motion {
            self.rail_flame.advance(dt);
        }
        self.atmosphere
            .paint(&ctx.layer_painter(egui::LayerId::background()), screen, self.reduced_motion);

        // ── the rail ──────────────────────────────────────────────────────────
        // `Context::animate_bool_with_time` only ever interpolates linearly; it has
        // no way to take a timing function. The mock's own transition is
        // `width .18s cubic-bezier(.4,0,.2,1)`, so the linear progress it returns is
        // treated as the curve's own parameter `t` and run back through
        // `design_tokens::ease` before it touches any geometry. This is the whole fix
        // for "the left side hover menus animation isn't nice": same duration, same
        // start and end width, a different curve in between. The eased midpoint
        // (0.776) covers most of the move early and settles, where the un-eased
        // linear ramp (0.5) arrives and departs at full speed.
        let linear_t = ctx.animate_bool_with_time(
            egui::Id::new("rail-expansion"),
            self.rail_hovered,
            if self.reduced_motion { 0.0 } else { RAIL_TRANSITION_SECONDS },
        );
        let width_t = ease(RAIL_EASING, linear_t);
        // The label fade uses CSS's *default* `ease` (`transition:opacity .18s` names
        // no timing function), which is a different curve from the width's — two
        // curves driven by the same linear clock, exactly as the mock runs them.
        let label_t = ease(LABEL_FADE_EASING, linear_t);
        let rail_width = RAIL_COLLAPSED + (RAIL_EXPANDED - RAIL_COLLAPSED) * width_t;

        let rail_frame = Frame::new()
            .fill(Color32::from_rgba_unmultiplied(0x0B, 0x0C, 0x0E, 0xF0))
            .stroke(Stroke::NONE)
            .inner_margin(Margin::ZERO);

        let rail = egui::Panel::left("blaze-rail")
            .exact_size(rail_width)
            .resizable(false)
            .show_separator_line(false)
            .frame(rail_frame)
            .show(ui, |ui| {
                self.draw_rail(ui, label_t, rail_width);
            });

        let rail_rect = rail.response.rect;
        // Hover is read from the pointer against the rail's own rect rather than from
        // a widget response, because the rail is mostly empty space and an empty
        // region generates no response to hover.
        self.rail_hovered = ctx
            .input(|i| i.pointer.hover_pos())
            .map(|p| rail_rect.contains(p))
            .unwrap_or(false);
        ui.painter().line_segment(
            [rail_rect.right_top(), rail_rect.right_bottom()],
            Stroke::new(1.0, HAIRLINE),
        );

        // ── the page ──────────────────────────────────────────────────────────
        // The landing page's calls to action navigate, and a page being drawn cannot
        // set `self.page` itself: it is drawn from inside a match on that very field.
        // So it reports where it wants to go and the shell acts on it afterwards.
        let mut navigate: Option<&'static str> = None;
        egui::CentralPanel::no_frame().show(ui, |ui| {
            let inner = Frame::new().inner_margin(Margin::symmetric(28, 22));
            inner.show(ui, |ui| match self.page {
                Page::Research => {
                    navigate = render_research_page::render(ui, &self.rates, self.reduced_motion)
                }
                Page::HeadlineLane => {
                    render_lane_cockpit::render(ui, &mut self.lane, self.reduced_motion)
                }
                Page::GuessedRight => render_stub_page::render(ui, &STUB_GUESSED_RIGHT),
                Page::GuessedWrong => render_stub_page::render(ui, &STUB_GUESSED_WRONG),
                Page::Matrix => render_stub_page::render(ui, &STUB_MATRIX),
                Page::Designer => render_stub_page::render(ui, &STUB_DESIGNER),
            });
        });
        if let Some(target) = navigate {
            assert!(self.show_page(target), "a call to action named an unknown page");
        }

        // ── ignition, over everything ─────────────────────────────────────────
        if !self.ignition.finished() {
            self.ignition.advance(dt, self.reduced_motion);
            egui::Area::new(egui::Id::new("ignition"))
                .order(egui::Order::Foreground)
                .fixed_pos(screen.min)
                .show(&ctx, |ui| {
                    self.ignition.show(ui, screen);
                });
            ctx.request_repaint();
        }

        // The background always breathes, so a repaint is always wanted eventually.
        // While a lane is playing the cockpit asks for a continuous repaint itself;
        // this is the idle path, which deliberately does not peg a core.
        if !self.reduced_motion {
            ctx.request_repaint_after(AtmosphereLayers::idle_repaint_interval());
        }
    }
}

impl BlazeApp {
    /// `label_t` is the eased *opacity* progress (`LABEL_FADE_EASING`), already
    /// separate from the width's own curve by the time it reaches here. `rail_width`
    /// is the panel's current animated width, passed down explicitly rather than
    /// read back from `ui.available_width()` so every label painter below can be
    /// clipped to it directly.
    fn draw_rail(&mut self, ui: &mut Ui, label_t: f32, rail_width: f32) {
        let width = ui.available_width();
        // `#rail{overflow:hidden}`: nothing painted in this rail may spill past its
        // own animated width. Without this, a label mid-collapse draws past the
        // panel's edge for one frame before egui's own panel clip catches up, which
        // is what made labels visibly "pop" rather than fade cleanly.
        let rail_clip = Rect::from_min_size(ui.max_rect().min, Vec2::new(rail_width, ui.max_rect().height()));

        // ── wordmark ──────────────────────────────────────────────────────────
        // `#rail .mark{height:66px}`.
        let (mark_response, mark_painter) =
            ui.allocate_painter(Vec2::new(width, WORDMARK_HEIGHT), Sense::hover());
        let mark_painter = mark_painter.with_clip_rect(rail_clip);
        let mark = mark_response.rect;
        // `#rail .mark canvas{width:34px;height:42px}`, at `padding-left:11px`.
        let flame_rect = Rect::from_min_size(
            Pos2::new(mark.left() + 11.0, mark.top() + 12.0),
            Vec2::new(34.0, 42.0),
        );
        self.rail_flame.paint(&mark_painter, flame_rect);
        if label_t > 0.02 {
            // `.mark .word{letter-spacing:.14em}`, at `gap:12px` past the canvas:
            // 11 padding + 34 canvas width + 12 gap = 57.
            draw_letter_spaced_text(
                &mark_painter,
                Pos2::new(mark.left() + 57.0, mark.center().y),
                Align2::LEFT_CENTER,
                "BLAZE",
                design_tokens::display(17.0),
                fade(TEXT, label_t),
                em_spacing(17.0, 0.14),
            );
        }
        mark_painter.line_segment(
            [mark.left_bottom(), mark.right_bottom()],
            Stroke::new(1.0, HAIRLINE),
        );

        // ── nav ───────────────────────────────────────────────────────────────
        ui.add_space(4.0);
        for entry in &NAV {
            let active = self.page == entry.page;
            let (response, painter) =
                ui.allocate_painter(Vec2::new(width, NAV_ROW_HEIGHT), Sense::click());
            let painter = painter.with_clip_rect(rail_clip);
            let rect = response.rect;
            let hovered = response.hovered();

            if hovered && !active {
                painter.rect_filled(
                    rect,
                    CornerRadius::ZERO,
                    Color32::from_rgba_unmultiplied(0xF6, 0x82, 0x1F, 0x10),
                );
            }
            if active {
                painter.rect_filled(
                    Rect::from_min_size(rect.left_top(), Vec2::new(2.0, rect.height())),
                    CornerRadius::ZERO,
                    BLAZE,
                );
            }

            let icon_colour = if active {
                BLAZE
            } else if hovered {
                TEXT
            } else {
                MUTED
            };
            // `.navitem .ic{width:22px}` at `padding-left:17px`: centre at 17+11=28.
            painter.text(
                Pos2::new(rect.left() + 28.0, rect.center().y),
                Align2::CENTER_CENTER,
                entry.icon,
                mono(14.0),
                icon_colour,
            );

            if label_t > 0.02 {
                let label_colour = if active || hovered { TEXT } else { MUTED };
                // `padding-left:17px` + `.ic{width:22px}` + `gap:12px` = 51.
                painter.text(
                    Pos2::new(rect.left() + 51.0, rect.center().y - 9.0),
                    Align2::LEFT_CENTER,
                    entry.label,
                    body(13.5),
                    fade(label_colour, label_t),
                );
                painter.text(
                    Pos2::new(rect.left() + 51.0, rect.center().y + 9.0),
                    Align2::LEFT_CENTER,
                    entry.description,
                    mono(10.0),
                    fade(DIM, label_t),
                );
            }

            if response.clicked() {
                self.page = entry.page;
            }
        }

        // ── provenance, pinned to the bottom ──────────────────────────────────
        if label_t > 0.05 {
            // Five lines rather than the mock's four: the NVIDIA line is 50
            // characters at 9.5pt mono, wider than the expanded rail's interior,
            // and the mock itself wraps it onto two lines
            // (`NVIDIA validation pending —<br>no card available yet`). Copying the
            // em dash would violate this project's own copy rules, so the split
            // point stays the same and the join becomes a comma instead.
            const LINE_HEIGHT: f32 = 15.0;
            const TOP_PAD: f32 = 4.0;
            let lines: [(&str, Color32); 5] = [
                ("simulated from measured rates", MUTED),
                ("Apple M5 (base) · MacBook Pro", DIM),
                ("Burn 0.22.0-pre.2 @ 2c06be35", DIM),
                ("NVIDIA validation pending,", DIM),
                ("no card available yet", DIM),
            ];
            let block_height = TOP_PAD + LINE_HEIGHT * lines.len() as f32 + 6.0;
            let remaining = ui.available_height();
            if remaining > block_height + 4.0 {
                ui.add_space(remaining - block_height);
            }
            let (_, painter) = ui.allocate_painter(Vec2::new(width, block_height), Sense::hover());
            let painter = painter.with_clip_rect(rail_clip);
            let rect = painter.clip_rect();
            let mut y = rect.top() + TOP_PAD;
            for (line, colour) in lines {
                painter.text(
                    Pos2::new(rect.left() + 14.0, y),
                    Align2::LEFT_TOP,
                    line,
                    mono(9.5),
                    fade(colour, label_t),
                );
                y += LINE_HEIGHT;
            }
        }
    }
}

fn fade(colour: Color32, t: f32) -> Color32 {
    Color32::from_rgba_unmultiplied(colour.r(), colour.g(), colour.b(), (255.0 * t.clamp(0.0, 1.0)) as u8)
}

const STUB_GUESSED_RIGHT: StubPage = StubPage {
    title: "You guessed right",
    summary: "The anti-hype lane. Stock is already on its correct setting, so Blaze pays the selection fee and never fully repays it. Showing that plainly is what makes the other two lanes believable.",
    planned: &[
        "the same cockpit with two columns, stock on its best setting against Blaze adaptive",
        "the gap holding steady at exactly the fee, rather than closing",
        "the cost of the A/B a real user runs to learn that setting, drawn beside it",
    ],
};

const STUB_GUESSED_WRONG: StubPage = StubPage {
    title: "You guessed wrong",
    summary: "Stock on the incorrect setting. Blaze passes it early and the gap widens for as long as the run continues, without limit.",
    planned: &[
        "two columns, with the crossover arriving in the first seconds",
        "a gap readout that keeps climbing, to make the unbounded part concrete",
    ],
};

const STUB_MATRIX: StubPage = StubPage {
    title: "The evidence matrix",
    summary: "Every measured workload as a card: what fusion is worth there, which plan won, by how much, and the noise band it was measured against. Click one to race it.",
    planned: &[
        "the four architectures now, growing with the wider sweep",
        "category badge, winning plan and margin on each card",
        "the noise band beside every figure, because a gap smaller than the band is unmeasured rather than small",
    ],
};

const STUB_DESIGNER: StubPage = StubPage {
    title: "Design your own",
    summary: "Pick an architecture, set width, depth, batch and sequence length, then race full fusion, no fusion and adaptive under the measured-rate model.",
    planned: &[
        "measured shapes labelled measured, and everything else labelled as an estimate",
        "the same three columns and the same charts as the headline lane",
        "deliverable only because nothing real runs, which is the point of the simulator",
    ],
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_nav_entry_points_at_a_distinct_page() {
        let mut seen = Vec::new();
        for entry in &NAV {
            assert!(!seen.contains(&entry.page), "two nav entries share a page");
            seen.push(entry.page);
        }
        assert_eq!(NAV.len(), 6);
    }

    #[test]
    fn no_rail_or_stub_copy_contains_an_em_dash() {
        for entry in &NAV {
            assert!(!entry.label.contains('\u{2014}'), "em dash in {:?}", entry.label);
            assert!(!entry.description.contains('\u{2014}'));
        }
        for stub in [&STUB_GUESSED_RIGHT, &STUB_GUESSED_WRONG, &STUB_MATRIX, &STUB_DESIGNER] {
            assert!(!stub.title.contains('\u{2014}'));
            assert!(!stub.summary.contains('\u{2014}'), "em dash in {:?}", stub.summary);
            for line in stub.planned {
                assert!(!line.contains('\u{2014}'), "em dash in {line:?}");
            }
        }
    }

    #[test]
    fn every_stub_says_what_it_will_hold_rather_than_being_blank() {
        for stub in [&STUB_GUESSED_RIGHT, &STUB_GUESSED_WRONG, &STUB_MATRIX, &STUB_DESIGNER] {
            assert!(stub.summary.len() > 40, "{} has no summary", stub.title);
            assert!(!stub.planned.is_empty(), "{} lists nothing planned", stub.title);
        }
    }

    #[test]
    fn fading_a_colour_hits_transparent_and_opaque_exactly() {
        assert_eq!(fade(TEXT, 0.0).a(), 0);
        assert_eq!(fade(TEXT, 1.0).a(), 255);
        assert_eq!(fade(TEXT, 5.0).a(), 255);
        assert_eq!(fade(TEXT, -1.0).a(), 0);
    }
}
