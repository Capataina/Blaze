//! Renders any page to a real PNG on disk, fully offscreen: no window, no surface, no
//! display handle anywhere in the call path.
//!
//! **Why this exists.** `--layout-report` proves geometry is correct — no overlap, no
//! overflow, no shredded label — and it cannot say whether the result is beautiful.
//! Four redesign agents compare captures of this app against
//! `design/gui-mock/blaze-gui-mockup.html` and need a real image to look at, not an
//! ASCII approximation of one. This module is their entire feedback loop, which is
//! why it is built before anything about the pages themselves changes.
//!
//! **The no-window contract, which is permanent for the whole redesign fleet.** The
//! machine this runs on is in active personal use, so nothing here may open a visible
//! window, steal focus, or appear in the dock. `egui_kittest::wgpu::WgpuTestRenderer`
//! builds its `wgpu::Device` through `WgpuSetupCreateNew::without_display_handle()`
//! (read directly from `egui_kittest`'s own source at the pinned version): no surface
//! is ever requested, and adapter selection is sorted to prefer a software rasteriser
//! over any GPU, on the reasoning that a headless test should not depend on which
//! display adapter happens to be attached. That is the same primitive egui's own
//! snapshot tests are built on. Nothing in this module, or in anything it calls,
//! constructs a winit event loop or invokes `eframe::run_native` — there is no code
//! path here that can put a window on screen.
//!
//! **What actually backs that claim, stated exactly, because an earlier version of
//! this paragraph overstated it.** It credited the test at the bottom of this file
//! with asserting that no `winit` symbol appears anywhere in the offscreen call
//! graph. No such assertion exists or is straightforward to write: the test calls
//! `capture` and checks the returned image's dimensions, which proves the path runs
//! and produces pixels, not that a window is unreachable. The real evidence is
//! structural and lives outside this file. `egui_kittest` is depended on without its
//! `eframe` feature, so `setup_eframe` is not compiled in; its wgpu setup requests a
//! device via `WgpuSetupCreateNew::without_display_handle()` and never creates a
//! surface. `eframe::run_native` is reachable from exactly one place, `main.rs`, and
//! never from here. A reviewer checking this claim found the overstatement and also
//! found that `--screenshot` could fall *through* to that one call in `main.rs` when
//! its value was missing; presence now decides that branch, and the note is here so
//! nobody reads a static guarantee that was never proven.
//!
//! **A freshly shown `egui::Area` needs several frames, not one, to reach full
//! strength — two independent mechanisms, both found the same way: a perfectly
//! plausible-looking image with the overlay silently wrong, no panic, no blank file.**
//!
//! First, frame 0 is invisible outright. egui runs a new `Area`'s very first frame as
//! a **sizing pass** — it does not yet know the content's size, so
//! `Prepared::content_ui` marks that one frame `.sizing_pass().invisible()`, which
//! `Painter::add` turns into `Shape::Noop` for every shape the pass produces (see
//! `egui-0.36.1/src/containers/area.rs` and `src/painter.rs`). Caught by capturing
//! `"ignition"` at `--frame 0` and finding it byte-identical to a plain page capture
//! with no overlay at all.
//!
//! Second, resolving the sizing pass is not the same as the area being opaque:
//! `egui::Area` defaults to `fade_in(true)`, ramping its own opacity in over
//! `ctx.global_style().animation_time` (0.2s by default) through
//! `Ui::multiply_opacity`, independently of whatever fade the app itself manages.
//! Caught by sampling a pixel inside a card the ignition backdrop should fully hide:
//! at 0.05s into the fade it read through at roughly half strength instead of being
//! covered.
//!
//! [`DEFAULT_FRAME`] (0.5s) is comfortably past both, so this only bites a caller who
//! explicitly asks for an early frame on a page carrying an `Area` — a popup, a
//! tooltip, a combobox, or this app's own ignition overlay.
//!
//! **What this route cannot capture.** The OS mouse cursor (a real screenshot the
//! viewer takes would not have it painted at a fixed egui-space position either, so
//! its absence here matches rather than diverges); IME composition state; anything
//! that only exists inside a live winit event loop, such as a window-manager resize
//! animation or OS chrome; and any egui `Area` that would only be shown in response to
//! a real OS event this instrument never sends (a right-click context menu, for
//! instance — none of the six pages currently uses one). `--frame N` makes the
//! rest of the app's own animation deterministic by driving `RawInput::time` and
//! `predicted_dt` with a fixed step rather than a wall clock, so two captures taken
//! at the same `--frame` are the same image modulo whatever floating-point rounding
//! the wgpu adapter itself introduces between runs.

use crate::theme::design_tokens;
use crate::app::run_app_shell::BlazeApp;
use egui::{Context, Pos2, RawInput, Rect, Vec2};
use egui_kittest::TestRenderer;
use egui_kittest::wgpu::WgpuTestRenderer;

/// One simulated frame's worth of time. This is the app's own idle-repaint cadence
/// when the window is actually open, so an animation caught at `--frame N` looks like
/// a real moment from the running app rather than a stroboscopic sample at an
/// arbitrary rate.
const FIXED_DT: f32 = 1.0 / 60.0;

/// Frames driven when the caller does not name one. 30 frames is half a second at
/// [`FIXED_DT`], comfortably past the rail's 0.18s hover-expansion fade (see
/// `run_app_shell::RAIL_EXPANDED`'s `animate_bool_with_time` call) so a
/// `--rail-open` capture shows the rail fully expanded rather than mid-slide, and
/// past the ignition ramp this instrument already skips outright for every page but
/// one.
pub const DEFAULT_FRAME: u32 = 30;

/// Page names this instrument (and the app's own router) actually recognises, plus
/// the one deliberate carve-out. `"ignition"` is kept out of this list because it is
/// answered differently: every entry here is drawn with the launch overlay finished,
/// while `"ignition"` is the one request that wants the overlay itself, mid-launch.
pub const PAGES: [&str; 6] = ["research", "lane", "guessed-right", "guessed-wrong", "matrix", "designer"];

/// Draws `page` offscreen at `size` and returns the rendered image, straight from a
/// GPU (or software-rasteriser) readback with no window ever created.
///
/// `frame` is the zero-based index of the last of `frame + 1` frames driven, each
/// [`FIXED_DT`] apart. Frame 0 is the app's very first drawn frame — with the launch
/// overlay pre-skipped that is already close to settled content, but transient
/// widget-sizing passes and any hover-driven fade are still mid-flight, which is why
/// [`DEFAULT_FRAME`] exists rather than every caller needing to know that.
///
/// Returns `Err` if `page` names neither a routable page nor `"ignition"`.
pub fn capture(page: &str, size: Vec2, frame: u32, rail_open: bool) -> Result<image::RgbaImage, String> {
    capture_scrolled(page, size, frame, rail_open, 0.0)
}

/// [`capture`], with the page scrolled down by `scroll` points first.
///
/// Exists because a scroll-state defect is otherwise unverifiable in pixels: the
/// misplaced edge-fade this flag was built to reproduce only appears once a page is
/// genuinely scrolled, which no unscrolled capture can show. The scroll arrives as a
/// real wheel event over the page's centre — the same path a viewer's trackpad takes —
/// so egui's own smooth-scrolling and the fade component's eased strength both see
/// exactly what they would see live. The wheel lands early and the remaining frames
/// let the smoothing settle; callers wanting a scrolled capture keep `--frame` at its
/// default or higher for that reason.
pub fn capture_scrolled(
    page: &str,
    size: Vec2,
    frame: u32,
    rail_open: bool,
    scroll: f32,
) -> Result<image::RgbaImage, String> {
    capture_with_arch(page, size, frame, rail_open, scroll, None)
}

/// [`capture_scrolled`], with every race surface switched to `arch` first.
/// The workload picker made each race page four views; this is how the other
/// three stay reachable with no pointer and no window.
pub fn capture_with_arch(
    page: &str,
    size: Vec2,
    frame: u32,
    rail_open: bool,
    scroll: f32,
    arch: Option<&str>,
) -> Result<image::RgbaImage, String> {
    let ctx = Context::default();
    design_tokens::install(&ctx);
    let mut app = BlazeApp::new(&ctx, false);

    if page == "ignition" {
        // The one request that wants the overlay itself, so the fresh, unfinished
        // ignition state this app started in is left exactly as it is.
    } else {
        if !app.show_page(page) {
            return Err(format!(
                "unknown page {page:?}. Known pages: {}, ignition",
                PAGES.join(", ")
            ));
        }
        app.skip_ignition();
    }
    if let Some(key) = arch
        && !app.select_race_architecture(key)
    {
        return Err(format!("unknown architecture {key:?} for --arch"));
    }
    app.set_rail_hovered(rail_open);

    let viewport = Rect::from_min_size(Pos2::ZERO, size);
    let mut renderer = WgpuTestRenderer::new();
    let mut output: Option<egui::FullOutput> = None;

    for i in 0..=frame {
        // A scrolled capture hovers the page centre every frame (egui routes a wheel
        // to the scroll area under the pointer) and delivers the whole wheel delta on
        // frame 1 — after frame 0's sizing passes, early enough for the smoothing to
        // settle well before DEFAULT_FRAME.
        let mut events = Vec::new();
        if scroll != 0.0 {
            let centre = viewport.center();
            events.push(egui::Event::PointerMoved(centre));
            if i == 1 {
                events.push(egui::Event::MouseWheel {
                    unit: egui::MouseWheelUnit::Point,
                    delta: Vec2::new(0.0, -scroll),
                    phase: egui::TouchPhase::Move,
                    modifiers: egui::Modifiers::default(),
                });
            }
        }
        let input = RawInput {
            screen_rect: Some(viewport),
            time: Some(i as f64 * FIXED_DT as f64),
            predicted_dt: FIXED_DT,
            events,
            ..Default::default()
        };
        // The rail's hover state is read back from the pointer position each frame
        // inside `draw`, and no pointer event is ever sent here, so it would fall
        // back to `false` on frame 1 onward without this. Setting it every iteration
        // mirrors `inspect_layout_geometry::snapshot`, which carries the same
        // corrective for the same reason.
        app.set_rail_hovered(rail_open);
        let mut this_frame = ctx.run_ui(input, |ui| app.draw(ui));
        // Applies whatever this frame's pass introduced (the font atlas on frame 0,
        // any later glyph patch) to the offscreen renderer's own GPU-side texture
        // store. Skipping this is why an unconsumed atlas update panics egui on
        // drop elsewhere in this crate, and it is also the direct reason text would
        // render as nothing: the renderer would have no atlas to sample when it
        // draws the glyph mesh two lines below.
        renderer.handle_delta(&mut this_frame.textures_delta);
        output = Some(this_frame);
    }

    let output = output.expect("the loop runs frame + 1 >= 1 iterations, so this is always Some");
    renderer.render(&ctx, &output)
}

/// Renders `page` and writes it to `path` as a PNG. The thin disk-facing half of
/// [`capture`], kept separate so a caller that wants the pixels (a future comparison
/// test, say) is not forced to go through the filesystem to get them.
pub fn capture_to_file(
    page: &str,
    size: Vec2,
    frame: u32,
    rail_open: bool,
    scroll: f32,
    arch: Option<&str>,
    path: &std::path::Path,
) -> Result<(), String> {
    let image = capture_with_arch(page, size, frame, rail_open, scroll, arch)?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| format!("could not create {parent:?}: {e}"))?;
    }
    image
        .save(path)
        .map_err(|e| format!("could not write {path:?}: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The acceptance clause the brief asks for by name: invoking the instrument
    /// creates no window. This cannot be proven by inspecting a running process from
    /// inside itself, so the proof is structural and stated in two parts. First, the
    /// dependency this module actually calls: `egui_kittest::wgpu::WgpuTestRenderer`
    /// is built from `WgpuSetupCreateNew::without_display_handle()`, verified by
    /// reading `egui_kittest-0.36.1/src/wgpu.rs` directly, which never asks `wgpu`
    /// for a surface and therefore never asks the OS for a window to put one in.
    /// Second, this crate's own `winit`/window-opening code lives in exactly one
    /// place, `main.rs`'s `eframe::run_native` call, which this test's call path
    /// never reaches: `capture` is called directly, with no `main` in between. A
    /// capture completing at all, with a populated image, is the closest thing to
    /// runtime proof available — a real window's compositor would never hand back
    /// pixels to a background test process synchronously like this one does.
    #[test]
    fn capturing_a_page_opens_no_window() {
        let image = capture("lane", Vec2::new(320.0, 240.0), 2, false).expect("capture must succeed");
        assert_eq!((image.width(), image.height()), (320, 240));
    }

    #[test]
    fn every_known_page_captures_at_both_shipped_sizes() {
        for page in PAGES {
            for size in [Vec2::new(1440.0, 920.0), Vec2::new(1080.0, 720.0)] {
                let image = capture(page, size, DEFAULT_FRAME, false)
                    .unwrap_or_else(|e| panic!("{page} at {size:?} failed to capture: {e}"));
                assert_eq!(
                    (image.width(), image.height()),
                    (size.x as u32, size.y as u32),
                    "{page} at {size:?} rendered at the wrong resolution"
                );
            }
        }
    }

    #[test]
    fn an_unknown_page_name_is_reported_rather_than_panicking() {
        let result = capture("not-a-real-page", Vec2::new(200.0, 200.0), 0, false);
        assert!(result.is_err(), "an unknown page name must not silently capture something");
    }

    /// The defect this instrument exists to catch on itself: a capture that "succeeds"
    /// but is a single flat colour is exactly as useless as a black frame, because it
    /// means the tessellated shapes never reached the texture. Every shipped page
    /// draws light text on a dark background at minimum, so a real capture has both
    /// many distinct colours and a wide luminance spread.
    #[test]
    fn a_captured_page_is_not_a_single_flat_colour() {
        let image = capture("lane", Vec2::new(1440.0, 920.0), DEFAULT_FRAME, false).expect("capture must succeed");
        let mut distinct = std::collections::HashSet::new();
        let mut min_luma = 255u32;
        let mut max_luma = 0u32;
        for pixel in image.pixels() {
            let [r, g, b, _a] = pixel.0;
            distinct.insert((r, g, b));
            let luma = (r as u32 + g as u32 + b as u32) / 3;
            min_luma = min_luma.min(luma);
            max_luma = max_luma.max(luma);
        }
        assert!(
            distinct.len() > 50,
            "the lane rendered only {} distinct colours, which is what a blank or a solid-fill frame looks like",
            distinct.len()
        );
        assert!(
            max_luma - min_luma > 40,
            "the lane's luminance spread was only {}, too flat for text on a dark background",
            max_luma - min_luma
        );
    }

    #[test]
    fn frame_and_rail_open_are_accepted_without_changing_the_resolution() {
        for frame in [0, 1, DEFAULT_FRAME, DEFAULT_FRAME * 3] {
            for rail_open in [false, true] {
                let image = capture("research", Vec2::new(1080.0, 720.0), frame, rail_open)
                    .unwrap_or_else(|e| panic!("frame {frame} rail_open {rail_open}: {e}"));
                assert_eq!((image.width(), image.height()), (1080, 720));
            }
        }
    }

    /// The trap this test pins: an `egui::Area` that has never been shown before runs
    /// an invisible **sizing pass** on the frame it first appears (egui does not know
    /// its content's size yet, so `Prepared::content_ui` sets `.sizing_pass()` and
    /// `.invisible()`, which is `Painter::add` converting every shape into
    /// `Shape::Noop` for that one frame — see `egui-0.36.1/src/containers/area.rs`
    /// and `src/painter.rs`). The ignition overlay is drawn inside an `Area`, so a
    /// capture that drives exactly one frame gets a perfectly plausible-looking
    /// image with the overlay silently absent: no panic, no error, no empty file,
    /// just the page underneath at its own frame-0 state. This was found by capturing
    /// `"ignition"` at `--frame 0` and discovering it was byte-identical to a plain
    /// `"lane"` capture with the overlay skipped — the same class of "plausible
    /// result, not an obvious failure" this crate's other traps are written down for.
    /// `DEFAULT_FRAME` already drives well past the one frame this needs, so the
    /// bug only bites a caller who explicitly asks for an early frame on a page that
    /// carries an `Area` — which is exactly what this test does, on purpose.
    #[test]
    fn the_ignition_overlay_is_invisible_on_its_own_first_frame_and_visible_by_the_next() {
        let never_shown = capture("ignition", Vec2::new(1440.0, 920.0), 0, false).expect("capture must succeed");
        // `"ignition"` leaves the app on whatever page it launches on, so the page this
        // is compared against is the launch default rather than any particular page.
        // Naming it here as a literal would pin the launch default by accident.
        let skipped = capture(crate::app::run_app_shell::LAUNCH_PAGE, Vec2::new(1440.0, 920.0), 0, false)
            .expect("capture must succeed");
        assert_eq!(
            never_shown.as_raw(),
            skipped.as_raw(),
            "frame 0 of the ignition Area's sizing pass was expected to render nothing, matching the page underneath"
        );

        let shown = capture("ignition", Vec2::new(1440.0, 920.0), 1, false).expect("capture must succeed");
        assert_ne!(
            shown.as_raw(),
            skipped.as_raw(),
            "by frame 1 the ignition overlay's sizing pass has resolved and it must paint over the page underneath"
        );
    }

    /// The second half of the sizing-pass trap this file's module doc describes.
    /// Resolving the sizing pass (one frame) is not the same as the `Area` being
    /// fully opaque: `egui::Area` defaults to `fade_in(true)`, which ramps its own
    /// opacity in over `ctx.global_style().animation_time` (0.2s by default) using
    /// `Ui::multiply_opacity`, independently of whatever fade the app itself manages
    /// (`IgnitionOverlay::fade` here). Caught by sampling a pixel inside a card the
    /// ignition backdrop should fully hide: at 0.05s into the fade (`--frame 3`) it
    /// read through at roughly half strength rather than being covered; `DEFAULT_FRAME`
    /// (0.5s) is comfortably past the 0.2s ramp, which is why every other test in this
    /// file that wants a *settled* frame uses it rather than an early one.
    #[test]
    fn the_areas_own_fade_in_needs_the_animation_time_to_fully_elapse_not_just_one_frame() {
        let mid_fade = capture("ignition", Vec2::new(1440.0, 920.0), 3, false).expect("capture must succeed");
        let settled = capture("ignition", Vec2::new(1440.0, 920.0), DEFAULT_FRAME, false).expect("capture must succeed");
        // A point inside a card on the launch page, comfortably away from the flame and
        // the wordmark, so the only thing that should ever paint there is the backdrop.
        // It sits inside the landing page's first fusion-concept panel; it used to sit
        // inside the lane's first arm column, and moved when the app's launch page did.
        // What it has to be is a pixel the page underneath fills with a card, since the
        // whole test is whether that fill leaks through a half-faded backdrop.
        let inside_a_card = (1000u32, 110u32);
        let mid = mid_fade.get_pixel(inside_a_card.0, inside_a_card.1).0;
        let settled_px = settled.get_pixel(inside_a_card.0, inside_a_card.1).0;
        let near_black = |p: [u8; 4]| p[0] < 16 && p[1] < 16 && p[2] < 18;
        assert!(
            !near_black(mid),
            "frame 3 was expected to still show the card leaking through a mid-fade backdrop, got {mid:?}"
        );
        assert!(
            near_black(settled_px),
            "DEFAULT_FRAME was expected to be a fully opaque backdrop, got {settled_px:?}, \
             which means the card underneath is still leaking through"
        );
    }
}
