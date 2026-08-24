//! Row-mates share height, measured rather than guessed.
//!
//! **Every card row in this app was equalised by a literal**, and each literal was a
//! claim about how tall its own tallest member's text happened to be on the day it was
//! written:
//!
//! ```text
//!   render_research_page   set_min_height(88.0)    the three method cards
//!   render_research_page   set_min_height(112.0)   the result cards
//!   render_lane_cockpit    set_min_height(96.0)    the four explanation cards
//! ```
//!
//! Three problems follow from that, and the third is the one that had already fired.
//! The number is wrong the moment any card's copy changes, and nothing errors — the row
//! simply stops being level. It is wrong at every window width except the one it was
//! measured at, because a narrower card wraps its caption to more lines. And it is a
//! claim about a *typeface*, which is the exact class this crate has a recorded trap
//! for: the bundled-font swap called in four hardcoded height reserves at once, and
//! they failed by pushing content off-screen rather than by erroring.
//!
//! The lane's four explanation cards were visibly unequal in a capture taken during
//! this pass, at the app's own default window size, with `set_min_height(96.0)` doing
//! exactly what it says.
//!
//! **The measurement is one frame late, and that is the honest cost.** A row's first
//! member has no way to know the height of a member that has not been drawn yet, so
//! within-frame equalisation would need a full sizing pass over every card — egui gives
//! no cheap way to do that for arbitrary content, and the alternative of drawing
//! everything twice doubles the work of the page's most expensive rows. Instead the
//! tallest natural height seen last frame is applied this frame. Both pages using this
//! already repaint continuously (the landing page asks for 16ms while its diagrams
//! animate), so the correction lands on the very next frame and is not perceptible; a
//! page that ever stops repainting still converges, because a changed height requests
//! one more frame explicitly.
//!
//! This also means the *first* frame a row is ever drawn is unequal, which matters only
//! to instruments: the layout inspector runs four frames per snapshot and the screenshot
//! instrument renders thirty, so both see settled heights. A test asserting equality on
//! frame zero would be asserting against the measurement rather than the layout.

use egui::{Id, Ui};

/// What one row remembers between frames.
#[derive(Clone, Copy, Default)]
struct RowState {
    /// Whether `frame` has ever been set.
    ///
    /// **Not inferable from `frame != 0`**, which is what the first version of this
    /// tried: egui's first pass number genuinely *is* zero, so a default-constructed
    /// state is indistinguishable from a state recorded on the very first frame. That
    /// version skipped its own first rollover and the measurement never landed at all.
    started: bool,
    /// The frame the accumulator is currently collecting for.
    frame: u64,
    /// The tallest member seen so far during `frame`.
    accumulating: f32,
    /// The tallest member seen during the previous frame — what callers draw at.
    settled: f32,
}

/// The height every member of this row should be drawn at.
///
/// Call once per row, before drawing any member, and pass the result to each member's
/// `set_min_height`. `id` must be stable across frames and unique to the row.
///
/// Returns `0.0` on a row's very first frame, which means "draw at your natural height"
/// — the correct answer when nothing has been measured yet.
pub fn shared_row_height(ui: &Ui, id: Id) -> f32 {
    let now = ui.ctx().cumulative_pass_nr();
    let mut state: RowState = ui.ctx().data(|d| d.get_temp(id)).unwrap_or_default();

    if !state.started || state.frame != now {
        // A new frame: whatever the previous frame accumulated is what this frame draws
        // at, and the accumulator restarts. Rolling it over here rather than at the end
        // of a row means a caller never has to signal that it has finished.
        if state.started {
            let settled = state.accumulating;
            if (settled - state.settled).abs() > 0.5 {
                // The row's height genuinely moved, so ask for one more frame. This is
                // what makes a page that has stopped animating still converge instead
                // of sitting one frame behind for as long as nobody touches it.
                ui.ctx().request_repaint();
            }
            state.settled = settled;
        }
        state.started = true;
        state.frame = now;
        state.accumulating = 0.0;
        ui.ctx().data_mut(|d| d.insert_temp(id, state));
    }
    state.settled
}

/// Records one member's natural height. Call after drawing each member of the row.
///
/// Pass the height the member actually occupied — `response.rect.height()`, or the
/// `min_rect` of whatever container drew it. Passing the height it was *asked* to draw
/// at instead would make the row's height a fixed point at whatever it first reached
/// and it could never shrink again.
pub fn observe_member_height(ui: &Ui, id: Id, height: f32) {
    let mut state: RowState = ui.ctx().data(|d| d.get_temp(id)).unwrap_or_default();
    if height > state.accumulating {
        state.accumulating = height;
        ui.ctx().data_mut(|d| d.insert_temp(id, state));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Context, Pos2, RawInput, Rect, Vec2};

    /// Drives a row of members with the given natural heights across `frames` frames,
    /// and returns the height the row was drawn at on each frame.
    fn run(natural: &[f32], frames: usize) -> Vec<f32> {
        let ctx = Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(400.0, 400.0));
        let id = Id::new("row");
        let mut seen = Vec::new();
        for _ in 0..frames {
            let mut out = ctx.run_ui(
                RawInput { screen_rect: Some(screen), ..Default::default() },
                |ui| {
                    let shared = shared_row_height(ui, id);
                    seen.push(shared);
                    for h in natural {
                        // A member draws at whichever is taller: the row's shared
                        // height, or its own content.
                        observe_member_height(ui, id, h.max(shared));
                    }
                },
            );
            out.textures_delta.clear();
        }
        seen
    }

    /// The property the literals were standing in for: after the measurement has
    /// settled, the row is as tall as its tallest member and no taller.
    #[test]
    fn a_row_settles_on_the_height_of_its_tallest_member() {
        let seen = run(&[40.0, 96.0, 62.0], 4);
        assert_eq!(seen[0], 0.0, "the first frame should draw at natural height");
        assert_eq!(*seen.last().unwrap(), 96.0, "the row did not settle on its tallest member");
    }

    /// One frame late, stated as a test so the cost is pinned rather than described.
    #[test]
    fn the_measurement_lands_on_the_second_frame() {
        let seen = run(&[40.0, 96.0], 3);
        assert_eq!(seen[0], 0.0);
        assert_eq!(seen[1], 96.0, "the measurement took more than one frame to land");
    }

    /// A row whose members are all the same height still reports that height, rather
    /// than staying at zero because nothing was ever taller than anything else.
    #[test]
    fn a_row_of_equal_members_settles_on_their_common_height() {
        assert_eq!(*run(&[50.0, 50.0, 50.0], 4).last().unwrap(), 50.0);
    }

    /// The row must be able to shrink. Observing the height a member was *asked* to
    /// draw at, rather than its natural height, would ratchet the row upward forever —
    /// which is why `observe_member_height` documents that distinction.
    #[test]
    fn a_row_can_shrink_when_its_tallest_member_gets_shorter() {
        let ctx = Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(400.0, 400.0));
        let id = Id::new("shrinking");
        let mut last = 0.0;
        // Four frames tall, then four frames short, observing NATURAL heights only.
        for frame in 0..8 {
            let natural: &[f32] = if frame < 4 { &[40.0, 96.0] } else { &[40.0, 50.0] };
            let mut out = ctx.run_ui(
                RawInput { screen_rect: Some(screen), ..Default::default() },
                |ui| {
                    last = shared_row_height(ui, id);
                    for h in natural {
                        observe_member_height(ui, id, *h);
                    }
                },
            );
            out.textures_delta.clear();
        }
        assert_eq!(last, 50.0, "the row stayed tall after its tallest member shrank");
    }

    /// Two rows on one page must not share a height, or every card on the page becomes
    /// as tall as the tallest card anywhere on it.
    #[test]
    fn two_rows_with_different_ids_settle_independently() {
        let ctx = Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(400.0, 400.0));
        let (a, b) = (Id::new("row-a"), Id::new("row-b"));
        let (mut ha, mut hb) = (0.0, 0.0);
        for _ in 0..4 {
            let mut out = ctx.run_ui(
                RawInput { screen_rect: Some(screen), ..Default::default() },
                |ui| {
                    ha = shared_row_height(ui, a);
                    observe_member_height(ui, a, 96.0);
                    hb = shared_row_height(ui, b);
                    observe_member_height(ui, b, 40.0);
                },
            );
            out.textures_delta.clear();
        }
        assert_eq!(ha, 96.0);
        assert_eq!(hb, 40.0);
        assert_ne!(ha, hb, "two rows collapsed into one shared height");
    }

    /// An empty row is legal — a page can render a row whose data yielded no members.
    #[test]
    fn a_row_with_no_members_reports_no_height_and_does_not_panic() {
        assert_eq!(*run(&[], 4).last().unwrap(), 0.0);
    }

    /// Degenerate member heights a narrow window can genuinely produce.
    #[test]
    fn zero_height_members_are_legal() {
        assert_eq!(*run(&[0.0, 0.0], 4).last().unwrap(), 0.0);
    }
}
