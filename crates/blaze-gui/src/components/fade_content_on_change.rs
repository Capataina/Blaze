//! Content never snaps: when the thing a region shows CHANGES, the region fades in.
//!
//! The owner's note, near verbatim: changing the model has no animation, "the text
//! just disappears and then reappears". This is the app-wide answer: any region
//! whose content is keyed on some state calls [`changed_fade`] with that state's
//! key, gets back an eased 0..=1, and multiplies its opacity by it. On a key change
//! the value restarts from zero and eases up over a quarter second; while the key
//! holds it stays at one and costs nothing.
//!
//! Fade-in only, deliberately. A true crossfade needs the OLD content drawn one
//! more frame, which an immediate-mode UI no longer has; a dip-to-invisible then
//! ease-in reads as a transition without keeping ghosts alive. Under reduced motion
//! the fade is skipped entirely - a state change is content, not decoration, and
//! the setting's contract in this crate is that content is never withheld.

use crate::theme::design_tokens::MOTION_CHANGE_SECONDS;
use egui::Ui;
use std::hash::Hash;

/// Seconds the fade-in takes: the app's content-change tempo.
///
/// **This doc comment used to claim it "matches the cards' hover ease", and it did
/// not.** The cards eased over 0.18s while this ran at 0.24s, so a sentence asserting
/// one shared tempo sat directly above a constant that was 33% slower than the thing it
/// named. Nobody could see it, because a card hover and a page transition never happen
/// in the same glance.
///
/// The two are genuinely different tempos and should be — a hover responds to the
/// pointer, a content change settles new material — so the fix is not to make this 0.18
/// but to stop this file inventing a number at all. It reads
/// [`MOTION_CHANGE_SECONDS`], the tempo token, and the claim about sharing is now true
/// of every content change in the app rather than false about hovers.
pub const CHANGE_FADE_SECONDS: f32 = MOTION_CHANGE_SECONDS;

/// An eased 0..=1 that restarts whenever `key` changes. Multiply the region's
/// opacity by it: `ui.multiply_opacity(changed_fade(ui, "lane-content", &key, rm))`.
pub fn changed_fade(ui: &Ui, salt: &str, key: &impl Hash, reduced_motion: bool) -> f32 {
    if reduced_motion {
        return 1.0;
    }
    let id = ui.id().with(("content-change-fade", salt));
    let hashed = {
        use std::hash::Hasher;
        let mut h = std::hash::DefaultHasher::new();
        key.hash(&mut h);
        h.finish()
    };
    let now = ui.input(|i| i.time);
    let (previous, changed_at) = ui
        .ctx()
        .data(|d| d.get_temp::<(u64, f64)>(id))
        .unwrap_or((hashed, f64::NEG_INFINITY));
    let changed_at = if previous != hashed { now } else { changed_at };
    ui.ctx().data_mut(|d| d.insert_temp(id, (hashed, changed_at)));

    let t = (((now - changed_at) as f32) / CHANGE_FADE_SECONDS).clamp(0.0, 1.0);
    if t < 1.0 {
        ui.ctx().request_repaint();
    }
    // Smoothstep: arrives gently rather than linearly.
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    /// The easing's boundary behaviour, as arithmetic on the same expression.
    #[test]
    fn the_fade_starts_at_zero_on_a_change_and_settles_at_one() {
        let ease = |t: f32| {
            let t = t.clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        assert_eq!(ease(0.0), 0.0);
        assert_eq!(ease(1.0), 1.0);
        assert!(ease(0.5) > 0.4 && ease(0.5) < 0.6);
        assert!(ease(2.0) == 1.0, "past the window the fade holds at one");
    }
}
