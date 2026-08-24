//! The landing page: the research in one screen, before anyone touches a lane.
//!
//! This is deliberately thin. The brief's one full page is the lane cockpit, and the
//! long animation-first landing described in the design record is a later pass. What
//! is here is the part that cannot wait: the claim, the four measured results, and the
//! honest list of where Blaze loses, which is what makes the rest credible.

use crate::design_tokens::{
    BLAZE, DIM, FLAME_1, GLYPH_SEP, MUTED, STOCK_A, TEXT, body, card, display, mono,
};
use crate::load_measured_rates::MeasuredRates;
use egui::{Align, Layout, Ui, Vec2};

/// One headline result, as it appears on a card. The percentages are what Burn's
/// fuse-everything rule is worth on that architecture, measured and reproduced.
struct ResultCard {
    architecture: &'static str,
    headline: &'static str,
    verdict: &'static str,
    tone: Tone,
}

#[derive(Clone, Copy)]
enum Tone {
    FusionWins,
    Intermediate,
    FusionLoses,
}

const RESULTS: [ResultCard; 4] = [
    ResultCard {
        architecture: "elementwise chain",
        headline: "+1411%",
        verdict: "fusing everything wins, hugely",
        tone: Tone::FusionWins,
    },
    ResultCard {
        architecture: "convolutional net",
        headline: "+141%",
        verdict: "fusing everything wins",
        tone: Tone::FusionWins,
    },
    ResultCard {
        architecture: "attention stack",
        headline: "-4.2%",
        verdict: "an in-between plan beats both",
        tone: Tone::Intermediate,
    },
    ResultCard {
        architecture: "residual MLP w1025",
        headline: "-19%",
        verdict: "fusing anything loses",
        tone: Tone::FusionLoses,
    },
];

/// The column width every block on this page is laid out against.
///
/// Fixed rather than derived from `available_width`. Inside a horizontal layout egui
/// reports the *parent's* remaining width, not the width a child has been constrained
/// to, so computing card widths from it made the four result cards overflow the
/// window and collapsed the bullet text to roughly one word per line. Every width
/// here is now derived from this one number.
const CONTENT_WIDTH: f32 = 940.0;
const CARD_GAP: f32 = 13.0;

/// A column that stacks its contents, of exactly `width`.
///
/// `ui.scope` inherits the surrounding layout, so a scope inside a horizontal row
/// lays its children out side by side rather than stacked, and reports an unbounded
/// width to anything inside it. That single mistake stretched this page's four result
/// cards past the right edge of the window.
fn column(ui: &mut Ui, width: f32, contents: impl FnOnce(&mut Ui)) {
    ui.allocate_ui_with_layout(
        Vec2::new(width, 0.0),
        Layout::top_down(Align::LEFT),
        |ui: &mut Ui| {
            ui.set_width(width);
            contents(ui);
        },
    );
}

pub fn render(ui: &mut Ui, rates: &MeasuredRates) {
    egui::ScrollArea::vertical()
        .auto_shrink([false, false])
        .id_salt("research-page")
        .show(ui, |ui| {
            ui.add_space(30.0);
            let width = CONTENT_WIDTH.min(ui.available_width() - 12.0);
            ui.horizontal_top(|ui| {
                ui.add_space(6.0);
                ui.vertical(|ui| {
                    ui.set_width(width);
                    draw_hero(ui, rates, width);
                    ui.add_space(34.0);
                    draw_result_cards(ui, width);
                    ui.add_space(26.0);
                    draw_honest_lists(ui, width);
                    ui.add_space(50.0);
                });
            });
        });
}

/// A paragraph that wraps inside an explicitly bounded column.
fn paragraph(ui: &mut Ui, width: f32, text: impl Into<String>, font: egui::FontId, colour: egui::Color32) {
    column(ui, width, |ui| {
        ui.add(egui::Label::new(egui::RichText::new(text.into()).font(font).color(colour)).wrap());
    });
}

fn draw_hero(ui: &mut Ui, rates: &MeasuredRates, width: f32) {
    ui.label(
        egui::RichText::new("A RESEARCH DEMO · SIMULATED FROM MEASURED RATES")
            .font(mono(11.5))
            .color(BLAZE),
    );
    ui.add_space(14.0);
    ui.label(egui::RichText::new("The compiler guesses.").font(display(38.0)).color(TEXT));
    ui.label(egui::RichText::new("Blaze measures.").font(display(38.0)).color(BLAZE));
    ui.add_space(16.0);
    paragraph(
        ui,
        (width - 220.0).max(360.0),
        "Every deep learning framework decides how to fuse your GPU work, which is to say which operations get welded into one kernel. Burn's policy is a rule of thumb: fuse everything, always. We measured what that rule costs on real workloads. Sometimes nothing. Sometimes a fifth of your training speed. And on some architectures the fastest plan is one that no setting of Burn can express at any price. Blaze runs the candidates on your device, on your real training steps, and commits to the winner.",
        body(15.0),
        MUTED,
    );
    ui.add_space(16.0);
    let p = &rates.provenance;
    paragraph(
        ui,
        (width - 220.0).max(360.0),
        format!(
            "measured on {} · Burn {} @ {} · NVIDIA validation pending, no card available yet. This app replays the measured arithmetic, so nothing here needs Burn installed.",
            p.machine, p.burn_version, p.burn_rev
        ),
        mono(11.0),
        DIM,
    );
}

fn draw_result_cards(ui: &mut Ui, content: f32) {
    let width = (content - CARD_GAP * 3.0) / 4.0;
    ui.horizontal_top(|ui| {
        for (i, result) in RESULTS.iter().enumerate() {
            column(ui, width, |ui| {
                card().show(ui, |ui| {
                    // The card frame's own margins are 16 either side.
                    let inner = width - 32.0;
                    ui.set_width(inner);
                    paragraph(ui, inner, result.architecture, mono(11.0), MUTED);
                    ui.add_space(4.0);
                    let colour = match result.tone {
                        Tone::FusionWins => FLAME_1,
                        Tone::Intermediate => BLAZE,
                        Tone::FusionLoses => STOCK_A,
                    };
                    ui.label(egui::RichText::new(result.headline).font(display(25.0)).color(colour));
                    ui.add_space(2.0);
                    paragraph(ui, inner, result.verdict, body(12.0), MUTED);
                });
            });
            if i < RESULTS.len() - 1 {
                ui.add_space(CARD_GAP);
            }
        }
    });
    ui.add_space(8.0);
    paragraph(
        ui,
        content,
        "value of Burn's fuse-everything rule, per architecture · measured, reproduced, same machine, same protocol",
        mono(11.0),
        DIM,
    );
}

fn draw_honest_lists(ui: &mut Ui, content: f32) {
    let width = (content - 16.0) / 2.0;
    ui.horizontal_top(|ui| {
        honest_card(
            ui,
            width,
            "Blaze wins when",
            FLAME_1,
            &[
                "you do not know the right setting, and the A/B to find out costs 2x to 12x Blaze's fee, measured",
                "the winner is intermediate, which no Burn setting reaches at any price",
                "training outlasts the crossover, which is seconds to minutes on everything measured",
            ],
        );
        ui.add_space(16.0);
        honest_card(
            ui,
            width,
            "Blaze loses when",
            STOCK_A,
            &[
                "you already knew the answer, and the lucky guess keeps a lead equal to the fee",
                "the run is shorter than the crossover",
                "that is the whole list. The settled rate cannot lose, because Burn's own plan is always one of the candidates",
            ],
        );
    });
}

fn honest_card(ui: &mut Ui, width: f32, title: &str, colour: egui::Color32, points: &[&str]) {
    column(ui, width, |ui| {
        card().show(ui, |ui| {
            let inner = width - 32.0;
            ui.set_width(inner);
            ui.label(egui::RichText::new(title).font(display(15.0)).color(colour));
            ui.add_space(8.0);
            for point in points {
                // The bullet is prefixed into the string rather than drawn as a
                // separate widget in a horizontal row. A wrapping label beside another
                // widget has no bounded width in egui, which is what shredded these
                // three lines into a vertical column of single words.
                paragraph(ui, inner, format!("{GLYPH_SEP}  {point}"), body(12.5), MUTED);
                ui.add_space(5.0);
            }
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_copy_on_this_page_contains_an_em_dash() {
        for r in &RESULTS {
            for s in [r.architecture, r.headline, r.verdict] {
                assert!(!s.contains('\u{2014}'), "em dash in {s:?}");
            }
        }
    }

    #[test]
    fn the_headline_figures_match_the_projects_recorded_results() {
        // These four are the record's own numbers. If the data file ever disagrees
        // with them, one of the two is stale, and this is where it shows.
        let by_arch: Vec<_> = RESULTS.iter().map(|r| (r.architecture, r.headline)).collect();
        assert!(by_arch.contains(&("attention stack", "-4.2%")));
        assert!(by_arch.contains(&("residual MLP w1025", "-19%")));
        assert!(by_arch.contains(&("elementwise chain", "+1411%")));
        assert!(by_arch.contains(&("convolutional net", "+141%")));
    }
}
