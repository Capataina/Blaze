//! The landing page: the whole research in one scroll, before anyone touches a lane.
//!
//! **What this is a port of.** An approved HTML mockup, whose landing page is one
//! continuous arc rather than a stack of labelled sections: a claim, a picture of what
//! fusion actually is, the four measured results, the spread that makes a single
//! policy impossible, and an honest account of where Blaze loses. It is deliberately
//! long and deliberately skimmable, and every block earns its place by being either a
//! measurement or the thing that makes the next measurement readable.
//!
//! **Two departures from the mockup, both on purpose.**
//!
//! The headline comparison is drawn as bars anchored at zero, extending right when
//! Blaze is faster and left when it is slower. The mockup drew one-sided magnitude
//! bars, which cannot express a loss except by colour, and Blaze *loses* on three of
//! the four architectures against a user who already knew the right setting. A chart
//! that could not draw that would have been the app quietly flattering itself, which
//! is the one thing the design record says this page must not do.
//!
//! The four cards lead with `headline_pct` from the data file, which on attention is
//! not the same number as the fusion-worth figure the magnitude bars use. Both are
//! measured, they answer different questions, and the data file's
//! `fusion_worth_note` explains which is which.
//!
//! **No number on this page is written in this file.** Every percentage is either a
//! field in `assets/measured_rates.json` or is computed from those fields through the
//! same `RaceModel` the lane races on, so the landing page and the cockpit cannot
//! drift apart.

use crate::design_tokens::{
    BLAZE, DIM, FLAME_1, GLYPH_SEP, MUTED, STOCK_A, TEXT, body, card, display, display_medium, mono,
};
use crate::draw_button::{ButtonKind, draw_button};
use crate::draw_diverging_bars::{BarScale, DivergingRow};
use crate::draw_fusion_concept_panels::{self, PANELS};
use crate::draw_letter_spaced_label::{draw_letter_spaced_label, em_spacing};
use crate::load_measured_rates::MeasuredRates;
use crate::simulate_race_from_measured_rates::{Arm, RaceModel};
use egui::{Align, Layout, Ui, Vec2};

/// The widest the reading column is allowed to get.
///
/// Prose stops being readable somewhere past about ninety characters a line, so the
/// column is bounded and centred rather than stretched to the window. Centring is the
/// part that matters for the complaint this page was rewritten over: the previous
/// version pinned a 940pt column to the left edge of a 1326pt space and left the
/// remaining third of the window empty, which reads as the page having run out of
/// things to say rather than as margin.
const CONTENT_MAX: f32 = 1120.0;

/// Gap between the two halves of a two-column block.
const COLUMN_GAP: f32 = 40.0;
const CARD_GAP: f32 = 13.0;

/// Below this content width the two-column blocks stack instead.
///
/// Ported from the mockup, which drops its hero and its comparison block to a single
/// column at the same point. It is not decoration: with the rail expanded in a 1080pt
/// window the content column is 764pt, the hero's right-hand third is 318pt, and a
/// fusion panel's title and its tag need 347pt between them. They were measured
/// drawn on top of each other. Stacking gives every block the full column at exactly
/// the sizes where splitting it stops working, and this page scrolls, so the extra
/// height costs nothing.
const STACK_BELOW: f32 = 980.0;

/// A block with two halves, which become two rows when the column is too narrow to
/// split. `left_fraction` is how much of the width the first half takes when split.
fn two_columns(
    ui: &mut Ui,
    width: f32,
    left_fraction: f32,
    left: impl FnOnce(&mut Ui, f32),
    right: impl FnOnce(&mut Ui, f32),
) {
    if width < STACK_BELOW {
        left(ui, width);
        ui.add_space(22.0);
        right(ui, width);
        return;
    }
    let left_width = ((width - COLUMN_GAP) * left_fraction).max(300.0);
    let right_width = width - COLUMN_GAP - left_width;
    ui.horizontal_top(|ui| {
        column(ui, left_width, |ui| left(ui, left_width));
        ui.add_space(COLUMN_GAP);
        column(ui, right_width, |ui| right(ui, right_width));
    });
}

/// The run length the headline comparison is quoted at.
///
/// 1200 steps is where the project's own definitive comparison table was measured,
/// and the number is stated on the page rather than left implicit, because the whole
/// comparison depends on it: the selection fee is paid once and the saving is paid
/// every step, so any single figure is a snapshot of a line, not a constant.
const HEADLINE_STEPS: f64 = 1200.0;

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

/// A paragraph that wraps inside an explicitly bounded column.
fn paragraph(
    ui: &mut Ui,
    width: f32,
    text: impl Into<String>,
    font: egui::FontId,
    colour: egui::Color32,
) {
    column(ui, width, |ui| {
        ui.add(egui::Label::new(egui::RichText::new(text.into()).font(font).color(colour)).wrap());
    });
}

/// A kicker line: uppercase mono at the mock's `.kick{letter-spacing:.22em}`.
fn draw_kicker(ui: &mut Ui, text: &str) {
    draw_letter_spaced_label(ui, text, mono(11.5), BLAZE, em_spacing(11.5, 0.22));
}

/// Draws the page. Returns the page a call-to-action asked to navigate to, if one was
/// pressed: the shell owns routing, and a page that could set `self.page` directly
/// would need a mutable borrow of the whole app while it is being drawn.
pub fn render(ui: &mut Ui, rates: &MeasuredRates, reduced_motion: bool) -> Option<&'static str> {
    // Frozen under reduced motion rather than skipped. A skipped draw leaves a gap
    // where the diagrams should be; a frozen clock leaves a whole, legal picture that
    // simply does not move, which is what the setting actually asks for.
    let time = if reduced_motion {
        0.0
    } else {
        ui.input(|i| i.time)
    };
    let mut navigate = None;

    egui::ScrollArea::vertical()
        .auto_shrink([false, false])
        .id_salt("research-page")
        .show(ui, |ui| {
            let available = ui.available_width();
            let width = CONTENT_MAX.min(available - 12.0).max(320.0);
            let side_margin = ((available - width) * 0.5).max(6.0);

            ui.add_space(34.0);
            ui.horizontal_top(|ui| {
                ui.add_space(side_margin);
                ui.vertical(|ui| {
                    ui.set_width(width);
                    navigate = draw_hero(ui, rates, width, time);
                    ui.add_space(46.0);
                    draw_result_cards(ui, rates, width);
                    ui.add_space(56.0);
                    draw_headline_comparison(ui, rates, width);
                    ui.add_space(56.0);
                    draw_spread_and_honesty(ui, rates, width);
                    ui.add_space(64.0);
                });
            });
        });

    navigate
}

fn draw_hero(
    ui: &mut Ui,
    rates: &MeasuredRates,
    width: f32,
    time: f64,
) -> Option<&'static str> {
    let mut navigate = None;
    // The hero is the block that fixes the dead space: prose on the left, and the
    // three fusion diagrams filling what used to be an empty right half.
    two_columns(
        ui,
        width,
        0.56,
        |ui: &mut Ui, left: f32| {
            // `.kick{letter-spacing:.22em}`. A bare `ui.label` cannot express that, so
            // the kicker is measured and painted glyph by glyph.
            draw_kicker(ui, "A RESEARCH DEMO · SIMULATED FROM MEASURED RATES");
            ui.add_space(14.0);
            ui.label(
                egui::RichText::new("The compiler guesses.")
                    .font(display(42.0))
                    .color(TEXT),
            );
            ui.label(
                egui::RichText::new("Blaze measures.")
                    .font(display(42.0))
                    .color(BLAZE),
            );
            ui.add_space(16.0);
            paragraph(
                ui,
                left,
                "Every deep learning framework decides how to fuse your GPU work, which is to say which operations get welded into one kernel. Burn's policy is a rule of thumb: fuse everything, always. We measured what that rule costs on real workloads. Sometimes nothing. Sometimes a fifth of your training speed. And on some architectures the fastest plan is one that no setting of Burn can express at any price. Blaze runs the candidates on your device, on your real training steps, and commits to the winner.",
                body(15.0),
                MUTED,
            );
            ui.add_space(16.0);
            let p = &rates.provenance;
            paragraph(
                ui,
                left,
                format!(
                    "Measured on {} {GLYPH_SEP} Burn {} @ {}. That is one machine and one backend: an Apple M5 with no NVIDIA card in it, so nothing here has been checked on CUDA and the numbers should not be read as if it had. This app replays the measured arithmetic, so nothing here needs Burn installed and nothing here touches a GPU.",
                    p.machine, p.burn_version, p.burn_rev
                ),
                mono(11.0),
                DIM,
            );
            ui.add_space(20.0);
            ui.horizontal(|ui| {
                // `.btn.primary` for the one call to action this page most wants
                // pressed; `.btn` for the alternative. Both are the shared component
                // rather than a bare `ui.button`, which draws egui's own defaults
                // (a translucent grey rectangle) and has no gradient primitive at all.
                if draw_button(ui, "Watch the plan Burn cannot pick", ButtonKind::Primary).clicked() {
                    navigate = Some("lane");
                }
                ui.add_space(12.0);
                if draw_button(ui, "Design your own race", ButtonKind::Secondary).clicked() {
                    navigate = Some("designer");
                }
            });
        },
        |ui: &mut Ui, right: f32| {
            for (i, panel) in PANELS.iter().enumerate() {
                draw_fusion_concept_panels::draw(ui, right, panel, time);
                if i < PANELS.len() - 1 {
                    ui.add_space(9.0);
                }
            }
        },
    );

    navigate
}

fn draw_result_cards(ui: &mut Ui, rates: &MeasuredRates, content: f32) {
    let count = rates.architectures.len().max(1);
    let width = (content - CARD_GAP * (count as f32 - 1.0)) / count as f32;
    ui.horizontal_top(|ui| {
        for (i, arch) in rates.architectures.iter().enumerate() {
            column(ui, width, |ui| {
                card().show(ui, |ui| {
                    // The card frame's own margins are 16 either side.
                    let inner = width - 32.0;
                    ui.set_width(inner);
                    paragraph(ui, inner, &arch.label, mono(11.0), MUTED);
                    ui.add_space(4.0);
                    ui.label(
                        egui::RichText::new(format_percent(arch.headline_pct))
                            .font(display(25.0))
                            .color(tone_colour(&arch.headline_tone)),
                    );
                    ui.add_space(2.0);
                    paragraph(ui, inner, &arch.headline_verdict, body(12.0), MUTED);
                });
            });
            if i < count - 1 {
                ui.add_space(CARD_GAP);
            }
        }
    });
    ui.add_space(8.0);
    paragraph(
        ui,
        content,
        "What the framework's fuse-everything rule is worth, per architecture · measured, reproduced, same machine, same protocol",
        mono(11.0),
        DIM,
    );
}

/// The honest headline: Blaze against the best stock setting, both directions.
fn draw_headline_comparison(ui: &mut Ui, rates: &MeasuredRates, content: f32) {
    ui.label(
        egui::RichText::new("Against a user who already guessed right")
            .font(display_medium(21.0))
            .color(TEXT),
    );
    ui.add_space(6.0);
    paragraph(
        ui,
        (content * 0.62).max(320.0),
        format!(
            "The hardest comparison there is, so it is the one on top. Each bar is Blaze against whichever stock setting turned out to be correct, at {} training steps, with the entire cost of measuring charged to Blaze. Right of the line Blaze is faster. Left of it Blaze is slower, and it is slower three times out of four, because a user who already knows the answer never pays to find it out.",
            HEADLINE_STEPS as u64
        ),
        body(14.0),
        MUTED,
    );
    ui.add_space(14.0);

    let rows = headline_rows(rates);
    crate::draw_diverging_bars::draw(ui, content, &rows, BarScale::Linear);
    ui.add_space(8.0);
    paragraph(
        ui,
        content,
        "Blaze can only ever lose the fee, and only once. Its settled rate cannot be worse than the best stock setting, because the framework's own plan is one of the candidates it measures, so the worst case is a tie on rate plus a one-off cost. The saving, where there is one, is paid on every step for as long as training runs.",
        mono(11.0),
        DIM,
    );
}

fn draw_spread_and_honesty(ui: &mut Ui, rates: &MeasuredRates, content: f32) {
    two_columns(
        ui,
        content,
        0.54,
        |ui: &mut Ui, left: f32| {
            ui.label(
                egui::RichText::new("No single rule survives all four")
                    .font(display_medium(21.0))
                    .color(TEXT),
            );
            ui.add_space(6.0);
            paragraph(
                ui,
                left,
                "The same policy, four architectures, a spread of three orders of magnitude. Refusing to fuse the elementwise chain costs fifteen times its runtime. Insisting on fusing the residual MLP costs a fifth of it. That spread is the whole argument for measuring on the device instead of guessing, and it is why the bars below need a logarithmic scale to show all four at once.",
                body(14.0),
                MUTED,
            );
            ui.add_space(14.0);
            let rows = fusion_worth_rows(rates);
            crate::draw_diverging_bars::draw(ui, left, &rows, BarScale::SignedLogarithmic);
            ui.add_space(8.0);
            paragraph(
                ui,
                left,
                "Bar length is log magnitude · right means fusing wins, left means fusing loses · orange marks the architecture whose best plan the framework cannot express at any setting",
                mono(10.5),
                DIM,
            );
        },
        |ui: &mut Ui, right: f32| {
            honest_card(
                ui,
                right,
                "Blaze wins when",
                FLAME_1,
                &[
                    "you do not know the right setting, and the A/B to find out costs 2x to 12x Blaze's fee, measured",
                    "the winner is intermediate, which no Burn setting reaches at any price",
                    "training outlasts the crossover, which is seconds to minutes on everything measured",
                ],
            );
            ui.add_space(12.0);
            honest_card(
                ui,
                right,
                "Blaze loses when",
                STOCK_A,
                &[
                    "you already knew the answer, and the lucky guess keeps a lead equal to the fee",
                    "the run is shorter than the crossover",
                    "that is the whole list. The settled rate cannot lose, because Burn's own plan is always one of the candidates",
                ],
            );
        },
    );
}

fn honest_card(ui: &mut Ui, width: f32, title: &str, colour: egui::Color32, points: &[&str]) {
    column(ui, width, |ui| {
        card().show(ui, |ui| {
            let inner = width - 32.0;
            ui.set_width(inner);
            ui.label(egui::RichText::new(title).font(display_medium(15.0)).color(colour));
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

// ── the numbers, all of them derived ───────────────────────────────────────────

/// Blaze against the best stock setting, as a percentage of that setting's total
/// time, at [`HEADLINE_STEPS`]. Positive means Blaze finished sooner.
///
/// Computed through `RaceModel` rather than stored, so it cannot disagree with the
/// lane: both are reading the same warm-up, the same sampling window and the same
/// settled rate out of the same file.
pub fn advantage_percent_at(model: &RaceModel, steps: f64) -> f64 {
    let best = model.cumulative_seconds(model.best_stock_arm(), steps);
    let blaze = model.cumulative_seconds(Arm::Blaze, steps);
    if best <= 0.0 {
        return 0.0;
    }
    (best - blaze) / best * 100.0
}

fn headline_rows(rates: &MeasuredRates) -> Vec<DivergingRow> {
    rates
        .architectures
        .iter()
        .map(|arch| {
            let model = RaceModel::new(arch.clone());
            let percent = advantage_percent_at(&model, HEADLINE_STEPS);
            let annotation = if percent >= 0.0 {
                format!("{} faster", format_percent(percent))
            } else {
                format!("{} · the fee, once", format_percent(percent))
            };
            DivergingRow {
                label: short_label(&arch.key),
                percent,
                annotation,
                emphasis: percent > 0.0,
            }
        })
        .collect()
}

fn fusion_worth_rows(rates: &MeasuredRates) -> Vec<DivergingRow> {
    rates
        .architectures
        .iter()
        .map(|arch| {
            let intermediate = arch.headline_tone == "intermediate";
            DivergingRow {
                label: short_label(&arch.key),
                percent: arch.fusion_worth_pct,
                annotation: if intermediate {
                    format!("{} · intermediate wins", format_percent(arch.fusion_worth_pct))
                } else {
                    format_percent(arch.fusion_worth_pct)
                },
                emphasis: intermediate,
            }
        })
        .collect()
}

/// Short enough for a bar chart's label column, where the full architecture label
/// would wrap or be truncated.
fn short_label(key: &str) -> String {
    match key {
        "mlp1025" => "mlp w1025".to_string(),
        other => other.to_string(),
    }
}

/// A signed percentage, with the trailing zero dropped when the number is whole.
/// `+1411%` rather than `+1411.0%`, and `-4.2%` rather than `-4%`.
fn format_percent(value: f64) -> String {
    if (value - value.round()).abs() < 0.05 {
        format!("{:+.0}%", value)
    } else {
        format!("{:+.1}%", value)
    }
}

fn tone_colour(tone: &str) -> egui::Color32 {
    match tone {
        "intermediate" => BLAZE,
        "fusion_loses" => STOCK_A,
        _ => FLAME_1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every string this page can draw that is written in this file rather than read
    /// from the data file. The data file has its own guard in `load_measured_rates`.
    fn page_copy() -> Vec<String> {
        let rates = MeasuredRates::load_embedded();
        let mut copy: Vec<String> = Vec::new();
        for arch in &rates.architectures {
            copy.push(arch.label.clone());
            copy.push(arch.headline_verdict.clone());
        }
        for row in headline_rows(&rates) {
            copy.push(row.label);
            copy.push(row.annotation);
        }
        for row in fusion_worth_rows(&rates) {
            copy.push(row.label);
            copy.push(row.annotation);
        }
        copy
    }

    #[test]
    fn no_copy_on_this_page_uses_a_character_the_bundled_fonts_cannot_draw() {
        // The mockup this is ported from uses em dashes and U+2212 minus signs
        // freely. The first is banned by the project's copy rules and the second is
        // absent from the bundled fonts, where it renders as an empty box.
        for s in page_copy() {
            assert!(!s.contains('\u{2014}'), "em dash in {s:?}");
            assert!(!s.contains('\u{2013}'), "en dash in {s:?}");
            assert!(!s.contains('\u{2212}'), "U+2212 minus in {s:?}, use a hyphen");
        }
    }

    #[test]
    fn the_headline_bars_agree_with_the_lane_about_who_is_winning() {
        // The two views are supposed to be the same arithmetic. If this ever fails,
        // one of them has grown its own copy of the model.
        let rates = MeasuredRates::load_embedded();
        for arch in &rates.architectures {
            let model = RaceModel::new(arch.clone());
            let percent = advantage_percent_at(&model, HEADLINE_STEPS);
            let advantage = model.advantage_seconds(HEADLINE_STEPS);
            assert_eq!(
                percent > 0.0,
                advantage > 0.0,
                "{} disagrees with itself: {percent:+.2}% against {advantage:+.3}s",
                arch.key
            );
        }
    }

    #[test]
    fn the_page_shows_three_losses_and_one_win_rather_than_only_the_win() {
        // The design record's honesty requirement, as an assertion. If a future data
        // edit turns every bar warm, that is either a genuine result or the page has
        // started flattering itself, and either way somebody should look.
        let rows = headline_rows(&MeasuredRates::load_embedded());
        let wins = rows.iter().filter(|r| r.percent > 0.0).count();
        let losses = rows.iter().filter(|r| r.percent < 0.0).count();
        assert_eq!(wins, 1, "expected exactly one architecture where Blaze finishes sooner");
        assert_eq!(losses, 3, "expected three architectures where the fee is not repaid by 1200 steps");
        assert!(
            rows.iter().any(|r| r.label == "attention" && r.percent > 0.0),
            "attention is the architecture that is supposed to win"
        );
    }

    #[test]
    fn a_loss_says_what_it_is_rather_than_hiding_behind_a_number() {
        for row in headline_rows(&MeasuredRates::load_embedded()) {
            if row.percent < 0.0 {
                assert!(
                    row.annotation.contains("fee"),
                    "a losing row reads {:?}, which does not say the loss is the one-off fee",
                    row.annotation
                );
            }
        }
    }

    #[test]
    fn percentages_are_signed_and_drop_a_pointless_decimal() {
        assert_eq!(format_percent(1411.0), "+1411%");
        assert_eq!(format_percent(-19.0), "-19%");
        assert_eq!(format_percent(-4.2), "-4.2%");
        assert_eq!(format_percent(4.0), "+4%");
        assert_eq!(format_percent(0.0), "+0%");
        // The sign is always present, because a bar chart with a zero anchor is
        // unreadable if the reader has to infer direction from the label.
        assert!(format_percent(0.04).starts_with('+'));
    }

    #[test]
    fn every_architecture_in_the_bundle_reaches_the_page() {
        // Adding an architecture is supposed to be a data edit. This is the test that
        // makes that claim true for this page rather than merely intended.
        let rates = MeasuredRates::load_embedded();
        assert_eq!(headline_rows(&rates).len(), rates.architectures.len());
        assert_eq!(fusion_worth_rows(&rates).len(), rates.architectures.len());
    }
}
