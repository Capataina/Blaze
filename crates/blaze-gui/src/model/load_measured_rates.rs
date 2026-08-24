//! Loads the bundled measurements file: the only source of numbers in this crate.
//!
//! The file is embedded with `include_str!`, so the binary is cwd-independent and
//! a stranger can run it from anywhere in the tree. Every number the app draws
//! traces back to one of these fields, which is what makes the "simulated from
//! measured rates" claim in the chrome checkable rather than decorative.

use serde::{Deserialize, Serialize};

/// The measurements file, verbatim. Regenerate it from bench output; never hand-edit
/// a rate without also moving its provenance stamp.
const EMBEDDED_MEASUREMENTS: &str = include_str!("../../assets/measured_rates.json");

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeasuredRates {
    pub provenance: Provenance,
    pub architectures: Vec<Architecture>,
}

/// Where the numbers came from. Carried into every headless verdict block, because
/// this repository's standing rule is that a figure without its provenance is not
/// a measurement.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Provenance {
    pub machine: String,
    pub burn_rev: String,
    pub burn_version: String,
    pub measured: String,
    pub note: String,
    /// What the noise bands are and, more importantly, what they are not. The band is
    /// measured; the particular wobble the charts draw is synthesised inside it. That
    /// distinction is the honesty contract for every jagged line in the app, so it
    /// travels with the data rather than living in a comment beside the drawing code.
    pub noise_note: String,
    /// Why an architecture's headline figure is sometimes not its fusion-worth figure.
    pub fusion_worth_note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Architecture {
    /// Stable identifier used by `--arch` and by page routing.
    pub key: String,
    /// Human label, as it appears on a card.
    pub label: String,
    /// The shape line shown beside the lane title.
    pub shape: String,
    /// How many operation blocks the plan strip draws.
    pub op_count: usize,
    /// Milliseconds per step with the framework fusing everything.
    pub stock_full_ms: f64,
    /// Milliseconds per step with fusion switched off entirely.
    pub stock_none_ms: f64,
    /// What Burn's fuse-everything rule is worth here, as a percentage, from the
    /// record's result matrix. Positive means fusing beats not fusing.
    pub fusion_worth_pct: f64,
    /// The figure the landing page's card leads with. Not always `fusion_worth_pct`:
    /// see the provenance note.
    pub headline_pct: f64,
    pub headline_verdict: String,
    /// `fusion_wins`, `intermediate` or `fusion_loses`. Explicit rather than derived
    /// from the sign, because attention and the residual MLP both lead with a negative
    /// number and they mean opposite things by it.
    pub headline_tone: String,
    /// Half the p5-p95 spread of the measured samples, per arm, as a percentage.
    pub noise_band_pct: NoiseBand,
    pub blaze: BlazeProfile,
}

/// The measured run-to-run spread of each arm. Everything that draws a jagged line
/// scales its wobble to fit inside this, which is what stops the decoration from
/// claiming more variability than the machine actually showed.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NoiseBand {
    pub stock_full: f64,
    pub stock_none: f64,
    pub blaze: f64,
}

/// The adaptive arm's measured timeline: it runs warm, then samples, then settles.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlazeProfile {
    /// Last step of the warm-up. Nothing is compared before this; no candidate is judged cold.
    pub warm_end_step: u64,
    /// The step the planner commits on.
    pub settle_step: u64,
    /// Average cost of a step while candidates are being rotated through.
    pub sampling_avg_ms: f64,
    /// The committed rate, paid for every step afterwards.
    pub settled_ms: f64,
    /// What the planner concluded, in the planner's own words.
    pub decision: String,
    /// The winning partition, in plain language.
    pub winning_cut_label: String,
    /// Operation indices the winning plan cuts before. Empty means one welded kernel.
    pub winning_cuts: Vec<usize>,
}

impl MeasuredRates {
    /// Parses the embedded file. Panics on malformed data, deliberately: a broken
    /// measurements file is a build-time mistake, and every screen in the app is
    /// downstream of it, so limping on with defaults would draw confident nonsense.
    pub fn load_embedded() -> Self {
        serde_json::from_str(EMBEDDED_MEASUREMENTS)
            .expect("bundled assets/measured_rates.json is malformed")
    }

    pub fn architecture(&self, key: &str) -> Option<&Architecture> {
        self.architectures.iter().find(|a| a.key == key)
    }

    /// The architectures in file order, for menus and the evidence matrix.
    pub fn keys(&self) -> Vec<&str> {
        self.architectures.iter().map(|a| a.key.as_str()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_embedded_file_parses_and_carries_all_four_architectures() {
        let rates = MeasuredRates::load_embedded();
        assert_eq!(rates.architectures.len(), 4);
        for key in ["attention", "mlp1025", "chain", "cnn"] {
            assert!(
                rates.architecture(key).is_some(),
                "missing architecture {key}"
            );
        }
    }

    #[test]
    fn every_architecture_carries_a_usable_timeline() {
        let rates = MeasuredRates::load_embedded();
        for arch in &rates.architectures {
            assert!(arch.stock_full_ms > 0.0, "{} has no full rate", arch.key);
            assert!(arch.stock_none_ms > 0.0, "{} has no none rate", arch.key);
            assert!(
                arch.blaze.settled_ms > 0.0,
                "{} has no settled rate",
                arch.key
            );
            assert!(
                arch.blaze.settle_step > arch.blaze.warm_end_step,
                "{} settles before it finishes warming",
                arch.key
            );
            // The planner can never do worse than the framework's own plan, because
            // the framework's plan is always one of the candidates it measures.
            let best_stock = arch.stock_full_ms.min(arch.stock_none_ms);
            assert!(
                arch.blaze.settled_ms <= best_stock + 1e-9,
                "{} settled slower than the best stock setting, which the planner cannot do",
                arch.key
            );
        }
    }

    #[test]
    fn provenance_is_present_and_non_empty() {
        let p = MeasuredRates::load_embedded().provenance;
        assert!(!p.machine.is_empty() && !p.burn_rev.is_empty() && !p.measured.is_empty());
        assert!(!p.noise_note.is_empty() && !p.fusion_worth_note.is_empty());
    }

    #[test]
    fn every_noise_band_is_a_plausible_percentage_rather_than_a_fraction() {
        // The unit is percent, and the difference matters: 0.46 read as a fraction
        // would wobble every line by 46% and the charts would be fiction. The upper
        // bound is loose on purpose; what it catches is an order-of-magnitude slip.
        for arch in &MeasuredRates::load_embedded().architectures {
            for (arm, band) in [
                ("stock_full", arch.noise_band_pct.stock_full),
                ("stock_none", arch.noise_band_pct.stock_none),
                ("blaze", arch.noise_band_pct.blaze),
            ] {
                assert!(
                    (0.0..=10.0).contains(&band),
                    "{}'s {arm} band is {band}%, which is not a p5-p95 half-spread",
                    arch.key
                );
            }
        }
    }

    #[test]
    fn the_bands_the_record_measured_per_arm_are_carried_per_arm() {
        // Attention is the one architecture whose gate table records a separate band
        // for each of the three plans, so it is the one that proves the field is
        // per-arm rather than a single number copied three times.
        let rates = MeasuredRates::load_embedded();
        let a = rates.architecture("attention").unwrap();
        assert_eq!(a.noise_band_pct.stock_full, 0.56, "mask0's band");
        assert_eq!(a.noise_band_pct.stock_none, 0.37, "the unfused endpoint's band");
        assert_eq!(a.noise_band_pct.blaze, 0.46, "mask48's band");
    }

    #[test]
    fn every_headline_tone_is_one_the_page_knows_how_to_colour() {
        for arch in &MeasuredRates::load_embedded().architectures {
            assert!(
                ["fusion_wins", "intermediate", "fusion_loses"].contains(&arch.headline_tone.as_str()),
                "{} carries an unknown tone {:?}",
                arch.key,
                arch.headline_tone
            );
            assert!(!arch.headline_verdict.is_empty(), "{} has no verdict", arch.key);
        }
    }

    #[test]
    fn the_fusion_worth_figures_are_the_records_own_result_matrix() {
        // The spread across three orders of magnitude is the landing page's whole
        // argument. If the data file ever loses it, the argument goes with it.
        let rates = MeasuredRates::load_embedded();
        for (key, want) in [
            ("chain", 1411.0),
            ("cnn", 141.0),
            ("attention", 4.0),
            ("mlp1025", -19.0),
        ] {
            assert_eq!(
                rates.architecture(key).unwrap().fusion_worth_pct,
                want,
                "{key} disagrees with the root record's result matrix"
            );
        }
    }
}
