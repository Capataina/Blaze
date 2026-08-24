//! Loads the bundled measurements file: the only source of numbers in this crate.
//!
//! The file is embedded with `include_str!`, so the binary is cwd-independent and
//! a stranger can run it from anywhere in the tree. Every number the app draws
//! traces back to one of these fields, which is what makes the "simulated from
//! measured rates" claim in the chrome checkable rather than decorative.

use serde::{Deserialize, Serialize};

/// The measurements file, verbatim. Regenerate it from bench output; never hand-edit
/// a rate without also moving its provenance stamp.
const EMBEDDED_MEASUREMENTS: &str = include_str!("../assets/measured_rates.json");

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
    pub blaze: BlazeProfile,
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
    }
}
