//! Shared forward-only and real-training workloads for Blaze.
//!
//! Compiled by both `blaze-bench` (patched `vendor/burn-blaze`) and
//! `blaze-baseline` (pristine `vendor/burn-stock`) via Cargo `[patch]`, so
//! patched and pristine arms execute identical operation graphs, datasets, and
//! training loops by construction.

pub use burn;

pub mod forward;
pub mod training;

/// Construct the default compute device for the active backend feature.
///
/// Uses Metal on Apple Silicon (`metal`, default) and falls back to Burn's
/// pure-CPU `ndarray` backend under `--no-default-features --features cpu`
/// (used by Linux GitHub Actions CI).
pub fn default_device() -> burn::prelude::Device {
    #[cfg(feature = "metal")]
    {
        burn::prelude::Device::metal(burn::prelude::DeviceKind::DefaultDevice)
    }
    #[cfg(all(not(feature = "metal"), feature = "cpu"))]
    {
        burn::prelude::Device::flex()
    }
    #[cfg(not(any(feature = "metal", feature = "cpu")))]
    {
        compile_error!("blaze-workloads: enable either `metal` or `cpu` backend feature")
    }
}
