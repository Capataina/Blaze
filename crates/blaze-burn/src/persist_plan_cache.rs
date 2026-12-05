//! Contract-guarded on-disk plan cache (`.blaze/plans.json`).
//!
//! Persists settled adaptive fusion plans alongside their [`ValidityContract`]
//! and exact [`EquivalenceVerdict`] so process restarts reuse a verified winner
//! in zero selection steps whenever shape, device, Burn revision, and planner
//! source fingerprint still match.
//!
//! All JSON serialisation lives here rather than in `blaze-core`, keeping
//! `blaze-core` strictly zero-dependency at runtime while still delegating
//! every reuse decision to [`blaze_core::guard::check`].

use blaze_core::EquivalenceVerdict;
use blaze_core::enumerate_partition_space::PlanControl;
use blaze_core::guard::{
    BreakReason, ContractCheck, DeviceIdentity, ValidityContract, WorkloadShape, check,
};
use serde::{Deserialize, Serialize};
use std::fs::OpenOptions;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Default workspace-relative path for persisted plans.
pub const DEFAULT_CACHE_PATH: &str = ".blaze/plans.json";

/// Pinned upstream Burn revision this Blaze build targets.
pub const BURN_FRAMEWORK_REVISION: &str = "2c06be351006851d42fdb6df16b976f4a82d9747";

/// Blaze planner revision + build-time source/patch fingerprint embedded in every contract.
pub const BLAZE_PLANNER_REVISION: &str = concat!(
    "blaze-burn-",
    env!("CARGO_PKG_VERSION"),
    "-",
    env!("BLAZE_PLANNER_FINGERPRINT")
);

/// Current on-disk schema version. Bumping this forces a clean cold re-select.
const CACHE_SCHEMA_VERSION: u32 = 2;

/// Configuration for on-disk plan caching, resolved from `burn.toml`.
#[derive(Debug, Clone)]
pub struct PlanCacheConfig {
    pub enabled: bool,
    pub path: PathBuf,
}

impl Default for PlanCacheConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            path: PathBuf::from(DEFAULT_CACHE_PATH),
        }
    }
}

/// Caller-provided identity binding a run to a [`ValidityContract`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimeContractBinding {
    /// Logical workload identifier (e.g. `"forward:mlp"`, `"train:llama_mini"`).
    pub workload_key: String,
    pub shape: WorkloadShape,
    pub device: DeviceIdentity,
}

impl RuntimeContractBinding {
    pub fn into_contract(
        &self,
        recheck_after_steps: Option<u64>,
        selection_cost: Duration,
    ) -> ValidityContract {
        ValidityContract {
            shape: self.shape.clone(),
            device: self.device.clone(),
            framework_revision: BURN_FRAMEWORK_REVISION.to_string(),
            planner_revision: BLAZE_PLANNER_REVISION.to_string(),
            steps_since_selection: 0,
            recheck_after_steps,
            selection_cost,
        }
    }
}

/// Serialisable mirror of [`PlanControl`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CachedPlanControl {
    FullFusion,
    VetoMerges { cuts: Vec<u32> },
    DisableFusion,
}

impl CachedPlanControl {
    pub fn from_control(control: &PlanControl) -> Self {
        match control {
            PlanControl::VetoMerges(cuts) if cuts.is_empty() => Self::FullFusion,
            PlanControl::VetoMerges(cuts) => Self::VetoMerges { cuts: cuts.clone() },
            PlanControl::DisableFusion => Self::DisableFusion,
        }
    }

    pub fn to_control(&self) -> PlanControl {
        match self {
            Self::FullFusion => PlanControl::VetoMerges(Vec::new()),
            Self::VetoMerges { cuts } => PlanControl::VetoMerges(cuts.clone()),
            Self::DisableFusion => PlanControl::DisableFusion,
        }
    }
}

/// Exact verified equivalence standing persisted alongside a cached winner.
///
/// Only acceptable, demonstrably distinct verdicts are expressible here so an
/// inconclusive or diverging plan can never be serialised as verified.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CachedEquivalenceVerdict {
    /// Baseline (Burn default) settled vacuously.
    Vacuous,
    /// Verified bit-identical across observably distinct execution plans.
    BitIdentical,
    /// Verified within f32 rounding across observably distinct execution plans.
    WithinRounding { worst_relative: f64 },
}

impl CachedEquivalenceVerdict {
    pub fn from_verified(verdict: &EquivalenceVerdict) -> Option<Self> {
        match verdict {
            EquivalenceVerdict::BitIdentical => Some(Self::BitIdentical),
            EquivalenceVerdict::WithinRounding { worst_relative } => Some(Self::WithinRounding {
                worst_relative: *worst_relative,
            }),
            EquivalenceVerdict::Diverged { .. } | EquivalenceVerdict::Broken(_) => None,
        }
    }
}

/// Serialisable mirror of [`ValidityContract`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredContract {
    pub shape_dims: Vec<usize>,
    pub shape_dtype: String,
    pub backend: String,
    pub device: String,
    pub framework_revision: String,
    pub planner_revision: String,
    pub recheck_after_steps: Option<u64>,
    pub selection_cost_ms: u64,
}

impl StoredContract {
    pub fn from_validity(c: &ValidityContract) -> Self {
        Self {
            shape_dims: c.shape.dims.clone(),
            shape_dtype: c.shape.dtype.clone(),
            backend: c.device.backend.clone(),
            device: c.device.device.clone(),
            framework_revision: c.framework_revision.clone(),
            planner_revision: c.planner_revision.clone(),
            recheck_after_steps: c.recheck_after_steps,
            selection_cost_ms: c.selection_cost.as_millis() as u64,
        }
    }

    pub fn to_validity(&self) -> ValidityContract {
        ValidityContract {
            shape: WorkloadShape {
                dims: self.shape_dims.clone(),
                dtype: self.shape_dtype.clone(),
            },
            device: DeviceIdentity {
                backend: self.backend.clone(),
                device: self.device.clone(),
            },
            framework_revision: self.framework_revision.clone(),
            planner_revision: self.planner_revision.clone(),
            steps_since_selection: 0,
            recheck_after_steps: self.recheck_after_steps,
            selection_cost: Duration::from_millis(self.selection_cost_ms),
        }
    }
}

/// One persisted winner entry stored inside `.blaze/plans.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CachedPlanEntry {
    pub workload_key: String,
    pub contract: StoredContract,
    pub discovered_merges: Vec<u32>,
    pub control: CachedPlanControl,
    pub winner_mean_ms: f64,
    pub baseline_mean_ms: f64,
    /// Optional fastest runner-up control & latency for accurate 2-arm drift checks.
    #[serde(default)]
    pub runner_up_control: Option<CachedPlanControl>,
    #[serde(default)]
    pub runner_up_mean_ms: Option<f64>,
    pub equivalence: CachedEquivalenceVerdict,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PlanCacheFile {
    schema_version: u32,
    entries: Vec<CachedPlanEntry>,
}

/// Outcome of consulting `.blaze/plans.json` against the current contract.
#[derive(Debug, Clone)]
pub enum CacheLookup {
    /// No cache file or no entry for this workload key.
    Miss,
    /// Contract held — apply the persisted plan immediately (`0`-step warm start).
    Hit(Box<CachedPlanEntry>),
    /// An entry existed for this workload, but its contract broke (shape, device, or revision).
    Invalidated(BreakReason),
    /// Cache file could not be read or parsed; fall back cleanly to cold selection.
    Corrupted(String),
}

/// RAII interprocess lockfile guard serialising concurrent read-modify-write updates.
struct CacheFileLock {
    lock_path: PathBuf,
}

impl CacheFileLock {
    fn acquire(cache_path: &Path) -> Result<Self, String> {
        if let Some(parent) = cache_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "failed to create plan cache directory {}: {e}",
                    parent.display()
                )
            })?;
        }
        let lock_path = cache_path.with_extension("json.lock");
        for attempt in 0..50 {
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&lock_path)
            {
                Ok(_) => return Ok(Self { lock_path }),
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                    // Clear stale lockfiles left by crashed processes (> 30s old).
                    if let Ok(meta) = std::fs::metadata(&lock_path)
                        && let Ok(modified) = meta.modified()
                        && modified.elapsed().unwrap_or_default() > Duration::from_secs(30)
                    {
                        let _ = std::fs::remove_file(&lock_path);
                        continue;
                    }
                    if attempt == 49 {
                        return Err(format!(
                            "timed out acquiring plan cache lock {}",
                            lock_path.display()
                        ));
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(err) => {
                    return Err(format!(
                        "failed to acquire plan cache lock {}: {err}",
                        lock_path.display()
                    ));
                }
            }
        }
        Err(format!(
            "failed to acquire plan cache lock {}",
            lock_path.display()
        ))
    }
}

impl Drop for CacheFileLock {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.lock_path);
    }
}

/// Check `.blaze/plans.json` for a valid cached plan matching `workload_key` and `current`.
pub fn lookup_cached_plan(
    path: &Path,
    workload_key: &str,
    current: &ValidityContract,
) -> CacheLookup {
    let raw = match std::fs::read_to_string(path) {
        Ok(content) => content,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return CacheLookup::Miss,
        Err(err) => {
            return CacheLookup::Corrupted(format!(
                "failed to read plan cache {}: {err}",
                path.display()
            ));
        }
    };

    let file: PlanCacheFile = match serde_json::from_str(&raw) {
        Ok(parsed) => parsed,
        Err(err) => {
            return CacheLookup::Corrupted(format!(
                "corrupted plan cache {}: {err}",
                path.display()
            ));
        }
    };

    if file.schema_version != CACHE_SCHEMA_VERSION {
        return CacheLookup::Corrupted(format!(
            "unsupported plan cache schema {} (expected {CACHE_SCHEMA_VERSION})",
            file.schema_version
        ));
    }

    let Some(entry) = file
        .entries
        .into_iter()
        .find(|e| e.workload_key == workload_key)
    else {
        return CacheLookup::Miss;
    };

    let stored = entry.contract.to_validity();
    match check(&stored, current) {
        ContractCheck::Holds | ContractCheck::RecheckDue => CacheLookup::Hit(Box::new(entry)),
        ContractCheck::Broken(reason) => CacheLookup::Invalidated(reason),
    }
}

fn write_cache_entries_locked(path: &Path, entries: Vec<CachedPlanEntry>) -> Result<(), String> {
    let payload = PlanCacheFile {
        schema_version: CACHE_SCHEMA_VERSION,
        entries,
    };
    let json = serde_json::to_string_pretty(&payload)
        .map_err(|e| format!("failed to serialise plan cache: {e}"))?;

    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_path = path.with_extension(format!("json.tmp.{}.{nonce}", std::process::id()));

    std::fs::write(&tmp_path, json).map_err(|e| {
        format!(
            "failed to write temporary plan cache {}: {e}",
            tmp_path.display()
        )
    })?;

    if let Err(err) = std::fs::rename(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(format!(
            "failed to atomically replace plan cache {}: {err}",
            path.display()
        ));
    }
    Ok(())
}

fn read_existing_entries(path: &Path) -> Vec<CachedPlanEntry> {
    match std::fs::read_to_string(path) {
        Ok(raw) => serde_json::from_str::<PlanCacheFile>(&raw)
            .ok()
            .filter(|f| f.schema_version == CACHE_SCHEMA_VERSION)
            .map(|f| f.entries)
            .unwrap_or_default(),
        Err(_) => Vec::new(),
    }
}

/// Persist or update `entry` atomically under an interprocess lockfile.
pub fn save_cached_plan(path: &Path, entry: CachedPlanEntry) -> Result<(), String> {
    let _lock = CacheFileLock::acquire(path)?;
    let mut entries = read_existing_entries(path);

    if let Some(existing) = entries
        .iter_mut()
        .find(|e| e.workload_key == entry.workload_key)
    {
        *existing = entry;
    } else {
        entries.push(entry);
    }

    write_cache_entries_locked(path, entries)
}

/// Remove a previously cached entry (e.g. after drift inversion or verification failure)
/// so a rejected cached plan can never be resurrected on the next restart.
pub fn invalidate_cached_plan(path: &Path, workload_key: &str) -> Result<(), String> {
    if !path.exists() {
        return Ok(());
    }
    let _lock = CacheFileLock::acquire(path)?;
    let mut entries = read_existing_entries(path);
    let before = entries.len();
    entries.retain(|e| e.workload_key != workload_key);
    if entries.len() == before {
        return Ok(());
    }
    write_cache_entries_locked(path, entries)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::define_planner_state::{AdaptivePlanner, EquivalenceState, PlannerStatus};
    use burn_std::config::fusion::TraceMode;

    fn temp_cache_path(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "blaze-cache-test-{tag}-{}.json",
            std::process::id()
        ))
    }

    fn binding(key: &str, width: usize, backend: &str) -> RuntimeContractBinding {
        RuntimeContractBinding {
            workload_key: key.into(),
            shape: WorkloadShape {
                dims: vec![128, width],
                dtype: "f32".into(),
            },
            device: DeviceIdentity {
                backend: backend.into(),
                device: "m5".into(),
            },
        }
    }

    fn sample_entry(
        b: &RuntimeContractBinding,
        cuts: Vec<u32>,
        equivalence: CachedEquivalenceVerdict,
    ) -> CachedPlanEntry {
        let contract = b.into_contract(Some(5_000), Duration::from_millis(800));
        CachedPlanEntry {
            workload_key: b.workload_key.clone(),
            contract: StoredContract::from_validity(&contract),
            discovered_merges: vec![2, 7, 99],
            control: CachedPlanControl::VetoMerges { cuts },
            winner_mean_ms: 8.4,
            baseline_mean_ms: 10.0,
            runner_up_control: Some(CachedPlanControl::VetoMerges { cuts: vec![7] }),
            runner_up_mean_ms: Some(8.9),
            equivalence,
        }
    }

    #[test]
    fn atomic_save_and_lookup_preserves_multiple_workloads_and_exact_verdict() {
        let path = temp_cache_path("multi");
        let _ = std::fs::remove_file(&path);

        let mlp = binding("mlp", 1024, "metal");
        let llama = binding("llama_mini", 256, "metal");
        save_cached_plan(
            &path,
            sample_entry(&mlp, vec![2, 99], CachedEquivalenceVerdict::BitIdentical),
        )
        .unwrap();
        save_cached_plan(
            &path,
            sample_entry(
                &llama,
                vec![7],
                CachedEquivalenceVerdict::WithinRounding {
                    worst_relative: 1.5e-7,
                },
            ),
        )
        .unwrap();

        let hit_mlp = lookup_cached_plan(&path, "mlp", &mlp.into_contract(None, Duration::ZERO));
        assert!(matches!(
            hit_mlp,
            CacheLookup::Hit(e) if e.control == CachedPlanControl::VetoMerges { cuts: vec![2, 99] }
        ));

        let mut llama_planner = AdaptivePlanner::new_with_cache(
            TraceMode::Off,
            PlanCacheConfig {
                enabled: true,
                path: path.clone(),
            },
        );
        assert!(llama_planner.bind_contract(llama));
        assert!(matches!(
            llama_planner.equivalence(),
            EquivalenceState::Judged {
                verdict: EquivalenceVerdict::WithinRounding { worst_relative },
                plans_observed_distinct: true,
                ..
            } if (*worst_relative - 1.5e-7).abs() < 1e-12
        ));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn width_change_1024_to_1025_and_device_or_revision_drift_invalidate_cache() {
        let path = temp_cache_path("invalidate");
        let _ = std::fs::remove_file(&path);

        let b1024 = binding("mlp", 1024, "metal");
        save_cached_plan(
            &path,
            sample_entry(&b1024, vec![2], CachedEquivalenceVerdict::BitIdentical),
        )
        .unwrap();

        let b1025 = binding("mlp", 1025, "metal");
        let res_shape =
            lookup_cached_plan(&path, "mlp", &b1025.into_contract(None, Duration::ZERO));
        assert!(matches!(
            res_shape,
            CacheLookup::Invalidated(BreakReason::ShapeChanged { .. })
        ));

        let b_cpu = binding("mlp", 1024, "cpu");
        let res_dev = lookup_cached_plan(&path, "mlp", &b_cpu.into_contract(None, Duration::ZERO));
        assert!(matches!(
            res_dev,
            CacheLookup::Invalidated(BreakReason::DeviceChanged { .. })
        ));

        let mut rev_contract = b1024.into_contract(None, Duration::ZERO);
        rev_contract.framework_revision = "deadbeef".into();
        let res_rev = lookup_cached_plan(&path, "mlp", &rev_contract);
        assert!(matches!(
            res_rev,
            CacheLookup::Invalidated(BreakReason::FrameworkRevisionChanged)
        ));

        // Explicit invalidation removes the entry cleanly.
        invalidate_cached_plan(&path, "mlp").unwrap();
        assert!(matches!(
            lookup_cached_plan(&path, "mlp", &b1024.into_contract(None, Duration::ZERO)),
            CacheLookup::Miss
        ));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn corrupted_json_recovers_cleanly_and_allows_subsequent_save() {
        let path = temp_cache_path("corrupt");
        std::fs::write(&path, "{ \"schema_version\": 2, \"entries\": [ truncated").unwrap();

        let b = binding("mlp", 1024, "metal");
        let lookup = lookup_cached_plan(&path, "mlp", &b.into_contract(None, Duration::ZERO));
        assert!(matches!(lookup, CacheLookup::Corrupted(_)));

        save_cached_plan(
            &path,
            sample_entry(&b, vec![4], CachedEquivalenceVerdict::BitIdentical),
        )
        .unwrap();
        let after = lookup_cached_plan(&path, "mlp", &b.into_contract(None, Duration::ZERO));
        assert!(matches!(after, CacheLookup::Hit(_)));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn warm_start_settles_in_zero_steps_preserves_runner_up_and_respects_cache_off() {
        let path = temp_cache_path("warmstart");
        let _ = std::fs::remove_file(&path);

        let b = binding("attention", 256, "metal");
        save_cached_plan(
            &path,
            sample_entry(&b, vec![7, 99], CachedEquivalenceVerdict::BitIdentical),
        )
        .unwrap();

        let mut enabled_planner = AdaptivePlanner::new_with_cache(
            TraceMode::Off,
            PlanCacheConfig {
                enabled: true,
                path: path.clone(),
            },
        );
        assert!(enabled_planner.bind_contract(b.clone()));
        assert_eq!(enabled_planner.status(), PlannerStatus::Settled);
        assert!(enabled_planner.was_restored_from_cache());
        assert_eq!(enabled_planner.sampling_steps_paid, 0);
        assert_eq!(enabled_planner.drift_baseline_ms, Some((8.4, 8.9)));

        let mut disabled_planner = AdaptivePlanner::new_with_cache(
            TraceMode::Off,
            PlanCacheConfig {
                enabled: false,
                path: path.clone(),
            },
        );
        assert!(!disabled_planner.bind_contract(b));
        assert_eq!(disabled_planner.status(), PlannerStatus::Discovering);
        assert!(!disabled_planner.was_restored_from_cache());
        let _ = std::fs::remove_file(&path);
    }
}
