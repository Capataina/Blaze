//! Contract-guarded on-disk plan cache (`.blaze/plans.json`).
//!
//! Persists settled adaptive fusion plans alongside their [`ValidityContract`]
//! so process restarts reuse a verified winner in zero selection steps whenever
//! shape, device, Burn revision, and Blaze planner revision still match.
//!
//! All JSON serialisation lives here rather than in `blaze-core`, keeping
//! `blaze-core` strictly zero-dependency at runtime while still delegating
//! every reuse decision to [`blaze_core::guard::check`].

use blaze_core::enumerate_partition_space::PlanControl;
use blaze_core::guard::{
    BreakReason, ContractCheck, DeviceIdentity, ValidityContract, WorkloadShape, check,
};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Default workspace-relative path for persisted plans.
pub const DEFAULT_CACHE_PATH: &str = ".blaze/plans.json";

/// Pinned upstream Burn revision this Blaze build targets.
pub const BURN_FRAMEWORK_REVISION: &str = "2c06be351006851d42fdb6df16b976f4a82d9747";

/// Blaze planner revision embedded in every persisted validity contract.
pub const BLAZE_PLANNER_REVISION: &str = concat!("blaze-burn-", env!("CARGO_PKG_VERSION"));

/// Current on-disk schema version. Bumping this forces a clean cold re-select.
const CACHE_SCHEMA_VERSION: u32 = 1;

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
    /// Logical workload identifier (e.g. `"mlp"`, `"llama_mini"`, or `"default"`).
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
    pub verified_equivalent: bool,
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

/// Persist or update `entry` atomically via write-to-temp + rename.
///
/// If an existing cache file is corrupted, starts fresh so one torn write never
/// permanently bricks caching.
pub fn save_cached_plan(path: &Path, entry: CachedPlanEntry) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| {
            format!(
                "failed to create plan cache directory {}: {e}",
                parent.display()
            )
        })?;
    }

    let mut entries = match std::fs::read_to_string(path) {
        Ok(raw) => serde_json::from_str::<PlanCacheFile>(&raw)
            .ok()
            .filter(|f| f.schema_version == CACHE_SCHEMA_VERSION)
            .map(|f| f.entries)
            .unwrap_or_default(),
        Err(_) => Vec::new(),
    };

    if let Some(existing) = entries
        .iter_mut()
        .find(|e| e.workload_key == entry.workload_key)
    {
        *existing = entry;
    } else {
        entries.push(entry);
    }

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

/// Derive a fallback contract binding from discovered merge boundaries when
/// the application opted in via `burn.toml` without registering an explicit shape.
pub fn fallback_binding_from_merges(merges: &[u32]) -> RuntimeContractBinding {
    RuntimeContractBinding {
        workload_key: "default".into(),
        shape: WorkloadShape {
            dims: merges.iter().map(|&m| m as usize).collect(),
            dtype: "merge_boundaries".into(),
        },
        device: DeviceIdentity {
            backend: "burn-fusion".into(),
            device: default_device_label(),
        },
    }
}

fn default_device_label() -> String {
    format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH)
}
