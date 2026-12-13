// SPDX-License-Identifier: MIT OR Apache-2.0

//! Hardware probing and deterministic model-tier selection.
//!
//! Thresholds (bytes, `GiB = 1024^3`):
//!
//! | Tier | `n_ctx` | total RAM | available RAM | physical cores |
//! | :--- | ---: | ---: | ---: | ---: |
//! | `E4B` | 8192 | `>= 15 GiB` | `>= 7.5 GiB` | `>= 6` |
//! | `E2B` | 4096 | `>= 7 GiB` | `>= 4.5 GiB` | any |
//!
//! Below the `E2B` threshold selection fails with
//! [`EngineError::InsufficientMemory`]. A forced tier is checked against its
//! own threshold and never silently downgraded.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use crate::EngineError;

const GIB: u64 = 1024 * 1024 * 1024;
const HALF_GIB: u64 = GIB / 2;

/// `E4B` minimum total RAM.
pub const E4B_MIN_TOTAL_BYTES: u64 = 15 * GIB;
/// `E4B` minimum available RAM (7.5 GiB).
pub const E4B_MIN_AVAILABLE_BYTES: u64 = 15 * HALF_GIB;
/// `E4B` minimum physical cores.
pub const E4B_MIN_PHYSICAL_CORES: u32 = 6;
/// `E2B` minimum total RAM.
pub const E2B_MIN_TOTAL_BYTES: u64 = 7 * GIB;
/// `E2B` minimum available RAM (4.5 GiB, measured 4.4 GiB peak RSS).
pub const E2B_MIN_AVAILABLE_BYTES: u64 = 9 * HALF_GIB;

/// Gemma 4 QAT model tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ModelTier {
    /// `gemma-4-E2B-it-qat-q4_0`.
    E2B,
    /// `gemma-4-E4B-it-qat-q4_0`.
    E4B,
}

impl ModelTier {
    /// Context size used for this tier.
    #[must_use]
    pub const fn n_ctx(self) -> u32 {
        match self {
            Self::E2B => 4096,
            Self::E4B => 8192,
        }
    }

    /// Stable name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::E2B => "E2B",
            Self::E4B => "E4B",
        }
    }

    const fn min_total(self) -> u64 {
        match self {
            Self::E2B => E2B_MIN_TOTAL_BYTES,
            Self::E4B => E4B_MIN_TOTAL_BYTES,
        }
    }

    const fn min_available(self) -> u64 {
        match self {
            Self::E2B => E2B_MIN_AVAILABLE_BYTES,
            Self::E4B => E4B_MIN_AVAILABLE_BYTES,
        }
    }

    const fn min_cores(self) -> u32 {
        match self {
            Self::E2B => 1,
            Self::E4B => E4B_MIN_PHYSICAL_CORES,
        }
    }
}

/// User override of the tier choice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ModelTierOverride {
    /// Largest tier the hardware qualifies for.
    #[default]
    Auto,
    /// Force `E2B` (still checked against the `E2B` threshold).
    E2B,
    /// Force `E4B` (still checked against the `E4B` threshold).
    E4B,
}

/// Compute device policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ComputeMode {
    /// Never offload.
    #[default]
    CpuOnly,
    /// Offload all layers when a GPU backend feature (`vulkan`, `metal`) is compiled in.
    AutoGpu,
}

/// Raw hardware facts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareFacts {
    /// Total RAM in bytes.
    pub total_ram_bytes: u64,
    /// Available RAM in bytes.
    pub available_ram_bytes: u64,
    /// Physical cores (all clusters).
    pub physical_cores: u32,
    /// Performance cores on heterogeneous CPUs (macOS `hw.perflevel0.physicalcpu`).
    pub performance_cores: Option<u32>,
}

/// Selected runtime profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareProfile {
    /// Model tier.
    pub tier: ModelTier,
    /// Context size.
    pub n_ctx: u32,
    /// Decode threads: `cores.saturating_sub(1).max(1)` over P-cores when known.
    pub n_threads: u32,
    /// Prefill (batch) threads: every physical core, or every P-core when known.
    pub n_threads_batch: u32,
    /// Effective compute mode (falls back to `CpuOnly` without a GPU feature).
    pub compute: ComputeMode,
    /// Layers to offload.
    pub n_gpu_layers: u32,
}

/// Probe the current machine.
///
/// # Errors
/// Fails when RAM or core counts cannot be read.
pub fn probe() -> Result<HardwareFacts, EngineError> {
    let mut sys = sysinfo::System::new().map_err(|e| EngineError::HardwareProbe {
        message: e.to_string(),
    })?;
    sys.refresh_memory();
    let total = sys.total_memory();
    let available = sys.available_memory();
    let physical =
        sysinfo::System::physical_core_count().map_err(|e| EngineError::HardwareProbe {
            message: e.to_string(),
        })?;
    if total == 0 || physical == 0 {
        return Err(EngineError::HardwareProbe {
            message: "zero RAM or zero physical cores reported".to_owned(),
        });
    }
    Ok(HardwareFacts {
        total_ram_bytes: total,
        available_ram_bytes: available,
        physical_cores: u32::try_from(physical).unwrap_or(u32::MAX),
        performance_cores: performance_cores(),
    })
}

#[cfg(target_os = "macos")]
fn performance_cores() -> Option<u32> {
    let out = std::process::Command::new("/usr/sbin/sysctl")
        .args(["-n", "hw.perflevel0.physicalcpu"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8(out.stdout).ok()?.trim().parse().ok()
}

#[cfg(not(target_os = "macos"))]
fn performance_cores() -> Option<u32> {
    None
}

fn qualifies(facts: &HardwareFacts, tier: ModelTier) -> bool {
    facts.total_ram_bytes >= tier.min_total()
        && facts.available_ram_bytes >= tier.min_available()
        && facts.physical_cores >= tier.min_cores()
}

fn insufficient(facts: &HardwareFacts, tier: ModelTier) -> EngineError {
    EngineError::InsufficientMemory {
        tier: tier.as_str().to_owned(),
        total_ram_bytes: facts.total_ram_bytes,
        available_ram_bytes: facts.available_ram_bytes,
        physical_cores: facts.physical_cores,
        required_total_bytes: tier.min_total(),
        required_available_bytes: tier.min_available(),
    }
}

/// Generation thread count for the given facts.
#[must_use]
pub fn thread_count(facts: &HardwareFacts) -> u32 {
    let cores = facts
        .performance_cores
        .filter(|&p| p > 0)
        .unwrap_or(facts.physical_cores);
    cores.saturating_sub(1).max(1)
}

/// Prefill (batch) thread count for the given facts.
///
/// Prefill is compute bound, so it uses every physical core (every
/// performance core on heterogeneous CPUs, where efficiency cores would stall
/// the per-node thread barrier). Single-token decode is memory bound and keeps
/// one core free ([`thread_count`]).
#[must_use]
pub fn batch_thread_count(facts: &HardwareFacts) -> u32 {
    facts
        .performance_cores
        .filter(|&p| p > 0)
        .unwrap_or(facts.physical_cores)
        .max(1)
}

/// x86-64 extensions the default static CPU build is compiled for
/// (`GGML_NATIVE=OFF` keeps ggml's x86-64-v3 class baseline: `AVX`, `AVX2`,
/// `FMA`, `F16C`, `BMI2`, `SSE4.2`). `cpu-dispatch` builds have no floor
/// beyond baseline x86-64, because ggml selects a CPU variant at load time.
pub const X86_64_REQUIRED_FEATURES: &[&str] = &["sse4.2", "avx", "avx2", "fma", "f16c", "bmi2"];

/// CPU features this build needs but the running CPU lacks (empty when the
/// CPU can run it).
#[must_use]
pub fn missing_cpu_features() -> Vec<&'static str> {
    #[cfg(all(target_arch = "x86_64", not(feature = "cpu-dispatch")))]
    {
        let have = [
            std::arch::is_x86_feature_detected!("sse4.2"),
            std::arch::is_x86_feature_detected!("avx"),
            std::arch::is_x86_feature_detected!("avx2"),
            std::arch::is_x86_feature_detected!("fma"),
            std::arch::is_x86_feature_detected!("f16c"),
            std::arch::is_x86_feature_detected!("bmi2"),
        ];
        X86_64_REQUIRED_FEATURES
            .iter()
            .zip(have)
            .filter(|(_, ok)| !ok)
            .map(|(f, _)| *f)
            .collect()
    }
    #[cfg(not(all(target_arch = "x86_64", not(feature = "cpu-dispatch"))))]
    Vec::new()
}

/// Refuse, with a typed error instead of `SIGILL`, a CPU this build cannot
/// run. Called before any `ggml` code executes.
///
/// # Errors
/// [`EngineError::Unsupported`] listing the missing extensions.
pub fn check_cpu_baseline() -> Result<(), EngineError> {
    let missing = missing_cpu_features();
    if missing.is_empty() {
        Ok(())
    } else {
        Err(EngineError::Unsupported {
            message: format!(
                "cpu lacks {missing:?}; the default build needs an x86-64-v3 (AVX2) CPU, use a cpu-dispatch build"
            ),
        })
    }
}

/// Name of the compiled GPU backend (`Vulkan` or `Metal`), if any.
#[must_use]
pub const fn gpu_backend_name() -> Option<&'static str> {
    if cfg!(feature = "metal") {
        Some("Metal")
    } else if cfg!(feature = "vulkan") {
        Some("Vulkan")
    } else {
        None
    }
}

/// Whether this build has a GPU backend compiled in.
#[must_use]
pub const fn gpu_backend_compiled() -> bool {
    cfg!(any(feature = "vulkan", feature = "metal"))
}

/// Deterministically select a profile.
///
/// # Errors
/// [`EngineError::InsufficientMemory`] when the requested or smallest tier
/// does not qualify.
pub fn select_profile(
    facts: &HardwareFacts,
    tier_override: ModelTierOverride,
    compute: ComputeMode,
) -> Result<HardwareProfile, EngineError> {
    let tier = match tier_override {
        ModelTierOverride::Auto => {
            if qualifies(facts, ModelTier::E4B) {
                ModelTier::E4B
            } else if qualifies(facts, ModelTier::E2B) {
                ModelTier::E2B
            } else {
                return Err(insufficient(facts, ModelTier::E2B));
            }
        }
        ModelTierOverride::E2B => ModelTier::E2B,
        ModelTierOverride::E4B => ModelTier::E4B,
    };
    if !qualifies(facts, tier) {
        return Err(insufficient(facts, tier));
    }
    let gpu = compute == ComputeMode::AutoGpu && gpu_backend_compiled();
    Ok(HardwareProfile {
        tier,
        n_ctx: tier.n_ctx(),
        n_threads: thread_count(facts),
        n_threads_batch: batch_thread_count(facts),
        compute: if gpu {
            ComputeMode::AutoGpu
        } else {
            ComputeMode::CpuOnly
        },
        n_gpu_layers: if gpu { 999 } else { 0 },
    })
}
