// SPDX-License-Identifier: MIT OR Apache-2.0

//! Deterministic tier selection boundaries.

use llamacage::hw::{
    self, E2B_MIN_AVAILABLE_BYTES, E2B_MIN_TOTAL_BYTES, E4B_MIN_AVAILABLE_BYTES,
    E4B_MIN_PHYSICAL_CORES, E4B_MIN_TOTAL_BYTES,
};
use llamacage::{ComputeMode, EngineError, HardwareFacts, ModelTier, ModelTierOverride, manifest};

const GIB: u64 = 1 << 30;

fn facts(total: u64, avail: u64, cores: u32) -> HardwareFacts {
    HardwareFacts {
        total_ram_bytes: total,
        available_ram_bytes: avail,
        physical_cores: cores,
        performance_cores: None,
    }
}

fn auto(f: &HardwareFacts) -> Result<ModelTier, EngineError> {
    hw::select_profile(f, ModelTierOverride::Auto, ComputeMode::CpuOnly).map(|p| p.tier)
}

#[test]
fn thresholds_are_exact() {
    assert_eq!(E4B_MIN_TOTAL_BYTES, 15 * GIB);
    assert_eq!(E4B_MIN_AVAILABLE_BYTES, 15 * GIB / 2);
    assert_eq!(E4B_MIN_PHYSICAL_CORES, 6);
    assert_eq!(E2B_MIN_TOTAL_BYTES, 7 * GIB);
    assert_eq!(E2B_MIN_AVAILABLE_BYTES, 9 * GIB / 2);
}

#[test]
fn e4b_boundary() {
    let ok = facts(E4B_MIN_TOTAL_BYTES, E4B_MIN_AVAILABLE_BYTES, 6);
    assert_eq!(auto(&ok).unwrap(), ModelTier::E4B);
    assert_eq!(
        auto(&facts(E4B_MIN_TOTAL_BYTES - 1, E4B_MIN_AVAILABLE_BYTES, 6)).unwrap(),
        ModelTier::E2B
    );
    assert_eq!(
        auto(&facts(E4B_MIN_TOTAL_BYTES, E4B_MIN_AVAILABLE_BYTES - 1, 6)).unwrap(),
        ModelTier::E2B
    );
    assert_eq!(
        auto(&facts(E4B_MIN_TOTAL_BYTES, E4B_MIN_AVAILABLE_BYTES, 5)).unwrap(),
        ModelTier::E2B
    );
}

#[test]
fn e2b_boundary_and_insufficient() {
    assert_eq!(
        auto(&facts(E2B_MIN_TOTAL_BYTES, E2B_MIN_AVAILABLE_BYTES, 2)).unwrap(),
        ModelTier::E2B
    );
    assert_eq!(
        auto(&facts(E2B_MIN_TOTAL_BYTES, E2B_MIN_AVAILABLE_BYTES, 1)).unwrap(),
        ModelTier::E2B
    );
    let err = auto(&facts(E2B_MIN_TOTAL_BYTES - 1, E2B_MIN_AVAILABLE_BYTES, 8)).unwrap_err();
    assert_eq!(err.code(), "insufficient_memory");
    match err {
        EngineError::InsufficientMemory {
            tier,
            required_available_bytes,
            ..
        } => {
            assert_eq!(tier, "E2B");
            assert_eq!(required_available_bytes, E2B_MIN_AVAILABLE_BYTES);
        }
        other => panic!("unexpected {other:?}"),
    }
    assert!(auto(&facts(8 * GIB, E2B_MIN_AVAILABLE_BYTES - 1, 8)).is_err());
}

#[test]
fn overrides_are_checked_not_downgraded() {
    let small = facts(8 * GIB, 5 * GIB, 4);
    let e = hw::select_profile(&small, ModelTierOverride::E4B, ComputeMode::CpuOnly).unwrap_err();
    assert!(matches!(e, EngineError::InsufficientMemory { ref tier, .. } if tier == "E4B"));
    let big = facts(32 * GIB, 24 * GIB, 16);
    let p = hw::select_profile(&big, ModelTierOverride::E2B, ComputeMode::CpuOnly).unwrap();
    assert_eq!((p.tier, p.n_ctx), (ModelTier::E2B, 4096));
    let p = hw::select_profile(&big, ModelTierOverride::Auto, ComputeMode::CpuOnly).unwrap();
    assert_eq!((p.tier, p.n_ctx), (ModelTier::E4B, 8192));
}

#[test]
fn thread_count_uses_p_cores_and_never_zero() {
    assert_eq!(hw::thread_count(&facts(16 * GIB, 8 * GIB, 8)), 7);
    assert_eq!(hw::thread_count(&facts(16 * GIB, 8 * GIB, 1)), 1);
    let mut apple = facts(16 * GIB, 8 * GIB, 10);
    apple.performance_cores = Some(4);
    assert_eq!(hw::thread_count(&apple), 3);
    apple.performance_cores = Some(0);
    assert_eq!(hw::thread_count(&apple), 9);
}

#[test]
fn batch_threads_use_every_physical_or_performance_core() {
    assert_eq!(hw::batch_thread_count(&facts(16 * GIB, 8 * GIB, 14)), 14);
    assert_eq!(hw::batch_thread_count(&facts(16 * GIB, 8 * GIB, 1)), 1);
    let mut apple = facts(16 * GIB, 8 * GIB, 10);
    apple.performance_cores = Some(4);
    assert_eq!(hw::batch_thread_count(&apple), 4);
    apple.performance_cores = Some(0);
    assert_eq!(hw::batch_thread_count(&apple), 10);
    let p = hw::select_profile(
        &facts(16 * GIB, 8 * GIB, 8),
        ModelTierOverride::E2B,
        ComputeMode::CpuOnly,
    )
    .unwrap();
    assert_eq!((p.n_threads, p.n_threads_batch), (7, 8));
}

#[test]
fn compute_mode_falls_back_to_cpu_without_gpu_feature() {
    let big = facts(32 * GIB, 24 * GIB, 16);
    let p = hw::select_profile(&big, ModelTierOverride::Auto, ComputeMode::AutoGpu).unwrap();
    if hw::gpu_backend_compiled() {
        assert_eq!(p.compute, ComputeMode::AutoGpu);
        assert!(p.n_gpu_layers > 0);
    } else {
        assert_eq!(p.compute, ComputeMode::CpuOnly);
        assert_eq!(p.n_gpu_layers, 0);
    }
}

#[test]
fn probe_reports_plausible_values() {
    let f = hw::probe().unwrap();
    assert!(f.total_ram_bytes >= GIB);
    assert!(f.available_ram_bytes <= f.total_ram_bytes);
    assert!(f.physical_cores >= 1);
    eprintln!("{f:?}");
}

#[test]
fn manifest_is_pinned() {
    for m in [&manifest::GEMMA4_E2B_QAT, &manifest::GEMMA4_E4B_QAT] {
        assert_eq!(m.revision.len(), 40);
        assert_eq!(m.sha256.len(), 64);
        assert!(
            m.url()
                .starts_with("https://huggingface.co/google/gemma-4-")
        );
        assert!(m.url().contains(m.revision));
        assert_eq!(manifest::manifest_for(m.tier), m);
    }
}
