// SPDX-License-Identifier: MIT OR Apache-2.0

//! GPU canary flow through real sandboxed worker processes (the
//! `llamacage_worker_test` binary with its `mock://gpu*` modes): a crash,
//! hang, or garbage answer after the worker's sandbox was verified persists
//! a `bad_gpu` marker and the decision falls back to the CPU; later starts
//! skip the probe. A pass is cached; launch failures persist nothing, and
//! neither does a failure before the worker verified the model file
//! (`ModelVerified`). An unsolicited `SIGKILL` (host out-of-memory killer)
//! is a strike: only the second consecutive one persists a marker.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use llamacage::gpu::{
    self, GPU_ALL_LAYERS, GpuDecisionReason, GpuMarkerStore, GpuProber, resolve_compute,
};
use llamacage::worker::{SubprocessBackend, SubprocessGpuProber, SubprocessOptions, WorkerProgram};
use llamacage::{
    ComputeMode, EngineConfig, GenerateRequest, HardwareFacts, InferenceBackend, ModelTier,
    ModelTierOverride, TemplateSource, hw,
};

const TIER: ModelTier = ModelTier::E2B;

mod support;

const BIN: &str = env!("CARGO_BIN_EXE_llamacage_worker_test");

fn config(model: &str) -> EngineConfig {
    support::stage_dispatch_runtime(std::path::Path::new(BIN));
    let facts = HardwareFacts {
        total_ram_bytes: 16 << 30,
        available_ram_bytes: 8 << 30,
        physical_cores: 4,
        performance_cores: None,
    };
    let profile = hw::select_profile(&facts, ModelTierOverride::E2B, ComputeMode::CpuOnly).unwrap();
    let mut c = EngineConfig::from_profile(
        &profile,
        PathBuf::from(model),
        &"0".repeat(64),
        "",
        Vec::new(),
    );
    c.template = TemplateSource::Vendored;
    c
}

fn options() -> SubprocessOptions {
    SubprocessOptions {
        program: WorkerProgram::Path(PathBuf::from(BIN)),
        cancel_timeout: Duration::from_millis(500),
        ..SubprocessOptions::default()
    }
}

fn prober(model: &str, canary_timeout: Duration) -> SubprocessGpuProber {
    let mut p = SubprocessGpuProber::new(config(model), options());
    p.enumerate_timeout = Duration::from_secs(10);
    p.canary_timeout = canary_timeout;
    p
}

fn store(tag: &str) -> GpuMarkerStore {
    let dir = std::env::temp_dir().join(format!("llamacage-canary-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    GpuMarkerStore::new(dir)
}

#[test]
fn crash_during_canary_persists_bad_gpu_and_falls_back_to_cpu() {
    let store = store("crash");
    let mut p = prober("mock://gpu-crash", Duration::from_secs(10));
    let d = resolve_compute(ComputeMode::AutoGpu, Some("Vulkan"), TIER, &store, &mut p).unwrap();
    eprintln!("decision: {d:?}");
    assert_eq!(d.compute, ComputeMode::CpuOnly);
    assert_eq!(d.reason, GpuDecisionReason::CanaryCrashed);
    let device = d.device.clone().unwrap();
    assert_eq!(device.name, "Vulkan0");
    assert!(store.is_bad(&device.fingerprint(), Some(TIER)));
    assert_eq!(
        store
            .bad_marker(&device.fingerprint(), Some(TIER))
            .unwrap()
            .reason,
        "canary_crashed"
    );
    assert!(!store.probe_in_progress());

    // The fallback configuration starts and serves on the CPU.
    let mut cfg = config("mock://gpu-crash");
    cfg.n_gpu_layers = GPU_ALL_LAYERS;
    d.apply(&mut cfg);
    assert_eq!((cfg.n_gpu_layers, cfg.gpu_device.as_deref()), (0, None));
    let b = SubprocessBackend::start(cfg, options()).unwrap();
    let c = b
        .generate_stream(GenerateRequest::user("echo:cpu fallback", 16))
        .unwrap()
        .collect_all()
        .unwrap();
    assert_eq!(c.text, "cpu fallback");
    drop(b);

    // The next start never probes the bad device again.
    let t0 = Instant::now();
    let d2 = resolve_compute(ComputeMode::AutoGpu, Some("Vulkan"), TIER, &store, &mut p).unwrap();
    assert_eq!(d2.reason, GpuDecisionReason::MarkedBad);
    assert_eq!(d2.compute, ComputeMode::CpuOnly);
    eprintln!("marked-bad decision in {:?}", t0.elapsed());
    let _ = std::fs::remove_dir_all(store.dir());
}

#[test]
fn hung_canary_times_out_and_is_marked_bad() {
    let store = store("hang");
    let mut p = prober("mock://gpu-hang", Duration::from_millis(1500));
    let t0 = Instant::now();
    let d = resolve_compute(ComputeMode::AutoGpu, Some("Vulkan"), TIER, &store, &mut p).unwrap();
    assert_eq!(d.reason, GpuDecisionReason::CanaryTimedOut, "{d:?}");
    assert_eq!(d.compute, ComputeMode::CpuOnly);
    assert!(t0.elapsed() < Duration::from_secs(15), "{:?}", t0.elapsed());
    assert!(store.is_bad(&d.device.unwrap().fingerprint(), Some(TIER)));
    let _ = std::fs::remove_dir_all(store.dir());
}

#[test]
fn garbage_canary_is_invalid_output() {
    let store = store("garbage");
    let mut p = prober("mock://gpu-garbage", Duration::from_secs(10));
    let d = resolve_compute(ComputeMode::AutoGpu, Some("Vulkan"), TIER, &store, &mut p).unwrap();
    assert_eq!(d.reason, GpuDecisionReason::CanaryInvalidOutput, "{d:?}");
    assert_eq!(d.compute, ComputeMode::CpuOnly);
    let _ = std::fs::remove_dir_all(store.dir());
}

#[test]
fn healthy_gpu_passes_and_is_pinned() {
    let store = store("ok");
    let mut p = prober("mock://gpu", Duration::from_secs(10));
    let d = resolve_compute(ComputeMode::AutoGpu, Some("Vulkan"), TIER, &store, &mut p).unwrap();
    assert_eq!(d.reason, GpuDecisionReason::CanaryPassed, "{d:?}");
    assert_eq!(d.compute, ComputeMode::AutoGpu);
    let mut cfg = config("mock://gpu");
    d.apply(&mut cfg);
    assert_eq!(cfg.n_gpu_layers, GPU_ALL_LAYERS);
    assert_eq!(cfg.gpu_device.as_deref(), Some("Vulkan0"));
    let device = d.device.unwrap();
    assert!(!store.is_bad(&device.fingerprint(), Some(TIER)));
    assert!(!store.probe_in_progress());
    // The pass is cached for this device, tier, and build: no second canary.
    assert!(store.good_marker(&device, TIER).is_some());
    let t0 = Instant::now();
    let d2 = resolve_compute(ComputeMode::AutoGpu, Some("Vulkan"), TIER, &store, &mut p).unwrap();
    assert_eq!(d2.reason, GpuDecisionReason::PassMarker, "{d2:?}");
    eprintln!("pass-marker decision in {:?}", t0.elapsed());
    let _ = std::fs::remove_dir_all(store.dir());
}

#[test]
fn launch_failure_persists_no_marker() {
    let store = store("launch");
    let mut p = prober("mock://gpu", Duration::from_secs(10));
    p.options.program = WorkerProgram::Path(PathBuf::from("/nonexistent/llamacage-worker"));
    let d = resolve_compute(ComputeMode::AutoGpu, Some("Vulkan"), TIER, &store, &mut p).unwrap();
    assert_eq!(d.reason, GpuDecisionReason::EnumerationFailed, "{d:?}");
    assert_eq!(d.compute, ComputeMode::CpuOnly);
    assert!(!store.is_bad(&gpu::enumeration_fingerprint("Vulkan"), None));
    // Fixing the launch makes the GPU usable again at once.
    p.options.program = WorkerProgram::Path(PathBuf::from(BIN));
    let d2 = resolve_compute(ComputeMode::AutoGpu, Some("Vulkan"), TIER, &store, &mut p).unwrap();
    assert_eq!(d2.reason, GpuDecisionReason::CanaryPassed, "{d2:?}");
    let _ = std::fs::remove_dir_all(store.dir());
}

#[test]
fn software_renderer_is_rejected_without_a_canary() {
    let store = store("lavapipe");
    let mut p = prober("mock://lavapipe", Duration::from_secs(10));
    let d = resolve_compute(ComputeMode::AutoGpu, Some("Vulkan"), TIER, &store, &mut p).unwrap();
    assert_eq!(d.reason, GpuDecisionReason::SoftwareRendererOnly, "{d:?}");
    assert_eq!(d.compute, ComputeMode::CpuOnly);
    let _ = std::fs::remove_dir_all(store.dir());
}

#[test]
fn enumeration_crash_is_persisted() {
    let store = store("enum");
    let mut p = prober("mock://gpu-enum-crash", Duration::from_secs(10));
    let d = resolve_compute(ComputeMode::AutoGpu, Some("Vulkan"), TIER, &store, &mut p).unwrap();
    assert_eq!(d.reason, GpuDecisionReason::EnumerationFailed, "{d:?}");
    assert!(store.is_bad(&gpu::enumeration_fingerprint("Vulkan"), None));
    let d2 = resolve_compute(ComputeMode::AutoGpu, Some("Vulkan"), TIER, &store, &mut p).unwrap();
    assert_eq!(d2.reason, GpuDecisionReason::EnumerationMarkedBad);
    let _ = std::fs::remove_dir_all(store.dir());
}

#[test]
fn cpu_only_build_never_probes() {
    let store = store("cpu");
    let mut p = prober("mock://gpu-crash", Duration::from_secs(10));
    let d = resolve_compute(
        ComputeMode::AutoGpu,
        hw::gpu_backend_name(),
        TIER,
        &store,
        &mut p,
    )
    .unwrap();
    if hw::gpu_backend_compiled() {
        assert_ne!(d.reason, GpuDecisionReason::NoGpuBackend);
    } else {
        assert_eq!(d.reason, GpuDecisionReason::NoGpuBackend);
        assert!(!store.dir().exists());
    }
    let _ = std::fs::remove_dir_all(store.dir());
}

/// No `bad_gpu` marker (nor strike or sentinel) was left for the mock GPU.
fn assert_no_gpu_marker(store: &GpuMarkerStore, d: &gpu::GpuDecision) {
    let device = d.device.clone().expect("the canary ran on the mock GPU");
    assert!(!store.is_bad(&device.fingerprint(), Some(TIER)), "{d:?}");
    assert!(!store.probe_in_progress());
    let names: Vec<String> = std::fs::read_dir(store.dir())
        .map(|r| {
            r.filter_map(Result::ok)
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .collect()
        })
        .unwrap_or_default();
    assert!(
        !names.iter().any(|n| n.starts_with("bad_gpu-")),
        "unexpected marker files: {names:?}"
    );
}

/// A crash between `Sandboxed` and `ModelVerified` (while the model file is
/// hashed) is not a GPU verdict: no marker, and the next start probes again.
#[test]
fn crash_before_model_verification_persists_no_marker() {
    let store = store("crash-before-verify");
    let mut p = prober("mock://gpu-crash-before-verify", Duration::from_secs(10));
    let d = resolve_compute(ComputeMode::AutoGpu, Some("Vulkan"), TIER, &store, &mut p).unwrap();
    assert_eq!(d.reason, GpuDecisionReason::CanaryFailed, "{d:?}");
    assert_eq!(d.compute, ComputeMode::CpuOnly);
    assert_no_gpu_marker(&store, &d);
    let d2 = resolve_compute(ComputeMode::AutoGpu, Some("Vulkan"), TIER, &store, &mut p).unwrap();
    assert_eq!(d2.reason, GpuDecisionReason::CanaryFailed, "{d2:?}");
    let _ = std::fs::remove_dir_all(store.dir());
}

/// A slow cold-disk hash that hits the canary deadline before
/// `ModelVerified` is not a GPU verdict either.
#[test]
fn timeout_before_model_verification_persists_no_marker() {
    let store = store("hang-before-verify");
    let mut p = prober("mock://gpu-hang-before-verify", Duration::from_millis(1500));
    let t0 = Instant::now();
    let d = resolve_compute(ComputeMode::AutoGpu, Some("Vulkan"), TIER, &store, &mut p).unwrap();
    assert_eq!(d.reason, GpuDecisionReason::CanaryFailed, "{d:?}");
    assert!(d.detail.contains("timeout"), "{d:?}");
    assert!(t0.elapsed() < Duration::from_secs(15), "{:?}", t0.elapsed());
    assert_no_gpu_marker(&store, &d);
    let _ = std::fs::remove_dir_all(store.dir());
}

/// An unsolicited `SIGKILL` (the host out-of-memory killer) while the model
/// loads or while the canary answers is a strike, not a GPU verdict: the
/// first one falls back to CPU without a marker, the second consecutive one
/// persists `bad_gpu` so an undersized GPU never OOM-loops on every start.
#[cfg(unix)]
#[test]
fn repeated_sigkill_during_load_or_generation_marks_bad_on_the_second_strike() {
    for mode in ["mock://gpu-sigkill", "mock://gpu-sigkill-generate"] {
        let store = store(mode.trim_start_matches("mock://"));
        let mut p = prober(mode, Duration::from_secs(10));
        let d =
            resolve_compute(ComputeMode::AutoGpu, Some("Vulkan"), TIER, &store, &mut p).unwrap();
        eprintln!("{mode} strike 1: {d:?}");
        assert_eq!(d.reason, GpuDecisionReason::CanaryKilled, "{mode}: {d:?}");
        assert!(d.detail.contains("SIGKILL"), "{mode}: {d:?}");
        assert_eq!(d.compute, ComputeMode::CpuOnly);
        assert_no_gpu_marker(&store, &d);

        let d2 =
            resolve_compute(ComputeMode::AutoGpu, Some("Vulkan"), TIER, &store, &mut p).unwrap();
        eprintln!("{mode} strike 2: {d2:?}");
        assert_eq!(d2.reason, GpuDecisionReason::CanaryKilled, "{mode}: {d2:?}");
        assert_eq!(d2.compute, ComputeMode::CpuOnly);
        let fp = d2.device.as_ref().unwrap().fingerprint();
        assert_eq!(
            store.bad_marker(&fp, Some(TIER)).unwrap().reason,
            "canary_killed",
            "{mode}"
        );
        assert!(!store.probe_in_progress());

        let d3 =
            resolve_compute(ComputeMode::AutoGpu, Some("Vulkan"), TIER, &store, &mut p).unwrap();
        assert_eq!(d3.reason, GpuDecisionReason::MarkedBad, "{mode}: {d3:?}");
        let _ = std::fs::remove_dir_all(store.dir());
    }
}

/// A canary pass clears a `SIGKILL` strike: kills separated by a pass never
/// add up to a marker.
#[cfg(unix)]
#[test]
fn canary_pass_clears_a_sigkill_strike() {
    let store = store("sigkill-then-pass");
    let mut killed = prober("mock://gpu-sigkill", Duration::from_secs(10));
    let d = resolve_compute(
        ComputeMode::AutoGpu,
        Some("Vulkan"),
        TIER,
        &store,
        &mut killed,
    )
    .unwrap();
    assert_eq!(d.reason, GpuDecisionReason::CanaryKilled, "{d:?}");
    let device = d.device.clone().unwrap();
    // The same device (same fingerprint) passes once.
    let mut ok = prober("mock://gpu", Duration::from_secs(10));
    let d2 = resolve_compute(ComputeMode::AutoGpu, Some("Vulkan"), TIER, &store, &mut ok).unwrap();
    assert_eq!(d2.reason, GpuDecisionReason::CanaryPassed, "{d2:?}");
    assert_eq!(
        d2.device.as_ref().unwrap().fingerprint(),
        device.fingerprint()
    );
    let strikes = std::fs::read_dir(store.dir())
        .unwrap()
        .filter_map(Result::ok)
        .filter(|e| {
            e.file_name()
                .to_string_lossy()
                .starts_with(gpu::STRIKE_PREFIX)
        })
        .count();
    assert_eq!(strikes, 0, "the pass cleared the strike");
    assert!(!store.is_bad(&device.fingerprint(), Some(TIER)));
    let _ = std::fs::remove_dir_all(store.dir());
}

/// With a GPU backend compiled in (`vulkan` with Mesa `lavapipe` on Linux
/// CI, `metal` on macOS CI), real driver enumeration runs inside the
/// sandboxed worker. Enumeration needs no model file on disk.
#[test]
fn real_gpu_enumeration_runs_in_the_sandboxed_worker() {
    if !hw::gpu_backend_compiled() {
        eprintln!("skipped: no GPU backend compiled into this build");
        return;
    }
    let mut p = prober(
        "/nonexistent/llamacage-enumeration-only.gguf",
        Duration::from_secs(10),
    );
    p.enumerate_timeout = Duration::from_secs(120);
    let devices = p
        .enumerate()
        .expect("real enumeration inside the strict sandboxed worker");
    eprintln!(
        "{} devices: {devices:?}",
        hw::gpu_backend_name().unwrap_or("?")
    );
    for d in &devices {
        assert!(!d.backend.is_empty(), "{d:?}");
        if d.memory_total_bytes == 0 && d.description.is_empty() && d.name.is_empty() {
            // The virtual stub of a headless VM (GitHub's macOS runners):
            // reported, but never an offload candidate.
            assert!(!d.is_hardware_gpu(), "{d:?}");
        } else {
            assert!(!d.name.is_empty(), "{d:?}");
        }
    }
}
