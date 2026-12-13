// SPDX-License-Identifier: MIT OR Apache-2.0

//! Crash-safe GPU selection for [`ComputeMode::AutoGpu`].
//!
//! GPU drivers can crash, hang, or silently compute garbage, and a driver
//! crash inside the host process would take the host down. The host process
//! therefore never touches a GPU. Device enumeration and a throwaway canary
//! request run inside an isolated `--llamacage-worker` child (see
//! [`crate::worker::SubprocessGpuProber`]), and the decision is persisted:
//!
//! 1. An exclusive lock file (`gpu_probe.lock`) is held for the whole
//!    [`resolve_compute`], so concurrent host instances probe one at a time
//!    and never mistake another live probe for an interrupted one.
//! 2. A `gpu_probe_in_progress.json` sentinel (with the probing pid) is
//!    written atomically before enumeration and before each canary. A
//!    leftover sentinel means the host died mid-probe (a GPU hang that froze
//!    the session, a power loss). The first such interruption is recorded as
//!    a strike; a second consecutive one marks the device bad. A canary
//!    worker killed by an unsolicited `SIGKILL` after it verified the model
//!    (typically the host out-of-memory killer on an undersized GPU) is a
//!    strike in the same store, so it falls back to CPU once and is marked
//!    bad only when it happens twice in a row. A canary pass clears it.
//! 3. Software Vulkan renderers (`llvmpipe` / `lavapipe`, `SwiftShader`, the
//!    Microsoft Basic Render Driver) and non-GPU devices are rejected without
//!    a canary.
//! 4. Candidates are tried in preference order (discrete, then integrated).
//!    A device with a `bad_gpu` marker for the model tier is skipped; a
//!    device with a `good_gpu` pass marker for the tier and this build is
//!    used without a canary.
//! 5. Otherwise the canary loads the model with every layer offloaded and
//!    runs one short greedy request under a timeout. Only genuine GPU
//!    failures (a crash or timeout after the worker's sandbox report was
//!    verified, or an invalid answer) persist a `bad_gpu` marker keyed by
//!    `(fingerprint, model tier)`. Launch, sandbox, checksum, I/O, and
//!    handshake errors fall back to CPU without any marker.
//!
//! Every decision carries a machine-readable [`GpuDecisionReason`].

#![forbid(unsafe_code)]

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    ChatMessage, Completion, ComputeMode, EngineConfig, EngineError, FinishReason, GenerateRequest,
    ModelTier, SamplingParams, ThinkingMode, ToolChoice,
};

/// Layers offloaded when a GPU is selected (`llama.cpp` clamps to the model).
pub const GPU_ALL_LAYERS: u32 = 999;
/// Sentinel file present while a probe or canary is running.
pub const PROBE_SENTINEL: &str = "gpu_probe_in_progress.json";
/// Lock file held for the whole of [`resolve_compute`].
pub const PROBE_LOCK: &str = "gpu_probe.lock";
/// Prefix of persisted bad-device markers.
pub const BAD_MARKER_PREFIX: &str = "bad_gpu-";
/// Prefix of persisted pass markers.
pub const GOOD_MARKER_PREFIX: &str = "good_gpu-";
/// Prefix of interrupted-probe strike files.
pub const STRIKE_PREFIX: &str = "strike_gpu-";
/// Consecutive interrupted probes that mark a device bad.
pub const INTERRUPTED_STRIKES: u32 = 2;
/// Prompt of the canary request.
pub const CANARY_PROMPT: &str = "Reply with exactly one word: ready";
/// Expected canary answer (case-insensitive, surrounding punctuation ignored).
pub const CANARY_EXPECTED: &str = "ready";
/// Lowercase substrings that identify software renderers.
pub const SOFTWARE_RENDERER_MARKERS: &[&str] = &[
    "llvmpipe",
    "lavapipe",
    "softpipe",
    "swiftshader",
    "basic render driver",
    // Windows Advanced Rasterization Platform (the software D3D device).
    "warp",
    // Paravirtualized guest drivers (VirGL, virtio-gpu, VMware SVGA): a
    // host GPU behind a translation layer, never a trustworthy offload target.
    "virgl",
    "virtio",
    "vmware",
];

/// Kind of a `ggml` backend device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuDeviceType {
    /// Discrete GPU.
    Gpu,
    /// Integrated GPU.
    IntegratedGpu,
    /// CPU, accelerator, or another non-GPU device.
    Other,
}

/// One device reported by the worker (`ggml_backend_dev_*`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuDevice {
    /// Backend registry name (`Vulkan`, `Metal`, ...).
    pub backend: String,
    /// Device name (`Vulkan0`, `MTL0`, ...), used to pin the device.
    pub name: String,
    /// Human description (the driver's device name).
    pub description: String,
    /// Device kind.
    pub device_type: GpuDeviceType,
    /// Total device memory in bytes (0 when unknown).
    pub memory_total_bytes: u64,
}

impl GpuDevice {
    /// Stable fingerprint over backend, name, description, kind, and memory
    /// size: the first 16 bytes of a SHA-256, as lowercase hex.
    #[must_use]
    pub fn fingerprint(&self) -> String {
        let mut h = Sha256::new();
        for part in [
            self.backend.as_str(),
            self.name.as_str(),
            self.description.as_str(),
            match self.device_type {
                GpuDeviceType::Gpu => "gpu",
                GpuDeviceType::IntegratedGpu => "igpu",
                GpuDeviceType::Other => "other",
            },
        ] {
            h.update(part.as_bytes());
            h.update([0u8]);
        }
        h.update(self.memory_total_bytes.to_le_bytes());
        h.finalize()[..16]
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    }

    /// Whether this is a software rasterizer (never used for inference).
    #[must_use]
    pub fn is_software_renderer(&self) -> bool {
        let text = format!("{} {}", self.name, self.description).to_ascii_lowercase();
        SOFTWARE_RENDERER_MARKERS.iter().any(|m| text.contains(m))
    }

    /// Whether this device may be used for offload: a named GPU that is not
    /// a software renderer. A nameless device (for example the virtual Metal
    /// stub of a headless macOS VM) cannot be pinned with `gpu_device` and
    /// is never a candidate. An unknown memory size (0) is allowed.
    #[must_use]
    pub fn is_hardware_gpu(&self) -> bool {
        self.device_type != GpuDeviceType::Other
            && !self.name.trim().is_empty()
            && !self.is_software_renderer()
    }
}

/// Result of one canary run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum CanaryOutcome {
    /// The canary answered correctly in time.
    Passed,
    /// The worker died during load or generation, after its sandbox report
    /// was verified.
    Crashed {
        /// Detail.
        message: String,
    },
    /// Model loading or the generation exceeded its canary deadline, after
    /// the worker verified the model.
    TimedOut {
        /// Timeout in milliseconds.
        timeout_ms: u64,
    },
    /// The worker answered, but not with the expected text.
    InvalidOutput {
        /// Detail.
        message: String,
    },
    /// The worker was killed by an unsolicited `SIGKILL` after it verified
    /// the model (the host out-of-memory killer or an external kill). Not a
    /// GPU verdict by itself: one strike, and a `bad_gpu` marker only after
    /// [`INTERRUPTED_STRIKES`] consecutive strikes.
    Killed {
        /// Detail.
        message: String,
    },
    /// A typed error (launch, sandbox, checksum, I/O, handshake, model
    /// load). Never persisted as a `bad_gpu` marker.
    Failed {
        /// Cause.
        error: EngineError,
    },
}

impl CanaryOutcome {
    /// Whether this outcome is a genuine GPU failure worth persisting.
    #[must_use]
    pub fn is_gpu_failure(&self) -> bool {
        matches!(
            self,
            Self::Crashed { .. } | Self::TimedOut { .. } | Self::InvalidOutput { .. }
        )
    }
}

/// Runs enumeration and the canary somewhere isolated (a worker child).
pub trait GpuProber {
    /// List the devices visible to the compiled GPU backend.
    ///
    /// # Errors
    /// [`EngineError::WorkerExited`] or [`EngineError::Timeout`] only for a
    /// crash or hang after the worker's sandbox was verified; any other
    /// error is a launch or containment failure.
    fn enumerate(&mut self) -> Result<Vec<GpuDevice>, EngineError>;

    /// Load the model on `device` and run the canary request.
    fn canary(&mut self, device: &GpuDevice) -> CanaryOutcome;
}

/// Why [`resolve_compute`] chose what it chose.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuDecisionReason {
    /// `ComputeMode::CpuOnly` was requested.
    CpuRequested,
    /// No `vulkan` or `metal` feature in this build.
    NoGpuBackend,
    /// The enumeration worker failed or crashed.
    EnumerationFailed,
    /// An earlier enumeration crashed (persisted marker).
    EnumerationMarkedBad,
    /// No device at all.
    NoGpuDevice,
    /// Only software renderers or non-GPU devices were found.
    SoftwareRendererOnly,
    /// Every candidate has a persisted `bad_gpu` marker for this tier.
    MarkedBad,
    /// The canary crashed the worker.
    CanaryCrashed,
    /// The canary exceeded its timeout.
    CanaryTimedOut,
    /// The canary produced an invalid answer.
    CanaryInvalidOutput,
    /// The canary worker was killed by an unsolicited `SIGKILL` (a strike;
    /// the second consecutive one persists a `bad_gpu` marker).
    CanaryKilled,
    /// The canary failed with a typed (non-GPU) error.
    CanaryFailed,
    /// The canary passed; the GPU is used.
    CanaryPassed,
    /// A pass marker for this device, tier, and build exists; no canary ran.
    PassMarker,
}

/// Outcome of [`resolve_compute`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuDecision {
    /// Effective compute mode.
    pub compute: ComputeMode,
    /// The selected (or last tried) device.
    pub device: Option<GpuDevice>,
    /// Machine-readable reason.
    pub reason: GpuDecisionReason,
    /// Human detail.
    pub detail: String,
}

impl GpuDecision {
    fn cpu(reason: GpuDecisionReason, detail: impl Into<String>) -> Self {
        Self {
            compute: ComputeMode::CpuOnly,
            device: None,
            reason,
            detail: detail.into(),
        }
    }

    /// Apply the decision to an engine configuration: offload every layer to
    /// the selected device, or none.
    pub fn apply(&self, config: &mut EngineConfig) {
        match (&self.compute, &self.device) {
            (ComputeMode::AutoGpu, Some(d)) => {
                config.n_gpu_layers = GPU_ALL_LAYERS;
                // `ggml` device names never carry surrounding whitespace.
                config.gpu_device = Some(d.name.trim().to_owned());
            }
            _ => {
                config.n_gpu_layers = 0;
                config.gpu_device = None;
            }
        }
    }
}

/// A persisted bad-device marker.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BadGpuMarker {
    /// Device fingerprint (or `enumeration-<backend>`).
    pub fingerprint: String,
    /// Model tier the failure applies to (`None`: every tier, enumeration).
    #[serde(default)]
    pub model_tier: Option<ModelTier>,
    /// The device, when known.
    pub device: Option<GpuDevice>,
    /// Stable reason code (`canary_crashed`, `probe_interrupted`, ...).
    pub reason: String,
    /// Human detail.
    pub detail: String,
}

/// A persisted pass marker: the canary passed for this device, tier, and
/// build, so later starts skip it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GoodGpuMarker {
    /// Device fingerprint.
    pub fingerprint: String,
    /// Model tier.
    pub model_tier: ModelTier,
    /// `worker::BUILD_HASH` of the build that ran the canary.
    pub build_hash: String,
    /// The device.
    pub device: GpuDevice,
}

/// Contents of the probe sentinel.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct ProbeSentinel {
    /// Fingerprint under probe.
    fingerprint: String,
    /// Tier under probe (`None` during enumeration).
    #[serde(default)]
    model_tier: Option<ModelTier>,
    /// Device under probe (`None` during enumeration).
    device: Option<GpuDevice>,
    /// `enumeration` or `canary`.
    stage: String,
    /// Pid of the probing host.
    #[serde(default)]
    pid: u32,
}

/// Fingerprint used for the enumeration stage of a backend.
#[must_use]
pub fn enumeration_fingerprint(backend: &str) -> String {
    format!("enumeration-{}", backend.to_ascii_lowercase())
}

/// Directory of persisted GPU markers (owned by the host application).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuMarkerStore {
    dir: PathBuf,
}

/// Holds the exclusive probe lock; released on drop.
#[derive(Debug)]
pub struct ProbeLock {
    file: std::fs::File,
}

impl Drop for ProbeLock {
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
}

fn io_err(e: &std::io::Error) -> EngineError {
    EngineError::io(e)
}

fn valid_fingerprint(fp: &str) -> bool {
    !fp.is_empty()
        && fp.len() <= 64
        && fp
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

/// Marker file key: the fingerprint, plus the tier when the marker is
/// tier-specific.
fn marker_key(fp: &str, tier: Option<ModelTier>) -> String {
    match tier {
        Some(t) => format!("{fp}.{}", t.as_str().to_ascii_lowercase()),
        None => fp.to_owned(),
    }
}

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn sync_dir(dir: &Path) {
    #[cfg(unix)]
    if let Ok(d) = std::fs::File::open(dir) {
        let _ = d.sync_all();
    }
    #[cfg(not(unix))]
    let _ = dir;
}

impl GpuMarkerStore {
    /// Use `dir` (created on first write).
    #[must_use]
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    /// Marker directory.
    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn bad_path(&self, fp: &str, tier: Option<ModelTier>) -> PathBuf {
        self.dir
            .join(format!("{BAD_MARKER_PREFIX}{}.json", marker_key(fp, tier)))
    }

    fn good_path(&self, fp: &str, tier: ModelTier) -> PathBuf {
        self.dir.join(format!(
            "{GOOD_MARKER_PREFIX}{}.json",
            marker_key(fp, Some(tier))
        ))
    }

    fn strike_path(&self, fp: &str, tier: Option<ModelTier>) -> PathBuf {
        self.dir
            .join(format!("{STRIKE_PREFIX}{}.json", marker_key(fp, tier)))
    }

    /// Take the exclusive probe lock (blocking until another host instance
    /// finishes its probe).
    ///
    /// # Errors
    /// Filesystem failure.
    pub fn lock(&self) -> Result<ProbeLock, EngineError> {
        std::fs::create_dir_all(&self.dir).map_err(|e| io_err(&e))?;
        let file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(self.dir.join(PROBE_LOCK))
            .map_err(|e| io_err(&e))?;
        file.lock().map_err(|e| io_err(&e))?;
        Ok(ProbeLock { file })
    }

    fn write_atomic(&self, name: &str, bytes: &[u8]) -> Result<(), EngineError> {
        std::fs::create_dir_all(&self.dir).map_err(|e| io_err(&e))?;
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = self
            .dir
            .join(format!(".{name}.{}.{seq}.tmp", std::process::id()));
        {
            let mut f = std::fs::File::create(&tmp).map_err(|e| io_err(&e))?;
            f.write_all(bytes).map_err(|e| io_err(&e))?;
            f.sync_all().map_err(|e| io_err(&e))?;
        }
        std::fs::rename(&tmp, self.dir.join(name)).map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            io_err(&e)
        })?;
        // Persist the rename itself where directories can be synced.
        sync_dir(&self.dir);
        Ok(())
    }

    fn remove(&self, path: &Path) -> Result<(), EngineError> {
        match std::fs::remove_file(path) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(io_err(&e)),
            Err(_) => Ok(()),
            Ok(()) => {
                sync_dir(&self.dir);
                Ok(())
            }
        }
    }

    /// Whether `fingerprint` has a bad marker for `tier` (or a tier-wide
    /// marker when `tier` is `None`).
    #[must_use]
    pub fn is_bad(&self, fingerprint: &str, tier: Option<ModelTier>) -> bool {
        valid_fingerprint(fingerprint) && self.bad_path(fingerprint, tier).is_file()
    }

    /// Persist a bad marker.
    ///
    /// # Errors
    /// Invalid fingerprint or filesystem failure.
    pub fn mark_bad(&self, marker: &BadGpuMarker) -> Result<(), EngineError> {
        if !valid_fingerprint(&marker.fingerprint) {
            return Err(EngineError::InvalidRequest {
                message: format!("invalid gpu fingerprint {:?}", marker.fingerprint),
            });
        }
        let body = serde_json::to_vec_pretty(marker).map_err(|e| EngineError::Io {
            message: e.to_string(),
        })?;
        self.write_atomic(
            &format!(
                "{BAD_MARKER_PREFIX}{}.json",
                marker_key(&marker.fingerprint, marker.model_tier)
            ),
            &body,
        )?;
        // A bad verdict supersedes any earlier pass.
        if let Some(t) = marker.model_tier {
            self.remove(&self.good_path(&marker.fingerprint, t))?;
        }
        Ok(())
    }

    /// Read one bad marker.
    #[must_use]
    pub fn bad_marker(&self, fingerprint: &str, tier: Option<ModelTier>) -> Option<BadGpuMarker> {
        if !valid_fingerprint(fingerprint) {
            return None;
        }
        let bytes = std::fs::read(self.bad_path(fingerprint, tier)).ok()?;
        serde_json::from_slice(&bytes).ok()
    }

    /// Remove a bad marker (for example after a driver update).
    ///
    /// # Errors
    /// Filesystem failure other than "not found".
    pub fn clear_bad(&self, fingerprint: &str, tier: Option<ModelTier>) -> Result<(), EngineError> {
        if !valid_fingerprint(fingerprint) {
            return Ok(());
        }
        self.remove(&self.bad_path(fingerprint, tier))
    }

    /// The pass marker of `device` for `tier`, if it was written by this
    /// build (`worker::BUILD_HASH`).
    #[must_use]
    pub fn good_marker(&self, device: &GpuDevice, tier: ModelTier) -> Option<GoodGpuMarker> {
        let fp = device.fingerprint();
        let bytes = std::fs::read(self.good_path(&fp, tier)).ok()?;
        let m: GoodGpuMarker = serde_json::from_slice(&bytes).ok()?;
        (m.fingerprint == fp
            && m.model_tier == tier
            && m.build_hash == crate::worker::BUILD_HASH
            && &m.device == device)
            .then_some(m)
    }

    /// Persist a pass marker for `device` and `tier` under this build.
    ///
    /// # Errors
    /// Filesystem failure.
    pub fn mark_good(&self, device: &GpuDevice, tier: ModelTier) -> Result<(), EngineError> {
        let fp = device.fingerprint();
        let marker = GoodGpuMarker {
            fingerprint: fp.clone(),
            model_tier: tier,
            build_hash: crate::worker::BUILD_HASH.to_owned(),
            device: device.clone(),
        };
        let body = serde_json::to_vec_pretty(&marker).map_err(|e| EngineError::Io {
            message: e.to_string(),
        })?;
        self.write_atomic(
            &format!("{GOOD_MARKER_PREFIX}{}.json", marker_key(&fp, Some(tier))),
            &body,
        )?;
        self.remove(&self.strike_path(&fp, Some(tier)))
    }

    fn begin(
        &self,
        fingerprint: &str,
        tier: Option<ModelTier>,
        device: Option<&GpuDevice>,
        stage: &str,
    ) -> Result<(), EngineError> {
        let s = ProbeSentinel {
            fingerprint: fingerprint.to_owned(),
            model_tier: tier,
            device: device.cloned(),
            stage: stage.to_owned(),
            pid: std::process::id(),
        };
        let body = serde_json::to_vec(&s).map_err(|e| EngineError::Io {
            message: e.to_string(),
        })?;
        self.write_atomic(PROBE_SENTINEL, &body)
    }

    fn end(&self) -> Result<(), EngineError> {
        self.remove(&self.dir.join(PROBE_SENTINEL))
    }

    /// Whether a probe sentinel is present.
    #[must_use]
    pub fn probe_in_progress(&self) -> bool {
        self.dir.join(PROBE_SENTINEL).exists()
    }

    /// Handle a leftover sentinel (the host died mid-probe; the caller holds
    /// the probe lock, so no live probe owns it). The first interruption of
    /// a device records a strike; [`INTERRUPTED_STRIKES`] consecutive ones
    /// write a bad marker. An unreadable sentinel marks nothing but is still
    /// removed. Returns the bad marker written, if any.
    ///
    /// # Errors
    /// Filesystem failure.
    pub fn recover_interrupted_probe(&self) -> Result<Option<BadGpuMarker>, EngineError> {
        let path = self.dir.join(PROBE_SENTINEL);
        let bytes = match std::fs::read(&path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(io_err(&e)),
        };
        let sentinel = serde_json::from_slice::<ProbeSentinel>(&bytes)
            .ok()
            .filter(|s| valid_fingerprint(&s.fingerprint));
        let mut marker = None;
        if let Some(s) = sentinel {
            marker = self.record_strike(
                &s.fingerprint,
                s.model_tier,
                s.device,
                "probe_interrupted",
                |strikes| {
                    format!(
                        "{strikes} consecutive {} stages never finished (last pid {})",
                        s.stage, s.pid
                    )
                },
            )?;
        }
        self.end()?;
        Ok(marker)
    }

    /// Record one strike for `(fp, tier)`. The [`INTERRUPTED_STRIKES`]th
    /// consecutive strike writes a bad marker with `reason` and
    /// `detail(strikes)` and resets the count. Returns that marker, if any.
    fn record_strike(
        &self,
        fp: &str,
        tier: Option<ModelTier>,
        device: Option<GpuDevice>,
        reason: &str,
        detail: impl FnOnce(u32) -> String,
    ) -> Result<Option<BadGpuMarker>, EngineError> {
        let strike = self.strike_path(fp, tier);
        let strikes = std::fs::read_to_string(&strike)
            .ok()
            .and_then(|t| t.trim().parse::<u32>().ok())
            .unwrap_or(0)
            + 1;
        if strikes >= INTERRUPTED_STRIKES {
            let m = BadGpuMarker {
                fingerprint: fp.to_owned(),
                model_tier: tier,
                device,
                reason: reason.to_owned(),
                detail: detail(strikes),
            };
            self.mark_bad(&m)?;
            self.remove(&strike)?;
            return Ok(Some(m));
        }
        let name = strike
            .file_name()
            .and_then(|n| n.to_str())
            .map(str::to_owned)
            .unwrap_or_default();
        self.write_atomic(&name, strikes.to_string().as_bytes())?;
        Ok(None)
    }
}

/// The fixed canary request: greedy, no tools, no thinking, 8 tokens.
#[must_use]
pub fn canary_request() -> GenerateRequest {
    GenerateRequest {
        messages: vec![ChatMessage::User {
            content: CANARY_PROMPT.to_owned(),
        }],
        max_tokens: 8,
        thinking: ThinkingMode::Off,
        tool_choice: ToolChoice::None,
        sampling: SamplingParams::default(),
    }
}

/// Check a canary answer: a natural stop and the single word `ready`
/// (case-insensitive, surrounding whitespace and punctuation ignored).
///
/// # Errors
/// A description of what was wrong.
pub fn validate_canary(c: &Completion) -> Result<(), String> {
    if c.finish != Some(FinishReason::Stop) {
        return Err(format!("finish {:?}, expected stop", c.finish));
    }
    if !c.tool_calls.is_empty() {
        return Err("unexpected tool call".to_owned());
    }
    let word = c
        .text
        .trim()
        .trim_matches(|ch: char| ch.is_ascii_punctuation() || ch.is_whitespace())
        .to_ascii_lowercase();
    if word == CANARY_EXPECTED {
        Ok(())
    } else {
        let shown: String = c.text.chars().take(64).collect();
        Err(format!("answer {shown:?}, expected {CANARY_EXPECTED:?}"))
    }
}

fn outcome_reason(o: &CanaryOutcome) -> (GpuDecisionReason, &'static str, String) {
    match o {
        CanaryOutcome::Passed => (GpuDecisionReason::CanaryPassed, "", String::new()),
        CanaryOutcome::Crashed { message } => (
            GpuDecisionReason::CanaryCrashed,
            "canary_crashed",
            message.clone(),
        ),
        CanaryOutcome::TimedOut { timeout_ms } => (
            GpuDecisionReason::CanaryTimedOut,
            "canary_timed_out",
            format!("no valid answer within {timeout_ms} ms"),
        ),
        CanaryOutcome::InvalidOutput { message } => (
            GpuDecisionReason::CanaryInvalidOutput,
            "canary_invalid_output",
            message.clone(),
        ),
        CanaryOutcome::Killed { message } => (
            GpuDecisionReason::CanaryKilled,
            "canary_killed",
            message.clone(),
        ),
        CanaryOutcome::Failed { error } => (
            GpuDecisionReason::CanaryFailed,
            "canary_failed",
            error.to_string(),
        ),
    }
}

/// Decide between GPU offload and CPU, probing in isolation when needed.
///
/// `backend` names the compiled GPU backend (`Vulkan` or `Metal`) or is
/// `None` when no GPU feature is built. `tier` is the model tier the engine
/// will load; bad and pass markers are per tier.
///
/// # Errors
/// Only marker-store filesystem failures. Every GPU failure is a
/// [`ComputeMode::CpuOnly`] decision, never an error.
#[allow(clippy::too_many_lines)]
pub fn resolve_compute(
    requested: ComputeMode,
    backend: Option<&str>,
    tier: ModelTier,
    store: &GpuMarkerStore,
    prober: &mut dyn GpuProber,
) -> Result<GpuDecision, EngineError> {
    if requested == ComputeMode::CpuOnly {
        return Ok(GpuDecision::cpu(
            GpuDecisionReason::CpuRequested,
            "cpu_only requested",
        ));
    }
    let Some(backend) = backend else {
        return Ok(GpuDecision::cpu(
            GpuDecisionReason::NoGpuBackend,
            "built without the vulkan or metal feature",
        ));
    };
    // One prober at a time across every host instance sharing the store.
    let _lock = store.lock()?;
    store.recover_interrupted_probe()?;

    // Enumeration itself can crash a driver: guard it with the sentinel.
    let enum_fp = enumeration_fingerprint(backend);
    if store.is_bad(&enum_fp, None) {
        return Ok(GpuDecision::cpu(
            GpuDecisionReason::EnumerationMarkedBad,
            format!("{backend} enumeration previously failed"),
        ));
    }
    store.begin(&enum_fp, None, None, "enumeration")?;
    let devices = match prober.enumerate() {
        Ok(d) => {
            // The sentinel goes first, so a failed strike removal can never
            // leave it behind to be misread as an interruption.
            store.end()?;
            // A completed enumeration clears its interruption strike
            // (best effort), so non-consecutive interruptions months apart
            // never add up.
            let _ = store.remove(&store.strike_path(&enum_fp, None));
            d
        }
        Err(e) => {
            // Only a crash or hang of a verified worker is a driver verdict.
            if matches!(
                e,
                EngineError::WorkerExited { .. } | EngineError::Timeout { .. }
            ) {
                store.mark_bad(&BadGpuMarker {
                    fingerprint: enum_fp,
                    model_tier: None,
                    device: None,
                    reason: "enumeration_failed".to_owned(),
                    detail: e.to_string(),
                })?;
            }
            store.end()?;
            return Ok(GpuDecision::cpu(
                GpuDecisionReason::EnumerationFailed,
                e.to_string(),
            ));
        }
    };
    if devices.is_empty() {
        return Ok(GpuDecision::cpu(
            GpuDecisionReason::NoGpuDevice,
            "no device reported",
        ));
    }
    // Prefer a discrete GPU, then an integrated one; never software.
    let mut candidates: Vec<&GpuDevice> = devices.iter().filter(|d| d.is_hardware_gpu()).collect();
    candidates.sort_by_key(|d| u8::from(d.device_type != GpuDeviceType::Gpu));
    if candidates.is_empty() {
        let names: Vec<&str> = devices.iter().map(|d| d.description.as_str()).collect();
        return Ok(GpuDecision::cpu(
            GpuDecisionReason::SoftwareRendererOnly,
            format!("no hardware GPU among {names:?}"),
        ));
    }

    let mut last: Option<GpuDecision> = None;
    for device in candidates {
        let fp = device.fingerprint();
        if store.is_bad(&fp, Some(tier)) {
            last = Some(GpuDecision {
                compute: ComputeMode::CpuOnly,
                detail: format!(
                    "{} has a bad_gpu marker for {}",
                    device.description,
                    tier.as_str()
                ),
                device: Some(device.clone()),
                reason: GpuDecisionReason::MarkedBad,
            });
            continue;
        }
        if store.good_marker(device, tier).is_some() {
            return Ok(GpuDecision {
                compute: ComputeMode::AutoGpu,
                detail: format!(
                    "pass marker for {} ({}, this build)",
                    device.description,
                    tier.as_str()
                ),
                device: Some(device.clone()),
                reason: GpuDecisionReason::PassMarker,
            });
        }
        store.begin(&fp, Some(tier), Some(device), "canary")?;
        let outcome = prober.canary(device);
        let (reason, code, detail) = outcome_reason(&outcome);
        if reason == GpuDecisionReason::CanaryPassed {
            // `mark_good` also clears the strike; the sentinel is removed
            // even when that fails.
            let good = store.mark_good(device, tier);
            store.end()?;
            good?;
            return Ok(GpuDecision {
                compute: ComputeMode::AutoGpu,
                detail: format!("canary passed on {}", device.description),
                device: Some(device.clone()),
                reason,
            });
        }
        if outcome.is_gpu_failure() {
            store.mark_bad(&BadGpuMarker {
                fingerprint: fp.clone(),
                model_tier: Some(tier),
                device: Some(device.clone()),
                reason: code.to_owned(),
                detail: detail.clone(),
            })?;
        }
        store.end()?;
        if matches!(outcome, CanaryOutcome::Killed { .. }) {
            // An out-of-memory kill may be transient (another application
            // held the memory): fall back once, mark bad on the second
            // consecutive kill so an undersized GPU never OOM-loops.
            store.record_strike(&fp, Some(tier), Some(device.clone()), code, |n| {
                format!("{n} consecutive canary strikes, last: {detail}")
            })?;
        }
        last = Some(GpuDecision {
            compute: ComputeMode::CpuOnly,
            device: Some(device.clone()),
            reason,
            detail,
        });
    }
    Ok(last
        .unwrap_or_else(|| GpuDecision::cpu(GpuDecisionReason::NoGpuDevice, "no candidate device")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Usage;
    use std::collections::HashMap;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;

    const T: ModelTier = ModelTier::E2B;

    fn dev(name: &str, desc: &str, t: GpuDeviceType) -> GpuDevice {
        GpuDevice {
            backend: "Vulkan".into(),
            name: name.into(),
            description: desc.into(),
            device_type: t,
            memory_total_bytes: 8 << 30,
        }
    }

    struct Mock {
        devices: Result<Vec<GpuDevice>, EngineError>,
        outcome: CanaryOutcome,
        per_device: HashMap<String, CanaryOutcome>,
        canaries: usize,
        canaried: Vec<String>,
        enumerations: usize,
        sentinel_seen: bool,
        store: GpuMarkerStore,
        delay: std::time::Duration,
        active: Arc<AtomicUsize>,
        max_active: Arc<AtomicUsize>,
    }

    impl GpuProber for Mock {
        fn enumerate(&mut self) -> Result<Vec<GpuDevice>, EngineError> {
            self.enumerations += 1;
            self.sentinel_seen |= self.store.probe_in_progress();
            self.devices.clone()
        }
        fn canary(&mut self, device: &GpuDevice) -> CanaryOutcome {
            let now = self.active.fetch_add(1, Ordering::SeqCst) + 1;
            self.max_active.fetch_max(now, Ordering::SeqCst);
            std::thread::sleep(self.delay);
            self.canaries += 1;
            self.canaried.push(device.name.clone());
            self.sentinel_seen |= self.store.probe_in_progress();
            self.active.fetch_sub(1, Ordering::SeqCst);
            self.per_device
                .get(&device.name)
                .cloned()
                .unwrap_or_else(|| self.outcome.clone())
        }
    }

    fn temp_store(tag: &str) -> GpuMarkerStore {
        let dir = std::env::temp_dir().join(format!(
            "llamacage-gpu-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let _ = std::fs::remove_dir_all(&dir);
        GpuMarkerStore::new(dir)
    }

    fn mock(store: &GpuMarkerStore, devices: Vec<GpuDevice>, outcome: CanaryOutcome) -> Mock {
        Mock {
            devices: Ok(devices),
            outcome,
            per_device: HashMap::new(),
            canaries: 0,
            canaried: Vec::new(),
            enumerations: 0,
            sentinel_seen: false,
            store: store.clone(),
            delay: std::time::Duration::ZERO,
            active: Arc::new(AtomicUsize::new(0)),
            max_active: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn resolve(store: &GpuMarkerStore, m: &mut Mock, tier: ModelTier) -> GpuDecision {
        resolve_compute(ComputeMode::AutoGpu, Some("Vulkan"), tier, store, m).unwrap()
    }

    fn marker_files(store: &GpuMarkerStore, prefix: &str) -> Vec<String> {
        std::fs::read_dir(store.dir())
            .map(|d| {
                d.filter_map(Result::ok)
                    .map(|e| e.file_name().to_string_lossy().into_owned())
                    .filter(|n| n.starts_with(prefix))
                    .collect()
            })
            .unwrap_or_default()
    }

    #[test]
    fn software_renderers_are_recognized() {
        assert!(
            dev(
                "Vulkan0",
                "llvmpipe (LLVM 19.1.7, 256 bits)",
                GpuDeviceType::Gpu
            )
            .is_software_renderer()
        );
        assert!(
            dev(
                "Vulkan1",
                "Microsoft Basic Render Driver",
                GpuDeviceType::Gpu
            )
            .is_software_renderer()
        );
        let real = dev("Vulkan0", "AMD Radeon RX 7600", GpuDeviceType::Gpu);
        assert!(!real.is_software_renderer());
        assert!(real.is_hardware_gpu());
        assert!(!dev("CPU", "cpu", GpuDeviceType::Other).is_hardware_gpu());
        assert_eq!(real.fingerprint().len(), 32);
        assert_eq!(real.fingerprint(), real.clone().fingerprint());
        let other = GpuDevice {
            memory_total_bytes: 4 << 30,
            ..real.clone()
        };
        assert_ne!(real.fingerprint(), other.fingerprint());
    }

    /// The virtual Metal device of a headless macOS VM is nameless and is
    /// never an offload candidate; a named GPU with an unknown memory size
    /// still is.
    #[test]
    fn nameless_devices_are_never_hardware_gpus() {
        let stub = GpuDevice {
            backend: "MTL".into(),
            name: String::new(),
            description: String::new(),
            device_type: GpuDeviceType::Gpu,
            memory_total_bytes: 0,
        };
        assert!(!stub.is_hardware_gpu());
        let blank = GpuDevice {
            name: "  ".into(),
            ..stub.clone()
        };
        assert!(!blank.is_hardware_gpu());
        let named = GpuDevice {
            name: "MTL0".into(),
            description: "Apple M1".into(),
            ..stub
        };
        assert!(named.is_hardware_gpu());
        assert_eq!(named.memory_total_bytes, 0);
    }

    #[test]
    fn crash_persists_bad_gpu_and_falls_back_to_cpu() {
        let store = temp_store("crash");
        let gpu = dev("Vulkan0", "Mock GPU", GpuDeviceType::Gpu);
        let mut m = mock(
            &store,
            vec![gpu.clone()],
            CanaryOutcome::Crashed {
                message: "worker exited (signal 6)".into(),
            },
        );
        let d = resolve(&store, &mut m, T);
        assert_eq!(d.compute, ComputeMode::CpuOnly);
        assert_eq!(d.reason, GpuDecisionReason::CanaryCrashed);
        assert!(m.sentinel_seen, "sentinel must exist while probing");
        assert!(!store.probe_in_progress(), "sentinel removed afterwards");
        assert!(store.is_bad(&gpu.fingerprint(), Some(T)));
        assert_eq!(
            store
                .bad_marker(&gpu.fingerprint(), Some(T))
                .unwrap()
                .reason,
            "canary_crashed"
        );
        let mut cfg = EngineConfig::from_profile(
            &crate::hw::select_profile(
                &crate::HardwareFacts {
                    total_ram_bytes: 16 << 30,
                    available_ram_bytes: 8 << 30,
                    physical_cores: 8,
                    performance_cores: None,
                },
                crate::ModelTierOverride::E2B,
                ComputeMode::AutoGpu,
            )
            .unwrap(),
            PathBuf::from("m.gguf"),
            &"0".repeat(64),
            "",
            vec![],
        );
        cfg.n_gpu_layers = GPU_ALL_LAYERS;
        d.apply(&mut cfg);
        assert_eq!((cfg.n_gpu_layers, cfg.gpu_device.as_deref()), (0, None));

        // Second start: the marker short-circuits, no canary runs again.
        let mut m2 = mock(&store, vec![gpu.clone()], CanaryOutcome::Passed);
        let d2 = resolve(&store, &mut m2, T);
        assert_eq!(d2.reason, GpuDecisionReason::MarkedBad);
        assert_eq!(d2.compute, ComputeMode::CpuOnly);
        assert_eq!(m2.canaries, 0);

        // Clearing the marker allows a new probe.
        store.clear_bad(&gpu.fingerprint(), Some(T)).unwrap();
        let d3 = resolve(&store, &mut m2, T);
        assert_eq!(d3.compute, ComputeMode::AutoGpu);
        d3.apply(&mut cfg);
        assert_eq!(cfg.n_gpu_layers, GPU_ALL_LAYERS);
        assert_eq!(cfg.gpu_device.as_deref(), Some("Vulkan0"));
        let _ = std::fs::remove_dir_all(store.dir());
    }

    #[test]
    fn timeout_and_invalid_output_are_marked_bad() {
        for (outcome, reason, code) in [
            (
                CanaryOutcome::TimedOut { timeout_ms: 100 },
                GpuDecisionReason::CanaryTimedOut,
                "canary_timed_out",
            ),
            (
                CanaryOutcome::InvalidOutput {
                    message: "garbage".into(),
                },
                GpuDecisionReason::CanaryInvalidOutput,
                "canary_invalid_output",
            ),
        ] {
            let store = temp_store(code);
            let gpu = dev("Vulkan0", "Mock GPU", GpuDeviceType::Gpu);
            let mut m = mock(&store, vec![gpu.clone()], outcome);
            let d = resolve(&store, &mut m, T);
            assert_eq!((d.compute, d.reason), (ComputeMode::CpuOnly, reason));
            assert_eq!(
                store
                    .bad_marker(&gpu.fingerprint(), Some(T))
                    .unwrap()
                    .reason,
                code
            );
            let _ = std::fs::remove_dir_all(store.dir());
        }
    }

    #[test]
    fn non_gpu_errors_never_write_bad_markers() {
        for error in [
            EngineError::Sandbox {
                message: "landlock required but partially_enforced".into(),
            },
            EngineError::Io {
                message: "permission denied".into(),
            },
            EngineError::ChecksumMismatch {
                expected: "a".into(),
                actual: "b".into(),
            },
            EngineError::WorkerHandshake {
                expected_build_hash: "a".into(),
                expected_protocol: 4,
                got_build_hash: "b".into(),
                got_protocol: 4,
            },
            EngineError::ModelLoad {
                message: "vk alloc".into(),
            },
        ] {
            let store = temp_store("nongpu");
            let gpu = dev("Vulkan0", "Mock GPU", GpuDeviceType::Gpu);
            let mut m = mock(
                &store,
                vec![gpu.clone()],
                CanaryOutcome::Failed {
                    error: error.clone(),
                },
            );
            let d = resolve(&store, &mut m, T);
            assert_eq!(d.compute, ComputeMode::CpuOnly, "{error:?}");
            assert_eq!(d.reason, GpuDecisionReason::CanaryFailed);
            assert!(
                marker_files(&store, BAD_MARKER_PREFIX).is_empty(),
                "{error:?}"
            );
            // The next start probes again instead of being poisoned.
            let mut m2 = mock(&store, vec![gpu], CanaryOutcome::Passed);
            assert_eq!(resolve(&store, &mut m2, T).compute, ComputeMode::AutoGpu);
            let _ = std::fs::remove_dir_all(store.dir());
        }
        // Enumeration: a launch or sandbox error marks nothing either.
        let store = temp_store("nongpu-enum");
        let mut m = mock(&store, vec![], CanaryOutcome::Passed);
        m.devices = Err(EngineError::Sandbox {
            message: "worker failed before its sandbox was verified".into(),
        });
        let d = resolve(&store, &mut m, T);
        assert_eq!(d.reason, GpuDecisionReason::EnumerationFailed);
        assert!(!store.is_bad(&enumeration_fingerprint("Vulkan"), None));
        let _ = std::fs::remove_dir_all(store.dir());
    }

    #[test]
    fn pass_marker_skips_the_canary_on_the_next_start() {
        let store = temp_store("pass");
        let gpu = dev("Vulkan0", "Mock GPU", GpuDeviceType::Gpu);
        let mut m = mock(&store, vec![gpu.clone()], CanaryOutcome::Passed);
        let d = resolve(&store, &mut m, T);
        assert_eq!(d.reason, GpuDecisionReason::CanaryPassed);
        let good = store.good_marker(&gpu, T).unwrap();
        assert_eq!(good.build_hash, crate::worker::BUILD_HASH);
        let d2 = resolve(&store, &mut m, T);
        assert_eq!(d2.reason, GpuDecisionReason::PassMarker);
        assert_eq!(d2.compute, ComputeMode::AutoGpu);
        assert_eq!(m.canaries, 1, "no second canary");
        // Another tier is probed on its own.
        let d3 = resolve(&store, &mut m, ModelTier::E4B);
        assert_eq!(d3.reason, GpuDecisionReason::CanaryPassed);
        assert_eq!(m.canaries, 2);
        // A marker written by another build is ignored.
        let stale = GoodGpuMarker {
            build_hash: "another-build".into(),
            ..good
        };
        std::fs::write(
            store.good_path(&gpu.fingerprint(), T),
            serde_json::to_vec(&stale).unwrap(),
        )
        .unwrap();
        assert!(store.good_marker(&gpu, T).is_none());
        assert_eq!(
            resolve(&store, &mut m, T).reason,
            GpuDecisionReason::CanaryPassed
        );
        assert_eq!(m.canaries, 3);
        let _ = std::fs::remove_dir_all(store.dir());
    }

    #[test]
    fn e4b_bad_marker_does_not_block_e2b() {
        let store = temp_store("tier");
        let gpu = dev("Vulkan0", "4 GB dGPU", GpuDeviceType::Gpu);
        let mut m = mock(
            &store,
            vec![gpu.clone()],
            CanaryOutcome::Crashed {
                message: "VRAM exhausted".into(),
            },
        );
        let d = resolve(&store, &mut m, ModelTier::E4B);
        assert_eq!(d.reason, GpuDecisionReason::CanaryCrashed);
        assert!(store.is_bad(&gpu.fingerprint(), Some(ModelTier::E4B)));
        assert!(!store.is_bad(&gpu.fingerprint(), Some(ModelTier::E2B)));
        let mut m2 = mock(&store, vec![gpu.clone()], CanaryOutcome::Passed);
        let d2 = resolve(&store, &mut m2, ModelTier::E2B);
        assert_eq!(d2.compute, ComputeMode::AutoGpu);
        assert_eq!(m2.canaries, 1);
        let d3 = resolve(&store, &mut m2, ModelTier::E4B);
        assert_eq!(d3.reason, GpuDecisionReason::MarkedBad);
        let _ = std::fs::remove_dir_all(store.dir());
    }

    #[test]
    fn concurrent_resolutions_are_serialized_by_the_lock() {
        let store = temp_store("lock");
        let gpu = dev("Vulkan0", "Mock GPU", GpuDeviceType::Gpu);
        let active = Arc::new(AtomicUsize::new(0));
        let max_active = Arc::new(AtomicUsize::new(0));
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let store = store.clone();
                let gpu = gpu.clone();
                let active = active.clone();
                let max_active = max_active.clone();
                std::thread::spawn(move || {
                    let mut m = mock(&store, vec![gpu], CanaryOutcome::Passed);
                    m.delay = std::time::Duration::from_millis(150);
                    m.active = active;
                    m.max_active = max_active;
                    let d = resolve(&store, &mut m, T);
                    (d, m.canaries)
                })
            })
            .collect();
        let results: Vec<(GpuDecision, usize)> =
            handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert_eq!(max_active.load(Ordering::SeqCst), 1, "probes overlapped");
        // Exactly one canary ran; every other instance saw its pass marker
        // and never a live sentinel misread as an interruption.
        assert_eq!(results.iter().map(|(_, c)| c).sum::<usize>(), 1);
        assert!(
            results
                .iter()
                .all(|(d, _)| d.compute == ComputeMode::AutoGpu)
        );
        assert!(marker_files(&store, BAD_MARKER_PREFIX).is_empty());
        assert!(marker_files(&store, STRIKE_PREFIX).is_empty());
        let _ = std::fs::remove_dir_all(store.dir());
    }

    #[test]
    fn crashing_dgpu_falls_back_to_a_healthy_igpu() {
        let store = temp_store("fallback");
        let dgpu = dev("Vulkan0", "Discrete", GpuDeviceType::Gpu);
        let igpu = dev("Vulkan1", "Integrated", GpuDeviceType::IntegratedGpu);
        let mut m = mock(
            &store,
            vec![igpu.clone(), dgpu.clone()],
            CanaryOutcome::Passed,
        );
        m.per_device.insert(
            "Vulkan0".into(),
            CanaryOutcome::Crashed {
                message: "signal 11".into(),
            },
        );
        let d = resolve(&store, &mut m, T);
        assert_eq!(d.compute, ComputeMode::AutoGpu);
        assert_eq!(d.device.as_ref().unwrap().name, "Vulkan1");
        assert_eq!(m.canaried, vec!["Vulkan0", "Vulkan1"], "discrete first");
        assert!(store.is_bad(&dgpu.fingerprint(), Some(T)));
        // Next start: the bad dGPU is skipped, the iGPU pass marker is used.
        let d2 = resolve(&store, &mut m, T);
        assert_eq!(d2.reason, GpuDecisionReason::PassMarker);
        assert_eq!(d2.device.unwrap().name, "Vulkan1");
        assert_eq!(m.canaries, 2);
        let _ = std::fs::remove_dir_all(store.dir());
    }

    #[test]
    fn lavapipe_only_is_rejected_without_a_canary() {
        let store = temp_store("lvp");
        let mut m = mock(
            &store,
            vec![dev(
                "Vulkan0",
                "llvmpipe (LLVM 19.1.7, 256 bits)",
                GpuDeviceType::Gpu,
            )],
            CanaryOutcome::Passed,
        );
        let d = resolve(&store, &mut m, T);
        assert_eq!(d.reason, GpuDecisionReason::SoftwareRendererOnly);
        assert_eq!(d.compute, ComputeMode::CpuOnly);
        assert_eq!(m.canaries, 0);
        let _ = std::fs::remove_dir_all(store.dir());
    }

    #[test]
    fn hardware_gpu_is_preferred_over_software_and_integrated() {
        let store = temp_store("prefer");
        let mut m = mock(
            &store,
            vec![
                dev("Vulkan0", "llvmpipe", GpuDeviceType::Gpu),
                dev("Vulkan1", "Intel UHD", GpuDeviceType::IntegratedGpu),
                dev("Vulkan2", "NVIDIA RTX", GpuDeviceType::Gpu),
            ],
            CanaryOutcome::Passed,
        );
        let d = resolve(&store, &mut m, T);
        assert_eq!(d.compute, ComputeMode::AutoGpu);
        assert_eq!(d.device.unwrap().name, "Vulkan2");
        let _ = std::fs::remove_dir_all(store.dir());
    }

    #[test]
    fn two_consecutive_interrupted_probes_mark_the_device_bad() {
        let store = temp_store("interrupted");
        let gpu = dev("Vulkan0", "Mock GPU", GpuDeviceType::Gpu);
        let hang = |store: &GpuMarkerStore| {
            // Simulate a host that died mid-canary.
            store
                .begin(&gpu.fingerprint(), Some(T), Some(&gpu), "canary")
                .unwrap();
        };
        // First interruption: a strike only; the device is probed again.
        hang(&store);
        let mut m = mock(&store, vec![gpu.clone()], CanaryOutcome::Passed);
        let d = resolve(&store, &mut m, T);
        assert_eq!(d.reason, GpuDecisionReason::CanaryPassed);
        assert_eq!(m.canaries, 1);
        // A pass clears the strike, so two non-consecutive interruptions
        // never add up.
        store.clear_good_for_test(&gpu, T);
        hang(&store);
        assert!(store.recover_interrupted_probe().unwrap().is_none());
        hang(&store);
        let marker = store.recover_interrupted_probe().unwrap().unwrap();
        assert_eq!(marker.reason, "probe_interrupted");
        let mut m2 = mock(&store, vec![gpu.clone()], CanaryOutcome::Passed);
        let d2 = resolve(&store, &mut m2, T);
        assert_eq!(d2.reason, GpuDecisionReason::MarkedBad);
        assert_eq!(m2.canaries, 0);

        // A host that died twice during enumeration disables the backend.
        let store2 = temp_store("interrupted-enum");
        let mut m3 = mock(&store2, vec![gpu], CanaryOutcome::Passed);
        for _ in 0..INTERRUPTED_STRIKES {
            store2
                .begin(
                    &enumeration_fingerprint("Vulkan"),
                    None,
                    None,
                    "enumeration",
                )
                .unwrap();
            store2.recover_interrupted_probe().unwrap();
        }
        let d3 = resolve(&store2, &mut m3, T);
        assert_eq!(d3.reason, GpuDecisionReason::EnumerationMarkedBad);
        assert_eq!(m3.enumerations, 0);
        let _ = std::fs::remove_dir_all(store.dir());
        let _ = std::fs::remove_dir_all(store2.dir());
    }

    /// An unsolicited `SIGKILL` of the canary is a strike: the first one
    /// falls back to CPU without a marker and the device is probed again;
    /// the second consecutive one persists `bad_gpu`. A pass in between
    /// clears the strike.
    #[test]
    fn repeated_canary_kills_mark_the_device_bad_on_the_second_strike() {
        let store = temp_store("killed");
        let gpu = dev("Vulkan0", "Mock GPU", GpuDeviceType::Gpu);
        let killed = || CanaryOutcome::Killed {
            message: "killed by SIGKILL".into(),
        };
        let mut m = mock(&store, vec![gpu.clone()], killed());
        let d = resolve(&store, &mut m, T);
        assert_eq!(d.reason, GpuDecisionReason::CanaryKilled);
        assert_eq!(d.compute, ComputeMode::CpuOnly);
        assert!(!store.is_bad(&gpu.fingerprint(), Some(T)));
        assert_eq!(marker_files(&store, STRIKE_PREFIX).len(), 1);
        assert!(!store.probe_in_progress());
        // A pass clears the strike.
        let mut ok = mock(&store, vec![gpu.clone()], CanaryOutcome::Passed);
        assert_eq!(
            resolve(&store, &mut ok, T).reason,
            GpuDecisionReason::CanaryPassed
        );
        assert!(marker_files(&store, STRIKE_PREFIX).is_empty());
        store.clear_good_for_test(&gpu, T);
        // Two consecutive kills: strike, then a persisted marker.
        let d1 = resolve(&store, &mut m, T);
        assert_eq!(d1.reason, GpuDecisionReason::CanaryKilled);
        assert!(!store.is_bad(&gpu.fingerprint(), Some(T)));
        let d2 = resolve(&store, &mut m, T);
        assert_eq!(d2.reason, GpuDecisionReason::CanaryKilled);
        let marker = store.bad_marker(&gpu.fingerprint(), Some(T)).unwrap();
        assert_eq!(marker.reason, "canary_killed");
        assert!(marker_files(&store, STRIKE_PREFIX).is_empty());
        assert_eq!(m.canaries, 3);
        // The next start never runs the canary again.
        let d3 = resolve(&store, &mut m, T);
        assert_eq!(d3.reason, GpuDecisionReason::MarkedBad);
        assert_eq!(m.canaries, 3);
        let _ = std::fs::remove_dir_all(store.dir());
    }

    /// Interrupt enumeration once, enumerate successfully once, interrupt it
    /// once more: the strikes were not consecutive, so no marker is written.
    #[test]
    fn successful_enumeration_clears_the_interruption_strike() {
        let store = temp_store("enum-strike");
        let enum_fp = enumeration_fingerprint("Vulkan");
        let interrupt = |store: &GpuMarkerStore| {
            store.begin(&enum_fp, None, None, "enumeration").unwrap();
        };
        interrupt(&store);
        let mut m = mock(&store, vec![], CanaryOutcome::Passed);
        let d = resolve(&store, &mut m, T);
        assert_eq!(d.reason, GpuDecisionReason::NoGpuDevice, "{d:?}");
        assert_eq!(m.enumerations, 1);
        assert!(
            marker_files(&store, STRIKE_PREFIX).is_empty(),
            "a completed enumeration clears its strike"
        );
        interrupt(&store);
        let mut m2 = mock(&store, vec![], CanaryOutcome::Passed);
        let d2 = resolve(&store, &mut m2, T);
        assert_eq!(d2.reason, GpuDecisionReason::NoGpuDevice, "{d2:?}");
        assert_eq!(m2.enumerations, 1);
        assert!(!store.is_bad(&enum_fp, None));
        assert!(marker_files(&store, "bad_gpu-").is_empty());
        let _ = std::fs::remove_dir_all(store.dir());
    }

    #[test]
    fn enumeration_crash_is_persisted() {
        let store = temp_store("enumfail");
        let mut m = mock(&store, vec![], CanaryOutcome::Passed);
        m.devices = Err(EngineError::WorkerExited {
            message: "signal 11".into(),
        });
        let d = resolve(&store, &mut m, T);
        assert_eq!(d.reason, GpuDecisionReason::EnumerationFailed);
        assert!(store.is_bad(&enumeration_fingerprint("Vulkan"), None));
        let d2 = resolve(&store, &mut m, T);
        assert_eq!(d2.reason, GpuDecisionReason::EnumerationMarkedBad);
        assert_eq!(m.enumerations, 1);
        let _ = std::fs::remove_dir_all(store.dir());
    }

    #[test]
    fn cpu_requests_and_cpu_builds_never_probe() {
        let store = temp_store("cpu");
        let mut m = mock(&store, vec![], CanaryOutcome::Passed);
        let d = resolve_compute(ComputeMode::CpuOnly, Some("Vulkan"), T, &store, &mut m).unwrap();
        assert_eq!(d.reason, GpuDecisionReason::CpuRequested);
        let d = resolve_compute(ComputeMode::AutoGpu, None, T, &store, &mut m).unwrap();
        assert_eq!(d.reason, GpuDecisionReason::NoGpuBackend);
        assert_eq!(m.enumerations + m.canaries, 0);
        assert!(!store.dir().exists(), "nothing persisted");
    }

    #[test]
    fn canary_validation() {
        let mut c = Completion {
            text: " Ready.\n".into(),
            finish: Some(FinishReason::Stop),
            usage: Usage::default(),
            ..Completion::default()
        };
        assert!(validate_canary(&c).is_ok());
        c.text = "\u{fffd}\u{fffd}<pad><pad>".into();
        assert!(validate_canary(&c).is_err());
        c.text = "ready".into();
        c.finish = None;
        assert!(validate_canary(&c).is_err());
    }

    #[test]
    fn fingerprints_are_path_safe() {
        let store = temp_store("pathsafe");
        assert!(!store.is_bad("../../etc/passwd", None));
        assert!(
            store
                .mark_bad(&BadGpuMarker {
                    fingerprint: "../x".into(),
                    model_tier: None,
                    device: None,
                    reason: "x".into(),
                    detail: String::new(),
                })
                .is_err()
        );
    }

    impl GpuMarkerStore {
        fn clear_good_for_test(&self, device: &GpuDevice, tier: ModelTier) {
            let _ = std::fs::remove_file(self.good_path(&device.fingerprint(), tier));
        }
    }
}
