// SPDX-License-Identifier: MIT OR Apache-2.0

//! Self-exec inference worker (`--llamacage-worker`) and its parent-side client.
//!
//! # Protocol
//!
//! Frames are `u32` little-endian length followed by that many bytes of
//! UTF-8 JSON ([`write_frame`], [`read_frame`], at most
//! [`MAX_FRAME_BYTES`]). The worker speaks first with
//! [`FromWorker::Hello`] carrying `(build_hash, protocol_version)`; the
//! parent refuses any mismatch, then sends [`ToWorker::Init`].
//!
//! # Worker start-up order ([`run_stdio_worker_with`])
//!
//! 1. Close every inherited descriptor `>= 3` (`close_range`).
//! 2. `dup(1)` to a private close-on-exec protocol descriptor, then
//!    `dup2(2, 1)`, so any `printf` from `ggml` or drivers lands on stderr,
//!    never in frames.
//! 3. Fail closed unless the parent pid is present in the environment and
//!    equals `getppid()`; on Linux arm `PR_SET_PDEATHSIG(SIGKILL)` first.
//!    On macOS a `kqueue` watchdog thread (`EVFILT_PROC`, `NOTE_EXIT` on
//!    the parent) is started here, before any engine or driver code runs.
//! 4. Send `Hello`, read `Init`.
//! 5. Platform sandbox (see `README.md`, Worker sandbox per OS), then
//!    [`FromWorker::Sandboxed`] with the report, so the parent verifies the
//!    containment before any model or GPU driver code runs:
//!    - Linux, while the process is still single-threaded: Landlock (ABI 4
//!      or newer; read-only access to the model file only, no other
//!      filesystem access, no TCP; ABI 6 adds scoped signals and abstract
//!      sockets), then a seccomp filter installed with `TSYNC` (see
//!      [`seccomp`]) that denies every socket, process creation other than
//!      threads, exec, signals to other processes, and metadata writes.
//!    - macOS: `sandbox_init` with a deny-default profile (see [`sbpl`]):
//!      no network, reads limited to the model file and system libraries,
//!      verified by self-tests before `Ready`.
//!    - Windows: the parent launched the worker suspended inside an
//!      AppContainer with zero capabilities (no network) and a Job Object
//!      (`KILL_ON_JOB_CLOSE`, one active process) before resuming it; the
//!      worker confirms its AppContainer token and applies process
//!      mitigation policies.
//! 6. Build the engine: the model file is hashed and verified, then
//!    [`FromWorker::ModelVerified`] is sent immediately before
//!    `llama_model_load_from_file` and any GPU offload begin, so the parent
//!    can tell a slow cold-disk hash from a driver hang or crash. Then send
//!    `Ready` and start the stdin reader thread.
//!
//! Instead of `Init`, the parent may send [`ToWorker::ListDevices`]: the
//! worker applies the same sandbox, enumerates the compiled GPU backend's
//! devices, answers [`FromWorker::Devices`], and exits. This keeps driver
//! initialization (which can crash) out of the host process; see
//! [`crate::gpu`].
//!
//! The reader thread handles `Cancel(request_id)`: a running request gets
//! its cancel flag set (polled by `llama_set_abort_callback`); a queued
//! request is answered `Failed { Cancelled }` immediately and never runs.
//! End of stdin exits the process on every OS with `_exit`, so no C++ static
//! destructor runs while the engine thread is inside `llama_decode`.
//!
//! # Parent side ([`SubprocessBackend`])
//!
//! A long-lived supervisor thread spawns the child with a cleared
//! environment (on Linux by executing `/proc/self/exe` directly), so
//! `PR_SET_PDEATHSIG` is tied to a thread that lives as long as the backend.
//! Paths sent in `Init` are canonical and absolute.
//! Every frame to the child goes through a per-child writer thread fed by a
//! bounded queue, so no caller, the supervisor, or `Drop` ever blocks on a
//! child that stopped reading its stdin; killing the child unblocks the
//! writer (`EPIPE`).
//! On Windows the spawn is `CREATE_SUSPENDED`, the process is assigned to a
//! Job Object, and only then resumed; only the three stdio pipe handles are
//! inherited (`PROC_THREAD_ATTRIBUTE_HANDLE_LIST`).
//! The parent refuses a `Ready` whose sandbox report is weaker than the
//! policy demands. A reader thread dispatches frames by `request_id` without
//! ever blocking on a consumer, a drain thread consumes child stderr in
//! bounded lines, and a cancelled request that does not finish within the
//! cancel timeout gets the child killed and respawned with backoff and a
//! retry cap.

use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::path::PathBuf;
use std::process::ExitCode;
#[cfg(not(windows))]
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError, Sender, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::backend_llama::LlamaBackend;
use crate::gpu::{CanaryOutcome, GpuDevice, GpuProber};
use crate::{
    CancelHandle, DEFAULT_STREAM_CAPACITY, EngineConfig, EngineError, EventSink, GenerateRequest,
    GenerationStream, InferenceBackend, StreamEvent, ToolSpec, stream_channel,
};

pub mod sbpl;
mod winsec;

#[cfg(target_os = "macos")]
mod macos;
#[cfg(windows)]
mod windows;

/// Wire protocol version.
pub const PROTOCOL_VERSION: u32 = 5;
/// Deterministic hash of this crate's sources (see `build.rs`).
pub const BUILD_HASH: &str = env!("LLAMACAGE_BUILD_HASH");
/// Command-line flag that selects worker mode.
pub const WORKER_FLAG: &str = "--llamacage-worker";
/// Environment variable carrying the expected parent pid (required).
pub const PARENT_PID_ENV: &str = "LLAMACAGE_PARENT_PID";
/// Maximum frame payload.
pub const MAX_FRAME_BYTES: u32 = 16 << 20;
/// Maximum bytes kept per child stderr line.
pub const MAX_STDERR_LINE: usize = 8 << 10;
/// Respawns allowed within [`RESPAWN_WINDOW`] before the backend gives up.
pub const MAX_RESPAWNS: usize = 5;
/// Sliding window for [`MAX_RESPAWNS`].
pub const RESPAWN_WINDOW: Duration = Duration::from_secs(60);
/// Frames that may wait for the per-child stdin writer before a request is
/// refused with [`EngineError::Busy`].
pub const WRITE_QUEUE_FRAMES: usize = 64;
/// Largest `Text` or `Thought` delta accepted from a worker in one event.
pub const MAX_EVENT_DELTA_BYTES: usize = 64 << 10;
/// Lowest Landlock ABI accepted by a strict Linux policy (Linux 6.7:
/// filesystem plus TCP rules). Signals to other processes and every socket
/// are additionally denied by seccomp, so ABI 4 and 5 kernels (for example
/// Ubuntu 24.04 LTS) are strict too; ABI 6 adds Landlock scopes.
pub const MIN_STRICT_LANDLOCK_ABI: u32 = 4;
/// How often the supervisor checks that the child process is still alive
/// (in addition to the end of its protocol stream).
const CHILD_POLL: Duration = Duration::from_millis(250);
/// Granularity of the parent's waits during spawn (shutdown checks).
const SPAWN_POLL: Duration = Duration::from_millis(50);

/// Worker process exit codes.
pub mod exit_code {
    /// Clean exit: end of stdin, `Shutdown`, or the parent closed the pipe.
    pub const OK: u8 = 0;
    /// The protocol descriptor could not be set up.
    pub const PROTOCOL_FD: u8 = 70;
    /// Parent pid missing, unparsable, or not our parent; or death signal failed.
    pub const ORPHAN_GUARD: u8 = 71;
    /// The first parent frame was not `Init`.
    pub const BAD_INIT: u8 = 72;
    /// The sandbox could not be applied as required.
    pub const SANDBOX: u8 = 73;
    /// The engine failed to start.
    pub const ENGINE: u8 = 74;
    /// A worker thread could not be spawned.
    pub const THREAD: u8 = 75;
    /// A malformed or unexpected frame arrived after init.
    pub const PROTOCOL_ERROR: u8 = 76;
}

/// Parent to worker messages.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ToWorker {
    /// Engine configuration and sandbox policy (once, after `Hello`).
    Init {
        /// Engine configuration.
        config: EngineConfig,
        /// Sandbox policy.
        sandbox: SandboxPolicy,
    },
    /// Alternative to `Init`: sandbox, list the GPU devices, answer
    /// [`FromWorker::Devices`], and exit.
    ListDevices {
        /// Engine configuration (backend directory, mock selection in tests).
        config: EngineConfig,
        /// Sandbox policy.
        sandbox: SandboxPolicy,
    },
    /// Start a request.
    Generate {
        /// Parent-assigned id.
        request_id: u64,
        /// Request.
        request: GenerateRequest,
    },
    /// Cancel a queued or running request.
    Cancel {
        /// Id to cancel.
        request_id: u64,
    },
    /// Exit cleanly.
    Shutdown,
}

/// Worker to parent messages.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum FromWorker {
    /// The sandbox is applied (sent before any engine or driver code runs).
    Sandboxed {
        /// What the sandbox enforces.
        sandbox: SandboxReport,
    },
    /// First frame: identity.
    Hello {
        /// Worker build hash.
        build_hash: String,
        /// Worker protocol version.
        protocol_version: u32,
        /// Worker pid.
        pid: u32,
    },
    /// The model file was hashed and verified; native model loading (and
    /// GPU offload) starts now. A crash or hang of a GPU canary counts as a
    /// GPU verdict only after this frame.
    ModelVerified,
    /// Engine ready.
    Ready {
        /// What the sandbox enforces.
        sandbox: SandboxReport,
    },
    /// Answer to [`ToWorker::ListDevices`]; the worker exits after it.
    Devices {
        /// Devices of the compiled GPU backend (CPU excluded).
        devices: Vec<GpuDevice>,
        /// What the sandbox enforced during enumeration.
        sandbox: SandboxReport,
    },
    /// Init failed; the worker exits after sending this.
    InitFailed {
        /// Cause.
        error: EngineError,
    },
    /// Stream event of a request.
    Event {
        /// Request id.
        request_id: u64,
        /// Event.
        event: StreamEvent,
    },
    /// Terminal error of a request.
    Failed {
        /// Request id.
        request_id: u64,
        /// Error.
        error: EngineError,
    },
}

/// Worker sandbox policy. The default is strict and fails closed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SandboxPolicy {
    /// Apply the platform sandbox.
    pub enabled: bool,
    /// Require the full platform sandbox ([`SandboxReport::is_fully_enforced`]);
    /// the worker refuses to start otherwise and the parent rejects any
    /// weaker report.
    pub require_enforced: bool,
    /// Extra read-only paths besides the model file (files get `ReadFile`,
    /// directories `ReadFile` and `ReadDir`; never `Execute`).
    pub extra_read_paths: Vec<PathBuf>,
    /// Allow the documented GPU driver exceptions (Linux: Vulkan ICD and
    /// driver files read-only, `/dev/dri` and `/dev/nvidia*` read, write, and
    /// device ioctl, `memfd_create`; macOS: GPU IOKit user clients and the
    /// Metal compiler service; Windows: dynamic code is not prohibited).
    /// Only honored when the configuration offloads layers
    /// (`n_gpu_layers > 0`) or lists devices.
    #[serde(default)]
    pub gpu_access: bool,
    /// macOS, GPU access only: a host-created, worker-private directory for
    /// the Metal shader cache (for example `<state_dir>/metal-cache`), the
    /// only writable path. `None` grants no write access at all.
    #[serde(default)]
    pub gpu_cache_dir: Option<PathBuf>,
    /// Windows only: Job Object committed-memory ceiling for the worker.
    #[serde(default)]
    pub memory_limit_bytes: Option<u64>,
}

impl Default for SandboxPolicy {
    fn default() -> Self {
        Self {
            enabled: true,
            require_enforced: true,
            extra_read_paths: Vec::new(),
            gpu_access: false,
            gpu_cache_dir: None,
            memory_limit_bytes: None,
        }
    }
}

impl SandboxPolicy {
    /// Development mode: apply what the platform supports, accept less.
    #[must_use]
    pub fn relaxed_for_development() -> Self {
        Self {
            require_enforced: false,
            ..Self::default()
        }
    }

    /// Development mode: no sandbox at all.
    #[must_use]
    pub fn disabled_for_development() -> Self {
        Self {
            enabled: false,
            require_enforced: false,
            ..Self::default()
        }
    }

    /// Whether this policy demands a fully enforced sandbox.
    #[must_use]
    pub fn is_strict(&self) -> bool {
        self.enabled && self.require_enforced
    }
}

/// What the worker sandbox enforces. Fields that do not apply to the
/// running OS keep their defaults.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SandboxReport {
    /// `linux`, `macos`, or `windows`.
    #[serde(default)]
    pub os: String,
    /// Linux: `fully_enforced`, `partially_enforced`, `not_enforced`,
    /// `disabled`, or `unsupported_os`.
    pub landlock: String,
    /// Linux: Landlock ABI version of the running kernel (0 when absent).
    #[serde(default)]
    pub landlock_abi: u32,
    /// Linux: seccomp filter installed on all threads.
    pub seccomp_filter: bool,
    /// Linux: `PR_SET_PDEATHSIG(SIGKILL)` armed.
    pub pdeathsig: bool,
    /// Inherited descriptors `>= 3` closed at start-up (Windows: only the
    /// three stdio pipe handles were inherited).
    pub inherited_fds_closed: bool,
    /// Linux: threads alive when the sandbox was applied (must be 1).
    pub threads_at_sandbox: u32,
    /// Read-only paths granted.
    pub read_only_paths: Vec<PathBuf>,
    /// GPU device paths granted read, write, and device ioctl (Linux).
    #[serde(default)]
    pub read_write_device_paths: Vec<PathBuf>,
    /// `linux_landlock_seccomp`, `macos_sandbox_init`,
    /// `windows_appcontainer_job`, or `none`.
    pub platform_hook: String,
    /// `denied`, `not_enforced`, or `disabled`.
    #[serde(default)]
    pub network: String,
    /// `model_only`, `model_and_gpu_runtime`, `appcontainer_acl` (Windows:
    /// what `ALL APPLICATION PACKAGES` may read plus the granted files),
    /// `partially_enforced`, `not_enforced`, or `disabled`.
    #[serde(default)]
    pub filesystem: String,
    /// `pdeathsig` (Linux), `kqueue_parent_exit` (macOS),
    /// `job_kill_on_close` (Windows), or `stdin_eof`.
    #[serde(default)]
    pub orphan_guard: String,
    /// Windows: assigned to a kill-on-close Job Object (set by the parent).
    #[serde(default)]
    pub job_object: bool,
    /// Windows: the worker token is an AppContainer token.
    #[serde(default)]
    pub appcontainer: bool,
    /// GPU driver exceptions were granted.
    #[serde(default)]
    pub gpu_access: bool,
    /// Extra platform notes (Windows mitigation policies, self-tests).
    #[serde(default)]
    pub details: Vec<String>,
}

impl SandboxReport {
    /// Whether the report satisfies a strict policy on this OS. The criteria
    /// are chosen by the checking (parent) process's own platform.
    #[must_use]
    pub fn is_fully_enforced(&self) -> bool {
        let fs_ok = self.filesystem == "model_only" || self.filesystem == "model_and_gpu_runtime";
        if cfg!(target_os = "linux") {
            self.landlock == "fully_enforced"
                && self.landlock_abi >= MIN_STRICT_LANDLOCK_ABI
                && self.seccomp_filter
                && self.network == "denied"
                && fs_ok
                && self.pdeathsig
                && self.inherited_fds_closed
                && self.threads_at_sandbox == 1
        } else if cfg!(target_os = "macos") {
            self.platform_hook == "macos_sandbox_init"
                && self.network == "denied"
                && fs_ok
                && self.inherited_fds_closed
        } else if cfg!(windows) {
            self.platform_hook == "windows_appcontainer_job"
                && self.appcontainer
                && self.job_object
                && self.network == "denied"
                && self.inherited_fds_closed
        } else {
            false
        }
    }
}

fn proto_err(message: impl Into<String>) -> EngineError {
    EngineError::WorkerProtocol {
        message: message.into(),
    }
}

/// Encode one frame (length prefix plus JSON body).
///
/// # Errors
/// Serialization or size failures.
pub fn encode_frame<T: Serialize>(msg: &T) -> Result<Vec<u8>, EngineError> {
    let body = serde_json::to_vec(msg).map_err(|e| proto_err(e.to_string()))?;
    let len = u32::try_from(body.len())
        .ok()
        .filter(|&l| l <= MAX_FRAME_BYTES)
        .ok_or_else(|| proto_err(format!("frame too large: {} bytes", body.len())))?;
    let mut out = Vec::with_capacity(body.len() + 4);
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(&body);
    Ok(out)
}

/// Write one frame.
///
/// # Errors
/// Serialization, size, or I/O failures.
pub fn write_frame<W: Write + ?Sized, T: Serialize>(w: &mut W, msg: &T) -> Result<(), EngineError> {
    let frame = encode_frame(msg)?;
    w.write_all(&frame)
        .and_then(|()| w.flush())
        .map_err(|e| EngineError::WorkerExited {
            message: e.to_string(),
        })
}

/// Read one frame. `Ok(None)` on a clean end of stream at a frame boundary.
///
/// # Errors
/// Truncated frames, oversize frames, invalid UTF-8 or JSON.
pub fn read_frame<R: Read + ?Sized, T: DeserializeOwned>(
    r: &mut R,
) -> Result<Option<T>, EngineError> {
    let mut len = [0u8; 4];
    let mut got = 0;
    while got < 4 {
        match r.read(&mut len[got..]) {
            Ok(0) if got == 0 => return Ok(None),
            Ok(0) => return Err(proto_err("truncated frame header")),
            Ok(n) => got += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => {
                return Err(EngineError::WorkerExited {
                    message: e.to_string(),
                });
            }
        }
    }
    let len = u32::from_le_bytes(len);
    if len > MAX_FRAME_BYTES {
        return Err(proto_err(format!("frame length {len} exceeds limit")));
    }
    let mut body = vec![0u8; usize::try_from(len).unwrap_or(0)];
    r.read_exact(&mut body)
        .map_err(|_| proto_err("truncated frame body"))?;
    let text = std::str::from_utf8(&body).map_err(|_| proto_err("frame is not UTF-8"))?;
    serde_json::from_str(text)
        .map(Some)
        .map_err(|e| proto_err(format!("invalid frame json: {e}")))
}

// ---------------------------------------------------------------------------
// Seccomp
// ---------------------------------------------------------------------------

#[cfg(all(
    target_os = "linux",
    not(any(target_arch = "x86_64", target_arch = "aarch64"))
))]
compile_error!(
    "llamacage supports Linux on x86_64 and aarch64 only: the worker seccomp filter is per architecture"
);

/// Hand-written seccomp BPF program of the worker (Linux `x86_64`, `aarch64`).
///
/// ```text
/// arch != native                       -> SECCOMP_RET_KILL_PROCESS
///                                         (blocks i386 int 0x80 compat calls)
/// nr >= 0x40000000 (x86_64 only)       -> EPERM   (whole x32 ABI)
/// socket, socketpair                   -> EPERM   (every family, AF_UNIX too)
/// io_uring_setup                       -> EPERM
/// chmod, fchmod, fchmodat, fchmodat2,
/// chown, lchown, fchown, fchownat,
/// *setxattr, *removexattr,
/// utime, utimes, futimesat, utimensat  -> EPERM   (metadata writes Landlock
///                                                  does not mediate)
/// fork, vfork, execve, execveat        -> EPERM
/// memfd_create (unless GPU access)     -> EPERM
/// shmget, shmat, shmctl, msgget,
/// msgsnd, msgrcv, msgctl, semget,
/// semop, semtimedop, semctl, mq_open,
/// mq_unlink, keyctl, add_key,
/// request_key, unshare, setns, bpf,
/// perf_event_open, userfaultfd,
/// ptrace, process_vm_readv/writev,
/// process_madvise, pidfd_open,
/// pidfd_getfd, memfd_secret            -> EPERM
/// tkill, rt_sigqueueinfo,
/// rt_tgsigqueueinfo, pidfd_send_signal -> EPERM
/// clone3                               -> ENOSYS  (libc falls back to clone)
/// clone without CLONE_THREAD           -> EPERM   (threads only)
/// kill, tgkill to another process      -> EPERM   (own pid allowed: abort)
/// prctl(PR_SET_PDEATHSIG, ..)          -> EPERM   (the death signal stays armed)
/// anything else                        -> ALLOW
/// ```
///
/// The legacy `chmod`, `chown`, `lchown`, `utime`, `utimes`, `futimesat`,
/// `fork`, and `vfork` syscalls exist on `x86_64` only.
#[cfg(target_os = "linux")]
pub mod seccomp {
    /// `SECCOMP_RET_KILL_PROCESS`.
    pub const RET_KILL_PROCESS: u32 = 0x8000_0000;
    /// `SECCOMP_RET_ERRNO`.
    pub const RET_ERRNO: u32 = 0x0005_0000;
    /// `SECCOMP_RET_ALLOW`.
    pub const RET_ALLOW: u32 = 0x7fff_0000;
    /// `SECCOMP_SET_MODE_FILTER`.
    pub const SET_MODE_FILTER: u32 = 1;
    /// `SECCOMP_FILTER_FLAG_TSYNC`.
    pub const FILTER_FLAG_TSYNC: u32 = 1;
    /// `__X32_SYSCALL_BIT`.
    pub const X32_SYSCALL_BIT: u32 = 0x4000_0000;
    /// `CLONE_THREAD`.
    pub const CLONE_THREAD: u32 = 0x0001_0000;
    /// `AUDIT_ARCH_X86_64` or `AUDIT_ARCH_AARCH64`.
    #[cfg(target_arch = "x86_64")]
    pub const AUDIT_ARCH: u32 = 0xC000_003E;
    /// `AUDIT_ARCH_X86_64` or `AUDIT_ARCH_AARCH64`.
    #[cfg(target_arch = "aarch64")]
    pub const AUDIT_ARCH: u32 = 0xC000_00B7;
    /// `fchmodat2` (Linux 6.6; the same number on every architecture).
    pub const SYS_FCHMODAT2: libc::c_long = 452;
    /// `memfd_secret` (Linux 5.14; 447 on both `x86_64` and `aarch64`).
    pub const SYS_MEMFD_SECRET: libc::c_long = 447;

    // `struct seccomp_data` offsets.
    /// Offset of `nr`.
    pub const OFF_NR: u32 = 0;
    /// Offset of `arch`.
    pub const OFF_ARCH: u32 = 4;
    /// Offset of the low 32 bits of `args[0]`.
    #[cfg(target_endian = "little")]
    pub const OFF_ARG0_LO: u32 = 16;
    /// Offset of the low 32 bits of `args[0]`.
    #[cfg(target_endian = "big")]
    pub const OFF_ARG0_LO: u32 = 20;

    // Classic BPF opcodes.
    const LD_W_ABS: u16 = 0x20; // BPF_LD | BPF_W | BPF_ABS
    const JEQ_K: u16 = 0x15; // BPF_JMP | BPF_JEQ | BPF_K
    #[cfg(target_arch = "x86_64")]
    const JGE_K: u16 = 0x35; // BPF_JMP | BPF_JGE | BPF_K
    const JSET_K: u16 = 0x45; // BPF_JMP | BPF_JSET | BPF_K
    const RET_K: u16 = 0x06; // BPF_RET | BPF_K

    #[derive(Clone, Copy)]
    enum Target {
        Next,
        Allow,
        Deny,
        Enosys,
        Kill,
        /// `clone`: allow only with `CLONE_THREAD`.
        CloneCheck,
        /// `prctl`: deny `PR_SET_PDEATHSIG`.
        PrctlCheck,
        /// `kill`, `tgkill`: allow only the own pid.
        SelfCheck,
    }

    struct Insn {
        code: u16,
        k: u32,
        jt: Target,
        jf: Target,
    }

    fn ld(off: u32) -> Insn {
        Insn {
            code: LD_W_ABS,
            k: off,
            jt: Target::Next,
            jf: Target::Next,
        }
    }

    fn jmp(code: u16, k: u32, jt: Target, jf: Target) -> Insn {
        Insn { code, k, jt, jf }
    }

    fn nr(n: libc::c_long) -> u32 {
        u32::try_from(n).expect("syscall numbers are small and non-negative")
    }

    /// Syscalls that fail with `EPERM` (besides the conditional ones).
    fn denied() -> Vec<libc::c_long> {
        let mut v = vec![
            // Every socket family.
            libc::SYS_socket,
            libc::SYS_socketpair,
            libc::SYS_io_uring_setup,
            // Metadata writes that Landlock does not mediate.
            libc::SYS_fchmod,
            libc::SYS_fchmodat,
            SYS_FCHMODAT2,
            libc::SYS_fchown,
            libc::SYS_fchownat,
            libc::SYS_setxattr,
            libc::SYS_lsetxattr,
            libc::SYS_fsetxattr,
            libc::SYS_removexattr,
            libc::SYS_lremovexattr,
            libc::SYS_fremovexattr,
            libc::SYS_utimensat,
            // Program execution.
            libc::SYS_execve,
            libc::SYS_execveat,
            // System V and POSIX IPC (creation and use of pre-existing
            // same-UID objects), keyrings, namespaces, kernel surface.
            libc::SYS_shmget,
            libc::SYS_shmat,
            libc::SYS_shmctl,
            libc::SYS_msgget,
            libc::SYS_msgsnd,
            libc::SYS_msgrcv,
            libc::SYS_msgctl,
            libc::SYS_semget,
            libc::SYS_semop,
            libc::SYS_semtimedop,
            libc::SYS_semctl,
            libc::SYS_mq_open,
            libc::SYS_mq_unlink,
            SYS_MEMFD_SECRET,
            libc::SYS_keyctl,
            libc::SYS_add_key,
            libc::SYS_request_key,
            libc::SYS_unshare,
            libc::SYS_setns,
            libc::SYS_bpf,
            libc::SYS_perf_event_open,
            libc::SYS_userfaultfd,
            libc::SYS_ptrace,
            libc::SYS_process_vm_readv,
            libc::SYS_process_vm_writev,
            // Cross-process descriptor and memory access by pidfd (fd or
            // socket theft when Yama `ptrace_scope` is 0).
            libc::SYS_pidfd_open,
            libc::SYS_pidfd_getfd,
            libc::SYS_process_madvise,
            // Signals addressed by thread id or queued to other processes.
            libc::SYS_tkill,
            libc::SYS_rt_sigqueueinfo,
            libc::SYS_rt_tgsigqueueinfo,
            libc::SYS_pidfd_send_signal,
        ];
        #[cfg(target_arch = "x86_64")]
        v.extend([
            libc::SYS_chmod,
            libc::SYS_chown,
            libc::SYS_lchown,
            libc::SYS_utime,
            libc::SYS_utimes,
            libc::SYS_futimesat,
            libc::SYS_fork,
            libc::SYS_vfork,
        ]);
        v
    }

    /// The filter program for a worker with pid `self_pid`. `allow_memfd`
    /// permits `memfd_create` (GPU drivers use it for shared buffers).
    ///
    /// # Panics
    /// If a jump offset exceeds 255 instructions (a construction error that
    /// the unit tests rule out).
    #[must_use]
    pub fn program(self_pid: u32, allow_memfd: bool) -> Vec<libc::sock_filter> {
        let mut body = vec![
            ld(OFF_ARCH),
            jmp(JEQ_K, AUDIT_ARCH, Target::Next, Target::Kill),
            ld(OFF_NR),
        ];
        #[cfg(target_arch = "x86_64")]
        body.push(jmp(JGE_K, X32_SYSCALL_BIT, Target::Deny, Target::Next));
        for n in denied() {
            body.push(jmp(JEQ_K, nr(n), Target::Deny, Target::Next));
        }
        if !allow_memfd {
            body.push(jmp(
                JEQ_K,
                nr(libc::SYS_memfd_create),
                Target::Deny,
                Target::Next,
            ));
        }
        body.push(jmp(
            JEQ_K,
            nr(libc::SYS_clone3),
            Target::Enosys,
            Target::Next,
        ));
        body.push(jmp(
            JEQ_K,
            nr(libc::SYS_clone),
            Target::CloneCheck,
            Target::Next,
        ));
        body.push(jmp(
            JEQ_K,
            nr(libc::SYS_prctl),
            Target::PrctlCheck,
            Target::Next,
        ));
        body.push(jmp(
            JEQ_K,
            nr(libc::SYS_kill),
            Target::SelfCheck,
            Target::Next,
        ));
        body.push(jmp(
            JEQ_K,
            nr(libc::SYS_tgkill),
            Target::SelfCheck,
            Target::Allow,
        ));
        let clone_at = body.len();
        body.push(ld(OFF_ARG0_LO));
        body.push(jmp(JSET_K, CLONE_THREAD, Target::Allow, Target::Deny));
        let prctl_at = body.len();
        body.push(ld(OFF_ARG0_LO));
        body.push(jmp(
            JEQ_K,
            u32::try_from(libc::PR_SET_PDEATHSIG).expect("small constant"),
            Target::Deny,
            Target::Allow,
        ));
        let self_at = body.len();
        body.push(ld(OFF_ARG0_LO));
        body.push(jmp(JEQ_K, self_pid, Target::Allow, Target::Deny));
        let allow = body.len();
        let deny = allow + 1;
        let enosys = allow + 2;
        let kill = allow + 3;
        let rel = |i: usize, t: Target| -> u8 {
            let dest = match t {
                Target::Next => i + 1,
                Target::Allow => allow,
                Target::Deny => deny,
                Target::Enosys => enosys,
                Target::Kill => kill,
                Target::CloneCheck => clone_at,
                Target::PrctlCheck => prctl_at,
                Target::SelfCheck => self_at,
            };
            u8::try_from(dest - (i + 1)).expect("seccomp jump offset exceeds 255")
        };
        let mut out: Vec<libc::sock_filter> = body
            .iter()
            .enumerate()
            .map(|(i, ins)| libc::sock_filter {
                code: ins.code,
                jt: rel(i, ins.jt),
                jf: rel(i, ins.jf),
                k: ins.k,
            })
            .collect();
        let errno = |e: i32| RET_ERRNO | u32::try_from(e).expect("small errno");
        for k in [
            RET_ALLOW,
            errno(libc::EPERM),
            errno(libc::ENOSYS),
            RET_KILL_PROCESS,
        ] {
            out.push(libc::sock_filter {
                code: RET_K,
                jt: 0,
                jf: 0,
                k,
            });
        }
        out
    }
}

#[cfg(target_os = "linux")]
fn install_seccomp(allow_memfd: bool) -> std::io::Result<()> {
    let prog = seccomp::program(std::process::id(), allow_memfd);
    let fprog = libc::sock_fprog {
        len: u16::try_from(prog.len()).map_err(|_| std::io::Error::other("filter too long"))?,
        filter: prog.as_ptr().cast_mut(),
    };
    // SAFETY: plain prctl with integer arguments.
    if unsafe { libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: `fprog` points at `prog`, which outlives the call; the kernel
    // copies the program. TSYNC applies it to every thread of the process.
    let rc = unsafe {
        libc::syscall(
            libc::SYS_seccomp,
            seccomp::SET_MODE_FILTER,
            seccomp::FILTER_FLAG_TSYNC,
            &raw const fprog,
        )
    };
    if rc != 0 {
        return Err(if rc > 0 {
            std::io::Error::other(format!("seccomp TSYNC failed on thread {rc}"))
        } else {
            std::io::Error::last_os_error()
        });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Worker side
// ---------------------------------------------------------------------------

/// If the first argument is [`WORKER_FLAG`], run the worker and return its
/// exit code. Host binaries call this first thing in `main`.
#[must_use]
pub fn maybe_run_worker() -> Option<ExitCode> {
    // `args_os`: a non-UTF-8 argument must never panic the host.
    let first = std::env::args_os().nth(1);
    (first.as_deref() == Some(std::ffi::OsStr::new(WORKER_FLAG))).then(run_stdio_worker)
}

/// Run the worker over stdin/stdout with the `libllama` engine.
#[must_use]
pub fn run_stdio_worker() -> ExitCode {
    run_stdio_worker_with(|config, verified| {
        LlamaBackend::start_notifying(config, move || verified.notify())
            .map(|b| Box::new(b) as Box<dyn InferenceBackend>)
    })
}

/// Handed to the worker's engine factory: call [`ModelVerified::notify`]
/// once the model file is hashed and verified, immediately before native
/// model loading and GPU offload begin (sends
/// [`FromWorker::ModelVerified`]). A factory that never calls it is still
/// valid; the parent then treats the load as unverified until `Ready`.
pub struct ModelVerified {
    out: Arc<Mutex<ProtoOut>>,
}

impl std::fmt::Debug for ModelVerified {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ModelVerified")
    }
}

impl ModelVerified {
    /// Send [`FromWorker::ModelVerified`] to the parent.
    pub fn notify(self) {
        send(&self.out, &FromWorker::ModelVerified);
    }
}

/// Terminate this process with `SIGKILL`, the way a host out-of-memory
/// killer or an external `kill -9` would (test worker only).
#[doc(hidden)]
#[cfg(unix)]
pub fn raise_sigkill() -> ! {
    let _ = std::io::stderr().flush();
    // SAFETY: signals this process itself (allowed by the worker seccomp
    // filter and Seatbelt profile); `SIGKILL` cannot be caught.
    unsafe { libc::kill(libc::getpid(), libc::SIGKILL) };
    // A process-directed signal raised from a non-main thread may be
    // delivered asynchronously (macOS): never fall through to a clean exit
    // that could win the race and report status 0.
    loop {
        std::thread::sleep(Duration::from_secs(60));
    }
}

/// The real device lister: `ggml` backend registry enumeration.
///
/// # Errors
/// See [`crate::backend_llama::list_gpu_devices`].
pub fn list_devices_with_llama(config: &EngineConfig) -> Result<Vec<GpuDevice>, EngineError> {
    crate::backend_llama::list_gpu_devices(config.backend_dir.as_deref())
}

type ProtoOut = Box<dyn Write + Send>;

/// Terminate immediately without running atexit handlers or C++ static
/// destructors (the engine thread may be inside `llama_decode`).
fn hard_exit(code: u8) -> ! {
    #[cfg(unix)]
    {
        let _ = std::io::stderr().flush();
        // SAFETY: `_exit` never returns and touches no process state that
        // other threads could observe afterwards.
        unsafe { libc::_exit(i32::from(code)) }
    }
    #[cfg(windows)]
    {
        let _ = std::io::stderr().flush();
        windows::hard_exit(code)
    }
    #[cfg(not(any(unix, windows)))]
    std::process::exit(i32::from(code))
}

#[cfg(target_os = "linux")]
fn close_inherited_fds() -> bool {
    // SAFETY: closes descriptors 3..=MAX of this process; called before this
    // process opens any descriptor of its own.
    let rc = unsafe { libc::syscall(libc::SYS_close_range, 3u32, u32::MAX, 0u32) };
    if rc == 0 {
        return true;
    }
    // Kernels before 5.9: enumerate instead.
    let Ok(dir) = std::fs::read_dir("/proc/self/fd") else {
        return false;
    };
    let fds: Vec<i32> = dir
        .filter_map(|e| e.ok()?.file_name().to_str()?.parse().ok())
        .filter(|&fd| fd >= 3)
        .collect();
    for fd in fds {
        // SAFETY: closing an inherited descriptor number; the directory
        // handle used for enumeration is already dropped.
        unsafe { libc::close(fd) };
    }
    true
}

#[cfg(target_os = "macos")]
fn close_inherited_fds() -> bool {
    // Enumerate the open descriptors instead of closing every number: a
    // blind `close` of a guarded descriptor raises `EXC_GUARD`.
    let Ok(dir) = std::fs::read_dir("/dev/fd") else {
        return false;
    };
    let fds: Vec<i32> = dir
        .filter_map(|e| e.ok()?.file_name().to_str()?.parse().ok())
        .filter(|&fd| fd >= 3)
        .collect();
    for fd in fds {
        // SAFETY: closing an inherited descriptor number listed in /dev/fd;
        // the directory handle used for the listing is already dropped, so
        // its former number only yields `EBADF`.
        unsafe { libc::close(fd) };
    }
    true
}

#[cfg(all(unix, not(any(target_os = "linux", target_os = "macos"))))]
fn close_inherited_fds() -> bool {
    // SAFETY: sysconf has no preconditions.
    let max = unsafe { libc::sysconf(libc::_SC_OPEN_MAX) };
    let max = i32::try_from(max.clamp(64, 65_536)).unwrap_or(65_536);
    for fd in 3..max {
        // SAFETY: closing descriptor numbers this process did not open.
        unsafe { libc::close(fd) };
    }
    true
}

#[cfg(not(unix))]
fn close_inherited_fds() -> bool {
    // Windows: inheritance is restricted by the parent with
    // `PROC_THREAD_ATTRIBUTE_HANDLE_LIST`; the parent reports it.
    false
}

#[cfg(unix)]
fn take_protocol_stdout() -> std::io::Result<ProtoOut> {
    use std::os::fd::FromRawFd;
    std::io::stdout().flush()?;
    // SAFETY: `dup(1)` returns a new descriptor or -1; checked below.
    let fd = unsafe { libc::dup(1) };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: `fd` is a valid descriptor we own; set close-on-exec so it is
    // not inherited by anything the engine might spawn.
    if unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) } < 0 {
        let e = std::io::Error::last_os_error();
        // SAFETY: `fd` is our own duplicate, closed once.
        unsafe { libc::close(fd) };
        return Err(e);
    }
    // SAFETY: redirect fd 1 to stderr; both descriptors are valid.
    if unsafe { libc::dup2(2, 1) } < 0 {
        let e = std::io::Error::last_os_error();
        // SAFETY: `fd` is our own duplicate, closed once.
        unsafe { libc::close(fd) };
        return Err(e);
    }
    // SAFETY: `fd` is an owned, open descriptor not used anywhere else.
    let file = unsafe { std::fs::File::from_raw_fd(fd) };
    Ok(Box::new(file))
}

#[cfg(windows)]
fn take_protocol_stdout() -> std::io::Result<ProtoOut> {
    windows::take_protocol_stdout()
}

#[cfg(not(any(unix, windows)))]
fn take_protocol_stdout() -> std::io::Result<ProtoOut> {
    Ok(Box::new(std::io::stdout()))
}

fn expected_parent_pid() -> Result<u32, EngineError> {
    std::env::var(PARENT_PID_ENV)
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .filter(|&p| p > 0)
        .ok_or_else(|| EngineError::Sandbox {
            message: format!("{PARENT_PID_ENV} missing or invalid"),
        })
}

#[cfg(unix)]
fn check_parent(expected: u32) -> Result<(), EngineError> {
    // SAFETY: getppid has no preconditions.
    let ppid = unsafe { libc::getppid() };
    if u32::try_from(ppid).ok() != Some(expected) {
        return Err(EngineError::WorkerExited {
            message: format!("parent {expected} already gone (ppid {ppid})"),
        });
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn arm_orphan_guard() -> Result<&'static str, EngineError> {
    let expected = expected_parent_pid()?;
    // SAFETY: plain prctl with integer arguments.
    let rc = unsafe { libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL, 0, 0, 0) };
    if rc != 0 {
        return Err(EngineError::Sandbox {
            message: format!("PR_SET_PDEATHSIG: {}", std::io::Error::last_os_error()),
        });
    }
    // Re-check after arming: the parent may have died before the prctl.
    check_parent(expected)?;
    Ok("pdeathsig")
}

/// macOS has no death signal: a watchdog thread blocks in `kevent` on the
/// parent's `EVFILT_PROC` / `NOTE_EXIT` and exits the worker the moment the
/// parent dies, even while the engine is still loading the model (when no
/// thread reads stdin yet).
#[cfg(target_os = "macos")]
fn arm_orphan_guard() -> Result<&'static str, EngineError> {
    let expected = expected_parent_pid()?;
    let fail = |what: &str| EngineError::Sandbox {
        message: format!("{what}: {}", std::io::Error::last_os_error()),
    };
    // SAFETY: kqueue has no preconditions; the result is checked.
    let kq = unsafe { libc::kqueue() };
    if kq < 0 {
        return Err(fail("kqueue"));
    }
    // SAFETY: `kq` is our own valid descriptor; close-on-exec keeps it from
    // leaking into anything the engine or a driver might execute.
    if unsafe { libc::fcntl(kq, libc::F_SETFD, libc::FD_CLOEXEC) } < 0 {
        let e = fail("fcntl(kqueue, FD_CLOEXEC)");
        // SAFETY: `kq` is our own descriptor, closed once.
        unsafe { libc::close(kq) };
        return Err(e);
    }
    let close_kq = || {
        // SAFETY: `kq` is our own descriptor, closed at most once (every
        // caller returns right after).
        unsafe { libc::close(kq) };
    };
    let Ok(ident) = usize::try_from(expected) else {
        close_kq();
        return Err(EngineError::Sandbox {
            message: format!("parent pid {expected} out of range"),
        });
    };
    let change = libc::kevent {
        ident,
        filter: libc::EVFILT_PROC,
        flags: libc::EV_ADD | libc::EV_ONESHOT,
        fflags: libc::NOTE_EXIT,
        data: 0,
        udata: std::ptr::null_mut(),
    };
    // SAFETY: registers one change from a valid struct; no event list.
    let rc = unsafe {
        libc::kevent(
            kq,
            &raw const change,
            1,
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
        )
    };
    if rc < 0 {
        // `ESRCH`: the parent is already gone.
        let e = fail("kevent(EVFILT_PROC)");
        close_kq();
        return Err(e);
    }
    // Re-check after arming: the parent may have died before registration.
    if let Err(e) = check_parent(expected) {
        close_kq();
        return Err(e);
    }
    let watchdog = std::thread::Builder::new()
        .name("llamacage-worker-parent-watch".to_owned())
        .spawn(move || {
            loop {
                let mut event = libc::kevent {
                    ident: 0,
                    filter: 0,
                    flags: 0,
                    fflags: 0,
                    data: 0,
                    udata: std::ptr::null_mut(),
                };
                // SAFETY: waits for one event into a valid struct; `kq`
                // stays open for the life of the process.
                let n = unsafe {
                    libc::kevent(kq, std::ptr::null(), 0, &raw mut event, 1, std::ptr::null())
                };
                if n < 0
                    && std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted
                {
                    continue;
                }
                // The parent exited (or the watch failed): never linger.
                hard_exit(exit_code::OK);
            }
        });
    if let Err(e) = watchdog {
        close_kq();
        return Err(EngineError::Sandbox {
            message: format!("parent watchdog thread: {e}"),
        });
    }
    Ok("kqueue_parent_exit")
}

#[cfg(all(unix, not(any(target_os = "linux", target_os = "macos"))))]
fn arm_orphan_guard() -> Result<&'static str, EngineError> {
    // No death signal here; the universal stdin-EOF exit covers orphaning.
    check_parent(expected_parent_pid()?)?;
    Ok("stdin_eof")
}

#[cfg(not(unix))]
fn arm_orphan_guard() -> Result<&'static str, EngineError> {
    expected_parent_pid()?;
    Ok("stdin_eof")
}

#[cfg(target_os = "linux")]
fn thread_count() -> u32 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find_map(|l| l.strip_prefix("Threads:"))
                .and_then(|v| v.trim().parse().ok())
        })
        .unwrap_or(0)
}

/// Landlock ABI version of the running kernel (`<= 0`: unavailable).
#[cfg(target_os = "linux")]
fn landlock_kernel_abi() -> i32 {
    const LANDLOCK_CREATE_RULESET_VERSION: u32 = 1;
    // SAFETY: the version query takes no attribute (null, size 0) and
    // returns the ABI number or -1; no descriptor is created.
    let v = unsafe {
        libc::syscall(
            libc::SYS_landlock_create_ruleset,
            std::ptr::null::<u8>(),
            0usize,
            LANDLOCK_CREATE_RULESET_VERSION,
        )
    };
    i32::try_from(v).unwrap_or(-1)
}

/// Landlock filesystem rights for one granted path. Directory-only rights
/// (`ReadDir`) are never requested on a file or device node, so a rule never
/// downgrades the ruleset to `partially_enforced`; rights newer than `abi`
/// are dropped (on ABI 4, `IoctlDev` is not handled at all).
#[cfg(target_os = "linux")]
fn landlock_access(
    is_dir: bool,
    write: bool,
    abi: landlock::ABI,
) -> landlock::BitFlags<landlock::AccessFs> {
    use landlock::{Access, AccessFs};
    let mut access: landlock::BitFlags<AccessFs> = AccessFs::ReadFile.into();
    if is_dir {
        access |= AccessFs::ReadDir;
    }
    if write {
        access |= AccessFs::WriteFile | AccessFs::IoctlDev;
    }
    access & AccessFs::from_all(abi)
}

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_lines)]
fn apply_sandbox(
    policy: &SandboxPolicy,
    config: &EngineConfig,
    report: &mut SandboxReport,
) -> Result<(), EngineError> {
    use landlock::{
        ABI, Access, AccessFs, AccessNet, PathBeneath, PathFd, Ruleset, RulesetAttr,
        RulesetCreatedAttr, RulesetStatus, Scope,
    };

    let sb = |m: String| EngineError::Sandbox { message: m };
    report.os = "linux".to_owned();
    report.platform_hook = "linux_landlock_seccomp".to_owned();
    if !policy.enabled {
        report.landlock = "disabled".to_owned();
        report.network = "disabled".to_owned();
        report.filesystem = "disabled".to_owned();
        return Ok(());
    }
    report.threads_at_sandbox = thread_count();
    if report.threads_at_sandbox != 1 {
        return Err(sb(format!(
            "sandbox must be applied single-threaded, found {} threads",
            report.threads_at_sandbox
        )));
    }

    // Landlock at the kernel's own ABI (capped at V6, the newest this engine
    // uses), so every handled right is enforced: `fully_enforced` on ABI 4
    // (filesystem and TCP), 5 (plus device ioctl), and 6 (plus scopes).
    let kernel_abi = landlock_kernel_abi();
    report.landlock_abi = u32::try_from(kernel_abi).unwrap_or(0);
    let abi = ABI::from(kernel_abi.min(6));
    report
        .details
        .push(format!("landlock_kernel_abi={kernel_abi}"));
    if policy.require_enforced && report.landlock_abi < MIN_STRICT_LANDLOCK_ABI {
        return Err(sb(format!(
            "landlock ABI {kernel_abi} is below {MIN_STRICT_LANDLOCK_ABI} (Linux 6.7); the strict policy refuses to start"
        )));
    }
    report.gpu_access = gpu_access_granted(policy, config);

    let mut ro: Vec<(PathBuf, landlock::BitFlags<AccessFs>)> = Vec::new();
    let mut rw: Vec<(PathBuf, landlock::BitFlags<AccessFs>)> = Vec::new();
    if config.model_path.is_file() {
        ro.push((
            config.model_path.clone(),
            landlock_access(false, false, abi),
        ));
    }
    let backend_dir = crate::backend_llama::resolved_backend_dir(config.backend_dir.as_deref());
    for p in policy.extra_read_paths.iter().chain(backend_dir.iter()) {
        if p.exists() {
            ro.push((p.clone(), landlock_access(p.is_dir(), false, abi)));
        }
    }
    if report.gpu_access {
        for (path, write) in linux_gpu_paths() {
            let access = landlock_access(path.is_dir(), write, abi);
            if write {
                rw.push((path, access));
            } else {
                ro.push((path, access));
            }
        }
    }

    if abi == ABI::Unsupported {
        report.landlock = "not_enforced".to_owned();
    } else {
        let mut ruleset = Ruleset::default()
            .handle_access(AccessFs::from_all(abi))
            .map_err(|e| sb(format!("landlock ruleset: {e}")))?;
        if abi >= ABI::V4 {
            ruleset = ruleset
                .handle_access(AccessNet::from_all(abi))
                .map_err(|e| sb(format!("landlock net: {e}")))?;
        }
        if abi >= ABI::V6 {
            ruleset = ruleset
                .scope(Scope::from_all(abi))
                .map_err(|e| sb(format!("landlock scope: {e}")))?;
            report
                .details
                .push("landlock_scopes=signal,abstract_unix_socket".to_owned());
        } else {
            report.details.push(
                "landlock_scopes=none (seccomp denies signals to other processes and every socket)"
                    .to_owned(),
            );
        }
        let mut created = ruleset
            .create()
            .map_err(|e| sb(format!("landlock ruleset: {e}")))?;
        for (path, access) in ro.iter().chain(rw.iter()) {
            let fd = PathFd::new(path)
                .map_err(|e| sb(format!("landlock path {}: {e}", path.display())))?;
            created = created
                .add_rule(PathBeneath::new(fd, *access))
                .map_err(|e| sb(format!("landlock rule: {e}")))?;
        }
        let status = created
            .restrict_self()
            .map_err(|e| sb(format!("landlock restrict_self: {e}")))?;
        report.landlock = match status.ruleset {
            RulesetStatus::FullyEnforced => "fully_enforced",
            RulesetStatus::PartiallyEnforced => "partially_enforced",
            RulesetStatus::NotEnforced => "not_enforced",
        }
        .to_owned();
    }
    report.read_only_paths = ro.into_iter().map(|(p, _)| p).collect();
    report.read_write_device_paths = rw.into_iter().map(|(p, _)| p).collect();
    if policy.require_enforced && report.landlock != "fully_enforced" {
        return Err(sb(format!("landlock required but {}", report.landlock)));
    }

    install_seccomp(report.gpu_access).map_err(|e| sb(format!("seccomp: {e}")))?;
    report.seccomp_filter = true;
    // seccomp denies `socket` for every family, whatever Landlock enforces.
    report.network = "denied".to_owned();
    report.filesystem = match report.landlock.as_str() {
        "fully_enforced" if report.gpu_access => "model_and_gpu_runtime",
        "fully_enforced" => "model_only",
        "partially_enforced" => "partially_enforced",
        _ => "not_enforced",
    }
    .to_owned();
    Ok(())
}

/// Whether the documented GPU driver exceptions apply: the policy allows
/// them and the configuration actually offloads (or this is a device
/// listing, which sets `n_gpu_layers` for the request).
fn gpu_access_granted(policy: &SandboxPolicy, config: &EngineConfig) -> bool {
    policy.gpu_access && config.n_gpu_layers > 0 && crate::hw::gpu_backend_compiled()
}

/// Linux GPU runtime paths: `(path, needs write and device ioctl)`. Only
/// existing paths are returned.
#[cfg(target_os = "linux")]
fn linux_gpu_paths() -> Vec<(PathBuf, bool)> {
    let read_only = [
        "/usr/share/vulkan",
        "/etc/vulkan",
        "/usr/local/share/vulkan",
        "/usr/share/glvnd",
        "/usr/lib",
        "/usr/lib64",
        "/usr/local/lib",
        "/lib",
        "/lib64",
        "/sys/devices",
        "/sys/dev/char",
        "/sys/bus/pci/devices",
        "/proc/driver/nvidia",
        "/run/opengl-driver",
    ];
    let mut out: Vec<(PathBuf, bool)> = read_only
        .iter()
        .map(PathBuf::from)
        .filter(|p| p.exists())
        .map(|p| (p, false))
        .collect();
    if std::path::Path::new("/dev/dri").is_dir() {
        out.push((PathBuf::from("/dev/dri"), true));
    }
    if let Ok(dir) = std::fs::read_dir("/dev") {
        let mut nv: Vec<PathBuf> = dir
            .filter_map(Result::ok)
            .filter(|e| e.file_name().to_string_lossy().starts_with("nvidia"))
            .map(|e| e.path())
            .collect();
        nv.sort();
        out.extend(nv.into_iter().map(|p| (p, true)));
    }
    out
}

#[cfg(target_os = "macos")]
fn apply_sandbox(
    policy: &SandboxPolicy,
    config: &EngineConfig,
    report: &mut SandboxReport,
) -> Result<(), EngineError> {
    macos::apply_sandbox(policy, config, gpu_access_granted(policy, config), report)
}

#[cfg(windows)]
fn apply_sandbox(
    policy: &SandboxPolicy,
    config: &EngineConfig,
    report: &mut SandboxReport,
) -> Result<(), EngineError> {
    windows::apply_sandbox(policy, gpu_access_granted(policy, config), report)
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
fn apply_sandbox(
    policy: &SandboxPolicy,
    _config: &EngineConfig,
    report: &mut SandboxReport,
) -> Result<(), EngineError> {
    report.platform_hook = "none".to_owned();
    report.landlock = "unsupported_os".to_owned();
    if policy.is_strict() {
        return Err(EngineError::Sandbox {
            message: "no worker sandbox on this OS; use a development policy".to_owned(),
        });
    }
    Ok(())
}

/// Probe whether `socket(domain, type, 0)` is permitted (sandbox tests).
///
/// # Errors
/// The `socket()` error, e.g. `EPERM` under the worker seccomp filter.
#[doc(hidden)]
#[cfg(unix)]
pub fn probe_socket(domain: i32, ty: i32) -> std::io::Result<()> {
    // SAFETY: plain syscall with integer arguments; the returned descriptor
    // is closed immediately.
    let fd = unsafe { libc::socket(domain, ty, 0) };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: `fd` is a descriptor we just created.
    unsafe { libc::close(fd) };
    Ok(())
}

/// Probe whether `socketpair(AF_UNIX, SOCK_STREAM)` is permitted.
///
/// # Errors
/// The `socketpair()` error.
#[doc(hidden)]
#[cfg(unix)]
pub fn probe_socketpair() -> std::io::Result<()> {
    let mut fds = [0i32; 2];
    // SAFETY: `fds` has room for the two descriptors written on success.
    let rc = unsafe { libc::socketpair(libc::AF_UNIX, libc::SOCK_STREAM, 0, fds.as_mut_ptr()) };
    if rc != 0 {
        return Err(std::io::Error::last_os_error());
    }
    for fd in fds {
        // SAFETY: descriptors we just created.
        unsafe { libc::close(fd) };
    }
    Ok(())
}

/// Probe the x32 ABI `socket` syscall (`nr | 0x40000000`).
///
/// # Errors
/// The syscall error (`EPERM` under the filter, `ENOSYS` without x32).
#[doc(hidden)]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub fn probe_x32_socket() -> std::io::Result<()> {
    let nr = libc::SYS_socket | 0x4000_0000;
    // SAFETY: raw syscall with integer arguments; a descriptor, if any, is
    // closed immediately.
    let fd = unsafe { libc::syscall(nr, libc::AF_INET, libc::SOCK_STREAM, 0) };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: descriptor we just created.
    unsafe { libc::close(i32::try_from(fd).unwrap_or(-1)) };
    Ok(())
}

/// Probe whether `prctl(PR_SET_PDEATHSIG, 0)` (disarming) is permitted.
///
/// # Errors
/// The `prctl()` error.
#[doc(hidden)]
#[cfg(target_os = "linux")]
pub fn probe_disarm_pdeathsig() -> std::io::Result<()> {
    // SAFETY: plain prctl with integer arguments.
    if unsafe { libc::prctl(libc::PR_SET_PDEATHSIG, 0, 0, 0, 0) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(unix)]
fn errno_result(rc: libc::c_long) -> std::io::Result<()> {
    if rc < 0 {
        Err(std::io::Error::last_os_error())
    } else {
        Ok(())
    }
}

/// Probe whether `chmod` on `path` is permitted (it never changes the mode:
/// the current mode is written back).
///
/// # Errors
/// The `chmod()` error, `EPERM` under the worker seccomp filter.
#[doc(hidden)]
#[cfg(unix)]
pub fn probe_chmod(path: &Path) -> std::io::Result<()> {
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::PermissionsExt;
    let mode = std::fs::metadata(path)?.permissions().mode() & 0o7777;
    let c = std::ffi::CString::new(path.as_os_str().as_bytes())
        .map_err(|_| std::io::Error::other("path contains NUL"))?;
    // SAFETY: `c` is a valid NUL-terminated path for the call.
    let rc = unsafe { libc::chmod(c.as_ptr(), mode as libc::mode_t) };
    errno_result(libc::c_long::from(rc))
}

/// Probe whether `fork` is permitted. A child, if one is ever created, exits
/// immediately with `_exit(0)` and is reaped.
///
/// # Errors
/// The `fork()` error, `EPERM` under the worker seccomp filter.
#[doc(hidden)]
#[cfg(unix)]
pub fn probe_fork() -> std::io::Result<()> {
    // SAFETY: the child only calls the async-signal-safe `_exit`.
    let pid = unsafe { libc::fork() };
    if pid < 0 {
        return Err(std::io::Error::last_os_error());
    }
    if pid == 0 {
        // SAFETY: child side of fork: leave without running any handler.
        unsafe { libc::_exit(0) };
    }
    let mut status = 0;
    // SAFETY: reaps the child created above.
    unsafe { libc::waitpid(pid, &raw mut status, 0) };
    Ok(())
}

/// Probe whether `memfd_create` is permitted.
///
/// # Errors
/// The `memfd_create()` error.
#[doc(hidden)]
#[cfg(target_os = "linux")]
pub fn probe_memfd() -> std::io::Result<()> {
    // SAFETY: valid NUL-terminated name; the descriptor is closed at once.
    let fd = unsafe { libc::memfd_create(c"llamacage-probe".as_ptr(), libc::MFD_CLOEXEC) };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: descriptor we just created.
    unsafe { libc::close(fd) };
    Ok(())
}

/// Probe whether `shmget` is permitted (a created segment is removed).
///
/// # Errors
/// The `shmget()` error.
#[doc(hidden)]
#[cfg(target_os = "linux")]
pub fn probe_shmget() -> std::io::Result<()> {
    // SAFETY: plain syscall with integer arguments.
    let id = unsafe { libc::shmget(libc::IPC_PRIVATE, 4096, libc::IPC_CREAT | 0o600) };
    if id < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: removes the segment created above.
    unsafe { libc::shmctl(id, libc::IPC_RMID, std::ptr::null_mut()) };
    Ok(())
}

/// Probe the IPC, pidfd, and secret-memory syscalls added to the worker
/// filter, each with arguments that can never act on anything (invalid ids,
/// descriptors, or names; `pidfd_open` targets the parent, which only yields
/// a descriptor that is closed at once). Without the filter they fail with
/// `EINVAL`, `EBADF`, `ENOENT`, or `ENOSYS` (or succeed for `pidfd_open`
/// and `memfd_secret`); under it every one fails with `EPERM`.
#[doc(hidden)]
#[cfg(target_os = "linux")]
#[must_use]
pub fn probe_ipc_and_pidfd_syscalls() -> Vec<(&'static str, std::io::Result<()>)> {
    let ppid = parent_pid();
    let call = |nr: libc::c_long, a: [libc::c_long; 5], returns_fd: bool| {
        // SAFETY: the arguments are integers, invalid ids or descriptors,
        // null pointers with zero lengths, or (for `mq_unlink`) a pointer
        // to a static NUL-terminated name the kernel only reads. The calls
        // that can succeed (`pidfd_open` on the parent, `memfd_secret`)
        // only return a new descriptor, which is closed at once; none
        // writes to memory of ours.
        let rc = unsafe { libc::syscall(nr, a[0], a[1], a[2], a[3], a[4]) };
        if rc >= 0 && returns_fd {
            // SAFETY: a descriptor this probe just received.
            unsafe { libc::close(i32::try_from(rc).unwrap_or(-1)) };
        }
        errno_result(rc)
    };
    vec![
        (
            "pidfd_open",
            call(libc::SYS_pidfd_open, [ppid.into(), 0, 0, 0, 0], true),
        ),
        (
            "pidfd_getfd",
            call(libc::SYS_pidfd_getfd, [-1, 0, 0, 0, 0], true),
        ),
        (
            "process_madvise",
            call(libc::SYS_process_madvise, [-1, 0, 0, 0, 0], false),
        ),
        ("msgsnd", call(libc::SYS_msgsnd, [-1, 0, 0, 0, 0], false)),
        (
            "msgrcv",
            call(
                libc::SYS_msgrcv,
                [-1, 0, 0, 0, libc::IPC_NOWAIT.into()],
                false,
            ),
        ),
        ("msgctl", call(libc::SYS_msgctl, [-1, 0, 0, 0, 0], false)),
        ("semop", call(libc::SYS_semop, [-1, 0, 0, 0, 0], false)),
        (
            "semtimedop",
            call(libc::SYS_semtimedop, [-1, 0, 0, 0, 0], false),
        ),
        ("semctl", call(libc::SYS_semctl, [-1, 0, 0, 0, 0], false)),
        ("shmctl", call(libc::SYS_shmctl, [-1, 0, 0, 0, 0], false)),
        (
            "mq_unlink",
            call(
                libc::SYS_mq_unlink,
                [c"llamacage-probe-none".as_ptr() as libc::c_long, 0, 0, 0, 0],
                false,
            ),
        ),
        (
            "memfd_secret",
            call(seccomp::SYS_MEMFD_SECRET, [0, 0, 0, 0, 0], true),
        ),
    ]
}

/// Probe whether `keyctl` is permitted (reads the session keyring id).
///
/// # Errors
/// The `keyctl()` error.
#[doc(hidden)]
#[cfg(target_os = "linux")]
pub fn probe_keyctl() -> std::io::Result<()> {
    const KEYCTL_GET_KEYRING_ID: libc::c_long = 0;
    const KEY_SPEC_SESSION_KEYRING: libc::c_long = -3;
    // SAFETY: plain syscall with integer arguments.
    let rc = unsafe {
        libc::syscall(
            libc::SYS_keyctl,
            KEYCTL_GET_KEYRING_ID,
            KEY_SPEC_SESSION_KEYRING,
            0,
        )
    };
    errno_result(rc)
}

/// Probe whether `kill(pid, 0)` (an existence check, no signal) is permitted.
///
/// # Errors
/// The `kill()` error, `EPERM` under the worker seccomp filter for any pid
/// other than the worker's own.
#[doc(hidden)]
#[cfg(unix)]
pub fn probe_kill(pid: i32) -> std::io::Result<()> {
    // SAFETY: signal 0 only checks permission and existence.
    let rc = unsafe { libc::kill(pid, 0) };
    errno_result(libc::c_long::from(rc))
}

/// The parent pid (for the `kill` probe).
#[doc(hidden)]
#[cfg(unix)]
#[must_use]
pub fn parent_pid() -> i32 {
    // SAFETY: getppid has no preconditions.
    unsafe { libc::getppid() }
}

/// Open descriptor numbers below `limit` (via `fcntl(F_GETFD)`, no
/// filesystem access).
#[doc(hidden)]
#[cfg(unix)]
#[must_use]
pub fn open_fds(limit: i32) -> Vec<i32> {
    (0..limit)
        // SAFETY: F_GETFD on an arbitrary number only reports EBADF.
        .filter(|&fd| unsafe { libc::fcntl(fd, libc::F_GETFD) } >= 0)
        .collect()
}

struct Running {
    id: u64,
    handle: Option<CancelHandle>,
    cancel_requested: bool,
}

#[derive(Default)]
struct WorkerState {
    /// Received but not yet started.
    queued: HashSet<u64>,
    /// Queued ids cancelled (already answered); removed on dequeue.
    cancelled_queued: HashSet<u64>,
    running: Option<Running>,
}

fn send(out: &Mutex<ProtoOut>, msg: &FromWorker) {
    let ok = out
        .lock()
        .map(|mut w| write_frame(&mut **w, msg).is_ok())
        .unwrap_or(false);
    if !ok {
        // The parent closed the protocol pipe.
        hard_exit(exit_code::OK);
    }
}

fn stdin_reader(
    mut input: std::io::Stdin,
    job_tx: &Sender<(u64, GenerateRequest)>,
    state: &Mutex<WorkerState>,
    out: &Mutex<ProtoOut>,
) -> ! {
    loop {
        match read_frame::<_, ToWorker>(&mut input) {
            Ok(Some(ToWorker::Generate {
                request_id,
                request,
            })) => {
                if let Ok(mut st) = state.lock() {
                    st.queued.insert(request_id);
                }
                if job_tx.send((request_id, request)).is_err() {
                    hard_exit(exit_code::OK);
                }
            }
            Ok(Some(ToWorker::Cancel { request_id })) => {
                let reply = state.lock().is_ok_and(|mut st| {
                    if let Some(r) = st.running.as_mut().filter(|r| r.id == request_id) {
                        match &r.handle {
                            Some(h) => h.cancel(),
                            None => r.cancel_requested = true,
                        }
                        false
                    } else if st.queued.remove(&request_id) {
                        st.cancelled_queued.insert(request_id);
                        true
                    } else {
                        // Unknown or already finished: nothing to cancel.
                        false
                    }
                });
                if reply {
                    // Answer now so the parent never waits on a queued request.
                    send(
                        out,
                        &FromWorker::Failed {
                            request_id,
                            error: EngineError::Cancelled,
                        },
                    );
                }
            }
            // End of stdin or shutdown: exit now on every OS so an orphaned
            // worker never lingers.
            Ok(None | Some(ToWorker::Shutdown)) => hard_exit(exit_code::OK),
            Ok(Some(ToWorker::Init { .. } | ToWorker::ListDevices { .. })) | Err(_) => {
                hard_exit(exit_code::PROTOCOL_ERROR)
            }
        }
    }
}

/// Run the worker protocol with a custom engine factory (the test binary
/// uses this to substitute a mock engine) and the real device lister.
pub fn run_stdio_worker_with<F>(factory: F) -> ExitCode
where
    F: FnOnce(EngineConfig, ModelVerified) -> Result<Box<dyn InferenceBackend>, EngineError>,
{
    run_stdio_worker_with_hooks(factory, list_devices_with_llama)
}

/// Run the worker protocol with a custom engine factory and device lister.
pub fn run_stdio_worker_with_hooks<F, L>(factory: F, lister: L) -> ExitCode
where
    F: FnOnce(EngineConfig, ModelVerified) -> Result<Box<dyn InferenceBackend>, EngineError>,
    L: FnOnce(&EngineConfig) -> Result<Vec<GpuDevice>, EngineError>,
{
    let fds_closed = close_inherited_fds();
    // Before the protocol stream exists, stderr is the only way to say why
    // the worker stops; the parent keeps its tail.
    let out = match take_protocol_stdout() {
        Ok(out) => out,
        Err(e) => {
            eprintln!("llamacage worker: cannot take the protocol stdout: {e}");
            return ExitCode::from(exit_code::PROTOCOL_FD);
        }
    };
    let out = Arc::new(Mutex::new(out));
    let orphan_guard = match arm_orphan_guard() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("llamacage worker: cannot arm the orphan guard: {e}");
            return ExitCode::from(exit_code::ORPHAN_GUARD);
        }
    };
    let mut input = std::io::stdin();
    send(
        &out,
        &FromWorker::Hello {
            build_hash: BUILD_HASH.to_owned(),
            protocol_version: PROTOCOL_VERSION,
            pid: std::process::id(),
        },
    );
    let (config, policy, list_only) = match read_frame::<_, ToWorker>(&mut input) {
        Ok(Some(ToWorker::Init { config, sandbox })) => (config, sandbox, false),
        Ok(Some(ToWorker::ListDevices { config, sandbox })) => (config, sandbox, true),
        Ok(None | Some(ToWorker::Shutdown)) => return ExitCode::SUCCESS,
        Ok(Some(_)) | Err(_) => return ExitCode::from(exit_code::BAD_INIT),
    };
    let mut report = SandboxReport {
        pdeathsig: orphan_guard == "pdeathsig",
        inherited_fds_closed: fds_closed,
        orphan_guard: orphan_guard.to_owned(),
        ..SandboxReport::default()
    };
    if let Err(error) = apply_sandbox(&policy, &config, &mut report) {
        send(&out, &FromWorker::InitFailed { error });
        return ExitCode::from(exit_code::SANDBOX);
    }
    // The parent verifies this report before any engine or GPU driver code
    // runs here, so a later crash is attributable to that code.
    send(
        &out,
        &FromWorker::Sandboxed {
            sandbox: report.clone(),
        },
    );
    if list_only {
        let msg = match lister(&config) {
            Ok(devices) => FromWorker::Devices {
                devices,
                sandbox: report,
            },
            Err(error) => FromWorker::InitFailed { error },
        };
        send(&out, &msg);
        // The parent reads the answer and closes the pipe; exit without
        // running driver teardown code.
        hard_exit(exit_code::OK);
    }
    let verified = ModelVerified { out: out.clone() };
    let backend = match factory(config, verified) {
        Ok(b) => b,
        Err(error) => {
            send(&out, &FromWorker::InitFailed { error });
            return ExitCode::from(exit_code::ENGINE);
        }
    };
    send(&out, &FromWorker::Ready { sandbox: report });

    let state = Arc::new(Mutex::new(WorkerState::default()));
    let (job_tx, job_rx) = mpsc::channel::<(u64, GenerateRequest)>();
    let reader_state = state.clone();
    let reader_out = out.clone();
    let spawned = std::thread::Builder::new()
        .name("llamacage-worker-stdin".to_owned())
        .spawn(move || stdin_reader(input, &job_tx, &reader_state, &reader_out));
    if spawned.is_err() {
        return ExitCode::from(exit_code::THREAD);
    }

    while let Ok((id, request)) = job_rx.recv() {
        let skip = state.lock().is_ok_and(|mut st| {
            st.queued.remove(&id);
            if st.cancelled_queued.remove(&id) {
                true
            } else {
                st.running = Some(Running {
                    id,
                    handle: None,
                    cancel_requested: false,
                });
                false
            }
        });
        if skip {
            // Already answered by the reader thread.
            continue;
        }
        let stream = match backend.generate_stream(request) {
            Ok(s) => s,
            Err(error) => {
                if let Ok(mut st) = state.lock() {
                    st.running = None;
                }
                send(
                    &out,
                    &FromWorker::Failed {
                        request_id: id,
                        error,
                    },
                );
                continue;
            }
        };
        if let Ok(mut st) = state.lock()
            && let Some(r) = st.running.as_mut()
        {
            if r.cancel_requested {
                stream.cancel();
            }
            r.handle = Some(stream.cancel_handle());
        }
        for item in stream {
            let msg = match item {
                Ok(event) => FromWorker::Event {
                    request_id: id,
                    event,
                },
                Err(error) => FromWorker::Failed {
                    request_id: id,
                    error,
                },
            };
            send(&out, &msg);
        }
        if let Ok(mut st) = state.lock() {
            st.running = None;
        }
    }
    ExitCode::SUCCESS
}

// ---------------------------------------------------------------------------
// Parent side
// ---------------------------------------------------------------------------

/// Which executable runs the worker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorkerProgram {
    /// This executable (`/proc/self/exe` on Linux) with [`WORKER_FLAG`].
    SelfExe,
    /// Another executable (tests use the `llamacage_worker_test` binary).
    Path(PathBuf),
}

/// Options of [`SubprocessBackend`].
#[derive(Debug, Clone)]
pub struct SubprocessOptions {
    /// Worker executable.
    pub program: WorkerProgram,
    /// Sandbox policy sent in `Init` and enforced on `Sandboxed` and `Ready`.
    pub sandbox: SandboxPolicy,
    /// Grace period after `Cancel` (or a dropped or overflowed stream)
    /// before the worker is killed and respawned.
    pub cancel_timeout: Duration,
    /// Deadline for `Hello`.
    pub hello_timeout: Duration,
    /// Deadline for `Sandboxed` plus `ModelVerified` (model hashing), and
    /// again, re-armed at `ModelVerified`, for `Ready` (model loading).
    pub init_timeout: Duration,
    /// Child stderr lines kept for diagnostics.
    pub stderr_tail_lines: usize,
    /// Also forward child stderr to this process's stderr.
    pub forward_stderr: bool,
    /// Respawns allowed within [`RESPAWN_WINDOW`] before the backend gives
    /// up (default [`MAX_RESPAWNS`]; the GPU canary uses 0).
    pub max_respawns: usize,
}

impl Default for SubprocessOptions {
    fn default() -> Self {
        Self {
            program: WorkerProgram::SelfExe,
            sandbox: SandboxPolicy::default(),
            cancel_timeout: Duration::from_secs(5),
            hello_timeout: Duration::from_secs(10),
            init_timeout: Duration::from_secs(300),
            stderr_tail_lines: 256,
            forward_stderr: false,
            max_respawns: MAX_RESPAWNS,
        }
    }
}

type ProtoIn = Box<dyn Write + Send>;

struct Shared {
    /// Queue of the current child's stdin writer thread (`None` between
    /// children). The lock only guards a non-blocking `try_send`.
    stdin: Mutex<Option<SyncSender<Vec<u8>>>>,
    pending: Mutex<HashMap<u64, EventSink>>,
    /// Requests sent to the current child that have not produced a terminal
    /// frame yet (independent of whether their consumer still exists).
    in_flight: Mutex<HashSet<u64>>,
    /// Ready-child counter behind the public `incarnation()`.
    incarnation: AtomicU64,
    /// Monotonic identity of every launch attempt, failed ones included:
    /// a stream end from one attempt can never be taken for another's.
    launch_seq: AtomicU64,
    child_pid: AtomicU32,
    stderr_tail: Mutex<VecDeque<String>>,
    sandbox: Mutex<Option<SandboxReport>>,
    dead: Mutex<Option<EngineError>>,
    /// Set by `Drop`: spawns and respawns in progress give up promptly.
    shutting_down: AtomicBool,
    /// Signal that terminated the most recent child that exited on its own
    /// (Unix; `None` for a normal exit or when unknown).
    last_exit_signal: Mutex<Option<i32>>,
}

impl Shared {
    fn new() -> Self {
        Self {
            stdin: Mutex::new(None),
            pending: Mutex::new(HashMap::new()),
            in_flight: Mutex::new(HashSet::new()),
            incarnation: AtomicU64::new(0),
            launch_seq: AtomicU64::new(0),
            child_pid: AtomicU32::new(0),
            stderr_tail: Mutex::new(VecDeque::new()),
            sandbox: Mutex::new(None),
            dead: Mutex::new(None),
            shutting_down: AtomicBool::new(false),
            last_exit_signal: Mutex::new(None),
        }
    }

    /// Queue a frame for the child. Never blocks: a full queue is
    /// [`EngineError::Busy`], a gone writer is [`EngineError::WorkerExited`].
    fn write(&self, msg: &ToWorker) -> Result<(), EngineError> {
        let frame = encode_frame(msg)?;
        let g = self
            .stdin
            .lock()
            .map_err(|_| proto_err("stdin lock poisoned"))?;
        let tx = g.as_ref().ok_or_else(|| EngineError::WorkerExited {
            message: "worker not running".to_owned(),
        })?;
        tx.try_send(frame).map_err(|e| match e {
            TrySendError::Full(_) => EngineError::Busy {
                message: format!("{WRITE_QUEUE_FRAMES} frames already queued for the worker"),
            },
            TrySendError::Disconnected(_) => EngineError::WorkerExited {
                message: "worker stdin closed".to_owned(),
            },
        })
    }

    /// Register request `id` and queue its `Generate` frame atomically with
    /// respect to respawns. Lock order (the only nesting in this module):
    /// `stdin`, then `pending`, then `in_flight`. The supervisor swaps
    /// children only under `stdin` and fails requests (`fail_all`) after
    /// releasing it, so a request is either registered on the child its
    /// frame was queued to, or refused; never queued to a new child with a
    /// sink already closed by the old one's failure.
    fn register_and_enqueue(
        &self,
        id: u64,
        sink: EventSink,
        frame: Vec<u8>,
    ) -> Result<(), EngineError> {
        let g = self
            .stdin
            .lock()
            .map_err(|_| proto_err("stdin lock poisoned"))?;
        let tx = g.as_ref().ok_or_else(|| EngineError::WorkerExited {
            message: "worker not running".to_owned(),
        })?;
        self.pending
            .lock()
            .map_err(|_| proto_err("pending lock poisoned"))?
            .insert(id, sink);
        if let Ok(mut f) = self.in_flight.lock() {
            f.insert(id);
        }
        match tx.try_send(frame) {
            Ok(()) => Ok(()),
            Err(e) => {
                // Roll back while still holding `stdin`.
                if let Ok(mut f) = self.in_flight.lock() {
                    f.remove(&id);
                }
                if let Ok(mut p) = self.pending.lock() {
                    p.remove(&id);
                }
                Err(match e {
                    TrySendError::Full(_) => EngineError::Busy {
                        message: format!(
                            "{WRITE_QUEUE_FRAMES} frames already queued for the worker"
                        ),
                    },
                    TrySendError::Disconnected(_) => EngineError::WorkerExited {
                        message: "worker stdin closed".to_owned(),
                    },
                })
            }
        }
    }

    fn take_pending(&self, id: u64) -> Option<EventSink> {
        self.pending.lock().ok().and_then(|mut p| p.remove(&id))
    }

    fn is_in_flight(&self, id: u64) -> bool {
        self.in_flight.lock().is_ok_and(|p| p.contains(&id))
    }

    /// The worker produced the terminal frame of `id`.
    fn request_done(&self, id: u64) {
        if let Ok(mut f) = self.in_flight.lock() {
            f.remove(&id);
        }
    }

    /// Fail every pending request. Non-blocking (see [`EventSink::finish`]).
    fn fail_all(&self, error_for: impl Fn(u64) -> EngineError) {
        if let Ok(mut f) = self.in_flight.lock() {
            f.clear();
        }
        let drained: Vec<(u64, EventSink)> = self
            .pending
            .lock()
            .map(|mut p| p.drain().collect())
            .unwrap_or_default();
        for (id, sink) in drained {
            sink.finish(Err(error_for(id)));
        }
    }
}

/// Block `SIGPIPE` on the calling thread. A write to a pipe whose reader
/// died then fails with `EPIPE` instead of raising `SIGPIPE`, which would
/// terminate a C, Swift, Kotlin, or Dart host that embeds this library and
/// never ignored the signal (Rust executables ignore it at start-up).
#[cfg(unix)]
fn block_sigpipe_on_this_thread() -> std::io::Result<()> {
    // SAFETY: `set` is a local signal set initialized by `sigemptyset`
    // before use; `pthread_sigmask` only changes this thread's mask and
    // accepts a null old-set pointer.
    let rc = unsafe {
        let mut set: libc::sigset_t = std::mem::zeroed();
        libc::sigemptyset(&raw mut set);
        libc::sigaddset(&raw mut set, libc::SIGPIPE);
        libc::pthread_sigmask(libc::SIG_BLOCK, &raw const set, std::ptr::null_mut())
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(std::io::Error::from_raw_os_error(rc))
    }
}

/// Make writes to the pipe `fd` fail with `EPIPE` instead of raising
/// `SIGPIPE` once its reader died. XNU sends that `SIGPIPE` to the whole
/// process, so a blocked signal mask on the writer thread alone does not
/// keep it away from a C, Swift, Kotlin, or Dart host.
#[cfg(target_os = "macos")]
fn set_nosigpipe(fd: &impl std::os::fd::AsRawFd) -> std::io::Result<()> {
    // SAFETY: `fd` is an open pipe descriptor borrowed for the duration of
    // the call; `F_SETNOSIGPIPE` takes one `int` argument and touches no
    // memory.
    let rc = unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_SETNOSIGPIPE, 1) };
    if rc == -1 {
        Err(std::io::Error::last_os_error())
    } else {
        Ok(())
    }
}

/// Whether `SIGPIPE` is blocked on the calling thread (tests).
#[cfg(all(unix, test))]
fn sigpipe_blocked_on_this_thread() -> bool {
    // SAFETY: queries this thread's mask into a local set (null new set).
    unsafe {
        let mut old: libc::sigset_t = std::mem::zeroed();
        libc::pthread_sigmask(libc::SIG_BLOCK, std::ptr::null(), &raw mut old) == 0
            && libc::sigismember(&raw const old, libc::SIGPIPE) == 1
    }
}

/// Start the per-child stdin writer: it owns the pipe and writes queued
/// frames in order. A failed write (the child died) ends it; dropping the
/// last sender closes the pipe, which the worker sees as end of stdin. On
/// Unix the writer thread blocks `SIGPIPE` first, so a child killed by
/// `retire_child` surfaces as `EPIPE`, never as a signal to the host.
fn spawn_writer(stdin: ProtoIn) -> std::io::Result<SyncSender<Vec<u8>>> {
    spawn_writer_with(stdin, |_| {})
}

fn spawn_writer_with(
    mut stdin: ProtoIn,
    on_start: impl FnOnce(bool) + Send + 'static,
) -> std::io::Result<SyncSender<Vec<u8>>> {
    let (tx, rx) = mpsc::sync_channel::<Vec<u8>>(WRITE_QUEUE_FRAMES);
    std::thread::Builder::new()
        .name("llamacage-worker-writer".to_owned())
        .spawn(move || {
            #[cfg(unix)]
            let protected = block_sigpipe_on_this_thread().is_ok();
            #[cfg(not(unix))]
            let protected = true;
            on_start(protected);
            if !protected {
                return;
            }
            while let Ok(frame) = rx.recv() {
                if stdin
                    .write_all(&frame)
                    .and_then(|()| stdin.flush())
                    .is_err()
                {
                    break;
                }
            }
        })?;
    Ok(tx)
}

/// `now + timeout` without overflow (`Instant + Duration` panics on
/// overflow, and a huge configured timeout must never panic, least of all
/// in `Drop`): saturates to roughly a century ahead.
fn deadline_after(timeout: Duration) -> Instant {
    let now = Instant::now();
    now.checked_add(timeout)
        .or_else(|| now.checked_add(Duration::from_secs(100 * 365 * 24 * 3600)))
        .unwrap_or(now)
}

enum SupMsg {
    /// A caller cancelled; kill the worker if the request is still in
    /// flight at `deadline`.
    Cancel {
        request_id: u64,
        deadline: Instant,
    },
    /// The consumer vanished or overflowed; tell the worker to stop and arm
    /// the same kill deadline.
    StreamGone {
        request_id: u64,
    },
    /// The protocol stream of launch attempt `launch_seq` ended.
    ChildGone {
        launch_seq: u64,
    },
    Shutdown,
}

/// [`InferenceBackend`] running the engine in a sandboxed child process.
pub struct SubprocessBackend {
    shared: Arc<Shared>,
    sup_tx: Sender<SupMsg>,
    supervisor: Option<JoinHandle<()>>,
    tools: Vec<ToolSpec>,
    next_id: AtomicU64,
    cancel_timeout: Duration,
    stream_capacity: usize,
}

impl std::fmt::Debug for SubprocessBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SubprocessBackend")
            .field("incarnation", &self.incarnation())
            .field("child_pid", &self.child_pid())
            .finish()
    }
}

fn program_path(p: &WorkerProgram) -> Result<PathBuf, EngineError> {
    match p {
        WorkerProgram::Path(p) => Ok(p.clone()),
        WorkerProgram::SelfExe => {
            if cfg!(target_os = "linux") {
                Ok(PathBuf::from("/proc/self/exe"))
            } else {
                std::env::current_exe().map_err(|e| EngineError::io(&e))
            }
        }
    }
}

/// Stderr lines of one worker start kept for a startup-failure message.
const STARTUP_STDERR_LINES: usize = 8;

/// Drain child stderr into `shared.stderr_tail` (and, for this child only,
/// the last [`STARTUP_STDERR_LINES`] lines into `recent`). `done` is dropped
/// when the stream ends, so a caller can wait for the last lines.
fn drain_stderr(
    stderr: impl Read + Send + 'static,
    shared: Arc<Shared>,
    cap: usize,
    forward: bool,
    recent: Arc<Mutex<VecDeque<String>>>,
    done: mpsc::Sender<()>,
) -> std::io::Result<()> {
    std::thread::Builder::new()
        .name("llamacage-worker-stderr".to_owned())
        .spawn(move || {
            let _done = done;
            let mut r = BufReader::new(stderr);
            let mut line = Vec::new();
            loop {
                line.clear();
                // Bounded: a missing newline can never grow memory without limit.
                let limit = u64::try_from(MAX_STDERR_LINE).unwrap_or(8192);
                match (&mut r).take(limit).read_until(b'\n', &mut line) {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {
                        let s = String::from_utf8_lossy(&line).trim_end().to_owned();
                        if forward {
                            eprintln!("[llamacage-worker] {s}");
                        }
                        if let Ok(mut r) = recent.lock() {
                            if r.len() >= STARTUP_STDERR_LINES {
                                r.pop_front();
                            }
                            r.push_back(s.clone());
                        }
                        if let Ok(mut t) = shared.stderr_tail.lock() {
                            if t.len() >= cap.max(1) {
                                t.pop_front();
                            }
                            t.push_back(s);
                        }
                    }
                }
            }
        })
        .map(|_| ())
}

/// Most stderr bytes appended to a startup-failure message.
const EXIT_STDERR_BYTES: usize = 512;

/// `message` plus the worker's exit status and its last non-empty stderr
/// lines (at most 4, joined with ` | `, and at most [`EXIT_STDERR_BYTES`],
/// keeping the most recent text), so a worker that dies during startup
/// says why instead of only that its protocol stream closed.
fn describe_worker_exit(message: &str, status: Option<&str>, stderr: &[String]) -> String {
    let mut out = message.to_owned();
    if let Some(status) = status {
        out.push_str(&format!(" ({status})"));
    }
    let lines: Vec<&str> = stderr
        .iter()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .collect();
    let tail = lines[lines.len().saturating_sub(4)..].join(" | ");
    if !tail.is_empty() {
        let mut start = tail.len().saturating_sub(EXIT_STDERR_BYTES);
        while !tail.is_char_boundary(start) {
            start += 1;
        }
        let cut = if start > 0 { "..." } else { "" };
        out.push_str(&format!("; stderr: {cut}{}", &tail[start..]));
    }
    out
}

/// Payload bytes of a non-terminal event: the text of a delta, or the
/// name plus serialized arguments of a tool call (0 for other events).
fn delta_len(event: &StreamEvent) -> usize {
    match event {
        StreamEvent::Text { delta } | StreamEvent::Thought { delta } => delta.len(),
        StreamEvent::ToolCall { call } => {
            call.name.len() + serde_json::to_string(&call.args).map_or(usize::MAX, |a| a.len())
        }
        _ => 0,
    }
}

fn reader_loop(
    mut stdout: impl Read,
    shared: &Shared,
    launch_seq: u64,
    handshake: Sender<Result<FromWorker, EngineError>>,
    sup_tx: &Sender<SupMsg>,
) {
    let mut handshake = Some(handshake);
    loop {
        match read_frame::<_, FromWorker>(&mut stdout) {
            Ok(Some(frame)) => match frame {
                FromWorker::Hello { .. }
                | FromWorker::Sandboxed { .. }
                | FromWorker::ModelVerified => {
                    if let Some(h) = &handshake {
                        let _ = h.send(Ok(frame));
                    }
                }
                FromWorker::Ready { .. }
                | FromWorker::InitFailed { .. }
                | FromWorker::Devices { .. } => {
                    if let Some(h) = handshake.take() {
                        let _ = h.send(Ok(frame));
                    }
                }
                FromWorker::Event { request_id, event } => {
                    if matches!(event, StreamEvent::Done { .. }) {
                        shared.request_done(request_id);
                        if let Some(sink) = shared.take_pending(request_id) {
                            sink.finish(Ok(event));
                        }
                    } else if delta_len(&event) > MAX_EVENT_DELTA_BYTES {
                        // A worker may not push unbounded text in one event.
                        if let Some(sink) = shared.take_pending(request_id) {
                            sink.finish(Err(proto_err(format!(
                                "event delta of {} bytes exceeds {MAX_EVENT_DELTA_BYTES}",
                                delta_len(&event)
                            ))));
                        }
                        let _ = sup_tx.send(SupMsg::StreamGone { request_id });
                    } else {
                        let sink = shared
                            .pending
                            .lock()
                            .ok()
                            .and_then(|p| p.get(&request_id).cloned());
                        // Never block on a consumer: a full or dropped stream
                        // ends the request and the worker is told to stop.
                        if let Some(sink) = sink
                            && sink.send(event).is_err()
                        {
                            shared.take_pending(request_id);
                            let _ = sup_tx.send(SupMsg::StreamGone { request_id });
                        }
                    }
                }
                FromWorker::Failed { request_id, error } => {
                    shared.request_done(request_id);
                    if let Some(sink) = shared.take_pending(request_id) {
                        sink.finish(Err(error));
                    }
                }
            },
            Ok(None) | Err(_) => {
                if let Some(h) = handshake.take() {
                    let _ = h.send(Err(EngineError::WorkerExited {
                        message: "worker closed its protocol stream".to_owned(),
                    }));
                }
                let _ = sup_tx.send(SupMsg::ChildGone { launch_seq });
                return;
            }
        }
    }
}

/// A launched worker process.
#[cfg(not(windows))]
struct WorkerChild {
    child: Option<Child>,
    pid: u32,
}

#[cfg(not(windows))]
impl WorkerChild {
    fn new(child: Child) -> Self {
        Self {
            pid: child.id(),
            child: Some(child),
        }
    }

    fn id(&self) -> u32 {
        self.pid
    }

    /// Kill and reap, waiting at most 5 s. A process that cannot be reaped
    /// in time (uninterruptible sleep in a driver) is reaped later by a
    /// detached thread, so no caller ever blocks on it.
    fn kill(&mut self) {
        let Some(mut c) = self.child.take() else {
            return;
        };
        let _ = c.kill();
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_secs(5) {
            match c.try_wait() {
                Ok(Some(_)) | Err(_) => return,
                Ok(None) => std::thread::sleep(Duration::from_millis(5)),
            }
        }
        let _ = std::thread::Builder::new()
            .name("llamacage-worker-reaper".to_owned())
            .spawn(move || {
                let _ = c.wait();
            });
    }

    /// Exit status once the process has exited, waiting at most `wait`.
    fn exit_status_within(&mut self, wait: Duration) -> Option<String> {
        let c = self.child.as_mut()?;
        let t0 = Instant::now();
        loop {
            match c.try_wait() {
                Ok(Some(status)) => return Some(status.to_string()),
                Ok(None) if t0.elapsed() < wait => std::thread::sleep(Duration::from_millis(5)),
                Ok(None) | Err(_) => return None,
            }
        }
    }

    /// Exit status if the process has exited.
    fn exit_status(&mut self) -> Option<String> {
        self.child
            .as_mut()?
            .try_wait()
            .ok()
            .flatten()
            .map(|s| s.to_string())
    }

    /// The signal that terminated the process, waiting at most `wait` for
    /// it to become reapable (its protocol stream can end a moment before).
    fn exit_signal_within(&mut self, wait: Duration) -> Option<i32> {
        let c = self.child.as_mut()?;
        let t0 = Instant::now();
        loop {
            match c.try_wait() {
                #[cfg(unix)]
                Ok(Some(status)) => {
                    return std::os::unix::process::ExitStatusExt::signal(&status);
                }
                #[cfg(not(unix))]
                Ok(Some(_)) => return None,
                Ok(None) if t0.elapsed() < wait => std::thread::sleep(Duration::from_millis(5)),
                Ok(None) | Err(_) => return None,
            }
        }
    }
}

#[cfg(not(windows))]
impl Drop for WorkerChild {
    fn drop(&mut self) {
        self.kill();
    }
}

#[cfg(windows)]
use self::windows::WorkerChild;

/// Parent-side facts merged into the worker's report (Windows).
#[derive(Debug, Clone, Copy, Default)]
#[cfg_attr(not(windows), allow(dead_code))]
struct LaunchFacts {
    job_object: bool,
    handle_list: bool,
}

struct Launched {
    child: WorkerChild,
    stdin: ProtoIn,
    stdout: Box<dyn Read + Send>,
    stderr: Box<dyn Read + Send>,
    facts: LaunchFacts,
}

/// Check a worker's sandbox report against the strict policy. `gpu_expected`
/// is what the parent granted ([`gpu_access_granted`]): a worker may never
/// widen its own sandbox by claiming GPU access (or GPU device paths) it was
/// not given.
fn verify_ready(
    policy: &SandboxPolicy,
    gpu_expected: bool,
    report: &SandboxReport,
) -> Result<(), EngineError> {
    if !policy.is_strict() {
        return Ok(());
    }
    if !report.is_fully_enforced() {
        return Err(EngineError::Sandbox {
            message: format!("worker sandbox weaker than the strict policy: {report:?}"),
        });
    }
    if report.gpu_access != gpu_expected {
        return Err(EngineError::Sandbox {
            message: format!(
                "worker reports gpu_access={} but the parent granted {gpu_expected}",
                report.gpu_access
            ),
        });
    }
    if !report.gpu_access && !report.read_write_device_paths.is_empty() {
        return Err(EngineError::Sandbox {
            message: format!(
                "worker without GPU access reports read-write device paths: {:?}",
                report.read_write_device_paths
            ),
        });
    }
    Ok(())
}

fn merge_launch_facts(report: &mut SandboxReport, facts: LaunchFacts) {
    if cfg!(windows) {
        report.job_object = facts.job_object;
        report.inherited_fds_closed = facts.handle_list;
        if facts.job_object {
            report.orphan_guard = "job_kill_on_close".to_owned();
        }
    }
}

/// The worker's environment: nothing inherited (D-Bus, SSH and GPG agent
/// sockets, runtime dirs, tokens), only what it needs. Without offload the
/// Vulkan loader loads no driver at all, so a broken driver can never crash
/// a CPU-only worker.
fn worker_env(config: &EngineConfig) -> Vec<(String, String)> {
    let mut env = vec![(PARENT_PID_ENV.to_owned(), std::process::id().to_string())];
    if cfg!(windows) {
        // The CRT and loader need `SystemRoot`; nothing else is passed.
        if let Ok(root) = std::env::var("SystemRoot") {
            env.push(("SystemRoot".to_owned(), root));
        }
    }
    if config.n_gpu_layers == 0 {
        env.push(("VK_LOADER_DRIVERS_DISABLE".to_owned(), "*".to_owned()));
    }
    env
}

#[cfg(not(windows))]
fn launch(
    program: &Path,
    env: &[(String, String)],
    _policy: &SandboxPolicy,
    _grants: &[(PathBuf, bool)],
) -> Result<Launched, EngineError> {
    let mut cmd = Command::new(program);
    cmd.arg(WORKER_FLAG)
        .env_clear()
        .envs(env.iter().map(|(k, v)| (k, v)))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd.spawn().map_err(|e| EngineError::WorkerExited {
        message: format!("spawn {}: {e}", program.display()),
    })?;
    let (Some(stdin), Some(stdout), Some(stderr)) =
        (child.stdin.take(), child.stdout.take(), child.stderr.take())
    else {
        WorkerChild::new(child).kill();
        return Err(proto_err("missing child pipes"));
    };
    #[cfg(target_os = "macos")]
    if let Err(e) = set_nosigpipe(&stdin) {
        WorkerChild::new(child).kill();
        return Err(EngineError::WorkerExited {
            message: format!("F_SETNOSIGPIPE on the worker stdin pipe: {e}"),
        });
    }
    Ok(Launched {
        child: WorkerChild::new(child),
        stdin: Box::new(stdin),
        stdout: Box::new(stdout),
        stderr: Box::new(stderr),
        facts: LaunchFacts::default(),
    })
}

#[cfg(windows)]
fn launch(
    program: &Path,
    env: &[(String, String)],
    policy: &SandboxPolicy,
    grants: &[(PathBuf, bool)],
) -> Result<Launched, EngineError> {
    windows::launch(program, env, policy, grants)
}

/// Canonical absolute form of an existing path (unchanged when it does not
/// exist, for example `mock://` test paths). On Windows the `\\?\` prefix of
/// plain drive paths is removed so native loaders accept it.
fn canonical_or_same(p: &Path) -> PathBuf {
    use crate::backend_llama::strip_verbatim;
    match std::fs::canonicalize(p) {
        Ok(c) => strip_verbatim(c),
        Err(_) => p.to_path_buf(),
    }
}

/// The executable actually launched: canonical and absolute (`\\?\` stripped
/// for drive paths on Windows), so ACL grants, the AppContainer name, and
/// the launch all name the same file. Linux keeps `/proc/self/exe` as is:
/// executing the magic link never races with a replaced path.
fn launch_program(program: &Path) -> PathBuf {
    if program == Path::new("/proc/self/exe") {
        program.to_path_buf()
    } else {
        canonical_or_same(program)
    }
}

/// Whether `dir` is the directory of the worker executable `program`, or
/// one of its ancestors (both canonical).
fn covers_program_dir(dir: &Path, program: &Path) -> bool {
    let exe_dir = std::fs::canonicalize(program)
        .ok()
        .map(crate::backend_llama::strip_verbatim)
        .and_then(|p| p.parent().map(Path::to_path_buf));
    let dir = canonical_or_same(dir);
    exe_dir.is_some_and(|e| e.starts_with(&dir))
}

/// The configuration and policy actually sent to a worker: every path is
/// canonical and absolute (the worker's working directory is meaningless,
/// System32 on Windows), and in `cpu-dispatch` builds the backend directory
/// is resolved for the worker's own executable.
///
/// # Errors
/// [`EngineError::InvalidConfig`] when the backend directory is the worker
/// executable's directory or one of its ancestors: no OS sandbox may grant
/// recursive read or execute (or an inheritable NTFS ACE) over the host
/// application directory. Ship the CPU variants in the dedicated
/// `ggml-backends` subdirectory instead.
fn prepare_launch(
    config: &EngineConfig,
    policy: &SandboxPolicy,
    program: &Path,
) -> Result<(EngineConfig, SandboxPolicy), EngineError> {
    let mut c = config.clone();
    c.model_path = canonical_or_same(&c.model_path);
    c.backend_dir = c
        .backend_dir
        .as_deref()
        .map(canonical_or_same)
        .or_else(|| crate::backend_llama::default_backend_dir(Some(program)));
    if cfg!(feature = "cpu-dispatch")
        && let Some(dir) = &c.backend_dir
        && covers_program_dir(dir, program)
    {
        return Err(EngineError::InvalidConfig {
            message: format!(
                "backend_dir {} is the worker executable's directory or an ancestor of it; \
                 ship the CPU variants in a dedicated {} subdirectory",
                dir.display(),
                crate::backend_llama::BACKENDS_SUBDIR
            ),
        });
    }
    let mut p = policy.clone();
    p.extra_read_paths = p
        .extra_read_paths
        .iter()
        .map(|x| canonical_or_same(x))
        .collect();
    p.gpu_cache_dir = p.gpu_cache_dir.as_deref().map(canonical_or_same);
    Ok((c, p))
}

/// Files the Windows AppContainer must be able to read: `(path, execute)`.
/// The program, the `cpu-dispatch` variants directory and every DLL in it,
/// and the `llama` and `ggml` DLLs next to the program also need execute.
/// Each variant DLL is listed on its own because a file moved or updated
/// into the directory keeps its own DACL instead of inheriting the
/// directory grant. The program's own directory (or an ancestor) is never
/// granted as a directory: only the explicit DLL files in it. Unused
/// elsewhere.
fn acl_grants(
    program: &Path,
    config: &EngineConfig,
    policy: &SandboxPolicy,
) -> Vec<(PathBuf, bool)> {
    let mut out = vec![(program.to_path_buf(), true)];
    if config.model_path.is_file() {
        out.push((config.model_path.clone(), false));
    }
    out.extend(policy.extra_read_paths.iter().map(|p| (p.clone(), false)));
    if cfg!(feature = "cpu-dispatch") {
        if let Some(dir) = crate::backend_llama::resolved_backend_dir(config.backend_dir.as_deref())
            .filter(|d| !covers_program_dir(d, program))
        {
            let variants = dll_files(&dir, |_| true);
            out.push((dir, true));
            out.extend(variants.into_iter().map(|p| (p, true)));
        }
        if let Some(dir) = program.parent() {
            let core = dll_files(dir, |n| n == "llama.dll" || n.starts_with("ggml"));
            out.extend(core.into_iter().map(|p| (p, true)));
        }
    }
    out
}

/// Regular `*.dll` files directly in `dir` whose lower-case name passes
/// `keep`, sorted. Empty when `dir` cannot be read.
fn dll_files(dir: &Path, keep: impl Fn(&str) -> bool) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut dlls: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
        .map(|e| e.path())
        .filter(|p| {
            p.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
                let n = n.to_ascii_lowercase();
                n.ends_with(".dll") && keep(&n)
            })
        })
        .collect();
    dlls.sort();
    dlls
}

/// First parent frame after `Hello`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FirstFrame {
    Init,
    ListDevices,
}

/// How far a worker start got: a failure is attributable to GPU driver
/// code only from [`SpawnStage::Sandboxed`] on for a device listing, and
/// only from [`SpawnStage::ModelVerified`] on for a model load.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum SpawnStage {
    /// Launched; the sandbox report is not verified yet.
    Launched,
    /// The worker's sandbox report was verified (`Sandboxed`).
    Sandboxed,
    /// The model file was verified and native loading began
    /// (`ModelVerified`), or the engine is ready.
    ModelVerified,
}

/// Why a spawn failed, how far it got, and (Unix) the signal that killed
/// the worker, when it died on its own.
#[derive(Debug)]
struct SpawnFailure {
    error: EngineError,
    stage: SpawnStage,
    exit_signal: Option<i32>,
}

impl From<EngineError> for SpawnFailure {
    fn from(error: EngineError) -> Self {
        Self {
            error,
            stage: SpawnStage::Launched,
            exit_signal: None,
        }
    }
}

fn millis(d: Duration) -> u64 {
    u64::try_from(d.as_millis()).unwrap_or(u64::MAX)
}

/// Wait for the next handshake frame until `deadline`, in short slices so a
/// backend being dropped is noticed promptly.
fn wait_frame(
    rx: &mpsc::Receiver<Result<FromWorker, EngineError>>,
    deadline: Instant,
    total: Duration,
    stage: &str,
    shared: &Shared,
) -> Result<FromWorker, EngineError> {
    loop {
        if shared.shutting_down.load(Ordering::SeqCst) {
            return Err(EngineError::EngineStopped);
        }
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(EngineError::Timeout {
                stage: stage.to_owned(),
                timeout_ms: millis(total),
            });
        }
        match rx.recv_timeout(left.min(SPAWN_POLL)) {
            Ok(r) => return r,
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => {
                return Err(EngineError::WorkerExited {
                    message: "worker reader ended".to_owned(),
                });
            }
        }
    }
}

/// Spawn a worker, check `Hello`, send `Init` (or `ListDevices`), verify the
/// `Sandboxed` report, follow `ModelVerified`, and wait for `Ready` (or
/// `Devices`). On `Init` the stdin writer is stored in `shared`; the answer
/// frame is returned with its report verified.
#[allow(clippy::too_many_lines)]
fn spawn_worker(
    opts: &SubprocessOptions,
    config: &EngineConfig,
    shared: &Arc<Shared>,
    sup_tx: &Sender<SupMsg>,
    first: FirstFrame,
) -> Result<(WorkerChild, FromWorker, u64), SpawnFailure> {
    if shared.shutting_down.load(Ordering::SeqCst) {
        return Err(EngineError::EngineStopped.into());
    }
    let program = launch_program(&program_path(&opts.program)?);
    let (config, policy) = prepare_launch(config, &opts.sandbox, &program)?;
    let Launched {
        mut child,
        stdin,
        stdout,
        stderr,
        facts,
    } = launch(
        &program,
        &worker_env(&config),
        &policy,
        &acl_grants(&program, &config, &policy),
    )?;
    let mut stage = SpawnStage::Launched;
    let recent_stderr = Arc::new(Mutex::new(VecDeque::new()));
    let (stderr_done_tx, stderr_done_rx) = mpsc::channel::<()>();
    let fail = |child: &mut WorkerChild, e: EngineError, stage: SpawnStage| {
        // A worker that died on its own: record the signal and the exit
        // status before the kill below can mask them (an unsolicited
        // `SIGKILL` is never a GPU verdict).
        let (exit_signal, error) = if let EngineError::WorkerExited { message } = e {
            let exit_signal = child.exit_signal_within(Duration::from_secs(1));
            let status = child.exit_status_within(Duration::from_millis(500));
            child.kill();
            // The last lines the worker wrote before it died; bounded, so a
            // leaked inherited stderr handle can never hang this path.
            let _ = stderr_done_rx.recv_timeout(Duration::from_millis(500));
            let lines: Vec<String> = recent_stderr
                .lock()
                .map(|r| r.iter().cloned().collect())
                .unwrap_or_default();
            let message = describe_worker_exit(&message, status.as_deref(), &lines);
            (exit_signal, EngineError::WorkerExited { message })
        } else {
            child.kill();
            (None, e)
        };
        Err(SpawnFailure {
            error,
            stage,
            exit_signal,
        })
    };
    // Unique per attempt (failed ones included), so a late stream end from
    // a failed attempt can never retire the child of a later one.
    let launch_seq = shared.launch_seq.fetch_add(1, Ordering::SeqCst) + 1;
    if let Err(e) = drain_stderr(
        stderr,
        shared.clone(),
        opts.stderr_tail_lines,
        opts.forward_stderr,
        recent_stderr.clone(),
        stderr_done_tx,
    ) {
        return fail(&mut child, EngineError::io(&e), stage);
    }

    let (hs_tx, hs_rx) = mpsc::channel();
    let reader_shared = shared.clone();
    let reader_sup = sup_tx.clone();
    if let Err(e) = std::thread::Builder::new()
        .name("llamacage-worker-stdout".to_owned())
        .spawn(move || reader_loop(stdout, &reader_shared, launch_seq, hs_tx, &reader_sup))
    {
        return fail(&mut child, EngineError::io(&e), stage);
    }

    let hello_deadline = deadline_after(opts.hello_timeout);
    match wait_frame(&hs_rx, hello_deadline, opts.hello_timeout, "hello", shared) {
        Ok(FromWorker::Hello {
            build_hash,
            protocol_version,
            ..
        }) => {
            if build_hash != BUILD_HASH || protocol_version != PROTOCOL_VERSION {
                return fail(
                    &mut child,
                    EngineError::WorkerHandshake {
                        expected_build_hash: BUILD_HASH.to_owned(),
                        expected_protocol: PROTOCOL_VERSION,
                        got_build_hash: build_hash,
                        got_protocol: protocol_version,
                    },
                    stage,
                );
            }
        }
        Ok(other) => {
            return fail(
                &mut child,
                proto_err(format!("expected hello, got {other:?}")),
                stage,
            );
        }
        Err(e) => return fail(&mut child, e, stage),
    }
    // From here on every frame goes through the writer thread, so a child
    // that stops reading can only stall that thread, never this one.
    let writer = match spawn_writer(stdin) {
        Ok(w) => w,
        Err(e) => return fail(&mut child, EngineError::io(&e), stage),
    };
    let gpu_expected = gpu_access_granted(&policy, &config);
    let msg = match first {
        FirstFrame::Init => ToWorker::Init {
            config,
            sandbox: policy.clone(),
        },
        FirstFrame::ListDevices => ToWorker::ListDevices {
            config,
            sandbox: policy.clone(),
        },
    };
    let queued = encode_frame(&msg).and_then(|f| {
        writer.try_send(f).map_err(|_| EngineError::WorkerExited {
            message: "worker stdin closed".to_owned(),
        })
    });
    if let Err(e) = queued {
        return fail(&mut child, e, stage);
    }
    let mut init_deadline = deadline_after(opts.init_timeout);
    match wait_frame(&hs_rx, init_deadline, opts.init_timeout, "sandbox", shared) {
        Ok(FromWorker::Sandboxed { mut sandbox }) => {
            merge_launch_facts(&mut sandbox, facts);
            if let Err(e) = verify_ready(&policy, gpu_expected, &sandbox) {
                return fail(&mut child, e, stage);
            }
            stage = SpawnStage::Sandboxed;
        }
        Ok(FromWorker::InitFailed { error }) => return fail(&mut child, error, stage),
        Ok(other) => {
            return fail(
                &mut child,
                proto_err(format!("expected sandboxed, got {other:?}")),
                stage,
            );
        }
        Err(e) => return fail(&mut child, e, stage),
    }
    let answer = loop {
        let wait_stage = match (first, stage) {
            (FirstFrame::ListDevices, _) => "devices",
            (FirstFrame::Init, SpawnStage::ModelVerified) => "model_load",
            (FirstFrame::Init, _) => "model_verify",
        };
        match wait_frame(&hs_rx, init_deadline, opts.init_timeout, wait_stage, shared) {
            Ok(FromWorker::ModelVerified)
                if first == FirstFrame::Init && stage == SpawnStage::Sandboxed =>
            {
                stage = SpawnStage::ModelVerified;
                // Hashing (a slow cold disk) and loading each get the full
                // budget: the hash never eats into the GPU load deadline.
                init_deadline = deadline_after(opts.init_timeout);
            }
            Ok(FromWorker::Ready { mut sandbox }) if first == FirstFrame::Init => {
                merge_launch_facts(&mut sandbox, facts);
                if let Err(e) = verify_ready(&policy, gpu_expected, &sandbox) {
                    return fail(&mut child, e, stage);
                }
                if let Ok(mut s) = shared.sandbox.lock() {
                    *s = Some(sandbox.clone());
                }
                break FromWorker::Ready { sandbox };
            }
            Ok(FromWorker::Devices {
                devices,
                mut sandbox,
            }) if first == FirstFrame::ListDevices => {
                merge_launch_facts(&mut sandbox, facts);
                if let Err(e) = verify_ready(&policy, gpu_expected, &sandbox) {
                    return fail(&mut child, e, stage);
                }
                break FromWorker::Devices { devices, sandbox };
            }
            Ok(FromWorker::InitFailed { error }) => return fail(&mut child, error, stage),
            Ok(other) => {
                return fail(
                    &mut child,
                    proto_err(format!("unexpected answer to {first:?}: {other:?}")),
                    stage,
                );
            }
            Err(e) => return fail(&mut child, e, stage),
        }
    };
    if first == FirstFrame::Init
        && let Ok(mut s) = shared.stdin.lock()
    {
        *s = Some(writer);
    }
    shared.child_pid.store(child.id(), Ordering::SeqCst);
    // Published only once the child is ready, so a caller that sees a new
    // incarnation can use it at once.
    shared.incarnation.fetch_add(1, Ordering::SeqCst);
    // A fresh child: a signal that killed its predecessor must never be
    // attributed to it.
    if let Ok(mut s) = shared.last_exit_signal.lock() {
        *s = None;
    }
    Ok((child, answer, launch_seq))
}

struct Supervisor<'a> {
    opts: &'a SubprocessOptions,
    config: &'a EngineConfig,
    shared: &'a Arc<Shared>,
    sup_tx: &'a Sender<SupMsg>,
    child: Option<WorkerChild>,
    /// `launch_seq` of `child`.
    child_seq: u64,
    respawn_at: Option<Instant>,
    recent_respawns: VecDeque<Instant>,
    /// Kill deadlines of cancelled requests, cleared only when the worker
    /// sends their terminal frame (so a cancel ignored on a dropped or
    /// overflowed stream still gets the worker killed).
    cancelling: HashMap<u64, Instant>,
}

impl Supervisor<'_> {
    /// Kill the current child (if any), fail its requests, and schedule a
    /// respawn with exponential backoff. Returns `false` once the retry cap
    /// is exhausted (the backend is then dead).
    fn retire_child(&mut self, why: &str) -> bool {
        // Kill first: that closes the pipe's read end, so a writer stalled
        // on a full pipe fails with `EPIPE` instead of blocking forever.
        if let Some(mut c) = self.child.take() {
            c.kill();
        }
        if let Ok(mut s) = self.shared.stdin.lock() {
            *s = None;
        }
        // A dead child's containment is never reported as live.
        if let Ok(mut s) = self.shared.sandbox.lock() {
            *s = None;
        }
        self.cancelling.clear();
        let msg = why.to_owned();
        self.shared.fail_all(|_| EngineError::WorkerExited {
            message: msg.clone(),
        });
        let now = Instant::now();
        while self
            .recent_respawns
            .front()
            .is_some_and(|t| now.duration_since(*t) > RESPAWN_WINDOW)
        {
            self.recent_respawns.pop_front();
        }
        if self.recent_respawns.len() >= self.opts.max_respawns {
            self.mark_dead(EngineError::WorkerExited {
                message: format!(
                    "respawn limit reached: {} restarts within {} s ({why})",
                    self.opts.max_respawns,
                    RESPAWN_WINDOW.as_secs()
                ),
            });
            return false;
        }
        let shift = u32::try_from(self.recent_respawns.len())
            .unwrap_or(6)
            .min(6);
        let backoff = (Duration::from_millis(100) * (1u32 << shift)).min(Duration::from_secs(5));
        self.recent_respawns.push_back(now);
        self.respawn_at = Some(now + backoff);
        true
    }

    /// The current child exited on its own: record the signal that killed
    /// it (if any) before failing its requests, then retire it.
    fn child_exited(&mut self) -> bool {
        let Some(child) = self.child.as_mut() else {
            return true;
        };
        let signal = child.exit_signal_within(Duration::from_secs(1));
        // The stream can end a moment before the process is reapable (on
        // Windows in particular); wait briefly so a crash reports its code.
        let status = child.exit_status_within(Duration::from_millis(500));
        if let Ok(mut s) = self.shared.last_exit_signal.lock() {
            *s = signal;
        }
        let why = match status {
            Some(status) => format!("worker exited ({status})"),
            // Still running: only reached for this child's own stream end
            // (see `child_gone`), so it is unusable and is killed.
            None => "worker closed its protocol stream while still running".to_owned(),
        };
        self.retire_child(&why)
    }

    /// The protocol stream of launch attempt `launch_seq` ended. Only the
    /// live child's own stream end retires it: a late message from a failed
    /// earlier attempt is ignored. Returns `false` once the backend is dead.
    fn child_gone(&mut self, launch_seq: u64) -> bool {
        if self.child.is_none() || launch_seq != self.child_seq {
            return true;
        }
        self.child_exited()
    }

    fn mark_dead(&self, e: EngineError) {
        if let Ok(mut d) = self.shared.dead.lock() {
            *d = Some(e);
        }
    }

    fn try_respawn(&mut self) -> bool {
        self.respawn_at = None;
        match spawn_worker(
            self.opts,
            self.config,
            self.shared,
            self.sup_tx,
            FirstFrame::Init,
        ) {
            Ok((c, _, seq)) => {
                self.child = Some(c);
                self.child_seq = seq;
                true
            }
            Err(SpawnFailure {
                error: EngineError::EngineStopped,
                ..
            }) => false,
            Err(f) => self.retire_child(&format!("respawn failed: {}", f.error)),
        }
    }

    fn shutdown(&mut self) {
        // Ask for a clean exit without ever waiting on the queue lock.
        if let Ok(g) = self.shared.stdin.try_lock()
            && let Some(tx) = g.as_ref()
            && let Ok(frame) = encode_frame(&ToWorker::Shutdown)
        {
            let _ = tx.try_send(frame);
        }
        if let Some(mut child) = self.child.take() {
            let t0 = Instant::now();
            while t0.elapsed() < Duration::from_secs(2) {
                if child.exit_status().is_some() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            child.kill();
        }
        if let Ok(mut s) = self.shared.stdin.lock() {
            *s = None;
        }
        self.shared.fail_all(|_| EngineError::EngineStopped);
    }

    fn arm(&mut self, id: u64, deadline: Instant) {
        let d = self.cancelling.entry(id).or_insert(deadline);
        *d = (*d).min(deadline);
    }

    fn run(&mut self, sup_rx: &mpsc::Receiver<SupMsg>) {
        loop {
            let now = Instant::now();
            let timeout = self
                .cancelling
                .values()
                .copied()
                .chain(self.respawn_at)
                .map(|d| d.saturating_duration_since(now))
                .chain(self.child.is_some().then_some(CHILD_POLL))
                .min()
                .unwrap_or(Duration::from_secs(3600));
            match sup_rx.recv_timeout(timeout) {
                Ok(SupMsg::Cancel {
                    request_id,
                    deadline,
                }) => {
                    if self.child.is_some() && self.shared.is_in_flight(request_id) {
                        self.arm(request_id, deadline);
                    }
                }
                Ok(SupMsg::StreamGone { request_id }) => {
                    if self.child.is_some() && self.shared.is_in_flight(request_id) {
                        self.arm(request_id, deadline_after(self.opts.cancel_timeout));
                        // Non-blocking enqueue; the deadline covers a worker
                        // that never reads it.
                        let _ = self.shared.write(&ToWorker::Cancel { request_id });
                    }
                }
                Ok(SupMsg::ChildGone { launch_seq }) => {
                    if !self.child_gone(launch_seq) {
                        return;
                    }
                }
                Ok(SupMsg::Shutdown) | Err(RecvTimeoutError::Disconnected) => {
                    self.shutdown();
                    return;
                }
                Err(RecvTimeoutError::Timeout) => {}
            }
            // A dead child is noticed even if a descendant kept its stdout
            // open (no end of stream would ever arrive).
            if self
                .child
                .as_mut()
                .and_then(WorkerChild::exit_status)
                .is_some()
                && !self.child_exited()
            {
                return;
            }
            let now = Instant::now();
            if self.respawn_at.is_some_and(|t| t <= now) && !self.try_respawn() {
                return;
            }
            let shared = self.shared;
            self.cancelling.retain(|id, _| shared.is_in_flight(*id));
            let expired: Vec<u64> = self
                .cancelling
                .iter()
                .filter(|(_, d)| **d <= now)
                .map(|(id, _)| *id)
                .collect();
            if !expired.is_empty() {
                // A running request ignored cooperative cancellation.
                for id in &expired {
                    if let Some(sink) = shared.take_pending(*id) {
                        sink.finish(Err(EngineError::Cancelled));
                    }
                }
                if !self.retire_child("worker killed after cancel timeout") {
                    return;
                }
            }
        }
    }
}

impl SubprocessBackend {
    /// Spawn the worker, handshake, verify the sandbox report, initialize
    /// the engine, and wait for `Ready`.
    ///
    /// # Errors
    /// Spawn, handshake, sandbox, or engine init failures.
    pub fn start(config: EngineConfig, opts: SubprocessOptions) -> Result<Self, EngineError> {
        Self::start_inner(config, opts).map_err(|f| f.error)
    }

    fn start_inner(config: EngineConfig, opts: SubprocessOptions) -> Result<Self, SpawnFailure> {
        let mut tools = config.tools.clone();
        tools.sort_by(|a, b| a.name.cmp(&b.name));
        let shared = Arc::new(Shared::new());
        let (sup_tx, sup_rx) = mpsc::channel();
        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<(), SpawnFailure>>(1);
        let sup_shared = shared.clone();
        let sup_tx2 = sup_tx.clone();
        let cancel_timeout = opts.cancel_timeout;
        let stream_capacity = if config.stream_capacity == 0 {
            DEFAULT_STREAM_CAPACITY
        } else {
            config.stream_capacity
        };
        let supervisor = std::thread::Builder::new()
            .name("llamacage-supervisor".to_owned())
            .spawn(move || {
                let (child, child_seq) =
                    match spawn_worker(&opts, &config, &sup_shared, &sup_tx2, FirstFrame::Init) {
                        Ok((c, _, seq)) => {
                            let _ = ready_tx.send(Ok(()));
                            (c, seq)
                        }
                        Err(e) => {
                            let _ = ready_tx.send(Err(e));
                            return;
                        }
                    };
                let mut sup = Supervisor {
                    opts: &opts,
                    config: &config,
                    shared: &sup_shared,
                    sup_tx: &sup_tx2,
                    child: Some(child),
                    child_seq,
                    respawn_at: None,
                    recent_respawns: VecDeque::new(),
                    cancelling: HashMap::new(),
                };
                sup.run(&sup_rx);
            })
            .map_err(|e| SpawnFailure::from(EngineError::io(&e)))?;
        match ready_rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                let _ = supervisor.join();
                return Err(e);
            }
            Err(_) => return Err(EngineError::EngineStopped.into()),
        }
        Ok(Self {
            shared,
            sup_tx,
            supervisor: Some(supervisor),
            tools,
            next_id: AtomicU64::new(1),
            cancel_timeout,
            stream_capacity,
        })
    }

    /// Child incarnation (increments when a respawned child is ready).
    #[must_use]
    pub fn incarnation(&self) -> u64 {
        self.shared.incarnation.load(Ordering::SeqCst)
    }

    /// Pid of the current (ready) child.
    #[must_use]
    pub fn child_pid(&self) -> u32 {
        self.shared.child_pid.load(Ordering::SeqCst)
    }

    /// Recent child stderr lines (each at most [`MAX_STDERR_LINE`] bytes).
    #[must_use]
    pub fn stderr_tail(&self) -> Vec<String> {
        self.shared
            .stderr_tail
            .lock()
            .map(|t| t.iter().cloned().collect())
            .unwrap_or_default()
    }

    /// Sandbox report of the current child.
    #[must_use]
    pub fn sandbox_report(&self) -> Option<SandboxReport> {
        self.shared.sandbox.lock().ok().and_then(|s| s.clone())
    }

    fn cancel_request(shared: &Shared, sup_tx: &Sender<SupMsg>, id: u64, timeout: Duration) {
        if !shared.is_in_flight(id) {
            return;
        }
        // Arm the watchdog first, so a stalled pipe can never prevent the
        // kill-and-respawn path; the frame itself is a non-blocking enqueue.
        let _ = sup_tx.send(SupMsg::Cancel {
            request_id: id,
            deadline: deadline_after(timeout),
        });
        let _ = shared.write(&ToWorker::Cancel { request_id: id });
    }
}

impl InferenceBackend for SubprocessBackend {
    fn generate_stream(&self, request: GenerateRequest) -> Result<GenerationStream, EngineError> {
        if let Some(e) = self.shared.dead.lock().ok().and_then(|d| d.clone()) {
            return Err(e);
        }
        if self.shared.shutting_down.load(Ordering::SeqCst) {
            return Err(EngineError::EngineStopped);
        }
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let shared = Arc::downgrade(&self.shared);
        let sup_tx = Mutex::new(self.sup_tx.clone());
        let timeout = self.cancel_timeout;
        let cancel = CancelHandle::new(move || {
            if let (Some(shared), Ok(tx)) = (shared.upgrade(), sup_tx.lock()) {
                Self::cancel_request(&shared, &tx, id, timeout);
            }
        });
        let (sink, stream) = stream_channel(id, self.stream_capacity, cancel);
        let frame = encode_frame(&ToWorker::Generate {
            request_id: id,
            request,
        })?;
        self.shared.register_and_enqueue(id, sink, frame)?;
        Ok(stream)
    }

    fn cancel_handle(&self) -> CancelHandle {
        let shared = Arc::downgrade(&self.shared);
        let sup_tx = Mutex::new(self.sup_tx.clone());
        let timeout = self.cancel_timeout;
        CancelHandle::new(move || {
            if let (Some(shared), Ok(tx)) = (shared.upgrade(), sup_tx.lock()) {
                let ids: Vec<u64> = shared
                    .in_flight
                    .lock()
                    .map(|p| p.iter().copied().collect())
                    .unwrap_or_default();
                for id in ids {
                    Self::cancel_request(&shared, &tx, id, timeout);
                }
            }
        })
    }

    fn tools(&self) -> &[ToolSpec] {
        &self.tools
    }
}

impl Drop for SubprocessBackend {
    fn drop(&mut self) {
        // A respawn in progress sees this within `SPAWN_POLL`, so the join
        // never waits for a full `init_timeout`.
        self.shared.shutting_down.store(true, Ordering::SeqCst);
        let _ = self.sup_tx.send(SupMsg::Shutdown);
        if let Some(j) = self.supervisor.take() {
            let _ = j.join();
        }
    }
}

// ---------------------------------------------------------------------------
// GPU probing in isolated workers
// ---------------------------------------------------------------------------

/// [`GpuProber`] that enumerates devices and runs the canary inside
/// sandboxed `--llamacage-worker` children, never in the host process.
#[derive(Debug, Clone)]
pub struct SubprocessGpuProber {
    /// Base configuration (model, threads); offload fields are overridden.
    pub config: EngineConfig,
    /// Worker options; `sandbox.gpu_access` is forced on, respawns off.
    pub options: SubprocessOptions,
    /// Deadline for one enumeration worker.
    pub enumerate_timeout: Duration,
    /// Deadline for each canary phase: model hashing, model loading (the
    /// deadline is re-armed at `ModelVerified`), and the generation (from
    /// `Ready`).
    pub canary_timeout: Duration,
}

impl SubprocessGpuProber {
    /// Prober with a 30 s enumeration and a 120 s canary deadline.
    #[must_use]
    pub fn new(config: EngineConfig, options: SubprocessOptions) -> Self {
        Self {
            config,
            options,
            enumerate_timeout: Duration::from_secs(30),
            canary_timeout: Duration::from_secs(120),
        }
    }

    fn gpu_options(&self, timeout: Duration) -> SubprocessOptions {
        let mut o = self.options.clone();
        o.sandbox.gpu_access = true;
        o.init_timeout = timeout;
        o.max_respawns = 0;
        o
    }
}

/// A worker failure before its sandbox report was verified is a launch or
/// containment problem, never a GPU verdict: it is reported as
/// [`EngineError::Sandbox`] (typed errors other than crashes and timeouts are
/// kept as they are).
fn unverified(e: EngineError) -> EngineError {
    match e {
        EngineError::WorkerExited { .. }
        | EngineError::Timeout { .. }
        | EngineError::WorkerProtocol { .. } => EngineError::Sandbox {
            message: format!("worker failed before its sandbox was verified: {e}"),
        },
        other => other,
    }
}

/// Whether a worker was terminated by an unsolicited `SIGKILL`: the host
/// out-of-memory killer or an external kill, not a crash of driver code
/// (`SIGSEGV`, `SIGBUS`, `SIGILL`, `SIGFPE`, `SIGABRT`, or a driver exit).
fn killed_externally(exit_signal: Option<i32>) -> bool {
    #[cfg(unix)]
    {
        exit_signal == Some(libc::SIGKILL)
    }
    #[cfg(not(unix))]
    {
        let _ = exit_signal;
        false
    }
}

/// Map a canary failure to an outcome. Only a crash or a timeout after the
/// worker verified the model file (`ModelVerified`, so GPU offload had begun)
/// is a GPU verdict. Earlier failures (spawn, handshake, sandbox, checksum,
/// I/O, a slow cold-disk hash hitting the deadline) are
/// [`CanaryOutcome::Failed`], which never persists a `bad_gpu` marker. An
/// unsolicited `SIGKILL` after `ModelVerified` (host out-of-memory killer,
/// external kill) is [`CanaryOutcome::Killed`]: a strike, never a verdict
/// by itself.
fn classify_canary_error(
    e: EngineError,
    stage: SpawnStage,
    exit_signal: Option<i32>,
) -> CanaryOutcome {
    match stage {
        SpawnStage::Launched => CanaryOutcome::Failed {
            error: unverified(e),
        },
        SpawnStage::Sandboxed => CanaryOutcome::Failed {
            error: match e {
                EngineError::WorkerExited { message } => EngineError::WorkerExited {
                    message: format!("{message} (before the model was verified)"),
                },
                other => other,
            },
        },
        SpawnStage::ModelVerified => match e {
            EngineError::WorkerExited { message } if killed_externally(exit_signal) => {
                CanaryOutcome::Killed {
                    message: format!(
                        "{message}: killed by SIGKILL (host out-of-memory killer or an external kill)"
                    ),
                }
            }
            EngineError::WorkerExited { message } => CanaryOutcome::Crashed { message },
            EngineError::Timeout { timeout_ms, .. } => CanaryOutcome::TimedOut { timeout_ms },
            error => CanaryOutcome::Failed { error },
        },
    }
}

impl GpuProber for SubprocessGpuProber {
    fn enumerate(&mut self) -> Result<Vec<GpuDevice>, EngineError> {
        let mut config = self.config.clone();
        config.n_gpu_layers = crate::gpu::GPU_ALL_LAYERS;
        config.gpu_device = None;
        let opts = self.gpu_options(self.enumerate_timeout);
        let shared = Arc::new(Shared::new());
        let (tx, _rx) = mpsc::channel();
        // Enumeration loads no model: driver attribution starts as soon as
        // the sandbox report is verified.
        let (mut child, answer, _) = match spawn_worker(
            &opts,
            &config,
            &shared,
            &tx,
            FirstFrame::ListDevices,
        ) {
            Ok(r) => r,
            Err(f)
                if f.stage >= SpawnStage::Sandboxed
                    && matches!(f.error, EngineError::WorkerExited { .. })
                    && killed_externally(f.exit_signal) =>
            {
                return Err(EngineError::Io {
                    message: format!(
                        "enumeration worker killed by SIGKILL (host out-of-memory killer or an external kill), not a driver verdict: {}",
                        f.error
                    ),
                });
            }
            Err(f) if f.stage >= SpawnStage::Sandboxed => return Err(f.error),
            Err(f) => return Err(unverified(f.error)),
        };
        child.kill();
        match answer {
            FromWorker::Devices { devices, .. } => Ok(devices),
            other => Err(proto_err(format!("expected devices, got {other:?}"))),
        }
    }

    fn canary(&mut self, device: &GpuDevice) -> CanaryOutcome {
        let timeout = self.canary_timeout;
        let mut config = self.config.clone();
        config.n_gpu_layers = crate::gpu::GPU_ALL_LAYERS;
        config.gpu_device = Some(device.name.clone());
        let backend = match SubprocessBackend::start_inner(config, self.gpu_options(timeout)) {
            Ok(b) => b,
            Err(f) => return classify_canary_error(f.error, f.stage, f.exit_signal),
        };
        // From here on the model is loaded (`Ready`).
        let last_signal =
            |b: &SubprocessBackend| b.shared.last_exit_signal.lock().ok().and_then(|s| *s);
        let stream = match backend.generate_stream(crate::gpu::canary_request()) {
            Ok(s) => s,
            Err(e) => {
                return classify_canary_error(e, SpawnStage::ModelVerified, last_signal(&backend));
            }
        };
        let (tx, rx) = mpsc::channel();
        let collector = std::thread::Builder::new()
            .name("llamacage-gpu-canary".to_owned())
            .spawn(move || {
                let _ = tx.send(stream.collect_all());
            });
        if let Err(e) = collector {
            return CanaryOutcome::Failed {
                error: EngineError::io(&e),
            };
        }
        // The generation budget is measured from `Ready`.
        let outcome = match rx.recv_timeout(timeout) {
            Ok(Ok(c)) => match crate::gpu::validate_canary(&c) {
                Ok(()) => CanaryOutcome::Passed,
                Err(message) => CanaryOutcome::InvalidOutput { message },
            },
            Ok(Err(e)) => {
                classify_canary_error(e, SpawnStage::ModelVerified, last_signal(&backend))
            }
            Err(RecvTimeoutError::Timeout) => CanaryOutcome::TimedOut {
                timeout_ms: millis(timeout),
            },
            // The collector thread died without a result (it panicked):
            // a host-side fault, never a GPU verdict.
            Err(RecvTimeoutError::Disconnected) => CanaryOutcome::Failed {
                error: EngineError::Io {
                    message: "canary collector ended without a result".to_owned(),
                },
            },
        };
        // Dropping the backend kills the canary worker (and its GPU context).
        drop(backend);
        outcome
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canary_failures_before_sandbox_verification_are_never_gpu_verdicts() {
        let crash = EngineError::WorkerExited {
            message: "signal 11".into(),
        };
        let timeout = EngineError::Timeout {
            stage: "init".into(),
            timeout_ms: 100,
        };
        // After the model was verified: genuine GPU verdicts.
        assert!(matches!(
            classify_canary_error(crash.clone(), SpawnStage::ModelVerified, None),
            CanaryOutcome::Crashed { .. }
        ));
        assert_eq!(
            classify_canary_error(timeout.clone(), SpawnStage::ModelVerified, None),
            CanaryOutcome::TimedOut { timeout_ms: 100 }
        );
        // Before verification: typed, never persisted.
        for e in [
            crash,
            timeout,
            EngineError::Sandbox {
                message: "landlock".into(),
            },
            EngineError::Io {
                message: "x".into(),
            },
            EngineError::ChecksumMismatch {
                expected: "a".into(),
                actual: "b".into(),
            },
            EngineError::WorkerHandshake {
                expected_build_hash: "a".into(),
                expected_protocol: PROTOCOL_VERSION,
                got_build_hash: "b".into(),
                got_protocol: PROTOCOL_VERSION,
            },
        ] {
            match classify_canary_error(e, SpawnStage::Launched, None) {
                CanaryOutcome::Failed { error } => {
                    assert_ne!(error.code(), "worker_exited");
                    assert_ne!(error.code(), "timeout");
                }
                other => panic!("unexpected {other:?}"),
            }
        }
    }

    /// Between `Sandboxed` and `ModelVerified` the worker only hashes the
    /// model file: a timeout (slow cold disk) or an exit there is never a GPU
    /// verdict.
    #[test]
    fn canary_failures_before_model_verification_are_never_gpu_verdicts() {
        for e in [
            EngineError::WorkerExited {
                message: "signal 6".into(),
            },
            EngineError::Timeout {
                stage: "model_verify".into(),
                timeout_ms: 120_000,
            },
        ] {
            let o = classify_canary_error(e, SpawnStage::Sandboxed, None);
            assert!(matches!(o, CanaryOutcome::Failed { .. }), "{o:?}");
            assert!(!o.is_gpu_failure());
        }
    }

    /// An unsolicited `SIGKILL` (host out-of-memory killer) after the model
    /// was verified is never a GPU verdict; real crash signals are.
    #[cfg(unix)]
    #[test]
    fn unsolicited_sigkill_is_never_a_gpu_verdict() {
        let exited = || EngineError::WorkerExited {
            message: "worker exited".into(),
        };
        let o = classify_canary_error(exited(), SpawnStage::ModelVerified, Some(libc::SIGKILL));
        assert!(matches!(o, CanaryOutcome::Killed { .. }), "{o:?}");
        assert!(!o.is_gpu_failure());
        for sig in [
            libc::SIGSEGV,
            libc::SIGABRT,
            libc::SIGBUS,
            libc::SIGILL,
            libc::SIGFPE,
        ] {
            let o = classify_canary_error(exited(), SpawnStage::ModelVerified, Some(sig));
            assert!(matches!(o, CanaryOutcome::Crashed { .. }), "{sig}: {o:?}");
        }
        // A driver that exits with a status (no signal) is a crash too.
        assert!(matches!(
            classify_canary_error(exited(), SpawnStage::ModelVerified, None),
            CanaryOutcome::Crashed { .. }
        ));
    }

    fn sink(id: u64) -> EventSink {
        let (sink, stream) = stream_channel(id, 4, CancelHandle::new(|| {}));
        std::mem::forget(stream);
        sink
    }

    /// Registration and enqueue are one step under the `stdin` lock: with
    /// no child nothing is registered, a full queue rolls back, and across
    /// respawns every request is registered on exactly the child its frame
    /// was queued to (a retired child's `fail_all` never takes a request
    /// that was queued to the next child, and never misses one of its own).
    #[test]
    fn generate_registration_is_atomic_with_respawns() {
        let shared = Arc::new(Shared::new());
        let e = shared
            .register_and_enqueue(1, sink(1), vec![1])
            .unwrap_err();
        assert_eq!(e.code(), "worker_exited");
        assert!(shared.pending.lock().unwrap().is_empty());
        assert!(!shared.is_in_flight(1));

        let (tx, _rx) = mpsc::sync_channel::<Vec<u8>>(1);
        *shared.stdin.lock().unwrap() = Some(tx);
        shared.register_and_enqueue(2, sink(2), vec![2]).unwrap();
        let e = shared
            .register_and_enqueue(3, sink(3), vec![3])
            .unwrap_err();
        assert_eq!(e.code(), "busy");
        assert!(shared.pending.lock().unwrap().contains_key(&2));
        assert!(!shared.pending.lock().unwrap().contains_key(&3));
        assert!(shared.is_in_flight(2) && !shared.is_in_flight(3));

        // Respawn storm: the supervisor side retires the child (clears
        // `stdin`, then `fail_all`) and installs a new one, while a caller
        // registers requests as fast as it can.
        let shared = Arc::new(Shared::new());
        let rounds = 200usize;
        let mut receivers = Vec::new();
        let mut senders = Vec::new();
        for _ in 0..=rounds {
            let (tx, rx) = mpsc::sync_channel::<Vec<u8>>(1 << 16);
            senders.push(tx);
            receivers.push(rx);
        }
        *shared.stdin.lock().unwrap() = Some(senders[0].clone());
        let done = Arc::new(AtomicBool::new(false));
        let caller = {
            let (shared, done) = (shared.clone(), done.clone());
            std::thread::spawn(move || {
                let mut ok = Vec::new();
                let mut id = 0u64;
                while !done.load(Ordering::SeqCst) {
                    id += 1;
                    if shared
                        .register_and_enqueue(id, sink(id), id.to_le_bytes().to_vec())
                        .is_ok()
                    {
                        ok.push(id);
                    }
                }
                ok
            })
        };
        for next in senders.iter().skip(1) {
            *shared.stdin.lock().unwrap() = None;
            shared.fail_all(|_| EngineError::WorkerExited {
                message: "retired".into(),
            });
            *shared.stdin.lock().unwrap() = Some(next.clone());
            std::thread::yield_now();
        }
        done.store(true, Ordering::SeqCst);
        let ok = caller.join().unwrap();
        let pending: HashSet<u64> = shared.pending.lock().unwrap().keys().copied().collect();
        let last = receivers.len() - 1;
        let mut seen = 0usize;
        for (child, rx) in receivers.iter().enumerate() {
            for frame in rx.try_iter() {
                let id = u64::from_le_bytes(frame.try_into().unwrap());
                seen += 1;
                if child == last {
                    assert!(pending.contains(&id), "{id} lost on the live child");
                    assert!(shared.is_in_flight(id));
                } else {
                    assert!(
                        !pending.contains(&id),
                        "{id} survived the retirement of child {child}"
                    );
                }
            }
        }
        assert_eq!(seen, ok.len(), "every accepted request was queued once");
    }

    #[test]
    fn worker_exit_message_carries_status_and_stderr() {
        let lines = vec![
            "first".to_owned(),
            String::new(),
            "  ".to_owned(),
            "loader: missing ggml.dll".to_owned(),
        ];
        let m = describe_worker_exit(
            "worker closed its protocol stream",
            Some("exit code: 0xc0000135"),
            &lines,
        );
        assert_eq!(
            m,
            "worker closed its protocol stream (exit code: 0xc0000135); stderr: first | loader: missing ggml.dll"
        );
        // Nothing known: the message is unchanged.
        assert_eq!(describe_worker_exit("gone", None, &[]), "gone");
        // Only the last 4 lines, at most `EXIT_STDERR_BYTES` of the most
        // recent text, cut on a character boundary.
        let many: Vec<String> = (0..10).map(|i| format!("line {i}")).collect();
        let m = describe_worker_exit("x", None, &many);
        assert_eq!(m, "x; stderr: line 6 | line 7 | line 8 | line 9");
        let long = vec!["\u{e9}".repeat(400)];
        let m = describe_worker_exit("x", Some("exit status: 101"), &long);
        let tail = m.split_once("; stderr: ...").unwrap().1;
        assert!(tail.len() <= EXIT_STDERR_BYTES, "{}", tail.len());
        assert!(tail.chars().all(|c| c == '\u{e9}'));
    }

    /// On macOS the child's stdin pipe carries `F_SETNOSIGPIPE`: XNU sends
    /// a broken-pipe `SIGPIPE` to the whole process, past any thread mask.
    #[cfg(target_os = "macos")]
    #[test]
    fn macos_pipe_never_raises_sigpipe() {
        use std::io::Write as _;
        let (reader, mut writer) = std::io::pipe().unwrap();
        set_nosigpipe(&writer).unwrap();
        // SAFETY: `F_GETNOSIGPIPE` on a descriptor owned by `writer` only
        // reads its flag.
        let flag = unsafe {
            libc::fcntl(
                std::os::fd::AsRawFd::as_raw_fd(&writer),
                libc::F_GETNOSIGPIPE,
            )
        };
        assert!(flag > 0, "F_GETNOSIGPIPE: {flag}");
        drop(reader);
        let e = writer.write_all(b"x").unwrap_err();
        assert_eq!(e.kind(), std::io::ErrorKind::BrokenPipe);
    }

    /// The per-child writer thread has `SIGPIPE` blocked, so a host that is
    /// not a Rust executable never dies when a killed child closes its pipe.
    #[cfg(unix)]
    #[test]
    fn writer_thread_blocks_sigpipe() {
        let (tx, rx) = mpsc::channel();
        let writer = spawn_writer_with(Box::new(std::io::sink()), move |protected| {
            let _ = tx.send((protected, sigpipe_blocked_on_this_thread()));
        })
        .unwrap();
        let (protected, blocked) = rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(protected);
        assert!(blocked, "SIGPIPE must be blocked on the writer thread");
        drop(writer);
        // A write into a pipe whose reader is gone fails with EPIPE (and
        // never raises the signal on the host).
        let (reader, pipe_writer) = std::io::pipe().unwrap();
        drop(reader);
        let (tx, rx) = mpsc::channel();
        let w = spawn_writer_with(Box::new(pipe_writer), move |_| {
            let _ = tx.send(());
        })
        .unwrap();
        rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let _ = w.send(vec![0u8; 16]);
        drop(w);
    }

    /// A late stream end from a failed launch attempt must never retire
    /// the healthy child of a later attempt (they once shared an identity).
    #[cfg(not(windows))]
    #[test]
    fn stale_child_gone_never_retires_the_live_child() {
        let shared = Arc::new(Shared::new());
        // Attempt 1 fails (its reader would still report a stream end);
        // attempt 2 succeeds.
        let failed_seq = shared.launch_seq.fetch_add(1, Ordering::SeqCst) + 1;
        let live_seq = shared.launch_seq.fetch_add(1, Ordering::SeqCst) + 1;
        assert_ne!(failed_seq, live_seq);
        assert_eq!(shared.incarnation.load(Ordering::SeqCst), 0);
        let live = Command::new("sleep")
            .arg("30")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn sleep");
        let opts = SubprocessOptions::default();
        let config = test_config();
        let (sup_tx, _sup_rx) = mpsc::channel();
        let mut sup = Supervisor {
            opts: &opts,
            config: &config,
            shared: &shared,
            sup_tx: &sup_tx,
            child: Some(WorkerChild::new(live)),
            child_seq: live_seq,
            respawn_at: None,
            recent_respawns: VecDeque::new(),
            cancelling: HashMap::new(),
        };
        assert!(sup.child_gone(failed_seq));
        assert!(sup.child.is_some(), "a stale stream end retired the child");
        assert!(sup.respawn_at.is_none());
        assert!(
            sup.child
                .as_mut()
                .and_then(WorkerChild::exit_status)
                .is_none()
        );
        // The live child's own stream end does retire it (killed, respawn
        // scheduled), even though the process was still running.
        assert!(sup.child_gone(live_seq));
        assert!(sup.child.is_none());
        assert!(sup.respawn_at.is_some());
    }

    fn test_config() -> EngineConfig {
        serde_json::from_value(serde_json::json!({
            "model_path": "mock://",
            "expected_sha256": "0",
            "n_ctx": 16,
            "n_batch": 16,
            "n_threads": 1,
            "n_gpu_layers": 0,
            "system_prompt": "",
            "tools": [],
            "max_prefix_snapshots": 1
        }))
        .unwrap()
    }

    #[test]
    fn init_paths_are_canonical_and_absolute() {
        let dir = std::env::temp_dir().join(format!("llamacage-canon-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        std::fs::write(dir.join("m.gguf"), b"x").unwrap();
        let mut config = test_config();
        // A non-canonical spelling of an existing file.
        config.model_path = dir.join("sub").join("..").join("m.gguf");
        let policy = SandboxPolicy {
            extra_read_paths: vec![dir.join("sub").join(".")],
            ..SandboxPolicy::default()
        };
        let (c, p) = prepare_launch(&config, &policy, Path::new("/nonexistent/worker")).unwrap();
        // `canonical_or_same` is `canonicalize` without the Windows `\\?\`
        // prefix, which native loaders and the sandbox grants need.
        let canon = canonical_or_same(&dir.join("m.gguf"));
        assert_eq!(c.model_path, canon);
        assert!(c.model_path.is_absolute());
        assert_eq!(
            p.extra_read_paths,
            vec![canonical_or_same(&dir.join("sub"))]
        );
        if cfg!(windows) {
            for path in std::iter::once(&c.model_path).chain(&p.extra_read_paths) {
                assert!(!path.to_string_lossy().starts_with(r"\\?\"), "{path:?}");
            }
        } else {
            // Elsewhere it is exactly `canonicalize`.
            assert_eq!(canon, std::fs::canonicalize(dir.join("m.gguf")).unwrap());
        }
        // Test paths that do not exist pass through unchanged.
        let (c, _) =
            prepare_launch(&test_config(), &policy, Path::new("/nonexistent/worker")).unwrap();
        assert_eq!(c.model_path, PathBuf::from("mock://"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn acl_grants_cover_program_model_and_dispatch_libraries() {
        let dir = std::env::temp_dir().join(format!("llamacage-acl-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for f in [
            "worker.exe",
            "llama.dll",
            "ggml-base.dll",
            "ggml.dll",
            "other.dll",
            "m.gguf",
        ] {
            std::fs::write(dir.join(f), b"x").unwrap();
        }
        let mut config = test_config();
        config.model_path = dir.join("m.gguf");
        let grants = acl_grants(&dir.join("worker.exe"), &config, &SandboxPolicy::default());
        assert_eq!(
            grants[0],
            (dir.join("worker.exe"), true),
            "program: read and execute"
        );
        assert!(
            grants.contains(&(dir.join("m.gguf"), false)),
            "model: read only"
        );
        let dlls: Vec<&PathBuf> = grants
            .iter()
            .filter(|(p, x)| {
                *x && p.extension().is_some_and(|e| e == "dll") && p.parent() == Some(dir.as_path())
            })
            .map(|(p, _)| p)
            .collect();
        if cfg!(feature = "cpu-dispatch") {
            assert_eq!(
                dlls,
                vec![
                    &dir.join("ggml-base.dll"),
                    &dir.join("ggml.dll"),
                    &dir.join("llama.dll")
                ]
            );
        } else {
            assert!(dlls.is_empty());
        }
        assert!(!grants.iter().any(|(p, _)| p.ends_with("other.dll")));
        std::fs::remove_dir_all(&dir).ok();
    }

    /// No sandbox ever grants the worker executable's directory (or an
    /// ancestor) recursively: such a `backend_dir` is refused before launch,
    /// and the ACL grants name only the dedicated `ggml-backends` directory
    /// plus explicit DLL files next to the program.
    #[test]
    fn program_directory_is_never_granted_as_a_directory() {
        let dir = std::env::temp_dir().join(format!("llamacage-exedir-{}", std::process::id()));
        let backends = dir.join(crate::backend_llama::BACKENDS_SUBDIR);
        std::fs::create_dir_all(&backends).unwrap();
        for f in ["worker.exe", "llama.dll", "ggml.dll", "ggml-base.dll"] {
            std::fs::write(dir.join(f), b"x").unwrap();
        }
        std::fs::write(backends.join("ggml-cpu-haswell.dll"), b"x").unwrap();
        let program = canonical_or_same(&dir.join("worker.exe"));
        let exe_dir = program.parent().unwrap().to_path_buf();
        let policy = SandboxPolicy::default();
        for bad in [
            exe_dir.clone(),
            exe_dir.join("."),
            exe_dir.parent().unwrap().to_path_buf(),
        ] {
            let mut c = test_config();
            c.backend_dir = Some(bad.clone());
            if cfg!(feature = "cpu-dispatch") {
                let e = prepare_launch(&c, &policy, &program).unwrap_err();
                assert_eq!(e.code(), "invalid_config", "{bad:?}: {e:?}");
            } else {
                // Without `cpu-dispatch` no backend directory is ever loaded
                // or granted, so the setting is inert.
                prepare_launch(&c, &policy, &program).unwrap();
            }
            // Defense in depth: the grant list drops it as well.
            assert!(
                !acl_grants(&program, &c, &policy)
                    .iter()
                    .any(|(p, _)| p.is_dir()),
                "{bad:?}"
            );
        }
        // The dedicated subdirectory is accepted.
        let mut c = test_config();
        c.backend_dir = Some(backends.clone());
        let (c, p) = prepare_launch(&c, &policy, &program).unwrap();
        let grants = acl_grants(&program, &c, &p);
        let dirs: Vec<&PathBuf> = grants
            .iter()
            .filter(|(p, _)| p.is_dir())
            .map(|(p, _)| p)
            .collect();
        if cfg!(feature = "cpu-dispatch") {
            assert_eq!(dirs, vec![&canonical_or_same(&backends)]);
            // Every variant DLL is granted through its own handle as well.
            assert!(grants.contains(&(
                canonical_or_same(&backends).join("ggml-cpu-haswell.dll"),
                true
            )));
            let files: Vec<String> = grants
                .iter()
                .filter(|(p, _)| p.is_file() && p.parent() == Some(exe_dir.as_path()))
                .filter_map(|(p, _)| p.file_name()?.to_str().map(str::to_owned))
                .collect();
            assert_eq!(
                files,
                vec!["worker.exe", "ggml-base.dll", "ggml.dll", "llama.dll"]
            );
        } else {
            assert!(dirs.is_empty());
        }
        assert!(!grants.iter().any(|(p, _)| p == &exe_dir));
        // The release default is the dedicated subdirectory, never the
        // executable directory.
        let (d, _) = prepare_launch(&test_config(), &policy, &program).unwrap();
        if cfg!(feature = "cpu-dispatch") && option_env!("LLAMACAGE_GGML_BACKENDS_DIR").is_none() {
            // Verbatim-free on Windows: native loaders get `C:\...`.
            assert_eq!(d.backend_dir, Some(exe_dir.join("ggml-backends")));
        }
        assert_ne!(
            d.backend_dir.as_deref().map(canonical_or_same),
            Some(exe_dir.clone())
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn cpu_only_workers_disable_vulkan_drivers() {
        let mut config = test_config();
        let has = |c: &EngineConfig| {
            worker_env(c)
                .iter()
                .any(|(k, v)| k == "VK_LOADER_DRIVERS_DISABLE" && v == "*")
        };
        assert!(has(&config));
        config.n_gpu_layers = crate::gpu::GPU_ALL_LAYERS;
        assert!(!has(&config));
    }
}

#[cfg(all(test, target_os = "linux"))]
mod linux_tests {
    use super::seccomp::{self, CLONE_THREAD, RET_ALLOW, RET_ERRNO, RET_KILL_PROCESS};

    const PID: u32 = 4242;

    /// Minimal classic BPF interpreter for the opcodes the filter uses.
    fn run(p: &[libc::sock_filter], arch: u32, nr: libc::c_long, arg0: u32) -> u32 {
        let nr = u32::try_from(nr).unwrap();
        let mut a = 0u32;
        let mut pc = 0usize;
        for _ in 0..p.len() {
            let i = p[pc];
            match i.code {
                0x20 => {
                    a = match i.k {
                        seccomp::OFF_NR => nr,
                        seccomp::OFF_ARCH => arch,
                        seccomp::OFF_ARG0_LO => arg0,
                        k => panic!("load of offset {k}"),
                    };
                    pc += 1;
                }
                0x15 | 0x35 | 0x45 => {
                    let taken = match i.code {
                        0x15 => a == i.k,
                        0x35 => a >= i.k,
                        _ => a & i.k != 0,
                    };
                    pc += 1 + usize::from(if taken { i.jt } else { i.jf });
                }
                0x06 => return i.k,
                c => panic!("opcode {c:#x}"),
            }
        }
        panic!("program did not return");
    }

    fn eperm() -> u32 {
        RET_ERRNO | 1
    }

    #[test]
    fn seccomp_program_shape() {
        for gpu in [false, true] {
            let p = seccomp::program(PID, gpu);
            let n = p.len();
            // Every jump offset is a `u8`: the whole program stays well
            // below 255 instructions, so no jump can ever overflow.
            assert!(n < 128, "{n} instructions");
            // Four trailing returns: allow, EPERM, ENOSYS, kill.
            assert_eq!(p[n - 4].k, RET_ALLOW);
            assert_eq!(p[n - 3].k, eperm());
            assert_eq!(p[n - 2].k, RET_ERRNO | u32::try_from(libc::ENOSYS).unwrap());
            assert_eq!(p[n - 1].k, RET_KILL_PROCESS);
            for (i, ins) in p.iter().enumerate() {
                let is_jump = ins.code & 0x07 == 0x05;
                let is_ret = ins.code & 0x07 == 0x06;
                assert_eq!(is_ret, i >= n - 4, "instruction {i}");
                if is_jump {
                    assert!(i + 1 + usize::from(ins.jt) < n);
                    assert!(i + 1 + usize::from(ins.jf) < n);
                }
            }
            // The arch check is first and kills on mismatch.
            assert_eq!(p[1].k, seccomp::AUDIT_ARCH);
            assert_eq!(1 + 1 + usize::from(p[1].jf), n - 1);
        }
    }

    #[test]
    fn seccomp_program_semantics() {
        let arch = seccomp::AUDIT_ARCH;
        let p = seccomp::program(PID, false);
        let r = |nr, arg0| run(&p, arch, nr, arg0);
        // Ordinary syscalls run.
        for nr in [
            libc::SYS_read,
            libc::SYS_write,
            libc::SYS_mmap,
            libc::SYS_futex,
            libc::SYS_openat,
            libc::SYS_ioctl,
        ] {
            assert_eq!(r(nr, 0), RET_ALLOW, "{nr}");
        }
        // Denied outright.
        for nr in [
            libc::SYS_socket,
            libc::SYS_socketpair,
            libc::SYS_io_uring_setup,
            libc::SYS_fchmod,
            libc::SYS_fchmodat,
            seccomp::SYS_FCHMODAT2,
            libc::SYS_fchown,
            libc::SYS_fchownat,
            libc::SYS_setxattr,
            libc::SYS_lsetxattr,
            libc::SYS_fsetxattr,
            libc::SYS_removexattr,
            libc::SYS_lremovexattr,
            libc::SYS_fremovexattr,
            libc::SYS_utimensat,
            libc::SYS_execve,
            libc::SYS_execveat,
            libc::SYS_memfd_create,
            libc::SYS_shmget,
            libc::SYS_shmat,
            libc::SYS_msgget,
            libc::SYS_semget,
            libc::SYS_mq_open,
            libc::SYS_keyctl,
            libc::SYS_add_key,
            libc::SYS_request_key,
            libc::SYS_unshare,
            libc::SYS_bpf,
            libc::SYS_perf_event_open,
            libc::SYS_userfaultfd,
            libc::SYS_tkill,
            libc::SYS_rt_sigqueueinfo,
            libc::SYS_rt_tgsigqueueinfo,
            libc::SYS_pidfd_send_signal,
            // Cross-process descriptor and memory access by pidfd.
            libc::SYS_pidfd_open,
            libc::SYS_pidfd_getfd,
            libc::SYS_process_madvise,
            // Use of pre-existing same-UID SysV and POSIX IPC objects.
            libc::SYS_msgsnd,
            libc::SYS_msgrcv,
            libc::SYS_msgctl,
            libc::SYS_semop,
            libc::SYS_semtimedop,
            libc::SYS_semctl,
            libc::SYS_shmctl,
            libc::SYS_mq_unlink,
            seccomp::SYS_MEMFD_SECRET,
        ] {
            assert_eq!(r(nr, 0), eperm(), "{nr}");
        }
        // `memfd_secret` is 447 on both supported architectures.
        assert_eq!(seccomp::SYS_MEMFD_SECRET, 447);
        #[cfg(target_arch = "x86_64")]
        for nr in [
            libc::SYS_chmod,
            libc::SYS_chown,
            libc::SYS_lchown,
            libc::SYS_utime,
            libc::SYS_utimes,
            libc::SYS_futimesat,
            libc::SYS_fork,
            libc::SYS_vfork,
        ] {
            assert_eq!(r(nr, 0), eperm(), "{nr}");
        }
        #[cfg(target_arch = "x86_64")]
        assert_eq!(r(libc::SYS_socket | 0x4000_0000, 0), eperm(), "x32 ABI");
        // Threads only: clone needs CLONE_THREAD; clone3 falls back.
        assert_eq!(r(libc::SYS_clone, CLONE_THREAD | 0x0050_0f00), RET_ALLOW);
        assert_eq!(r(libc::SYS_clone, 17), eperm(), "fork via clone(SIGCHLD)");
        assert_eq!(
            r(libc::SYS_clone3, 0),
            RET_ERRNO | u32::try_from(libc::ENOSYS).unwrap()
        );
        // Signals: only to the worker itself.
        assert_eq!(r(libc::SYS_kill, PID), RET_ALLOW);
        assert_eq!(r(libc::SYS_tgkill, PID), RET_ALLOW);
        for other in [1, PID + 1, 0, u32::MAX] {
            assert_eq!(r(libc::SYS_kill, other), eperm(), "kill({other})");
            assert_eq!(r(libc::SYS_tgkill, other), eperm(), "tgkill({other})");
        }
        // The death signal stays armed; other prctl operations run.
        let pdeathsig = u32::try_from(libc::PR_SET_PDEATHSIG).unwrap();
        assert_eq!(r(libc::SYS_prctl, pdeathsig), eperm());
        assert_eq!(
            r(libc::SYS_prctl, u32::try_from(libc::PR_SET_NAME).unwrap()),
            RET_ALLOW
        );
        // A foreign architecture is killed.
        assert_eq!(run(&p, 0x4000_0003, libc::SYS_read, 0), RET_KILL_PROCESS);
        // GPU access only adds memfd_create.
        let g = seccomp::program(PID, true);
        assert_eq!(run(&g, arch, libc::SYS_memfd_create, 0), RET_ALLOW);
        assert_eq!(run(&g, arch, seccomp::SYS_MEMFD_SECRET, 0), eperm());
        assert_eq!(run(&g, arch, libc::SYS_pidfd_getfd, 0), eperm());
        assert_eq!(run(&g, arch, libc::SYS_socket, 0), eperm());
        assert_eq!(run(&g, arch, libc::SYS_clone, 17), eperm());
    }

    #[test]
    fn landlock_gpu_rules_never_request_directory_rights_on_files() {
        use landlock::{
            ABI, Access, AccessFs, CompatLevel, Compatible, PathBeneath, PathFd, Ruleset,
            RulesetAttr, RulesetCreatedAttr,
        };
        let kernel = super::landlock_kernel_abi();
        if kernel < 4 {
            eprintln!("landlock ABI {kernel} on this kernel: rule check skipped");
            return;
        }
        let abi = ABI::from(kernel.min(6));
        // Files and character devices: read, write, device ioctl; no ReadDir.
        let file = super::landlock_access(false, true, abi);
        assert!(!file.contains(AccessFs::ReadDir));
        assert!(file.contains(AccessFs::ReadFile | AccessFs::WriteFile));
        let dir = super::landlock_access(true, true, abi);
        assert!(dir.contains(AccessFs::ReadDir));
        // A rule that would downgrade the ruleset is a hard error here; no
        // `restrict_self`, so this test process is not sandboxed.
        let rule = |path: &str, access| {
            Ruleset::default()
                .handle_access(AccessFs::from_all(abi))
                .unwrap()
                .create()
                .unwrap()
                .add_rule(
                    PathBeneath::new(PathFd::new(path).unwrap(), access)
                        .set_compatibility(CompatLevel::HardRequirement),
                )
                .map(|_| ())
        };
        rule("/dev/null", file).expect("char device rule must be fully compatible");
        rule("/dev", dir).expect("directory rule must be fully compatible");
        // The pre-fix access set on a device node is rejected.
        assert!(rule("/dev/null", file | AccessFs::ReadDir).is_err());
    }
}
