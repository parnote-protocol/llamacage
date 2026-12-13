// SPDX-License-Identifier: MIT OR Apache-2.0

//! In-process `libllama` backend.
//!
//! - One dedicated OS thread creates and owns the `llama_model` and
//!   `llama_context` and serves requests from a bounded command channel.
//! - The model file is opened once, SHA-256 verified through that open
//!   descriptor, and (on Linux) loaded through `/proc/self/fd/<N>` while the
//!   descriptor stays open, so the hashed inode is the loaded inode.
//! - Cancellation is cooperative through `llama_set_abort_callback`, which
//!   `ggml` polls between graph nodes, so long prefills stop promptly.
//! - Prompts are tokenized per [`Segment`]: scaffold with
//!   `parse_special = true`, untrusted text with `parse_special = false`
//!   (plus splitting of user-defined markup tokens), then checked for a
//!   single leading `<bos>` and for zero special tokens in untrusted spans.
//! - Tool calls are constrained in-process by `llguidance` over a `TokEnv`
//!   built from raw token bytes with control tokens marked (`0xFF` prefix).
//!   Logits are read from the last batch index only, the mask length is
//!   checked against `n_vocab`, and grammar fast-forward tokens are decoded
//!   and counted against `max_tokens`.
//! - The byte-stable system plus tool prefix is snapshotted with
//!   `llama_state_seq_get_data` and restored instead of shifting KV entries.

use std::collections::HashSet;
use std::ffi::{CStr, CString, c_char, c_void};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, Mutex, Once};
use std::thread::JoinHandle;
use std::time::Instant;

use llama_cpp_sys_2 as sys;
use llguidance::{Matcher, ParserFactory};
use toktrie::{TokEnv, TokRxInfo, TokTrie, TokenId, TokenizerEnv};

use crate::ParamKind;
use crate::download::sha256_open_file;
use crate::gpu::{GpuDevice, GpuDeviceType};
use crate::grammar::{
    self, CHANNEL_CLOSE, CHANNEL_OPEN, Constraint, GateAction, Phase, PieceAssembler, STRING_DELIM,
    TOOL_CALL_CLOSE, TOOL_CALL_OPEN, TOOL_RESPONSE_OPEN, TURN_OPEN, TokenClass, ToolCallGate,
};
use crate::session::{
    KvTracker, PrefillPlan, PrefixKey, PrefixSnapshot, SnapshotCache, Utf8Stream, resolve_thinking,
    turn_group_starts,
};
use crate::template::{
    ChatTemplate, GEMMA4_STRUCTURAL_TOKENS, RenderInput, Segment, TemplateOrigin,
    VENDORED_TEMPLATE, is_markup_token_text,
};
use crate::{
    CancelHandle, ChatMessage, EngineConfig, EngineError, EventSink, FinishReason, FlashAttention,
    GenerateRequest, GenerationStream, InferenceBackend, SamplingParams, SnapshotAction,
    StreamEvent, TemplateSource, ToolChoice, ToolSpec, Usage, stream_channel,
};

// ---------------------------------------------------------------------------
// Global backend init and logging
// ---------------------------------------------------------------------------

static INIT: Once = Once::new();
static NATIVE_LOGS: AtomicBool = AtomicBool::new(false);
/// Directory the `ggml` CPU variants were loaded from (`cpu-dispatch`). Kept
/// separate from [`INIT`] so a call without a directory (vocabulary-only
/// load, device listing) never fixes the directory for a later engine start.
static LOADED_BACKENDS: Mutex<Option<PathBuf>> = Mutex::new(None);

unsafe extern "C" fn log_callback(
    _level: sys::ggml_log_level,
    text: *const c_char,
    _user: *mut c_void,
) {
    if !NATIVE_LOGS.load(Ordering::Relaxed) || text.is_null() {
        return;
    }
    // SAFETY: `ggml` passes a NUL-terminated string that is valid for the
    // duration of this call; it was checked for null above.
    let s = unsafe { CStr::from_ptr(text) };
    // Never panic across the FFI boundary: write errors are ignored.
    let _ = std::io::Write::write_all(&mut std::io::stderr(), s.to_bytes());
}

/// Name of the dedicated subdirectory, next to the executable, that holds
/// only the `ggml` CPU variants (`libggml-cpu-*` / `ggml-cpu-*.dll`) in the
/// shipped `cpu-dispatch` layout.
pub const BACKENDS_SUBDIR: &str = "ggml-backends";

/// Default directory of the dynamically loaded `ggml` CPU variants
/// (`cpu-dispatch` builds only).
///
/// - Development builds (debug profile at build time) use the
///   `llama-cpp-sys-2` build directory compiled in by `build.rs`.
/// - Release builds never embed a build path: the variants are expected in
///   the dedicated [`BACKENDS_SUBDIR`] directory next to the executable, so
///   the default is `<canonical parent of exe>/ggml-backends` (the running
///   executable when `None`). `libllama`, `libggml`, and `libggml-base` stay
///   next to the executable. The sandboxed worker is therefore never granted
///   the host application directory itself.
#[must_use]
pub fn default_backend_dir(exe: Option<&Path>) -> Option<PathBuf> {
    if !cfg!(feature = "cpu-dispatch") {
        return None;
    }
    if let Some(dir) = option_env!("LLAMACAGE_GGML_BACKENDS_DIR") {
        return Some(PathBuf::from(dir));
    }
    let exe = match exe {
        Some(e) => e.to_path_buf(),
        None => std::env::current_exe().ok()?,
    };
    strip_verbatim(std::fs::canonicalize(exe).ok()?)
        .parent()
        .map(|dir| dir.join(BACKENDS_SUBDIR))
}

/// Remove the `\\?\` prefix that `canonicalize` adds to plain drive paths
/// on Windows, so native C and C++ loaders (for example
/// `ggml_backend_load_all_from_path`) receive `C:\...`. UNC and other
/// verbatim paths are kept. Identity on other platforms.
#[cfg(windows)]
pub(crate) fn strip_verbatim(p: PathBuf) -> PathBuf {
    match p.to_str().and_then(|s| s.strip_prefix(r"\\?\")) {
        Some(rest) if rest.as_bytes().get(1) == Some(&b':') => PathBuf::from(rest),
        _ => p,
    }
}

/// Identity: only Windows has verbatim path prefixes.
#[cfg(not(windows))]
pub(crate) fn strip_verbatim(p: PathBuf) -> PathBuf {
    p
}

/// Directory of the dynamically loaded `ggml` backends (`cpu-dispatch`
/// builds only): `EngineConfig::backend_dir`, else [`default_backend_dir`]
/// of the running executable.
#[must_use]
pub fn resolved_backend_dir(configured: Option<&Path>) -> Option<PathBuf> {
    if !cfg!(feature = "cpu-dispatch") {
        return None;
    }
    configured
        .map(Path::to_path_buf)
        .or_else(|| default_backend_dir(None))
}

/// Check a backend directory before any library is loaded from it: it must
/// be absolute, an existing directory, and (on Unix) not world-writable.
/// Returns the canonical path (without the `\\?\` prefix of Windows drive
/// paths).
///
/// # Errors
/// [`EngineError::InvalidConfig`] describing the problem.
pub fn validate_backend_dir(dir: &Path) -> Result<PathBuf, EngineError> {
    let bad = |m: String| EngineError::InvalidConfig { message: m };
    if !dir.is_absolute() {
        return Err(bad(format!(
            "backend_dir must be absolute: {}",
            dir.display()
        )));
    }
    let canon = std::fs::canonicalize(dir)
        .map(strip_verbatim)
        .map_err(|e| bad(format!("backend_dir {}: {e}", dir.display())))?;
    let meta = std::fs::metadata(&canon)
        .map_err(|e| bad(format!("backend_dir {}: {e}", canon.display())))?;
    if !meta.is_dir() {
        return Err(bad(format!(
            "backend_dir is not a directory: {}",
            canon.display()
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if meta.permissions().mode() & 0o002 != 0 {
            return Err(bad(format!(
                "backend_dir is world-writable: {}",
                canon.display()
            )));
        }
    }
    Ok(canon)
}

/// What a backend-directory request means given what is already loaded.
#[derive(Debug, Clone, PartialEq, Eq)]
enum BackendLoad {
    /// Nothing requested.
    Skip,
    /// Load from this directory now.
    Load(PathBuf),
    /// Already loaded from the same directory.
    AlreadyLoaded,
    /// Already loaded from a different directory.
    Conflict(PathBuf),
}

fn plan_backend_load(loaded: Option<&Path>, requested: Option<&Path>) -> BackendLoad {
    match (loaded, requested) {
        (_, None) => BackendLoad::Skip,
        (None, Some(r)) => BackendLoad::Load(r.to_path_buf()),
        (Some(l), Some(r)) if l == r => BackendLoad::AlreadyLoaded,
        (Some(l), Some(_)) => BackendLoad::Conflict(l.to_path_buf()),
    }
}

fn init_backend(native_logs: bool) -> Result<(), EngineError> {
    // Refuse before any ggml code runs on a CPU the build cannot execute.
    crate::hw::check_cpu_baseline()?;
    NATIVE_LOGS.store(native_logs, Ordering::Relaxed);
    INIT.call_once(|| {
        // SAFETY: one-time global initialization guarded by `Once`. The log
        // callback is a plain `extern "C"` function with no captured state
        // and a null user pointer.
        unsafe {
            sys::llama_log_set(Some(log_callback), std::ptr::null_mut());
            sys::llama_backend_init();
        }
    });
    Ok(())
}

/// Load the `ggml` CPU variants from `dir` once per process (`cpu-dispatch`).
/// A request for a different directory after a load is an explicit error.
fn ensure_backends(dir: Option<&Path>) -> Result<(), EngineError> {
    if !cfg!(feature = "cpu-dispatch") {
        return Ok(());
    }
    let mut loaded = LOADED_BACKENDS
        .lock()
        .map_err(|_| EngineError::Unsupported {
            message: "backend registry lock poisoned".to_owned(),
        })?;
    match plan_backend_load(loaded.as_deref(), dir) {
        BackendLoad::Skip | BackendLoad::AlreadyLoaded => Ok(()),
        BackendLoad::Conflict(prev) => Err(EngineError::InvalidConfig {
            message: format!(
                "ggml backends already loaded from {}; cannot load from {:?} in the same process",
                prev.display(),
                dir
            ),
        }),
        BackendLoad::Load(d) => {
            let c_dir = d
                .to_str()
                .and_then(|s| CString::new(s).ok())
                .ok_or_else(|| EngineError::InvalidConfig {
                    message: format!("backend_dir is not a UTF-8 path: {}", d.display()),
                })?;
            // SAFETY: `c_dir` is a valid NUL-terminated path for the call,
            // made after `llama_backend_init` (see `init_backend`). ggml
            // scores every `libggml-cpu-*` variant in the directory against
            // the running CPU and registers the best one.
            unsafe { sys::ggml_backend_load_all_from_path(c_dir.as_ptr()) };
            *loaded = Some(d);
            Ok(())
        }
    }
}

/// Resolve, validate, and load the CPU variants for an engine start, and
/// require a registered CPU device (`cpu-dispatch` builds).
fn init_engine_backends(configured: Option<&Path>) -> Result<(), EngineError> {
    if !cfg!(feature = "cpu-dispatch") {
        return Ok(());
    }
    let dir = resolved_backend_dir(configured).ok_or_else(|| EngineError::Unsupported {
        message: "no ggml backend directory: set EngineConfig::backend_dir".to_owned(),
    })?;
    let dir = validate_backend_dir(&dir)?;
    ensure_backends(Some(&dir))?;
    if !cpu_device_registered() {
        return Err(EngineError::Unsupported {
            message: format!(
                "no ggml CPU backend variant could be loaded from {}",
                dir.display()
            ),
        });
    }
    Ok(())
}

fn cpu_device_registered() -> bool {
    // SAFETY: registry queries after `llama_backend_init`; indices are in range.
    unsafe {
        (0..sys::ggml_backend_dev_count()).any(|i| {
            let dev = sys::ggml_backend_dev_get(i);
            !dev.is_null() && sys::ggml_backend_dev_type(dev) == sys::GGML_BACKEND_DEVICE_TYPE_CPU
        })
    }
}

fn c_string(p: *const c_char) -> String {
    if p.is_null() {
        return String::new();
    }
    // SAFETY: non-null NUL-terminated string owned by the ggml registry,
    // copied immediately.
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

/// Devices registered by the compiled `ggml` backends (CPU excluded).
///
/// With a `vulkan` or `metal` build this initializes the GPU driver, which
/// can crash or hang: call it only inside an isolated worker (see
/// [`crate::worker::SubprocessGpuProber`]).
///
/// # Errors
/// [`EngineError::Unsupported`] when the CPU cannot run this build.
pub fn list_gpu_devices(backend_dir: Option<&Path>) -> Result<Vec<GpuDevice>, EngineError> {
    init_backend(false)?;
    if let Some(dir) = backend_dir {
        let dir = validate_backend_dir(dir)?;
        ensure_backends(Some(&dir))?;
    }
    let mut out = Vec::new();
    // SAFETY: registry queries after `llama_backend_init`; every pointer is
    // owned by the registry and checked for null before use.
    unsafe {
        for i in 0..sys::ggml_backend_dev_count() {
            let dev = sys::ggml_backend_dev_get(i);
            if dev.is_null() {
                continue;
            }
            let device_type = match sys::ggml_backend_dev_type(dev) {
                sys::GGML_BACKEND_DEVICE_TYPE_CPU => continue,
                sys::GGML_BACKEND_DEVICE_TYPE_GPU => GpuDeviceType::Gpu,
                sys::GGML_BACKEND_DEVICE_TYPE_IGPU => GpuDeviceType::IntegratedGpu,
                _ => GpuDeviceType::Other,
            };
            let reg = sys::ggml_backend_dev_backend_reg(dev);
            let backend = if reg.is_null() {
                String::new()
            } else {
                c_string(sys::ggml_backend_reg_name(reg))
            };
            let (mut free, mut total) = (0usize, 0usize);
            sys::ggml_backend_dev_memory(dev, &raw mut free, &raw mut total);
            out.push(GpuDevice {
                backend,
                name: c_string(sys::ggml_backend_dev_name(dev)),
                description: c_string(sys::ggml_backend_dev_description(dev)),
                device_type,
                memory_total_bytes: u64::try_from(total).unwrap_or(0),
            });
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// RAII handles
// ---------------------------------------------------------------------------

struct ModelHandle {
    ptr: NonNull<sys::llama_model>,
}

// SAFETY: after loading, a `llama_model` is only read: vocabulary queries and
// context creation. `llama.cpp` supports concurrent read-only use of a model
// (the server shares one model across many contexts and threads), and the
// pointer is freed exactly once in `Drop` when the last `Arc` goes away.
unsafe impl Send for ModelHandle {}
// SAFETY: see `Send` above; no interior mutation is reachable through `&self`.
unsafe impl Sync for ModelHandle {}

impl Drop for ModelHandle {
    fn drop(&mut self) {
        // SAFETY: `ptr` came from `llama_model_load_from_file`, is non-null,
        // and every context holding it keeps an `Arc` to this handle, so no
        // context outlives the model.
        unsafe { sys::llama_model_free(self.ptr.as_ptr()) }
    }
}

/// NULL-terminated `ggml_backend_dev_t` list for `llama_model_params`:
/// empty (CPU only) without offload, else exactly the named device.
fn device_list(
    n_gpu_layers: u32,
    gpu_device: Option<&str>,
) -> Result<Vec<sys::ggml_backend_dev_t>, EngineError> {
    let mut list = Vec::with_capacity(2);
    if n_gpu_layers > 0
        && let Some(name) = gpu_device
    {
        let c_name = CString::new(name).map_err(|_| EngineError::ModelLoad {
            message: "gpu device name contains NUL".to_owned(),
        })?;
        // SAFETY: `c_name` is valid for the call; the returned device is
        // owned by the registry for the life of the process.
        let dev = unsafe { sys::ggml_backend_dev_by_name(c_name.as_ptr()) };
        if dev.is_null() {
            return Err(EngineError::ModelLoad {
                message: format!("gpu device {name} not found"),
            });
        }
        list.push(dev);
    }
    list.push(std::ptr::null_mut());
    Ok(list)
}

fn load_model(
    load_path: &str,
    n_gpu_layers: u32,
    gpu_device: Option<&str>,
    vocab_only: bool,
) -> Result<ModelHandle, EngineError> {
    let c_path = CString::new(load_path).map_err(|_| EngineError::ModelLoad {
        message: "model path contains NUL".to_owned(),
    })?;
    // With `n_gpu_layers == 0` the model is pinned to the CPU (empty device
    // list), so a compiled-in GPU backend is never used for weights or op
    // offload. `gpu_device` pins offload to one device.
    let mut devices = device_list(n_gpu_layers, gpu_device)?;
    // SAFETY: returns a plain struct of defaults; no pointers are retained.
    let mut params = unsafe { sys::llama_model_default_params() };
    params.n_gpu_layers = i32::try_from(n_gpu_layers).unwrap_or(i32::MAX);
    params.vocab_only = vocab_only;
    params.devices = devices.as_mut_ptr();
    // SAFETY: `c_path` is a valid NUL-terminated string and `devices` a
    // NULL-terminated device list; both outlive the call, which copies the
    // list into the model. Other pointers keep their default (null) values.
    let ptr = unsafe { sys::llama_model_load_from_file(c_path.as_ptr(), params) };
    drop(devices);
    NonNull::new(ptr)
        .map(|ptr| ModelHandle { ptr })
        .ok_or_else(|| EngineError::ModelLoad {
            message: format!("llama_model_load_from_file returned null for {load_path}"),
        })
}

/// UTF-8 form of a model path (`llama.cpp` takes a C string; a lossy
/// conversion could load a different file).
fn utf8_path(path: &Path) -> Result<&str, EngineError> {
    path.to_str().ok_or_else(|| EngineError::ModelLoad {
        message: format!("model path is not valid UTF-8: {}", path.display()),
    })
}

#[cfg(windows)]
fn open_model(path: &Path) -> std::io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;
    // FILE_SHARE_READ only: while this handle is open (hash and load), no
    // other process can open the file for writing or delete or rename it.
    const FILE_SHARE_READ: u32 = 0x0000_0001;
    std::fs::OpenOptions::new()
        .read(true)
        .share_mode(FILE_SHARE_READ)
        .open(path)
}

#[cfg(not(windows))]
fn open_model(path: &Path) -> std::io::Result<File> {
    File::open(path)
}

/// Rewind a hashed model file to byte 0. On macOS, opening `/dev/fd/<N>`
/// duplicates the descriptor (`dupfdopen`), so `llama.cpp` shares this
/// open file description and its offset: left at the end of the file after
/// hashing, the load would read zero bytes.
fn rewind_model<F: std::io::Seek>(file: &mut F) -> Result<(), EngineError> {
    match file.seek(std::io::SeekFrom::Start(0)) {
        Ok(0) => Ok(()),
        Ok(pos) => Err(EngineError::ModelLoad {
            message: format!("rewinding the verified model descriptor left offset {pos}"),
        }),
        Err(e) => Err(EngineError::ModelLoad {
            message: format!("cannot rewind the verified model descriptor: {e}"),
        }),
    }
}

/// Open the model, hash it through the open descriptor, rewind it, and
/// return the file (to keep open during load) plus the path to load from:
///
/// - Linux: `/proc/self/fd/<N>` (the hashed inode is the loaded inode);
/// - macOS: `/dev/fd/<N>` (opening it duplicates the verified descriptor,
///   sharing its offset, hence the rewind to byte 0);
/// - Windows: the path itself, while the verified handle denies writers and
///   deletion until the load completes.
fn open_verified(path: &Path, expected: &str) -> Result<(File, String, f64), EngineError> {
    let t0 = Instant::now();
    let display_path = utf8_path(path)?;
    let mut file = open_model(path).map_err(|e| EngineError::ModelLoad {
        message: format!("{display_path}: {e}"),
    })?;
    let (digest, _) = sha256_open_file(&mut file).map_err(|e| EngineError::io(&e))?;
    rewind_model(&mut file)?;
    let hash_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let expected = expected.to_ascii_lowercase();
    if digest != expected {
        return Err(EngineError::ChecksumMismatch {
            expected,
            actual: digest,
        });
    }
    #[cfg(target_os = "linux")]
    let load_path = {
        use std::os::fd::AsRawFd;
        let p = format!("/proc/self/fd/{}", file.as_raw_fd());
        // `stat` follows the magic link to the model (allowed by Landlock).
        if std::fs::metadata(&p).is_err() {
            return Err(EngineError::ModelLoad {
                message: "/proc is unavailable: the model cannot be loaded through its verified descriptor".to_owned(),
            });
        }
        p
    };
    #[cfg(target_os = "macos")]
    let load_path = {
        use std::os::fd::AsRawFd;
        format!("/dev/fd/{}", file.as_raw_fd())
    };
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    let load_path = display_path.to_owned();
    Ok((file, load_path, hash_ms))
}

/// Shared, thread-safe view of a model vocabulary. Every per-token query is
/// bounds checked against the vocabulary size, so no safe caller can make
/// `llama.cpp` read out of bounds.
#[derive(Clone)]
struct Vocab {
    model: Arc<ModelHandle>,
    n_tokens: usize,
}

impl Vocab {
    fn new(model: Arc<ModelHandle>) -> Self {
        // SAFETY: the model pointer is valid while `model` is alive; the
        // vocab pointer is owned by the model.
        let n =
            unsafe { sys::llama_vocab_n_tokens(sys::llama_model_get_vocab(model.ptr.as_ptr())) };
        Self {
            model,
            n_tokens: usize::try_from(n).unwrap_or(0),
        }
    }

    /// Whether `tok` is a valid token id of this vocabulary.
    fn in_range(&self, tok: i32) -> bool {
        usize::try_from(tok).ok().is_some_and(|i| i < self.n_tokens)
    }

    fn ptr(&self) -> *const sys::llama_vocab {
        // SAFETY: the model pointer is valid while `self.model` is alive; the
        // returned vocab pointer is owned by the model.
        unsafe { sys::llama_model_get_vocab(self.model.ptr.as_ptr()) }
    }

    fn n_tokens(&self) -> usize {
        self.n_tokens
    }

    fn tokenize(&self, text: &[u8], parse_special: bool) -> Result<Vec<i32>, EngineError> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let text_len = i32::try_from(text.len()).map_err(|_| EngineError::Tokenize {
            message: "text too long".to_owned(),
        })?;
        let mut cap = text.len() + 8;
        loop {
            let mut out = vec![0i32; cap];
            let cap_i32 = i32::try_from(cap).map_err(|_| EngineError::Tokenize {
                message: "token buffer too large".to_owned(),
            })?;
            // SAFETY: `text` points to `text_len` readable bytes; `out` has
            // room for `cap_i32` tokens. `add_special = false` so the vocab
            // never inserts its own <bos>; the template supplies it.
            let n = unsafe {
                sys::llama_tokenize(
                    self.ptr(),
                    text.as_ptr().cast::<c_char>(),
                    text_len,
                    out.as_mut_ptr(),
                    cap_i32,
                    false,
                    parse_special,
                )
            };
            if n == i32::MIN {
                return Err(EngineError::Tokenize {
                    message: "tokenization overflow".to_owned(),
                });
            }
            if n < 0 {
                cap = usize::try_from(n.unsigned_abs()).unwrap_or(usize::MAX);
                continue;
            }
            out.truncate(usize::try_from(n).unwrap_or(0));
            return Ok(out);
        }
    }

    fn piece(&self, tok: i32, special: bool) -> Vec<u8> {
        if !self.in_range(tok) {
            return Vec::new();
        }
        let mut cap = 32usize;
        loop {
            let mut buf = vec![0u8; cap];
            // SAFETY: `buf` has `cap` writable bytes; llama.cpp writes at most
            // `length` bytes and returns the needed size negated if short.
            let n = unsafe {
                sys::llama_token_to_piece(
                    self.ptr(),
                    tok,
                    buf.as_mut_ptr().cast::<c_char>(),
                    i32::try_from(cap).unwrap_or(i32::MAX),
                    0,
                    special,
                )
            };
            if n < 0 {
                cap = usize::try_from(n.unsigned_abs()).unwrap_or(0);
                continue;
            }
            buf.truncate(usize::try_from(n).unwrap_or(0));
            return buf;
        }
    }

    fn text(&self, tok: i32) -> Vec<u8> {
        if !self.in_range(tok) {
            return Vec::new();
        }
        // SAFETY: valid vocab and in-range token (checked above); the
        // returned C string is owned by the vocab and copied immediately.
        let p = unsafe { sys::llama_vocab_get_text(self.ptr(), tok) };
        if p.is_null() {
            return Vec::new();
        }
        // SAFETY: non-null NUL-terminated string owned by the vocab.
        unsafe { CStr::from_ptr(p) }.to_bytes().to_vec()
    }

    /// Token attribute bits. The bindgen type of a C enum is `u32` on most
    /// targets but `i32` under MSVC, so this stays in the `sys` type and
    /// every comparison uses the `sys` constants of that same type.
    fn attr(&self, tok: i32) -> sys::llama_token_attr {
        if !self.in_range(tok) {
            return sys::LLAMA_TOKEN_ATTR_UNDEFINED;
        }
        // SAFETY: valid vocab and in-range token (checked above).
        unsafe { sys::llama_vocab_get_attr(self.ptr(), tok) }
    }

    fn is_eog(&self, tok: i32) -> bool {
        if !self.in_range(tok) {
            return false;
        }
        // SAFETY: valid vocab and in-range token (checked above).
        unsafe { sys::llama_vocab_is_eog(self.ptr(), tok) }
    }

    fn bos(&self) -> i32 {
        // SAFETY: valid vocab.
        unsafe { sys::llama_vocab_bos(self.ptr()) }
    }

    fn eos(&self) -> i32 {
        // SAFETY: valid vocab.
        unsafe { sys::llama_vocab_eos(self.ptr()) }
    }

    fn eot(&self) -> i32 {
        // SAFETY: valid vocab.
        unsafe { sys::llama_vocab_eot(self.ptr()) }
    }

    fn chat_template(&self) -> Option<String> {
        // SAFETY: valid model; a null name selects the default template. The
        // returned string is owned by the model and copied immediately.
        let p =
            unsafe { sys::llama_model_chat_template(self.model.ptr.as_ptr(), std::ptr::null()) };
        if p.is_null() {
            return None;
        }
        // SAFETY: non-null NUL-terminated string owned by the model.
        let s = unsafe { CStr::from_ptr(p) };
        s.to_str().ok().map(str::to_owned)
    }

    fn n_ctx_train(&self) -> u32 {
        // SAFETY: valid model pointer.
        let n = unsafe { sys::llama_model_n_ctx_train(self.model.ptr.as_ptr()) };
        u32::try_from(n).unwrap_or(0)
    }
}

/// Maximum bytes of one untrusted segment.
pub const MAX_UNTRUSTED_BYTES: usize = 1 << 20;

/// Token tables derived once per model.
struct TokenTables {
    /// Raw output bytes per token (special tokens: their text).
    bytes: Vec<Vec<u8>>,
    /// Control, user-defined markup, or markup-shaped tokens (marked `0xFF`
    /// in the trie).
    special: Vec<bool>,
    /// Texts of every special `<...>` token. Untrusted text is cut inside any
    /// occurrence before tokenization, because llama.cpp matches
    /// `USER_DEFINED` tokens even with `parse_special = false`.
    split_markup: HashSet<Vec<u8>>,
    /// Longest entry of `split_markup`.
    split_max_len: usize,
    /// Count of `USER_DEFINED` markup tokens (diagnostics).
    user_defined_markup: usize,
}

/// The bit pattern of a `llama_token_attr` as `u32` whether bindgen typed
/// the C enum as `u32` (most targets) or as `i32` (MSVC).
fn attr_bits(attr: sys::llama_token_attr) -> u32 {
    u32::from_ne_bytes(attr.to_ne_bytes())
}

fn looks_like_markup(text: &[u8]) -> bool {
    text.len() > 2 && text.first() == Some(&b'<') && text.last() == Some(&b'>')
}

fn build_tables(vocab: &Vocab) -> TokenTables {
    let n = vocab.n_tokens();
    let mut bytes = Vec::with_capacity(n);
    let mut special = vec![false; n];
    let mut split_markup = HashSet::new();
    let mut user_defined_markup = 0;
    for (i, slot) in special.iter_mut().enumerate() {
        let tok = i32::try_from(i).unwrap_or(i32::MAX);
        let attr = vocab.attr(tok);
        let text = vocab.text(tok);
        let control = attr & sys::LLAMA_TOKEN_ATTR_CONTROL != 0;
        let udef_markup =
            attr & sys::LLAMA_TOKEN_ATTR_USER_DEFINED != 0 && looks_like_markup(&text);
        // `<|...>` / `<...|>` are structural in Gemma whatever the GGUF says.
        let markup_shaped = is_markup_token_text(&text);
        if control || udef_markup || markup_shaped {
            *slot = true;
            user_defined_markup += usize::from(udef_markup);
            if looks_like_markup(&text) {
                split_markup.insert(text.clone());
            }
            bytes.push(text);
        } else if attr & sys::LLAMA_TOKEN_ATTR_UNUSED != 0 {
            bytes.push(Vec::new());
        } else {
            bytes.push(vocab.piece(tok, false));
        }
    }
    let split_max_len = split_markup.iter().map(Vec::len).max().unwrap_or(0);
    TokenTables {
        bytes,
        special,
        split_markup,
        split_max_len,
        user_defined_markup,
    }
}

/// Fail unless every Gemma 4 structural token exists and is special.
fn check_required_specials(tables: &TokenTables) -> Result<(), EngineError> {
    let missing: Vec<&str> = GEMMA4_STRUCTURAL_TOKENS
        .iter()
        .copied()
        .filter(|name| special_id(tables, name).is_none())
        .collect();
    if missing.is_empty() {
        Ok(())
    } else {
        Err(EngineError::ModelLoad {
            message: format!("vocabulary lacks required special tokens: {missing:?}"),
        })
    }
}

/// `TokEnv` over the model vocabulary. The trie is built from raw token bytes
/// (never round-tripped through UTF-8 strings) with control tokens prefixed
/// by `0xFF`; tokenization calls the model's own tokenizer.
struct LlamaTokEnv {
    trie: TokTrie,
    vocab: Vocab,
}

impl TokenizerEnv for LlamaTokEnv {
    fn tok_trie(&self) -> &TokTrie {
        &self.trie
    }

    fn tokenize_bytes(&self, s: &[u8]) -> Vec<TokenId> {
        match self.vocab.tokenize(s, false) {
            Ok(t) => t
                .into_iter()
                .map(|x| TokenId::try_from(x).unwrap_or(0))
                .collect(),
            Err(_) => self.trie.greedy_tokenize(s),
        }
    }

    fn tokenize_is_canonical(&self) -> bool {
        true
    }
}

/// End-of-sequence id for the token environment: `<eot>` if the vocabulary
/// has one, else `<eos>`. `LLAMA_TOKEN_NULL` (`-1`) or any out-of-range id
/// is refused.
fn eos_for_env(vocab: &Vocab) -> Result<i32, EngineError> {
    [vocab.eot(), vocab.eos()]
        .into_iter()
        .find(|&t| vocab.in_range(t))
        .ok_or_else(|| EngineError::ModelLoad {
            message: "vocabulary has neither a valid <eot> nor <eos> token".to_owned(),
        })
}

/// Require the vocabulary's `<bos>` id to be the special `<bos>` token.
fn check_bos(vocab: &Vocab, tables: &TokenTables) -> Result<i32, EngineError> {
    let bos = vocab.bos();
    if special_id(tables, "<bos>") == Some(bos) && vocab.in_range(bos) {
        Ok(bos)
    } else {
        Err(EngineError::ModelLoad {
            message: format!(
                "vocabulary bos id {bos} is not the special <bos> token ({:?})",
                special_id(tables, "<bos>")
            ),
        })
    }
}

fn build_tok_env(vocab: &Vocab, tables: &TokenTables) -> Result<TokEnv, EngineError> {
    let n = tables.bytes.len();
    let words: Vec<Vec<u8>> = tables
        .bytes
        .iter()
        .zip(&tables.special)
        .map(|(b, &sp)| {
            if sp {
                let mut w = Vec::with_capacity(b.len() + 1);
                w.push(TokTrie::SPECIAL_TOKEN_MARKER);
                w.extend_from_slice(b);
                w
            } else {
                b.clone()
            }
        })
        .collect();
    let eos = TokenId::try_from(eos_for_env(vocab)?).map_err(|_| EngineError::ModelLoad {
        message: "invalid end-of-sequence id".to_owned(),
    })?;
    let mut info = TokRxInfo::new(u32::try_from(n).unwrap_or(u32::MAX), eos);
    info.tok_bos = Some(vocab.bos())
        .filter(|&t| vocab.in_range(t))
        .and_then(|t| TokenId::try_from(t).ok());
    info.tok_end_of_turn = Some(vocab.eot())
        .filter(|&t| vocab.in_range(t))
        .and_then(|t| TokenId::try_from(t).ok());
    let trie = TokTrie::from(&info, &words);
    Ok(Arc::new(LlamaTokEnv {
        trie,
        vocab: vocab.clone(),
    }))
}

/// Byte offsets right after the leading `<` of every special markup token
/// occurrence, found in one left-to-right pass.
fn markup_cut_points(tables: &TokenTables, text: &[u8]) -> Vec<usize> {
    let mut cuts = Vec::new();
    if tables.split_max_len == 0 {
        return cuts;
    }
    for (i, &b) in text.iter().enumerate() {
        if b != b'<' {
            continue;
        }
        let end = (i + tables.split_max_len).min(text.len());
        let hit = (i + 2..end)
            .filter(|&j| text[j] == b'>')
            .any(|j| tables.split_markup.contains(&text[i..=j]));
        if hit {
            cuts.push(i + 1);
        }
    }
    cuts
}

fn tokenize_untrusted(
    vocab: &Vocab,
    tables: &TokenTables,
    text: &str,
) -> Result<Vec<i32>, EngineError> {
    if text.len() > MAX_UNTRUSTED_BYTES {
        return Err(EngineError::InvalidRequest {
            message: format!(
                "untrusted segment of {} bytes exceeds {MAX_UNTRUSTED_BYTES}",
                text.len()
            ),
        });
    }
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut start = 0;
    // Cut right after the `<` of each markup token (an ASCII boundary) so the
    // complete token text never reaches a single tokenize call.
    for cut in markup_cut_points(tables, bytes) {
        out.extend(vocab.tokenize(&bytes[start..cut], false)?);
        start = cut;
    }
    out.extend(vocab.tokenize(&bytes[start..], false)?);
    if let Some(bad) = out.iter().find(|t| {
        tables
            .special
            .get(usize::try_from(**t).unwrap_or(usize::MAX))
            == Some(&true)
    }) {
        return Err(EngineError::Tokenize {
            message: format!("untrusted text produced special token {bad}"),
        });
    }
    Ok(out)
}

fn tokenize_segments(
    vocab: &Vocab,
    tables: &TokenTables,
    segments: &[Segment],
) -> Result<Vec<i32>, EngineError> {
    let mut out = Vec::new();
    for s in segments {
        match s {
            Segment::TrustedScaffold(t) => out.extend(vocab.tokenize(t.as_bytes(), true)?),
            Segment::UntrustedText(t) => out.extend(tokenize_untrusted(vocab, tables, t)?),
        }
    }
    Ok(out)
}

/// Require exactly one `<bos>`, at index 0.
fn check_single_bos(tokens: &[i32], bos: i32) -> Result<(), EngineError> {
    let count = tokens.iter().filter(|&&t| t == bos).count();
    if count != 1 || tokens.first() != Some(&bos) {
        return Err(EngineError::Template {
            message: format!(
                "prompt must start with exactly one <bos> (found {count}, first {:?})",
                tokens.first()
            ),
        });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Vocab-only access (tests, parity checks, offline tooling)
// ---------------------------------------------------------------------------

/// Vocabulary-only view of a GGUF (no weights loaded).
pub struct VocabOnly {
    vocab: Vocab,
    tables: TokenTables,
}

impl std::fmt::Debug for VocabOnly {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VocabOnly")
            .field("n_vocab", &self.tables.bytes.len())
            .finish()
    }
}

impl VocabOnly {
    /// Load only the vocabulary of a GGUF.
    ///
    /// # Security
    /// This parses the GGUF metadata (header, key-value pairs, and the
    /// tokenizer) with `llama.cpp` **in the calling process**: there is no
    /// worker sandbox and no SHA-256 check of the file. Only use it on
    /// trusted files (for example after verifying the checksum yourself);
    /// load untrusted models through the sandboxed worker instead.
    ///
    /// # Errors
    /// Load failures.
    pub fn load(path: &Path) -> Result<Self, EngineError> {
        // A vocabulary-only load needs no compute backend: the `ggml` CPU
        // variants are not loaded here, so a later engine start may still
        // choose its own `backend_dir`.
        init_backend(false)?;
        let model = load_model(utf8_path(path)?, 0, None, true)?;
        let vocab = Vocab::new(Arc::new(model));
        let tables = build_tables(&vocab);
        check_required_specials(&tables)?;
        check_bos(&vocab, &tables)?;
        eos_for_env(&vocab)?;
        Ok(Self { vocab, tables })
    }

    /// Tokenize without adding `<bos>`.
    ///
    /// # Errors
    /// Tokenizer failures.
    pub fn tokenize(&self, text: &str, parse_special: bool) -> Result<Vec<i32>, EngineError> {
        self.vocab.tokenize(text.as_bytes(), parse_special)
    }

    /// Tokenize typed segments exactly as the engine does.
    ///
    /// # Errors
    /// Tokenizer failures or special tokens in untrusted text.
    pub fn tokenize_segments(&self, segments: &[Segment]) -> Result<Vec<i32>, EngineError> {
        tokenize_segments(&self.vocab, &self.tables, segments)
    }

    /// Check the single leading `<bos>` invariant.
    ///
    /// # Errors
    /// [`EngineError::Template`] when violated.
    pub fn check_single_bos(&self, tokens: &[i32]) -> Result<(), EngineError> {
        check_single_bos(tokens, self.vocab.bos())
    }

    /// `<bos>` id.
    #[must_use]
    pub fn bos(&self) -> i32 {
        self.vocab.bos()
    }

    /// Vocabulary size.
    #[must_use]
    pub fn n_vocab(&self) -> usize {
        self.tables.bytes.len()
    }

    /// Whether a token is marked special (control or markup).
    #[must_use]
    pub fn is_special(&self, tok: i32) -> bool {
        usize::try_from(tok)
            .ok()
            .and_then(|i| self.tables.special.get(i))
            .copied()
            .unwrap_or(false)
    }

    /// Raw `llama_token_attr` bits.
    #[must_use]
    pub fn token_attr(&self, tok: i32) -> u32 {
        attr_bits(self.vocab.attr(tok))
    }

    /// Raw token text from the vocabulary.
    #[must_use]
    pub fn token_text(&self, tok: i32) -> String {
        String::from_utf8_lossy(&self.vocab.text(tok)).into_owned()
    }

    /// Id of a special token by its exact text.
    #[must_use]
    pub fn special_id(&self, name: &str) -> Option<i32> {
        special_id(&self.tables, name)
    }

    /// `tokenizer.chat_template` from the GGUF.
    #[must_use]
    pub fn chat_template(&self) -> Option<String> {
        self.vocab.chat_template()
    }

    /// Number of user-defined markup tokens that need splitting in untrusted text.
    #[must_use]
    pub fn user_defined_markup_count(&self) -> usize {
        self.tables.user_defined_markup
    }

    /// Number of special markup token texts split in untrusted text.
    #[must_use]
    pub fn split_markup_count(&self) -> usize {
        self.tables.split_markup.len()
    }

    /// `TokEnv` over this vocabulary (for grammar checks on real token ids).
    ///
    /// # Panics
    /// Never: the end-of-sequence id was validated by [`VocabOnly::load`].
    #[must_use]
    pub fn tok_env(&self) -> TokEnv {
        build_tok_env(&self.vocab, &self.tables).expect("eos validated at load")
    }

    /// Byte offsets where untrusted text is cut before tokenization (one per
    /// special markup token occurrence). Trusted strings must have none.
    #[must_use]
    pub fn markup_cut_points(&self, text: &str) -> Vec<usize> {
        markup_cut_points(&self.tables, text.as_bytes())
    }
}

fn special_id(tables: &TokenTables, name: &str) -> Option<i32> {
    tables
        .bytes
        .iter()
        .zip(&tables.special)
        .position(|(b, &sp)| sp && b.as_slice() == name.as_bytes())
        .and_then(|i| i32::try_from(i).ok())
}

// ---------------------------------------------------------------------------
// Context, batch, abort
// ---------------------------------------------------------------------------

struct ContextHandle {
    ptr: NonNull<sys::llama_context>,
    _model: Arc<ModelHandle>,
}

impl Drop for ContextHandle {
    fn drop(&mut self) {
        // SAFETY: `ptr` came from `llama_init_from_model`, is freed once, and
        // the model it references is kept alive by `_model`.
        unsafe { sys::llama_free(self.ptr.as_ptr()) }
    }
}

struct Batch {
    raw: sys::llama_batch,
    cap: usize,
}

impl Batch {
    fn new(cap: usize) -> Result<Self, EngineError> {
        let cap_i32 = i32::try_from(cap).ok().filter(|&c| c > 0).ok_or_else(|| {
            EngineError::InvalidConfig {
                message: format!("batch capacity {cap} out of range"),
            }
        })?;
        // SAFETY: allocates token, pos, n_seq_id, seq_id[cap][1] and logits
        // arrays for `cap` entries; freed in `Drop` (also on the error path
        // below, through `Self`).
        let raw = unsafe { sys::llama_batch_init(cap_i32, 0, 1) };
        let batch = Self { raw, cap };
        let arrays_ok = !raw.token.is_null()
            && !raw.pos.is_null()
            && !raw.n_seq_id.is_null()
            && !raw.seq_id.is_null()
            && !raw.logits.is_null();
        // SAFETY: `seq_id` is non-null (checked first) and holds `cap`
        // pointers allocated by `llama_batch_init`.
        let seq_ok = arrays_ok && (0..cap).all(|i| unsafe { !(*raw.seq_id.add(i)).is_null() });
        if !seq_ok {
            return Err(EngineError::ContextInit {
                message: "llama_batch_init returned a null array".to_owned(),
            });
        }
        Ok(batch)
    }

    fn clear(&mut self) {
        self.raw.n_tokens = 0;
    }

    fn len(&self) -> usize {
        usize::try_from(self.raw.n_tokens).unwrap_or(0)
    }

    fn push(&mut self, tok: i32, pos: i32, logits: bool) {
        let i = self.len();
        assert!(i < self.cap, "batch overflow");
        // SAFETY: `i < cap`, and every array was allocated by
        // `llama_batch_init` with `cap` entries (`seq_id[i]` with room for
        // one sequence id).
        unsafe {
            *self.raw.token.add(i) = tok;
            *self.raw.pos.add(i) = pos;
            *self.raw.n_seq_id.add(i) = 1;
            *(*self.raw.seq_id.add(i)) = 0;
            *self.raw.logits.add(i) = i8::from(logits);
        }
        self.raw.n_tokens += 1;
    }
}

impl Drop for Batch {
    fn drop(&mut self) {
        // SAFETY: `raw` came from `llama_batch_init` and is freed exactly once.
        unsafe { sys::llama_batch_free(self.raw) }
    }
}

/// Points at the cancellation flag of the running request (null when idle).
struct AbortSlot {
    current: AtomicPtr<AtomicBool>,
    /// Set when the backend is being dropped: every decode aborts.
    shutting_down: Arc<AtomicBool>,
}

unsafe extern "C" fn abort_callback(data: *mut c_void) -> bool {
    if data.is_null() {
        return false;
    }
    // SAFETY: `data` is `Arc::as_ptr` of the engine's `AbortSlot`, which the
    // engine keeps alive for as long as the context exists.
    let slot = unsafe { &*data.cast::<AbortSlot>() };
    if slot.shutting_down.load(Ordering::Relaxed) {
        return true;
    }
    let flag = slot.current.load(Ordering::Acquire);
    if flag.is_null() {
        return false;
    }
    // SAFETY: a non-null pointer is only published by `ActiveRequest` while
    // it holds an `Arc` to the flag, and is cleared before that `Arc` drops.
    // `ggml` only calls this callback inside `llama_decode`, which runs while
    // the request is active.
    unsafe { (*flag).load(Ordering::Relaxed) }
}

/// RAII registration of a request's cancel flag.
struct ActiveRequest<'a> {
    slot: &'a AbortSlot,
    shared: &'a Mutex<Option<Arc<AtomicBool>>>,
    flag: Arc<AtomicBool>,
}

impl<'a> ActiveRequest<'a> {
    fn new(
        slot: &'a AbortSlot,
        shared: &'a Mutex<Option<Arc<AtomicBool>>>,
        flag: Arc<AtomicBool>,
    ) -> Self {
        if slot.shutting_down.load(Ordering::Relaxed) {
            flag.store(true, Ordering::Relaxed);
        }
        slot.current
            .store(Arc::as_ptr(&flag).cast_mut(), Ordering::Release);
        if let Ok(mut g) = shared.lock() {
            *g = Some(flag.clone());
        }
        Self { slot, shared, flag }
    }

    fn cancelled(&self) -> bool {
        self.flag.load(Ordering::Relaxed)
    }
}

impl Drop for ActiveRequest<'_> {
    fn drop(&mut self) {
        self.slot
            .current
            .store(std::ptr::null_mut(), Ordering::Release);
        if let Ok(mut g) = self.shared.lock() {
            *g = None;
        }
    }
}

// ---------------------------------------------------------------------------
// Sampling (safe code)
// ---------------------------------------------------------------------------

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        #[allow(clippy::cast_precision_loss)]
        let v = (z >> 11) as f64 / (1u64 << 53) as f64;
        v
    }
}

fn sample(logits: &[f32], p: &SamplingParams, rng: &mut SplitMix64) -> Option<i32> {
    if p.temperature <= 0.0 {
        let mut best: Option<(usize, f32)> = None;
        for (i, &l) in logits.iter().enumerate() {
            if l.is_finite() && best.is_none_or(|(_, b)| l > b) {
                best = Some((i, l));
            }
        }
        return best.and_then(|(i, _)| i32::try_from(i).ok());
    }
    let mut cand: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .filter(|(_, l)| l.is_finite())
        .map(|(i, &l)| (i, l))
        .collect();
    if cand.is_empty() {
        return None;
    }
    cand.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    if p.top_k > 0 {
        cand.truncate(usize::try_from(p.top_k).unwrap_or(usize::MAX));
    }
    let max = cand[0].1;
    let mut probs: Vec<f64> = cand
        .iter()
        .map(|(_, l)| f64::from((l - max) / p.temperature).exp())
        .collect();
    let sum: f64 = probs.iter().sum();
    for x in &mut probs {
        *x /= sum;
    }
    let top_p = f64::from(p.top_p.clamp(f32::MIN_POSITIVE, 1.0));
    let mut acc = 0.0;
    let mut keep = probs.len();
    for (i, x) in probs.iter().enumerate() {
        acc += x;
        if acc >= top_p {
            keep = i + 1;
            break;
        }
    }
    let total: f64 = probs[..keep].iter().sum();
    let mut r = rng.next_f64() * total;
    for (i, x) in probs[..keep].iter().enumerate() {
        r -= x;
        if r <= 0.0 {
            return i32::try_from(cand[i].0).ok();
        }
    }
    i32::try_from(cand[keep - 1].0).ok()
}

// ---------------------------------------------------------------------------
// Engine (lives on the engine thread)
// ---------------------------------------------------------------------------

/// Static facts about the loaded model.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ModelInfo {
    /// Vocabulary size.
    pub n_vocab: usize,
    /// Context size in use.
    pub n_ctx: u32,
    /// Training context of the model.
    pub n_ctx_train: u32,
    /// Template origin.
    pub template_origin: TemplateOrigin,
    /// Template SHA-256.
    pub template_sha256: String,
    /// Whether the GGUF template equals the vendored template.
    pub gguf_template_matches_vendored: Option<bool>,
    /// Time to hash the model file.
    pub sha256_ms: f64,
    /// Time from start to ready (hash, load, context, tables).
    pub load_ms: f64,
    /// Time to build the `TokEnv` trie.
    pub tok_env_ms: f64,
    /// User-defined markup tokens split in untrusted text.
    pub user_defined_markup_tokens: usize,
    /// Tokens in the default (thinking off) system plus tool prefix.
    pub prefix_tokens: usize,
    /// Bytes of the default prefix snapshot (`llama_state_seq_get_data`).
    pub prefix_snapshot_bytes: usize,
    /// Time to prefill and snapshot the default prefix at startup.
    pub prefix_snapshot_ms: f64,
}

struct SpecialIds {
    bos: i32,
    tool_call_open: i32,
    channel_open: i32,
    channel_close: i32,
    extra_stops: Vec<i32>,
}

struct Engine {
    // Field order matters: the context drops before anything it references.
    ctx: ContextHandle,
    batch: Batch,
    vocab: Vocab,
    tables: TokenTables,
    /// Every special token id with its gate class (Free-phase allowlist).
    special_classes: Vec<(i32, TokenClass)>,
    /// Every end-of-generation id (`is_eog` plus the extra stops).
    eog_ids: Vec<i32>,
    tok_env_eos: TokenId,
    factory: ParserFactory,
    grammar_src: Option<String>,
    template: ChatTemplate,
    ids: SpecialIds,
    system_prompt: String,
    tools: Vec<ToolSpec>,
    kv: KvTracker,
    snapshots: SnapshotCache,
    n_ctx: u32,
    n_batch: usize,
    abort: Arc<AbortSlot>,
    shared_current: Arc<Mutex<Option<Arc<AtomicBool>>>>,
    last_logits: i32,
}

enum Command {
    Generate {
        request: GenerateRequest,
        flag: Arc<AtomicBool>,
        sink: EventSink,
    },
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

fn invalid_config(message: String) -> EngineError {
    EngineError::InvalidConfig { message }
}

/// Reject configurations `llama.cpp` would misbehave on, before any model
/// file is opened.
fn validate_config(config: &EngineConfig) -> Result<(), EngineError> {
    if config.n_ctx == 0 {
        return Err(invalid_config("n_ctx must be > 0".to_owned()));
    }
    if config.n_batch == 0 {
        return Err(invalid_config("n_batch must be > 0".to_owned()));
    }
    if config.n_batch > config.n_ctx {
        return Err(invalid_config(format!(
            "n_batch {} exceeds n_ctx {}",
            config.n_batch, config.n_ctx
        )));
    }
    if i32::try_from(config.n_batch).is_err() || i32::try_from(config.n_ctx).is_err() {
        return Err(invalid_config(
            "n_ctx and n_batch must fit in i32".to_owned(),
        ));
    }
    if config.n_ubatch > config.n_batch {
        return Err(invalid_config(format!(
            "n_ubatch {} exceeds n_batch {}",
            config.n_ubatch, config.n_batch
        )));
    }
    if i32::try_from(config.n_threads).is_err() || i32::try_from(config.n_threads_batch).is_err() {
        return Err(invalid_config("thread counts must fit in i32".to_owned()));
    }
    Ok(())
}

/// Every trusted string rendered as scaffold (tokenized with
/// `parse_special = true`).
fn trusted_strings(system_prompt: &str, tools: &[ToolSpec]) -> Vec<(String, String)> {
    let mut out = vec![("system prompt".to_owned(), system_prompt.to_owned())];
    for t in tools {
        out.push((
            format!("tool {} description", t.name),
            t.description.clone(),
        ));
        for p in &t.params {
            out.push((
                format!("parameter {}.{} description", t.name, p.name),
                p.description.clone(),
            ));
            if let ParamKind::Enum { values } = &p.kind {
                for v in values {
                    out.push((format!("enum value of {}.{}", t.name, p.name), v.clone()));
                }
            }
        }
    }
    out
}

/// Reject trusted strings that contain the text of any special markup token
/// of the loaded vocabulary (for example `<pad>` or `<unused0>`), which
/// `parse_special = true` would turn into a control token.
fn check_trusted_markup(
    tables: &TokenTables,
    system_prompt: &str,
    tools: &[ToolSpec],
) -> Result<(), EngineError> {
    for (label, text) in trusted_strings(system_prompt, tools) {
        if let Some(&cut) = markup_cut_points(tables, text.as_bytes()).first() {
            return Err(invalid_config(format!(
                "{label} contains special token text at byte {}",
                cut - 1
            )));
        }
    }
    Ok(())
}

impl Engine {
    #[allow(clippy::too_many_lines)]
    fn load(
        mut config: EngineConfig,
        shared_current: Arc<Mutex<Option<Arc<AtomicBool>>>>,
        shutting_down: Arc<AtomicBool>,
        on_model_verified: Box<dyn FnOnce() + Send>,
    ) -> Result<(Self, ModelInfo), EngineError> {
        let t_start = Instant::now();
        validate_config(&config)?;
        init_backend(config.native_logs)?;
        init_engine_backends(config.backend_dir.as_deref())?;
        grammar::validate_tools(&config.tools)?;
        config.tools.sort_by(|a, b| a.name.cmp(&b.name));

        let (file, load_path, sha256_ms) =
            open_verified(&config.model_path, &config.expected_sha256)?;
        // The model is hashed and verified; from here on, native loading and
        // GPU offload run (a crash or hang now is attributable to them).
        on_model_verified();
        let model = load_model(
            &load_path,
            config.n_gpu_layers,
            config.gpu_device.as_deref(),
            false,
        )?;
        drop(file);
        let model = Arc::new(model);
        let vocab = Vocab::new(model.clone());
        let n_ctx_train = vocab.n_ctx_train();
        if n_ctx_train > 0 && config.n_ctx > n_ctx_train {
            return Err(invalid_config(format!(
                "n_ctx {} exceeds the model's training context {n_ctx_train}",
                config.n_ctx
            )));
        }

        // SAFETY: returns a plain struct of defaults.
        let mut cparams = unsafe { sys::llama_context_default_params() };
        cparams.n_ctx = config.n_ctx;
        cparams.n_batch = config.n_batch;
        cparams.n_ubatch = if config.n_ubatch == 0 {
            config.n_batch
        } else {
            config.n_ubatch.min(config.n_batch)
        };
        cparams.n_seq_max = 1;
        let threads = i32::try_from(config.n_threads.max(1)).unwrap_or(1);
        let batch_threads = if config.n_threads_batch == 0 {
            threads
        } else {
            i32::try_from(config.n_threads_batch).unwrap_or(threads)
        };
        cparams.n_threads = threads;
        cparams.n_threads_batch = batch_threads;
        cparams.flash_attn_type = match config.flash_attention {
            FlashAttention::Auto => sys::LLAMA_FLASH_ATTN_TYPE_AUTO,
            FlashAttention::Enabled => sys::LLAMA_FLASH_ATTN_TYPE_ENABLED,
            FlashAttention::Disabled => sys::LLAMA_FLASH_ATTN_TYPE_DISABLED,
        };
        // The engine never shifts or rewinds the KV cache, so sliding-window
        // layers only need the window plus one micro-batch (see `EngineConfig`).
        cparams.swa_full = config.swa_full;
        cparams.no_perf = true;
        // Declared before `ctx`, so it is dropped after it on every path
        // (locals drop in reverse order): an early `?` below can never free
        // the slot while the context's abort callback still points at it.
        let abort = Arc::new(AbortSlot {
            current: AtomicPtr::new(std::ptr::null_mut()),
            shutting_down,
        });
        // SAFETY: `model` is a valid loaded model kept alive by the context
        // handle's `Arc`; `cparams` is a by-value struct.
        let ctx_ptr = unsafe { sys::llama_init_from_model(model.ptr.as_ptr(), cparams) };
        let ctx = ContextHandle {
            ptr: NonNull::new(ctx_ptr).ok_or_else(|| EngineError::ContextInit {
                message: "llama_init_from_model returned null".to_owned(),
            })?,
            _model: model.clone(),
        };
        // SAFETY: valid context.
        let n_ctx = unsafe { sys::llama_n_ctx(ctx.ptr.as_ptr()) };

        // SAFETY: the callback only reads the `AbortSlot` behind `data`,
        // which outlives the context: on error paths `abort` is dropped
        // after `ctx` (declared first), and in `Engine` the context field
        // drops first.
        unsafe {
            sys::llama_set_abort_callback(
                ctx.ptr.as_ptr(),
                Some(abort_callback),
                Arc::as_ptr(&abort).cast_mut().cast::<c_void>(),
            );
        }

        let tables = build_tables(&vocab);
        check_required_specials(&tables)?;
        let bos = check_bos(&vocab, &tables)?;
        check_trusted_markup(&tables, &config.system_prompt, &config.tools)?;
        // `<tool_call|>` and `<|"|>` are grammar-only: they stay masked in
        // free text by the allowlist, but they must exist.
        let lookup = |name: &str| {
            special_id(&tables, name).ok_or_else(|| EngineError::ModelLoad {
                message: format!("vocabulary lacks special token {name}"),
            })
        };
        lookup(TOOL_CALL_CLOSE)?;
        lookup(STRING_DELIM)?;
        let ids = SpecialIds {
            bos,
            tool_call_open: lookup(TOOL_CALL_OPEN)?,
            channel_open: lookup(CHANNEL_OPEN)?,
            channel_close: lookup(CHANNEL_CLOSE)?,
            extra_stops: [TURN_OPEN, TOOL_RESPONSE_OPEN]
                .iter()
                .filter_map(|n| special_id(&tables, n))
                .collect(),
        };

        let t_env = Instant::now();
        let tok_env = build_tok_env(&vocab, &tables)?;
        let tok_env_ms = ms(t_env);
        let tok_env_eos = tok_env.tok_trie().eos_token();
        let factory = grammar::parser_factory(&tok_env)?;
        let grammar_src = if config.tools.is_empty() {
            None
        } else {
            let src = grammar::build_tool_grammar(&config.tools)?;
            // Compile once at startup so grammar errors surface immediately.
            grammar::new_matcher(&factory, &src)?;
            Some(src)
        };

        let bos_text = String::from_utf8_lossy(&vocab.text(ids.bos)).into_owned();
        let gguf_template = vocab.chat_template();
        let gguf_matches = gguf_template.as_deref().map(|t| t == VENDORED_TEMPLATE);
        let template = match (config.template, gguf_template) {
            (TemplateSource::GgufOrVendored, Some(src)) => {
                ChatTemplate::new(src, TemplateOrigin::Gguf, &bos_text)?
            }
            _ => ChatTemplate::new(
                VENDORED_TEMPLATE.to_owned(),
                TemplateOrigin::Vendored,
                &bos_text,
            )?,
        };

        let info = ModelInfo {
            n_vocab: tables.bytes.len(),
            n_ctx,
            n_ctx_train,
            template_origin: template.origin(),
            template_sha256: template.sha256().to_owned(),
            gguf_template_matches_vendored: gguf_matches,
            sha256_ms,
            load_ms: 0.0,
            tok_env_ms,
            user_defined_markup_tokens: tables.user_defined_markup,
            prefix_tokens: 0,
            prefix_snapshot_bytes: 0,
            prefix_snapshot_ms: 0.0,
        };
        // Trust the context, not the request: llama.cpp may clamp n_batch.
        // SAFETY: valid context.
        let n_batch_ctx = unsafe { sys::llama_n_batch(ctx.ptr.as_ptr()) };
        let n_batch = usize::try_from(n_batch_ctx.max(1)).unwrap_or(512);
        let batch = Batch::new(n_batch)?;
        let classify = |tok: i32| {
            if tok == ids.tool_call_open {
                TokenClass::ToolCallOpen
            } else if tok == ids.channel_open {
                TokenClass::ThoughtOpen
            } else if tok == ids.channel_close {
                TokenClass::ThoughtClose
            } else if vocab.is_eog(tok) || ids.extra_stops.contains(&tok) {
                TokenClass::Eog
            } else {
                TokenClass::Other
            }
        };
        let special_classes: Vec<(i32, TokenClass)> = tables
            .special
            .iter()
            .enumerate()
            .filter(|(_, sp)| **sp)
            .filter_map(|(i, _)| i32::try_from(i).ok())
            .map(|t| (t, classify(t)))
            .collect();
        let eog_ids: Vec<i32> = (0..tables.bytes.len())
            .filter_map(|i| i32::try_from(i).ok())
            .filter(|&t| classify(t) == TokenClass::Eog)
            .collect();
        let mut engine = Self {
            ctx,
            batch,
            vocab,
            tables,
            special_classes,
            eog_ids,
            tok_env_eos,
            factory,
            grammar_src,
            template,
            ids,
            system_prompt: config.system_prompt,
            tools: config.tools,
            kv: KvTracker::default(),
            snapshots: SnapshotCache::new(config.max_prefix_snapshots),
            n_ctx,
            n_batch,
            abort,
            shared_current,
            last_logits: 0,
        };
        // Prefill and snapshot the default (thinking off) prefix at startup.
        let t_snap = Instant::now();
        let prefix = engine.prefix_tokens(false)?;
        engine.create_snapshot(PrefixKey { thinking: false }, &prefix, None)?;
        let mut info = info;
        info.prefix_snapshot_ms = ms(t_snap);
        info.prefix_tokens = prefix.len();
        info.prefix_snapshot_bytes = engine.snapshots.bytes();
        info.load_ms = ms(t_start);
        Ok((engine, info))
    }

    fn ctx_ptr(&self) -> *mut sys::llama_context {
        self.ctx.ptr.as_ptr()
    }

    fn prefix_tokens(&self, thinking: bool) -> Result<Vec<i32>, EngineError> {
        let prefix = self
            .template
            .render_prefix(&self.system_prompt, &self.tools, thinking)?;
        let toks = self.vocab.tokenize(prefix.as_bytes(), true)?;
        check_single_bos(&toks, self.ids.bos)?;
        Ok(toks)
    }

    fn clear_memory(&mut self) {
        // SAFETY: valid context; the memory handle is owned by the context.
        unsafe {
            let mem = sys::llama_get_memory(self.ctx_ptr());
            sys::llama_memory_clear(mem, true);
        }
        self.kv.invalidate();
    }

    /// Decode `tokens` at positions continuing the KV tracker, in chunks of
    /// `n_batch`, requesting logits only for the very last token.
    fn decode(&mut self, tokens: &[i32], active: &ActiveRequest<'_>) -> Result<(), EngineError> {
        let mut done = 0usize;
        while done < tokens.len() {
            if active.cancelled() {
                self.kv.invalidate();
                return Err(EngineError::Cancelled);
            }
            let end = (done + self.n_batch).min(tokens.len());
            self.batch.clear();
            let base = self.kv.len();
            for (k, &t) in tokens[done..end].iter().enumerate() {
                let pos = i32::try_from(base + k).unwrap_or(i32::MAX);
                self.batch.push(t, pos, done + k + 1 == tokens.len());
            }
            // SAFETY: valid context; the batch arrays are initialized for
            // `n_tokens` entries.
            let status = unsafe { sys::llama_decode(self.ctx_ptr(), self.batch.raw) };
            if status != 0 {
                // Aborted or failed: processed ubatches may remain in memory.
                self.kv.invalidate();
                return Err(if status == 2 || active.cancelled() {
                    EngineError::Cancelled
                } else {
                    EngineError::Decode { status }
                });
            }
            self.kv.extend(&tokens[done..end]);
            self.last_logits = self.batch.raw.n_tokens - 1;
            done = end;
        }
        Ok(())
    }

    fn create_snapshot(
        &mut self,
        key: PrefixKey,
        prefix: &[i32],
        active: Option<&ActiveRequest<'_>>,
    ) -> Result<(), EngineError> {
        self.clear_memory();
        self.kv.reset_to(key, &[]);
        let dummy_flag = Arc::new(AtomicBool::new(false));
        let dummy_shared = Mutex::new(None);
        let abort = self.abort.clone();
        let owned;
        let active = if let Some(a) = active {
            a
        } else {
            owned = ActiveRequest::new(&abort, &dummy_shared, dummy_flag);
            &owned
        };
        self.decode(prefix, active)?;
        let state = self.state_get()?;
        self.snapshots.insert(PrefixSnapshot {
            key,
            tokens: prefix.to_vec(),
            state,
        });
        self.kv.reset_to(key, prefix);
        Ok(())
    }

    fn state_get(&self) -> Result<Vec<u8>, EngineError> {
        // SAFETY: valid context, sequence 0.
        let size = unsafe { sys::llama_state_seq_get_size(self.ctx_ptr(), 0) };
        let mut buf = vec![0u8; size];
        // SAFETY: `buf` has `size` writable bytes as reported by llama.cpp.
        let n = unsafe { sys::llama_state_seq_get_data(self.ctx_ptr(), buf.as_mut_ptr(), size, 0) };
        if n != size {
            return Err(EngineError::Snapshot {
                message: format!("llama_state_seq_get_data wrote {n} of {size} bytes"),
            });
        }
        Ok(buf)
    }

    fn restore_snapshot(&mut self, key: PrefixKey) -> Result<Option<Vec<i32>>, EngineError> {
        self.clear_memory();
        let ctx = self.ctx.ptr.as_ptr();
        let Some(snap) = self.snapshots.get(key) else {
            return Ok(None);
        };
        // SAFETY: `snap.state` was produced by `llama_state_seq_get_data` on
        // this same context (same model, n_ctx, and cache types).
        let n =
            unsafe { sys::llama_state_seq_set_data(ctx, snap.state.as_ptr(), snap.state.len(), 0) };
        if n != snap.state.len() {
            return Err(EngineError::Snapshot {
                message: format!(
                    "llama_state_seq_set_data read {n} of {} bytes",
                    snap.state.len()
                ),
            });
        }
        let tokens = snap.tokens.clone();
        self.kv.reset_to(key, &tokens);
        Ok(Some(tokens))
    }

    /// Assemble the prompt, evicting whole leading turn groups until the
    /// prompt plus the `max_tokens` reserve fits the context.
    ///
    /// The prefix is rendered and tokenized once. Token counts shrink as
    /// leading turn groups are dropped, so the smallest fitting start is
    /// found with a binary search (`O(log T)` renders): the shortest
    /// candidate is probed first to fail fast on overflow. Every probe
    /// checks for cancellation.
    fn build_prompt(
        &self,
        req: &GenerateRequest,
        thinking: bool,
        active: &ActiveRequest<'_>,
    ) -> Result<(Vec<i32>, Vec<i32>, bool, u32), EngineError> {
        let starts = turn_group_starts(&req.messages);
        let n_ctx = usize::try_from(self.n_ctx).unwrap_or(usize::MAX);
        let reserve = usize::try_from(req.max_tokens).unwrap_or(usize::MAX);
        let prefix_text =
            self.template
                .render_prefix(&self.system_prompt, &self.tools, thinking)?;
        let prefix = self.vocab.tokenize(prefix_text.as_bytes(), true)?;

        // `Ok(Ok(fit))` fits; `Ok(Err(needed))` does not.
        let probe = |start: usize| -> Result<Result<(Vec<i32>, bool), usize>, EngineError> {
            if active.cancelled() {
                return Err(EngineError::Cancelled);
            }
            let parts = self.template.render_parts(&RenderInput {
                system_prompt: &self.system_prompt,
                tools: &self.tools,
                messages: &req.messages[start..],
                enable_thinking: thinking,
                add_generation_prompt: true,
            })?;
            if parts.prefix != prefix_text {
                return Err(EngineError::Template {
                    message: "prefix render is not byte-stable".to_owned(),
                });
            }
            let conv = tokenize_segments(&self.vocab, &self.tables, &parts.conversation)?;
            let mut full = prefix.clone();
            full.extend_from_slice(&conv);
            check_single_bos(&full, self.ids.bos)?;
            let needed = full.len().saturating_add(reserve);
            Ok(if needed <= n_ctx {
                Ok((full, parts.opens_thought))
            } else {
                Err(needed)
            })
        };
        let overflow = |needed: usize| EngineError::ContextOverflow {
            needed_tokens: u32::try_from(needed).unwrap_or(u32::MAX),
            n_ctx: self.n_ctx,
        };
        let Some(&last_start) = starts.last() else {
            return Err(EngineError::InvalidRequest {
                message: "no messages".to_owned(),
            });
        };
        let mut hi = starts.len() - 1;
        let mut best = match probe(last_start)? {
            Ok(fit) => fit,
            Err(needed) => return Err(overflow(needed)),
        };
        if hi > 0 {
            // Invariant: `starts[hi]` fits; `starts[lo]` does not (once probed).
            let mut lo = 0usize;
            match probe(starts[0])? {
                Ok(fit) => {
                    best = fit;
                    hi = 0;
                }
                Err(_) => {
                    while hi - lo > 1 {
                        let mid = lo + (hi - lo) / 2;
                        match probe(starts[mid])? {
                            Ok(fit) => {
                                best = fit;
                                hi = mid;
                            }
                            Err(_) => lo = mid,
                        }
                    }
                }
            }
        }
        let evicted = u32::try_from(starts[hi]).unwrap_or(u32::MAX);
        Ok((prefix, best.0, best.1, evicted))
    }

    fn classify(&self, tok: i32) -> TokenClass {
        if tok == self.ids.tool_call_open {
            TokenClass::ToolCallOpen
        } else if tok == self.ids.channel_open {
            TokenClass::ThoughtOpen
        } else if tok == self.ids.channel_close {
            TokenClass::ThoughtClose
        } else if self.vocab.is_eog(tok) || self.ids.extra_stops.contains(&tok) {
            TokenClass::Eog
        } else {
            TokenClass::Other
        }
    }

    /// Feed a tool-call token to the byte-level piece assembler.
    fn push_tool_token(&self, asm: &mut PieceAssembler, tok: i32) -> Result<(), EngineError> {
        let i = usize::try_from(tok).map_err(|_| EngineError::ToolParse {
            message: format!("invalid token id {tok}"),
        })?;
        let bytes = self
            .tables
            .bytes
            .get(i)
            .ok_or_else(|| EngineError::ToolParse {
                message: format!("token id {tok} out of range"),
            })?;
        if self.tables.special.get(i) == Some(&true) {
            asm.push_special(&String::from_utf8_lossy(bytes))
        } else {
            asm.push_text_bytes(bytes);
            Ok(())
        }
    }

    #[allow(clippy::too_many_lines)]
    fn generate(
        &mut self,
        req: &GenerateRequest,
        flag: Arc<AtomicBool>,
        sink: &EventSink,
    ) -> Result<StreamEvent, EngineError> {
        validate_request(req, !self.tools.is_empty())?;
        let abort = self.abort.clone();
        let shared = self.shared_current.clone();
        let active = ActiveRequest::new(&abort, &shared, flag);
        let mut usage = Usage::default();

        let thinking = resolve_thinking(req.thinking, req.last_user_text());
        usage.thinking = thinking;
        let key = PrefixKey { thinking };
        let (prefix, prompt, opens_thought, evicted) = self.build_prompt(req, thinking, &active)?;
        usage.prompt_tokens = u32::try_from(prompt.len()).unwrap_or(u32::MAX);
        usage.evicted_messages = evicted;

        // Bring the KV cache to the prompt.
        let t_snap = Instant::now();
        // Append only when at least one new token remains: the logits of the
        // previous request are stale and must never be reused.
        let append_from = match self.kv.plan(key, &prompt) {
            PrefillPlan::Append { from } if from < prompt.len() => Some(from),
            PrefillPlan::Append { .. } | PrefillPlan::Restore => None,
        };
        let from = if let Some(from) = append_from {
            usage.snapshot = Some(SnapshotAction::Appended);
            from
        } else if let Some(snap_tokens) = self.restore_snapshot(key)? {
            if snap_tokens.len() >= prompt.len() || !prompt.starts_with(&snap_tokens) {
                return Err(EngineError::Snapshot {
                    message: "prefix snapshot tokens do not strictly prefix the prompt".to_owned(),
                });
            }
            usage.snapshot = Some(SnapshotAction::Restored);
            snap_tokens.len()
        } else {
            self.create_snapshot(key, &prefix, Some(&active))?;
            usage.snapshot = Some(SnapshotAction::Created);
            prefix.len()
        };
        usage.snapshot_ms = ms(t_snap);
        usage.reused_tokens = u32::try_from(from).unwrap_or(u32::MAX);
        usage.prefilled_tokens = u32::try_from(prompt.len() - from).unwrap_or(u32::MAX);
        let t_prefill = Instant::now();
        self.decode(&prompt[from..], &active)?;
        usage.prefill_ms = ms(t_prefill);

        // Decode loop.
        let t_decode = Instant::now();
        let mut gate = ToolCallGate::new(thinking, req.tool_choice, opens_thought);
        let mut matcher: Option<Matcher> = None;
        let mut pieces = PieceAssembler::default();
        let mut text_utf8 = Utf8Stream::default();
        let mut thought_utf8 = Utf8Stream::default();
        let mut strip_header = false;
        let mut produced: u32 = 0;
        let mut rng = SplitMix64(req.sampling.seed);
        let n_vocab = self.tables.bytes.len();
        let mut scratch = vec![0f32; n_vocab];

        let send = |ev: StreamEvent| sink.send(ev);

        loop {
            if active.cancelled() {
                return Err(EngineError::Cancelled);
            }
            let constraint = gate.constraint();
            if matches!(constraint, Constraint::Grammar { .. }) && matcher.is_none() {
                matcher = Some(self.new_tool_matcher()?);
            }
            // SAFETY: logits for batch index `last_logits` were requested in
            // the most recent `llama_decode`; llama.cpp returns `n_vocab`
            // floats (or null for an invalid index, checked below).
            let logits_ptr = unsafe { sys::llama_get_logits_ith(self.ctx_ptr(), self.last_logits) };
            if logits_ptr.is_null() {
                return Err(EngineError::Decode { status: -100 });
            }
            // SAFETY: non-null pointer to `n_vocab` contiguous f32 values that
            // stay valid until the next decode on this thread.
            let logits = unsafe { std::slice::from_raw_parts(logits_ptr, n_vocab) };
            scratch.copy_from_slice(logits);
            self.apply_constraint(
                &mut scratch,
                constraint,
                gate.phase(),
                req.tool_choice,
                matcher.as_mut(),
            )?;
            let tok =
                sample(&scratch, &req.sampling, &mut rng).ok_or_else(|| EngineError::Grammar {
                    message: "no token allowed by the constraint".to_owned(),
                })?;

            let class = self.classify(tok);
            let phase_before = gate.phase();
            let action = gate.on_token(class);
            let mut to_decode = vec![tok];
            let mut grammar_done = false;
            match action {
                GateAction::Stop => {
                    let rest_th = thought_utf8.finish();
                    if !rest_th.is_empty() {
                        send(StreamEvent::Thought { delta: rest_th })?;
                    }
                    let rest_t = text_utf8.finish();
                    if !rest_t.is_empty() {
                        send(StreamEvent::Text { delta: rest_t })?;
                    }
                    usage.sampled_tokens = produced - usage.forced_tokens;
                    usage.decode_ms = ms(t_decode);
                    return Ok(StreamEvent::Done {
                        finish: FinishReason::Stop,
                        usage,
                    });
                }
                GateAction::EnterToolCall | GateAction::FeedGrammar => {
                    let m = match matcher.as_mut() {
                        Some(m) => m,
                        None => matcher.insert(self.new_tool_matcher()?),
                    };
                    m.consume_token(TokenId::try_from(tok).unwrap_or(0))
                        .map_err(|e| EngineError::Grammar {
                            message: e.to_string(),
                        })?;
                    self.push_tool_token(&mut pieces, tok)?;
                    // Clamp fast-forward against max_tokens and the context
                    // before anything is decoded.
                    let mut ff = m.compute_ff_tokens();
                    clamp_fast_forward(
                        &mut ff,
                        self.kv.len(),
                        self.n_ctx,
                        req.max_tokens,
                        produced,
                    )?;
                    m.consume_tokens(&ff).map_err(|e| EngineError::Grammar {
                        message: e.to_string(),
                    })?;
                    for &f in &ff {
                        let fi = i32::try_from(f).map_err(|_| EngineError::Grammar {
                            message: format!("fast-forward token {f} out of range"),
                        })?;
                        self.push_tool_token(&mut pieces, fi)?;
                        to_decode.push(fi);
                    }
                    usage.forced_tokens += u32::try_from(ff.len()).unwrap_or(u32::MAX);
                    grammar_done = grammar::matcher_complete(m, self.tok_env_eos);
                }
                GateAction::Continue => match class {
                    TokenClass::ThoughtOpen => strip_header = true,
                    TokenClass::ThoughtClose => {
                        let rest = thought_utf8.finish();
                        if !rest.is_empty() {
                            send(StreamEvent::Thought { delta: rest })?;
                        }
                    }
                    _ => {
                        let bytes = &self.tables.bytes[usize::try_from(tok).unwrap_or(0)];
                        let in_thought = phase_before == Phase::InThought
                            || (phase_before == Phase::MaybeThought
                                && gate.phase() == Phase::InThought);
                        if in_thought {
                            let mut s = thought_utf8.push(bytes);
                            if strip_header {
                                if let Some(nl) = s.find('\n') {
                                    s = s[nl + 1..].to_owned();
                                    strip_header = false;
                                } else {
                                    s.clear();
                                }
                            }
                            if !s.is_empty() {
                                send(StreamEvent::Thought { delta: s })?;
                            }
                        } else {
                            let s = text_utf8.push(bytes);
                            if !s.is_empty() {
                                send(StreamEvent::Text { delta: s })?;
                            }
                        }
                    }
                },
            }

            produced = produced.saturating_add(u32::try_from(to_decode.len()).unwrap_or(u32::MAX));
            self.decode(&to_decode, &active)?;

            if grammar_done {
                let assembled = std::mem::take(&mut pieces).finish()?;
                let call = grammar::parse_tool_call(&assembled, &self.tools)?;
                let rest_t = text_utf8.finish();
                if !rest_t.is_empty() {
                    send(StreamEvent::Text { delta: rest_t })?;
                }
                send(StreamEvent::ToolCall { call })?;
                usage.sampled_tokens = produced - usage.forced_tokens;
                usage.decode_ms = ms(t_decode);
                return Ok(StreamEvent::Done {
                    finish: FinishReason::ToolCall,
                    usage,
                });
            }
            if produced >= req.max_tokens {
                return Err(EngineError::OutputTruncated {
                    max_tokens: req.max_tokens,
                });
            }
            if self.kv.len() >= usize::try_from(self.n_ctx).unwrap_or(usize::MAX) {
                return Err(EngineError::ContextOverflow {
                    needed_tokens: self.n_ctx.saturating_add(1),
                    n_ctx: self.n_ctx,
                });
            }
        }
    }

    fn new_tool_matcher(&self) -> Result<Matcher, EngineError> {
        let src = self
            .grammar_src
            .as_deref()
            .ok_or_else(|| EngineError::InvalidRequest {
                message: "tool call requested but no tools are configured".to_owned(),
            })?;
        grammar::new_matcher(&self.factory, src)
    }

    fn apply_constraint(
        &self,
        logits: &mut [f32],
        constraint: Constraint,
        phase: Phase,
        choice: ToolChoice,
        matcher: Option<&mut Matcher>,
    ) -> Result<(), EngineError> {
        let n_vocab = logits.len();
        let ban = |logits: &mut [f32], t: i32| {
            if let Some(x) = usize::try_from(t).ok().and_then(|i| logits.get_mut(i)) {
                *x = f32::NEG_INFINITY;
            }
        };
        match constraint {
            Constraint::Free {
                ban_tool_call,
                ban_thought_open,
            } => {
                // Allowlist: every special token is masked unless the
                // policy explicitly permits its class here.
                let allow = grammar::free_specials(
                    phase,
                    choice,
                    ban_tool_call,
                    ban_thought_open,
                    self.grammar_src.is_some(),
                );
                mask_free(logits, &self.special_classes, &self.eog_ids, allow);
            }
            Constraint::Grammar { allow_thought_open } => {
                let m = matcher.ok_or_else(|| EngineError::Grammar {
                    message: "grammar constraint without matcher".to_owned(),
                })?;
                let mask = m.compute_mask().map_err(|e| EngineError::Grammar {
                    message: e.to_string(),
                })?;
                if mask.len() != n_vocab {
                    return Err(EngineError::Grammar {
                        message: format!("mask length {} != n_vocab {n_vocab}", mask.len()),
                    });
                }
                let keep = if allow_thought_open {
                    usize::try_from(self.ids.channel_open).ok()
                } else {
                    None
                };
                for (i, x) in logits.iter_mut().enumerate() {
                    let t = TokenId::try_from(i).unwrap_or(0);
                    if !mask.is_allowed(t) && Some(i) != keep {
                        *x = f32::NEG_INFINITY;
                    }
                }
                // The trie's end-of-sequence id is never a valid grammar step
                // here; completion is detected before sampling again.
                ban(logits, i32::try_from(self.tok_env_eos).unwrap_or(-1));
            }
        }
        Ok(())
    }
}

/// Clamp grammar fast-forward tokens before anything is decoded: first to
/// the `max_tokens` budget (the sampled token counts as one), then against
/// the context room. Hitting `max_tokens` exactly at `n_ctx` is therefore
/// [`EngineError::OutputTruncated`] after the decode, never a premature
/// [`EngineError::ContextOverflow`].
fn clamp_fast_forward<T>(
    ff: &mut Vec<T>,
    kv_len: usize,
    n_ctx: u32,
    max_tokens: u32,
    produced: u32,
) -> Result<(), EngineError> {
    let budget =
        usize::try_from(max_tokens.saturating_sub(produced).saturating_sub(1)).unwrap_or(0);
    ff.truncate(budget);
    let ctx_room = usize::try_from(n_ctx)
        .unwrap_or(usize::MAX)
        .saturating_sub(kv_len + 1);
    if ff.len() > ctx_room {
        return Err(EngineError::ContextOverflow {
            needed_tokens: u32::try_from(kv_len + 1 + ff.len()).unwrap_or(u32::MAX),
            n_ctx,
        });
    }
    Ok(())
}

/// Free-phase mask: every special token is set to `-inf` unless its class is
/// allowlisted, and every end-of-generation token when ending is not
/// allowed.
fn mask_free(
    logits: &mut [f32],
    special_classes: &[(i32, TokenClass)],
    eog_ids: &[i32],
    allow: grammar::FreeSpecials,
) {
    let mut ban = |t: i32| {
        if let Some(x) = usize::try_from(t).ok().and_then(|i| logits.get_mut(i)) {
            *x = f32::NEG_INFINITY;
        }
    };
    for &(t, class) in special_classes {
        if !special_allowed(class, allow) {
            ban(t);
        }
    }
    if !allow.eog {
        for &t in eog_ids {
            ban(t);
        }
    }
}

/// Whether a special token of `class` may be sampled under `allow`.
fn special_allowed(class: TokenClass, allow: grammar::FreeSpecials) -> bool {
    match class {
        TokenClass::Eog => allow.eog,
        TokenClass::ThoughtClose => allow.channel_close,
        TokenClass::ToolCallOpen => allow.tool_call_open,
        TokenClass::ThoughtOpen => allow.channel_open,
        TokenClass::Other => false,
    }
}

fn validate_request(req: &GenerateRequest, has_tools: bool) -> Result<(), EngineError> {
    if req.max_tokens == 0 {
        return Err(EngineError::InvalidRequest {
            message: "max_tokens must be at least 1".to_owned(),
        });
    }
    match req.messages.last() {
        Some(ChatMessage::User { .. } | ChatMessage::Tool { .. }) => {}
        _ => {
            return Err(EngineError::InvalidRequest {
                message: "messages must end with a user or tool message".to_owned(),
            });
        }
    }
    if req.tool_choice == ToolChoice::Required && !has_tools {
        return Err(EngineError::InvalidRequest {
            message: "tool_choice = required without configured tools".to_owned(),
        });
    }
    if !(req.sampling.temperature.is_finite() && req.sampling.temperature >= 0.0) {
        return Err(EngineError::InvalidRequest {
            message: "temperature must be finite and >= 0".to_owned(),
        });
    }
    // Also refuses NaN (every comparison with NaN is false).
    if !(req.sampling.top_p > 0.0 && req.sampling.top_p <= 1.0) {
        return Err(EngineError::InvalidRequest {
            message: "top_p must be in (0, 1]".to_owned(),
        });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Public backend
// ---------------------------------------------------------------------------

/// Requests that may wait for the engine thread before `generate_stream`
/// answers [`EngineError::Busy`].
const COMMAND_QUEUE: usize = 8;

/// In-process `libllama` backend with a dedicated engine thread.
pub struct LlamaBackend {
    tx: Option<SyncSender<Command>>,
    join: Option<JoinHandle<()>>,
    current: Arc<Mutex<Option<Arc<AtomicBool>>>>,
    next_id: AtomicU64,
    tools: Vec<ToolSpec>,
    info: ModelInfo,
    stream_capacity: usize,
    shutting_down: Arc<AtomicBool>,
}

impl std::fmt::Debug for LlamaBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LlamaBackend")
            .field("info", &self.info)
            .finish()
    }
}

impl LlamaBackend {
    /// Spawn the engine thread, verify and load the model, create the
    /// context, and snapshot the default prefix. Blocks until ready.
    ///
    /// # Errors
    /// Checksum, load, context, template, or grammar failures.
    pub fn start(config: EngineConfig) -> Result<Self, EngineError> {
        Self::start_notifying(config, || {})
    }

    /// [`LlamaBackend::start`], calling `on_model_verified` on the engine
    /// thread once the model file is hashed and verified, immediately before
    /// `llama_model_load_from_file` (and any GPU offload) begins. The worker
    /// uses it to send [`crate::worker::FromWorker::ModelVerified`].
    ///
    /// # Errors
    /// See [`LlamaBackend::start`].
    pub fn start_notifying(
        config: EngineConfig,
        on_model_verified: impl FnOnce() + Send + 'static,
    ) -> Result<Self, EngineError> {
        let on_model_verified: Box<dyn FnOnce() + Send> = Box::new(on_model_verified);
        let mut tools = config.tools.clone();
        tools.sort_by(|a, b| a.name.cmp(&b.name));
        let current: Arc<Mutex<Option<Arc<AtomicBool>>>> = Arc::new(Mutex::new(None));
        let (cmd_tx, cmd_rx) = mpsc::sync_channel::<Command>(COMMAND_QUEUE);
        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<ModelInfo, EngineError>>(1);
        let shared = current.clone();
        let stream_capacity = config.stream_capacity;
        let shutting_down = Arc::new(AtomicBool::new(false));
        let stopping = shutting_down.clone();
        let engine_stopping = shutting_down.clone();
        let join = std::thread::Builder::new()
            .name("llamacage-llama".to_owned())
            .stack_size(16 << 20)
            .spawn(move || {
                let mut engine =
                    match Engine::load(config, shared, engine_stopping, on_model_verified) {
                        Ok((engine, info)) => {
                            let _ = ready_tx.send(Ok(info));
                            engine
                        }
                        Err(e) => {
                            let _ = ready_tx.send(Err(e));
                            return;
                        }
                    };
                while let Ok(cmd) = cmd_rx.recv() {
                    match cmd {
                        Command::Generate {
                            request,
                            flag,
                            sink,
                        } => {
                            // Every hand-off to the consumer is non-blocking,
                            // so this thread can never stall on a stream.
                            if stopping.load(Ordering::Relaxed) {
                                sink.finish(Err(EngineError::EngineStopped));
                                continue;
                            }
                            let item = engine.generate(&request, flag, &sink);
                            sink.finish(item);
                        }
                    }
                }
            })
            .map_err(|e| EngineError::io(&e))?;
        let info = ready_rx.recv().map_err(|_| EngineError::EngineStopped)??;
        Ok(Self {
            tx: Some(cmd_tx),
            join: Some(join),
            current,
            next_id: AtomicU64::new(1),
            tools,
            info,
            stream_capacity,
            shutting_down,
        })
    }

    /// Facts about the loaded model.
    #[must_use]
    pub fn info(&self) -> &ModelInfo {
        &self.info
    }
}

impl InferenceBackend for LlamaBackend {
    fn generate_stream(&self, request: GenerateRequest) -> Result<GenerationStream, EngineError> {
        validate_request(&request, !self.tools.is_empty())?;
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let flag = Arc::new(AtomicBool::new(false));
        let cancel_flag = flag.clone();
        let cancel = CancelHandle::new(move || cancel_flag.store(true, Ordering::Relaxed));
        let (sink, stream) = stream_channel(id, self.stream_capacity, cancel);
        if self.shutting_down.load(Ordering::Relaxed) {
            return Err(EngineError::EngineStopped);
        }
        // Never block the caller: a full command queue is a typed `busy`.
        match self
            .tx
            .as_ref()
            .ok_or(EngineError::EngineStopped)?
            .try_send(Command::Generate {
                request,
                flag,
                sink,
            }) {
            Ok(()) => Ok(stream),
            Err(mpsc::TrySendError::Full(_)) => Err(EngineError::Busy {
                message: format!("{COMMAND_QUEUE} requests already queued"),
            }),
            Err(mpsc::TrySendError::Disconnected(_)) => Err(EngineError::EngineStopped),
        }
    }

    fn cancel_handle(&self) -> CancelHandle {
        let current = self.current.clone();
        CancelHandle::new(move || {
            if let Ok(g) = current.lock()
                && let Some(flag) = g.as_ref()
            {
                flag.store(true, Ordering::Relaxed);
            }
        })
    }

    fn tools(&self) -> &[ToolSpec] {
        &self.tools
    }
}

impl Drop for LlamaBackend {
    fn drop(&mut self) {
        // Queued requests fail fast once this is set; the running one (and
        // any decode, through the abort callback) is aborted. Dropping the
        // sender never blocks, unlike a send into a full queue: the engine
        // thread drains what is queued and exits on disconnect.
        self.shutting_down.store(true, Ordering::Relaxed);
        self.cancel_handle().cancel();
        drop(self.tx.take());
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FlashAttention, TemplateSource};

    fn config() -> EngineConfig {
        EngineConfig {
            model_path: "/nonexistent/model.gguf".into(),
            expected_sha256: "0".repeat(64),
            n_ctx: 4096,
            n_batch: 512,
            n_threads: 1,
            n_threads_batch: 0,
            n_ubatch: 0,
            flash_attention: FlashAttention::Auto,
            swa_full: false,
            n_gpu_layers: 0,
            gpu_device: None,
            backend_dir: None,
            system_prompt: String::new(),
            tools: vec![],
            template: TemplateSource::Vendored,
            native_logs: false,
            max_prefix_snapshots: 1,
            stream_capacity: 16,
        }
    }

    #[test]
    fn invalid_sizes_are_refused_before_any_model_io() {
        for (n_ctx, n_batch, n_ubatch) in [
            (0, 512, 0),
            (4096, 0, 0),
            (256, 512, 0),
            (4096, 512, 1024),
            (u32::MAX, 512, 0),
        ] {
            let c = EngineConfig {
                n_ctx,
                n_batch,
                n_ubatch,
                ..config()
            };
            assert_eq!(
                validate_config(&c).unwrap_err().code(),
                "invalid_config",
                "{n_ctx}/{n_batch}/{n_ubatch}"
            );
            // Through the public API: the (nonexistent) model is never opened.
            let e = LlamaBackend::start(c).unwrap_err();
            assert_eq!(e.code(), "invalid_config", "{e:?}");
        }
        validate_config(&config()).unwrap();
    }

    #[test]
    fn backend_dir_must_be_absolute_and_not_world_writable() {
        assert_eq!(
            validate_backend_dir(Path::new("relative/dir"))
                .unwrap_err()
                .code(),
            "invalid_config"
        );
        let dir = std::env::temp_dir().join(format!("llamacage-bd-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o777)).unwrap();
            let e = validate_backend_dir(&dir).unwrap_err();
            assert!(e.to_string().contains("world-writable"), "{e}");
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        assert_eq!(
            validate_backend_dir(&dir).unwrap(),
            strip_verbatim(std::fs::canonicalize(&dir).unwrap())
        );
        let file = dir.join("f");
        std::fs::write(&file, b"x").unwrap();
        assert!(validate_backend_dir(&file).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    fn temp_file(tag: &str, bytes: &[u8]) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("llamacage-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("model.gguf");
        std::fs::write(&path, bytes).unwrap();
        path
    }

    /// The verified descriptor is rewound after hashing, so a duplicated or
    /// reopened descriptor sharing its offset (macOS `/dev/fd/<N>`) reads
    /// the model from byte 0 instead of hitting end of file.
    #[test]
    fn verified_model_descriptor_is_rewound_to_byte_zero() {
        use std::io::{Read, Seek};
        let body: Vec<u8> = (0..70_000u32).map(|i| (i % 251) as u8).collect();
        let path = temp_file("rewind", &body);
        let (digest, _) = crate::download::sha256_reader(&body[..]).unwrap();
        let (mut file, load_path, _) = open_verified(&path, &digest).unwrap();
        assert_eq!(file.stream_position().unwrap(), 0);
        // `try_clone` is `dup`: one open file description, one shared offset,
        // exactly like the macOS `/dev/fd/<N>` reopen.
        let mut dup = file.try_clone().unwrap();
        let mut head = [0u8; 16];
        dup.read_exact(&mut head).unwrap();
        assert_eq!(&head[..], &body[..16]);
        assert_eq!(file.stream_position().unwrap(), 16, "offset is shared");
        file.rewind().unwrap();
        let mut all = Vec::new();
        File::open(&load_path)
            .unwrap()
            .read_to_end(&mut all)
            .unwrap();
        assert_eq!(all, body, "the load path reads the whole model");
        // A mismatch is still a checksum error.
        assert_eq!(
            open_verified(&path, &"0".repeat(64)).unwrap_err().code(),
            "checksum_mismatch"
        );
        std::fs::remove_dir_all(path.parent().unwrap()).ok();
    }

    /// A seek failure (or a seek that does not land on 0) fails the load
    /// cleanly with a typed error instead of loading from a stale offset.
    #[test]
    fn failed_rewind_is_a_clean_model_load_error() {
        struct Broken(Option<u64>);
        impl std::io::Seek for Broken {
            fn seek(&mut self, _: std::io::SeekFrom) -> std::io::Result<u64> {
                self.0.ok_or_else(|| std::io::Error::other("seek refused"))
            }
        }
        let e = rewind_model(&mut Broken(None)).unwrap_err();
        assert_eq!(e.code(), "model_load", "{e:?}");
        assert!(e.to_string().contains("seek refused"), "{e}");
        assert_eq!(
            rewind_model(&mut Broken(Some(7))).unwrap_err().code(),
            "model_load"
        );
        rewind_model(&mut Broken(Some(0))).unwrap();
    }

    /// Hitting `max_tokens` exactly at `n_ctx` truncates the fast-forward to
    /// the budget first, so the request ends as `OutputTruncated` instead of
    /// `ContextOverflow`.
    #[test]
    fn fast_forward_is_clamped_to_the_budget_before_the_context_check() {
        // n_ctx 100, 90 tokens in the KV cache, 6 produced of max 10: the
        // grammar wants 20 forced tokens, the context has room for 9, the
        // budget for 3 (one more is the sampled token).
        let mut ff: Vec<u32> = (0..20).collect();
        clamp_fast_forward(&mut ff, 90, 100, 10, 6).unwrap();
        assert_eq!(ff, vec![0, 1, 2]);
        // Exactly at the context limit: 96 + 1 sampled + 3 forced = 100.
        let mut ff: Vec<u32> = (0..20).collect();
        clamp_fast_forward(&mut ff, 96, 100, 10, 6).unwrap();
        assert_eq!(ff.len(), 3);
        // A forced run that exceeds the room even within budget overflows.
        let mut ff: Vec<u32> = (0..20).collect();
        let e = clamp_fast_forward(&mut ff, 97, 100, 50, 0).unwrap_err();
        assert_eq!(e.code(), "context_overflow", "{e:?}");
        // No budget left: nothing is forced.
        let mut ff: Vec<u32> = (0..5).collect();
        clamp_fast_forward(&mut ff, 10, 100, 4, 3).unwrap();
        assert!(ff.is_empty());
    }

    /// Release `cpu-dispatch` builds default to the dedicated `ggml-backends`
    /// directory next to the executable, never the executable directory.
    #[test]
    fn default_backend_dir_is_the_dedicated_subdirectory() {
        let exe = std::env::current_exe().unwrap();
        let got = default_backend_dir(Some(&exe));
        if !cfg!(feature = "cpu-dispatch") {
            assert_eq!(got, None);
        } else if let Some(dev) = option_env!("LLAMACAGE_GGML_BACKENDS_DIR") {
            assert_eq!(got, Some(PathBuf::from(dev)));
        } else {
            let parent = strip_verbatim(std::fs::canonicalize(&exe).unwrap())
                .parent()
                .unwrap()
                .to_path_buf();
            assert_eq!(got, Some(parent.join(BACKENDS_SUBDIR)));
            assert_ne!(got, Some(parent));
        }
    }

    #[test]
    fn backend_loading_is_not_latched_by_a_call_without_a_directory() {
        let a = Path::new("/opt/a");
        let b = Path::new("/opt/b");
        // A vocabulary-only load or device listing requests nothing.
        assert_eq!(plan_backend_load(None, None), BackendLoad::Skip);
        assert_eq!(
            plan_backend_load(None, Some(a)),
            BackendLoad::Load(a.to_path_buf())
        );
        assert_eq!(
            plan_backend_load(Some(a), Some(a)),
            BackendLoad::AlreadyLoaded
        );
        assert_eq!(plan_backend_load(Some(a), None), BackendLoad::Skip);
        assert_eq!(
            plan_backend_load(Some(a), Some(b)),
            BackendLoad::Conflict(a.to_path_buf())
        );
    }

    #[test]
    fn top_p_and_temperature_are_validated() {
        let mut r = GenerateRequest::user("hi", 8);
        validate_request(&r, false).unwrap();
        for top_p in [f32::NAN, 0.0, -0.1, 1.5, f32::INFINITY] {
            r.sampling.top_p = top_p;
            assert_eq!(
                validate_request(&r, false).unwrap_err().code(),
                "invalid_request",
                "{top_p}"
            );
        }
        r.sampling.top_p = 1.0;
        r.sampling.temperature = f32::NAN;
        assert!(validate_request(&r, false).is_err());
    }

    #[test]
    fn free_mask_is_an_allowlist_over_every_special_token() {
        // A synthetic vocabulary: 0 <bos>, 1 <tool_call|>, 2 <|"|>,
        // 3 <|tool_call>, 4 <|channel>, 5 <channel|>, 6 <turn|> (eog),
        // 7 <|turn> (extra stop), 8 <unused0>, 9 <pad>; 10.. ordinary text.
        let specials = vec![
            (0, TokenClass::Other),
            (1, TokenClass::Other),
            (2, TokenClass::Other),
            (3, TokenClass::ToolCallOpen),
            (4, TokenClass::ThoughtOpen),
            (5, TokenClass::ThoughtClose),
            (6, TokenClass::Eog),
            (7, TokenClass::Eog),
            (8, TokenClass::Other),
            (9, TokenClass::Other),
        ];
        let eog = vec![6, 7];
        let all = |allow| {
            let mut l = vec![0f32; 16];
            mask_free(&mut l, &specials, &eog, allow);
            (0..16)
                .filter(|&i| l[i].is_finite())
                .collect::<Vec<usize>>()
        };
        let open = grammar::FreeSpecials {
            eog: true,
            channel_close: true,
            tool_call_open: true,
            channel_open: true,
        };
        // Even with every class open, `<bos>`, `<tool_call|>`, `<|"|>`, and
        // unknown specials stay masked.
        assert_eq!(all(open), vec![3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15]);
        let closed = grammar::FreeSpecials {
            eog: false,
            channel_close: false,
            tool_call_open: false,
            channel_open: false,
        };
        assert_eq!(all(closed), vec![10, 11, 12, 13, 14, 15]);
        // Required inside a thought: only closing the thought (or text).
        let in_thought_required =
            grammar::free_specials(Phase::InThought, ToolChoice::Required, true, true, true);
        assert_eq!(all(in_thought_required), vec![5, 10, 11, 12, 13, 14, 15]);
    }
}
