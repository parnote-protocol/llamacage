// SPDX-License-Identifier: MIT OR Apache-2.0

//! macOS worker containment: `sandbox_init` with the profile from
//! [`super::sbpl`], verified by self-tests.
//!
//! The worker never touches AppKit or any UI framework: hosts call
//! [`super::maybe_run_worker`] first thing in `main`, before any
//! application framework initializes. Orphan exit: a `kqueue` watchdog on
//! the parent's exit (started before any engine code, see
//! `arm_orphan_guard`) plus stdin EOF.

use std::ffi::{CStr, CString, c_char, c_int};
use std::path::PathBuf;
use std::time::Duration;

use super::sbpl::{self, ProfileInput};
use super::{SandboxPolicy, SandboxReport};
use crate::{EngineConfig, EngineError};

unsafe extern "C" {
    // libSystem (`libsystem_sandbox`). Deprecated in the SDK headers but
    // supported; it is what `sandbox-exec` uses.
    fn sandbox_init(profile: *const c_char, flags: u64, errorbuf: *mut *mut c_char) -> c_int;
    fn sandbox_free_error(errorbuf: *mut c_char);
}

fn canonical(path: &std::path::Path) -> Option<PathBuf> {
    std::fs::canonicalize(path).ok()
}

/// File reads outside the profile must fail with a permission error.
fn filesystem_denied() -> bool {
    match std::fs::File::open("/private/etc/hosts") {
        Ok(_) => false,
        Err(e) => e.kind() == std::io::ErrorKind::PermissionDenied,
    }
}

/// Creating or connecting a TCP socket must fail with a permission error.
fn network_denied() -> bool {
    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], 9));
    match std::net::TcpStream::connect_timeout(&addr, Duration::from_millis(200)) {
        Ok(_) => false,
        Err(e) => e.kind() == std::io::ErrorKind::PermissionDenied,
    }
}

/// Apply the Seatbelt profile and verify it.
pub(crate) fn apply_sandbox(
    policy: &SandboxPolicy,
    config: &EngineConfig,
    gpu: bool,
    report: &mut SandboxReport,
) -> Result<(), EngineError> {
    report.os = "macos".to_owned();
    report.platform_hook = "macos_sandbox_init".to_owned();
    report.landlock = "unsupported_os".to_owned();
    report.gpu_access = gpu;
    if !policy.enabled {
        report.network = "disabled".to_owned();
        report.filesystem = "disabled".to_owned();
        return Ok(());
    }
    let model_path = config
        .model_path
        .is_file()
        .then(|| canonical(&config.model_path))
        .flatten();
    let read_paths: Vec<PathBuf> = policy
        .extra_read_paths
        .iter()
        .filter_map(|p| canonical(p))
        .collect();
    // The `cpu-dispatch` variants are loaded (mapped executable) after the
    // sandbox is applied; nothing else outside the system is.
    let exec_paths: Vec<PathBuf> =
        crate::backend_llama::resolved_backend_dir(config.backend_dir.as_deref())
            .and_then(|p| canonical(&p))
            .into_iter()
            .collect();
    let gpu_cache_dir = if gpu {
        policy
            .gpu_cache_dir
            .as_deref()
            .and_then(canonical)
            .filter(|p| p.is_dir())
    } else {
        None
    };
    // After canonicalization: the writable cache must not equal, contain,
    // or sit inside the model, an extra read path, or the variants directory.
    if let Some(cache) = &gpu_cache_dir {
        sbpl::check_gpu_cache_dir(cache, model_path.as_deref(), &read_paths, &exec_paths)?;
    }
    let text = sbpl::profile(&ProfileInput {
        model_path: model_path.clone(),
        read_paths: read_paths.clone(),
        exec_paths: exec_paths.clone(),
        gpu,
        gpu_cache_dir,
    })?;
    let c_text = CString::new(text).map_err(|_| EngineError::Sandbox {
        message: "sandbox profile contains NUL".to_owned(),
    })?;
    let mut err: *mut c_char = std::ptr::null_mut();
    // SAFETY: `c_text` is a NUL-terminated profile that outlives the call;
    // `err` is a valid out pointer, freed below with `sandbox_free_error`.
    let rc = unsafe { sandbox_init(c_text.as_ptr(), 0, &raw mut err) };
    if rc != 0 {
        let detail = if err.is_null() {
            String::from("unknown error")
        } else {
            // SAFETY: non-null NUL-terminated error string from libsandbox,
            // copied before it is freed.
            let s = unsafe { CStr::from_ptr(err) }
                .to_string_lossy()
                .into_owned();
            // SAFETY: `err` came from `sandbox_init` and is freed once.
            unsafe { sandbox_free_error(err) };
            s
        };
        return Err(EngineError::Sandbox {
            message: format!("sandbox_init: {detail}"),
        });
    }
    report.read_only_paths = model_path
        .into_iter()
        .chain(read_paths)
        .chain(exec_paths)
        .collect();
    let fs_ok = filesystem_denied();
    let net_ok = network_denied();
    report.details = vec![
        format!("self_test_file_read_denied={fs_ok}"),
        format!("self_test_network_denied={net_ok}"),
    ];
    report.filesystem = match (fs_ok, gpu) {
        (false, _) => "not_enforced",
        (true, false) => "model_only",
        (true, true) => "model_and_gpu_runtime",
    }
    .to_owned();
    report.network = if net_ok { "denied" } else { "not_enforced" }.to_owned();
    if policy.is_strict() && !(fs_ok && net_ok) {
        return Err(EngineError::Sandbox {
            message: format!(
                "sandbox_init self-test failed: file read denied {fs_ok}, network denied {net_ok}"
            ),
        });
    }
    Ok(())
}
