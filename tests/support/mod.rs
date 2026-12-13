// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared test support.
//!
//! Release `cpu-dispatch` binaries carry only an `$ORIGIN` (Linux) or
//! `@loader_path` (macOS) rpath, Windows finds DLLs next to the executable,
//! and the worker starts with a cleared environment (no `PATH`). The shipped
//! layout (see README, CPU dispatch) is:
//!
//! ```text
//! <exe dir>/libllama*, libggml*, libggml-base*   (llama.dll, ggml.dll, ggml-base.dll)
//! <exe dir>/ggml-backends/libggml-cpu-*.so       (ggml-cpu-*.dll)
//! ```
//!
//! [`stage_dispatch_runtime`] reproduces it in the worker binary's directory
//! and the test executable's directory on Linux, macOS, and Windows. The
//! build directories are found through the library search path Cargo sets
//! for tests (`LD_LIBRARY_PATH`, `DYLD_FALLBACK_LIBRARY_PATH` or
//! `DYLD_LIBRARY_PATH`, `PATH`). Core libraries are loaded by the dynamic
//! loader before any sandbox exists, so they are symlinked on Unix. The CPU
//! variants are loaded after the sandbox is applied, and Landlock and
//! Seatbelt check the resolved path, so they are never symlinked out of
//! `ggml-backends`: they are hard-linked (Linux, Windows) or copied (macOS,
//! where a hard link may report another link's path to Seatbelt), with a
//! copy as the fallback. Windows hard-links (or copies) everything. Staging
//! runs in every `cpu-dispatch` build: development builds load the variants
//! from the compiled-in build directory, but a Windows worker still needs
//! the core DLLs next to it (its environment has no `PATH`). It is a no-op
//! in every other build.

#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::sync::Once;

static STAGED: Once = Once::new();

/// Dedicated variants directory of the shipped layout.
pub const BACKENDS_SUBDIR: &str = "ggml-backends";

/// Stage the shipped `cpu-dispatch` layout next to `worker_bin` and the
/// running test executable (`cpu-dispatch` builds only).
pub fn stage_dispatch_runtime(worker_bin: &Path) {
    if !cfg!(feature = "cpu-dispatch") {
        return;
    }
    let worker_bin = worker_bin.to_path_buf();
    STAGED.call_once(move || stage(&worker_bin));
}

/// The library search path variables Cargo sets for test executables.
fn search_vars() -> &'static [&'static str] {
    if cfg!(windows) {
        &["PATH"]
    } else if cfg!(target_os = "macos") {
        &["DYLD_FALLBACK_LIBRARY_PATH", "DYLD_LIBRARY_PATH"]
    } else {
        &["LD_LIBRARY_PATH"]
    }
}

fn is_cpu_variant(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    if cfg!(windows) {
        (n.starts_with("ggml-cpu-") || n.starts_with("libggml-cpu-")) && n.ends_with(".dll")
    } else {
        n.starts_with("libggml-cpu-") && n.ends_with(".so")
    }
}

fn is_core_library(name: &str) -> bool {
    if is_cpu_variant(name) {
        return false;
    }
    let n = name.to_ascii_lowercase();
    let stem = ["libllama", "libggml", "llama", "ggml"]
        .iter()
        .any(|p| n.starts_with(p));
    let kind = if cfg!(windows) {
        n.ends_with(".dll")
    } else if cfg!(target_os = "macos") {
        n.ends_with(".dylib")
    } else {
        n.contains(".so.")
    };
    stem && kind
}

fn has_core_library(dir: &Path) -> bool {
    std::fs::read_dir(dir).is_ok_and(|entries| {
        entries
            .flatten()
            .any(|e| e.file_name().to_str().is_some_and(is_core_library))
    })
}

/// The sys build's shared-library directory and its `backends` directory,
/// found from the library search path (`<out>/lib` on Unix, `<out>/bin` on
/// Windows; Cargo lists `<out>`, `<out>/lib`, and `<out>/lib64`).
fn build_dirs() -> Option<(PathBuf, PathBuf)> {
    for var in search_vars() {
        let Some(value) = std::env::var_os(var) else {
            continue;
        };
        for entry in std::env::split_paths(&value) {
            let mut candidates = vec![entry.join("bin"), entry.join("lib"), entry.clone()];
            if let Some(parent) = entry.parent() {
                candidates.push(parent.join("bin"));
                candidates.push(parent.join("lib"));
            }
            for lib in candidates {
                let Some(out) = lib.parent() else {
                    continue;
                };
                let backends = out.join("backends");
                if backends.is_dir() && has_core_library(&lib) {
                    return Some((lib, backends));
                }
            }
        }
    }
    None
}

fn files(dir: &Path, keep: fn(&str) -> bool) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = std::fs::read_dir(dir)
        .map(|entries| {
            entries
                .flatten()
                .filter(|e| e.file_name().to_str().is_some_and(keep))
                .map(|e| e.path())
                .collect()
        })
        .unwrap_or_default();
    out.sort();
    out
}

/// Whether an existing staged file is current (same size, not older than
/// its source); a stale one is replaced.
fn current(src: &Path, dst: &Path) -> bool {
    let Ok(d) = std::fs::symlink_metadata(dst) else {
        return false;
    };
    if d.file_type().is_symlink() {
        return true;
    }
    let Ok(s) = std::fs::metadata(src) else {
        return true;
    };
    let fresh = match (s.modified(), d.modified()) {
        (Ok(sm), Ok(dm)) => dm >= sm,
        _ => true,
    };
    s.len() == d.len() && fresh
}

/// Stage `src` at `dst`: a symlink (Unix core libraries), else a hard link
/// on Linux, else a copy. macOS and Windows always copy: a hard link on
/// NTFS shares the source's security descriptor, so it would neither
/// inherit the staging directory's DACL nor leave Cargo's `out` files
/// untouched when the sandbox grants access to it.
fn place(src: &Path, dst: &Path, symlink: bool) {
    if current(src, dst) {
        return;
    }
    let _ = std::fs::remove_file(dst);
    let src = std::fs::canonicalize(src).unwrap_or_else(|_| src.to_path_buf());
    #[cfg(unix)]
    if symlink {
        let _ = std::os::unix::fs::symlink(&src, dst);
        return;
    }
    let _ = symlink;
    if cfg!(any(target_os = "macos", windows)) || std::fs::hard_link(&src, dst).is_err() {
        let _ = std::fs::copy(&src, dst);
    }
}

fn stage(worker_bin: &Path) {
    let Some((lib, backends)) = build_dirs() else {
        eprintln!("cpu-dispatch staging: no sys build directory on the library search path");
        return;
    };
    let core = files(&lib, is_core_library);
    let variants = files(&backends, is_cpu_variant);
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    for dir in worker_bin
        .parent()
        .map(Path::to_path_buf)
        .into_iter()
        .chain(exe_dir)
    {
        for src in &core {
            if let Some(name) = src.file_name() {
                place(src, &dir.join(name), cfg!(unix));
            }
        }
        let target = dir.join(BACKENDS_SUBDIR);
        if std::fs::create_dir_all(&target).is_err() {
            continue;
        }
        for src in &variants {
            if let Some(name) = src.file_name() {
                place(src, &target.join(name), false);
            }
        }
    }
}
