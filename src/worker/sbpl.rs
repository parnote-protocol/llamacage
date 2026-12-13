// SPDX-License-Identifier: MIT OR Apache-2.0

//! macOS Seatbelt (SBPL) profile of the worker, applied with
//! `sandbox_init`. Built as a plain string so it is unit tested on every OS.
//!
//! ```text
//! (deny default)                      every operation not allowed below
//! file-read*   model file (literal), system libraries (/usr/lib,
//!              /System/Library, their cryptex copies), /dev/null,
//!              /dev/random, /dev/urandom, /dev/fd (re-opening the
//!              process's own verified descriptors), extra read paths
//! file-map-executable  system libraries only, plus the `cpu-dispatch`
//!              variants directory and (GPU) /Library/GPUBundles; never the
//!              model or the extra read paths
//! file-read-metadata                  any path (stat only, no contents)
//! file-write-data /dev/null
//! sysctl-read, process-info* (self), signal (self)
//! GPU (opt-in): iokit-open for the GPU user-client classes only, the
//!               Metal compiler and GPU mach services, /Library/GPUBundles,
//!               and read-write access to one host-created cache directory
//! (deny network*)                     last, so nothing re-enables it
//! ```

#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use crate::EngineError;

/// System library trees readable by the worker.
pub const SYSTEM_READ_SUBPATHS: &[&str] = &[
    "/usr/lib",
    "/System/Library",
    "/System/Volumes/Preboot/Cryptexes/OS/usr/lib",
    "/System/Volumes/Preboot/Cryptexes/OS/System/Library",
];

/// Every fixed tree the profile grants read or executable mapping on:
/// the system libraries, the GPU bundles, and `/dev` (the device literals
/// and `/dev/fd`). The writable GPU cache must stay disjoint from all of
/// them whatever the configuration.
pub const SYSTEM_GRANTED_TREES: &[&str] = &[
    "/usr/lib",
    "/System/Library",
    "/System/Volumes/Preboot/Cryptexes/OS/usr/lib",
    "/System/Volumes/Preboot/Cryptexes/OS/System/Library",
    "/Library/GPUBundles",
    "/dev",
];

/// Device files readable by the worker.
pub const DEVICE_READ_LITERALS: &[&str] = &["/dev/null", "/dev/random", "/dev/urandom"];

/// IOKit user-client classes the Metal backend opens (GPU access only):
/// Apple silicon (`AGX*`), `IOSurface`, and the generic accelerator classes.
pub const GPU_IOKIT_CLASSES: &[&str] = &[
    "AGXDeviceUserClient",
    "AGXSharedUserClient",
    "AGXCommandQueue",
    "IOSurfaceRootUserClient",
    "IOSurfaceSendRight",
    "IOAccelerator",
    "IOAccelDevice2",
    "IOAccelContext2",
    "IOAccelSharedUserClient2",
    "IOAccelSubmitter2",
    "AppleGPUWranglerClient",
];

/// Mach services the Metal backend needs (GPU access only).
pub const METAL_MACH_SERVICES: &[&str] = &[
    "com.apple.MTLCompilerService",
    "com.apple.cvmsServ",
    "com.apple.gpumemd.source",
    "com.apple.PowerManagement.control",
];

/// Inputs of [`profile`]. Paths must be absolute and already canonical
/// (Seatbelt matches resolved paths: `/var` is `/private/var`).
#[derive(Debug, Clone, Default)]
pub struct ProfileInput {
    /// The model file (read-only, exact path, never mapped executable).
    pub model_path: Option<PathBuf>,
    /// Extra read-only files or directories (never mapped executable).
    pub read_paths: Vec<PathBuf>,
    /// Directories whose libraries may be loaded (read and
    /// `file-map-executable`): the `cpu-dispatch` variants directory.
    pub exec_paths: Vec<PathBuf>,
    /// Add the Metal exceptions.
    pub gpu: bool,
    /// GPU only: the one writable directory (Metal shader cache), created by
    /// the host. `None`: no write access at all.
    pub gpu_cache_dir: Option<PathBuf>,
}

/// Quote a path as an SBPL string literal.
///
/// # Errors
/// Non-UTF-8, relative, or control-character paths.
pub fn quote(path: &Path) -> Result<String, EngineError> {
    let s = path.to_str().ok_or_else(|| EngineError::Sandbox {
        message: format!("sandbox path is not UTF-8: {}", path.display()),
    })?;
    if !s.starts_with('/') || s.chars().any(char::is_control) {
        return Err(EngineError::Sandbox {
            message: format!("sandbox path must be absolute and printable: {s:?}"),
        });
    }
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        if c == '"' || c == '\\' {
            out.push('\\');
        }
        out.push(c);
    }
    out.push('"');
    Ok(out)
}

/// Whether one path equals, contains, or is contained by the other
/// (component-wise, both canonical).
fn overlaps(a: &Path, b: &Path) -> bool {
    a.starts_with(b) || b.starts_with(a)
}

/// Refuse a GPU cache directory that equals, contains, or is contained by
/// the model file, an extra read path, an executable-mapping path, or one of
/// the fixed [`SYSTEM_GRANTED_TREES`]: `file-write*` on it must never reach
/// the model, a system file, or a library that may be mapped executable (so
/// `/` is always refused, even without a model path). Paths must be
/// canonical.
///
/// # Errors
/// [`EngineError::InvalidConfig`] naming the overlapping path.
pub fn check_gpu_cache_dir(
    cache: &Path,
    model_path: Option<&Path>,
    read_paths: &[PathBuf],
    exec_paths: &[PathBuf],
) -> Result<(), EngineError> {
    let named = model_path
        .map(|m| ("model_path", m))
        .into_iter()
        .chain(read_paths.iter().map(|p| ("extra_read_paths", p.as_path())))
        .chain(exec_paths.iter().map(|p| ("backend_dir", p.as_path())))
        .chain(
            SYSTEM_GRANTED_TREES
                .iter()
                .map(|p| ("the system path", Path::new(*p))),
        );
    for (what, path) in named {
        if overlaps(cache, path) {
            return Err(EngineError::InvalidConfig {
                message: format!(
                    "gpu_cache_dir {} overlaps {what} {}: the writable cache must be disjoint from every read or executable path",
                    cache.display(),
                    path.display()
                ),
            });
        }
    }
    Ok(())
}

/// Build the profile text.
///
/// # Errors
/// A path that cannot be quoted, or a GPU cache directory that overlaps a
/// read or executable path ([`check_gpu_cache_dir`]).
pub fn profile(input: &ProfileInput) -> Result<String, EngineError> {
    if input.gpu
        && let Some(cache) = &input.gpu_cache_dir
    {
        check_gpu_cache_dir(
            cache,
            input.model_path.as_deref(),
            &input.read_paths,
            &input.exec_paths,
        )?;
    }
    let mut p = String::from("(version 1)\n(deny default)\n");
    p.push_str("(allow process-info* (target self))\n");
    p.push_str("(allow signal (target self))\n");
    p.push_str("(allow sysctl-read)\n");
    p.push_str("(allow file-read-metadata)\n");
    p.push_str("(allow file-write-data (literal \"/dev/null\"))\n");
    p.push_str("(allow file-read*");
    for d in DEVICE_READ_LITERALS {
        let _ = write!(p, " (literal \"{d}\")");
    }
    p.push_str(" (subpath \"/dev/fd\")");
    for d in SYSTEM_READ_SUBPATHS {
        let _ = write!(p, " (subpath \"{d}\")");
    }
    p.push_str(")\n");
    p.push_str("(allow file-map-executable");
    for d in SYSTEM_READ_SUBPATHS {
        let _ = write!(p, " (subpath \"{d}\")");
    }
    if input.gpu {
        p.push_str(" (subpath \"/Library/GPUBundles\")");
    }
    for path in &input.exec_paths {
        let _ = write!(p, " (subpath {})", quote(path)?);
    }
    p.push_str(")\n");
    if let Some(model) = &input.model_path {
        let _ = writeln!(p, "(allow file-read* (literal {}))", quote(model)?);
    }
    for path in input.read_paths.iter().chain(&input.exec_paths) {
        let filter = if path.is_dir() { "subpath" } else { "literal" };
        let _ = writeln!(p, "(allow file-read* ({filter} {}))", quote(path)?);
    }
    if input.gpu {
        p.push_str("(allow iokit-open");
        for c in GPU_IOKIT_CLASSES {
            let _ = write!(p, " (iokit-user-client-class \"{c}\")");
        }
        p.push_str(")\n");
        p.push_str("(allow mach-lookup");
        for s in METAL_MACH_SERVICES {
            let _ = write!(p, " (global-name \"{s}\")");
        }
        p.push_str(")\n");
        p.push_str("(allow file-read* (subpath \"/Library/GPUBundles\"))\n");
        if let Some(cache) = &input.gpu_cache_dir {
            let _ = writeln!(
                p,
                "(allow file-read* file-write* (subpath {}))",
                quote(cache)?
            );
        }
    }
    p.push_str("(deny network*)\n");
    Ok(p)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_profile_denies_network_last_and_grants_only_the_model() {
        let p = profile(&ProfileInput {
            model_path: Some(PathBuf::from("/Users/a/models/m.gguf")),
            ..ProfileInput::default()
        })
        .unwrap();
        assert!(p.starts_with("(version 1)\n(deny default)\n"));
        assert!(p.ends_with("(deny network*)\n"));
        assert!(p.contains("(allow file-read* (literal \"/Users/a/models/m.gguf\"))"));
        assert!(!p.contains("iokit"));
        assert!(!p.contains("mach-lookup"));
        assert!(!p.contains("process-exec"));
        assert!(!p.contains("process-fork"));
        assert!(!p.contains("(allow network"));
        assert!(!p.contains("user-preference"));
        assert!(!p.contains("/private/var/folders"));
        // Writes only to /dev/null.
        assert_eq!(p.matches("file-write").count(), 1);
    }

    fn exec_rule(p: &str) -> &str {
        p.lines()
            .find(|l| l.starts_with("(allow file-map-executable"))
            .expect("file-map-executable rule")
    }

    #[test]
    fn executable_mappings_are_limited_to_libraries() {
        let p = profile(&ProfileInput {
            model_path: Some(PathBuf::from("/Users/a/m.gguf")),
            read_paths: vec![PathBuf::from("/Users/a/extra")],
            exec_paths: vec![PathBuf::from("/Applications/App.app/Contents/Frameworks")],
            gpu: false,
            gpu_cache_dir: None,
        })
        .unwrap();
        let rule = exec_rule(&p);
        for d in SYSTEM_READ_SUBPATHS {
            assert!(rule.contains(&format!("(subpath \"{d}\")")), "{d}");
        }
        assert!(rule.contains("/Applications/App.app/Contents/Frameworks"));
        assert!(!rule.contains("m.gguf"), "the model is never executable");
        assert!(
            !rule.contains("/Users/a/extra"),
            "read paths are never executable"
        );
        assert!(!rule.contains("GPUBundles"));
        assert_eq!(p.matches("file-map-executable").count(), 1);
        // The variants directory is also readable.
        assert!(p.contains(
            "(allow file-read* (literal \"/Applications/App.app/Contents/Frameworks\"))"
        ));
    }

    #[test]
    fn gpu_profile_adds_class_scoped_metal_exceptions() {
        let p = profile(&ProfileInput {
            gpu: true,
            gpu_cache_dir: Some(PathBuf::from("/Users/a/state/metal-cache")),
            ..ProfileInput::default()
        })
        .unwrap();
        // IOKit only for the GPU user-client classes, never unrestricted.
        assert!(!p.contains("(allow iokit-open)"));
        let iokit = p
            .lines()
            .find(|l| l.starts_with("(allow iokit-open"))
            .unwrap();
        for c in GPU_IOKIT_CLASSES {
            assert!(
                iokit.contains(&format!("(iokit-user-client-class \"{c}\")")),
                "{c}"
            );
        }
        assert!(p.contains("com.apple.MTLCompilerService"));
        assert!(exec_rule(&p).contains("(subpath \"/Library/GPUBundles\")"));
        // The one writable path is the host-created cache directory.
        assert!(!p.contains("/private/var/folders"));
        assert!(
            p.contains("(allow file-read* file-write* (subpath \"/Users/a/state/metal-cache\"))")
        );
        assert_eq!(p.matches("file-write").count(), 2);
        assert!(!p.contains("user-preference"));
        assert!(p.ends_with("(deny network*)\n"));
        // Without a cache directory, a GPU profile writes nothing.
        let q = profile(&ProfileInput {
            gpu: true,
            ..ProfileInput::default()
        })
        .unwrap();
        assert_eq!(q.matches("file-write").count(), 1);
    }

    /// The writable cache can never overlap the model, a read path, or the
    /// executable-mapping path, in any of the three directions.
    #[test]
    fn gpu_cache_dir_must_be_disjoint_from_read_and_exec_paths() {
        let model = PathBuf::from("/Users/a/models/m.gguf");
        let read = vec![PathBuf::from("/Users/a/extra")];
        let exec = vec![PathBuf::from(
            "/Applications/App.app/Contents/ggml-backends",
        )];
        let check = |cache: &str| check_gpu_cache_dir(Path::new(cache), Some(&model), &read, &exec);
        check("/Users/a/state/metal-cache").unwrap();
        // Equal to a granted path.
        for bad in [
            "/Users/a/models/m.gguf",
            "/Users/a/extra",
            "/Applications/App.app/Contents/ggml-backends",
        ] {
            assert_eq!(check(bad).unwrap_err().code(), "invalid_config", "{bad}");
        }
        // Contains a granted path.
        for bad in ["/Users/a/models", "/Users/a", "/Applications/App.app"] {
            assert_eq!(check(bad).unwrap_err().code(), "invalid_config", "{bad}");
        }
        // Contained by a granted path.
        for bad in [
            "/Users/a/extra/cache",
            "/Applications/App.app/Contents/ggml-backends/cache",
            "/Users/a/models/m.gguf/x",
        ] {
            assert_eq!(check(bad).unwrap_err().code(), "invalid_config", "{bad}");
        }
        // A sibling that only shares a name prefix is not an overlap.
        check("/Users/a/extra-cache").unwrap();
        // The profile builder enforces it as well.
        let e = profile(&ProfileInput {
            model_path: Some(model.clone()),
            gpu: true,
            gpu_cache_dir: Some(PathBuf::from("/Users/a/models")),
            ..ProfileInput::default()
        })
        .unwrap_err();
        assert_eq!(e.code(), "invalid_config");
    }

    /// The fixed system trees are protected whatever the configuration:
    /// `/` is refused even with no model path and no extra paths.
    #[test]
    fn gpu_cache_dir_must_be_disjoint_from_system_trees() {
        let check = |cache: &str| check_gpu_cache_dir(Path::new(cache), None, &[], &[]);
        for bad in [
            "/",
            "/usr",
            "/usr/lib",
            "/usr/lib/cache",
            "/System",
            "/System/Library/Caches/x",
            "/Library",
            "/Library/GPUBundles",
            "/dev",
            "/dev/fd",
            "/System/Volumes/Preboot",
        ] {
            assert_eq!(check(bad).unwrap_err().code(), "invalid_config", "{bad}");
        }
        for ok in [
            "/Users/a/state/metal-cache",
            "/Library/Caches/app",
            "/usr/local/var/cache",
            "/private/var/folders/x/cache",
        ] {
            check(ok).unwrap();
        }
    }

    #[test]
    fn quoting_escapes_and_rejects() {
        assert_eq!(
            quote(Path::new("/a \"b\"\\c")).unwrap(),
            "\"/a \\\"b\\\"\\\\c\""
        );
        assert!(quote(Path::new("relative/m.gguf")).is_err());
        assert!(quote(Path::new("/a\nb")).is_err());
    }
}
