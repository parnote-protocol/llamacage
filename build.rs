// SPDX-License-Identifier: MIT OR Apache-2.0

//! Computes `LLAMACAGE_BUILD_HASH`: a deterministic SHA-256 over the
//! crate version, the target triple, the build profile, the enabled Cargo
//! features, `build.rs`, `Cargo.toml`, `Cargo.lock` (when present),
//! `assets/`, and every file under `src/`. The parent and the self-exec worker compare it in
//! the handshake, so a worker built from different sources, features, or for
//! another target or profile is refused (and a GPU canary pass recorded by a
//! debug build never stands in for a release build).
//!
//! In `cpu-dispatch` builds it also wires up the shared `libllama` and
//! `libggml*` libraries:
//!
//! - every build gets an `$ORIGIN` (Linux) or `@loader_path` (macOS) rpath,
//!   so a shipped binary finds the libraries next to itself;
//! - development builds only (the `debug` profile; `LLAMACAGE_DEV_RPATH=1`
//!   is accepted there and refused with a build error for `release`) also
//!   get the build tree's library directory as an rpath and its backends
//!   directory as the compiled-in default (`LLAMACAGE_GGML_BACKENDS_DIR`).
//!   Release builds never embed a builder path.

use std::fs;
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

fn collect(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for e in entries.flatten() {
        let p = e.path();
        if p.is_dir() {
            collect(&p, out);
        } else {
            out.push(p);
        }
    }
}

/// Enabled Cargo features, lowercase and sorted (`CARGO_FEATURE_*`).
fn enabled_features() -> Vec<String> {
    let mut f: Vec<String> = std::env::vars()
        .filter_map(|(k, _)| {
            k.strip_prefix("CARGO_FEATURE_")
                .map(|n| n.to_ascii_lowercase().replace('_', "-"))
        })
        .collect();
    f.sort();
    f
}

fn main() {
    let root = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("manifest dir"));
    let mut files = Vec::new();
    collect(&root.join("src"), &mut files);
    collect(&root.join("assets"), &mut files);
    files.push(root.join("build.rs"));
    files.push(root.join("Cargo.toml"));
    let lock = root.join("Cargo.lock");
    let has_lock = lock.is_file();
    if has_lock {
        files.push(lock);
    }
    files.sort();

    let mut h = Sha256::new();
    let mut field = |label: &str, value: &[u8]| {
        h.update(label.as_bytes());
        h.update([0u8]);
        h.update((value.len() as u64).to_le_bytes());
        h.update(value);
    };
    field(
        "version",
        std::env::var("CARGO_PKG_VERSION")
            .unwrap_or_default()
            .as_bytes(),
    );
    field(
        "target",
        std::env::var("TARGET").unwrap_or_default().as_bytes(),
    );
    field(
        "profile",
        std::env::var("PROFILE").unwrap_or_default().as_bytes(),
    );
    field("features", enabled_features().join(",").as_bytes());
    for f in &files {
        let Ok(bytes) = fs::read(f) else {
            continue;
        };
        let rel = f.strip_prefix(&root).unwrap_or(f);
        // `/` separators on every host, so the hash does not depend on it.
        let rel = rel.to_string_lossy().replace('\\', "/");
        field(&rel, &bytes);
    }
    let digest = h.finalize();
    let hex: String = digest[..16].iter().map(|b| format!("{b:02x}")).collect();
    println!("cargo:rustc-env=LLAMACAGE_BUILD_HASH={hex}");

    println!("cargo:rerun-if-env-changed=DEP_LLAMA_BACKENDS_DIR");
    println!("cargo:rerun-if-env-changed=LLAMACAGE_DEV_RPATH");
    let dispatch = std::env::var_os("CARGO_FEATURE_CPU_DISPATCH").is_some();
    let release = std::env::var("PROFILE").as_deref() == Ok("release");
    let dev_rpath = std::env::var("LLAMACAGE_DEV_RPATH").as_deref() == Ok("1");
    // A release build must never embed a builder path, whatever the
    // environment says.
    assert!(
        !(release && dev_rpath),
        "LLAMACAGE_DEV_RPATH=1 is refused for release builds: it would embed the build tree path into the binaries"
    );
    let dev = !release;
    if dispatch {
        let origin = match std::env::var("CARGO_CFG_TARGET_OS").as_deref() {
            Ok("linux") => Some("$ORIGIN"),
            Ok("macos") => Some("@loader_path"),
            _ => None,
        };
        if let Some(origin) = origin {
            println!("cargo:rustc-link-arg=-Wl,-rpath,{origin}");
        }
        // `llama-cpp-sys-2 =0.1.161` exports its build's backends directory
        // (`links = "llama"`) and hard-links only the unversioned
        // `libllama.so` symlink into the target directory (it dangles), so
        // development and test binaries also need the sys build's own `lib`
        // directory. Never in release: that would bake a builder path.
        if dev && let Ok(dir) = std::env::var("DEP_LLAMA_BACKENDS_DIR") {
            println!("cargo:rustc-env=LLAMACAGE_GGML_BACKENDS_DIR={dir}");
            if let Some(out) = PathBuf::from(&dir).parent() {
                if origin.is_some() {
                    for lib in ["lib", "lib64"] {
                        let lib = out.join(lib);
                        if lib.is_dir() {
                            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib.display());
                        }
                    }
                } else if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows")
                    && let Ok(my_out) = std::env::var("OUT_DIR")
                    && let Some(profile_dir) = PathBuf::from(my_out).ancestors().nth(3)
                {
                    // Windows has no rpath, and the AppContainer worker clears
                    // PATH. Copy the core shared DLLs next to both profile
                    // binaries and deps/ test binaries for dev builds.
                    let deps_dir = profile_dir.join("deps");
                    let _ = fs::create_dir_all(&deps_dir);
                    for src_dir in [out.join("bin"), out.join("lib"), profile_dir.to_path_buf()] {
                        let Ok(entries) = fs::read_dir(&src_dir) else {
                            continue;
                        };
                        for entry in entries.flatten() {
                            let path = entry.path();
                            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                                continue;
                            };
                            let lower = name.to_ascii_lowercase();
                            if !lower.ends_with(".dll")
                                || !(lower == "llama.dll"
                                    || (lower.starts_with("ggml")
                                        && !lower.starts_with("ggml-cpu")))
                            {
                                continue;
                            }
                            for dst_dir in [profile_dir, deps_dir.as_path()] {
                                if src_dir == dst_dir {
                                    continue;
                                }
                                let _ = fs::copy(&path, dst_dir.join(name));
                            }
                        }
                    }
                }
            }
        }
    }
    println!("cargo:rerun-if-changed=src");
    println!("cargo:rerun-if-changed=assets");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=Cargo.toml");
    // Only an existing file: a missing one would rerun this script on
    // every build.
    if has_lock {
        println!("cargo:rerun-if-changed=Cargo.lock");
    }
}
