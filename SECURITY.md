# Security Policy

## Reporting a Vulnerability

Please report security vulnerabilities responsibly to **`security@parnote.org`**.

Do not open public GitHub issues for unpatched sandbox escapes, memory-safety defects, prompt/template injection bypasses, or model-integrity vulnerabilities.

## Release & Commit Verification Key

Git commits and release tags are signed with a dedicated Ed25519 signing key (separate from the email encryption key):

- **Identity:** `Parnote <info@parnote.org>`
- **Key ID:** `B13E9086F3E37DA3`
- **Fingerprint:** `4EEEFC621BFC8E5EA6A7B8A8B13E9086F3E37DA3`

## Scope

- `src/worker.rs`, `src/worker/*`: cross-platform worker containment (Linux seccomp-BPF and Landlock, macOS Seatbelt and `kqueue` orphan guard, Windows AppContainer, Job Object, and process mitigations), IPC protocol framing, and supervision.
- `src/backend_llama.rs`: FFI boundary to `llama-cpp-sys-2`, vocabulary bounds, verified-descriptor model loading, and `cpu-dispatch` library loading.
- `src/template.rs`, `src/grammar.rs`: prompt assembly, untrusted markup splitting, replayed tool-call validation, and constrained grammar enforcement.
- `src/download.rs`, `src/gpu.rs`: SHA-256 pinned model downloads, resume/quarantine file handling, and crash-safe GPU canary markers.

## AI-Assisted Report Policy

AI-assisted security reports are accepted **only** when accompanied by:

1. A specific **commit SHA**.
2. Exact **`file:line`** references.
3. A **minimal, deterministic reproduction** (for example, a failing `cargo test` case or CLI invocation) showing expected vs. actual behavior.

Unverified static LLM output, generic scanner dumps, or speculative reports without a concrete reproduction will be closed (or moved to GitHub Discussions if there is a design question).

## Trust Boundary & Intentional Non-Issues

The following behaviors are intentional design boundaries and are **not** vulnerabilities:

- **Secret separation:** `SubprocessBackend` isolates native `llama.cpp`, `ggml`, and GPU driver code from the host application process, but private keys, credentials, and signing authority belong in a separate OS process (such as a dedicated signing daemon), never in the same address space as inference.
- **Best-effort vs. strict sandbox policies:** `SandboxPolicy::best_effort()` intentionally logs degraded containment when host OS primitives are unavailable (for example, older kernels lacking Landlock ABI 4). Callers requiring fail-closed containment must use `SandboxPolicy::strict()`.
- **Writable download directory for repairs:** `download::ensure_model` returns an already-valid model without touching the directory, so read-only preinstalled model directories work. Only a missing or corrupt model takes an exclusive lock on a sibling `.part` file to quarantine and download, which needs a writable directory.
- **Same-UID host compromise:** OS sandboxes (seccomp, Landlock, Seatbelt, AppContainer) harden against a compromised worker reading host files, opening network sockets, or spawning child processes, but do not defend against an attacker who already has arbitrary code execution as the host user outside the worker.
