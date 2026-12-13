# llamacage

`llamacage` is an embedded Rust inference engine for the text-only Gemma 4 QAT models. It links `llama.cpp` directly (no `llama-server`), constrains tool calls with `llguidance` at the token level, and can run the whole native engine in an OS-sandboxed worker process with crash-safe GPU fallback.

- **Embedded `llama.cpp`:** one engine thread owns the model and context; requests stream over bounded, non-blocking channels.
- **Constrained tool calling:** Gemma 4's native tool-call syntax is enforced by a Lark grammar, so every emitted call parses and type-checks against your `ToolSpec`s.
- **Sandboxed worker:** `SubprocessBackend` runs the same engine in a self-exec child under Landlock and seccomp (Linux), Seatbelt (macOS), or an AppContainer and Job Object (Windows), with no network and read access to the model file only.
- **Crash-safe GPU fallback:** GPU drivers are only touched inside a sandboxed canary worker; crashes, hangs, and wrong answers persist a per-device marker and fall back to the CPU.

| Tier | Model | Context | Selected when |
| :--- | :--- | ---: | :--- |
| `E2B` (default) | `google/gemma-4-E2B-it-qat-q4_0-gguf` | 4096 | total RAM `>= 7 GiB` and available RAM `>= 4.5 GiB` |
| `E4B` | `google/gemma-4-E4B-it-qat-q4_0-gguf` | 8192 | total RAM `>= 15 GiB`, available RAM `>= 7.5 GiB`, and `>= 6` physical cores |

Below the `E2B` threshold, selection fails with `EngineError::InsufficientMemory`. Repositories, revisions, sizes, and SHA-256 digests are pinned in `src/manifest.rs`.

## Use

```rust
use llamacage::{backend_llama::LlamaBackend, hw, manifest, EngineConfig, GenerateRequest, InferenceBackend};

let facts = hw::probe()?;
let profile = hw::select_profile(&facts, Default::default(), Default::default())?;
let m = manifest::manifest_for(profile.tier);
let report = llamacage::download::ensure_model(m, &models_dir, &mut Default::default())?;
let mut config = EngineConfig::from_profile(&profile, report.path, m.sha256, SYSTEM_PROMPT, tools);
let engine = LlamaBackend::start(config)?;
for event in engine.generate_stream(GenerateRequest::user("Which notes mention the release?", 256))? {
    println!("{:?}", event?);
}
```

To run the engine in a sandboxed child instead, call `llamacage::worker::maybe_run_worker()` first thing in `main` and start `worker::SubprocessBackend::start(config, Default::default())`. `generate_stream` never blocks: a full request queue returns `EngineError::Busy` (code `busy`).

## Layout

| Path | Role |
| :--- | :--- |
| `src/lib.rs` | `InferenceBackend`, `EngineConfig`, typed `EngineError`, request and stream types. |
| `src/hw.rs` | RAM and core probing, tier selection, thread counts, CPU baseline check. |
| `src/gpu.rs` | Crash-safe GPU selection: probe lock, sentinel and strikes, `bad_gpu` and `good_gpu` markers, `resolve_compute`. |
| `src/manifest.rs` | Pinned model repositories, revisions, sizes, SHA-256. |
| `src/download.rs` | Resumable, pinned, HTTPS-only download with verification and quarantine. |
| `src/template.rs` | Gemma 4 template rendering into trusted scaffold and untrusted text; replayed tool-call validation. |
| `src/grammar.rs` | `ToolSpec` to Lark grammar, strict tool-call parser, lazy grammar gate. |
| `src/session.rs` | Thinking mode, prefix snapshots, KV reuse, turn-boundary eviction. |
| `src/backend_llama.rs` | `llama.cpp` FFI, engine thread, `llguidance` masking. Unsafe allowed. |
| `src/worker.rs` | Worker protocol, Linux sandbox, `SubprocessBackend`, `SubprocessGpuProber`. Unsafe allowed. |
| `src/worker/sbpl.rs` | macOS Seatbelt profile builder (pure, tested on every OS). |
| `src/worker/macos.rs` | macOS `sandbox_init` hook and self-tests. |
| `src/worker/windows.rs` | Windows AppContainer, Job Object, ACL grants, mitigation policies. |
| `src/worker/winsec.rs` | Windows DACL evaluation and mitigation read-back checks (pure, tested on every OS). |
| `src/bin/llamacage_worker_test.rs` | Mock and real worker binary for the test suites (`test-worker` feature only). |
| `tests/` | Worker IPC, GPU canary, grammar, template golden, and real-model end-to-end suites. |
| `assets/gemma4_chat_template.jinja` | Vendored Gemma 4 chat template (see Provenance). |

`src/lib.rs` is `#![deny(unsafe_code)]` and every pure module is `#![forbid(unsafe_code)]`. Every `unsafe` block carries a `// SAFETY:` comment, enforced by `clippy::undocumented_unsafe_blocks = "deny"`.

## Build

Prerequisites: Rust with edition 2024, CMake, a C and C++ compiler, and `libclang` (for `bindgen`).

```sh
cargo build --release --locked
```

| Feature | Default | What it does |
| :--- | :--- | :--- |
| `cpu` | yes | Portable static CPU build. Needs no GPU SDK. |
| `cpu-dispatch` | no | Builds every `libggml-cpu-*` variant and loads the best one at runtime (see CPU dispatch). |
| `vulkan` | no | Vulkan backend (Linux, Windows). Needs the Vulkan headers, loader, and `glslc`. |
| `metal` | no | Metal backend (macOS). Needs Xcode. |
| `test-worker` | no | Builds the `llamacage_worker_test` binary. Enabled automatically for `cargo test`. |

GPU features only compile a backend in; offload happens only after the GPU canary passes. `LLAMACAGE_BUILD_HASH`, checked in the worker handshake, covers the sources, manifests, lockfile, assets, features, and target, so a worker from another build is refused. Linux builds support `x86_64` and `aarch64` only (the seccomp filter is per architecture).

Release artifacts are built without builder paths (CI verifies it):

```sh
RUSTFLAGS="--remap-path-prefix=$HOME=~ --remap-path-prefix=$PWD=." cargo build --release --locked
strings target/release/libllamacage.rlib | grep -cE '(/home/|/Users/)'   # 0
```

### CPU requirements

| Target | Default build (`cpu`) | `cpu-dispatch` |
| :--- | :--- | :--- |
| `x86_64` Linux, Windows, macOS | x86-64-v3: `AVX2`, `FMA`, `F16C`, `BMI2` (Intel Haswell, AMD Excavator, or newer) | any x86-64; up to AVX-VNNI, AVX-512, and AMX at load time |
| `aarch64` Linux | ARMv8.0-A | ARMv8.0 to ARMv9.2 variants |
| `aarch64` macOS | Apple silicon | not needed |

The crate never builds with `-C target-cpu=native` (`GGML_NATIVE=OFF`). `hw::check_cpu_baseline` runs before any `ggml` code and returns `EngineError::Unsupported` on an older CPU instead of crashing with `SIGILL`.

### CPU dispatch

`cpu-dispatch` turns `libllama` and `libggml*` into shared libraries. A host ships this layout:

```text
<exe dir>/                                   host executable (and worker, when it is the same binary)
<exe dir>/libllama*, libggml*, libggml-base* Linux and macOS ($ORIGIN or @loader_path rpath)
<exe dir>/llama.dll, ggml.dll, ggml-base.dll Windows
<exe dir>/ggml-backends/                     CPU variants only (libggml-cpu-*.so, ggml-cpu-*.dll)
```

- `EngineConfig::backend_dir` names the variants directory: absolute, existing, and not world-writable. `None` means `<exe dir>/ggml-backends` in release builds.
- `ggml-backends` is the only directory the worker sandbox may read and map executable; a `backend_dir` that is the worker's own directory or an ancestor is refused. Only debug builds embed the `llama-cpp-sys-2` build tree as rpath and default directory.

### Threads and batching

| Setting | Default | Why |
| :--- | :--- | :--- |
| `n_threads` (decode) | physical cores minus one (P-cores on Apple silicon) | decode is memory bound |
| `n_threads_batch` (prefill) | every physical core | prefill is compute bound |
| `n_batch`, `n_ubatch` | 1024 | +8% prefill over 512 on a 3.7K-token prompt |
| `swa_full` | `false` | the KV cache is never rewound, so sliding-window layers keep only the window plus one micro-batch |

Invalid sizes (`n_ctx == 0`, `n_batch > n_ctx`, `n_ubatch > n_batch`, values beyond `i32`, a context above the model's training context) are `EngineError::InvalidConfig`. `tests/prefill_bench.rs` benchmarks other settings.

## GPU offload (opt-in, crash-safe)

The host process never initializes a GPU driver. With `ComputeMode::AutoGpu` and a `vulkan` or `metal` build, resolve the compute mode before starting the engine:

```rust
use llamacage::{gpu, hw, worker, ComputeMode};

let store = gpu::GpuMarkerStore::new(state_dir.join("gpu"));
let mut prober = worker::SubprocessGpuProber::new(config.clone(), worker::SubprocessOptions::default());
let decision = gpu::resolve_compute(ComputeMode::AutoGpu, hw::gpu_backend_name(), profile.tier, &store, &mut prober)?;
decision.apply(&mut config); // n_gpu_layers and gpu_device, or CPU only
let options = worker::SubprocessOptions {
    sandbox: worker::SandboxPolicy {
        gpu_access: decision.compute == ComputeMode::AutoGpu,
        gpu_cache_dir: Some(state_dir.join("metal-cache")), // macOS only; created by the host
        ..Default::default()
    },
    ..Default::default()
};
let engine = worker::SubprocessBackend::start(config, options)?;
```

1. A lock file serializes probes across host instances. Device enumeration runs in a sandboxed worker; software renderers are rejected, and discrete GPUs are tried before integrated ones.
2. The canary loads the model with every layer on the device and runs one greedy request. Model hashing, model loading, and the answer each get their own deadline (default 120 s).
3. A crash or timeout after the worker verified the model file, or a wrong answer, persists `bad_gpu-<fingerprint>.<tier>.json` and falls back to the CPU. Launch, sandbox, checksum, and I/O errors persist nothing.
4. A host that died mid-probe, or a canary killed by an unsolicited `SIGKILL` (typically the out-of-memory killer), is a strike: the first falls back to the CPU, the second consecutive one marks the device bad, and a pass clears it.
5. A pass writes a `good_gpu` marker for this build, so later starts skip the canary. Markers are per model tier, and every decision carries a machine-readable `GpuDecisionReason`. CPU-only workers set `VK_LOADER_DRIVERS_DISABLE=*`, so no Vulkan driver is ever loaded.

## Design

**Prompt assembly.** The template is rendered with untrusted text (user messages, tool results, model history, tool-call string arguments) replaced by sentinels and then split into trusted scaffold and untrusted segments. Untrusted text is tokenized without special-token parsing, cut inside every special token string first (Gemma 4 marks several structural tokens `USER_DEFINED`, which `llama.cpp` matches regardless), capped at 1 MiB per segment, and asserted to contain no special token. Trusted inputs may not contain markup or special-token text, and replayed tool calls must match the configured tools exactly (`EngineError::InvalidRequest` otherwise).

**Constrained tool calls.** Calls use Gemma 4's native syntax, `<|tool_call>call:FUNC{key:<|"|>value<|"|>,n:42}<tool_call|>`, with sorted keys and typed values (string, integer, number, boolean, enum). `ToolChoice::Auto` activates the grammar when the model opens a call, `Required` constrains the whole answer, and with thinking enabled the grammar starts after the thought block. Outside the grammar, special tokens are an allowlist. Fast-forwarded tokens count against `max_tokens`; hitting it returns `EngineError::OutputTruncated`.

**Prefix snapshots.** Gemma 4 uses sliding-window attention, so the KV cache is never shifted. The system and tool prefix is prefilled once per thinking mode and snapshotted; later prompts append to it or restore it and re-prefill whole retained turns.

**Model integrity.** The model file is SHA-256 verified through an open descriptor and loaded through that same open file. Every vocabulary query is bounds checked.

**Download.** `download::download_verified` returns an already-valid model without writing anything, so read-only model directories work. Otherwise it resumes into an exclusively locked, private `<file>.part` (concurrent repairs get `busy`), validates `Content-Range`, applies a 60 s idle timeout, re-hashes before the rename, and moves a corrupt final file aside to `<file>.corrupt`.

### Worker protocol and sandbox

Frames are a little-endian `u32` length plus UTF-8 JSON (protocol version 5). The worker sends `Hello` (build hash and protocol version), then `Sandboxed` with its sandbox report before any model or driver code runs, `ModelVerified` right before native model loading, and `Ready`. The parent refuses any mismatch or weaker-than-requested report. The worker starts with a cleared environment, closes inherited descriptors, keeps its protocol stream away from native `printf` output, and exits on end of stdin or parent death.

| | Linux | macOS | Windows |
| :--- | :--- | :--- | :--- |
| Mechanism | Landlock (ABI 4+) and seccomp with `TSYNC` | `sandbox_init` with a deny-default SBPL profile | AppContainer (zero capabilities) and a Job Object |
| Network | denied (Landlock TCP rules, every socket family refused) | `(deny network*)`, self-tested | no network capability, self-tested |
| Filesystem | the model file (plus `ggml-backends`) | the model file, system libraries, and a few device files | system directories plus explicit ACL grants for the program and model |
| Processes | threads only; no fork or exec | no fork or exec | one active process per job |
| Orphan exit | `PR_SET_PDEATHSIG` and stdin EOF | `kqueue` parent watchdog and stdin EOF | kill-on-job-close and stdin EOF |

The Linux seccomp filter also refuses metadata writes that Landlock does not mediate, IPC and keyrings, namespaces, `bpf`, `ptrace` and cross-process memory access, `io_uring`, signals to other processes, and foreign syscall ABIs. The Windows launch runs suspended inside the job with process mitigation policies, which the worker reads back. Optional GPU access adds only the driver paths and devices each OS needs (on macOS, plus one host-created cache directory that must not overlap any read or system path).

`SandboxPolicy::default()` is strict and fails closed; `relaxed_for_development()` and `disabled_for_development()` are explicit opt-outs. A stalled worker can never block a caller: frames go through a bounded per-child writer, a cancelled request that does not finish in time gets its worker killed and respawned, and respawns back off and stop after 5 in 60 s.

## Test

```sh
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo deny --locked check
cargo test --locked
CARGO_TARGET_DIR=target/dispatch cargo test --release --locked --features cpu-dispatch
```

Real-model tests (the `llama_e2e` cases are ignored by default):

```sh
LLAMACAGE_TEST_GGUF=/path/to/gemma-4-E2B_q4_0-it.gguf cargo test --release --test template_golden --test grammar_conformance
LLAMACAGE_TEST_GGUF=/path/to/gemma-4-E2B_q4_0-it.gguf cargo test --release --test llama_e2e -- --ignored --test-threads=1 --skip pinned_e2b
```

Template golden files in `tests/golden/` come from the reference Jinja2 renderer: `python3 -I tests/golden/generate.py`. CI (`.github/workflows/ci.yml`) runs lint, `cargo deny`, and the test suites on Linux (also with Vulkan), macOS (also with Metal), and Windows, with read-only permissions, SHA-pinned actions, and a release hygiene check.

## Provenance

`assets/gemma4_chat_template.jinja` is the verbatim `tokenizer.chat_template` of both pinned GGUFs (`google/gemma-4-E2B-it-qat-q4_0-gguf` at `675cff42a74c774d6cb76f76d8eacb49b48c9b93` and `google/gemma-4-E4B-it-qat-q4_0-gguf` at `4b4a2c1d584be7264f87aac328a1bc739ce81b6c`, `license: apache-2.0`), SHA-256 `0a2c8073c878ab1da004bee933a998606537bbb62016310352c7285c3f01c5b5`, kept byte-exact (license in `assets/gemma4_chat_template.jinja.license`). At load time the engine prefers the GGUF's own template and reports whether it matches.

## Security, contributing, and license

- Security policy and private reporting: [`SECURITY.md`](./SECURITY.md). Contribution guidelines: [`CONTRIBUTING.md`](./CONTRIBUTING.md).
- Third-party components keep their own licenses: [`THIRD-PARTY-NOTICES`](./THIRD-PARTY-NOTICES).
- Licensed under either of [Apache License, Version 2.0](./LICENSE-APACHE) or [MIT license](./LICENSE-MIT) at your option. Contact: `info@parnote.org`.
