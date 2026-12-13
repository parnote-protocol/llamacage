// SPDX-License-Identifier: MIT OR Apache-2.0

//! Test worker for `tests/worker_ipc.rs` and the subprocess end-to-end test.
//!
//! A model path of `mock://`, or any file named `mock.gguf`, selects a mock
//! engine whose behavior is driven by the last user message:
//!
//! - `echo:<text>`: stream `<text>` in small chunks, then `Done`.
//! - `pollute`: write garbage to stdout (fd 1) from Rust and from a child
//!   process, then answer `clean`.
//! - `slow`: emit `tick` every 20 ms until cancelled (cooperative).
//! - `flood`: emit events as fast as possible until cancelled.
//! - `flood-stubborn`: emit events forever, ignoring cancellation and a
//!   closed stream (only a kill stops it).
//! - `hang`: emit `started`, then ignore cancellation for 60 s.
//! - `probe` or `probe:<port>`: report which sockets, syscalls, and files the
//!   sandbox allows (with a port, also a TCP connect to a live listener of
//!   the parent on `127.0.0.1:<port>`), including `chmod`, `fork`,
//!   `memfd_create`, `shmget`, `keyctl`, the IPC, pidfd, and `memfd_secret`
//!   calls of `probe_ipc_and_pidfd_syscalls`, `kill` of the parent and of
//!   itself, and a thread spawn.
//! - `env`: report the environment variable names the worker received.
//! - `fds`: report the open descriptor numbers below 64.
//! - `crash`: abort the process.
//!
//! GPU canary modes (any `mock://` path; see `llamacage::gpu`):
//!
//! | Model path | Device list | Canary |
//! | :--- | :--- | :--- |
//! | `mock://gpu` | one discrete GPU | answers `Ready.` |
//! | `mock://gpu-crash` | one discrete GPU | aborts while loading with offload |
//! | `mock://gpu-hang` | one discrete GPU | never answers |
//! | `mock://gpu-garbage` | one discrete GPU | answers garbage |
//! | `mock://gpu-crash-before-verify` | one discrete GPU | aborts while hashing the model |
//! | `mock://gpu-hang-before-verify` | one discrete GPU | hashes the model for 60 s |
//! | `mock://gpu-sigkill` | one discrete GPU | killed by `SIGKILL` while loading |
//! | `mock://gpu-sigkill-generate` | one discrete GPU | killed by `SIGKILL` while answering |
//! | `mock://lavapipe` | `llvmpipe` only | not reached |
//! | `mock://gpu-enum-crash` | aborts during enumeration | not reached |
//!
//! Every mock engine sends `ModelVerified` before it starts (after the
//! `before-verify` modes).
//!
//! Any other model path runs the real `libllama` engine.

#![forbid(unsafe_code)]

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use llamacage::backend_llama::LlamaBackend;
use llamacage::gpu::{CANARY_PROMPT, GpuDevice, GpuDeviceType};
use llamacage::worker::{ModelVerified, list_devices_with_llama, run_stdio_worker_with_hooks};
use llamacage::{
    CancelHandle, EngineError, EventSink, FinishReason, GenerateRequest, GenerationStream,
    InferenceBackend, StreamEvent, ToolSpec, Usage, stream_channel,
};
use serde_json::{Value, json};

struct MockBackend {
    model_path: PathBuf,
}

fn errno_of(r: std::io::Result<()>) -> Value {
    match r {
        Ok(()) => json!("ok"),
        Err(e) => json!(
            e.raw_os_error()
                .map_or_else(|| e.to_string(), |c| format!("errno{c}"))
        ),
    }
}

fn probe(model_path: &Path, port: Option<u16>) -> String {
    let mut out = serde_json::Map::new();
    if let Some(port) = port {
        let live = std::net::TcpStream::connect_timeout(
            &std::net::SocketAddr::from(([127, 0, 0, 1], port)),
            Duration::from_millis(500),
        );
        out.insert("tcp_listener".into(), errno_of(live.map(|_| ())));
    }
    let tcp4 = std::net::TcpStream::connect_timeout(
        &"127.0.0.1:9".parse().expect("addr"),
        Duration::from_millis(200),
    );
    out.insert("tcp4".into(), errno_of(tcp4.map(|_| ())));
    let udp6 = std::net::UdpSocket::bind("[::1]:0");
    out.insert("udp6".into(), errno_of(udp6.map(|_| ())));
    #[cfg(unix)]
    {
        use llamacage::worker::{probe_socket, probe_socketpair};
        let unix = std::os::unix::net::UnixDatagram::unbound();
        out.insert("unix".into(), errno_of(unix.map(|_| ())));
        out.insert("unix_stream".into(), errno_of(probe_socket(1, 1)));
        out.insert("socketpair".into(), errno_of(probe_socketpair()));
        out.insert("netlink".into(), errno_of(probe_socket(16, 3)));
        out.insert("packet".into(), errno_of(probe_socket(17, 3)));
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    out.insert(
        "x32_socket".into(),
        errno_of(llamacage::worker::probe_x32_socket()),
    );
    #[cfg(target_os = "linux")]
    {
        use llamacage::worker::{probe_disarm_pdeathsig, probe_keyctl, probe_memfd, probe_shmget};
        out.insert(
            "disarm_pdeathsig".into(),
            errno_of(probe_disarm_pdeathsig()),
        );
        out.insert("memfd_create".into(), errno_of(probe_memfd()));
        out.insert("shmget".into(), errno_of(probe_shmget()));
        out.insert("keyctl".into(), errno_of(probe_keyctl()));
        for (name, r) in llamacage::worker::probe_ipc_and_pidfd_syscalls() {
            out.insert(name.into(), errno_of(r));
        }
    }
    #[cfg(unix)]
    {
        use llamacage::worker::{parent_pid, probe_chmod, probe_fork, probe_kill};
        out.insert("fork".into(), errno_of(probe_fork()));
        out.insert("kill_parent".into(), errno_of(probe_kill(parent_pid())));
        let me = i32::try_from(std::process::id()).unwrap_or(-1);
        out.insert("kill_self".into(), errno_of(probe_kill(me)));
        if model_path.is_file() {
            out.insert("chmod_model".into(), errno_of(probe_chmod(model_path)));
        }
    }
    let thread = std::thread::Builder::new()
        .spawn(|| 7)
        .map(|h| h.join().unwrap_or(0));
    out.insert(
        "thread_spawn".into(),
        errno_of(thread.and_then(|v| {
            if v == 7 {
                Ok(())
            } else {
                Err(std::io::Error::other("thread failed"))
            }
        })),
    );
    out.insert(
        "exec_bin_echo".into(),
        errno_of(
            std::process::Command::new("/bin/echo")
                .stdout(std::process::Stdio::null())
                .status()
                .map(|_| ()),
        ),
    );
    out.insert(
        "read_etc_hostname".into(),
        errno_of(std::fs::read("/etc/hostname").map(|_| ())),
    );
    if model_path.is_file() {
        out.insert(
            "read_model".into(),
            errno_of(std::fs::read(model_path).map(|_| ())),
        );
        let dir = model_path.parent().unwrap_or(Path::new("/"));
        out.insert(
            "read_sibling".into(),
            errno_of(std::fs::read(dir.join("sibling.txt")).map(|_| ())),
        );
        out.insert(
            "list_model_dir".into(),
            errno_of(std::fs::read_dir(dir).map(|_| ())),
        );
    }
    Value::Object(out).to_string()
}

fn done(sink: EventSink) {
    sink.finish(Ok(StreamEvent::Done {
        finish: FinishReason::Stop,
        usage: Usage::default(),
    }));
}

fn text(sink: &EventSink, s: &str) -> bool {
    sink.send(StreamEvent::Text {
        delta: s.to_owned(),
    })
    .is_ok()
}

fn run_mock(prompt: &str, model_path: &Path, flag: &AtomicBool, sink: EventSink) {
    if prompt == CANARY_PROMPT {
        match model_path.to_str() {
            Some("mock://gpu-hang") => std::thread::sleep(Duration::from_secs(60)),
            #[cfg(unix)]
            Some("mock://gpu-sigkill-generate") => llamacage::worker::raise_sigkill(),
            Some("mock://gpu-garbage") => {
                text(&sink, "\u{fffd}<pad><pad>");
            }
            _ => {
                text(&sink, "Ready.");
            }
        }
        done(sink);
    } else if let Some(rest) = prompt.strip_prefix("echo:") {
        for chunk in rest.as_bytes().chunks(3) {
            if !text(&sink, &String::from_utf8_lossy(chunk)) {
                return;
            }
        }
        done(sink);
    } else if prompt == "pollute" {
        println!("GARBAGE-FROM-PRINTLN \u{1}\u{2}\u{3}");
        let _ = std::io::stdout().write_all(b"\x00\x00\x00\x10GARBAGE-RAW-FD1\n");
        let _ = std::io::stdout().flush();
        let _ = std::process::Command::new("/bin/echo")
            .arg("GARBAGE-FROM-CHILD-PROCESS")
            .status();
        text(&sink, "clean");
        done(sink);
    } else if prompt == "slow" || prompt == "flood" {
        let pause = if prompt == "slow" {
            Duration::from_millis(20)
        } else {
            Duration::from_micros(50)
        };
        loop {
            if flag.load(Ordering::Relaxed) {
                sink.finish(Err(EngineError::Cancelled));
                return;
            }
            if !text(&sink, "tick") {
                // The worker-side stream ended (dropped or overflowed).
                return;
            }
            std::thread::sleep(pause);
        }
    } else if prompt == "flood-stubborn" {
        let t0 = std::time::Instant::now();
        while t0.elapsed() < Duration::from_secs(60) {
            let _ = text(&sink, "tick");
            std::thread::sleep(Duration::from_micros(200));
        }
        done(sink);
    } else if prompt == "hang" {
        text(&sink, "started");
        std::thread::sleep(Duration::from_secs(60));
        done(sink);
    } else if prompt == "probe" || prompt.starts_with("probe:") {
        let port = prompt.strip_prefix("probe:").and_then(|p| p.parse().ok());
        text(&sink, &probe(model_path, port));
        done(sink);
    } else if prompt == "env" {
        let names: Vec<String> = std::env::vars_os()
            .map(|(k, _)| k.to_string_lossy().into_owned())
            .collect();
        text(&sink, &json!(names).to_string());
        done(sink);
    } else if prompt == "fds" {
        #[cfg(unix)]
        let fds = llamacage::worker::open_fds(64);
        #[cfg(not(unix))]
        let fds: Vec<i32> = Vec::new();
        text(&sink, &json!(fds).to_string());
        done(sink);
    } else if prompt == "crash" {
        std::process::abort();
    } else {
        sink.finish(Err(EngineError::InvalidRequest {
            message: format!("unknown mock command {prompt:?}"),
        }));
    }
}

impl InferenceBackend for MockBackend {
    fn generate_stream(&self, request: GenerateRequest) -> Result<GenerationStream, EngineError> {
        let prompt = request.last_user_text().unwrap_or_default().to_owned();
        let flag = Arc::new(AtomicBool::new(false));
        let f = flag.clone();
        let (sink, stream) = stream_channel(
            0,
            64,
            CancelHandle::new(move || flag.store(true, Ordering::Relaxed)),
        );
        let model_path = self.model_path.clone();
        std::thread::spawn(move || run_mock(&prompt, &model_path, &f, sink));
        Ok(stream)
    }

    fn cancel_handle(&self) -> CancelHandle {
        CancelHandle::new(|| {})
    }

    fn tools(&self) -> &[ToolSpec] {
        &[]
    }
}

fn is_mock(path: &Path) -> bool {
    path.to_str().is_some_and(|p| p.starts_with("mock://"))
        || path.file_name().is_some_and(|n| n == "mock.gguf")
}

fn mock_gpu(description: &str) -> GpuDevice {
    GpuDevice {
        backend: "Vulkan".into(),
        name: "Vulkan0".into(),
        description: description.into(),
        device_type: GpuDeviceType::Gpu,
        memory_total_bytes: 8 << 30,
    }
}

/// The mock engine factory: the GPU modes fail before or after the model
/// is verified, the way a slow disk, a driver, or the host would.
fn mock_factory(
    config: llamacage::EngineConfig,
    verified: ModelVerified,
) -> Result<Box<dyn InferenceBackend>, EngineError> {
    let offload = config.n_gpu_layers > 0;
    let mode = config.model_path.to_str().unwrap_or_default().to_owned();
    if offload && mode == "mock://gpu-crash-before-verify" {
        // A crash while hashing the model file: not a GPU verdict.
        std::process::abort();
    }
    if offload && mode == "mock://gpu-hang-before-verify" {
        // A cold-disk hash that outlives the canary deadline.
        std::thread::sleep(Duration::from_secs(60));
    }
    verified.notify();
    if offload && mode == "mock://gpu-crash" {
        // A driver crash while loading weights onto the GPU.
        std::process::abort();
    }
    #[cfg(unix)]
    if offload && mode == "mock://gpu-sigkill" {
        // The host out-of-memory killer during the load.
        llamacage::worker::raise_sigkill();
    }
    Ok(Box::new(MockBackend {
        model_path: config.model_path,
    }))
}

fn main() -> ExitCode {
    run_stdio_worker_with_hooks(
        |config, verified| {
            if is_mock(&config.model_path) {
                mock_factory(config, verified)
            } else {
                LlamaBackend::start_notifying(config, move || verified.notify())
                    .map(|b| Box::new(b) as Box<dyn InferenceBackend>)
            }
        },
        |config| {
            if !is_mock(&config.model_path) {
                return list_devices_with_llama(config);
            }
            Ok(match config.model_path.to_str().unwrap_or_default() {
                "mock://gpu"
                | "mock://gpu-crash"
                | "mock://gpu-hang"
                | "mock://gpu-garbage"
                | "mock://gpu-crash-before-verify"
                | "mock://gpu-hang-before-verify"
                | "mock://gpu-sigkill"
                | "mock://gpu-sigkill-generate" => vec![mock_gpu("Mock Discrete GPU")],
                "mock://lavapipe" => vec![mock_gpu("llvmpipe (LLVM 19.1.7, 256 bits)")],
                "mock://gpu-enum-crash" => std::process::abort(),
                _ => Vec::new(),
            })
        },
    )
}
