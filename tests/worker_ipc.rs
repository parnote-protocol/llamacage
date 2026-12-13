// SPDX-License-Identifier: MIT OR Apache-2.0

//! Worker protocol tests against the `llamacage_worker_test` binary running
//! its mock engine (`model_path = "mock://"`).

use std::io::Cursor;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use llamacage::worker::{
    self, BUILD_HASH, FromWorker, MAX_FRAME_BYTES, PARENT_PID_ENV, PROTOCOL_VERSION, SandboxPolicy,
    SubprocessBackend, SubprocessOptions, ToWorker, WORKER_FLAG, WorkerProgram,
};
use llamacage::{
    Completion, EngineConfig, EngineError, FlashAttention, GenerateRequest, GenerationStream,
    InferenceBackend, StreamEvent, TemplateSource,
};

mod support;

const BIN: &str = env!("CARGO_BIN_EXE_llamacage_worker_test");

/// The worker binary, with the release `cpu-dispatch` runtime staged.
fn bin() -> &'static str {
    support::stage_dispatch_runtime(std::path::Path::new(BIN));
    BIN
}

fn mock_config() -> EngineConfig {
    support::stage_dispatch_runtime(std::path::Path::new(BIN));
    EngineConfig {
        model_path: PathBuf::from("mock://"),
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
        stream_capacity: 1024,
    }
}

fn opts() -> SubprocessOptions {
    SubprocessOptions {
        program: WorkerProgram::Path(PathBuf::from(bin())),
        cancel_timeout: Duration::from_millis(500),
        ..SubprocessOptions::default()
    }
}

/// Policy for tests that spawn the worker binary directly with `Command`.
/// On Unix the worker sandboxes itself, so the strict default applies. On
/// Windows the containment (AppContainer, Job Object, creation-time
/// mitigations) is set up by the parent's own launcher, which a direct
/// spawn bypasses: the sandbox is disabled there instead of half applied.
fn direct_spawn_policy() -> SandboxPolicy {
    if cfg!(windows) {
        SandboxPolicy::disabled_for_development()
    } else {
        SandboxPolicy::default()
    }
}

fn req(prompt: &str) -> GenerateRequest {
    GenerateRequest::user(prompt, 64)
}

fn collect(stream: GenerationStream, limit: Duration) -> Result<Completion, EngineError> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(stream.collect_all());
    });
    rx.recv_timeout(limit)
        .expect("stream did not finish in time")
}

#[test]
fn frames_round_trip_and_reject_garbage() {
    let mut buf = Vec::new();
    let msg = ToWorker::Cancel { request_id: 7 };
    worker::write_frame(&mut buf, &msg).unwrap();
    let len = u32::from_le_bytes(buf[..4].try_into().unwrap());
    assert_eq!(len as usize, buf.len() - 4);
    let back: ToWorker = worker::read_frame(&mut Cursor::new(&buf)).unwrap().unwrap();
    assert_eq!(back, msg);

    // Clean EOF at a frame boundary.
    let none: Option<ToWorker> = worker::read_frame(&mut Cursor::new(Vec::<u8>::new())).unwrap();
    assert!(none.is_none());
    // Truncated header and body.
    assert!(worker::read_frame::<_, ToWorker>(&mut Cursor::new(vec![1u8, 0])).is_err());
    assert!(worker::read_frame::<_, ToWorker>(&mut Cursor::new(&buf[..buf.len() - 1])).is_err());
    // Oversized length is refused before allocating.
    let mut big = (MAX_FRAME_BYTES + 1).to_le_bytes().to_vec();
    big.extend_from_slice(b"{}");
    assert!(matches!(
        worker::read_frame::<_, ToWorker>(&mut Cursor::new(big)),
        Err(EngineError::WorkerProtocol { .. })
    ));
    // Invalid UTF-8 and invalid JSON.
    let mut bad = 2u32.to_le_bytes().to_vec();
    bad.extend_from_slice(&[0xff, 0xfe]);
    assert!(worker::read_frame::<_, ToWorker>(&mut Cursor::new(bad)).is_err());
    let mut bad = 2u32.to_le_bytes().to_vec();
    bad.extend_from_slice(b"{]");
    assert!(worker::read_frame::<_, ToWorker>(&mut Cursor::new(bad)).is_err());
}

#[test]
fn raw_handshake_stream_and_stdin_eof_exit() {
    let mut child = Command::new(bin())
        .arg(WORKER_FLAG)
        .env(PARENT_PID_ENV, std::process::id().to_string())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = child.stdout.take().unwrap();

    match worker::read_frame::<_, FromWorker>(&mut stdout)
        .unwrap()
        .unwrap()
    {
        FromWorker::Hello {
            build_hash,
            protocol_version,
            pid,
        } => {
            assert_eq!(build_hash, BUILD_HASH);
            assert_eq!(protocol_version, PROTOCOL_VERSION);
            assert_eq!(pid, child.id());
        }
        other => panic!("expected hello, got {other:?}"),
    }
    worker::write_frame(
        &mut stdin,
        &ToWorker::Init {
            config: mock_config(),
            sandbox: direct_spawn_policy(),
        },
    )
    .unwrap();
    // Protocol 5: the verified sandbox report comes before any engine code,
    // and `ModelVerified` before native model loading.
    let FromWorker::Sandboxed { sandbox: early } =
        worker::read_frame(&mut stdout).unwrap().unwrap()
    else {
        panic!("expected sandboxed");
    };
    let verified: FromWorker = worker::read_frame(&mut stdout).unwrap().unwrap();
    assert_eq!(verified, FromWorker::ModelVerified);
    let FromWorker::Ready { sandbox } = worker::read_frame(&mut stdout).unwrap().unwrap() else {
        panic!("expected ready");
    };
    assert_eq!(early, sandbox);
    eprintln!("sandbox: {sandbox:?}");
    #[cfg(target_os = "linux")]
    {
        assert!(sandbox.pdeathsig);
        assert!(sandbox.seccomp_filter);
        assert!(sandbox.inherited_fds_closed);
        assert!(sandbox.is_fully_enforced());
        assert_eq!(sandbox.threads_at_sandbox, 1);
        assert!(sandbox.landlock_abi >= worker::MIN_STRICT_LANDLOCK_ABI);
    }

    worker::write_frame(
        &mut stdin,
        &ToWorker::Generate {
            request_id: 42,
            request: req("echo:hola mundo, señor, 日本語 <|tool_call>"),
        },
    )
    .unwrap();
    let mut text = String::new();
    loop {
        match worker::read_frame::<_, FromWorker>(&mut stdout)
            .unwrap()
            .unwrap()
        {
            FromWorker::Event {
                request_id,
                event: StreamEvent::Text { delta },
            } => {
                assert_eq!(request_id, 42);
                text.push_str(&delta);
            }
            FromWorker::Event {
                event: StreamEvent::Done { .. },
                ..
            } => break,
            other => panic!("unexpected {other:?}"),
        }
    }
    assert!(text.starts_with("hola mundo"));

    // Closing stdin must make the worker exit promptly, on every OS.
    drop(stdin);
    let t0 = Instant::now();
    loop {
        if let Some(status) = child.try_wait().unwrap() {
            assert!(status.success(), "{status}");
            break;
        }
        assert!(
            t0.elapsed() < Duration::from_secs(5),
            "worker did not exit on stdin EOF"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn stdin_eof_before_init_exits() {
    let mut child = Command::new(bin())
        .arg(WORKER_FLAG)
        .env(PARENT_PID_ENV, std::process::id().to_string())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut stdout = child.stdout.take().unwrap();
    let hello: FromWorker = worker::read_frame(&mut stdout).unwrap().unwrap();
    assert!(matches!(hello, FromWorker::Hello { .. }));
    drop(child.stdin.take());
    let status = child.wait().unwrap();
    assert!(status.success());
}

#[cfg(target_os = "linux")]
#[test]
fn stale_parent_pid_exits_without_hello() {
    let out = Command::new(bin())
        .arg(WORKER_FLAG)
        .env(PARENT_PID_ENV, "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(71));
    assert!(out.stdout.is_empty());
}

#[cfg(unix)]
#[test]
fn stdout_pollution_never_reaches_the_protocol() {
    // Unsandboxed so the mock can also spawn a child process that inherits
    // fd 1 (the sandbox denies execve, see the sandbox test).
    let o = SubprocessOptions {
        sandbox: SandboxPolicy::disabled_for_development(),
        ..opts()
    };
    let b = SubprocessBackend::start(mock_config(), o).unwrap();
    let c = collect(
        b.generate_stream(req("pollute")).unwrap(),
        Duration::from_secs(10),
    )
    .unwrap();
    assert_eq!(c.text, "clean");
    // The garbage went to stderr, which the parent drains.
    let t0 = Instant::now();
    loop {
        let tail = b.stderr_tail().join("\n");
        if tail.contains("GARBAGE-FROM-PRINTLN")
            && tail.contains("GARBAGE-RAW-FD1")
            && tail.contains("GARBAGE-FROM-CHILD-PROCESS")
        {
            break;
        }
        assert!(t0.elapsed() < Duration::from_secs(5), "stderr tail: {tail}");
        std::thread::sleep(Duration::from_millis(20));
    }
    // And the protocol is still healthy.
    let c = collect(
        b.generate_stream(req("echo:ok")).unwrap(),
        Duration::from_secs(10),
    )
    .unwrap();
    assert_eq!(c.text, "ok");
}

#[test]
fn cooperative_cancel_keeps_the_worker() {
    let b = SubprocessBackend::start(mock_config(), opts()).unwrap();
    let inc = b.incarnation();
    let mut s = b.generate_stream(req("slow")).unwrap();
    for _ in 0..3 {
        assert!(matches!(s.next(), Some(Ok(StreamEvent::Text { .. }))));
    }
    let t0 = Instant::now();
    s.cancel();
    let err = loop {
        match s.next() {
            Some(Ok(StreamEvent::Text { .. })) => {}
            Some(Err(e)) => break e,
            other => panic!("unexpected {other:?}"),
        }
    };
    assert_eq!(err, EngineError::Cancelled);
    assert!(
        t0.elapsed() < Duration::from_millis(400),
        "{:?}",
        t0.elapsed()
    );
    std::thread::sleep(Duration::from_millis(700));
    assert_eq!(b.incarnation(), inc, "cooperative cancel must not respawn");
    let c = collect(
        b.generate_stream(req("echo:again")).unwrap(),
        Duration::from_secs(10),
    )
    .unwrap();
    assert_eq!(c.text, "again");
}

#[test]
fn cancel_timeout_kills_and_respawns() {
    let b = SubprocessBackend::start(mock_config(), opts()).unwrap();
    let inc = b.incarnation();
    let pid = b.child_pid();
    let mut s = b.generate_stream(req("hang")).unwrap();
    // Cancel only once the request is running (a queued request is cancelled
    // cooperatively without a respawn).
    assert!(matches!(s.next(), Some(Ok(StreamEvent::Text { .. }))));
    let h = s.cancel_handle();
    let t0 = Instant::now();
    h.cancel();
    let r = collect(s, Duration::from_secs(10));
    assert_eq!(r.unwrap_err(), EngineError::Cancelled);
    assert!(t0.elapsed() < Duration::from_secs(3), "{:?}", t0.elapsed());
    let t1 = Instant::now();
    while b.incarnation() == inc {
        assert!(t1.elapsed() < Duration::from_secs(10));
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_ne!(b.child_pid(), pid);
    let c = collect(
        b.generate_stream(req("echo:fresh")).unwrap(),
        Duration::from_secs(10),
    )
    .unwrap();
    assert_eq!(c.text, "fresh");
}

#[test]
fn crash_fails_the_request_and_respawns() {
    let b = SubprocessBackend::start(mock_config(), opts()).unwrap();
    let inc = b.incarnation();
    let r = collect(
        b.generate_stream(req("crash")).unwrap(),
        Duration::from_secs(10),
    );
    assert!(matches!(r, Err(EngineError::WorkerExited { .. })), "{r:?}");
    let t0 = Instant::now();
    loop {
        if b.incarnation() > inc
            && let Ok(s) = b.generate_stream(req("echo:alive"))
        {
            assert_eq!(collect(s, Duration::from_secs(10)).unwrap().text, "alive");
            break;
        }
        assert!(t0.elapsed() < Duration::from_secs(10));
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[cfg(unix)]
#[test]
fn handshake_mismatch_is_refused() {
    let dir = std::env::temp_dir().join(format!("llamacage-hs-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut frame = Vec::new();
    worker::write_frame(
        &mut frame,
        &FromWorker::Hello {
            build_hash: "not-this-build".into(),
            protocol_version: PROTOCOL_VERSION,
            pid: 1,
        },
    )
    .unwrap();
    let escaped: String = frame.iter().map(|b| format!("\\{b:03o}")).collect();
    let script = dir.join("fake-worker.sh");
    std::fs::write(
        &script,
        format!("#!/bin/sh\nprintf '{escaped}'\ncat >/dev/null\n"),
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let o = SubprocessOptions {
        program: WorkerProgram::Path(script),
        ..opts()
    };
    let e = SubprocessBackend::start(mock_config(), o).unwrap_err();
    assert!(
        matches!(e, EngineError::WorkerHandshake { ref got_build_hash, .. } if got_build_hash == "not-this-build"),
        "{e:?}"
    );
    std::fs::remove_dir_all(&dir).ok();
}

fn temp_model_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("llamacage-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("mock.gguf"), b"not a real model").unwrap();
    std::fs::write(dir.join("sibling.txt"), b"secret").unwrap();
    dir
}

#[cfg(target_os = "linux")]
#[test]
fn linux_sandbox_denies_sockets_syscalls_and_files() {
    let dir = temp_model_dir("landlock");
    let cfg = EngineConfig {
        model_path: dir.join("mock.gguf"),
        ..mock_config()
    };
    let b = SubprocessBackend::start(cfg, opts()).unwrap();
    let report = b.sandbox_report().unwrap();
    eprintln!("sandbox: {report:?}");
    // The default policy is strict: the parent accepted only a fully
    // enforced sandbox, and the grant is the model file alone.
    assert!(SandboxPolicy::default().is_strict());
    assert!(report.is_fully_enforced());
    // `cpu-dispatch` builds also grant the CPU variant directory (resolved
    // for the worker's own executable); writable device paths: none.
    let mut expected = vec![std::fs::canonicalize(dir.join("mock.gguf")).unwrap()];
    expected.extend(llamacage::backend_llama::default_backend_dir(Some(
        std::path::Path::new(BIN),
    )));
    assert_eq!(report.read_only_paths, expected);
    assert!(report.read_write_device_paths.is_empty());
    assert!(report.landlock_abi >= worker::MIN_STRICT_LANDLOCK_ABI);
    assert_eq!(report.filesystem, "model_only");
    let c = collect(
        b.generate_stream(req("probe")).unwrap(),
        Duration::from_secs(10),
    )
    .unwrap();
    let v: serde_json::Value = serde_json::from_str(&c.text).unwrap();
    eprintln!("probe: {v}");
    let eperm = format!("errno{}", libc::EPERM);
    let eacces = format!("errno{}", libc::EACCES);
    for k in [
        "tcp4",
        "udp6",
        "unix",
        "unix_stream",
        "socketpair",
        "netlink",
        "packet",
        "disarm_pdeathsig",
        // Metadata writes, process creation, IPC, keyrings, and signals to
        // other processes.
        "chmod_model",
        "fork",
        "memfd_create",
        "shmget",
        "keyctl",
        "kill_parent",
        // Cross-process pidfd access, use of existing IPC objects, and
        // secret memory.
        "pidfd_open",
        "pidfd_getfd",
        "process_madvise",
        "msgsnd",
        "msgrcv",
        "msgctl",
        "semop",
        "semtimedop",
        "semctl",
        "shmctl",
        "mq_unlink",
        "memfd_secret",
    ] {
        assert_eq!(v[k], eperm.as_str(), "{k} must be denied by seccomp");
    }
    // Threads (clone with CLONE_THREAD, after the clone3 ENOSYS fallback)
    // and signals to the worker itself still work.
    assert_eq!(v["thread_spawn"], "ok");
    assert_eq!(v["kill_self"], "ok");
    #[cfg(target_arch = "x86_64")]
    assert_eq!(v["x32_socket"], eperm.as_str(), "x32 ABI must be denied");
    assert_eq!(v["read_model"], "ok");
    for k in [
        "read_sibling",
        "list_model_dir",
        "read_etc_hostname",
        "exec_bin_echo",
    ] {
        assert_eq!(v[k], eacces.as_str(), "{k} must be denied by Landlock");
    }
    drop(b);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn worker_environment_is_cleared() {
    let b = SubprocessBackend::start(mock_config(), opts()).unwrap();
    let c = collect(
        b.generate_stream(req("env")).unwrap(),
        Duration::from_secs(10),
    )
    .unwrap();
    let mut names: Vec<String> = serde_json::from_str(&c.text).unwrap();
    // macOS: CoreFoundation (linked with `metal`) sets
    // `__CF_USER_TEXT_ENCODING` inside the worker process itself at start;
    // it is not inherited from the parent, whose environment is cleared.
    if cfg!(target_os = "macos") {
        names.retain(|n| n != "__CF_USER_TEXT_ENCODING");
    }
    names.sort();
    // The test process has PATH and HOME; the worker must not. Windows
    // keeps `SystemRoot` for the CRT and loader.
    assert!(std::env::var_os("PATH").is_some());
    // A CPU-only worker also gets `VK_LOADER_DRIVERS_DISABLE=*`, so a
    // broken Vulkan driver is never loaded.
    if cfg!(windows) {
        // Names are case-insensitive on Windows, and the AppContainer
        // bootstrap variables (which `CreateProcessW` requires and
        // redirects into the container's folder) may be rewritten.
        let upper: Vec<String> = names.iter().map(|n| n.to_uppercase()).collect();
        for required in [PARENT_PID_ENV, "VK_LOADER_DRIVERS_DISABLE", "SYSTEMROOT"] {
            assert!(upper.iter().any(|n| n == required), "{required}: {names:?}");
        }
        let allowed = [
            PARENT_PID_ENV,
            "VK_LOADER_DRIVERS_DISABLE",
            "SYSTEMROOT",
            "USERPROFILE",
            "LOCALAPPDATA",
            "TEMP",
            "TMP",
        ];
        for n in &upper {
            assert!(allowed.contains(&n.as_str()), "unexpected {n}: {names:?}");
        }
        return;
    }
    let mut expected = vec![
        PARENT_PID_ENV.to_owned(),
        "VK_LOADER_DRIVERS_DISABLE".to_owned(),
    ];
    expected.sort();
    assert_eq!(names, expected, "{names:?}");
}

#[cfg(target_os = "linux")]
#[test]
fn inherited_descriptors_are_closed() {
    // A wrapper shell opens fd 7 and execs the worker, which must close it.
    let mut child = Command::new("/bin/sh")
        .args([
            "-c",
            "exec 7</dev/null 8</dev/null; exec \"$0\" --llamacage-worker",
            bin(),
        ])
        .env(PARENT_PID_ENV, std::process::id().to_string())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = child.stdout.take().unwrap();
    let hello: FromWorker = worker::read_frame(&mut stdout).unwrap().unwrap();
    assert!(matches!(hello, FromWorker::Hello { .. }));
    worker::write_frame(
        &mut stdin,
        &ToWorker::Init {
            config: mock_config(),
            sandbox: SandboxPolicy::default(),
        },
    )
    .unwrap();
    let sandboxed: FromWorker = worker::read_frame(&mut stdout).unwrap().unwrap();
    assert!(
        matches!(sandboxed, FromWorker::Sandboxed { .. }),
        "{sandboxed:?}"
    );
    let verified: FromWorker = worker::read_frame(&mut stdout).unwrap().unwrap();
    assert_eq!(verified, FromWorker::ModelVerified);
    let ready: FromWorker = worker::read_frame(&mut stdout).unwrap().unwrap();
    assert!(matches!(ready, FromWorker::Ready { .. }), "{ready:?}");
    worker::write_frame(
        &mut stdin,
        &ToWorker::Generate {
            request_id: 1,
            request: req("fds"),
        },
    )
    .unwrap();
    let FromWorker::Event {
        event: StreamEvent::Text { delta },
        ..
    } = worker::read_frame(&mut stdout).unwrap().unwrap()
    else {
        panic!("expected fds text");
    };
    let fds: Vec<i32> = serde_json::from_str(&delta).unwrap();
    // stdin, stdout (now stderr), stderr, and the private protocol fd.
    assert_eq!(fds, vec![0, 1, 2, 3], "{fds:?}");
    drop(stdin);
    assert!(child.wait().unwrap().success());
}

#[cfg(unix)]
fn fake_worker(tag: &str, frames: &[FromWorker]) -> (PathBuf, PathBuf) {
    fake_worker_then(tag, frames, "cat >/dev/null")
}

/// A shell worker that prints `frames`, then runs `tail` (shell code).
#[cfg(unix)]
fn fake_worker_then(tag: &str, frames: &[FromWorker], tail: &str) -> (PathBuf, PathBuf) {
    let dir = std::env::temp_dir().join(format!("llamacage-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut bytes = Vec::new();
    for f in frames {
        worker::write_frame(&mut bytes, f).unwrap();
    }
    let escaped: String = bytes.iter().map(|b| format!("\\{b:03o}")).collect();
    let script = dir.join("fake-worker.sh");
    std::fs::write(&script, format!("#!/bin/sh\nprintf '{escaped}'\n{tail}\n")).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    (dir, script)
}

#[cfg(unix)]
#[test]
fn weak_sandbox_report_is_rejected_unless_relaxed() {
    let hello = FromWorker::Hello {
        build_hash: BUILD_HASH.into(),
        protocol_version: PROTOCOL_VERSION,
        pid: 1,
    };
    let weak = worker::SandboxReport {
        landlock: "not_enforced".into(),
        seccomp_filter: true,
        pdeathsig: true,
        inherited_fds_closed: true,
        threads_at_sandbox: 1,
        ..worker::SandboxReport::default()
    };
    let sandboxed = FromWorker::Sandboxed {
        sandbox: weak.clone(),
    };
    let ready = FromWorker::Ready { sandbox: weak };
    let (dir, script) = fake_worker("weak", &[hello, sandboxed, ready]);
    let strict = SubprocessOptions {
        program: WorkerProgram::Path(script.clone()),
        ..opts()
    };
    let e = SubprocessBackend::start(mock_config(), strict).unwrap_err();
    assert_eq!(e.code(), "sandbox", "{e:?}");
    let relaxed = SubprocessOptions {
        program: WorkerProgram::Path(script),
        sandbox: SandboxPolicy::relaxed_for_development(),
        ..opts()
    };
    let b = SubprocessBackend::start(mock_config(), relaxed).unwrap();
    assert_eq!(b.sandbox_report().unwrap().landlock, "not_enforced");
    drop(b);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn missing_or_invalid_parent_pid_fails_closed() {
    for env in [None, Some("abc"), Some("0"), Some("")] {
        let mut cmd = Command::new(bin());
        cmd.arg(WORKER_FLAG)
            .env_remove(PARENT_PID_ENV)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        if let Some(v) = env {
            cmd.env(PARENT_PID_ENV, v);
        }
        let out = cmd.output().unwrap();
        assert_eq!(out.status.code(), Some(71), "{env:?}");
        assert!(out.stdout.is_empty());
    }
}

#[test]
fn queued_cancel_never_kills_the_running_request() {
    let b = SubprocessBackend::start(mock_config(), opts()).unwrap();
    let inc = b.incarnation();
    let pid = b.child_pid();
    let mut running = b.generate_stream(req("hang")).unwrap();
    assert!(matches!(running.next(), Some(Ok(StreamEvent::Text { .. }))));
    let queued = b.generate_stream(req("echo:never")).unwrap();
    let t0 = Instant::now();
    queued.cancel();
    let r = collect(queued, Duration::from_secs(5));
    assert_eq!(r.unwrap_err(), EngineError::Cancelled);
    assert!(
        t0.elapsed() < Duration::from_millis(400),
        "{:?}",
        t0.elapsed()
    );
    // Well past cancel_timeout (500 ms): the hung, innocent request and its
    // worker are untouched.
    std::thread::sleep(Duration::from_millis(1200));
    assert_eq!(b.incarnation(), inc);
    assert_eq!(b.child_pid(), pid);
    drop(running);
}

fn drop_within(b: SubprocessBackend, limit: Duration) {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        drop(b);
        let _ = tx.send(());
    });
    rx.recv_timeout(limit).expect("backend drop deadlocked");
}

#[test]
fn full_stream_never_blocks_the_reader_or_drop() {
    let cfg = EngineConfig {
        stream_capacity: 8,
        ..mock_config()
    };
    let b = SubprocessBackend::start(cfg, opts()).unwrap();
    let inc = b.incarnation();
    let stream = b.generate_stream(req("flood")).unwrap();
    // Do not consume: the bounded stream fills and overflows.
    std::thread::sleep(Duration::from_millis(500));
    // The reader thread stayed live: another request still completes.
    let c = collect(
        b.generate_stream(req("echo:alive")).unwrap(),
        Duration::from_secs(5),
    )
    .unwrap();
    assert_eq!(c.text, "alive");
    assert_eq!(b.incarnation(), inc, "overflow is cancellation, not a kill");
    drop_within(b, Duration::from_secs(5));
    let items: Vec<_> = stream.collect();
    assert!(items.len() <= 9);
    assert_eq!(
        items.last(),
        Some(&Err(EngineError::StreamOverflow { capacity: 8 }))
    );
}

#[test]
fn dropped_stream_cancels_the_worker_request() {
    let b = SubprocessBackend::start(mock_config(), opts()).unwrap();
    let inc = b.incarnation();
    let mut s = b.generate_stream(req("flood")).unwrap();
    assert!(matches!(s.next(), Some(Ok(StreamEvent::Text { .. }))));
    drop(s);
    let c = collect(
        b.generate_stream(req("echo:next")).unwrap(),
        Duration::from_secs(5),
    )
    .unwrap();
    assert_eq!(c.text, "next");
    std::thread::sleep(Duration::from_millis(800));
    assert_eq!(b.incarnation(), inc, "a cooperative cancel needs no kill");
    drop_within(b, Duration::from_secs(5));
}

#[test]
fn unsandboxed_worker_can_be_requested() {
    let o = SubprocessOptions {
        sandbox: SandboxPolicy::disabled_for_development(),
        ..opts()
    };
    let b = SubprocessBackend::start(mock_config(), o).unwrap();
    let report = b.sandbox_report().unwrap();
    assert_eq!(report.network, "disabled", "{report:?}");
    if cfg!(target_os = "linux") {
        assert_eq!(report.landlock, "disabled");
    }
    assert!(b.tools().is_empty());
}

#[test]
fn respawn_backoff_and_retry_cap() {
    let b = SubprocessBackend::start(mock_config(), opts()).unwrap();
    let t0 = Instant::now();
    let mut gaps = Vec::new();
    let mut last = Instant::now();
    let mut dead = None;
    for _ in 0..(worker::MAX_RESPAWNS + 2) {
        // Wait for a live worker (or the terminal "dead" state).
        let s = loop {
            match b.generate_stream(req("crash")) {
                Ok(s) => break Some(s),
                Err(e) if e.to_string().contains("respawn limit") => {
                    dead = Some(e);
                    break None;
                }
                Err(_) => std::thread::sleep(Duration::from_millis(10)),
            }
        };
        let Some(s) = s else { break };
        gaps.push(last.elapsed());
        last = Instant::now();
        let r = collect(s, Duration::from_secs(10));
        assert!(matches!(r, Err(EngineError::WorkerExited { .. })), "{r:?}");
        assert!(t0.elapsed() < Duration::from_secs(30));
    }
    let dead = dead.expect("retry cap never reached");
    assert_eq!(dead.code(), "worker_exited");
    eprintln!("gaps between respawns: {gaps:?}; final: {dead}");
    // Backoff grows: the last restart waited longer than the first.
    assert!(gaps.len() >= worker::MAX_RESPAWNS);
    assert!(gaps[gaps.len() - 1] > gaps[1]);
    drop_within(b, Duration::from_secs(5));
}

#[test]
fn sandbox_denies_network_to_a_live_listener() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let probe = |b: &SubprocessBackend| -> serde_json::Value {
        let c = collect(
            b.generate_stream(req(&format!("probe:{port}"))).unwrap(),
            Duration::from_secs(10),
        )
        .unwrap();
        serde_json::from_str(&c.text).unwrap()
    };
    let b = SubprocessBackend::start(mock_config(), opts()).unwrap();
    let report = b.sandbox_report().unwrap();
    eprintln!("sandbox: {report:?}");
    assert!(report.is_fully_enforced(), "{report:?}");
    assert_eq!(report.network, "denied");
    let v = probe(&b);
    assert_ne!(
        v["tcp_listener"], "ok",
        "sandboxed worker reached the listener: {v}"
    );
    drop(b);
    // Control: without a sandbox the same probe reaches the listener.
    let open = SubprocessBackend::start(
        mock_config(),
        SubprocessOptions {
            sandbox: SandboxPolicy::disabled_for_development(),
            ..opts()
        },
    )
    .unwrap();
    let v = probe(&open);
    assert_eq!(v["tcp_listener"], "ok", "{v}");
}

#[cfg(target_os = "macos")]
#[test]
fn macos_sandbox_init_confines_files_network_and_exec() {
    let dir = temp_model_dir("seatbelt");
    let cfg = EngineConfig {
        model_path: dir.join("mock.gguf"),
        ..mock_config()
    };
    let b = SubprocessBackend::start(cfg, opts()).unwrap();
    let r = b.sandbox_report().unwrap();
    eprintln!("sandbox: {r:?}");
    assert_eq!(r.platform_hook, "macos_sandbox_init");
    assert_eq!(r.network, "denied");
    assert_eq!(r.filesystem, "model_only");
    assert_eq!(r.orphan_guard, "kqueue_parent_exit");
    assert!(r.inherited_fds_closed);
    assert!(r.is_fully_enforced());
    let c = collect(
        b.generate_stream(req("probe")).unwrap(),
        Duration::from_secs(10),
    )
    .unwrap();
    let v: serde_json::Value = serde_json::from_str(&c.text).unwrap();
    eprintln!("probe: {v}");
    assert_eq!(v["read_model"], "ok");
    for k in ["read_sibling", "list_model_dir", "tcp4", "exec_bin_echo"] {
        assert_ne!(v[k], "ok", "{k} must be denied by sandbox_init");
    }
    drop(b);
    std::fs::remove_dir_all(&dir).ok();
}

#[cfg(windows)]
fn process_alive(pid: u32) -> bool {
    let out = Command::new("tasklist")
        .args(["/FI", &format!("PID eq {pid}"), "/NH", "/FO", "CSV"])
        .output()
        .unwrap();
    String::from_utf8_lossy(&out.stdout).contains(&format!("\"{pid}\""))
}

#[cfg(windows)]
#[test]
fn windows_appcontainer_and_job_object_lifecycle() {
    let dir = temp_model_dir("appcontainer");
    let cfg = EngineConfig {
        model_path: dir.join("mock.gguf"),
        ..mock_config()
    };
    let b = SubprocessBackend::start(cfg, opts()).unwrap();
    let r = b.sandbox_report().unwrap();
    eprintln!("sandbox: {r:?}");
    assert!(r.job_object, "{r:?}");
    assert!(r.appcontainer, "{r:?}");
    assert!(r.inherited_fds_closed);
    assert_eq!(r.orphan_guard, "job_kill_on_close");
    assert_eq!(r.network, "denied");
    assert!(r.details.iter().any(|d| d == "no_child_processes"), "{r:?}");
    assert!(r.is_fully_enforced());
    let c = collect(
        b.generate_stream(req("probe")).unwrap(),
        Duration::from_secs(10),
    )
    .unwrap();
    let v: serde_json::Value = serde_json::from_str(&c.text).unwrap();
    eprintln!("probe: {v}");
    assert_eq!(v["read_model"], "ok");
    assert_ne!(v["read_sibling"], "ok");
    assert_ne!(v["tcp4"], "ok");

    // A crash is contained and the worker comes back in a new process.
    let first = b.child_pid();
    let inc = b.incarnation();
    let r = collect(
        b.generate_stream(req("crash")).unwrap(),
        Duration::from_secs(10),
    );
    assert!(matches!(r, Err(EngineError::WorkerExited { .. })), "{r:?}");
    let t0 = Instant::now();
    while b.incarnation() == inc {
        assert!(t0.elapsed() < Duration::from_secs(10), "no respawn");
        std::thread::sleep(Duration::from_millis(20));
    }
    let second = b.child_pid();
    assert_ne!(first, second);
    assert!(!process_alive(first));

    // Dropping the backend closes the job: the worker is gone.
    drop_within(b, Duration::from_secs(5));
    let t0 = Instant::now();
    while process_alive(second) {
        assert!(
            t0.elapsed() < Duration::from_secs(5),
            "worker outlived the job"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// A worker that never reads its stdin, a request frame larger than any
/// pipe buffer, and a cancel: the caller, the cancel, the kill-and-respawn
/// watchdog, and `Drop` must all complete (no lock is ever held across a
/// blocking pipe write).
#[cfg(unix)]
#[test]
fn stalled_worker_stdin_never_deadlocks_cancel_respawn_or_drop() {
    let report = worker::SandboxReport {
        landlock: "not_enforced".into(),
        ..worker::SandboxReport::default()
    };
    let frames = [
        FromWorker::Hello {
            build_hash: BUILD_HASH.into(),
            protocol_version: PROTOCOL_VERSION,
            pid: 1,
        },
        FromWorker::Sandboxed {
            sandbox: report.clone(),
        },
        FromWorker::Ready { sandbox: report },
    ];
    // `exec sleep`: the child keeps the pipe open and never reads it.
    let (dir, script) = fake_worker_then("stall", &frames, "exec sleep 3600");
    let cancel_timeout = Duration::from_millis(500);
    let o = SubprocessOptions {
        program: WorkerProgram::Path(script),
        sandbox: SandboxPolicy::relaxed_for_development(),
        cancel_timeout,
        ..opts()
    };
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let b = SubprocessBackend::start(mock_config(), o).unwrap();
        let inc = b.incarnation();
        let big = "x".repeat(256 << 10);
        let t0 = Instant::now();
        let s = b.generate_stream(req(&big)).unwrap();
        let submit = t0.elapsed();
        let h = s.cancel_handle();
        let t1 = Instant::now();
        h.cancel();
        let cancel_call = t1.elapsed();
        let r = s.collect_all();
        let cancelled = t1.elapsed();
        let t2 = Instant::now();
        while b.incarnation() == inc && t2.elapsed() < Duration::from_secs(10) {
            std::thread::sleep(Duration::from_millis(10));
        }
        let respawned = b.incarnation() > inc;
        let t3 = Instant::now();
        drop(b);
        let dropped = t3.elapsed();
        let _ = tx.send((submit, cancel_call, r, cancelled, respawned, dropped));
    });
    let (submit, cancel_call, r, cancelled, respawned, dropped) = rx
        .recv_timeout(Duration::from_secs(30))
        .expect("deadlock: the scenario did not finish");
    eprintln!(
        "submit {submit:?}, cancel call {cancel_call:?}, cancelled {cancelled:?}, drop {dropped:?}"
    );
    assert!(submit < Duration::from_secs(1), "{submit:?}");
    assert!(cancel_call < Duration::from_secs(1), "{cancel_call:?}");
    assert_eq!(r.unwrap_err(), EngineError::Cancelled);
    assert!(
        cancelled < cancel_timeout + Duration::from_secs(2),
        "{cancelled:?}"
    );
    assert!(respawned, "no respawn after the cancel timeout");
    assert!(dropped < Duration::from_secs(5), "{dropped:?}");
    std::fs::remove_dir_all(&dir).ok();
}

/// A request whose consumer overflowed is cancelled; if the worker ignores
/// that cancel, the watchdog still kills and respawns it.
#[test]
fn ignored_cancel_on_an_overflowed_stream_kills_and_respawns() {
    let cfg = EngineConfig {
        stream_capacity: 8,
        ..mock_config()
    };
    let b = SubprocessBackend::start(cfg, opts()).unwrap();
    let inc = b.incarnation();
    let stream = b.generate_stream(req("flood-stubborn")).unwrap();
    // Never consume: the stream overflows, the worker ignores the cancel.
    let t0 = Instant::now();
    while b.incarnation() == inc {
        assert!(
            t0.elapsed() < Duration::from_secs(10),
            "an ignored cancel on an overflowed stream must kill the worker"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    eprintln!("killed and respawned after {:?}", t0.elapsed());
    let items: Vec<_> = stream.collect();
    assert_eq!(
        items.last(),
        Some(&Err(EngineError::StreamOverflow { capacity: 8 }))
    );
    let c = collect(
        b.generate_stream(req("echo:fresh")).unwrap(),
        Duration::from_secs(10),
    )
    .unwrap();
    assert_eq!(c.text, "fresh");
    drop_within(b, Duration::from_secs(5));
}

/// A worker that dies during startup, before `Hello`, is reported with its
/// exit status and the last lines it wrote to stderr, not only as a closed
/// protocol stream.
#[cfg(unix)]
#[test]
fn startup_exit_reports_status_and_stderr() {
    use std::os::unix::fs::PermissionsExt;
    let dir = std::env::temp_dir().join(format!("llamacage-early-exit-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let script = dir.join("worker.sh");
    std::fs::write(
        &script,
        "#!/bin/sh\necho 'loader: cannot open shared object libexample.so' >&2\nexit 7\n",
    )
    .unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
    let mut o = opts();
    o.program = WorkerProgram::Path(script);
    o.max_respawns = 0;
    let e = SubprocessBackend::start(mock_config(), o).unwrap_err();
    let msg = e.to_string();
    eprintln!("{msg}");
    assert!(msg.contains("worker closed its protocol stream"), "{msg}");
    assert!(msg.contains("exit status: 7"), "{msg}");
    assert!(
        msg.contains("loader: cannot open shared object libexample.so"),
        "{msg}"
    );
    std::fs::remove_dir_all(&dir).ok();
}
