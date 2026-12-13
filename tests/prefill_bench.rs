// SPDX-License-Identifier: MIT OR Apache-2.0

//! Prefill and decode benchmark on a real GGUF. Ignored by default; run one
//! configuration per process so peak RSS is per configuration:
//!
//! ```sh
//! LLAMACAGE_TEST_GGUF=/path/to/gemma-4-E2B_q4_0-it.gguf \
//!   cargo test --release --test prefill_bench -- --ignored --nocapture
//! ```
//!
//! Optional overrides (default: the engine's `EngineConfig::from_profile`):
//!
//! | Variable | Meaning |
//! | :--- | :--- |
//! | `LLAMACAGE_BENCH_LABEL` | Free-form label stored in the result |
//! | `LLAMACAGE_BENCH_THREADS` | `n_threads` (decode) |
//! | `LLAMACAGE_BENCH_THREADS_BATCH` | `n_threads_batch` (prefill) |
//! | `LLAMACAGE_BENCH_BATCH` | `n_batch` |
//! | `LLAMACAGE_BENCH_UBATCH` | `n_ubatch` |
//! | `LLAMACAGE_BENCH_FA` | `auto`, `on`, or `off` |
//! | `LLAMACAGE_BENCH_SWA_FULL` | `0` or `1` |
//! | `LLAMACAGE_BENCH_REPS` | Repetitions per measurement (default 2) |
//! | `LLAMACAGE_BENCH_NATIVE_LOGS` | `1` forwards ggml logs (shows the loaded CPU variant) |
//!
//! Each result is printed and appended as one JSON line to
//! `target/prefill_bench.jsonl`.

use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use llamacage::backend_llama::LlamaBackend;
use llamacage::{
    ChatMessage, ComputeMode, EngineConfig, FlashAttention, GenerateRequest, InferenceBackend,
    ModelTierOverride, SamplingParams, ThinkingMode, ToolChoice, Usage, hw, manifest,
};
use serde_json::{Value, json};

mod support;

const SYSTEM: &str = "You are Kit, a local workspace assistant. Answer briefly.";

fn env_u32(name: &str) -> Option<u32> {
    std::env::var(name).ok().and_then(|v| v.parse().ok())
}

fn peak_rss_bytes() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find_map(|l| l.strip_prefix("VmHWM:"))
                .and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<u64>().ok())
        })
        .map_or(0, |kb| kb * 1024)
}

/// Deterministic filler of roughly `entries * 30` tokens, ending with an
/// instruction that makes the answer one short word.
fn ledger_prompt(entries: usize) -> String {
    let mut s = String::from("Here is a ledger export.\n");
    for i in 0..entries {
        s.push_str(&format!(
            "Entry {i}: backup of {}.{:02} GB from disk A{} to disk B{} completed in batch {}.\n",
            (i * 7) % 97,
            (i * 13) % 100,
            (i * 31) % 1000,
            (i * 17) % 1000,
            1_000_000 + i * 389,
        ));
    }
    s.push_str("Do not summarize. Reply with exactly one word: OK");
    s
}

fn request(content: String, max_tokens: u32) -> GenerateRequest {
    GenerateRequest {
        messages: vec![ChatMessage::User { content }],
        max_tokens,
        thinking: ThinkingMode::Off,
        tool_choice: ToolChoice::None,
        sampling: SamplingParams::default(),
    }
}

fn tps(n: u32, ms: f64) -> f64 {
    if ms > 0.0 {
        f64::from(n) * 1000.0 / ms
    } else {
        0.0
    }
}

fn measure(b: &LlamaBackend, content: &str, max_tokens: u32, reps: usize) -> Value {
    let mut runs: Vec<Usage> = Vec::new();
    let mut text = String::new();
    for _ in 0..reps {
        let c = b
            .generate_stream(request(content.to_owned(), max_tokens))
            .unwrap()
            .collect_all()
            .unwrap();
        text = c.text;
        runs.push(c.usage);
    }
    let pp: Vec<f64> = runs
        .iter()
        .map(|u| tps(u.prefilled_tokens, u.prefill_ms))
        .collect();
    let tg: Vec<f64> = runs
        .iter()
        .map(|u| tps(u.sampled_tokens, u.decode_ms))
        .collect();
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
    let last = runs.last().copied().unwrap_or_default();
    json!({
        "prefilled_tokens": last.prefilled_tokens,
        "prefill_ms": runs.iter().map(|u| u.prefill_ms).collect::<Vec<_>>(),
        "prefill_tps": pp,
        "prefill_tps_mean": mean(&pp),
        "sampled_tokens": last.sampled_tokens,
        "decode_tps": tg,
        "decode_tps_mean": mean(&tg),
        "snapshot": last.snapshot,
        "text_prefix": text.chars().take(60).collect::<String>(),
    })
}

#[test]
#[ignore = "needs LLAMACAGE_TEST_GGUF"]
fn prefill_and_decode_bench() {
    let Some(path) = std::env::var_os("LLAMACAGE_TEST_GGUF").map(PathBuf::from) else {
        eprintln!("LLAMACAGE_TEST_GGUF not set; skipping");
        return;
    };
    let sha = std::env::var("LLAMACAGE_TEST_GGUF_SHA256")
        .unwrap_or_else(|_| manifest::GEMMA4_E2B_QAT.sha256.to_owned());
    let facts = hw::probe().unwrap();
    let profile = hw::select_profile(&facts, ModelTierOverride::E2B, ComputeMode::CpuOnly).unwrap();
    let mut config = EngineConfig::from_profile(&profile, path, &sha, SYSTEM, Vec::new());
    if let Some(v) = env_u32("LLAMACAGE_BENCH_THREADS") {
        config.n_threads = v;
    }
    if let Some(v) = env_u32("LLAMACAGE_BENCH_THREADS_BATCH") {
        config.n_threads_batch = v;
    }
    if let Some(v) = env_u32("LLAMACAGE_BENCH_BATCH") {
        config.n_batch = v;
    }
    if let Some(v) = env_u32("LLAMACAGE_BENCH_UBATCH") {
        config.n_ubatch = v;
    }
    if let Ok(v) = std::env::var("LLAMACAGE_BENCH_FA") {
        config.flash_attention = match v.as_str() {
            "on" => FlashAttention::Enabled,
            "off" => FlashAttention::Disabled,
            _ => FlashAttention::Auto,
        };
    }
    if let Some(v) = env_u32("LLAMACAGE_BENCH_SWA_FULL") {
        config.swa_full = v != 0;
    }
    config.native_logs = env_u32("LLAMACAGE_BENCH_NATIVE_LOGS").is_some_and(|v| v != 0);
    let reps = env_u32("LLAMACAGE_BENCH_REPS").map_or(2, |r| r.max(1) as usize);

    let t0 = Instant::now();
    // Release `cpu-dispatch`: the CPU variants next to this executable.
    if let Ok(exe) = std::env::current_exe() {
        support::stage_dispatch_runtime(&exe);
    }
    let b = LlamaBackend::start(config.clone()).unwrap();
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let pp512 = measure(&b, &ledger_prompt(13), 32, reps);
    let pp_long = measure(&b, &ledger_prompt(95), 32, reps);
    let tg = measure(
        &b,
        "Write the English words for the numbers one to fifty, separated by commas.",
        400,
        reps,
    );
    let result = json!({
        "label": std::env::var("LLAMACAGE_BENCH_LABEL").unwrap_or_default(),
        "physical_cores": facts.physical_cores,
        "n_threads": config.n_threads,
        "n_threads_batch": config.n_threads_batch,
        "n_batch": config.n_batch,
        "n_ubatch": config.n_ubatch,
        "flash_attention": config.flash_attention,
        "swa_full": config.swa_full,
        "cpu_dispatch": cfg!(feature = "cpu-dispatch"),
        "load_ms": load_ms,
        "pp_short": pp512,
        "pp_long": pp_long,
        "tg": tg,
        "peak_rss_bytes": peak_rss_bytes(),
    });
    println!("BENCH {result}");
    let out = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/prefill_bench.jsonl");
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(out)
    {
        let _ = writeln!(f, "{result}");
    }
}
