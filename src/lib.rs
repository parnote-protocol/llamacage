// SPDX-License-Identifier: MIT OR Apache-2.0

//! # llamacage
//!
//! Embedded `libllama` inference engine with in-process `llguidance`
//! constrained tool calling for the text-only Gemma 4 E2B and E4B QAT models.
//!
//! The crate has two backends that implement [`InferenceBackend`]:
//!
//! - [`backend_llama::LlamaBackend`]: in-process. One dedicated OS thread owns
//!   the `llama_model` and `llama_context` and talks to callers over bounded
//!   channels.
//! - [`worker::SubprocessBackend`]: the same engine in a sandboxed self-exec
//!   child process (`--llamacage-worker`) behind a length-prefixed JSON protocol.
//!
//! `unsafe` code is confined to `backend_llama` and `worker`. Every other
//! module is `#![forbid(unsafe_code)]`.

#![deny(unsafe_code)]

pub mod download;
pub mod gpu;
pub mod grammar;
pub mod hw;
pub mod manifest;
pub mod session;
pub mod template;

#[allow(unsafe_code)]
pub mod backend_llama;
#[allow(unsafe_code)]
pub mod worker;

use std::collections::BTreeMap;
use std::fmt;
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, SyncSender, TrySendError};
use std::sync::{Arc, OnceLock};

use serde::{Deserialize, Serialize};

pub use hw::{ComputeMode, HardwareFacts, HardwareProfile, ModelTier, ModelTierOverride};
pub use manifest::ModelManifest;
pub use session::ThinkingMode;
pub use template::Segment;

/// Typed, machine-readable engine error. Serialized with a stable `code` tag
/// so it can cross the worker protocol and JSON APIs unchanged.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, thiserror::Error)]
#[serde(tag = "code", rename_all = "snake_case")]
pub enum EngineError {
    /// The machine does not meet the RAM or core threshold for the requested tier.
    #[error(
        "insufficient memory for {tier}: total {total_ram_bytes} B, available {available_ram_bytes} B, cores {physical_cores}"
    )]
    InsufficientMemory {
        /// Tier that was evaluated last (the smallest allowed tier).
        tier: String,
        /// Total RAM in bytes.
        total_ram_bytes: u64,
        /// Available RAM in bytes.
        available_ram_bytes: u64,
        /// Physical core count.
        physical_cores: u32,
        /// Required total RAM in bytes.
        required_total_bytes: u64,
        /// Required available RAM in bytes.
        required_available_bytes: u64,
    },
    /// Hardware probing failed.
    #[error("hardware probe failed: {message}")]
    HardwareProbe {
        /// Detail.
        message: String,
    },
    /// Filesystem error.
    #[error("io error: {message}")]
    Io {
        /// Detail.
        message: String,
    },
    /// Network or HTTP error during a model download.
    #[error("download failed: {message}")]
    Download {
        /// Detail.
        message: String,
    },
    /// A file did not match its pinned SHA-256.
    #[error("sha-256 mismatch: expected {expected}, actual {actual}")]
    ChecksumMismatch {
        /// Expected lowercase hex digest.
        expected: String,
        /// Actual lowercase hex digest.
        actual: String,
    },
    /// `libllama` failed to load the model.
    #[error("model load failed: {message}")]
    ModelLoad {
        /// Detail.
        message: String,
    },
    /// `libllama` failed to create a context.
    #[error("context init failed: {message}")]
    ContextInit {
        /// Detail.
        message: String,
    },
    /// Chat template rendering or prompt assembly failed.
    #[error("template error: {message}")]
    Template {
        /// Detail.
        message: String,
    },
    /// Tokenization failed.
    #[error("tokenize error: {message}")]
    Tokenize {
        /// Detail.
        message: String,
    },
    /// `llama_decode` returned a non-zero status.
    #[error("decode failed with status {status}")]
    Decode {
        /// Raw `llama_decode` status.
        status: i32,
    },
    /// Prefix snapshot save or restore failed.
    #[error("state snapshot error: {message}")]
    Snapshot {
        /// Detail.
        message: String,
    },
    /// Grammar compilation or matching failed.
    #[error("grammar error: {message}")]
    Grammar {
        /// Detail.
        message: String,
    },
    /// A generated tool call did not parse or validate against its `ToolSpec`.
    #[error("tool call parse error: {message}")]
    ToolParse {
        /// Detail.
        message: String,
    },
    /// The prompt cannot fit in the context even after evicting all older turns.
    #[error("context overflow: need {needed_tokens} tokens, context holds {n_ctx}")]
    ContextOverflow {
        /// Tokens needed (prompt plus `max_tokens` reserve).
        needed_tokens: u32,
        /// Context size.
        n_ctx: u32,
    },
    /// Generation hit `max_tokens` before a natural stop.
    #[error("output truncated at max_tokens = {max_tokens}")]
    OutputTruncated {
        /// The limit that was hit.
        max_tokens: u32,
    },
    /// The request was cancelled.
    #[error("cancelled")]
    Cancelled,
    /// The consumer did not drain the bounded stream; generation stopped.
    #[error("stream overflow: consumer did not drain {capacity} queued events")]
    StreamOverflow {
        /// Stream capacity in events.
        capacity: u32,
    },
    /// The request was malformed.
    #[error("invalid request: {message}")]
    InvalidRequest {
        /// Detail.
        message: String,
    },
    /// The worker protocol was violated.
    #[error("worker protocol error: {message}")]
    WorkerProtocol {
        /// Detail.
        message: String,
    },
    /// The worker handshake did not match this build.
    #[error(
        "worker handshake mismatch: expected {expected_build_hash}/v{expected_protocol}, got {got_build_hash}/v{got_protocol}"
    )]
    WorkerHandshake {
        /// Parent build hash.
        expected_build_hash: String,
        /// Parent protocol version.
        expected_protocol: u32,
        /// Child build hash.
        got_build_hash: String,
        /// Child protocol version.
        got_protocol: u32,
    },
    /// The worker process exited or was killed.
    #[error("worker exited: {message}")]
    WorkerExited {
        /// Detail.
        message: String,
    },
    /// Applying the worker sandbox failed.
    #[error("sandbox error: {message}")]
    Sandbox {
        /// Detail.
        message: String,
    },
    /// The engine thread is gone.
    #[error("engine stopped")]
    EngineStopped,
    /// Feature not supported on this platform or build.
    #[error("unsupported: {message}")]
    Unsupported {
        /// Detail.
        message: String,
    },
    /// The engine configuration is invalid (checked before any model load).
    #[error("invalid config: {message}")]
    InvalidConfig {
        /// Detail.
        message: String,
    },
    /// A bounded queue is full; retry after the running request finishes.
    #[error("busy: {message}")]
    Busy {
        /// Detail.
        message: String,
    },
    /// A worker stage did not complete within its deadline.
    #[error("timeout: {stage} exceeded {timeout_ms} ms")]
    Timeout {
        /// `hello`, `sandbox`, `model_verify`, `model_load`, or `devices`.
        stage: String,
        /// The deadline in milliseconds.
        timeout_ms: u64,
    },
}

impl EngineError {
    /// Stable machine-readable code (the serde `code` tag).
    #[must_use]
    pub fn code(&self) -> &'static str {
        match self {
            Self::InsufficientMemory { .. } => "insufficient_memory",
            Self::HardwareProbe { .. } => "hardware_probe",
            Self::Io { .. } => "io",
            Self::Download { .. } => "download",
            Self::ChecksumMismatch { .. } => "checksum_mismatch",
            Self::ModelLoad { .. } => "model_load",
            Self::ContextInit { .. } => "context_init",
            Self::Template { .. } => "template",
            Self::Tokenize { .. } => "tokenize",
            Self::Decode { .. } => "decode",
            Self::Snapshot { .. } => "snapshot",
            Self::Grammar { .. } => "grammar",
            Self::ToolParse { .. } => "tool_parse",
            Self::ContextOverflow { .. } => "context_overflow",
            Self::OutputTruncated { .. } => "output_truncated",
            Self::Cancelled => "cancelled",
            Self::StreamOverflow { .. } => "stream_overflow",
            Self::InvalidRequest { .. } => "invalid_request",
            Self::WorkerProtocol { .. } => "worker_protocol",
            Self::WorkerHandshake { .. } => "worker_handshake",
            Self::WorkerExited { .. } => "worker_exited",
            Self::Sandbox { .. } => "sandbox",
            Self::EngineStopped => "engine_stopped",
            Self::Unsupported { .. } => "unsupported",
            Self::InvalidConfig { .. } => "invalid_config",
            Self::Busy { .. } => "busy",
            Self::Timeout { .. } => "timeout",
        }
    }

    pub(crate) fn io(err: &std::io::Error) -> Self {
        Self::Io {
            message: err.to_string(),
        }
    }
}

/// Value type of a tool parameter. Maps onto the Gemma 4 declaration types.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ParamKind {
    /// Free UTF-8 string, wrapped in `<|"|>` tokens.
    String,
    /// Signed integer literal of at most 18 digits (`|n| < 10^18`), so every
    /// value the grammar admits parses as an `i64`.
    Integer,
    /// JSON-style number literal: at most 18 integer digits, 17 fraction
    /// digits, and a decimal exponent of at most two digits (`|e| <= 99`),
    /// so every value the grammar admits is a finite `f64`.
    Number,
    /// `true` or `false`.
    Boolean,
    /// One of a fixed set of non-empty, distinct strings.
    Enum {
        /// Allowed values.
        values: Vec<String>,
    },
}

/// One named parameter of a tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolParam {
    /// Parameter name (`[a-z_][a-z0-9_]*`, at most 64 bytes).
    pub name: String,
    /// Human description rendered into the tool declaration.
    pub description: String,
    /// Value type.
    pub kind: ParamKind,
    /// Whether the argument must be present.
    pub required: bool,
}

/// Declaration of a callable tool. Rendered into the byte-stable system
/// prefix and compiled into the Gemma 4 native tool-call Lark grammar.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolSpec {
    /// Function name (`[a-z_][a-z0-9_]*`, at most 64 bytes).
    pub name: String,
    /// Human description.
    pub description: String,
    /// Parameters. Rendering and the grammar always order them by name.
    pub params: Vec<ToolParam>,
}

/// A parsed, validated tool call. `args` keys are sorted (Gemma 4 order).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    /// Function name.
    pub name: String,
    /// Arguments keyed by parameter name.
    pub args: BTreeMap<String, serde_json::Value>,
}

/// One conversation message after the system prefix.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "role", rename_all = "snake_case")]
pub enum ChatMessage {
    /// User text. Always tokenized as untrusted text.
    User {
        /// Content.
        content: String,
    },
    /// A previous model turn.
    Assistant {
        /// Visible content (thoughts are never replayed).
        content: String,
        /// Tool calls made in this turn.
        #[serde(default)]
        tool_calls: Vec<ToolCall>,
    },
    /// A tool result. Always tokenized as untrusted text.
    Tool {
        /// Name of the tool that produced it.
        name: String,
        /// Result text.
        content: String,
    },
}

/// Tool-call policy for one request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolChoice {
    /// Free text; the grammar activates lazily when the model emits `<|tool_call>`.
    #[default]
    Auto,
    /// The answer must be exactly one grammar-constrained tool call.
    Required,
    /// Tool calls are masked out.
    None,
}

/// Sampling parameters. `temperature == 0.0` selects deterministic greedy decoding.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SamplingParams {
    /// Softmax temperature; `0.0` means greedy argmax.
    pub temperature: f32,
    /// Top-k cutoff; `0` disables it.
    pub top_k: u32,
    /// Nucleus cutoff in `(0, 1]` (`NaN` and values outside are refused).
    pub top_p: f32,
    /// RNG seed for non-greedy sampling.
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            seed: 0,
        }
    }
}

/// One generation request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerateRequest {
    /// Conversation after the session's system prefix. Must end with a
    /// `User` or `Tool` message.
    pub messages: Vec<ChatMessage>,
    /// Hard cap on sampled plus grammar-forced tokens.
    pub max_tokens: u32,
    /// Thinking policy.
    #[serde(default)]
    pub thinking: ThinkingMode,
    /// Tool-call policy.
    #[serde(default)]
    pub tool_choice: ToolChoice,
    /// Sampling parameters.
    #[serde(default)]
    pub sampling: SamplingParams,
}

impl GenerateRequest {
    /// A single-user-message request with defaults.
    #[must_use]
    pub fn user(content: &str, max_tokens: u32) -> Self {
        Self {
            messages: vec![ChatMessage::User {
                content: content.to_owned(),
            }],
            max_tokens,
            thinking: ThinkingMode::Off,
            tool_choice: ToolChoice::Auto,
            sampling: SamplingParams::default(),
        }
    }

    /// Text of the last `User` message, if any.
    #[must_use]
    pub fn last_user_text(&self) -> Option<&str> {
        self.messages.iter().rev().find_map(|m| match m {
            ChatMessage::User { content } => Some(content.as_str()),
            _ => None,
        })
    }
}

/// How the prefix snapshot was used for a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SnapshotAction {
    /// The KV state already held a token prefix of the prompt; only the delta was prefilled.
    Appended,
    /// The system+tool prefix snapshot was restored and the retained turns re-prefilled.
    Restored,
    /// The prefix was prefilled and snapshotted for the first time.
    Created,
}

/// Why a generation finished.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    /// End-of-turn token.
    Stop,
    /// A complete, validated tool call.
    ToolCall,
}

/// Counters and timings of one request.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct Usage {
    /// Prompt tokens after eviction.
    pub prompt_tokens: u32,
    /// Prompt tokens served from the KV cache or the prefix snapshot.
    pub reused_tokens: u32,
    /// Prompt tokens actually prefilled for this request.
    pub prefilled_tokens: u32,
    /// Sampled tokens.
    pub sampled_tokens: u32,
    /// Grammar fast-forwarded tokens (counted against `max_tokens`).
    pub forced_tokens: u32,
    /// Conversation messages dropped by turn-boundary eviction.
    pub evicted_messages: u32,
    /// How the prefix snapshot was used (`None` only for mock backends).
    pub snapshot: Option<SnapshotAction>,
    /// Time spent restoring or creating the prefix snapshot.
    pub snapshot_ms: f64,
    /// Prefill wall time.
    pub prefill_ms: f64,
    /// Sampling plus decode wall time.
    pub decode_ms: f64,
    /// Whether thinking was enabled for this request.
    pub thinking: bool,
}

/// One item of a generation stream.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum StreamEvent {
    /// Visible answer text.
    Text {
        /// UTF-8 delta.
        delta: String,
    },
    /// Thought-channel text (only when thinking is enabled).
    Thought {
        /// UTF-8 delta.
        delta: String,
    },
    /// A complete, validated tool call.
    ToolCall {
        /// The call.
        call: ToolCall,
    },
    /// Terminal event.
    Done {
        /// Finish reason.
        finish: FinishReason,
        /// Counters.
        usage: Usage,
    },
}

/// Clonable cancellation trigger.
#[derive(Clone)]
pub struct CancelHandle {
    trigger: Arc<dyn Fn() + Send + Sync>,
}

impl CancelHandle {
    /// Wrap a cancellation closure.
    pub fn new(trigger: impl Fn() + Send + Sync + 'static) -> Self {
        Self {
            trigger: Arc::new(trigger),
        }
    }

    /// Request cancellation. Idempotent.
    pub fn cancel(&self) {
        (self.trigger)();
    }
}

impl fmt::Debug for CancelHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("CancelHandle")
    }
}

/// Default bounded capacity of a generation stream.
pub const DEFAULT_STREAM_CAPACITY: usize = 1024;

type StreamItem = Result<StreamEvent, EngineError>;

/// Producer side of a generation stream. Every operation is non-blocking:
/// a producer (engine thread, worker reader, supervisor) can never stall on
/// a slow or vanished consumer.
///
/// - [`EventSink::send`] delivers a non-terminal event; a full channel is
///   treated as cancellation and records [`EngineError::StreamOverflow`] as
///   the terminal item; a dropped consumer returns [`EngineError::Cancelled`].
/// - [`EventSink::finish`] delivers the terminal item (`Done` or an error).
///   If the channel is full it goes to a dedicated terminal slot that the
///   consumer reads after draining, so a terminal item is never lost.
#[derive(Debug, Clone)]
pub struct EventSink {
    tx: SyncSender<StreamItem>,
    terminal: Arc<OnceLock<StreamItem>>,
    capacity: usize,
}

impl EventSink {
    /// Deliver a non-terminal event without blocking.
    ///
    /// # Errors
    /// [`EngineError::Cancelled`] when the consumer is gone,
    /// [`EngineError::StreamOverflow`] when the channel is full (recorded as
    /// the stream's terminal item). Either way the producer must stop.
    pub fn send(&self, event: StreamEvent) -> Result<(), EngineError> {
        match self.tx.try_send(Ok(event)) {
            Ok(()) => Ok(()),
            Err(TrySendError::Full(_)) => {
                let e = EngineError::StreamOverflow {
                    capacity: u32::try_from(self.capacity).unwrap_or(u32::MAX),
                };
                let _ = self.terminal.set(Err(e.clone()));
                Err(e)
            }
            Err(TrySendError::Disconnected(_)) => Err(EngineError::Cancelled),
        }
    }

    /// Deliver the terminal item without blocking and close the sink. A sink
    /// whose stream already ended (overflow) keeps its first terminal item:
    /// the consumer never sees a second one.
    pub fn finish(self, item: StreamItem) {
        if self.terminal.get().is_some() {
            return;
        }
        if let Err(TrySendError::Full(item)) = self.tx.try_send(item) {
            let _ = self.terminal.set(item);
        }
    }

    /// Whether the consumer has been dropped or the stream already overflowed.
    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.terminal.get().is_some()
    }
}

/// Iterator over the events of one request. Yields `Ok` events until a
/// terminal `Done`, or a single terminal `Err`. Dropping an unfinished stream
/// cancels the request.
#[derive(Debug)]
pub struct GenerationStream {
    request_id: u64,
    rx: Receiver<StreamItem>,
    terminal: Arc<OnceLock<StreamItem>>,
    cancel: CancelHandle,
    finished: bool,
}

/// Create a bounded stream pair (used by backends).
#[must_use]
pub fn stream_channel(
    request_id: u64,
    capacity: usize,
    cancel: CancelHandle,
) -> (EventSink, GenerationStream) {
    let capacity = capacity.max(1);
    let (tx, rx) = std::sync::mpsc::sync_channel(capacity);
    let terminal = Arc::new(OnceLock::new());
    (
        EventSink {
            tx,
            terminal: terminal.clone(),
            capacity,
        },
        GenerationStream {
            request_id,
            rx,
            terminal,
            cancel,
            finished: false,
        },
    )
}

impl GenerationStream {
    /// Request id assigned by the backend.
    #[must_use]
    pub fn request_id(&self) -> u64 {
        self.request_id
    }

    /// Cancel this request.
    pub fn cancel(&self) {
        self.cancel.cancel();
    }

    /// A handle that cancels this request from another thread.
    #[must_use]
    pub fn cancel_handle(&self) -> CancelHandle {
        self.cancel.clone()
    }

    /// Drain the stream into a summary.
    ///
    /// # Errors
    /// Returns the terminal error of the stream.
    pub fn collect_all(self) -> Result<Completion, EngineError> {
        let mut out = Completion::default();
        for item in self {
            match item? {
                StreamEvent::Text { delta } => out.text.push_str(&delta),
                StreamEvent::Thought { delta } => out.thought.push_str(&delta),
                StreamEvent::ToolCall { call } => out.tool_calls.push(call),
                StreamEvent::Done { finish, usage } => {
                    out.finish = Some(finish);
                    out.usage = usage;
                }
            }
        }
        if out.finish.is_none() {
            return Err(EngineError::EngineStopped);
        }
        Ok(out)
    }

    fn mark(&mut self, item: StreamItem) -> Option<StreamItem> {
        if matches!(item, Ok(StreamEvent::Done { .. }) | Err(_)) {
            self.finished = true;
        }
        Some(item)
    }
}

impl Iterator for GenerationStream {
    type Item = StreamItem;

    fn next(&mut self) -> Option<Self::Item> {
        if self.finished {
            return None;
        }
        match self.rx.recv() {
            Ok(item) => self.mark(item),
            Err(_) => {
                // The producer is gone: report the terminal slot if it holds
                // the real end of the stream.
                let item = self
                    .terminal
                    .get()
                    .cloned()
                    .unwrap_or(Err(EngineError::EngineStopped));
                self.finished = true;
                Some(item)
            }
        }
    }
}

impl Drop for GenerationStream {
    fn drop(&mut self) {
        if !self.finished {
            self.cancel.cancel();
        }
    }
}

/// Collected result of a stream.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Completion {
    /// Visible text.
    pub text: String,
    /// Thought text.
    pub thought: String,
    /// Tool calls.
    pub tool_calls: Vec<ToolCall>,
    /// Finish reason.
    pub finish: Option<FinishReason>,
    /// Counters.
    pub usage: Usage,
}

/// Where the chat template comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TemplateSource {
    /// `tokenizer.chat_template` from the loaded GGUF; vendored copy if absent.
    #[default]
    GgufOrVendored,
    /// Always the vendored pinned template.
    Vendored,
}

/// Flash attention policy of the context (`llama_flash_attn_type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FlashAttention {
    /// Enabled when every layer's device supports it (CPU does).
    #[default]
    Auto,
    /// Always enabled.
    Enabled,
    /// Always disabled.
    Disabled,
}

/// Full engine configuration. Serializable so it can cross the worker protocol.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EngineConfig {
    /// Single-file `.gguf` path.
    pub model_path: PathBuf,
    /// Pinned lowercase hex SHA-256, re-verified at load time.
    pub expected_sha256: String,
    /// Context size in tokens.
    pub n_ctx: u32,
    /// Logical batch size for prefill.
    pub n_batch: u32,
    /// Threads for single-token decode.
    pub n_threads: u32,
    /// Threads for batch (prompt prefill) decode; `0` means `n_threads`.
    #[serde(default)]
    pub n_threads_batch: u32,
    /// Physical micro-batch for prefill; `0` means `n_batch`.
    #[serde(default)]
    pub n_ubatch: u32,
    /// Flash attention policy.
    #[serde(default)]
    pub flash_attention: FlashAttention,
    /// Keep a full-context KV cache for sliding-window attention layers.
    /// `false` (the default) sizes those layers to the window plus one
    /// micro-batch, which bounds their attention cost and memory. The engine
    /// never rewinds or shifts the KV cache, so it needs no full SWA cache.
    #[serde(default)]
    pub swa_full: bool,
    /// Layers to offload (0 on CPU-only builds).
    pub n_gpu_layers: u32,
    /// `ggml` device name to offload to (`Vulkan0`, `MTL0`); set by
    /// [`gpu::GpuDecision::apply`]. With `n_gpu_layers == 0` the model is
    /// pinned to the CPU and no GPU device is used.
    #[serde(default)]
    pub gpu_device: Option<String>,
    /// Directory of the `libggml-cpu-*` variants (`cpu-dispatch` builds).
    /// Must be absolute and not world-writable. `None` uses the directory of
    /// the running executable in release builds (the build's own backends
    /// directory in debug builds).
    #[serde(default)]
    pub backend_dir: Option<PathBuf>,
    /// Byte-stable system prompt (trusted scaffold).
    pub system_prompt: String,
    /// Tools (sorted by name for a byte-stable prefix).
    pub tools: Vec<ToolSpec>,
    /// Chat template source.
    #[serde(default)]
    pub template: TemplateSource,
    /// Forward `libllama` / `ggml` logs to stderr.
    #[serde(default)]
    pub native_logs: bool,
    /// Maximum prefix snapshots kept (one per thinking mode); LRU evicted.
    pub max_prefix_snapshots: usize,
    /// Bounded events per stream before an undrained stream is cancelled.
    #[serde(default = "default_stream_capacity")]
    pub stream_capacity: usize,
}

/// Default logical prefill batch (measured: +8% prefill over 512 on a
/// 3.7K-token prompt, for about 0.1 GiB more compute buffer).
pub const DEFAULT_N_BATCH: u32 = 1024;
/// Default physical prefill micro-batch.
pub const DEFAULT_N_UBATCH: u32 = 1024;

fn default_stream_capacity() -> usize {
    DEFAULT_STREAM_CAPACITY
}

impl EngineConfig {
    /// Build a configuration from a hardware profile and a model path.
    #[must_use]
    pub fn from_profile(
        profile: &HardwareProfile,
        model_path: PathBuf,
        expected_sha256: &str,
        system_prompt: &str,
        tools: Vec<ToolSpec>,
    ) -> Self {
        Self {
            model_path,
            expected_sha256: expected_sha256.to_ascii_lowercase(),
            n_ctx: profile.n_ctx,
            n_batch: DEFAULT_N_BATCH,
            n_threads: profile.n_threads,
            n_threads_batch: profile.n_threads_batch,
            n_ubatch: DEFAULT_N_UBATCH,
            flash_attention: FlashAttention::Auto,
            swa_full: false,
            n_gpu_layers: profile.n_gpu_layers,
            gpu_device: None,
            backend_dir: None,
            system_prompt: system_prompt.to_owned(),
            tools,
            template: TemplateSource::GgufOrVendored,
            native_logs: false,
            max_prefix_snapshots: 2,
            stream_capacity: DEFAULT_STREAM_CAPACITY,
        }
    }
}

/// A text generation backend.
pub trait InferenceBackend: Send + Sync {
    /// Start a request and stream its events.
    ///
    /// # Errors
    /// Fails fast when the request is invalid or the backend is gone.
    fn generate_stream(&self, request: GenerateRequest) -> Result<GenerationStream, EngineError>;

    /// A handle that cancels the request currently running on this backend.
    fn cancel_handle(&self) -> CancelHandle;

    /// Tools compiled into this backend's prefix and grammar.
    fn tools(&self) -> &[ToolSpec];
}

#[cfg(test)]
mod tests {
    use super::*;

    fn done() -> StreamEvent {
        StreamEvent::Done {
            finish: FinishReason::Stop,
            usage: Usage::default(),
        }
    }

    #[test]
    fn full_sink_never_blocks_and_keeps_the_terminal_item() {
        let (sink, stream) = stream_channel(1, 2, CancelHandle::new(|| {}));
        sink.send(StreamEvent::Text { delta: "a".into() }).unwrap();
        sink.send(StreamEvent::Text { delta: "b".into() }).unwrap();
        // Full: returns immediately with an overflow, recorded as terminal.
        let e = sink
            .send(StreamEvent::Text { delta: "c".into() })
            .unwrap_err();
        assert_eq!(e, EngineError::StreamOverflow { capacity: 2 });
        assert!(sink.is_closed());
        sink.finish(Err(EngineError::EngineStopped));
        let items: Vec<_> = stream.collect();
        assert_eq!(items.len(), 3);
        assert_eq!(items[2], Err(EngineError::StreamOverflow { capacity: 2 }));
    }

    #[test]
    fn terminal_done_survives_a_full_channel() {
        let (sink, stream) = stream_channel(1, 1, CancelHandle::new(|| {}));
        sink.send(StreamEvent::Text { delta: "a".into() }).unwrap();
        sink.finish(Ok(done()));
        let c = stream.collect_all().unwrap();
        assert_eq!(c.text, "a");
        assert_eq!(c.finish, Some(FinishReason::Stop));
    }

    #[test]
    fn finish_after_overflow_never_replaces_the_overflow_terminal() {
        let (sink, mut stream) = stream_channel(1, 1, CancelHandle::new(|| {}));
        sink.send(StreamEvent::Text { delta: "a".into() }).unwrap();
        assert!(sink.send(StreamEvent::Text { delta: "b".into() }).is_err());
        // The consumer drains, which makes room in the channel again.
        assert_eq!(
            stream.next(),
            Some(Ok(StreamEvent::Text { delta: "a".into() }))
        );
        // A late terminal item from the producer must not appear after the
        // overflow (it would turn an overflowed stream into a success).
        sink.finish(Ok(done()));
        assert_eq!(
            stream.next(),
            Some(Err(EngineError::StreamOverflow { capacity: 1 }))
        );
        assert_eq!(stream.next(), None);
    }

    #[test]
    fn dropped_consumer_is_cancellation() {
        let (sink, stream) = stream_channel(1, 4, CancelHandle::new(|| {}));
        drop(stream);
        assert_eq!(
            sink.send(StreamEvent::Text { delta: "a".into() }),
            Err(EngineError::Cancelled)
        );
        sink.finish(Ok(done()));
    }
}
