// SPDX-License-Identifier: MIT OR Apache-2.0

//! Session policy: thinking mode, byte-stable prefix snapshots, KV reuse
//! planning, and turn-boundary eviction.
//!
//! Gemma 4 uses sliding-window attention and partial RoPE, so the engine
//! never shifts or partially removes KV entries (`llama_memory_seq_rm` /
//! `seq_add`). Instead:
//!
//! 1. The byte-stable system plus tool prefix is prefilled once per thinking
//!    mode and snapshotted with `llama_state_seq_get_data`.
//! 2. When a new prompt extends the tokens already in the KV cache, only the
//!    delta is prefilled ([`PrefillPlan::Append`]).
//! 3. Otherwise (edited history, eviction, mode switch) the KV memory is
//!    cleared, the prefix snapshot restored, and the retained turns
//!    re-prefilled ([`PrefillPlan::Restore`]).
//! 4. On context overflow, whole turns (a `User` message and everything up
//!    to the next `User` message) are dropped from the front.

#![forbid(unsafe_code)]

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::ChatMessage;

/// Thinking policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThinkingMode {
    /// Never think.
    #[default]
    Off,
    /// Always think.
    On,
    /// Think only when [`needs_thinking`] matches the last user message.
    Heuristic,
}

/// Conditional and multi-step keywords, matched as whole words,
/// case-insensitively.
pub const THINKING_KEYWORDS: [&str; 11] = [
    "if",
    "then",
    "compare",
    "comparison",
    "unless",
    "otherwise",
    "versus",
    "vs",
    "whether",
    "before",
    "after",
];

/// Deterministic heuristic: whether `text` contains one of the
/// [`THINKING_KEYWORDS`].
#[must_use]
pub fn needs_thinking(text: &str) -> bool {
    needs_thinking_with_tags(text, &[])
}

/// Deterministic heuristic: a [`THINKING_KEYWORDS`] match, or at least two
/// distinct caller-supplied `tags` appearing as whole words. Domain callers
/// use the tags to escalate requests that involve several entities, for
/// example `&["CPU", "GPU", "RAM"]` for a system monitor.
///
/// Keywords are matched against alphanumeric words, case-insensitively.
/// A tag is matched exactly (case-sensitively) as a substring of `text`
/// whose neighbors (if any) are not alphanumeric, so tags may contain any
/// characters, including `_` and `-` (for example `"x86-64"` or
/// `"swap_used"`); `"CPU"` matches in `"CPU_GPU"` but not in `"CPUs"`.
/// Empty tags never match.
#[must_use]
pub fn needs_thinking_with_tags(text: &str, tags: &[&str]) -> bool {
    if text
        .split(|c: char| !c.is_alphanumeric())
        .any(|w| !w.is_empty() && THINKING_KEYWORDS.contains(&w.to_lowercase().as_str()))
    {
        return true;
    }
    let mut seen = std::collections::BTreeSet::new();
    for tag in tags {
        if !tag.is_empty() && contains_whole(text, tag) {
            seen.insert(*tag);
        }
    }
    seen.len() >= 2
}

/// Whether `needle` occurs in `text` with no alphanumeric character
/// directly before or after it.
fn contains_whole(text: &str, needle: &str) -> bool {
    text.match_indices(needle).any(|(i, _)| {
        let before = text[..i].chars().next_back();
        let after = text[i + needle.len()..].chars().next();
        !before.is_some_and(char::is_alphanumeric) && !after.is_some_and(char::is_alphanumeric)
    })
}

/// Resolve the thinking flag for a request.
#[must_use]
pub fn resolve_thinking(mode: ThinkingMode, last_user_text: Option<&str>) -> bool {
    match mode {
        ThinkingMode::Off => false,
        ThinkingMode::On => true,
        ThinkingMode::Heuristic => last_user_text.is_some_and(needs_thinking),
    }
}

/// Start indices of turn groups. A group starts at every `User` message; any
/// messages before the first `User` message form group 0.
#[must_use]
pub fn turn_group_starts(messages: &[ChatMessage]) -> Vec<usize> {
    let mut starts = Vec::new();
    for (i, m) in messages.iter().enumerate() {
        if i == 0 || matches!(m, ChatMessage::User { .. }) {
            starts.push(i);
        }
    }
    starts
}

/// Identity of a prefix snapshot (the prefix text differs per thinking mode).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PrefixKey {
    /// `enable_thinking` of the prefix render.
    pub thinking: bool,
}

/// One snapshot of the KV state right after the prefix.
#[derive(Debug, Clone)]
pub struct PrefixSnapshot {
    /// Key.
    pub key: PrefixKey,
    /// Prefix tokens.
    pub tokens: Vec<i32>,
    /// Opaque `llama_state_seq_get_data` bytes for sequence 0.
    pub state: Vec<u8>,
}

/// LRU cache of prefix snapshots.
#[derive(Debug)]
pub struct SnapshotCache {
    cap: usize,
    entries: VecDeque<PrefixSnapshot>,
}

impl SnapshotCache {
    /// New cache holding at most `cap` (at least 1) snapshots.
    #[must_use]
    pub fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            entries: VecDeque::new(),
        }
    }

    /// Look up and mark most recently used.
    pub fn get(&mut self, key: PrefixKey) -> Option<&PrefixSnapshot> {
        let pos = self.entries.iter().position(|e| e.key == key)?;
        let e = self.entries.remove(pos)?;
        self.entries.push_front(e);
        self.entries.front()
    }

    /// Insert as most recently used; returns the evicted key, if any.
    pub fn insert(&mut self, snap: PrefixSnapshot) -> Option<PrefixKey> {
        if let Some(pos) = self.entries.iter().position(|e| e.key == snap.key) {
            self.entries.remove(pos);
        }
        self.entries.push_front(snap);
        if self.entries.len() > self.cap {
            return self.entries.pop_back().map(|e| e.key);
        }
        None
    }

    /// Number of cached snapshots.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the cache is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Total snapshot bytes.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.entries.iter().map(|e| e.state.len()).sum()
    }
}

/// How to bring the KV cache to a prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefillPlan {
    /// Keep the KV cache and prefill `prompt[from..]`.
    Append {
        /// First token to prefill.
        from: usize,
    },
    /// Clear, restore the prefix snapshot, prefill `prompt[prefix_len..]`.
    Restore,
}

/// Tokens currently materialized in sequence 0 of the KV cache.
#[derive(Debug, Default, Clone)]
pub struct KvTracker {
    tokens: Vec<i32>,
    key: Option<PrefixKey>,
}

impl KvTracker {
    /// Plan for a prompt under `key`.
    #[must_use]
    pub fn plan(&self, key: PrefixKey, prompt: &[i32]) -> PrefillPlan {
        if self.key == Some(key)
            && !self.tokens.is_empty()
            && self.tokens.len() < prompt.len()
            && prompt.starts_with(&self.tokens)
        {
            PrefillPlan::Append {
                from: self.tokens.len(),
            }
        } else {
            PrefillPlan::Restore
        }
    }

    /// Reset to exactly the prefix tokens of `key`.
    pub fn reset_to(&mut self, key: PrefixKey, prefix: &[i32]) {
        self.key = Some(key);
        self.tokens.clear();
        self.tokens.extend_from_slice(prefix);
    }

    /// Record tokens appended to the KV cache.
    pub fn extend(&mut self, toks: &[i32]) {
        self.tokens.extend_from_slice(toks);
    }

    /// Forget the KV contents (after an aborted or failed decode).
    pub fn invalidate(&mut self) {
        self.key = None;
        self.tokens.clear();
    }

    /// Tokens currently tracked.
    #[must_use]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Whether nothing is tracked.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }
}

/// Incremental UTF-8 assembly of token bytes. Incomplete trailing sequences
/// are held back; invalid bytes become U+FFFD.
#[derive(Debug, Default, Clone)]
pub struct Utf8Stream {
    buf: Vec<u8>,
}

impl Utf8Stream {
    /// Push bytes; returns the newly completed text.
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.buf.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.buf) {
                Ok(s) => {
                    out.push_str(s);
                    self.buf.clear();
                    return out;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    out.push_str(std::str::from_utf8(&self.buf[..valid]).unwrap_or_default());
                    match e.error_len() {
                        None => {
                            self.buf.drain(..valid);
                            return out;
                        }
                        Some(bad) => {
                            out.push('\u{FFFD}');
                            self.buf.drain(..valid + bad);
                        }
                    }
                }
            }
        }
    }

    /// Flush any held-back bytes as U+FFFD.
    pub fn finish(&mut self) -> String {
        if self.buf.is_empty() {
            String::new()
        } else {
            self.buf.clear();
            "\u{FFFD}".to_owned()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heuristic_keywords() {
        assert!(needs_thinking("If the build fails, then retry"));
        assert!(needs_thinking("Compare these two plans"));
        assert!(needs_thinking("Check the logs BEFORE restarting"));
        assert!(!needs_thinking("gift ideas"));
        assert!(!needs_thinking("iffy thenceforth comparisons"));
        // Keywords of other languages are not part of the heuristic.
        assert!(!needs_thinking("Si le test échoue, alors relance"));
        assert!(!needs_thinking("Wenn es regnet, dann bleibe ich"));
    }

    #[test]
    fn heuristic_tags_are_caller_supplied() {
        let tags = ["CPU", "GPU", "RAM"];
        assert!(needs_thinking_with_tags("move load from CPU to GPU", &tags));
        assert!(needs_thinking_with_tags("unless RAM is low", &tags));
        assert!(!needs_thinking_with_tags("what is my CPU usage", &tags));
        assert!(!needs_thinking_with_tags("CPU CPU CPU", &tags));
        // Whole words, case-sensitive.
        assert!(!needs_thinking_with_tags("move cpu to gpu", &tags));
        assert!(!needs_thinking_with_tags("CPUs and GPUs", &tags));
        // Tags may contain `_` and `-`; boundaries are non-alphanumeric.
        let tags = ["x86-64", "swap_used", "GPU"];
        assert!(needs_thinking_with_tags("x86-64 swap_used", &tags));
        assert!(needs_thinking_with_tags("(x86-64) on the GPU.", &tags));
        assert!(!needs_thinking_with_tags("x86-64x swap_used", &tags));
        assert!(!needs_thinking_with_tags("x86-64 swap_used2", &tags));
        assert!(needs_thinking_with_tags("CPU_GPU", &["CPU", "GPU"]));
        assert!(!needs_thinking_with_tags("CPU GPU", &["", "CPU"]));
        // Without tags, only keywords count.
        assert!(!needs_thinking_with_tags("move load from CPU to GPU", &[]));
        assert!(!needs_thinking("move load from CPU to GPU"));
    }

    #[test]
    fn resolve_modes() {
        assert!(!resolve_thinking(ThinkingMode::Off, Some("if then")));
        assert!(resolve_thinking(ThinkingMode::On, None));
        assert!(resolve_thinking(ThinkingMode::Heuristic, Some("compare")));
        assert!(!resolve_thinking(ThinkingMode::Heuristic, None));
    }

    #[test]
    fn turn_groups_cut_on_user() {
        let u = |s: &str| ChatMessage::User { content: s.into() };
        let a = |s: &str| ChatMessage::Assistant {
            content: s.into(),
            tool_calls: vec![],
        };
        let t = ChatMessage::Tool {
            name: "x".into(),
            content: "y".into(),
        };
        let msgs = vec![u("1"), a("1"), u("2"), a("2"), t, u("3")];
        assert_eq!(turn_group_starts(&msgs), vec![0, 2, 5]);
        assert_eq!(turn_group_starts(&[a("0"), u("1")]), vec![0, 1]);
    }

    #[test]
    fn kv_plan_append_and_restore() {
        let k = PrefixKey { thinking: false };
        let mut kv = KvTracker::default();
        assert_eq!(kv.plan(k, &[1, 2, 3]), PrefillPlan::Restore);
        kv.reset_to(k, &[1, 2]);
        assert_eq!(kv.plan(k, &[1, 2, 3]), PrefillPlan::Append { from: 2 });
        assert_eq!(kv.plan(k, &[1, 2]), PrefillPlan::Restore);
        assert_eq!(kv.plan(k, &[1, 9, 3]), PrefillPlan::Restore);
        assert_eq!(
            kv.plan(PrefixKey { thinking: true }, &[1, 2, 3]),
            PrefillPlan::Restore
        );
        kv.invalidate();
        assert_eq!(kv.plan(k, &[1, 2, 3]), PrefillPlan::Restore);
    }

    #[test]
    fn snapshot_lru() {
        let mk = |t| PrefixSnapshot {
            key: PrefixKey { thinking: t },
            tokens: vec![],
            state: vec![0; 4],
        };
        let mut c = SnapshotCache::new(1);
        assert_eq!(c.insert(mk(false)), None);
        assert_eq!(c.insert(mk(true)), Some(PrefixKey { thinking: false }));
        assert!(c.get(PrefixKey { thinking: false }).is_none());
        assert!(c.get(PrefixKey { thinking: true }).is_some());
        assert_eq!(c.bytes(), 4);
    }

    #[test]
    fn utf8_stream_holds_partial_sequences() {
        let mut s = Utf8Stream::default();
        let e = "é".as_bytes();
        assert_eq!(s.push(&e[..1]), "");
        assert_eq!(s.push(&e[1..]), "é");
        assert_eq!(s.push(b"a\xffb"), "a\u{FFFD}b");
        assert_eq!(s.push(&"€".as_bytes()[..2]), "");
        assert_eq!(s.finish(), "\u{FFFD}");
    }
}
