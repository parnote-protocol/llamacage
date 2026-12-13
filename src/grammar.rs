// SPDX-License-Identifier: MIT OR Apache-2.0

//! Gemma 4 native tool-call grammar, parser, and lazy activation gate.
//!
//! Gemma 4 emits tool calls as
//!
//! ```text
//! <|tool_call>call:FUNC{arg_a:<|"|>text<|"|>,arg_b:42}<tool_call|>
//! ```
//!
//! where `<|tool_call>`, `<tool_call|>` and `<|"|>` are single special
//! tokens and keys appear in ascending byte order. [`build_tool_grammar`]
//! compiles a [`ToolSpec`] list into an `llguidance` Lark grammar that
//! references those control tokens as special tokens (never as text), so
//! string values may contain `<`, quotes, braces, commas, or any UTF-8.
//!
//! [`parse_tool_call`] parses the generated token pieces back into a
//! validated [`ToolCall`]; it works on pieces (special vs text) rather than
//! rendered strings, so text that merely looks like a control token is data.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use llguidance::api::TopLevelGrammar;
use llguidance::{Matcher, ParserFactory};
use toktrie::{TokEnv, TokRxInfo, TokTrie, TokenId, TokenizerEnv};

use crate::{EngineError, ParamKind, ToolCall, ToolChoice, ToolSpec};

/// Opens a tool call.
pub const TOOL_CALL_OPEN: &str = "<|tool_call>";
/// Closes a tool call.
pub const TOOL_CALL_CLOSE: &str = "<tool_call|>";
/// String delimiter inside tool calls.
pub const STRING_DELIM: &str = "<|\"|>";
/// Opens a thought (channel) block.
pub const CHANNEL_OPEN: &str = "<|channel>";
/// Closes a thought (channel) block.
pub const CHANNEL_CLOSE: &str = "<channel|>";
/// Opens a tool response (the model must never emit it in an answer).
pub const TOOL_RESPONSE_OPEN: &str = "<|tool_response>";
/// Opens a new turn.
pub const TURN_OPEN: &str = "<|turn>";
/// Closes a turn.
pub const TURN_CLOSE: &str = "<turn|>";

/// Special tokens the engine depends on.
pub const REQUIRED_SPECIALS: [&str; 5] = [
    TOOL_CALL_OPEN,
    TOOL_CALL_CLOSE,
    STRING_DELIM,
    CHANNEL_OPEN,
    CHANNEL_CLOSE,
];

const MAX_IDENT: usize = 64;

/// Whether `s` is a tool or parameter identifier: `[a-z_][a-z0-9_]*`, at
/// most 64 bytes.
#[must_use]
pub fn valid_ident(s: &str) -> bool {
    let b = s.as_bytes();
    !b.is_empty()
        && b.len() <= MAX_IDENT
        && (b[0].is_ascii_lowercase() || b[0] == b'_')
        && b.iter()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || *c == b'_')
}

fn invalid(message: String) -> EngineError {
    EngineError::InvalidRequest { message }
}

/// Validate tool declarations: identifiers, unique names, non-empty enums,
/// and no control-token text in enum values.
///
/// # Errors
/// [`EngineError::InvalidRequest`] describing the first problem.
pub fn validate_tools(tools: &[ToolSpec]) -> Result<(), EngineError> {
    let mut names = std::collections::BTreeSet::new();
    for t in tools {
        if !valid_ident(&t.name) {
            return Err(invalid(format!("invalid tool name {:?}", t.name)));
        }
        if !names.insert(t.name.as_str()) {
            return Err(invalid(format!("duplicate tool name {:?}", t.name)));
        }
        let mut pnames = std::collections::BTreeSet::new();
        for p in &t.params {
            if !valid_ident(&p.name) {
                return Err(invalid(format!(
                    "invalid parameter name {:?} in {}",
                    p.name, t.name
                )));
            }
            if !pnames.insert(p.name.as_str()) {
                return Err(invalid(format!(
                    "duplicate parameter {:?} in {}",
                    p.name, t.name
                )));
            }
            if let ParamKind::Enum { values } = &p.kind {
                if values.is_empty() {
                    return Err(invalid(format!("empty enum {}.{}", t.name, p.name)));
                }
                let mut seen = std::collections::BTreeSet::new();
                for v in values {
                    if v.is_empty() {
                        return Err(invalid(format!(
                            "empty enum value in {}.{}",
                            t.name, p.name
                        )));
                    }
                    if !seen.insert(v.as_str()) {
                        return Err(invalid(format!(
                            "duplicate enum value {v:?} in {}.{}",
                            t.name, p.name
                        )));
                    }
                    if v.contains("<|") || v.contains("|>") || v.chars().any(char::is_control) {
                        return Err(invalid(format!(
                            "enum value {v:?} in {}.{} contains control text",
                            t.name, p.name
                        )));
                    }
                }
            }
        }
    }
    Ok(())
}

fn lit(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_owned())
}

fn value_expr(kind: &ParamKind) -> String {
    match kind {
        ParamKind::String => format!("{STRING_DELIM} STR {STRING_DELIM}"),
        ParamKind::Integer => "INT".to_owned(),
        ParamKind::Number => "NUM".to_owned(),
        ParamKind::Boolean => "(\"true\" | \"false\")".to_owned(),
        ParamKind::Enum { values } => {
            let alts: Vec<String> = values.iter().map(|v| lit(v)).collect();
            format!("{STRING_DELIM} ({}) {STRING_DELIM}", alts.join(" | "))
        }
    }
}

/// Compile tools into a Lark grammar for exactly one Gemma 4 tool call.
///
/// Keys are sorted; required keys are mandatory, optional keys optional,
/// unknown keys impossible.
///
/// # Errors
/// Invalid tool declarations or an empty tool list.
pub fn build_tool_grammar(tools: &[ToolSpec]) -> Result<String, EngineError> {
    validate_tools(tools)?;
    if tools.is_empty() {
        return Err(invalid("tool grammar needs at least one tool".to_owned()));
    }
    let mut sorted: Vec<&ToolSpec> = tools.iter().collect();
    sorted.sort_by(|a, b| a.name.cmp(&b.name));

    let mut g = String::new();
    g.push_str("%llguidance {}\n\n");
    g.push_str(&format!(
        "start: {TOOL_CALL_OPEN} \"call:\" fcall {TOOL_CALL_CLOSE}\n"
    ));
    let alts: Vec<String> = (0..sorted.len()).map(|i| format!("f{i}")).collect();
    g.push_str(&format!("fcall: {}\n", alts.join(" | ")));

    for (fi, tool) in sorted.iter().enumerate() {
        let mut params: Vec<_> = tool.params.iter().collect();
        params.sort_by(|a, b| a.name.cmp(&b.name));
        let n = params.len();
        let open = lit(&format!("{}{{", tool.name));
        if n == 0 {
            g.push_str(&format!("f{fi}: {open} \"}}\"\n"));
            continue;
        }
        let all_optional = params.iter().all(|p| !p.required);
        if all_optional {
            g.push_str(&format!("f{fi}: {open} (f{fi}_l0_y)? \"}}\"\n"));
        } else {
            g.push_str(&format!("f{fi}: {open} f{fi}_l0_y \"}}\"\n"));
        }
        // f{fi}_l{j}_{y|n}: a non-empty run of params j.. where `y` means no
        // comma before the first present item and `n` means a comma is
        // required. Empty tails are expressed with `?` at the use site, so no
        // rule is nullable. Only reachable rules are emitted.
        let rule = |j: usize, first: bool| format!("f{fi}_l{j}_{}", if first { 'y' } else { 'n' });
        let mut todo = vec![(0usize, true)];
        let mut done = std::collections::BTreeSet::new();
        while let Some((j, first)) = todo.pop() {
            if !done.insert((j, first)) {
                continue;
            }
            let p = params[j];
            let sep = if first { "" } else { "\",\" " };
            let item = format!(
                "{sep}{} {}",
                lit(&format!("{}:", p.name)),
                value_expr(&p.kind)
            );
            let rest_all_optional = params[j + 1..].iter().all(|q| !q.required);
            let take = if j + 1 < n {
                todo.push((j + 1, false));
                if rest_all_optional {
                    format!("{item} ({})?", rule(j + 1, false))
                } else {
                    format!("{item} {}", rule(j + 1, false))
                }
            } else {
                item
            };
            let body = if p.required || j + 1 == n {
                take
            } else {
                todo.push((j + 1, first));
                format!("({take}) | {}", rule(j + 1, first))
            };
            g.push_str(&format!("{}: {body}\n", rule(j, first)));
        }
    }
    // Scalar bounds: integers have at most 18 digits (always an `i64`);
    // numbers have at most 18 integer digits, 17 fraction digits, and a
    // two-digit exponent (`|e| <= 99`), so every admitted value is a finite
    // `f64` (no `1e999` that would pass the grammar and fail the parser).
    g.push_str("\nSTR: /[^\\x00]*/\n");
    g.push_str("INT: /-?(0|[1-9][0-9]{0,17})/\n");
    g.push_str("NUM: /-?(0|[1-9][0-9]{0,17})(\\.[0-9]{1,17})?([eE][+-]?[0-9]{1,2})?/\n");
    Ok(g)
}

/// Create a parser factory for a token environment (quiet logging).
///
/// # Errors
/// Never in practice; kept fallible for `llguidance` API changes.
pub fn parser_factory(tok_env: &TokEnv) -> Result<ParserFactory, EngineError> {
    let mut f = ParserFactory::new_simple(tok_env).map_err(|e| EngineError::Grammar {
        message: e.to_string(),
    })?;
    f.quiet();
    f.set_stderr_log_level(0);
    Ok(f)
}

/// Compile a Lark grammar into a fresh matcher.
///
/// # Errors
/// Grammar compilation errors (unknown special tokens, syntax errors).
pub fn new_matcher(factory: &ParserFactory, lark: &str) -> Result<Matcher, EngineError> {
    let parser = factory.create_parser(TopLevelGrammar::from_lark(lark.to_owned()));
    let m = Matcher::new(parser);
    if let Some(err) = m.get_error() {
        return Err(EngineError::Grammar { message: err });
    }
    Ok(m)
}

/// Whether the matcher has completed its grammar: stopped, or accepting
/// with nothing but end-of-sequence allowed next.
#[must_use]
pub fn matcher_complete(m: &mut Matcher, eos: TokenId) -> bool {
    if m.is_stopped() {
        return true;
    }
    if !m.is_accepting().unwrap_or(false) {
        return false;
    }
    match m.compute_mask() {
        Ok(mask) => mask.iter().all(|t| t == eos),
        Err(_) => true,
    }
}

/// One generated piece: a special token (by name) or decoded text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Piece {
    /// A control token, e.g. `<|"|>`.
    Special(String),
    /// Ordinary text.
    Text(String),
}

/// Assembles generated tool-call tokens into [`Piece`]s from raw token bytes.
///
/// A multi-byte UTF-8 character can be split across several tokens, so the
/// bytes of consecutive text tokens are buffered and decoded only when a
/// special token arrives or the call ends. Invalid UTF-8 is a
/// [`EngineError::ToolParse`] error, never silently replaced by `U+FFFD`.
#[derive(Debug, Default)]
pub struct PieceAssembler {
    pieces: Vec<Piece>,
    pending: Vec<u8>,
}

impl PieceAssembler {
    /// Append the raw bytes of a text token.
    pub fn push_text_bytes(&mut self, bytes: &[u8]) {
        self.pending.extend_from_slice(bytes);
    }

    /// Append a special token (by its exact text).
    ///
    /// # Errors
    /// [`EngineError::ToolParse`] when the buffered text is not UTF-8.
    pub fn push_special(&mut self, name: &str) -> Result<(), EngineError> {
        self.flush()?;
        self.pieces.push(Piece::Special(name.to_owned()));
        Ok(())
    }

    fn flush(&mut self) -> Result<(), EngineError> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let bytes = std::mem::take(&mut self.pending);
        let text = String::from_utf8(bytes)
            .map_err(|e| perr(format!("tool call text is not valid UTF-8: {e}")))?;
        self.pieces.push(Piece::Text(text));
        Ok(())
    }

    /// Finish and return the pieces.
    ///
    /// # Errors
    /// [`EngineError::ToolParse`] when the buffered text is not UTF-8.
    pub fn finish(mut self) -> Result<Vec<Piece>, EngineError> {
        self.flush()?;
        Ok(self.pieces)
    }
}

/// Split trusted rendered text on the Gemma 4 tool-call control strings.
/// Only for trusted text (tests, rendered history); generated output is
/// parsed from token pieces.
#[must_use]
pub fn pieces_from_text(text: &str) -> Vec<Piece> {
    let specials = [TOOL_CALL_OPEN, TOOL_CALL_CLOSE, STRING_DELIM];
    let mut out = Vec::new();
    let mut rest = text;
    'outer: while !rest.is_empty() {
        let mut best: Option<(usize, &str)> = None;
        for s in specials {
            if let Some(i) = rest.find(s)
                && best.is_none_or(|(bi, _)| i < bi)
            {
                best = Some((i, s));
            }
        }
        match best {
            Some((i, s)) => {
                if i > 0 {
                    out.push(Piece::Text(rest[..i].to_owned()));
                }
                out.push(Piece::Special(s.to_owned()));
                rest = &rest[i + s.len()..];
            }
            None => {
                out.push(Piece::Text(rest.to_owned()));
                break 'outer;
            }
        }
    }
    out
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Tok {
    Special(String),
    Ch(char),
}

struct Cursor {
    toks: Vec<Tok>,
    i: usize,
}

fn perr(message: impl Into<String>) -> EngineError {
    EngineError::ToolParse {
        message: message.into(),
    }
}

impl Cursor {
    fn new(pieces: &[Piece]) -> Self {
        let mut toks = Vec::new();
        for p in pieces {
            match p {
                Piece::Special(s) => toks.push(Tok::Special(s.clone())),
                Piece::Text(t) => toks.extend(t.chars().map(Tok::Ch)),
            }
        }
        Self { toks, i: 0 }
    }

    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.i)
    }

    fn special(&mut self, name: &str) -> Result<(), EngineError> {
        match self.toks.get(self.i) {
            Some(Tok::Special(s)) if s == name => {
                self.i += 1;
                Ok(())
            }
            other => Err(perr(format!("expected {name}, found {other:?}"))),
        }
    }

    fn chars(&mut self, s: &str) -> Result<(), EngineError> {
        for c in s.chars() {
            match self.toks.get(self.i) {
                Some(Tok::Ch(x)) if *x == c => self.i += 1,
                other => return Err(perr(format!("expected {c:?}, found {other:?}"))),
            }
        }
        Ok(())
    }

    fn until_char(&mut self, stop: &[char]) -> Result<(String, char), EngineError> {
        let mut out = String::new();
        loop {
            match self.toks.get(self.i) {
                Some(Tok::Ch(c)) if stop.contains(c) => {
                    self.i += 1;
                    return Ok((out, *c));
                }
                Some(Tok::Ch(c)) => {
                    out.push(*c);
                    self.i += 1;
                }
                other => return Err(perr(format!("unexpected {other:?}"))),
            }
        }
    }

    fn string_value(&mut self) -> Result<String, EngineError> {
        self.special(STRING_DELIM)?;
        let mut out = String::new();
        loop {
            match self.toks.get(self.i) {
                Some(Tok::Ch(c)) => {
                    out.push(*c);
                    self.i += 1;
                }
                Some(Tok::Special(s)) if s == STRING_DELIM => {
                    self.i += 1;
                    return Ok(out);
                }
                other => return Err(perr(format!("unterminated string, found {other:?}"))),
            }
        }
    }
}

fn parse_scalar(kind: &ParamKind, raw: &str) -> Result<serde_json::Value, EngineError> {
    match kind {
        ParamKind::Integer => raw
            .parse::<i64>()
            .map(serde_json::Value::from)
            .map_err(|_| perr(format!("invalid integer {raw:?}"))),
        ParamKind::Number => {
            let v: f64 = raw
                .parse()
                .map_err(|_| perr(format!("invalid number {raw:?}")))?;
            serde_json::Number::from_f64(v)
                .map(serde_json::Value::Number)
                .ok_or_else(|| perr(format!("non-finite number {raw:?}")))
        }
        ParamKind::Boolean => match raw {
            "true" => Ok(serde_json::Value::Bool(true)),
            "false" => Ok(serde_json::Value::Bool(false)),
            _ => Err(perr(format!("invalid boolean {raw:?}"))),
        },
        ParamKind::String | ParamKind::Enum { .. } => Err(perr("string value without delimiters")),
    }
}

/// Parse and strictly validate one tool call from generated pieces.
///
/// # Errors
/// [`EngineError::ToolParse`] on any syntax or schema violation: unknown
/// function or key, unsorted or duplicate keys, missing required keys,
/// type mismatch, enum mismatch, or trailing data.
pub fn parse_tool_call(pieces: &[Piece], tools: &[ToolSpec]) -> Result<ToolCall, EngineError> {
    let mut c = Cursor::new(pieces);
    c.special(TOOL_CALL_OPEN)?;
    c.chars("call:")?;
    let (name, _) = c.until_char(&['{'])?;
    let tool = tools
        .iter()
        .find(|t| t.name == name)
        .ok_or_else(|| perr(format!("unknown function {name:?}")))?;
    let mut args = BTreeMap::new();
    if c.peek() == Some(&Tok::Ch('}')) {
        c.i += 1;
    } else {
        let mut last_key: Option<String> = None;
        loop {
            let (key, _) = c.until_char(&[':'])?;
            if last_key.as_ref().is_some_and(|k| *k >= key) {
                return Err(perr(format!("key {key:?} out of order or duplicated")));
            }
            let param = tool
                .params
                .iter()
                .find(|p| p.name == key)
                .ok_or_else(|| perr(format!("unknown argument {key:?} for {name}")))?;
            let (value, end) = match &param.kind {
                ParamKind::String => {
                    let v = c.string_value()?;
                    let (_, end) = c.until_char(&[',', '}']).and_then(|(junk, e)| {
                        if junk.is_empty() {
                            Ok(((), e))
                        } else {
                            Err(perr(format!("junk after string: {junk:?}")))
                        }
                    })?;
                    (serde_json::Value::String(v), end)
                }
                ParamKind::Enum { values } => {
                    let v = c.string_value()?;
                    if !values.contains(&v) {
                        return Err(perr(format!("{v:?} not in enum for {key}")));
                    }
                    let (junk, end) = c.until_char(&[',', '}'])?;
                    if !junk.is_empty() {
                        return Err(perr(format!("junk after enum: {junk:?}")));
                    }
                    (serde_json::Value::String(v), end)
                }
                kind => {
                    let (raw, end) = c.until_char(&[',', '}'])?;
                    (parse_scalar(kind, &raw)?, end)
                }
            };
            args.insert(key.clone(), value);
            last_key = Some(key);
            if end == '}' {
                break;
            }
        }
    }
    c.special(TOOL_CALL_CLOSE)?;
    if c.i != c.toks.len() {
        return Err(perr("trailing data after tool call"));
    }
    for p in &tool.params {
        if p.required && !args.contains_key(&p.name) {
            return Err(perr(format!("missing required argument {}", p.name)));
        }
    }
    Ok(ToolCall { name, args })
}

/// Parse a tool call from trusted rendered text.
///
/// # Errors
/// See [`parse_tool_call`].
pub fn parse_tool_call_text(text: &str, tools: &[ToolSpec]) -> Result<ToolCall, EngineError> {
    parse_tool_call(&pieces_from_text(text), tools)
}

/// Decoding phase of one request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// Thinking enabled; the first token may open a thought block.
    MaybeThought,
    /// Inside `<|channel>...<channel|>`.
    InThought,
    /// Free answer text.
    Answer,
    /// Inside a grammar-constrained tool call.
    ToolCall,
}

/// Masking policy for the next token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Constraint {
    /// Unconstrained except for banned control tokens.
    Free {
        /// Mask `<|tool_call>`.
        ban_tool_call: bool,
        /// Mask `<|channel>`.
        ban_thought_open: bool,
    },
    /// Grammar mask.
    Grammar {
        /// Additionally allow `<|channel>` (thinking with a required call).
        allow_thought_open: bool,
    },
}

/// Which special tokens may be sampled under [`Constraint::Free`]. Every
/// other special token (control, markup, unused, `<bos>`, `<tool_call|>`,
/// `<|"|>`, ...) is masked: the policy is an allowlist.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FreeSpecials {
    /// End-of-generation tokens (`<turn|>`, `<eos>`, `<|turn>`,
    /// `<|tool_response>`).
    pub eog: bool,
    /// `<channel|>` (closes a thought block).
    pub channel_close: bool,
    /// `<|tool_call>` (only when a tool grammar exists).
    pub tool_call_open: bool,
    /// `<|channel>` (opens a thought block).
    pub channel_open: bool,
}

/// The Free-phase special-token allowlist for a phase and policy.
///
/// With [`ToolChoice::Required`] inside a thought block, end-of-generation
/// is masked, so a required call can never end as a plain stop: the model
/// must close the thought and then emit the grammar-constrained call.
#[must_use]
pub fn free_specials(
    phase: Phase,
    choice: ToolChoice,
    ban_tool_call: bool,
    ban_thought_open: bool,
    has_grammar: bool,
) -> FreeSpecials {
    FreeSpecials {
        eog: !(phase == Phase::InThought && choice == ToolChoice::Required),
        channel_close: phase == Phase::InThought,
        tool_call_open: !ban_tool_call && has_grammar,
        channel_open: !ban_thought_open,
    }
}

/// Classification of a sampled token for the gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenClass {
    /// `<|tool_call>`.
    ToolCallOpen,
    /// `<|channel>`.
    ThoughtOpen,
    /// `<channel|>`.
    ThoughtClose,
    /// End of generation (`<turn|>`, `<eos>`, `<|turn>`, `<|tool_response>`).
    Eog,
    /// Anything else.
    Other,
}

/// What the backend must do with the sampled token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateAction {
    /// Emit or route the token per the current phase and continue.
    Continue,
    /// Create the matcher if needed, feed this token to it, and continue in
    /// the tool-call phase.
    EnterToolCall,
    /// Feed the token to the active matcher.
    FeedGrammar,
    /// Stop: natural end of the answer.
    Stop,
}

/// Lazy grammar activation state machine.
///
/// - `ToolChoice::Auto`: free text; `<|tool_call>` activates the grammar.
/// - `ToolChoice::Required`: the answer is the grammar from its first token.
/// - `ToolChoice::None`: `<|tool_call>` is masked.
/// - Thinking: the grammar activates only after `<channel|>` closes the
///   thought block; `<|tool_call>` is masked inside the thought.
#[derive(Debug, Clone)]
pub struct ToolCallGate {
    choice: ToolChoice,
    thinking: bool,
    phase: Phase,
}

impl ToolCallGate {
    /// New gate. `opens_thought` is true when the generation prompt already
    /// opened a thought block (`<|channel>thought\n`).
    #[must_use]
    pub fn new(thinking: bool, choice: ToolChoice, opens_thought: bool) -> Self {
        let mut g = Self {
            choice,
            thinking,
            phase: Phase::Answer,
        };
        g.phase = if opens_thought {
            Phase::InThought
        } else if thinking {
            Phase::MaybeThought
        } else {
            g.after_thought()
        };
        g
    }

    fn after_thought(&self) -> Phase {
        if self.choice == ToolChoice::Required {
            Phase::ToolCall
        } else {
            Phase::Answer
        }
    }

    /// Current phase.
    #[must_use]
    pub fn phase(&self) -> Phase {
        self.phase
    }

    /// Masking policy for the next token.
    #[must_use]
    pub fn constraint(&self) -> Constraint {
        let ban_tool_call = self.choice == ToolChoice::None;
        match self.phase {
            Phase::MaybeThought => {
                if self.choice == ToolChoice::Required {
                    Constraint::Grammar {
                        allow_thought_open: true,
                    }
                } else {
                    Constraint::Free {
                        ban_tool_call,
                        ban_thought_open: false,
                    }
                }
            }
            Phase::InThought => Constraint::Free {
                ban_tool_call: true,
                ban_thought_open: true,
            },
            Phase::Answer => Constraint::Free {
                ban_tool_call,
                ban_thought_open: true,
            },
            Phase::ToolCall => Constraint::Grammar {
                allow_thought_open: false,
            },
        }
    }

    /// Advance on a sampled token.
    pub fn on_token(&mut self, class: TokenClass) -> GateAction {
        match self.phase {
            Phase::MaybeThought => {
                if class == TokenClass::ThoughtOpen {
                    self.phase = Phase::InThought;
                    return GateAction::Continue;
                }
                self.phase = self.after_thought();
                self.on_token(class)
            }
            Phase::InThought => match class {
                TokenClass::ThoughtClose => {
                    self.phase = self.after_thought();
                    GateAction::Continue
                }
                TokenClass::Eog => GateAction::Stop,
                _ => GateAction::Continue,
            },
            Phase::Answer => match class {
                TokenClass::ToolCallOpen if self.choice != ToolChoice::None => {
                    self.phase = Phase::ToolCall;
                    GateAction::EnterToolCall
                }
                TokenClass::Eog => GateAction::Stop,
                _ => GateAction::Continue,
            },
            Phase::ToolCall => GateAction::FeedGrammar,
        }
    }

    /// Whether thinking was requested.
    #[must_use]
    pub fn thinking(&self) -> bool {
        self.thinking
    }
}

/// Single-byte vocabulary: greedy tokenization is the only tokenization, so
/// it is canonical and `llguidance` may fast-forward forced tokens.
struct ByteTokEnv {
    trie: TokTrie,
}

impl TokenizerEnv for ByteTokEnv {
    fn tok_trie(&self) -> &TokTrie {
        &self.trie
    }

    fn tokenize_bytes(&self, s: &[u8]) -> Vec<TokenId> {
        self.trie.greedy_tokenize(s)
    }

    fn tokenize_is_canonical(&self) -> bool {
        true
    }
}

/// Byte-level token environment for offline grammar tests: tokens `0..=254`
/// are single bytes, `255` is unused, then one token per special name, then
/// `<eos>`. Returns the environment and the special token ids in order.
#[doc(hidden)]
#[must_use]
pub fn byte_level_tok_env(specials: &[&str]) -> (TokEnv, Vec<TokenId>) {
    let mut words: Vec<Vec<u8>> = (0u16..256)
        .map(|b| {
            if b == 0xff {
                Vec::new()
            } else {
                vec![u8::try_from(b).unwrap_or(0)]
            }
        })
        .collect();
    let mut ids = Vec::with_capacity(specials.len());
    for s in specials {
        ids.push(TokenId::try_from(words.len()).unwrap_or(0));
        let mut w = vec![TokTrie::SPECIAL_TOKEN_MARKER];
        w.extend_from_slice(s.as_bytes());
        words.push(w);
    }
    let eos = TokenId::try_from(words.len()).unwrap_or(0);
    let mut w = vec![TokTrie::SPECIAL_TOKEN_MARKER];
    w.extend_from_slice(b"<eos>");
    words.push(w);
    let info = TokRxInfo::new(u32::try_from(words.len()).unwrap_or(0), eos);
    let trie = TokTrie::from(&info, &words);
    (Arc::new(ByteTokEnv { trie }), ids)
}
