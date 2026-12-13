// SPDX-License-Identifier: MIT OR Apache-2.0

//! Gemma 4 chat template rendering into typed segments.
//!
//! The template (from GGUF `tokenizer.chat_template`, or the vendored pinned
//! copy) is rendered with `minijinja` using Hugging Face semantics
//! (`trim_blocks`, `lstrip_blocks`, Python string and dict methods).
//!
//! Every untrusted string (user messages, tool results, prior model text,
//! tool-call argument strings) is replaced by an opaque private-use sentinel
//! before rendering. The rendered text is then split on the sentinels into
//! [`Segment::TrustedScaffold`] (template text, system prompt, tool
//! declarations) and [`Segment::UntrustedText`]. The backend tokenizes
//! scaffold with `parse_special = true` and untrusted text with
//! `parse_special = false`, so hostile text containing `<|tool_call>` can
//! never become a control token.

#![forbid(unsafe_code)]

use minijinja::{Environment, Error as JinjaError, ErrorKind, Value, context};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value as Json, json};
use sha2::{Digest, Sha256};

use crate::download::hex;
use crate::grammar::valid_ident;
use crate::{ChatMessage, EngineError, ParamKind, ToolCall, ToolSpec};

/// The vendored pinned Gemma 4 chat template.
pub const VENDORED_TEMPLATE: &str = include_str!("../assets/gemma4_chat_template.jinja");

const OPEN: char = '\u{E000}';
const CLOSE: char = '\u{E001}';

/// Generation prompt that opens the model turn.
pub const MODEL_TURN_OPEN: &str = "<|turn>model\n";
/// Generation prompt suffix that opens a thought block after a tool response.
pub const THOUGHT_OPEN: &str = "<|channel>thought\n";

/// A typed piece of the rendered prompt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Segment {
    /// Template-produced text and app-authored system or tool declarations.
    /// Tokenized with `parse_special = true`.
    TrustedScaffold(String),
    /// User, tool, or model-produced text. Tokenized with `parse_special = false`.
    UntrustedText(String),
}

impl Segment {
    /// The segment text.
    #[must_use]
    pub fn text(&self) -> &str {
        match self {
            Self::TrustedScaffold(s) | Self::UntrustedText(s) => s,
        }
    }
}

/// Concatenate segment texts.
#[must_use]
pub fn join(segments: &[Segment]) -> String {
    segments.iter().map(Segment::text).collect()
}

/// Where the active template came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TemplateOrigin {
    /// `assets/gemma4_chat_template.jinja`.
    Vendored,
    /// `tokenizer.chat_template` of the loaded GGUF.
    Gguf,
}

/// Inputs of one render.
#[derive(Debug, Clone, Copy)]
pub struct RenderInput<'a> {
    /// Trusted system prompt (may be empty).
    pub system_prompt: &'a str,
    /// Tools (rendered in the given order; callers pass them sorted).
    pub tools: &'a [ToolSpec],
    /// Conversation after the system prompt.
    pub messages: &'a [ChatMessage],
    /// Gemma 4 `enable_thinking`.
    pub enable_thinking: bool,
    /// Append the generation prompt.
    pub add_generation_prompt: bool,
}

/// A rendered prompt split into the byte-stable prefix and the conversation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptParts {
    /// System plus tool prefix (all trusted scaffold).
    pub prefix: String,
    /// Everything after the prefix.
    pub conversation: Vec<Segment>,
    /// The generation prompt left an open thought block (`<|channel>thought\n`).
    pub opens_thought: bool,
}

/// A compiled chat template.
#[derive(Debug)]
pub struct ChatTemplate {
    env: Environment<'static>,
    sha256: String,
    origin: TemplateOrigin,
    bos_token: String,
}

fn template_err(e: &JinjaError) -> EngineError {
    let mut message = e.to_string();
    let mut src = std::error::Error::source(e);
    while let Some(inner) = src {
        message.push_str(": ");
        message.push_str(&inner.to_string());
        src = inner.source();
    }
    EngineError::Template { message }
}

fn sanitize(s: &str) -> String {
    s.replace([OPEN, CLOSE], "\u{FFFD}")
}

/// Every Gemma 4 structural token the template, the grammar, and the decode
/// loop depend on. Model load fails if any is missing from the vocabulary's
/// special-token set, and trusted inputs may not contain them.
pub const GEMMA4_STRUCTURAL_TOKENS: [&str; 14] = [
    "<bos>",
    "<eos>",
    "<|turn>",
    "<turn|>",
    "<|think|>",
    "<|channel>",
    "<channel|>",
    "<|tool>",
    "<tool|>",
    "<|tool_call>",
    "<tool_call|>",
    "<|tool_response>",
    "<tool_response|>",
    "<|\"|>",
];

/// Whether a token text looks like Gemma markup (`<|...>` or `<...|>`). Such
/// tokens are treated as special regardless of their GGUF attributes.
#[must_use]
pub fn is_markup_token_text(text: &[u8]) -> bool {
    text.len() > 2
        && text.first() == Some(&b'<')
        && text.last() == Some(&b'>')
        && (text.get(1) == Some(&b'|') || text.get(text.len() - 2) == Some(&b'|'))
}

/// Trusted inputs (system prompt, tool names and descriptions) become
/// scaffold tokenized with `parse_special = true`, so they must not carry
/// sentinels, structural tokens, or any Gemma markup delimiter (`<|`, `|>`).
/// The backend additionally rejects any special token text of the loaded
/// vocabulary (for example `<pad>` or `<unused0>`) in trusted strings.
fn check_trusted(label: &str, s: &str) -> Result<(), EngineError> {
    if s.contains([OPEN, CLOSE]) {
        return Err(EngineError::Template {
            message: format!("{label} contains reserved private-use characters"),
        });
    }
    if let Some(t) = GEMMA4_STRUCTURAL_TOKENS.iter().find(|t| s.contains(*t)) {
        return Err(EngineError::Template {
            message: format!("{label} contains the structural token {t}"),
        });
    }
    if s.contains("<|") || s.contains("|>") {
        return Err(EngineError::Template {
            message: format!("{label} contains a markup delimiter (<| or |>)"),
        });
    }
    Ok(())
}

fn bad_replay(message: String) -> EngineError {
    EngineError::InvalidRequest { message }
}

/// Strictly validate a replayed tool call against the configured tools:
/// the name and every key must be identifiers, the tool and each key must
/// be declared, each value must match its declared type (and enum), and
/// every required parameter must be present (as in
/// [`crate::grammar::parse_tool_call`]).
fn validate_replayed_call(call: &ToolCall, tools: &[ToolSpec]) -> Result<(), EngineError> {
    if !valid_ident(&call.name) {
        return Err(bad_replay(format!(
            "replayed tool call name {:?} is not an identifier",
            call.name
        )));
    }
    let tool = tools.iter().find(|t| t.name == call.name).ok_or_else(|| {
        bad_replay(format!(
            "replayed tool call to unknown tool {:?}",
            call.name
        ))
    })?;
    for (k, v) in &call.args {
        if !valid_ident(k) {
            return Err(bad_replay(format!(
                "replayed argument key {k:?} of {} is not an identifier",
                call.name
            )));
        }
        let param = tool.params.iter().find(|p| &p.name == k).ok_or_else(|| {
            bad_replay(format!(
                "replayed argument {k:?} is not a parameter of {}",
                call.name
            ))
        })?;
        let ok = match (&param.kind, v) {
            (ParamKind::String, Json::String(_)) | (ParamKind::Boolean, Json::Bool(_)) => true,
            (ParamKind::Integer, Json::Number(n)) => n.is_i64(),
            (ParamKind::Number, Json::Number(n)) => n.as_f64().is_some_and(f64::is_finite),
            (ParamKind::Enum { values }, Json::String(s)) => values.contains(s),
            _ => false,
        };
        if !ok {
            return Err(bad_replay(format!(
                "replayed argument {}.{k} does not match its declared type",
                call.name
            )));
        }
    }
    for p in &tool.params {
        if p.required && !call.args.contains_key(&p.name) {
            return Err(bad_replay(format!(
                "replayed tool call {} lacks the required argument {}",
                call.name, p.name
            )));
        }
    }
    Ok(())
}

/// Validate a replayed tool result name: an identifier of a configured tool.
fn validate_tool_result_name(name: &str, tools: &[ToolSpec]) -> Result<(), EngineError> {
    if !valid_ident(name) || !tools.iter().any(|t| t.name == name) {
        return Err(bad_replay(format!(
            "tool result names {name:?}, which is not a configured tool"
        )));
    }
    Ok(())
}

struct Untrusted {
    originals: Vec<String>,
}

impl Untrusted {
    /// Replace a non-empty string with a sentinel. Empty strings stay empty so
    /// the template's emptiness checks behave exactly as on the real value.
    fn wrap(&mut self, s: &str) -> String {
        if s.is_empty() {
            return String::new();
        }
        let idx = self.originals.len();
        self.originals.push(sanitize(s));
        format!("{OPEN}{idx}{CLOSE}")
    }
}

fn param_json(kind: &ParamKind, description: &str) -> Json {
    let mut m = Map::new();
    m.insert("description".into(), json!(description));
    match kind {
        ParamKind::String => {
            m.insert("type".into(), json!("string"));
        }
        ParamKind::Integer => {
            m.insert("type".into(), json!("integer"));
        }
        ParamKind::Number => {
            m.insert("type".into(), json!("number"));
        }
        ParamKind::Boolean => {
            m.insert("type".into(), json!("boolean"));
        }
        ParamKind::Enum { values } => {
            m.insert("type".into(), json!("string"));
            m.insert("enum".into(), json!(values));
        }
    }
    Json::Object(m)
}

/// OpenAI-style function JSON consumed by the Gemma 4 template.
#[must_use]
pub fn tool_json(tool: &ToolSpec) -> Json {
    let mut params: Vec<_> = tool.params.iter().collect();
    params.sort_by(|a, b| a.name.cmp(&b.name));
    let mut props = Map::new();
    for p in &params {
        props.insert(p.name.clone(), param_json(&p.kind, &p.description));
    }
    let required: Vec<&str> = params
        .iter()
        .filter(|p| p.required)
        .map(|p| p.name.as_str())
        .collect();
    json!({
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": {
                "type": "object",
                "properties": Json::Object(props),
                "required": required,
            }
        }
    })
}

fn messages_json(
    system_prompt: &str,
    tools: &[ToolSpec],
    messages: &[ChatMessage],
    u: &mut Untrusted,
) -> Result<Vec<Json>, EngineError> {
    let mut out = Vec::with_capacity(messages.len() + 1);
    if !system_prompt.is_empty() {
        out.push(json!({"role": "system", "content": system_prompt}));
    }
    let mut call_seq = 0usize;
    for m in messages {
        match m {
            ChatMessage::User { content } => {
                out.push(json!({"role": "user", "content": u.wrap(content.trim())}));
            }
            ChatMessage::Assistant {
                content,
                tool_calls,
            } => {
                let mut obj = Map::new();
                obj.insert("role".into(), json!("assistant"));
                obj.insert("content".into(), json!(u.wrap(content.trim())));
                if !tool_calls.is_empty() {
                    let mut calls = Vec::with_capacity(tool_calls.len());
                    for c in tool_calls {
                        validate_replayed_call(c, tools)?;
                        let mut args = Map::new();
                        for (k, v) in &c.args {
                            let v = match v {
                                Json::String(s) => json!(u.wrap(s)),
                                // Numbers and booleans were type checked above.
                                _ => v.clone(),
                            };
                            args.insert(k.clone(), v);
                        }
                        calls.push(json!({
                            "id": format!("call_{call_seq}"),
                            "type": "function",
                            "function": {"name": c.name, "arguments": Json::Object(args)},
                        }));
                        call_seq += 1;
                    }
                    obj.insert("tool_calls".into(), Json::Array(calls));
                }
                out.push(Json::Object(obj));
            }
            ChatMessage::Tool { name, content } => {
                validate_tool_result_name(name, tools)?;
                out.push(json!({"role": "tool", "name": name, "content": u.wrap(content)}));
            }
        }
    }
    Ok(out)
}

fn split_sentinels(rendered: &str, originals: &[String]) -> Result<Vec<Segment>, EngineError> {
    let mut seen = vec![false; originals.len()];
    let mut out = Vec::new();
    let mut rest = rendered;
    while let Some(start) = rest.find(OPEN) {
        if start > 0 {
            out.push(Segment::TrustedScaffold(rest[..start].to_owned()));
        }
        let after = &rest[start + OPEN.len_utf8()..];
        let end = after.find(CLOSE).ok_or_else(|| EngineError::Template {
            message: "unterminated untrusted sentinel".to_owned(),
        })?;
        let idx: usize = after[..end].parse().map_err(|_| EngineError::Template {
            message: "malformed untrusted sentinel".to_owned(),
        })?;
        let slot = seen.get_mut(idx).ok_or_else(|| EngineError::Template {
            message: "unknown untrusted sentinel".to_owned(),
        })?;
        if *slot {
            return Err(EngineError::Template {
                message: "template duplicated untrusted content".to_owned(),
            });
        }
        *slot = true;
        out.push(Segment::UntrustedText(originals[idx].clone()));
        rest = &after[end + CLOSE.len_utf8()..];
    }
    if rest.contains(CLOSE) {
        return Err(EngineError::Template {
            message: "stray untrusted sentinel terminator".to_owned(),
        });
    }
    if !rest.is_empty() {
        out.push(Segment::TrustedScaffold(rest.to_owned()));
    }
    if seen.iter().any(|s| !s) {
        return Err(EngineError::Template {
            message: "template dropped untrusted content (unsupported message order?)".to_owned(),
        });
    }
    Ok(out)
}

impl ChatTemplate {
    /// Compile a template source.
    ///
    /// # Errors
    /// Syntax errors in the template.
    pub fn new(
        source: String,
        origin: TemplateOrigin,
        bos_token: &str,
    ) -> Result<Self, EngineError> {
        let sha256 = hex(&Sha256::digest(source.as_bytes()));
        let mut env = Environment::new();
        let syntax = minijinja::syntax::SyntaxConfig::builder()
            .trim_blocks(true)
            .lstrip_blocks(true)
            .build()
            .map_err(|e| template_err(&e))?;
        env.set_syntax(syntax);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function(
            "raise_exception",
            |msg: String| -> Result<Value, JinjaError> {
                Err(JinjaError::new(ErrorKind::InvalidOperation, msg))
            },
        );
        env.add_template_owned("chat", source)
            .map_err(|e| template_err(&e))?;
        Ok(Self {
            env,
            sha256,
            origin,
            bos_token: bos_token.to_owned(),
        })
    }

    /// The vendored pinned template with `<bos>`.
    ///
    /// # Errors
    /// Never in practice (the vendored template is tested).
    pub fn vendored() -> Result<Self, EngineError> {
        Self::new(
            VENDORED_TEMPLATE.to_owned(),
            TemplateOrigin::Vendored,
            "<bos>",
        )
    }

    /// Lowercase hex SHA-256 of the template source.
    #[must_use]
    pub fn sha256(&self) -> &str {
        &self.sha256
    }

    /// Origin of the template source.
    #[must_use]
    pub fn origin(&self) -> TemplateOrigin {
        self.origin
    }

    fn render_raw(
        &self,
        input: &RenderInput<'_>,
        u: &mut Untrusted,
    ) -> Result<String, EngineError> {
        check_trusted("system prompt", input.system_prompt)?;
        let mut tools = Vec::with_capacity(input.tools.len());
        for t in input.tools {
            check_trusted("tool name", &t.name)?;
            check_trusted("tool description", &t.description)?;
            for p in &t.params {
                check_trusted("parameter name", &p.name)?;
                check_trusted("parameter description", &p.description)?;
                if let ParamKind::Enum { values } = &p.kind {
                    for v in values {
                        check_trusted("enum value", v)?;
                    }
                }
            }
            tools.push(tool_json(t));
        }
        let messages = messages_json(input.system_prompt, input.tools, input.messages, u)?;
        let tmpl = self
            .env
            .get_template("chat")
            .map_err(|e| template_err(&e))?;
        tmpl.render(context! {
            messages => Value::from(minijinja::value::Serde(&messages)),
            tools => Value::from(minijinja::value::Serde(&tools)),
            bos_token => self.bos_token.as_str(),
            add_generation_prompt => input.add_generation_prompt,
            enable_thinking => input.enable_thinking,
        })
        .map_err(|e| template_err(&e))
    }

    /// Render into typed segments.
    ///
    /// # Errors
    /// Template failures, reserved characters in trusted input, or a template
    /// that drops or duplicates untrusted content.
    pub fn render(&self, input: &RenderInput<'_>) -> Result<Vec<Segment>, EngineError> {
        let mut u = Untrusted {
            originals: Vec::new(),
        };
        let rendered = self.render_raw(input, &mut u)?;
        split_sentinels(&rendered, &u.originals)
    }

    /// Render the byte-stable system plus tool prefix (no conversation).
    ///
    /// # Errors
    /// See [`ChatTemplate::render`].
    pub fn render_prefix(
        &self,
        system_prompt: &str,
        tools: &[ToolSpec],
        enable_thinking: bool,
    ) -> Result<String, EngineError> {
        let segs = self.render(&RenderInput {
            system_prompt,
            tools,
            messages: &[],
            enable_thinking,
            add_generation_prompt: false,
        })?;
        let mut out = String::new();
        for s in segs {
            match s {
                Segment::TrustedScaffold(t) => out.push_str(&t),
                Segment::UntrustedText(_) => {
                    return Err(EngineError::Template {
                        message: "prefix contains untrusted text".to_owned(),
                    });
                }
            }
        }
        Ok(out)
    }

    /// Render a full prompt and split off the byte-stable prefix.
    ///
    /// # Errors
    /// Fails when the full render does not start with the prefix render
    /// (the prefix would not be byte-stable) or on any render error.
    pub fn render_parts(&self, input: &RenderInput<'_>) -> Result<PromptParts, EngineError> {
        let prefix = self.render_prefix(input.system_prompt, input.tools, input.enable_thinking)?;
        let segments = self.render(input)?;
        let mut conversation = Vec::with_capacity(segments.len());
        let mut need = prefix.as_str();
        for seg in segments {
            if need.is_empty() {
                conversation.push(seg);
                continue;
            }
            match seg {
                Segment::TrustedScaffold(t) => {
                    if t.len() <= need.len() {
                        if !need.starts_with(&t) {
                            return Err(not_stable());
                        }
                        need = &need[t.len()..];
                    } else {
                        if !t.starts_with(need) {
                            return Err(not_stable());
                        }
                        conversation.push(Segment::TrustedScaffold(t[need.len()..].to_owned()));
                        need = "";
                    }
                }
                Segment::UntrustedText(_) => return Err(not_stable()),
            }
        }
        if !need.is_empty() {
            return Err(not_stable());
        }
        let opens_thought = matches!(conversation.last(), Some(Segment::TrustedScaffold(t)) if t.ends_with(THOUGHT_OPEN));
        Ok(PromptParts {
            prefix,
            conversation,
            opens_thought,
        })
    }
}

fn not_stable() -> EngineError {
    EngineError::Template {
        message: "full render does not start with the byte-stable prefix".to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ToolParam;
    use serde_json::json;

    fn tool() -> ToolSpec {
        let param = |name: &str, kind: ParamKind, required: bool| ToolParam {
            name: name.to_owned(),
            description: String::new(),
            kind,
            required,
        };
        ToolSpec {
            name: "send_message".to_owned(),
            description: String::new(),
            params: vec![
                param("recipient", ParamKind::String, true),
                param("text", ParamKind::String, true),
                param("urgent", ParamKind::Boolean, false),
            ],
        }
    }

    fn call(args: &[(&str, Json)]) -> ToolCall {
        ToolCall {
            name: "send_message".to_owned(),
            args: args
                .iter()
                .map(|(k, v)| ((*k).to_owned(), v.clone()))
                .collect(),
        }
    }

    /// A replayed call must carry every required argument, exactly like a
    /// generated call checked by `parse_tool_call`.
    #[test]
    fn replayed_calls_must_carry_every_required_argument() {
        let tools = [tool()];
        let full = call(&[("recipient", json!("bob")), ("text", json!("hi"))]);
        validate_replayed_call(&full, &tools).unwrap();
        let optional = call(&[
            ("recipient", json!("bob")),
            ("text", json!("hi")),
            ("urgent", json!(true)),
        ]);
        validate_replayed_call(&optional, &tools).unwrap();
        for missing in [
            call(&[("recipient", json!("bob"))]),
            call(&[("text", json!("hi")), ("urgent", json!(false))]),
            call(&[]),
        ] {
            let e = validate_replayed_call(&missing, &tools).unwrap_err();
            assert_eq!(e.code(), "invalid_request", "{missing:?}");
            assert!(e.to_string().contains("required argument"), "{e}");
        }
    }
}
