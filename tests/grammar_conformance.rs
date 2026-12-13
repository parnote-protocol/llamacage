// SPDX-License-Identifier: MIT OR Apache-2.0

//! Gemma 4 native tool-call grammar and parser conformance.
//!
//! The grammar is exercised through the real `llguidance` matcher, token by
//! token, over a byte-level token environment with `<|tool_call>`,
//! `<tool_call|>`, and `<|"|>` as special tokens; with
//! `LLAMACAGE_TEST_GGUF` set it is also run over the real Gemma 4 vocabulary.

use llamacage::backend_llama::VocabOnly;
use llamacage::grammar::{
    self, Constraint, GateAction, Phase, Piece, PieceAssembler, STRING_DELIM, TOOL_CALL_CLOSE,
    TOOL_CALL_OPEN, TokenClass, ToolCallGate,
};
use llamacage::{EngineError, ParamKind, ToolChoice, ToolParam, ToolSpec};
use toktrie::{TokEnv, TokenId};

fn p(name: &str, kind: ParamKind, required: bool) -> ToolParam {
    ToolParam {
        name: name.into(),
        description: format!("{name} parameter"),
        kind,
        required,
    }
}

fn tools() -> Vec<ToolSpec> {
    vec![
        ToolSpec {
            name: "send_message".into(),
            description: "Send a message.".into(),
            params: vec![
                p("text", ParamKind::String, true),
                p("recipient", ParamKind::String, true),
                p("urgent", ParamKind::Boolean, false),
            ],
        },
        ToolSpec {
            name: "get_metric".into(),
            description: "Metric.".into(),
            params: vec![p(
                "metric",
                ParamKind::Enum {
                    values: vec!["CPU".into(), "GPU".into(), "DISK".into(), "RAM".into()],
                },
                true,
            )],
        },
        ToolSpec {
            name: "set_limit".into(),
            description: "Limit.".into(),
            params: vec![
                p("percent", ParamKind::Integer, true),
                p("ratio", ParamKind::Number, false),
            ],
        },
        ToolSpec {
            name: "list_metrics".into(),
            description: "No arguments.".into(),
            params: vec![],
        },
        ToolSpec {
            name: "filter".into(),
            description: "All optional.".into(),
            params: vec![
                p("a", ParamKind::String, false),
                p("b", ParamKind::Integer, false),
                p("c", ParamKind::Boolean, false),
            ],
        },
    ]
}

struct Env {
    env: TokEnv,
    specials: Vec<(String, TokenId)>,
    eos: TokenId,
}

fn byte_env() -> Env {
    let names = [TOOL_CALL_OPEN, TOOL_CALL_CLOSE, STRING_DELIM];
    let (env, ids) = grammar::byte_level_tok_env(&names);
    let eos = env.tok_trie().eos_token();
    Env {
        env,
        specials: names.iter().map(|s| (*s).to_owned()).zip(ids).collect(),
        eos,
    }
}

fn encode(env: &Env, text: &str) -> Vec<TokenId> {
    let mut out = Vec::new();
    for piece in grammar::pieces_from_text(text) {
        match piece {
            Piece::Special(s) => out.push(env.specials.iter().find(|(n, _)| *n == s).unwrap().1),
            Piece::Text(t) => out.extend(t.bytes().map(TokenId::from)),
        }
    }
    out
}

/// Feed tokens through a fresh matcher; `Ok(complete)` or `Err(index)` of the
/// first rejected token.
fn run(env: &TokEnv, eos: TokenId, lark: &str, tokens: &[TokenId]) -> Result<bool, usize> {
    let factory = grammar::parser_factory(env).unwrap();
    let mut m = grammar::new_matcher(&factory, lark).unwrap();
    for (i, &t) in tokens.iter().enumerate() {
        let mask = m.compute_mask().unwrap();
        assert_eq!(mask.len(), env.tok_trie().vocab_size());
        if !mask.is_allowed(t) {
            return Err(i);
        }
        m.consume_token(t).unwrap();
    }
    Ok(grammar::matcher_complete(&mut m, eos))
}

fn accepts(env: &Env, lark: &str, text: &str) -> bool {
    matches!(run(&env.env, env.eos, lark, &encode(env, text)), Ok(true))
}

const Q: &str = STRING_DELIM;

#[test]
fn grammar_accepts_valid_calls() {
    let env = byte_env();
    let g = grammar::build_tool_grammar(&tools()).unwrap();
    let ok = [
        format!("<|tool_call>call:get_metric{{metric:{Q}CPU{Q}}}<tool_call|>"),
        format!(
            "<|tool_call>call:send_message{{recipient:{Q}Alex{Q},text:{Q}Preis < 5 EUR? \"Ja\", sicher!{Q}}}<tool_call|>"
        ),
        format!(
            "<|tool_call>call:send_message{{recipient:{Q}Zoé{Q},text:{Q}Élise: crème brûlée, ½ prix {{}}: <b>ok</b>{Q},urgent:true}}<tool_call|>"
        ),
        format!("<|tool_call>call:send_message{{recipient:{Q}{Q},text:{Q}{Q}}}<tool_call|>"),
        format!(
            "<|tool_call>call:send_message{{recipient:{Q}a\nb{Q},text:{Q}<|'|>?{Q}}}<tool_call|>"
        ),
        "<|tool_call>call:set_limit{percent:50}<tool_call|>".to_owned(),
        "<|tool_call>call:set_limit{percent:-3,ratio:0.25}<tool_call|>".to_owned(),
        "<|tool_call>call:set_limit{percent:0,ratio:1e-3}<tool_call|>".to_owned(),
        "<|tool_call>call:list_metrics{}<tool_call|>".to_owned(),
        "<|tool_call>call:filter{}<tool_call|>".to_owned(),
        format!("<|tool_call>call:filter{{a:{Q}x{Q}}}<tool_call|>"),
        "<|tool_call>call:filter{b:1,c:false}<tool_call|>".to_owned(),
        format!("<|tool_call>call:filter{{a:{Q}x{Q},c:true}}<tool_call|>"),
    ];
    for s in &ok {
        assert!(accepts(&env, &g, s), "should accept: {s}");
    }
}

#[test]
fn grammar_rejects_invalid_calls() {
    let env = byte_env();
    let g = grammar::build_tool_grammar(&tools()).unwrap();
    let bad = [
        // unsorted keys
        format!("<|tool_call>call:send_message{{text:{Q}x{Q},recipient:{Q}y{Q}}}<tool_call|>"),
        // missing required
        format!("<|tool_call>call:send_message{{recipient:{Q}y{Q}}}<tool_call|>"),
        // unknown key
        format!("<|tool_call>call:get_metric{{metric:{Q}CPU{Q},extra:1}}<tool_call|>"),
        // unknown function
        "<|tool_call>call:delete_all{}<tool_call|>".to_owned(),
        // enum outside the set
        format!("<|tool_call>call:get_metric{{metric:{Q}SWAP{Q}}}<tool_call|>"),
        // string where integer expected
        format!("<|tool_call>call:set_limit{{percent:{Q}50{Q}}}<tool_call|>"),
        // non-integer
        "<|tool_call>call:set_limit{percent:5.5}<tool_call|>".to_owned(),
        "<|tool_call>call:set_limit{percent:007}<tool_call|>".to_owned(),
        // JSON-style quotes instead of the special delimiter
        "<|tool_call>call:get_metric{metric:\"CPU\"}<tool_call|>".to_owned(),
        // the delimiter as plain text does not open or close a string
        "(built at byte level below)".to_owned(),
        // duplicate key
        "<|tool_call>call:filter{b:1,b:2}<tool_call|>".to_owned(),
        // whitespace is not part of the native syntax
        format!("<|tool_call>call:get_metric{{ metric:{Q}CPU{Q}}}<tool_call|>"),
        // missing open token
        format!("call:get_metric{{metric:{Q}CPU{Q}}}<tool_call|>"),
    ];
    for (i, s) in bad.iter().enumerate() {
        let toks = if i == 9 {
            // Build the plain-text delimiter variant at byte level explicitly.
            let mut t = encode(&env, "<|tool_call>call:get_metric{metric:");
            t.extend("<|\"|>CPU<|\"|>".bytes().map(TokenId::from));
            t.extend(encode(&env, "}<tool_call|>"));
            t
        } else {
            encode(&env, s)
        };
        assert!(
            !matches!(run(&env.env, env.eos, &g, &toks), Ok(true)),
            "should reject #{i}: {s}"
        );
    }
}

#[test]
fn grammar_fast_forwards_forced_tokens() {
    let env = byte_env();
    let single = vec![tools().remove(1)];
    let g = grammar::build_tool_grammar(&single).unwrap();
    let factory = grammar::parser_factory(&env.env).unwrap();
    let mut m = grammar::new_matcher(&factory, &g).unwrap();
    m.consume_token(env.specials[0].1).unwrap();
    let ff = m.consume_ff_tokens();
    let forced: Vec<u8> = ff.iter().filter_map(|&t| u8::try_from(t).ok()).collect();
    assert_eq!(
        String::from_utf8(forced).unwrap(),
        "call:get_metric{metric:"
    );
}

#[test]
fn grammar_validation_errors() {
    let mut t = tools();
    t[0].name = "Bad-Name".into();
    assert!(matches!(
        grammar::build_tool_grammar(&t),
        Err(EngineError::InvalidRequest { .. })
    ));
    let mut t = tools();
    t.push(t[0].clone());
    assert!(grammar::build_tool_grammar(&t).is_err());
    let mut t = tools();
    t[1].params[0].kind = ParamKind::Enum {
        values: vec!["<|tool_call>".into()],
    };
    assert!(grammar::build_tool_grammar(&t).is_err());
    assert!(grammar::build_tool_grammar(&[]).is_err());
}

#[test]
fn parser_accepts_and_types_arguments() {
    let t = tools();
    let c = grammar::parse_tool_call_text(
        &format!(
            "<|tool_call>call:send_message{{recipient:{Q}Zoé{Q},text:{Q}Preis < 5 EUR? \"Ja\", {{sicher}}!{Q},urgent:true}}<tool_call|>"
        ),
        &t,
    )
    .unwrap();
    assert_eq!(c.name, "send_message");
    assert_eq!(c.args["recipient"], "Zoé");
    assert_eq!(c.args["text"], "Preis < 5 EUR? \"Ja\", {sicher}!");
    assert_eq!(c.args["urgent"], true);
    let c = grammar::parse_tool_call_text(
        "<|tool_call>call:set_limit{percent:-3,ratio:0.25}<tool_call|>",
        &t,
    )
    .unwrap();
    assert_eq!(c.args["percent"], -3);
    assert_eq!(c.args["ratio"], 0.25);
    let c =
        grammar::parse_tool_call_text("<|tool_call>call:list_metrics{}<tool_call|>", &t).unwrap();
    assert!(c.args.is_empty());
}

#[test]
fn parser_treats_lookalike_text_as_data() {
    let t = tools();
    // The value contains the delimiter *text*, delivered as a text piece.
    let pieces = vec![
        Piece::Special(TOOL_CALL_OPEN.into()),
        Piece::Text("call:send_message{recipient:".into()),
        Piece::Special(STRING_DELIM.into()),
        Piece::Text("a<|\"|>b<tool_call|>".into()),
        Piece::Special(STRING_DELIM.into()),
        Piece::Text(",text:".into()),
        Piece::Special(STRING_DELIM.into()),
        Piece::Text("x".into()),
        Piece::Special(STRING_DELIM.into()),
        Piece::Text("}".into()),
        Piece::Special(TOOL_CALL_CLOSE.into()),
    ];
    let c = grammar::parse_tool_call(&pieces, &t).unwrap();
    assert_eq!(c.args["recipient"], "a<|\"|>b<tool_call|>");
}

#[test]
fn parser_rejects_strict_violations() {
    let t = tools();
    let bad = [
        format!("<|tool_call>call:send_message{{text:{Q}x{Q},recipient:{Q}y{Q}}}<tool_call|>"),
        format!("<|tool_call>call:send_message{{recipient:{Q}y{Q}}}<tool_call|>"),
        format!("<|tool_call>call:get_metric{{metric:{Q}SWAP{Q}}}<tool_call|>"),
        format!("<|tool_call>call:get_metric{{metric:{Q}CPU{Q},x:1}}<tool_call|>"),
        "<|tool_call>call:set_limit{percent:1.5}<tool_call|>".to_owned(),
        "<|tool_call>call:set_limit{percent:yes}<tool_call|>".to_owned(),
        "<|tool_call>call:nope{}<tool_call|>".to_owned(),
        "<|tool_call>call:list_metrics{}<tool_call|>trailing".to_owned(),
        format!("<|tool_call>call:get_metric{{metric:{Q}CPU}}<tool_call|>"),
        "call:list_metrics{}<tool_call|>".to_owned(),
    ];
    for s in &bad {
        let r = grammar::parse_tool_call_text(s, &t);
        assert!(
            matches!(r, Err(EngineError::ToolParse { .. })),
            "should reject {s}: {r:?}"
        );
    }
}

#[test]
fn gate_auto_lazy_activation() {
    let mut g = ToolCallGate::new(false, ToolChoice::Auto, false);
    assert_eq!(g.phase(), Phase::Answer);
    assert_eq!(
        g.constraint(),
        Constraint::Free {
            ban_tool_call: false,
            ban_thought_open: true
        }
    );
    assert_eq!(g.on_token(TokenClass::Other), GateAction::Continue);
    assert_eq!(
        g.on_token(TokenClass::ToolCallOpen),
        GateAction::EnterToolCall
    );
    assert_eq!(g.phase(), Phase::ToolCall);
    assert_eq!(g.on_token(TokenClass::Other), GateAction::FeedGrammar);
}

#[test]
fn gate_required_and_none() {
    let g = ToolCallGate::new(false, ToolChoice::Required, false);
    assert_eq!(g.phase(), Phase::ToolCall);
    let mut g = ToolCallGate::new(false, ToolChoice::None, false);
    assert_eq!(
        g.constraint(),
        Constraint::Free {
            ban_tool_call: true,
            ban_thought_open: true
        }
    );
    assert_eq!(g.on_token(TokenClass::ToolCallOpen), GateAction::Continue);
    assert_eq!(g.on_token(TokenClass::Eog), GateAction::Stop);
}

#[test]
fn gate_thinking_activates_grammar_after_channel_close() {
    let mut g = ToolCallGate::new(true, ToolChoice::Required, false);
    assert_eq!(g.phase(), Phase::MaybeThought);
    assert_eq!(
        g.constraint(),
        Constraint::Grammar {
            allow_thought_open: true
        }
    );
    assert_eq!(g.on_token(TokenClass::ThoughtOpen), GateAction::Continue);
    assert_eq!(g.phase(), Phase::InThought);
    // Inside the thought block the tool-call token is masked.
    assert_eq!(
        g.constraint(),
        Constraint::Free {
            ban_tool_call: true,
            ban_thought_open: true
        }
    );
    assert_eq!(g.on_token(TokenClass::Other), GateAction::Continue);
    assert_eq!(g.on_token(TokenClass::ThoughtClose), GateAction::Continue);
    assert_eq!(g.phase(), Phase::ToolCall);
    assert_eq!(
        g.constraint(),
        Constraint::Grammar {
            allow_thought_open: false
        }
    );

    // Thinking requested but the model skips the thought block.
    let mut g = ToolCallGate::new(true, ToolChoice::Auto, false);
    assert_eq!(g.on_token(TokenClass::Other), GateAction::Continue);
    assert_eq!(g.phase(), Phase::Answer);
    let mut g = ToolCallGate::new(true, ToolChoice::Required, false);
    assert_eq!(
        g.on_token(TokenClass::ToolCallOpen),
        GateAction::FeedGrammar
    );

    // Generation prompt already opened the thought block (after a tool response).
    let g = ToolCallGate::new(true, ToolChoice::Auto, true);
    assert_eq!(g.phase(), Phase::InThought);
}

#[test]
fn gguf_vocab_grammar_round_trip() {
    let Some(path) = std::env::var_os("LLAMACAGE_TEST_GGUF") else {
        eprintln!("skipped: LLAMACAGE_TEST_GGUF not set");
        return;
    };
    let v = VocabOnly::load(std::path::Path::new(&path)).unwrap();
    let env = v.tok_env();
    let eos = env.tok_trie().eos_token();
    let g = grammar::build_tool_grammar(&tools()).unwrap();
    let text = format!(
        "<|tool_call>call:send_message{{recipient:{Q}Zoé{Q},text:{Q}Prix < 5 € ? « Oui », une crème brûlée ! 日本語 한국어{Q}}}<tool_call|>"
    );
    let toks: Vec<TokenId> = v
        .tokenize(&text, true)
        .unwrap()
        .into_iter()
        .map(|t| TokenId::try_from(t).unwrap())
        .collect();
    assert_eq!(run(&env, eos, &g, &toks), Ok(true));
    // The plain-text spelling of the delimiter is rejected by the grammar.
    let fake: Vec<TokenId> = v
        .tokenize("<|tool_call>", true)
        .unwrap()
        .into_iter()
        .chain(
            v.tokenize("call:get_metric{metric:<|\"|>CPU<|\"|>}", false)
                .unwrap(),
        )
        .map(|t| TokenId::try_from(t).unwrap())
        .collect();
    assert!(!matches!(run(&env, eos, &g, &fake), Ok(true)));

    // Fast-forward over the real vocabulary yields canonical model tokens.
    let single = vec![tools().remove(1)];
    let g1 = grammar::build_tool_grammar(&single).unwrap();
    let factory = grammar::parser_factory(&env).unwrap();
    let mut m = grammar::new_matcher(&factory, &g1).unwrap();
    let open = TokenId::try_from(v.special_id(TOOL_CALL_OPEN).unwrap()).unwrap();
    m.consume_token(open).unwrap();
    let ff: Vec<i32> = m
        .consume_ff_tokens()
        .into_iter()
        .map(|t| i32::try_from(t).unwrap())
        .collect();
    // The enum value opens with the special delimiter, which is forced too.
    assert_eq!(
        ff,
        v.tokenize("call:get_metric{metric:<|\"|>", true).unwrap()
    );
    eprintln!("ff tokens after <|tool_call>: {ff:?}");
}

/// Every gate mode against an adversarial sampler that ends the answer
/// whenever the Free-phase allowlist permits it, opens a thought whenever
/// the grammar permits it, and otherwise closes a thought or emits text.
/// `Required` must never finish with a plain stop (zero tool calls).
#[test]
fn gate_matrix_required_never_stops_and_free_specials_are_an_allowlist() {
    // (thinking, opens_thought): Off, On, and On with an opened thought.
    for (thinking, opens_thought) in [(false, false), (true, false), (true, true)] {
        for choice in [ToolChoice::Auto, ToolChoice::Required, ToolChoice::None] {
            let mut g = ToolCallGate::new(thinking, choice, opens_thought);
            let mut stopped = false;
            let mut grammar_reached = false;
            for _ in 0..64 {
                let class = match g.constraint() {
                    Constraint::Grammar {
                        allow_thought_open: true,
                    } => TokenClass::ThoughtOpen,
                    Constraint::Grammar {
                        allow_thought_open: false,
                    } => {
                        grammar_reached = true;
                        break;
                    }
                    Constraint::Free {
                        ban_tool_call,
                        ban_thought_open,
                    } => {
                        let phase = g.phase();
                        let allow = grammar::free_specials(
                            phase,
                            choice,
                            ban_tool_call,
                            ban_thought_open,
                            true,
                        );
                        let ctx = format!("{thinking}/{opens_thought}/{choice:?}/{phase:?}");
                        // Allowlist invariants per phase.
                        assert_eq!(allow.channel_close, phase == Phase::InThought, "{ctx}");
                        if phase == Phase::InThought {
                            assert!(!allow.tool_call_open && !allow.channel_open, "{ctx}");
                        }
                        if choice == ToolChoice::None {
                            assert!(!allow.tool_call_open, "{ctx}");
                        }
                        if phase == Phase::InThought && choice == ToolChoice::Required {
                            assert!(!allow.eog, "{ctx}: required may not stop in a thought");
                        }
                        // Without a tool grammar, `<|tool_call>` is never open.
                        assert!(
                            !grammar::free_specials(
                                phase,
                                choice,
                                ban_tool_call,
                                ban_thought_open,
                                false
                            )
                            .tool_call_open,
                            "{ctx}"
                        );
                        if allow.eog {
                            TokenClass::Eog
                        } else if allow.channel_close {
                            TokenClass::ThoughtClose
                        } else {
                            TokenClass::Other
                        }
                    }
                };
                if g.on_token(class) == GateAction::Stop {
                    stopped = true;
                    break;
                }
            }
            let ctx = format!("thinking {thinking}, opens_thought {opens_thought}, {choice:?}");
            if choice == ToolChoice::Required {
                assert!(!stopped, "{ctx}: Required finished with Stop");
                assert!(grammar_reached, "{ctx}: Required never reached the grammar");
            } else {
                assert!(stopped, "{ctx}: the adversary could not end the answer");
                assert!(!grammar_reached, "{ctx}");
            }
        }
    }
}

fn utf8_tools() -> Vec<ToolSpec> {
    vec![ToolSpec {
        name: "say".into(),
        description: "Say something.".into(),
        params: vec![
            p(
                "mood",
                ParamKind::Enum {
                    values: vec!["héllo".into(), "€uro".into(), "日本".into(), "🦀".into()],
                },
                true,
            ),
            p("text", ParamKind::String, true),
        ],
    }]
}

/// Feed `text` one raw byte at a time (every multi-byte character is split
/// across "tokens").
fn push_bytes(asm: &mut PieceAssembler, text: &str) {
    for b in text.as_bytes() {
        asm.push_text_bytes(std::slice::from_ref(b));
    }
}

#[test]
fn split_multibyte_utf8_round_trips_through_byte_assembly() {
    let t = utf8_tools();
    let env = byte_env();
    let g = grammar::build_tool_grammar(&t).unwrap();
    for (text, mood) in [
        ("é", "héllo"),
        ("€ 5", "€uro"),
        ("日本語のテキスト", "日本"),
        ("🦀 crab 🦀", "🦀"),
    ] {
        let mut asm = PieceAssembler::default();
        asm.push_special(TOOL_CALL_OPEN).unwrap();
        push_bytes(&mut asm, "call:say{mood:");
        asm.push_special(Q).unwrap();
        push_bytes(&mut asm, mood);
        asm.push_special(Q).unwrap();
        push_bytes(&mut asm, ",text:");
        asm.push_special(Q).unwrap();
        push_bytes(&mut asm, text);
        asm.push_special(Q).unwrap();
        push_bytes(&mut asm, "}");
        asm.push_special(TOOL_CALL_CLOSE).unwrap();
        let pieces = asm.finish().unwrap();
        let call = grammar::parse_tool_call(&pieces, &t).unwrap();
        assert_eq!(call.args["text"], text);
        assert_eq!(call.args["mood"], mood);
        let rendered = serde_json::to_string(&call).unwrap();
        assert!(!rendered.contains('\u{FFFD}'), "{rendered}");
        // The grammar admits the same bytes (non-ASCII enum included).
        let s = format!("<|tool_call>call:say{{mood:{Q}{mood}{Q},text:{Q}{text}{Q}}}<tool_call|>");
        assert!(accepts(&env, &g, &s), "{s}");
    }
    // Invalid UTF-8 is a parse error, never a silent replacement character.
    let mut asm = PieceAssembler::default();
    asm.push_special(TOOL_CALL_OPEN).unwrap();
    asm.push_text_bytes(&[0xC3]);
    assert!(matches!(
        asm.push_special(Q),
        Err(EngineError::ToolParse { .. })
    ));
    let mut asm = PieceAssembler::default();
    asm.push_text_bytes(&[0xE2, 0x82]);
    assert!(matches!(asm.finish(), Err(EngineError::ToolParse { .. })));
}

#[test]
fn numeric_scalars_are_bounded_to_valid_values() {
    let env = byte_env();
    let t = tools();
    let g = grammar::build_tool_grammar(&t).unwrap();
    let call = |percent: &str, ratio: &str| {
        format!("<|tool_call>call:set_limit{{percent:{percent},ratio:{ratio}}}<tool_call|>")
    };
    for (percent, ratio) in [
        ("1", "1e99"),
        ("-999999999999999999", "-2.5E-10"),
        ("0", "123456789012345678.12345678901234567e-99"),
    ] {
        let s = call(percent, ratio);
        assert!(accepts(&env, &g, &s), "{s}");
        // Whatever the grammar admits, the parser accepts as finite values.
        let c = grammar::parse_tool_call_text(&s, &t).unwrap();
        assert!(c.args["ratio"].as_f64().unwrap().is_finite());
        assert!(c.args["percent"].is_i64());
    }
    for (percent, ratio) in [
        ("1", "1e100"),
        ("1", "1e999"),
        ("1", "1e-999"),
        ("1234567890123456789", "1"),
    ] {
        let s = call(percent, ratio);
        assert!(!accepts(&env, &g, &s), "grammar must refuse {s}");
    }
    // Enum declarations: no empty or duplicate values.
    for values in [vec![String::new()], vec!["a".into(), "a".into()]] {
        let bad = vec![ToolSpec {
            name: "pick".into(),
            description: "x".into(),
            params: vec![p("v", ParamKind::Enum { values }, true)],
        }];
        assert!(matches!(
            grammar::validate_tools(&bad),
            Err(EngineError::InvalidRequest { .. })
        ));
    }
}
