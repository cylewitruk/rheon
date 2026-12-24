//! Calls as `<function=NAME>` blocks under each setting, and argument text read as typed values, on the made-up tokenizer.

use rheon_chat::{
    ArgumentError, BySchema, Cause, FunctionBlocks, Grammar, JsonOrText, MarkupError, Names,
    Problem, RawCall, Reader as _, Repeats, Reply, Spacing, Tagged, Trim, Typing,
    testing::{self, CALL, CALL_END, TAGS},
};
use rheon_tokens::{Specials, Tokens};
use serde_json::{Value, json};
use std::{assert_matches, convert::Infallible};

/// The name and pairs `grammar` reads from a call's `text`, or why it can't.
fn parse<G: Grammar>(grammar: &G, tokens: &Tokens, text: &str) -> Result<RawCall, G::ParseError> {
    grammar.parse(tokens, &encode(tokens, text))
}

fn encode(tokens: &Tokens, text: &str) -> Vec<u32> {
    tokens.encode(text, Specials::Plain).unwrap()
}

fn pairs(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
    pairs
        .iter()
        .map(|&(key, value)| (key.to_owned(), value.to_owned()))
        .collect()
}

#[test]
fn loose_blocks_drop_white_space_and_keep_every_pair() {
    let tokens = testing::tokens();
    let grammar = FunctionBlocks::new(Spacing::Loose, Names::OneLine, Repeats::Each, BySchema);

    // White space around the call and each value is dropped; text between parameters is skipped.
    let text = " \n<function=get_weather><parameter=city>\n  Paris \n</parameter> skipped \
                <parameter=city>Lyon</parameter>\n</function>\n\n";
    let (name, read) = parse(&grammar, &tokens, text).unwrap();
    assert_eq!(name, "get_weather");
    assert_eq!(read, pairs(&[("city", "Paris"), ("city", "Lyon")]));

    // A name is one line without `>`, and not empty.
    assert!(parse(&grammar, &tokens, "<function=>\n</function>").is_err());
    assert!(parse(&grammar, &tokens, "<function=a\nb>\n</function>").is_err());
    assert_eq!(
        parse(&grammar, &tokens, "text <function=f></function>"),
        Err(MarkupError::Function)
    );
}

#[test]
fn line_blocks_keep_values_as_written_and_a_repeated_keys_last_value() {
    let tokens = testing::tokens();
    let typing = JsonOrText {
        text_if_string: false,
    };
    let grammar = FunctionBlocks::new(Spacing::Lines, Names::Shortest, Repeats::LastValue, typing);

    // One line break around the call, after its header and around each value; `\r\n` counts as one.
    let text = "\n<function=f>\n<parameter=a>\nx\n</parameter>\r\n<parameter=b>\n 1 \n</parameter>\n\
                <parameter=a>\n y\n</parameter>\n</function>\n";
    let (name, read) = parse(&grammar, &tokens, text).unwrap();
    assert_eq!(name, "f");
    assert_eq!(read, pairs(&[("a", " y"), ("b", " 1 ")]));

    // A name may be empty or span lines; the markup's line breaks may not be missing or doubled.
    assert_eq!(
        parse(&grammar, &tokens, "\n<function=>\n</function>\n")
            .unwrap()
            .0,
        ""
    );
    assert_eq!(
        parse(&grammar, &tokens, "\n<function=a\nb>\n</function>\n")
            .unwrap()
            .0,
        "a\nb"
    );
    assert!(parse(&grammar, &tokens, "<function=f>\n</function>\n").is_err());
    assert_eq!(
        parse(&grammar, &tokens, "\n<function=f>\n</function>\n\n"),
        Err(MarkupError::Lines)
    );
}

#[test]
fn values_coerce_as_transformers_coerces_them() {
    let typed = |raw: &str, schema: Value| BySchema.value(raw, Some(&schema));
    let of = |name: &str| json!({ "type": name });

    assert_eq!(
        typed("9223372036854775808", of("integer")).unwrap(),
        json!(9_223_372_036_854_775_808_u64)
    );
    assert!(typed("123456789012345678901234567890", of("integer")).is_err());
    assert_eq!(typed("3", of("integer")).unwrap(), json!(3));
    assert_eq!(typed("3.0", of("integer")).unwrap(), json!(3));
    assert_eq!(typed("3.5", of("integer")).unwrap(), json!("3.5"));
    assert_eq!(typed("2", of("number")).unwrap(), json!(2));
    assert_eq!(typed("2.0", of("number")).unwrap(), json!(2.0));
    assert_eq!(typed("True", of("boolean")).unwrap(), json!(true));
    assert_eq!(typed("0", of("boolean")).unwrap(), json!(false));
    assert_eq!(typed("None", of("null")).unwrap(), json!(null));
    assert_eq!(
        typed("[1]", json!({"type": ["object", "array"]})).unwrap(),
        json!([1])
    );
    assert_eq!(typed("x", of("string")).unwrap(), json!("x"));

    // The declared types are tried in order, and `nullable` adds `null` after them.
    assert_eq!(
        typed("1", json!({"type": ["integer", "boolean"]})).unwrap(),
        json!(1)
    );
    assert_eq!(
        typed("1", json!({"type": ["boolean", "integer"]})).unwrap(),
        json!(true)
    );
    let nullable = json!({"anyOf": [{"type": "integer"}], "nullable": true});
    assert_eq!(typed("4", nullable.clone()).unwrap(), json!(4));
    assert_eq!(typed("None", nullable).unwrap(), json!(null));

    // Without a schema, the text.
    assert_eq!(BySchema.value("4", None).unwrap(), json!("4"));
}

#[test]
fn json_or_text_keeps_text_for_a_string_schema_only_where_asked() {
    let string = json!({"type": "string"});
    let blind = JsonOrText {
        text_if_string: false,
    };
    let by_string = JsonOrText {
        text_if_string: true,
    };

    assert_eq!(blind.value("1", Some(&string)).unwrap(), json!(1));
    assert_eq!(
        blind.value("{\"a\": [1]}", None).unwrap(),
        json!({"a": [1]})
    );
    assert_eq!(blind.value("Paris", None).unwrap(), json!("Paris"));
    assert_eq!(by_string.value("1", Some(&string)).unwrap(), json!("1"));
    assert_eq!(
        by_string
            .value("1", Some(&json!({"type": "integer"})))
            .unwrap(),
        json!(1)
    );
}

#[test]
fn only_digits_after_a_sign_make_a_whole_number() {
    let typed = |raw: &str, schema: Value| BySchema.value(raw, Some(&schema));
    let integer_or = |name: &str| json!({"type": ["integer", name]});

    // Signs elsewhere, or alone, don't, so the next type is tried.
    for raw in ["2024-01-02", "555-0100", "1+1", "-", "+", "--5", "5-", ""] {
        let text = typed(raw, integer_or("string"));
        assert_eq!(text.as_ref().unwrap(), &json!(raw), "{raw:?}");
        assert_eq!(
            typed(raw, json!({"type": "integer"})).unwrap(),
            text.unwrap(),
            "{raw:?}"
        );
    }
    assert_eq!(typed("-", integer_or("null")).unwrap(), json!("-"));

    assert_eq!(typed("-5", integer_or("string")).unwrap(), json!(-5));
    assert_eq!(typed(" +5 ", integer_or("string")).unwrap(), json!(5));
    // One too large to hold is refused, not read as a later type.
    for raw in [
        "18446744073709551616",
        "+18446744073709551616",
        "-9223372036854775809",
    ] {
        assert!(typed(raw, integer_or("string")).is_err(), "{raw}");
    }
}

/// Each rule that reads JSON, reading `raw` where JSON is expected.
fn as_json(raw: &str) -> [Result<Value, ArgumentError>; 3] {
    let any = json!({"type": ["object", "array"]});
    [false, true]
        .map(|text_if_string| JsonOrText { text_if_string }.value(raw, None))
        .into_iter()
        .chain([BySchema.value(raw, Some(&any))])
        .collect::<Vec<_>>()
        .try_into()
        .unwrap()
}

#[test]
fn whole_numbers_that_json_numbers_here_cant_hold_are_refused() {
    for (number, held) in [
        ("9223372036854775807", Some(json!(i64::MAX))),
        (
            "9223372036854775808",
            Some(json!(9_223_372_036_854_775_808_u64)),
        ),
        ("18446744073709551615", Some(json!(u64::MAX))),
        ("18446744073709551616", None),
        ("99999999999999999999", None),
        ("-9223372036854775808", Some(json!(i64::MIN))),
        ("-9223372036854775809", None),
    ] {
        // At the top, and inside others.
        let alone = JsonOrText::default().value(number, None);
        assert_eq!(alone.ok(), held, "{number}");
        for (raw, held) in [
            (
                format!("[1, {number}]"),
                held.clone().map(|held| json!([1, held])),
            ),
            (
                format!("{{\"a\": {{\"b\":{number}}}, \"c\": 2.5}}"),
                held.map(|held| json!({"a": {"b": held}, "c": 2.5})),
            ),
        ] {
            for got in as_json(&raw) {
                if let Err(reason) = &got {
                    assert_matches!(reason, ArgumentError::Integer(value) if value == number, "{raw}: {reason}");
                }
                assert_eq!(got.ok(), held, "{raw}");
            }
        }
    }
}

#[test]
fn numbers_past_a_floats_range_are_refused() {
    let nines = "9".repeat(310);
    let typed = |raw: &str| JsonOrText::default().value(raw, None);
    for raw in [nines.as_str(), "1e400", "-1e400"] {
        assert!(typed(raw).is_err(), "{raw}");
    }
    for raw in [format!("[1, {nines}]"), r#"{"a": [-1e400]}"#.to_owned()] {
        for got in as_json(&raw) {
            assert!(got.is_err(), "{raw}");
        }
    }
    assert!(
        BySchema
            .value(&nines, Some(&json!({"type": "integer"})))
            .is_err()
    );

    // Every number written counts, also one a later key replaces; text that isn't JSON stays text.
    assert!(typed(r#"{"k": 99999999999999999999, "k": 0}"#).is_err());
    assert_eq!(typed("1e400x").unwrap(), json!("1e400x"));

    // JSON that fails as a value for another reason says its own.
    let surrogate = typed(r#""\uD800""#);
    assert_matches!(surrogate, Err(ArgumentError::Json(_)));
}

#[test]
fn digits_in_text_and_floats_arent_whole_numbers() {
    // In a string or a key, after an escaped quote too.
    let text = r#"{"99999999999999999999": ["99999999999999999999", "\"", "\\", "\" 99999999999999999999"]}"#;
    let held = json!({
        "99999999999999999999": ["99999999999999999999", "\"", "\\", "\" 99999999999999999999"]
    });
    for got in as_json(text) {
        assert_eq!(got.unwrap(), held.clone());
    }
    let quoted = JsonOrText::default().value("\"99999999999999999999\"", None);
    assert_eq!(quoted.unwrap(), json!("99999999999999999999"));

    // A float is one as written: with a point, an exponent or both.
    for got in as_json("[99999999999999999999.0, 1e20, 1E+20, 1.5e20]") {
        assert_eq!(got.unwrap(), json!([1e20, 1e20, 1e20, 1.5e20]));
    }
    // Text that isn't JSON stays text.
    let dashed = JsonOrText::default().value("99999999999999999999-1", None);
    assert_eq!(dashed.unwrap(), json!("99999999999999999999-1"));
}

#[test]
fn a_float_reads_back_as_the_one_written() {
    for x in [
        907.303_832_202_868_9_f64,
        0.1,
        0.300_000_000_000_000_04,
        5e-324,
        2.225_073_858_507_201e-308,
        f64::MIN_POSITIVE,
        f64::MAX,
        -1.0 / 3.0,
    ] {
        let raw = format!("[{x:?}]");
        for got in as_json(&raw) {
            let read = got.unwrap()[0].as_f64().unwrap();
            assert_eq!(read.to_bits(), x.to_bits(), "{raw}");
        }
    }
}

/// Every value kept as its text, as an outside crate would type them.
#[derive(Clone)]
struct AsText;

impl Typing for AsText {
    type Error = Infallible;

    fn value(&self, raw: &str, _schema: Option<&Value>) -> Result<Value, Self::Error> {
        Ok(Value::String(raw.to_owned()))
    }
}

#[test]
fn a_typing_of_ones_own_types_a_calls_values() {
    let tokens = testing::tokens();
    let grammar = FunctionBlocks::new(Spacing::Loose, Names::OneLine, Repeats::Each, AsText);
    let tools = testing::tools("weather");
    let trim = Trim {
        reasoning: false,
        content: false,
    };
    let mut reader = Tagged::new(&tokens, TAGS, grammar, trim, &tools, &[]);

    let mut ids = vec![CALL];
    ids.extend(
        tokens
            .encode(
                "<function=get_weather><parameter=city>Paris</parameter><parameter=days>3</parameter></function>",
                Specials::Plain,
            )
            .unwrap(),
    );
    ids.push(CALL_END);
    let mut events: Vec<_> = ids.iter().flat_map(|&id| reader.push(id)).collect();
    events.extend(reader.end(Cause::Limit));

    // The schema's integer `days` stays text, and validation says so.
    let reply = Reply::from_events(events);
    let call = reply.calls().next().unwrap();
    assert_eq!(
        Value::Object(call.arguments.clone()),
        json!({"city": "Paris", "days": "3"})
    );
    assert!(
        call.problems
            .iter()
            .any(|problem| matches!(problem, Problem::Schema { path, .. } if path == "days")),
        "{:?}",
        call.problems
    );
}
