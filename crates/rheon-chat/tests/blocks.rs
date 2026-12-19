//! Calls as `<function=NAME>` blocks under each setting, and argument text read as typed values, on the made-up tokenizer.

use rheon_chat::{
    BySchema, Cause, FunctionBlocks, Grammar, JsonOrText, Names, Reader as _, Repeats, Reply,
    Spacing, Tagged, Trim, Typing,
    testing::{self, CALL, CALL_END, TAGS},
};
use rheon_tokens::{Specials, Tokens};
use serde_json::{Value, json};

/// The name and pairs `grammar` reads from a call's `text`, or why it can't.
fn parse<G: Grammar>(
    grammar: &G,
    tokens: &Tokens,
    text: &str,
) -> Result<(String, Vec<(String, String)>), String> {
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
        Err("not `<function=NAME>…</function>`".into())
    );
}

#[test]
fn line_blocks_keep_values_as_written_and_a_repeated_keys_last_value() {
    let tokens = testing::tokens();
    let typing = JsonOrText {
        text_if_string: false,
    };
    let grammar = FunctionBlocks::new(Spacing::Lines, Names::Shortest, Repeats::LastValue, typing)
        .malformed_as("its reference's words");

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
        Err("its reference's words".into())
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

/// Every value kept as its text, as an outside crate would type them.
#[derive(Clone)]
struct AsText;

impl Typing for AsText {
    fn value(&self, raw: &str, _schema: Option<&Value>) -> Result<Value, String> {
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
        call.problems.iter().any(|problem| problem.contains("days")),
        "{:?}",
        call.problems
    );
}
