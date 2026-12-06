//! JSON and text as Python writes them, which is what the authors' encoders and templates put in a prompt: `json.dumps(…,
//! ensure_ascii=False)` and `str(…)`.

use std::fmt::Write as _;

use serde_json::Value;

/// `json.dumps(value, ensure_ascii=ensure_ascii, indent=indent)`, with Python's default separators: `", "` and `": "`, or `","`
/// and `": "` when indented; keys in their order, Python's float spelling (`1e-05`, `1.0`, `-0.0`), no HTML escaping.
pub fn dumps(value: &Value, ensure_ascii: bool, indent: Option<usize>) -> String {
    dumps_with(
        value,
        &Dumps {
            ensure_ascii,
            indent,
            ..Dumps::default()
        },
    )
}

/// The arguments of Python's `json.dumps` that templates pass.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Dumps {
    /// Non-ASCII characters escaped.
    pub ensure_ascii: bool,
    /// Spaces a level, if indented.
    pub indent: Option<usize>,
    /// The item and key separators, if not Python's defaults.
    pub separators: Option<(String, String)>,
    /// Keys sorted.
    pub sort_keys: bool,
}

/// `json.dumps(value, …)` with `options`.
pub fn dumps_with(value: &Value, options: &Dumps) -> String {
    let (item, key) = options.separators.clone().unwrap_or_else(|| {
        let item = if options.indent.is_some() { "," } else { ", " };
        (item.to_owned(), ": ".to_owned())
    });
    let mut out = String::new();
    write_json(
        &mut out,
        value,
        &Writer {
            options,
            item: &item,
            key: &key,
        },
        0,
    );
    out
}

struct Writer<'a> {
    options: &'a Dumps,
    item: &'a str,
    key: &'a str,
}

fn write_json(out: &mut String, value: &Value, writer: &Writer<'_>, depth: usize) {
    let (ascii, indent) = (writer.options.ensure_ascii, writer.options.indent);
    let newline = |out: &mut String, depth: usize| {
        if let Some(width) = indent {
            out.push('\n');
            out.extend(std::iter::repeat_n(' ', width * depth));
        }
    };
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&number(n, true)),
        Value::String(s) => json_string(out, s, ascii),
        Value::Array(items) if items.is_empty() => out.push_str("[]"),
        Value::Array(items) => {
            out.push('[');
            for (n, item) in items.iter().enumerate() {
                if n > 0 {
                    out.push_str(writer.item);
                }
                newline(out, depth + 1);
                write_json(out, item, writer, depth + 1);
            }
            newline(out, depth);
            out.push(']');
        }
        Value::Object(map) if map.is_empty() => out.push_str("{}"),
        Value::Object(map) => {
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            if writer.options.sort_keys {
                // By code point, as Python sorts strings (UTF-8 bytes order the same way).
                entries.sort_by(|a, b| a.0.cmp(b.0));
            }
            out.push('{');
            for (n, (key, item)) in entries.into_iter().enumerate() {
                if n > 0 {
                    out.push_str(writer.item);
                }
                newline(out, depth + 1);
                json_string(out, key, ascii);
                out.push_str(writer.key);
                write_json(out, item, writer, depth + 1);
            }
            newline(out, depth);
            out.push('}');
        }
    }
}

/// A JSON string as Python's encoder writes it.
fn json_string(out: &mut String, s: &str, ascii: bool) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c if ascii && !c.is_ascii() => {
                let mut units = [0_u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    let _ = write!(out, "\\u{unit:04x}");
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// A number as Python writes it: an integer's digits, a float's `repr`. In JSON, the infinities and NaN are `Infinity`, `-Infinity`
/// and `NaN`, as `json.dumps` writes them; in `str`, `inf`, `-inf` and `nan`.
fn number(n: &serde_json::Number, json: bool) -> String {
    if let Some(i) = n.as_i64() {
        return i.to_string();
    }
    if let Some(u) = n.as_u64() {
        return u.to_string();
    }
    float(n.as_f64().unwrap_or(f64::NAN), json)
}

/// Python's `repr(float)`: the shortest digits that read back the same, in fixed notation when the exponent is from -4 to 15 (with
/// `.0` if integral), else scientific with a signed exponent of at least two digits.
pub fn float(x: f64, json: bool) -> String {
    if x.is_nan() {
        return if json { "NaN" } else { "nan" }.into();
    }
    if x.is_infinite() {
        let name = if json { "Infinity" } else { "inf" };
        return if x < 0.0 {
            format!("-{name}")
        } else {
            name.into()
        };
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0.0" } else { "0.0" }.into();
    }
    // Rust's `{:e}` gives the shortest round-trip digits: `d[.ddd]e[-]x`.
    let scientific = format!("{:e}", x.abs());
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    let sign = if x < 0.0 { "-" } else { "" };
    if (-4..16).contains(&exponent) {
        let point = exponent + 1;
        let text = if point <= 0 {
            let zeros = usize::try_from(-point).unwrap_or(0);
            format!("0.{}{digits}", "0".repeat(zeros))
        } else {
            let point = usize::try_from(point).unwrap_or(0);
            if digits.len() <= point {
                format!("{digits}{}.0", "0".repeat(point - digits.len()))
            } else {
                format!("{}.{}", &digits[..point], &digits[point..])
            }
        };
        format!("{sign}{text}")
    } else {
        let (first, rest) = digits.split_at(1);
        let rest = if rest.is_empty() {
            String::new()
        } else {
            format!(".{rest}")
        };
        let exp_sign = if exponent < 0 { '-' } else { '+' };
        format!("{sign}{first}{rest}e{exp_sign}{:02}", exponent.abs())
    }
}

/// Whether Python's `str.isprintable` holds for `c`, which `repr` leaves as it is: not a control or format character, a surrogate,
/// or a separator other than the space.
fn py_printable(c: char) -> bool {
    let format = matches!(c as u32,
        0xAD | 0x600..=0x605 | 0x61C | 0x6DD | 0x70F | 0x180E | 0x200B..=0x200F | 0x202A..=0x202E | 0x2060..=0x2064
            | 0x2066..=0x206F | 0xFEFF | 0xFFF9..=0xFFFB | 0x1_D173..=0x1_D17A | 0xE_0001 | 0xE_0020..=0xE_007F);
    let private = matches!(c as u32, 0xE000..=0xF8FF | 0xF_0000..=0x10_FFFF);
    c == ' ' || !(c.is_control() || format || private || c.is_whitespace())
}

/// Whether Python's `str.isspace` holds for `c`: Unicode's white space, and the separators U+001C to U+001F.
pub fn is_py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// Python's `str.strip()`.
pub fn py_strip(text: &str) -> &str {
    text.trim_matches(is_py_space)
}

/// Python's `str.lstrip()`.
pub fn py_lstrip(text: &str) -> &str {
    text.trim_start_matches(is_py_space)
}

/// Python's `str.rstrip()`.
pub fn py_rstrip(text: &str) -> &str {
    text.trim_end_matches(is_py_space)
}

/// Python's `str(value)` of JSON-like data: strings as they are; `True`, `False` and `None`; numbers as Python writes them; lists
/// and dicts as their `repr`.
pub fn py_str(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        other => py_repr(other),
    }
}

/// Python's `repr(value)` of JSON-like data.
pub fn py_repr(value: &Value) -> String {
    let mut out = String::new();
    write_repr(&mut out, value);
    out
}

fn write_repr(out: &mut String, value: &Value) {
    match value {
        Value::Null => out.push_str("None"),
        Value::Bool(b) => out.push_str(if *b { "True" } else { "False" }),
        Value::Number(n) => out.push_str(&number(n, false)),
        Value::String(s) => repr_string(out, s),
        Value::Array(items) => {
            out.push('[');
            for (n, item) in items.iter().enumerate() {
                if n > 0 {
                    out.push_str(", ");
                }
                write_repr(out, item);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (n, (key, item)) in map.iter().enumerate() {
                if n > 0 {
                    out.push_str(", ");
                }
                repr_string(out, key);
                out.push_str(": ");
                write_repr(out, item);
            }
            out.push('}');
        }
    }
}

/// Python's `repr(str)`: single quotes unless the text has one and no double quote; backslashes, the quote, `\n`, `\r`, `\t` and
/// other control characters escaped.
fn repr_string(out: &mut String, s: &str) {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if !py_printable(c) => match c as u32 {
                n if n < 0x100 => {
                    let _ = write!(out, "\\x{n:02x}");
                }
                n if n < 0x1_0000 => {
                    let _ = write!(out, "\\u{n:04x}");
                }
                n => {
                    let _ = write!(out, "\\U{n:08x}");
                }
            },
            c => out.push(c),
        }
    }
    out.push(quote);
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn floats_are_spelled_as_python_spells_them() {
        for (x, want) in [
            (1e-5, "1e-05"),
            (1.0, "1.0"),
            (-0.0, "-0.0"),
            (0.5, "0.5"),
            (48.85, "48.85"),
            (1e16, "1e+16"),
            (1.5e16, "1.5e+16"),
            (123_456_789_012_345.6, "123456789012345.6"),
            (0.0001, "0.0001"),
            (0.000_123, "0.000123"),
            (1e100, "1e+100"),
            (-2.5e-7, "-2.5e-07"),
            (100.0, "100.0"),
        ] {
            assert_eq!(float(x, true), want, "{x}");
        }
        assert_eq!(float(f64::INFINITY, true), "Infinity");
        assert_eq!(float(f64::NEG_INFINITY, false), "-inf");
    }

    #[test]
    fn json_is_written_as_python_writes_it() {
        let value: Value = serde_json::from_str(
            r#"{"b": 1, "a": [1.0, -0.0, 1e-05, true, null], "s": "<é>&\"\n\u0001"}"#,
        )
        .unwrap();
        assert_eq!(
            dumps(&value, false, None),
            r#"{"b": 1, "a": [1.0, -0.0, 1e-05, true, null], "s": "<é>&\"\n\u0001"}"#
        );
        assert_eq!(
            dumps(&json!("\u{e9}\u{1f600}"), true, None),
            "\"\\u00e9\\ud83d\\ude00\""
        );
        let sorted = Dumps {
            sort_keys: true,
            ..Dumps::default()
        };
        assert_eq!(
            dumps_with(&json!({"\u{10000}": 1, "\u{e000}": 2, "b": 3}), &sorted),
            "{\"b\": 3, \"\u{e000}\": 2, \"\u{10000}\": 1}"
        );
        assert_eq!(
            dumps(&json!({"a": [1, {}], "b": []}), false, Some(2)),
            "{\n  \"a\": [\n    1,\n    {}\n  ],\n  \"b\": []\n}"
        );
    }

    #[test]
    fn str_and_repr_are_pythons() {
        assert_eq!(py_str(&json!(true)), "True");
        assert_eq!(py_str(&json!(null)), "None");
        assert_eq!(py_str(&json!(1e-5)), "1e-05");
        assert_eq!(py_str(&json!("it's")), "it's");
        assert_eq!(py_repr(&json!("it's")), "\"it's\"");
        assert_eq!(
            py_str(&json!({"a": [1, "x", false]})),
            "{'a': [1, 'x', False]}"
        );
    }
}
