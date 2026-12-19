//! Calls written as a `<function=NAME>` block holding a `<parameter=KEY>` block for each argument.

use regex::Regex;
use rheon_tokens::Tokens;
use serde_json::Value;

use crate::{Grammar, Typing};

/// Where white space goes around a call's blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Spacing {
    /// Any white space around the call and around each value, which is dropped.
    Loose,
    /// One line break (`\n` or `\r\n`) before the call, after its header and after it, and around each value; a parameter block
    /// opens the body or a line.
    Lines,
}

/// What a function's name or a parameter's key may be.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Names {
    /// One character or more, none of them `>` or `\n`.
    OneLine,
    /// The shortest text, maybe none, after which the markup goes on.
    Shortest,
}

/// What a key written twice gives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Repeats {
    /// Every pair, in order.
    Each,
    /// One pair, in the key's first place with its last value, as a Python dict keeps it.
    LastValue,
}

/// A grammar for calls written as `<function=NAME>` then a `<parameter=KEY>VALUE</parameter>` block for each argument, then
/// `</function>`, read from the call's decoded text; text between parameter blocks is skipped. Its values are typed by `T`.
#[derive(Clone, Debug)]
pub struct FunctionBlocks<T> {
    call: Regex,
    parameter: Regex,
    repeats: Repeats,
    typing: T,
    malformed: &'static str,
}

impl<T> FunctionBlocks<T> {
    /// The grammar of these settings, its values typed by `typing`; a call it can't read is malformed as not
    /// `<function=NAME>…</function>`.
    pub fn new(spacing: Spacing, names: Names, repeats: Repeats, typing: T) -> Self {
        let name = match names {
            Names::OneLine => r"[^>\n]+",
            Names::Shortest => ".*?",
        };
        let (call, parameter) = match spacing {
            Spacing::Loose => (
                format!(r"(?s)\A\s*<function=({name})>(.*?)</function>\s*\z"),
                format!(r"(?s)<parameter=({name})>\s*(.*?)\s*</parameter>"),
            ),
            Spacing::Lines => (
                format!(r"(?s)\A\r?\n<function=({name})>\r?\n(.*?)</function>\r?\n\z"),
                format!(r"(?s)(?:\A|\r?\n)<parameter=({name})>\r?\n(.*?)\r?\n</parameter>"),
            ),
        };
        let compile = |pattern: &str| Regex::new(pattern).unwrap_or_else(|_| unreachable!());
        Self {
            call: compile(&call),
            parameter: compile(&parameter),
            repeats,
            typing,
            malformed: "not `<function=NAME>…</function>`",
        }
    }

    /// The grammar, saying `reason` of a call it can't read, as a reference's parser says it.
    #[must_use]
    pub fn malformed_as(self, reason: &'static str) -> Self {
        Self {
            malformed: reason,
            ..self
        }
    }
}

impl<T: Typing> Grammar for FunctionBlocks<T> {
    fn parse(
        &self,
        tokens: &Tokens,
        ids: &[u32],
    ) -> Result<(String, Vec<(String, String)>), String> {
        let text = tokens.decode(ids);
        let call = self.call.captures(&text).ok_or(self.malformed)?;

        let mut arguments: Vec<(String, String)> = Vec::new();
        for parameter in self.parameter.captures_iter(&call[2]) {
            let (key, value) = (&parameter[1], &parameter[2]);
            let repeated = match self.repeats {
                Repeats::Each => None,
                Repeats::LastValue => arguments.iter_mut().find(|(seen, _)| seen == key),
            };
            match repeated {
                Some((_, last)) => value.clone_into(last),
                None => arguments.push((key.to_owned(), value.to_owned())),
            }
        }
        Ok((call[1].to_owned(), arguments))
    }

    fn convert(&self, raw: &str, schema: Option<&Value>) -> Result<Value, String> {
        self.typing.value(raw, schema)
    }
}
