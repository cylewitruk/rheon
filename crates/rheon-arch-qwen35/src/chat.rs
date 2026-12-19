//! Qwen3.5's chat format: its checkpoint's template, rendered as transformers renders it, and its replies read as transformers'
//! serving fallback for `qwen3_5` reads them.

use std::path::Path;

use rheon_chat::{
    BySchema, Conversation, Defaults, DeveloperAs, Encoded, Error, Fallback, Format,
    FunctionBlocks, HeaderLimits, Headers, Names, Repeats, Result, Settings, Spacing, Tagged, Tags,
    Templated, Tool, ToolChoice, Trim, header_limits, tag,
};
use rheon_tokens::{Specials, Tokens};
use serde_json::{Map, Value};

/// Qwen3.5's format.
#[derive(Debug)]
pub struct Qwen35 {
    templated: Templated,
    tags: Tags,
    calls: Calls,
    defaults: Defaults,
    whitespace: Vec<u32>,
}

/// The format of the checkpoint in `folder`. Its template has no developer role, so a developer message is rendered as a system
/// one; thinking on or off is its `enable_thinking`.
pub fn format(folder: &Path) -> Result<Qwen35> {
    Qwen35::new(
        Templated::from_folder(folder, args, DeveloperAs::System)?,
        Defaults::from_folder(folder, Fallback::ConfigJson)?,
    )
}

impl Qwen35 {
    /// The format of a template and tokenizer, with the checkpoint's choosing defaults and end tokens.
    pub fn new(templated: Templated, defaults: Defaults) -> Result<Self> {
        let tokens = &templated.tokens;
        let tags = Tags {
            think: Some((tag(tokens, "<think>")?, tag(tokens, "</think>")?)),
            call: (tag(tokens, "<tool_call>")?, tag(tokens, "</tool_call>")?),
        };
        let whitespace = Headers::whitespace_ids(tokens);
        Ok(Self {
            templated,
            tags,
            calls: calls(),
            defaults,
            whitespace,
        })
    }
}

/// Qwen3.5's template arguments for `settings`; its template has no reasoning effort, so one is refused.
pub fn args(settings: &Settings) -> rheon_chat::Result<Map<String, Value>> {
    if settings.reasoning_effort.is_some() {
        return Err(rheon_chat::Error::Unsupported {
            field: "reasoning_effort",
            why: "Qwen3.5's template has no reasoning effort".into(),
        });
    }
    let mut out = Map::new();
    if let Some(thinking) = settings.thinking {
        out.insert("enable_thinking".into(), thinking.into());
    }
    Ok(out)
}

impl Format for Qwen35 {
    type Reader<'a> = Tagged<'a, Calls>;
    type Limits = HeaderLimits;

    fn holds(&self, _choice: &ToolChoice, _parallel: bool) -> bool {
        true
    }

    /// A name's header: a line break, `<function=NAME>` and a line break after the opener, as the template's text is tokenized whole.
    fn limits(
        &self,
        encoded: &Encoded,
        choice: &ToolChoice,
        tools: &[Tool],
        parallel: bool,
    ) -> Result<Option<HeaderLimits>> {
        let encode = |text: &str| {
            self.tokens()
                .encode(text, Specials::Allowed)
                .map_err(Error::Tokens)
        };
        header_limits(
            &self.tags,
            self.defaults.end_ids(),
            &self.whitespace,
            &encoded.ids,
            (choice, tools, parallel),
            |name| Ok(vec![encode(&format!("\n<function={name}>\n"))?]),
        )
    }

    fn defaults(&self) -> &Defaults {
        &self.defaults
    }

    fn tokens(&self) -> &Tokens {
        &self.templated.tokens
    }

    fn encode(&self, conversation: &Conversation, settings: &Settings) -> Result<Encoded> {
        self.templated.encode(conversation, settings)
    }

    fn reply<'a>(&'a self, encoded: &Encoded, tools: &'a [Tool]) -> Result<Self::Reader<'a>> {
        // transformers' fallback strips each region's edges.
        let trim = Trim {
            reasoning: true,
            content: true,
        };
        Ok(Tagged::new(
            self.tokens(),
            self.tags.clone(),
            self.calls.clone(),
            trim,
            tools,
            &encoded.ids,
        ))
    }
}

/// Qwen3.5's calls, read as transformers' fallback reads them: `<function=NAME>` then `<parameter=KEY>` blocks, each value's
/// surrounding whitespace dropped, converted by the tool's schema where it has one.
pub type Calls = FunctionBlocks<BySchema>;

fn calls() -> Calls {
    FunctionBlocks::new(Spacing::Loose, Names::OneLine, Repeats::Each, BySchema)
}
