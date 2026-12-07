//! Tool choice as limits on each pick: the shared computation for families whose calls open with an id and a name header.

use rheon_sample::Limit;
use rheon_tokens::Tokens;

use crate::{Error, Result};

/// What a request asks of tool calls.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum ToolChoice {
    /// The model decides.
    #[default]
    Auto,
    /// No call.
    None,
    /// At least one call.
    Required,
    /// A call to this function.
    Named(String),
    /// Calls only to these, and at least one if `required`.
    Allowed {
        /// The functions.
        names: Vec<String>,
        /// Whether a call is required.
        required: bool,
    },
}

/// The ids a call-header family's limits need.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Headers {
    /// Reasoning's tokens, if the family has them.
    pub think: Option<(u32, u32)>,
    /// A call's opening token.
    pub opener: u32,
    /// A call's closing token.
    pub closer: u32,
    /// The tokens that end a reply.
    pub ends: Vec<u32>,
    /// Ids whose text is only whitespace.
    pub whitespace: Vec<u32>,
}

impl Headers {
    /// The ids of `tokens` whose text is only whitespace.
    pub fn whitespace_ids(tokens: &Tokens) -> Vec<u32> {
        (0..u32::try_from(tokens.len()).unwrap_or(u32::MAX))
            .filter(|&id| {
                let bytes = tokens.bytes(id);
                !bytes.is_empty()
                    && !tokens.is_special(id)
                    && bytes.iter().all(u8::is_ascii_whitespace)
            })
            .collect()
    }
}

/// Where a reply is, for its limits.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Place {
    Reasoning,
    Outside,
    /// In a call's header, these ids after its opener.
    Header(Vec<u32>),
    Body,
}

/// A reply's limits under a tool choice, for a call-header family: each permitted name's header, the ids that follow the opener up
/// to where the name has ended (delimiters included), from the family's own encoding of a call.
#[derive(Clone, Debug)]
pub struct HeaderLimits {
    headers: Headers,
    /// Each permitted name's header ids.
    names: Vec<Vec<u32>>,
    /// The opener is banned for the whole reply.
    none: bool,
    /// A call is required and not yet met.
    required: bool,
    place: Place,
}

impl HeaderLimits {
    /// Limits for `choice`, with `headers` of every permitted name (by the family's encoding). `inside_reasoning` says where the reply
    /// starts. `restrict` limits headers even under `auto`, as `parallel_tool_calls: false` asks, so no other call can come first.
    /// `None` means no limits at all.
    pub fn new(
        headers: Headers,
        choice: &ToolChoice,
        names: Vec<Vec<u32>>,
        inside_reasoning: bool,
        restrict: bool,
    ) -> Option<Self> {
        let (none, required, restricted) = match choice {
            ToolChoice::Auto => (false, false, restrict),
            // An empty set permits no call, as `none` does.
            ToolChoice::None => (true, false, false),
            ToolChoice::Allowed { names, .. } if names.is_empty() => (true, false, false),
            ToolChoice::Required | ToolChoice::Named(_) => (false, true, true),
            ToolChoice::Allowed { required, .. } => (false, *required, true),
        };
        if !none && !required && !restricted {
            return None;
        }
        Some(Self {
            headers,
            names,
            none,
            required,
            place: if inside_reasoning {
                Place::Reasoning
            } else {
                Place::Outside
            },
        })
    }

    /// The limit of the next pick.
    pub fn limit(&self) -> Limit {
        if self.none {
            return Limit::Banned(vec![self.headers.opener]);
        }
        match &self.place {
            Place::Header(prefix) => {
                let mut next: Vec<u32> = (self.names.iter())
                    .filter(|name| name.len() > prefix.len() && name.starts_with(prefix))
                    .map(|name| name[prefix.len()])
                    .collect();
                next.sort_unstable();
                next.dedup();
                Limit::Allowed(next)
            }
            _ if !self.required => Limit::None,
            Place::Reasoning | Place::Body => Limit::Banned(self.headers.ends.clone()),
            Place::Outside => {
                let mut allowed = self.headers.whitespace.clone();
                allowed.push(self.headers.opener);
                allowed.sort_unstable();
                Limit::Allowed(allowed)
            }
        }
    }

    /// Follows the reply past `id`.
    pub fn push(&mut self, id: u32) {
        let think = self.headers.think;
        self.place = match std::mem::replace(&mut self.place, Place::Outside) {
            Place::Header(_) | Place::Body if id == self.headers.closer => Place::Outside,
            Place::Header(mut prefix) => {
                prefix.push(id);
                if self.names.contains(&prefix) {
                    Place::Body
                } else {
                    Place::Header(prefix)
                }
            }
            Place::Body => Place::Body,
            Place::Outside if id == self.headers.opener => Place::Header(Vec::new()),
            Place::Reasoning if think.is_some_and(|(_, close)| id == close) => Place::Outside,
            Place::Outside if think.is_some_and(|(open, _)| id == open) => Place::Reasoning,
            place => place,
        };
    }

    /// A closed, well-formed call to a permitted name was read: a requirement is met.
    pub fn met(&mut self) {
        self.required = false;
    }

    /// Whether a requirement is still open: then stop strings aren't matched.
    pub const fn requires(&self) -> bool {
        self.required
    }
}

/// A family's limits under a tool choice: the limit of each pick, followed past each id of the reply.
pub trait Limits {
    /// The limit of the next pick.
    fn limit(&self) -> Limit;
    /// Follows the reply past `id`.
    fn push(&mut self, id: u32);
    /// A closed, well-formed call to a permitted name was read.
    fn met(&mut self);
    /// Whether a requirement is still open: then stop strings aren't matched.
    fn requires(&self) -> bool;
}

impl Limits for HeaderLimits {
    fn limit(&self) -> Limit {
        Self::limit(self)
    }

    fn push(&mut self, id: u32) {
        Self::push(self, id);
    }

    fn met(&mut self) {
        Self::met(self);
    }

    fn requires(&self) -> bool {
        Self::requires(self)
    }
}

/// A call-header family's limits for the reply after `prompt`: each permitted name's headers from `header` (the family's spelling of
/// a call's start up to where its name ends, one or more id sequences), with the family's `tags`, end ids and whitespace ids.
pub fn header_limits(
    tags: &crate::Tags,
    ends: &[u32],
    whitespace: &[u32],
    prompt: &[u32],
    (choice, tools, parallel): (&ToolChoice, &[crate::Tool], bool),
    header: impl Fn(&str) -> Result<Vec<Vec<u32>>>,
) -> Result<Option<HeaderLimits>> {
    let mut names = Vec::new();
    for name in permitted(choice, tools)? {
        names.extend(header(name)?);
    }
    let headers = Headers {
        think: tags.think,
        opener: tags.call.0,
        closer: tags.call.1,
        ends: ends.to_vec(),
        whitespace: whitespace.to_vec(),
    };
    Ok(HeaderLimits::new(
        headers,
        choice,
        names,
        opens_reasoning(tags.think, prompt),
        !parallel,
    ))
}

/// Whether `prompt` leaves the reply inside reasoning: its last reasoning tag opened it.
pub fn opens_reasoning(think: Option<(u32, u32)>, prompt: &[u32]) -> bool {
    think.is_some_and(|(open, close)| {
        prompt.iter().rev().find(|&&id| id == open || id == close) == Some(&open)
    })
}

/// The names a choice permits, of the tools offered: all of them, one, or a set; a name not offered is refused, as is a call required
/// from an empty set.
pub fn permitted<'a>(choice: &'a ToolChoice, offered: &'a [crate::Tool]) -> Result<Vec<&'a str>> {
    if matches!(choice, ToolChoice::Allowed { names, required: true } if names.is_empty()) {
        return Err(Error::Request(
            "tool_choice requires a call from an empty set of tools".into(),
        ));
    }
    let known = |name: &str| offered.iter().any(|tool| tool.name == name);
    let names: Vec<&str> = match choice {
        ToolChoice::Auto | ToolChoice::None | ToolChoice::Required => {
            offered.iter().map(|tool| tool.name.as_str()).collect()
        }
        ToolChoice::Named(name) => vec![name.as_str()],
        ToolChoice::Allowed { names, .. } => names.iter().map(String::as_str).collect(),
    };
    if let Some(name) = names.iter().find(|name| !known(name)) {
        return Err(Error::Request(format!(
            "tool_choice names {name:?}, which isn't offered"
        )));
    }
    Ok(names)
}
