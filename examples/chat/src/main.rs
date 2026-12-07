//! Runs a conversation from a JSON file on rheon's ready-made engine, alone on one host: text in, events and a report out, one JSON
//! object per line.
//!
//! ```text
//! chat --family glm5|qwen4 --model DIR [--text DIR] [--experts DIR] --conversation FILE.json [--settings HOST.toml] [--set path=value]...
//! ```
//!
//! `--text` is the folder of the checkpoint's own tokenizer, template and generation settings, if `--model`'s are a converted copy.
//! The conversation file has OpenAI-shaped `messages` and `tools`, and optionally `settings` (`thinking`, `reasoning_effort`,
//! `keep_reasoning`, `template_args`), `tool_choice`, `parallel_tool_calls`, `temperature`, `top_p`, `top_k`, `min_p`, `seed`,
//! `presence_penalty`, `frequency_penalty`, `logprobs`, `stop`, `max_tokens` and `mark_prefix`; and `then`, later turns (lists of
//! messages) run on the same engine after the reply, which is added as an assistant message with calls `call_0`, `call_1`, ….
//! Metal, so macOS.

#[cfg(target_os = "macos")]
mod program;

#[cfg(target_os = "macos")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    program::main()
}

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("chat runs on Metal: macOS only");
}
