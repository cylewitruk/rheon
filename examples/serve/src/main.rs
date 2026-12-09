//! Serves a model on rheon's ready-made engine over `OpenAI`'s HTTP APIs: Chat Completions, Responses, Models and health.
//!
//! ```text
//! rheon-serve --family glm5|qwen4 --model DIR [--text DIR] [--experts DIR] [--role alone|lead]
//!     [--settings HOST.toml] [--set path=value]...
//!     [--id NAME] [--alias NAME]... [--address HOST:PORT] [--context IDS] [--queue N] [--body-limit BYTES] [--buffer CHUNKS]
//!     [--send-budget-ms MS] [--held N] [--sealing-key FILE] [--mark-prefix true|false] [--traces FILE]
//! ```
//!
//! `--text` is the folder of the checkpoint's own tokenizer, template and generation settings, if `--model`'s are a converted copy;
//! the engine's end tokens must be the format's. The role `lead` is the routing rank of two hosts: it connects to the serving rank, which
//! runs the family's ready-made example with `--role helper` and the same settings, and is ready once the serving rank has answered.
//! The id defaults to the text folder's name, the address to `127.0.0.1:8000`, the context to `--model`'s
//! `max_position_embeddings`; the queue, the body limit and the send budget to none; the buffer and the held Responses to
//! `rheon-serve`'s defaults. The sealing key file holds 64 hexadecimal digits; without one, a key is made when the server starts.
//! `--traces` writes each request's body and the ids the engine gave it to a new file readable by its owner alone, JSON lines, for
//! replay; off unless given.
//! Ctrl-C stops taking requests, lets those running end, then finishes the engine (closing the link to the serving rank); a second
//! Ctrl-C ends at once. Metal, so macOS.

#[cfg(target_os = "macos")]
mod program;

#[cfg(target_os = "macos")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    program::main()
}

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("rheon-serve runs on Metal: macOS only");
}
