//! The `reference` prompt set in `bench/prompts` against the ids measurements read: its text through Qwen4's format gives its kept
//! ids. Needs the checkpoint's text files in the Hugging Face cache.

use rheon::{
    chat::{Content, Conversation, Fallback, Format as _, Message, Settings},
    tokens,
};
use rheon_arch_qwen4::chat::Qwen4;
use rheon_testing::prompts;

/// One user's turn of `text`.
fn turn(text: &str) -> Conversation {
    Conversation {
        messages: vec![Message::User(Content::Text(text.to_owned()))],
        ..Conversation::default()
    }
}

#[test]
#[ignore = "needs Qwen4's text files in the Hugging Face cache"]
fn the_reference_sets_text_gives_its_kept_ids() {
    let folder = tokens::cached(
        "Qwen/Qwen4-35B-A3B",
        "849378c8db0d4537b7c6731738147378729d8920",
    );
    let format = Qwen4::from_folder(&folder, Fallback::ConfigJson).unwrap();
    for (name, text, kept) in prompts::set("reference", "qwen4") {
        let encoded = format.encode(&turn(&text), &Settings::default()).unwrap();
        assert_eq!(encoded.ids, kept, "{name}");
    }
}
