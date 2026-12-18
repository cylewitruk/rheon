//! The `mixed` prompt set in `bench/prompts` against the ids measurements read: its text through GLM-5's format gives its kept
//! ids, but for the template's system turn, and the ids the checkpoint's template gives through transformers (the facade's
//! `fixtures/prompts`, from its `generate.py`). Each needs the checkpoint's text files in the Hugging Face cache.

#[cfg(unix)]
use std::fs;

#[cfg(unix)]
use rheon::testing;
use rheon::{
    chat::{Content, Conversation, Fallback, Format as _, Message, Settings},
    tokens::{self, Specials},
};
use rheon_arch_glm5::chat as glm5;
use rheon_testing::prompts;
#[cfg(unix)]
use serde_json::Value;

/// One user's turn of `text`.
fn turn(text: &str) -> Conversation {
    Conversation {
        messages: vec![Message::User(Content::Text(text.to_owned()))],
        ..Conversation::default()
    }
}

/// GLM-5.3-Flash's format, from the checkpoint's text files in the cache.
fn glm5_format() -> glm5::Glm5 {
    glm5::format(&tokens::cached(GLM5.0, GLM5.1), Fallback::ConfigJson).unwrap()
}

/// The GLM-5.3-Flash checkpoint, its repository and revision.
const GLM5: (&str, &str) = (
    "zai-org/GLM-5.3-Flash",
    "46a050bec13002ad29ee795c16e61cf4fa3c4a9c",
);

#[test]
#[ignore = "needs GLM-5.3-Flash's text files in the Hugging Face cache"]
fn the_mixed_sets_text_gives_its_kept_ids_but_for_the_templates_system_turn() {
    let format = glm5_format();
    // The template's reasoning-effort turn, after `[gMASK]<sop>`, which the kept ids lack.
    let system = (format
        .tokens()
        .encode("<|system|>Reasoning Effort: Max", Specials::Allowed))
    .unwrap();
    for (name, text, kept) in prompts::set("mixed", "glm5") {
        let encoded = format.encode(&turn(&text), &Settings::default()).unwrap();
        let mut with = kept[..2].to_vec();
        with.extend(&system);
        with.extend(&kept[2..]);
        assert_eq!(encoded.ids, with, "{name}");
    }
}

#[cfg(unix)]
#[test]
#[ignore = "needs GLM-5.3-Flash's text files in the Hugging Face cache"]
fn the_mixed_sets_text_through_glm5s_format_is_its_checkpoints_template() {
    let fixture = testing::fixtures().path("prompts/mixed_glm5.json");
    let fixture: Value = serde_json::from_str(&fs::read_to_string(fixture).unwrap()).unwrap();
    assert_eq!(
        (fixture["repo"].as_str(), fixture["revision"].as_str()),
        (Some(GLM5.0), Some(GLM5.1))
    );
    let format = glm5_format();
    let prompts = prompts::set("mixed", "glm5");
    assert_eq!(prompts.len(), fixture["ids"].as_object().unwrap().len());
    for (name, text, _) in prompts {
        let encoded = format.encode(&turn(&text), &Settings::default()).unwrap();
        let theirs: Vec<u32> = serde_json::from_value(fixture["ids"][&name].clone()).unwrap();
        assert_eq!(encoded.ids, theirs, "{name}");
    }
}
