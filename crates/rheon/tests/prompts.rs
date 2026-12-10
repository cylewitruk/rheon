//! The prompt sets in `bench/prompts` against the ids measurements read: the `reference` set's text through Qwen4's format gives its
//! kept ids; the `mixed` set's through GLM-5's format gives the ids plan 34's runs read, but for the template's system turn, and the
//! ids the checkpoint's template gives through transformers (`fixtures/prompts`, from its `generate.py`). Each needs its
//! checkpoint's text files in the Hugging Face cache.

#![cfg(all(
    feature = "builder",
    feature = "chat",
    feature = "glm5",
    feature = "qwen4"
))]

use std::{
    fs,
    path::{Path, PathBuf},
};

use rheon::{
    chat::{Content, Conversation, Format as _, Message, Settings},
    glm5::chat as glm5,
    qwen4::chat::Qwen4,
    tokens::{self, Specials},
};
use serde_json::Value;

/// The prompts of set `set`: each one's name, its text, and the ids kept beside it for `family`.
fn set(set: &str, family: &str) -> Vec<(String, String, Vec<u32>)> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../bench/prompts")
        .join(set);
    let mut prompts: Vec<PathBuf> = (fs::read_dir(&dir).unwrap())
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "txt"))
        .collect();
    prompts.sort();
    (prompts.into_iter())
        .map(|path| {
            let name = path.file_stem().unwrap().to_string_lossy().into_owned();
            let text = fs::read_to_string(&path).unwrap();
            let kept = fs::read_to_string(dir.join(format!("{name}.{family}.tok"))).unwrap();
            let ids = kept
                .split_whitespace()
                .map(|id| id.parse().unwrap())
                .collect();
            (name, text, ids)
        })
        .collect()
}

/// One user's turn of `text`.
fn turn(text: &str) -> Conversation {
    Conversation {
        messages: vec![Message::User(Content::Text(text.to_owned()))],
        ..Conversation::default()
    }
}

#[test]
fn each_set_holds_its_prompts_and_their_ids() {
    let names = |prompts: Vec<(String, String, Vec<u32>)>| -> Vec<String> {
        assert!(
            prompts
                .iter()
                .all(|(_, text, ids)| !text.is_empty() && !ids.is_empty())
        );
        prompts.into_iter().map(|(name, ..)| name).collect()
    };
    assert_eq!(names(set("reference", "qwen4")), ["01-short", "02-long"]);
    let mixed = names(set("mixed", "glm5"));
    let numbers: Vec<String> = mixed.iter().map(|name| name[..2].to_owned()).collect();
    let want: Vec<String> = (1..=24).map(|n| format!("{n:02}")).collect();
    assert_eq!(numbers, want);
    // The fixture of the checkpoint template's ids holds each of them, and no other.
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/prompts/mixed_glm5.json");
    let fixture: Value = serde_json::from_str(&fs::read_to_string(fixture).unwrap()).unwrap();
    let mut held: Vec<String> = fixture["ids"]
        .as_object()
        .unwrap()
        .keys()
        .cloned()
        .collect();
    held.sort();
    assert_eq!(held, mixed);
}

#[test]
#[ignore = "needs Qwen4's text files in the Hugging Face cache"]
fn the_reference_sets_text_gives_its_kept_ids() {
    let folder = tokens::cached(
        "Qwen/Qwen4-35B-A3B",
        "849378c8db0d4537b7c6731738147378729d8920",
    );
    let format = Qwen4::from_folder(&folder).unwrap();
    for (name, text, kept) in set("reference", "qwen4") {
        let encoded = format.encode(&turn(&text), &Settings::default()).unwrap();
        assert_eq!(encoded.ids, kept, "{name}");
    }
}

/// GLM-5.3-Flash's format, from the checkpoint's text files in the cache.
fn glm5_format() -> glm5::Glm5 {
    glm5::format(&tokens::cached(GLM5.0, GLM5.1)).unwrap()
}

/// The GLM-5.3-Flash checkpoint, its repository and revision.
const GLM5: (&str, &str) = (
    "zai-org/GLM-5.3-Flash",
    "46a050bec13002ad29ee795c16e61cf4fa3c4a9c",
);

#[test]
#[ignore = "needs GLM-5.3-Flash's text files in the Hugging Face cache"]
fn the_mixed_sets_text_gives_plan_34s_ids_but_for_the_templates_system_turn() {
    let format = glm5_format();
    // The template's reasoning-effort turn, after `[gMASK]<sop>`, which the ids plan 34's runs read lack.
    let system = (format
        .tokens()
        .encode("<|system|>Reasoning Effort: Max", Specials::Allowed))
    .unwrap();
    for (name, text, kept) in set("mixed", "glm5") {
        let encoded = format.encode(&turn(&text), &Settings::default()).unwrap();
        let mut with = kept[..2].to_vec();
        with.extend(&system);
        with.extend(&kept[2..]);
        assert_eq!(encoded.ids, with, "{name}");
    }
}

#[test]
#[ignore = "needs GLM-5.3-Flash's text files in the Hugging Face cache"]
fn the_mixed_sets_text_through_glm5s_format_is_its_checkpoints_template() {
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/prompts/mixed_glm5.json");
    let fixture: Value = serde_json::from_str(&fs::read_to_string(fixture).unwrap()).unwrap();
    assert_eq!(
        (fixture["repo"].as_str(), fixture["revision"].as_str()),
        (Some(GLM5.0), Some(GLM5.1))
    );
    let format = glm5_format();
    let prompts = set("mixed", "glm5");
    assert_eq!(prompts.len(), fixture["ids"].as_object().unwrap().len());
    for (name, text, _) in prompts {
        let encoded = format.encode(&turn(&text), &Settings::default()).unwrap();
        let theirs: Vec<u32> = serde_json::from_value(fixture["ids"][&name].clone()).unwrap();
        assert_eq!(encoded.ids, theirs, "{name}");
    }
}
