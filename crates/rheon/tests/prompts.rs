//! The prompt sets in `bench/prompts`: each holds its prompts and their ids, and the fixture of the ids a checkpoint's template
//! gives the `mixed` set through transformers (`fixtures/prompts`, from its `generate.py`) holds each of them. A family's tests
//! hold its format to them.

use std::fs;

use rheon_testing::{fixtures, prompts::set};
use serde_json::Value;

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
    let fixture = fixtures!().path("prompts/mixed_glm5.json");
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
