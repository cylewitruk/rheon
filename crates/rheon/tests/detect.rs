//! Detection over a list of the made-up adapters: one is found by its tags, or by the name a caller gives, and its parser checks the
//! folder either way; a folder that two claim is reported before any is visited; a parser's error is kept only if no adapter fits.

#![cfg(unix)]

use std::{any, fs};

use rheon::{
    Error, Result,
    builder::{
        detect::{Visit, detect},
        sections::{EngineSettings, HostSettings},
    },
    family::{Dense, Family},
    testing::{Config, DENSE_PRESET, DenseSettings, MadeUp, MadeUpRouted},
};
use rheon_testing::folder::Folder as Made;
use serde_json::{Value, json};

/// The adapter it visits, by its type's name.
struct Visited;

impl<F: Family> Visit<F> for Visited {
    type Output = &'static str;

    fn visit(self) -> &'static str {
        any::type_name::<F>()
    }
}

/// What [`Visited`] gives of the adapter `F`.
fn visited<F: Family>() -> &'static str {
    any::type_name::<F>()
}

/// Visits no adapter.
struct Never;

impl<F: Family> Visit<F> for Never {
    type Output = ();

    fn visit(self) {
        panic!("{} visited", F::NAME);
    }
}

/// An adapter that claims the made-up dense model's folders, by its tags and its name, and whose parser refuses them.
struct Refusing;

impl Family for Refusing {
    const NAME: &'static str = MadeUp::NAME;
    type Settings = DenseSettings;
    const PRESET: &'static str = DENSE_PRESET;
    type Config = Config;
    type Kind = Dense;

    fn tagged(document: &Value) -> bool {
        MadeUp::tagged(document)
    }

    fn config(_: &Value) -> Result<Config> {
        Err(Error::InvalidConfig("a config it refuses".into()))
    }

    fn engine(settings: &DenseSettings) -> &EngineSettings {
        &settings.engine
    }

    fn host(settings: &DenseSettings) -> &HostSettings {
        &settings.host
    }
}

/// `made`'s config tagged `tag`, or not at all.
fn retag(made: &Made, tag: Option<&str>) {
    let path = made.0.join("config.json");
    let mut document: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    match tag {
        Some(tag) => document["model_type"] = json!(tag),
        None => drop(document.as_object_mut().unwrap().remove("model_type")),
    }
    fs::write(path, document.to_string()).unwrap();
}

#[test]
fn an_adapter_is_found_by_its_tags_or_its_name() {
    let found = |made: &Made, family: Option<&str>| {
        detect::<(MadeUp, MadeUpRouted), _>(&made.0, family, Visited).map_err(|e| e.to_string())
    };
    let (dense, routed) = (MadeUp::folder(), MadeUpRouted::folder());
    assert_eq!(found(&dense, None), Ok(visited::<MadeUp>()));
    assert_eq!(found(&routed, None), Ok(visited::<MadeUpRouted>()));
    // A name skips the tags, and the adapter's parser still reads the config.
    retag(&dense, Some("another"));
    let foreign = found(&dense, None).unwrap_err();
    assert!(foreign.contains("\"another\""), "{foreign}");
    assert_eq!(found(&dense, Some(MadeUp::NAME)), Ok(visited::<MadeUp>()));
    let other = found(&dense, Some(MadeUpRouted::NAME)).unwrap_err();
    assert!(other.contains("no adapter of the family loads"), "{other}");
    // No tags: refused, naming `--family`. A name the list lacks: refused, naming those it has.
    retag(&dense, None);
    let untagged = found(&dense, None).unwrap_err();
    assert!(untagged.contains("--family"), "{untagged}");
    let unknown = found(&dense, Some("mistral")).unwrap_err();
    assert!(
        unknown.contains("isn't built in: made-up, made-up-routed"),
        "{unknown}"
    );
}

#[test]
fn a_name_two_adapters_share_is_listed_once() {
    type Apart = (MadeUp, MadeUpRouted, Refusing);
    let dense = MadeUp::folder();
    let unknown = detect::<Apart, _>(&dense.0, Some("mistral"), Never).unwrap_err();
    let unknown = unknown.to_string();
    assert!(
        unknown.ends_with("isn't built in: made-up, made-up-routed"),
        "{unknown}"
    );
    retag(&dense, Some("another"));
    let foreign = detect::<Apart, _>(&dense.0, None, Never).unwrap_err();
    let foreign = foreign.to_string();
    assert!(foreign.contains("(made-up, made-up-routed)"), "{foreign}");
}

#[test]
fn a_folder_two_adapters_claim_is_reported_before_any_is_visited() {
    let dense = MadeUp::folder();
    for family in [None, Some(MadeUp::NAME)] {
        let claimed = detect::<(MadeUp, MadeUpRouted, MadeUp), _>(&dense.0, family, Never)
            .unwrap_err()
            .to_string();
        assert!(claimed.contains("more than one family"), "{claimed}");
    }
}

#[test]
fn a_parsers_error_is_kept_only_if_no_adapter_fits() {
    let dense = MadeUp::folder();
    for family in [None, Some(MadeUp::NAME)] {
        // The adapter that fits wins over the other's error, whichever comes first.
        let first = detect::<(Refusing, MadeUp), _>(&dense.0, family, Visited);
        let last = detect::<(MadeUp, MadeUpRouted, Refusing), _>(&dense.0, family, Visited);
        assert_eq!(first.unwrap(), visited::<MadeUp>());
        assert_eq!(last.unwrap(), visited::<MadeUp>());
        let refused = detect::<(Refusing, MadeUpRouted), _>(&dense.0, family, Never)
            .unwrap_err()
            .to_string();
        assert!(refused.contains("a config it refuses"), "{refused}");
    }
}
