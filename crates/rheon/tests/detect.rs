//! Detection over a list of the made-up models: one is found by its tags, or by its family's name, and the family's parser checks the
//! folder either way; a folder that two claim is reported before any is visited; a parser's error is kept only if no model fits.

#![cfg(unix)]

use std::{any, assert_matches, error::Error as _, fs};

use rheon::{
    LayerNames, Result,
    builder::{
        ModelError,
        detect::{Visit, detect},
    },
    error::Cause,
    experts_store::Home,
    family::{Dense, Family, Model},
    testing::{self, Config, MadeUp, MadeUpFamily, MadeUpRelease, MadeUpRouted},
};
use rheon_testing::folder::Folder as Made;
use serde_json::{Value, json};

/// The model it visits, by its type's name.
struct Visited;

impl<M: Model> Visit<M> for Visited {
    type Output = &'static str;

    fn visit(self) -> &'static str {
        any::type_name::<M>()
    }
}

/// What [`Visited`] gives of the model `M`.
fn visited<M: Model>() -> &'static str {
    any::type_name::<M>()
}

/// Visits no model.
struct Never;

impl<M: Model> Visit<M> for Never {
    type Output = ();

    fn visit(self) {
        panic!("{} visited", M::NAME);
    }
}

/// A family of the made-up one's name, whose parser refuses every config.
struct RefusingFamily;

/// A failure unique to this test family.
#[derive(Debug, thiserror::Error)]
#[error("a config it refuses")]
struct Refused;

impl Family for RefusingFamily {
    const NAME: &'static str = MadeUpFamily::NAME;
    type Config = Config;
    type Options = ();

    fn config(_: &Value) -> Result<Config, Cause> {
        Err(Cause::new(Refused))
    }

    fn validate(config: &Config) -> Result<()> {
        config.validate()
    }

    fn experts(_: &Config, (): &(), _: Home) -> Result<Vec<LayerNames>> {
        Ok(Vec::new())
    }
}

/// Its model, which claims the made-up dense model's folders.
struct Refusing;

impl Model for Refusing {
    type Family = RefusingFamily;
    type Kind = Dense;

    fn tagged(document: &Value) -> bool {
        MadeUp::tagged(document)
    }
}

/// Another family, whose one model claims no folder.
struct Another;

impl Family for Another {
    const NAME: &'static str = "another";
    type Config = Config;
    type Options = ();

    fn validate(config: &Config) -> Result<()> {
        config.validate()
    }

    fn experts(_: &Config, (): &(), _: Home) -> Result<Vec<LayerNames>> {
        Ok(Vec::new())
    }
}

impl Model for Another {
    type Family = Self;
    type Kind = Dense;

    fn tagged(_: &Value) -> bool {
        false
    }

    fn fits(_: &Config) -> bool {
        false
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
fn a_model_is_found_by_its_tags_or_its_familys_name() {
    let found = |made: &Made, family: Option<&str>| {
        detect::<(MadeUp, MadeUpRouted, Another), _>(&made.0, family, Visited)
            .map_err(|e| e.to_string())
    };
    let (dense, routed) = (MadeUp::folder(), MadeUpRouted::folder());
    assert_eq!(found(&dense, None), Ok(visited::<MadeUp>()));
    assert_eq!(found(&routed, None), Ok(visited::<MadeUpRouted>()));
    // A name skips the tags, and the config tells which of the family's models it is.
    retag(&dense, Some("foreign"));
    let foreign = found(&dense, None).unwrap_err();
    assert!(foreign.contains("\"foreign\""), "{foreign}");
    let named = Some(MadeUpFamily::NAME);
    assert_eq!(found(&dense, named), Ok(visited::<MadeUp>()));
    assert_eq!(found(&routed, named), Ok(visited::<MadeUpRouted>()));
    let other = found(&dense, Some(<Another as Family>::NAME)).unwrap_err();
    assert!(other.contains("no model of the family loads"), "{other}");
    // No tags: refused, naming `--family`. A name the list lacks: refused, naming those it has, each once.
    retag(&dense, None);
    let untagged = found(&dense, None).unwrap_err();
    assert!(untagged.contains("--family"), "{untagged}");
    assert!(untagged.contains("(made-up, another)"), "{untagged}");
    let unknown = found(&dense, Some("mistral")).unwrap_err();
    assert!(
        unknown.ends_with("isn't built in: made-up, another"),
        "{unknown}"
    );
}

#[test]
fn a_release_is_found_by_its_sizes() {
    let found = |made: &Made| detect::<(MadeUp, MadeUpRelease), _>(&made.0, None, Visited);
    assert_eq!(
        found(&MadeUpRouted::folder()).unwrap(),
        visited::<MadeUpRelease>()
    );
    let other = Config {
        experts: 5,
        ..Config::routed()
    };
    let other = testing::folder_of(&other, testing::ROUTED, |_| false);
    assert_matches!(found(&other),Err(ModelError::Unsupported(path)) if path == other.0.join("config.json"));
}

#[test]
fn a_folder_two_models_claim_is_reported_before_any_is_visited() {
    let dense = MadeUp::folder();
    for family in [None, Some(MadeUpFamily::NAME)] {
        let claimed = detect::<(MadeUp, MadeUpRouted, MadeUp), _>(&dense.0, family, Never)
            .unwrap_err()
            .to_string();
        assert!(claimed.contains("more than one model"), "{claimed}");
    }
}

#[test]
fn a_parsers_error_is_kept_only_if_no_model_fits() {
    let dense = MadeUp::folder();
    for family in [None, Some(MadeUpFamily::NAME)] {
        // The model that fits wins over the other's error, whichever comes first.
        let first = detect::<(Refusing, MadeUp), _>(&dense.0, family, Visited);
        let last = detect::<(MadeUp, MadeUpRouted, Refusing), _>(&dense.0, family, Visited);
        assert_eq!(first.unwrap(), visited::<MadeUp>());
        assert_eq!(last.unwrap(), visited::<MadeUp>());
        let refused = detect::<(Refusing, MadeUpRouted), _>(&dense.0, family, Never);
        assert_matches!(refused, Err(ModelError::Family {path,source,..})
            if path == dense.0.join("config.json") && source.source().and_then(|cause|cause.downcast_ref::<Refused>()).is_some());
    }
}
