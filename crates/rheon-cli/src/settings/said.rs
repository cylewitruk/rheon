//! What is said of a host's settings, for all of its devices and for each: [`Said`].

use std::collections::BTreeSet;

use rheon_settings::{Layers, Result, Settings, unread_by_all};
use serde_json::{Map, Value};

/// What a table of settings says of each device alone.
const DEVICES: &str = "devices";

/// What stands, among a device's sections, for something said of it that isn't a table: nothing reads it.
const NO_TABLE: &str = "";

/// The sections that are of the host, or of its model, so that no device has its own.
const OF_THE_HOST: [&str; 8] = [
    "build",
    "cluster",
    "engine",
    "link",
    "migrate",
    "model",
    "placement",
    "tables",
];

/// Settings that a user gave, in layers of which a later one wins. Each says something for all of a host's devices, and, under `devices.NAME`,
/// something for one, which wins over the same layer's for all.
#[derive(Debug, Default)]
pub struct Said(Vec<Step>);

/// One thing said, of one device if it names that.
#[derive(Debug)]
struct Step {
    device: Option<String>,
    says: Says,
}

#[derive(Debug)]
enum Says {
    /// Sections, by their names.
    Table(Map<String, Value>),
    /// A setting, as `path=value`.
    Change(String),
}

impl Said {
    /// And what `table` says, `devices` in it being by their names.
    #[must_use]
    pub fn table(mut self, mut table: Map<String, Value>) -> Self {
        let mut devices = Vec::new();
        match table.remove(DEVICES) {
            Some(Value::Object(tables)) => devices.extend(tables),
            // It names no device, so it stays, and nothing reads it.
            Some(other) => drop(table.insert(DEVICES.to_owned(), other)),
            None => {}
        }

        let step = |device, says| Step {
            device,
            says: Says::Table(says),
        };
        self.0.push(step(None, table));
        for (device, says) in devices {
            let says = match says {
                Value::Object(says) => says,
                other => Map::from_iter([(NO_TABLE.to_owned(), other)]),
            };
            self.0.push(step(Some(device), says));
        }
        self
    }

    /// And `change`, a setting as `path=value`, which is for the one of `devices` that the path begins with, if it does.
    #[must_use]
    pub fn change<'a>(mut self, change: &str, devices: impl Iterator<Item = &'a String>) -> Self {
        let of_device = change.strip_prefix(DEVICES);
        let of_device = of_device.and_then(|rest| rest.strip_prefix('.'));
        let of = |device: &'a String| {
            let setting = of_device?
                .strip_prefix(device.as_str())?
                .strip_prefix('.')?;
            Some((device.clone(), setting))
        };
        // The longest name, where one begins another.
        let of = devices.filter_map(of).max_by_key(|(name, _)| name.len());
        let (device, change) = of.map_or((None, change), |(device, change)| (Some(device), change));
        self.0.push(Step {
            device,
            says: Says::Change(change.to_owned()),
        });
        self
    }

    /// `layers`, and what is said for all and for `device`, if one is given.
    pub fn over(&self, layers: Layers, device: Option<&str>) -> Result<Layers> {
        let said = (self.0.iter())
            .filter(|step| step.device.is_none() || step.device.as_deref() == device);
        said.map(|step| &step.says).try_fold(layers, layered)
    }

    /// The paths of what was said that nobody read, `read` being the settings of each of the host's devices that were asked for, by name; or
    /// of the host, without one.
    pub fn unread(&self, read: &[(Option<&str>, &Settings)]) -> Result<Vec<String>> {
        let only = |device: Option<&str>| {
            let of = self
                .0
                .iter()
                .filter(|step| step.device.as_deref() == device);
            let said = of.map(|step| &step.says).try_fold(Layers::new(), layered)?;
            Ok::<Map<String, Value>, rheon_settings::Error>(said.read()?.settings)
        };

        // What is said for all is read once anybody has.
        let all = only(None)?;
        let unread = unread_by_all(read.iter().map(|&(_, settings)| settings));
        let unread = unread.iter().filter(|steps| has(&all, steps));
        let mut refused: Vec<String> = unread.map(|steps| steps.join(".")).collect();

        let devices: BTreeSet<_> = (self.0.iter())
            .filter_map(|step| step.device.as_deref())
            .collect();
        for device in devices {
            let of_device = read.iter().find(|(name, _)| *name == Some(device));
            let Some((_, settings)) = of_device else {
                refused.push(format!("{DEVICES}.{device}"));
                continue;
            };
            let own = only(Some(device))?;
            let of_the_host = own
                .keys()
                .filter(|name| OF_THE_HOST.contains(&name.as_str()));
            let unread = unread_by_all([*settings]).into_iter();
            let unread = unread.filter(|steps| has(&own, steps));
            let steps = of_the_host.map(|name| vec![name.clone()]).chain(unread);
            refused.extend(steps.map(|steps| match &*steps.join(".") {
                NO_TABLE => format!("{DEVICES}.{device}"),
                path => format!("{DEVICES}.{device}.{path}"),
            }));
        }
        // One that nobody asked a device for is there by its section and by its path.
        refused.sort_unstable();
        refused.dedup();
        Ok(refused)
    }
}

/// `layers`, and what `says` does.
fn layered(layers: Layers, says: &Says) -> Result<Layers> {
    match says {
        Says::Table(table) => layers.table(table.clone()),
        Says::Change(change) => layers.change(change),
    }
}

/// Whether `table` has something where `steps` lead.
fn has(table: &Map<String, Value>, steps: &[String]) -> bool {
    let Some((first, rest)) = steps.split_first() else {
        return true;
    };
    let mut at = table.get(first);
    for name in rest {
        at = match at {
            Some(Value::Object(table)) => table.get(name),
            Some(Value::Array(list)) => name.parse().ok().and_then(|place: usize| list.get(place)),
            _ => None,
        };
    }
    at.is_some()
}

#[cfg(test)]
mod tests {
    use rheon_settings::Section;
    use serde::{Deserialize, Serialize};

    use super::*;

    /// A store, as a device reads it.
    #[derive(Debug, Default, Deserialize, PartialEq, Serialize)]
    #[serde(default)]
    struct Store {
        gib: usize,
        readers: usize,
        by: Map<String, Value>,
    }

    impl Section for Store {
        const NAME: &'static str = "store";
    }

    fn table(text: &'static str) -> Map<String, Value> {
        Layers::new().toml(text).read().unwrap().settings
    }

    fn said(text: &'static str, changes: &[&str]) -> Said {
        let devices = ["ada".to_owned(), "ada.two".to_owned()];
        (changes.iter()).fold(Said::default().table(table(text)), |said, change| {
            said.change(change, devices.iter())
        })
    }

    /// What `device` reads of `said`.
    fn read(said: &Said, device: Option<&str>) -> (Store, Settings) {
        let layers = Layers::new().toml("store.gib = 1\nstore.readers = 1");
        let mut settings = said.over(layers, device).unwrap().settings().unwrap();
        (settings.section().unwrap(), settings)
    }

    #[test]
    fn a_later_layer_wins_whether_it_is_for_all_or_for_one() {
        let gib = |said: &Said, device| read(said, Some(device)).0.gib;

        let file = "store.gib = 2\ndevices.ada.store.gib = 3";
        let of_file = said(file, &[]);
        assert_eq!([gib(&of_file, "ada"), gib(&of_file, "cores")], [3, 2]);
        // What a layer doesn't say is the one's before.
        assert_eq!(read(&of_file, Some("ada")).0.readers, 1);

        let for_all = said(file, &["store.gib=4"]);
        assert_eq!([gib(&for_all, "ada"), gib(&for_all, "cores")], [4, 4]);
        let for_one = said(file, &["devices.ada.store.gib=5", "store.readers=6"]);
        assert_eq!([gib(&for_one, "ada"), gib(&for_one, "cores")], [5, 2]);
        assert_eq!(read(&for_one, Some("ada")).0.readers, 6);

        // A device is meant by the whole of its name.
        let dotted = said(file, &["devices.ada.two.store.gib=7"]);
        assert_eq!([gib(&dotted, "ada"), gib(&dotted, "ada.two")], [3, 7]);
    }

    #[test]
    fn what_nobody_read_is_told_by_its_path() {
        let unread = |text: &'static str, changes: &[&str]| {
            let said = said(text, changes);
            let [ada, cores] = ["ada", "cores"].map(|device| read(&said, Some(device)).1);
            let read = [(Some("ada"), &ada), (Some("cores"), &cores)];
            said.unread(&read).unwrap()
        };

        assert_eq!(unread("store.gib = 2", &[]), [""; 0]);
        // A name with dots is one name.
        assert_eq!(unread("store.by = { \"shelf.gpu\" = 1 }", &[]), [""; 0]);
        assert_eq!(
            unread(
                "store.gbi = 2\nstroe.gib = 1\ndevices.ada.store.gbi = 1",
                &["devices.cores.other=1", "devices.attic.store.gib=2"],
            ),
            ["devices", "devices.ada.store.gbi", "store.gbi", "stroe"],
        );
        assert_eq!(
            unread("devices.attic.store.gib = 2\ndevices.cores = 3", &[]),
            ["devices.attic", "devices.cores"],
        );
        assert_eq!(unread("devices = 3", &[]), ["devices"]);
        // What is the host's isn't one device's.
        assert_eq!(
            unread("devices.ada.placement.helper_share = 1.0", &[]),
            ["devices.ada.placement"],
        );

        // One device reads a section whole, but for a mistake in it, and the other doesn't ask for it.
        let mixed = said("store.gbi = 2\nlist = [{ a = 1 }]", &[]);
        let store = read(&mixed, Some("ada")).1;
        let other = mixed.over(Layers::new(), Some("cores")).unwrap();
        let read_by = [
            (Some("ada"), &store),
            (Some("cores"), &other.settings().unwrap()),
        ];
        assert_eq!(mixed.unread(&read_by).unwrap(), ["list", "store.gbi"]);

        // Of a host that has no device to ask for.
        let host = said("store.gib = 2\ndevices.ada.store.gib = 1", &[]);
        let settings = host.over(Layers::new(), None).unwrap().settings().unwrap();
        assert_eq!(
            host.unread(&[(None, &settings)]).unwrap(),
            ["devices.ada", "store"]
        );
    }

    /// What a preset says is nobody's mistake.
    #[test]
    fn only_what_was_said_is_told_of() {
        let said = said("store.gib = 2", &[]);
        let layers = Layers::new().toml("[metal]\nkeepalive_us = 50\n[store]\nolder = 1");
        let mut settings = said.over(layers, Some("ada")).unwrap().settings().unwrap();
        settings.section::<Store>().unwrap();
        assert_eq!(settings.unread(), ["metal", "store.older"]);
        assert_eq!(said.unread(&[(Some("ada"), &settings)]).unwrap(), [""; 0]);
    }
}
