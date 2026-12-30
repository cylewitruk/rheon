//! A host's file, for `--config`: the host as it [describes itself](description::Host), and beside that what it does: [`Leads`] or [`Works`].

use std::{
    fmt,
    path::{Path, PathBuf},
    slice,
};

use rheon::{
    builder::GpuUuid,
    cluster::{Host, RemoteDevice, description},
};
use rheon_settings::{Layers, strictly};
use serde::{
    Deserialize, Deserializer,
    de::{self, DeserializeOwned, MapAccess, Visitor, value::MapAccessDeserializer},
};
use serde_json::{Map, Value};

use crate::{ConfigError, Failure, args::Model};

/// What a host's file says that it does, `D`, beside what the host is.
#[derive(Debug)]
pub struct File<D> {
    /// The file.
    pub path: PathBuf,
    /// What the host is.
    pub host: description::Host,
    /// What it does.
    pub does: D,
    /// The settings that it has for that.
    pub settings: Map<String, Value>,
}

/// What a host's file can say that it does.
pub trait Does: DeserializeOwned {
    /// The keys of a file that say it. All others are of the host's description.
    const KEYS: &'static [&'static str];
}

/// It runs a model, and other hosts may join it.
#[derive(Debug, Deserialize)]
pub struct Leads {
    /// Where other hosts join.
    pub listen: Option<String>,
    /// Hosts that join, and that no cable says.
    #[serde(default)]
    pub also_wait_for: Vec<String>,
    /// The model.
    pub model: Runs,
    /// What runs its experts.
    #[serde(default)]
    pub experts: Shares,
}

/// The model that a host runs.
#[derive(Debug, Deserialize)]
pub struct Runs {
    /// The device that it runs on.
    pub on: String,
    /// Its folder, unless the command line names one.
    pub folder: Option<PathBuf>,
    /// As `--family` has it.
    pub family: Option<String>,
    /// As `--stored-as` has it.
    pub stored_as: Option<String>,
    /// As `--experts` has it.
    pub experts_from: Option<PathBuf>,
    /// As `--text` has it.
    pub text: Option<PathBuf>,
}

/// What runs a model's experts.
#[derive(Debug, Default, Deserialize)]
pub struct Shares {
    /// The devices that share them. The model's alone, unless this says others.
    pub over: Option<Vec<Shared>>,
}

/// A device that runs experts, as a file has it: its name, or `{ device, through }` for one of another host with the port that its requests leave
/// through.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shared {
    /// The device.
    pub device: String,
    /// The port of this host.
    pub through: Option<String>,
}

/// Read by what it is, not by trying each, so that a key that nothing reads is told of.
impl<'de> Deserialize<'de> for Shared {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(ReadsShared)
    }
}

struct ReadsShared;

impl<'de> Visitor<'de> for ReadsShared {
    type Value = Shared;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a device's name or { device, through }")
    }

    fn visit_str<E: de::Error>(self, device: &str) -> Result<Shared, E> {
        Ok(Shared {
            device: device.to_owned(),
            through: None,
        })
    }

    fn visit_map<A: MapAccess<'de>>(self, keys: A) -> Result<Shared, A::Error> {
        #[derive(Deserialize)]
        struct Keys {
            device: String,
            through: Option<String>,
        }

        let Keys { device, through } = Keys::deserialize(MapAccessDeserializer::new(keys))?;
        Ok(Shared { device, through })
    }
}

/// It works for another.
#[derive(Debug, Deserialize)]
pub struct Works {
    /// Where it joins the host that leads.
    pub leader: String,
    /// The services that it has for others. Without one it passes on what they say.
    #[serde(default)]
    pub serves: Vec<Serves>,
}

/// A model's experts, served from a device.
#[derive(Clone, Debug, Deserialize)]
pub struct Serves {
    /// The model's folder.
    pub experts: PathBuf,
    /// The device, or each of several.
    pub on: OneOrMore,
    /// As `--family` has it.
    pub family: Option<String>,
    /// As `--stored-as` has it.
    pub stored_as: Option<String>,
    /// As `--experts` has it.
    pub experts_from: Option<PathBuf>,
}

/// A name, or a list of them.
#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum OneOrMore {
    /// One.
    One(String),
    /// As many as there are.
    More(Vec<String>),
}

impl OneOrMore {
    /// They, in order.
    pub fn names(&self) -> &[String] {
        match self {
            Self::One(name) => slice::from_ref(name),
            Self::More(names) => names,
        }
    }
}

impl Does for Leads {
    const KEYS: &'static [&'static str] = &["listen", "also_wait_for", "model", "experts"];
}

impl Does for Works {
    const KEYS: &'static [&'static str] = &["leader", "serves"];
}

/// Changes the UUID that `options` of a device have, if they do, to the text that its driver has for it. One that isn't valid stays, and is refused with
/// the device.
fn normalize_uuid(options: &mut Map<String, Value>) {
    if let Some(Value::String(text)) = options.get_mut("uuid")
        && let Ok(uuid) = text.parse::<GpuUuid>()
    {
        *text = uuid.to_string();
    }
}

impl<D: Does> File<D> {
    /// Reads `path`, TOML or JSON by its extension. Fails if it has a key that nobody reads.
    pub fn read(path: &Path) -> Result<Self, Failure> {
        let mut host: Map<String, Value> = Layers::new().file(path).read()?.settings;
        let mut taken = |keys: &[&str]| -> Map<String, Value> {
            let keys = keys.iter();
            keys.filter_map(|key| host.remove_entry(*key)).collect()
        };
        let settings = match taken(&["settings"]).remove("settings") {
            None => Map::new(),
            Some(Value::Object(settings)) => settings,
            Some(_) => return Err(Failure::at(path, ConfigError::Settings)),
        };

        let at = |error| Failure::at(path, Failure::Settings(error));
        let does = strictly::<D>(&taken(D::KEYS).into()).map_err(at)?;
        let mut host = strictly::<description::Host>(&host.into()).map_err(at)?;
        let unread = [does.unread, host.unread].concat();
        if !unread.is_empty() {
            return Err(Failure::at(path, ConfigError::Unread(unread)));
        }

        for device in host.settings.devices.values_mut() {
            normalize_uuid(&mut device.options);
        }
        Ok(Self {
            path: path.to_owned(),
            host: host.settings,
            does: does.settings,
            settings,
        })
    }

    /// What is wrong with it.
    pub fn wrong(&self, error: impl Into<Failure>) -> Failure {
        Failure::at(&self.path, error)
    }

    /// That its device `name` is one of `backend`, which this program hasn't.
    pub fn without(&self, name: &str, backend: &str) -> Failure {
        self.wrong(ConfigError::Backend {
            device: name.to_owned(),
            backend: backend.to_owned(),
        })
    }

    /// Its device `name`, as it describes it.
    pub fn device(&self, name: &str) -> Result<&description::Device, Failure> {
        let device = self.host.devices.get(name);
        device.ok_or_else(|| self.wrong(ConfigError::Device(name.to_owned())))
    }

    /// The device that `name` means.
    pub fn named(&self, name: &str) -> Result<Named, Failure> {
        if self.host.devices.contains_key(name) {
            return Ok(Named::Own(name.to_owned()));
        }
        let Some((host, device)) = name.rsplit_once('.') else {
            return Err(self.wrong(ConfigError::Device(name.to_owned())));
        };
        if host == self.host.name {
            self.device(device)?;
            return Ok(Named::Own(device.to_owned()));
        }
        Ok(Named::There(Host::remote(host).device(device)))
    }
}

/// A device that a host's file means.
#[derive(Debug)]
pub enum Named {
    /// One of the host's own, by its name there: `"gpu"`.
    Own(String),
    /// Another host's: `"shelf.gpu"`.
    There(RemoteDevice),
}

impl Runs {
    /// `model`, as the command line has it, with what this says beside that.
    pub fn under(&self, model: &mut Model) {
        if let Some(folder) = &self.folder
            && model.dir.as_os_str().is_empty()
        {
            model.dir.clone_from(folder);
        }
        or(&mut model.family, &self.family);
        or(&mut model.stored_as, &self.stored_as);
        or(&mut model.experts, &self.experts_from);
    }
}

impl Serves {
    /// The device that is named first, and the others.
    pub fn devices(&self) -> Result<(&String, &[String]), ConfigError> {
        self.on.names().split_first().ok_or(ConfigError::Nowhere)
    }

    /// The model whose experts it serves.
    pub fn model(&self) -> Model {
        let Self {
            experts,
            family,
            stored_as,
            experts_from,
            ..
        } = self.clone();
        Model {
            dir: experts,
            family,
            experts: experts_from,
            stored_as,
            ..Model::default()
        }
    }
}

/// `said`, or what `else_said` is without that.
pub fn or<T: Clone>(said: &mut Option<T>, else_said: &Option<T>) {
    if said.is_none() {
        said.clone_from(else_said);
    }
}

#[cfg(test)]
mod tests {
    use std::{assert_matches, fs};

    use rheon_testing::folder::Folder;

    use super::*;

    /// `text` read as a host's file.
    #[expect(clippy::unwrap_in_result, reason = "what a test needs is there")]
    fn read<D: Does>(text: &str) -> Result<File<D>, String> {
        let folder = Folder::new("config");
        let path = folder.path().join("host.toml");
        fs::write(&path, text).unwrap();
        File::read(&path).map_err(|error| error.to_string())
    }

    const DESK: &str = r#"
        name = "desk"
        memory_gib = 40
        devices.gpu = { backend = "metal", memory = "host" }
        devices."gpu.two" = { backend = "cuda", own_memory_gib = 7, ordinal = 1 }
        ports.left = { to = "shelf", rdma = { device = "rdma_en5" } }
    "#;

    #[test]
    fn a_file_says_what_a_host_is_and_does() {
        let file = read::<Leads>(&format!(
            r#"{DESK}
            listen = "0.0.0.0:7000"
            also_wait_for = ["relay"]
            [model]
            folder = "/models/glm"
            on = "gpu"
            [experts]
            over = ["gpu", "shelf.gpu"]
            [settings]
            store.gib = 30
            placement.weights = {{ "shelf.gpu" = 2 }}
            "#
        ))
        .unwrap();
        assert_eq!(file.host.name, "desk");
        assert_eq!(file.host.devices.len(), 2);
        assert_eq!(
            file.host.ports["left"].offers["rdma"].open["device"],
            "rdma_en5"
        );
        assert_eq!(file.does.listen.as_deref(), Some("0.0.0.0:7000"));
        assert_eq!(file.does.model.on, "gpu");
        assert_eq!(file.does.experts.over.as_ref().unwrap().len(), 2);
        assert_eq!(file.settings["placement"]["weights"]["shelf.gpu"], 2);

        // The command line's folder comes first.
        let mut model = Model::default();
        file.does.model.under(&mut model);
        assert_eq!(model.dir, Path::new("/models/glm"));
        model.dir = PathBuf::from("/other");
        file.does.model.under(&mut model);
        assert_eq!(model.dir, Path::new("/other"));

        let worker = read::<Works>("name = \"relay\"\nleader = \"desk:7000\"").unwrap();
        assert!(worker.does.serves.is_empty() && worker.settings.is_empty());
    }

    /// A driver has one text for a UUID, and a file may have another. What isn't one stays as it is, to be refused with its device.
    #[test]
    fn a_files_uuid_is_read_however_it_is_written() {
        let uuid = "5f3c1a2b-0d4e-4c6f-8a9b-1c2d3e4f5a6b";
        for (written, read_as) in [
            (format!("GPU-{}", uuid.to_uppercase()), uuid),
            (uuid.to_owned(), uuid),
            ("GPU-1".to_owned(), "GPU-1"),
        ] {
            let file = read::<Works>(&format!(
                "name = \"tower\"\nleader = \"desk:7000\"\n\
                 devices.ada = {{ backend = \"cuda\", memory = \"own\", uuid = \"{written}\" }}"
            ));
            let options = &file.unwrap().host.devices["ada"].options;
            assert_eq!(options["uuid"], read_as);
        }
    }

    /// The readme's files are as it says.
    #[test]
    fn the_readmes_files_are_read() {
        let readme = include_str!("../README.md");
        let files = readme.split("```toml\n").skip(1);
        let files: Vec<_> = files.filter_map(|rest| rest.split("```").next()).collect();
        let [shelf, desk, tower] = files[..] else {
            panic!("{} files", files.len());
        };

        let shelf = read::<Works>(shelf).unwrap();
        assert_eq!(shelf.does.serves[0].model().dir, Path::new("/models/glm"));
        let (first, others) = shelf.does.serves[0].devices().unwrap();
        shelf.device(first).unwrap();
        assert_eq!(others, [""; 0]);
        for file in [desk, tower] {
            let file = read::<Leads>(file).unwrap();
            file.device(&file.does.model.on).unwrap();
            for shared in file.does.experts.over.as_ref().unwrap() {
                file.named(&shared.device).unwrap();
            }
        }
    }

    #[test]
    fn a_device_is_the_hosts_own_or_anothers() {
        let file = read::<Leads>(&format!("{DESK}\nmodel.on = \"gpu\"")).unwrap();
        for own in ["gpu", "desk.gpu"] {
            assert_matches!(file.named(own).unwrap(), Named::Own(name) if name == "gpu");
        }
        assert_matches!(file.named("gpu.two").unwrap(), Named::Own(name) if name == "gpu.two");
        for (name, host) in [("shelf.gpu", "shelf"), ("a.b.gpu", "a.b")] {
            assert_matches!(
                file.named(name).unwrap(),
                Named::There(device) if (device.host(), device.name()) == (host.into(), "gpu")
            );
        }
        for unknown in ["card", "desk.card"] {
            let refused = file.named(unknown).unwrap_err().to_string();
            assert!(
                refused.ends_with("the host has no device \"card\""),
                "{refused}"
            );
        }
    }

    #[test]
    fn what_nobody_reads_is_refused_by_its_path() {
        let refused = |text: &str, says: &str| {
            let error = read::<Leads>(&format!("{DESK}\n{text}")).unwrap_err();
            assert!(error.contains(says), "{error}");
        };
        refused(
            "model = { on = \"gpu\", fodler = \"a\" }\nmemory_gb = 3",
            "nothing reads model.fodler, memory_gb",
        );
        // What a worker says, a leader doesn't.
        refused(
            "model.on = \"gpu\"\nleader = \"desk:7000\"",
            "nothing reads leader",
        );
        refused("model.on = \"gpu\"\nsettings = 3", "settings");
        refused("", "model");
        refused("model.on = 3", "model.on");
        let error = read::<Works>("name = \"relay\"").unwrap_err();
        assert!(error.contains("leader"), "{error}");
    }
}
