//! Which of a host's GPUs a driver is for.

use std::{fmt, str::FromStr};

use rheon_cluster::{Map, Value};
use serde::{Serialize, Serializer};

/// A GPU's universally unique identifier. It doesn't depend on the order in which a driver lists a host's GPUs, and CUDA and Vulkan return the same
/// one for an NVIDIA GPU.
///
/// It is read as `nvidia-smi -L` and `vulkaninfo` print it, and printed in lower case without a prefix:
///
/// ```
/// use rheon_devices::GpuUuid;
///
/// let uuid: GpuUuid = "GPU-5F3C1A2B-0D4E-4C6F-8A9B-1C2D3E4F5A6B".parse()?;
/// assert_eq!(uuid.to_string(), "5f3c1a2b-0d4e-4c6f-8a9b-1c2d3e4f5a6b");
/// # Ok::<_, rheon_devices::GpuUuidError>(())
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct GpuUuid([u8; 16]);

/// A text that isn't a GPU's UUID.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{0:?} isn't the UUID of a GPU, such as GPU-5f3c1a2b-0d4e-4c6f-8a9b-1c2d3e4f5a6b")]
pub struct GpuUuidError(String);

/// What `nvidia-smi` prints, in either case here, before the UUID of a GPU, or of an instance of one.
const PREFIXES: [&str; 2] = ["GPU-", "MIG-"];

/// How many hexadecimal digits each group of a UUID has.
const GROUPS: [usize; 5] = [8, 4, 4, 4, 12];

impl From<[u8; 16]> for GpuUuid {
    fn from(bytes: [u8; 16]) -> Self {
        Self(bytes)
    }
}

impl FromStr for GpuUuid {
    type Err = GpuUuidError;

    fn from_str(text: &str) -> Result<Self, GpuUuidError> {
        let error = || GpuUuidError(text.to_owned());
        let bare = match text.split_at_checked(4) {
            Some((start, bare))
                if PREFIXES
                    .iter()
                    .any(|prefix| prefix.eq_ignore_ascii_case(start)) =>
            {
                bare
            }
            _ => text,
        };

        let groups = bare.split('-').map(str::len);
        if !groups.eq(GROUPS) {
            return Err(error());
        }

        let digits = bare.chars().filter(|&digit| digit != '-');
        let mut digits = digits.map(|digit| digit.to_digit(16));
        let number = digits.try_fold(0_u128, |number, digit| {
            Some(number << 4 | u128::from(digit?))
        });
        number
            .map(|number| Self(number.to_be_bytes()))
            .ok_or_else(error)
    }
}

impl fmt::Display for GpuUuid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let digits = format!("{:032x}", u128::from_be_bytes(self.0));
        let mut rest = digits.as_str();
        for (place, digits) in GROUPS.into_iter().enumerate() {
            let (group, behind) = rest.split_at(digits);
            let before = if place == 0 { "" } else { "-" };
            write!(f, "{before}{group}")?;
            rest = behind;
        }
        Ok(())
    }
}

impl fmt::Debug for GpuUuid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "GpuUuid({self})")
    }
}

/// As it is printed.
impl Serialize for GpuUuid {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

/// Whether a GPU is built into the processor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GpuKind {
    /// Built into the processor, with whose memory it works.
    Integrated,
    /// A GPU with memory of its own.
    Discrete,
}

impl GpuKind {
    /// All kinds.
    const ALL: [Self; 2] = [Self::Integrated, Self::Discrete];

    /// The kind that is printed as `text`.
    fn named(text: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.to_string() == text)
    }
}

impl fmt::Display for GpuKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Integrated => "integrated",
            Self::Discrete => "discrete",
        })
    }
}

/// Which of the GPUs that a driver lists is meant. It is written as it is read: `0`, `integrated`, or a UUID.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GpuChoice {
    /// The GPU with this number in the driver's list, from zero. Numbers can change, and two drivers can number the same GPUs differently.
    Ordinal(usize),
    /// The only GPU of this kind.
    Kind(GpuKind),
    /// The GPU with this UUID.
    Uuid(GpuUuid),
}

/// The first GPU.
impl Default for GpuChoice {
    fn default() -> Self {
        Self::Ordinal(0)
    }
}

impl From<usize> for GpuChoice {
    fn from(ordinal: usize) -> Self {
        Self::Ordinal(ordinal)
    }
}

impl fmt::Display for GpuChoice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ordinal(ordinal) => ordinal.fmt(f),
            Self::Kind(kind) => kind.fmt(f),
            Self::Uuid(uuid) => uuid.fmt(f),
        }
    }
}

/// A text that chooses no GPU.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{0:?} is neither the number of a GPU, nor `integrated` or `discrete`, nor a UUID")]
pub struct GpuChoiceError(String);

impl FromStr for GpuChoice {
    type Err = GpuChoiceError;

    fn from_str(text: &str) -> Result<Self, GpuChoiceError> {
        let ordinal = text.parse().ok().map(Self::Ordinal);
        ordinal
            .or_else(|| GpuKind::named(text).map(Self::Kind))
            .or_else(|| text.parse().ok().map(Self::Uuid))
            .ok_or_else(|| GpuChoiceError(text.to_owned()))
    }
}

impl GpuChoice {
    /// The names of the options that a device's description can have for it, each for one variant.
    pub const OPTIONS: [&str; 3] = ["ordinal", "kind", "uuid"];

    /// Returns the default name of the device that `backend` drives there, such as `cuda0` or `vulkan-integrated`.
    pub fn label(&self, backend: &str) -> String {
        match self {
            Self::Ordinal(ordinal) => format!("{backend}{ordinal}"),
            Self::Kind(_) | Self::Uuid(_) => format!("{backend}-{self}"),
        }
    }

    /// Returns the options of the device's description, as [`Driver::options`](rheon_cluster::Driver::options) does.
    pub fn options(&self) -> Map<String, Value> {
        let [ordinal, kind, uuid] = Self::OPTIONS;
        let (name, value) = match self {
            Self::Ordinal(number) => (ordinal, Value::from(*number)),
            Self::Kind(_) => (kind, self.to_string().into()),
            Self::Uuid(_) => (uuid, self.to_string().into()),
        };
        Map::from_iter([(name.to_owned(), value)])
    }

    /// Returns the choice that `options` describe: the first GPU, unless one of them is a valid choice.
    /// [`Host::driven`](rheon_cluster::Host::driven) refuses options that don't agree with it, such as a second choice.
    pub fn described(options: &Map<String, Value>) -> Self {
        let [ordinal, kind, uuid] = Self::OPTIONS.map(|name| options.get(name));
        let ordinal = || Some(Self::Ordinal(ordinal?.as_u64()?.try_into().ok()?));
        let kind = || Some(Self::Kind(GpuKind::named(kind?.as_str()?)?));
        let uuid = || Some(Self::Uuid(uuid?.as_str()?.parse().ok()?));
        ordinal().or_else(kind).or_else(uuid).unwrap_or_default()
    }

    /// Returns the GPU of `found`, a driver's whole list in its order, that this chooses. Fails unless there is exactly one.
    pub fn among(self, found: Vec<GpuInfo>) -> Result<GpuInfo, GpuError> {
        let is_chosen = |gpu: &GpuInfo| match self {
            Self::Ordinal(ordinal) => gpu.ordinal == ordinal,
            Self::Kind(kind) => gpu.kind == Some(kind),
            Self::Uuid(uuid) => gpu.uuid == Some(uuid),
        };
        let (mut matching, others): (Vec<_>, Vec<_>) = found.into_iter().partition(is_chosen);
        match matching.pop() {
            None => Err(GpuError::NotFound {
                choice: self,
                found: others,
            }),
            Some(gpu) if matching.is_empty() => Ok(gpu),
            Some(gpu) => {
                matching.push(gpu);
                Err(GpuError::Ambiguous {
                    choice: self,
                    matching,
                })
            }
        }
    }
}

/// A GPU in a driver's list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuInfo {
    /// Its number there.
    pub ordinal: usize,
    /// The name of the product.
    pub name: String,
    /// Its kind, if the driver returns one.
    pub kind: Option<GpuKind>,
    /// Its UUID, if the driver returns one.
    pub uuid: Option<GpuUuid>,
    /// The driver, with its version if that is known.
    pub driver: String,
}

impl fmt::Display for GpuInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {} (", self.ordinal, self.name)?;
        if let Some(kind) = self.kind {
            write!(f, "{kind}, ")?;
        }
        if let Some(uuid) = self.uuid {
            write!(f, "UUID {uuid}, ")?;
        }
        write!(f, "driver {})", self.driver)
    }
}

/// `gpus`, one after another.
pub struct Listed<'a>(pub &'a [GpuInfo]);

impl fmt::Display for Listed<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0.is_empty() {
            return f.write_str("none");
        }
        for (place, gpu) in self.0.iter().enumerate() {
            let before = if place == 0 { "" } else { "; " };
            write!(f, "{before}{gpu}")?;
        }
        Ok(())
    }
}

/// A choice that isn't one GPU of a driver's. [`Devices::open`](crate::Devices::open) adds the device's name, if a driver fails with this as the cause of
/// an [`Error::Request`](rheon_core::Error::Request).
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum GpuError {
    /// No GPU matches.
    #[error("no GPU matches {choice}. Found: {}", Listed(found))]
    NotFound {
        /// The choice.
        choice: GpuChoice,
        /// Every GPU that the driver lists.
        found: Vec<GpuInfo>,
    },
    /// Several GPUs match.
    #[error("several GPUs match {choice}: {}", Listed(matching))]
    Ambiguous {
        /// The choice.
        choice: GpuChoice,
        /// The GPUs that match.
        matching: Vec<GpuInfo>,
    },
}

#[cfg(test)]
mod tests {
    use rheon_cluster::json;

    use super::*;

    const ADA: &str = "5f3c1a2b-0d4e-4c6f-8a9b-1c2d3e4f5a6b";

    fn uuid(text: &str) -> GpuUuid {
        text.parse().unwrap()
    }

    fn gpu(ordinal: usize, kind: Option<GpuKind>, last: u8) -> GpuInfo {
        let mut bytes = [0; 16];
        bytes[15] = last;
        GpuInfo {
            ordinal,
            name: format!("GPU of {last}"),
            kind,
            uuid: Some(bytes.into()),
            driver: "made up".to_owned(),
        }
    }

    #[test]
    fn a_uuid_is_read_as_drivers_print_it_and_printed_one_way() {
        let upper = ADA.to_uppercase();
        for text in [
            ADA,
            &upper,
            &format!("GPU-{ADA}"),
            &format!("GPU-{upper}"),
            &format!("MIG-{ADA}"),
            &format!("gpu-{ADA}"),
            &format!("mig-{ADA}"),
        ] {
            assert_eq!(uuid(text).to_string(), ADA, "{text}");
        }
        assert_eq!(json!(uuid(ADA)), json!(ADA));

        // Its bytes are in the order of its digits, and leading zeros stay.
        let bytes: [u8; 16] = std::array::from_fn(|place| u8::try_from(place).unwrap());
        let counted = "00010203-0405-0607-0809-0a0b0c0d0e0f";
        assert_eq!(GpuUuid::from(bytes).to_string(), counted);
        assert_eq!(uuid(counted), bytes.into());
    }

    #[test]
    fn what_isnt_a_uuid_is_refused() {
        for text in [
            "",
            "GPU-",
            "5f3c1a2b",
            "5f3c1a2b0d4e4c6f8a9b1c2d3e4f5a6b",
            "5f3c1a2b-0d4e-4c6f-8a9b-1c2d3e4f5a6",
            "5f3c1a2b-0d4e-4c6f-8a9b-1c2d3e4f5a6b-",
            "5f3c1a2g-0d4e-4c6f-8a9b-1c2d3e4f5a6b",
            "GPU-GPU-5f3c1a2b-0d4e-4c6f-8a9b-1c2d3e4f5a6b",
            "+f3c1a2b-0d4e-4c6f-8a9b-1c2d3e4f5a6b",
            "TPU-5f3c1a2b-0d4e-4c6f-8a9b-1c2d3e4f5a6b",
        ] {
            assert_eq!(text.parse::<GpuUuid>(), Err(GpuUuidError(text.to_owned())));
        }
    }

    /// Two GPUs may trade places in a driver's list, and only a number follows the place.
    #[test]
    fn a_kind_and_a_uuid_choose_the_same_gpu_whatever_the_order() {
        let (arc, ada) = (Some(GpuKind::Integrated), Some(GpuKind::Discrete));
        let one_way = vec![gpu(0, arc, 1), gpu(1, ada, 2)];
        let other_way = vec![gpu(0, ada, 2), gpu(1, arc, 1)];
        let last = |choice: GpuChoice, found: &Vec<GpuInfo>| {
            choice.among(found.clone()).unwrap().uuid.unwrap().0[15]
        };

        let by_kind = GpuChoice::Kind(GpuKind::Integrated);
        let by_uuid = GpuChoice::Uuid(one_way[1].uuid.unwrap());
        for found in [&one_way, &other_way] {
            assert_eq!(last(by_kind, found), 1);
            assert_eq!(last(by_uuid, found), 2);
        }
        assert_eq!(last(1.into(), &one_way), 2);
        assert_eq!(last(1.into(), &other_way), 1);
    }

    #[test]
    fn no_match_has_every_gpu_and_several_have_those_that_match() {
        let discrete = Some(GpuKind::Discrete);
        let found = vec![
            gpu(0, discrete, 1),
            gpu(1, Some(GpuKind::Integrated), 2),
            gpu(2, discrete, 3),
        ];

        for choice in [3.into(), GpuChoice::Uuid(uuid(ADA))] {
            let error = choice.among(found.clone()).unwrap_err();
            let found = found.clone();
            assert_eq!(error, GpuError::NotFound { choice, found });
        }

        let choice = GpuChoice::Kind(GpuKind::Discrete);
        let matching = vec![found[0].clone(), found[2].clone()];
        let error = choice.among(found).unwrap_err();
        assert_eq!(error, GpuError::Ambiguous { choice, matching });
        assert_eq!(
            error.to_string(),
            "several GPUs match discrete: \
             0: GPU of 1 (discrete, UUID 00000000-0000-0000-0000-000000000001, driver made up); \
             2: GPU of 3 (discrete, UUID 00000000-0000-0000-0000-000000000003, driver made up)"
        );

        // Two drivers can list one GPU. Its number still tells the entries apart.
        let twice = vec![gpu(0, None, 1), gpu(1, None, 1)];
        let by_uuid = GpuChoice::Uuid(twice[0].uuid.unwrap());
        std::assert_matches!(
            by_uuid.among(twice.clone()),
            Err(GpuError::Ambiguous { matching, .. }) if matching == twice
        );
        assert_eq!(GpuChoice::Ordinal(1).among(twice).unwrap().ordinal, 1);

        let none = GpuChoice::default().among(Vec::new()).unwrap_err();
        assert_eq!(none.to_string(), "no GPU matches 0. Found: none");
    }

    #[test]
    fn a_choice_is_described_and_read_again() {
        for (choice, options, label) in [
            (GpuChoice::Ordinal(2), json!({ "ordinal": 2 }), "made2"),
            (
                GpuChoice::Kind(GpuKind::Integrated),
                json!({ "kind": "integrated" }),
                "made-integrated",
            ),
            (
                GpuChoice::Uuid(uuid(ADA)),
                json!({ "uuid": ADA }),
                "made-5f3c1a2b-0d4e-4c6f-8a9b-1c2d3e4f5a6b",
            ),
        ] {
            assert_eq!(Value::Object(choice.options()), options);
            assert_eq!(GpuChoice::described(&choice.options()), choice);
            assert_eq!(choice.to_string().parse(), Ok(choice));
            assert_eq!(choice.label("made"), label);
        }

        assert_eq!(GpuChoice::described(&Map::new()), GpuChoice::Ordinal(0));
        for text in ["-1", "18446744073709551616", "Integrated", "gpu", ""] {
            assert_eq!(
                text.parse::<GpuChoice>(),
                Err(GpuChoiceError(text.to_owned()))
            );
        }
    }
}
