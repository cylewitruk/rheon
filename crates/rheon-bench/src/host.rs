//! What the host is doing, as far as it says.

use std::{
    collections::BTreeMap,
    fs::File,
    path::Path,
    process::{Command, Stdio},
};

use crate::{
    Error, HostSettings, Result,
    process::{self, Family},
};

/// What is asked, and how. What a host can't answer is left out.
const ASKED: [(&str, &[&str]); 7] = [
    ("system", &["uname", "-mrs"]),
    ("load", &["uptime"]),
    (
        "busiest",
        &["sh", "-c", "ps -Aceo pcpu,pmem,comm -r | head -n 8"],
    ),
    (
        "memory_pressure",
        &["sysctl", "-n", "kern.memorystatus_vm_pressure_level"],
    ),
    ("swap", &["sysctl", "-n", "vm.swapusage"]),
    ("thermal", &["pmset", "-g", "therm"]),
    ("power", &["sh", "-c", "pmset -g batt | head -n 1"]),
];

fn ask(command: &[&str]) -> Option<String> {
    let done = Command::new(command[0])
        .args(&command[1..])
        .stderr(Stdio::null())
        .output()
        .ok()?;
    let said = String::from_utf8_lossy(&done.stdout).trim().to_owned();
    (done.status.success() && !said.is_empty()).then_some(said)
}

/// The host's state.
pub fn state() -> BTreeMap<String, String> {
    ASKED
        .iter()
        .filter_map(|(name, command)| Some(((*name).into(), ask(command)?)))
        .collect()
}

/// The commit of the code in the current folder, with "dirty" if it isn't quite that.
pub fn code() -> Option<String> {
    ask(&["git", "describe", "--always", "--dirty", "--abbrev=40"])
}

/// The load of the last minute, from `uptime`'s words.
fn load(uptime: &str) -> Option<f64> {
    let (_, loads) = uptime.rsplit_once("load average")?;
    let digit = |c: char| c.is_ascii_digit();
    let first = &loads[loads.find(digit)?..];
    let end = first.find(|c| !digit(c) && c != '.');
    first[..end.unwrap_or(first.len())].parse().ok()
}

/// Fails if the host is busier than `settings` allow.
pub fn check(settings: &HostSettings, state: &BTreeMap<String, String>) -> Result<()> {
    let Some(max) = settings.max_load else {
        return Ok(());
    };
    match state.get("load").and_then(|l| load(l)) {
        Some(load) if load <= max => Ok(()),
        Some(load) => Err(Error::new(format!(
            "the host is busy: a load of {load}, above {max}"
        ))),
        None => Err(Error::new("the host doesn't say how busy it is")),
    }
}

/// A command that runs beside the driver, and is ended with it.
pub struct Sampler(#[expect(dead_code, reason = "ended when dropped")] Family);

impl Sampler {
    /// Starts `command`, whose output goes to file `to`.
    pub fn start(command: &[String], to: &Path) -> Result<Self> {
        let mut command = process::command(command, &BTreeMap::new())?;
        command.stdin(Stdio::null()).stdout(File::create(to)?);
        Ok(Self(Family::start(&mut command)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_busy_host_is_noticed_if_it_matters() {
        let state = |uptime: &str| BTreeMap::from([("load".into(), uptime.into())]);
        let mac = state("10:02  up 3 days, 2 users, load averages: 3.52 2.10 1.00");
        let linux = state(" 10:02:01 up 3 days,  2 users,  load average: 3.52, 2.10, 1.00");
        let max = |max_load| HostSettings {
            max_load,
            ..HostSettings::default()
        };
        for state in [&mac, &linux] {
            check(&max(None), state).unwrap();
            check(&max(Some(3.6)), state).unwrap();
            check(&max(Some(3.5)), state).unwrap_err();
        }
        check(&max(None), &BTreeMap::new()).unwrap();
        check(&max(Some(1.0)), &BTreeMap::new()).unwrap_err();
    }
}
