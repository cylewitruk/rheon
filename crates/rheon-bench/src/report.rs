//! The comparison, for a reader, from a run's files.

use std::{
    collections::BTreeSet,
    fmt::{self, Write as _},
    fs,
    path::Path,
};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    Result, RunError,
    driver::{Entered, Half, InCase, Run, Standing},
    error,
    protocol::Ran,
    stats::{Answer, Block, Draws, Interval, answer, pooled, quantile, ratio},
};

/// Version of a run's files.
pub const VERSION: u32 = 1;

/// Reads a run's files, whatever else is in `folder`.
fn read(folder: &Path) -> Result<(Run, Vec<Half>)> {
    let path = folder.join("run.json");
    let bytes = fs::read(&path).map_err(error::file(&path))?;
    let version = serde_json::from_slice::<Value>(&bytes).map_err(error::document(&path))?;
    if version["version"] != VERSION {
        return Err(RunError::Version {
            actual: version["version"].clone(),
            expected: VERSION,
        }
        .into());
    }
    let blocks = folder.join("blocks.jsonl");
    let halves = fs::read_to_string(&blocks).map_err(error::file(&blocks))?;
    let halves = halves
        .lines()
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()
        .map_err(error::document(&blocks))?;
    Ok((
        serde_json::from_slice(&bytes).map_err(error::document(&path))?,
        halves,
    ))
}

/// The report of the run in `folder`, in Markdown.
pub fn report(folder: &Path) -> Result<String> {
    let (run, halves) = read(folder)?;
    let mut out = String::new();
    write(&mut out, &run, &halves)?;
    Ok(out)
}

/// The timed samples of `ran`, in milliseconds.
fn timed(entry: &InCase, ran: &Ran) -> Vec<f64> {
    let timed = ran.samples.iter().skip(entry.case.samples.warm_up);
    timed.map(|s| s.elapsed_ns as f64 / 1e6).collect()
}

/// A pair's whole blocks, and how many aren't.
fn blocks(entry: &InCase, halves: &[&Half], count: usize) -> (Vec<Block>, usize) {
    let side = |block, side| {
        let half = halves.iter().find(|h| h.block == block && h.side == side)?;
        Some(timed(entry, half.ran.as_ref()?))
    };
    let whole: Vec<Block> = (0..count)
        .filter_map(|block| Some((side(block, 0)?, side(block, 1)?)))
        .collect();
    let lost = count - whole.len();
    (whole, lost)
}

/// A p95 in milliseconds, with its range.
fn tail(of: Option<(f64, Option<[f64; 2]>)>) -> String {
    match of {
        Some((p95, Some([low, high]))) => format!("{p95:.3} ({low:.3} to {high:.3})"),
        Some((p95, None)) => format!("{p95:.3}"),
        None => "–".into(),
    }
}

const fn said(answer: Answer) -> &'static str {
    match answer {
        Answer::Faster => "Faster, by enough to be worth it",
        Answer::FasterSomewhat => "Faster. Not known whether by enough",
        Answer::Same => "No difference that is worth anything",
        Answer::SlowerSomewhat => "Slower. Not known whether by enough to matter",
        Answer::Slower => "Slower, by enough to matter",
        Answer::Unknown => "Not known yet",
    }
}

fn write(out: &mut String, run: &Run, halves: &[Half]) -> fmt::Result {
    writeln!(out, "# Benchmark\n")?;
    let code = run.code.as_deref().unwrap_or("unknown");
    let worth = run.settings.run.worth * 100.0;
    writeln!(out, "| | |\n| ---- | ---- |")?;
    writeln!(out, "| Code | `{code}` |")?;
    for (name, what) in run.host.first().into_iter().flatten() {
        if ["system", "power", "memory_pressure"].contains(&name.as_str()) {
            writeln!(out, "| Host: {name} | {} |", cell(what))?;
        }
    }
    writeln!(out, "| Worth it | {worth}% of the time |")?;
    if !run.unread.is_empty() {
        writeln!(
            out,
            "| Settings that nobody read | {} |",
            cell(&run.unread.join(", "))
        )?;
    }
    for (case, entry) in run.cases.iter().enumerate() {
        writeln!(out, "\n## {}\n", entry.case.name)?;
        engines(out, entry)?;
        let lines = run.settings.compare.iter().enumerate();
        writeln!(
            out,
            "\n| Compared | Time | Blocks | Says |\n| ---- | ---- | ---- | ---- |"
        )?;
        for (pair, names) in lines {
            let own: Vec<&Half> = halves
                .iter()
                .filter(|h| (h.case, h.pair) == (case, pair))
                .collect();
            compared(out, run, entry, names, &own)?;
        }
    }
    Ok(())
}

/// `text` in one cell of a table.
fn cell(text: &str) -> String {
    text.replace('|', "\\|").replace('\n', "<br>")
}

fn engines(out: &mut String, entry: &InCase) -> fmt::Result {
    writeln!(
        out,
        "| Engine | Is | Runs | Result |\n| ---- | ---- | ---- | ---- |"
    )?;
    for (
        name,
        Entered {
            hello,
            prepared,
            standing,
        },
    ) in &entry.engines
    {
        let is = hello.as_ref().map_or_else(String::new, |hello| {
            let versions = hello.versions.iter().map(|(k, v)| format!("{k} {v}"));
            let versions: Vec<_> = [hello.device.clone()].into_iter().chain(versions).collect();
            versions.join(", ")
        });
        let runs = prepared.as_ref().map(|p| &p.what).filter(|w| !w.is_null());
        let runs = runs.map_or_else(String::new, |what| format!("`{what}`"));
        let stands = match standing {
            Standing::Right { verdict } => {
                let distance = verdict
                    .distance
                    .map_or_else(String::new, |d| format!(", {d:.3e} from exact"));
                format!("Right{distance} {}", verdict.notes)
            }
            Standing::Wrong { verdict } => format!("**Wrong** {}", verdict.notes),
            Standing::Unchecked => "Not checked".into(),
            Standing::NotRun { why } => format!("Not run: {why}"),
            Standing::Failed { why } => format!("**Failed**: {why}"),
        };
        writeln!(
            out,
            "| {name} | {} | {} | {} |",
            cell(&is),
            cell(&runs),
            cell(stands.trim())
        )?;
    }
    Ok(())
}

fn compared(
    out: &mut String,
    run: &Run,
    entry: &InCase,
    [first, second]: &[String; 2],
    halves: &[&Half],
) -> fmt::Result {
    let names = format!("{second} against {first}");
    let counts = [first, second].map(|name| entry.engines[name].standing.counts());
    if counts != [true; 2] {
        return writeln!(out, "| {names} | – | – | No comparison |");
    }
    let (whole, lost) = blocks(entry, halves, run.settings.run.blocks);
    let mut draws = Draws::new(run.settings.run.seed);
    let mut times = |name: &str, side: usize, of: &dyn Fn(&Block) -> Vec<f64>| {
        let own: Vec<Vec<f64>> = whole.iter().map(of).collect();
        let medians: Vec<f64> = own.iter().filter_map(|b| quantile(b, 0.5)).collect();
        let p95 = tail(pooled(&own, 0.95, &mut draws));
        let median = quantile(&medians, 0.5);
        let median = median.map_or_else(|| "–".into(), |v| format!("{v:.3} ms"));
        let gap = gap(entry, halves, side);
        let gap = gap.map_or_else(String::new, |g| format!(", gap {g:.3}"));
        format!("{name} {median}, p95 {p95}{gap}")
    };
    let a = times(first, 0, &|b| b.0.clone());
    let b = times(second, 1, &|b| b.1.clone());
    let (ratio, barred) = verdict(run, [first, second], halves, (&whole, lost));
    let barred = barred.map(|why| cell(&why));
    let share = ratio.map_or_else(
        || "–".into(),
        |r| format!("**{:.3}** ({:.3} to {:.3})", r.estimate, r.low, r.high),
    );
    let says = barred.unwrap_or_else(|| {
        let says = ratio.map(|r| said(answer(r, run.settings.run.worth)));
        says.unwrap_or("Not known yet").into()
    });
    writeln!(
        out,
        "| {names} | {share}<br>{b}<br>{a} | {} | {says} |",
        whole.len(),
    )
}

/// The second's time as a share of the first's over the `whole` blocks, unless something bars a verdict, and what does: a diagnostic
/// engine, an unfinished run, or blocks `lost`.
fn verdict(
    run: &Run,
    [first, second]: [&String; 2],
    halves: &[&Half],
    (whole, lost): (&[Block], usize),
) -> (Option<Interval>, Option<String>) {
    let engines = [first, second].map(|name| &run.settings.engines[name]);
    let lost = (lost > 0).then(|| {
        let why: BTreeSet<&str> = halves.iter().filter_map(|h| h.failed.as_deref()).collect();
        let why: Vec<_> = why.into_iter().collect();
        format!("{lost} lost. {}", why.join(". "))
    });

    // Blocks lost, and why, are said whatever else bars a verdict.
    let other = if engines.iter().any(|e| e.diagnostic) {
        Some("No comparison: one measures more than time")
    } else if !run.finished {
        Some("No verdict: the run isn't finished")
    } else {
        None
    };
    let barred = match (other, lost) {
        (Some(other), Some(lost)) => Some(format!("{other}. {lost}")),
        (Some(other), None) => Some(other.into()),
        (None, Some(lost)) => Some(format!("No verdict: {lost}")),
        (None, None) => None,
    };
    (ratio(whole).filter(|_| barred.is_none()), barred)
}

/// A pair's comparison on a case, as the report has it but unrounded.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Ratio {
    /// The case's name.
    pub case: String,
    /// The engine compared with.
    pub first: String,
    /// The engine compared.
    pub second: String,
    /// Blocks with both halves.
    pub blocks: usize,
    /// The second's time as a share of the first's, if there is a verdict.
    pub ratio: Option<Interval>,
    /// Why there is no comparison or verdict, if there isn't.
    pub barred: Option<String>,
}

/// Every comparison of the run in `folder`, case by case, in the order of its settings.
pub fn ratios(folder: &Path) -> Result<Vec<Ratio>> {
    let (run, halves) = read(folder)?;
    let mut all = Vec::new();
    for (case, entry) in run.cases.iter().enumerate() {
        for (pair, [first, second]) in run.settings.compare.iter().enumerate() {
            let own: Vec<&Half> = (halves.iter())
                .filter(|h| (h.case, h.pair) == (case, pair))
                .collect();
            let counts = [first, second].map(|name| entry.engines[name].standing.counts());
            let (whole, lost) = blocks(entry, &own, run.settings.run.blocks);
            let (ratio, barred) = if counts == [true; 2] {
                verdict(&run, [first, second], &own, (&whole, lost))
            } else {
                (None, Some("No comparison".into()))
            };
            all.push(Ratio {
                case: entry.case.name.clone(),
                first: first.clone(),
                second: second.clone(),
                blocks: whole.len(),
                ratio,
                barred,
            });
        }
    }
    Ok(all)
}

/// The middle one of the gaps before an engine's timed samples, in milliseconds, as they really were.
fn gap(entry: &InCase, halves: &[&Half], side: usize) -> Option<f64> {
    let gaps: Vec<f64> = halves
        .iter()
        .filter(|h| h.side == side)
        .filter_map(|h| h.ran.as_ref())
        .flat_map(|ran| ran.samples.iter().skip(entry.case.samples.warm_up))
        .filter_map(|s| Some(s.gap_ns? as f64 / 1e6))
        .collect();
    quantile(&gaps, 0.5)
}
