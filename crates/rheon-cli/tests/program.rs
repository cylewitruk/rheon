//! The program on the CPU, on made-up folders: every input and output, `.tok` files both ways, the end id among the output ids;
//! detection; roles a family refuses; `serve` answering a request; `migrate` then `verify` for each family with routed experts; ranks
//! over a routed set, with one that only forwards.

#![cfg(unix)]

#[path = "program/hosts.rs"]
mod hosts;

use std::{
    assert_matches,
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{self, Read as _, Write as _},
    iter,
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::Command,
    sync::{Arc, mpsc},
    thread,
};

use clap::Parser as _;
use jaccl_rs::fake::Fabric;
#[cfg(all(target_os = "linux", feature = "backend-vulkan"))]
use rheon::vulkan;
use rheon::{
    DType, TensorDesc, TensorView,
    chat::Unsupported,
    cluster::join::Listen,
    cpu,
    quant_mlx::AffineParams,
    records::COPY_BLOCK,
    safetensors::{Safetensors, write},
    testing::forms,
    tokens::{Specials, Tokens},
};
use rheon_arch_glm5::{
    family::Glm5,
    testing::{
        TEXT_FILES, fixtures as glm5_fixtures, guessing_folder, steps,
        text_folder as glm5_text_folder,
    },
};
use rheon_arch_qwen4::{
    family::{Qwen4, Qwen4Moe},
    testing::folder_of as qwen4_folder_of,
};
use rheon_cli::{
    CommandError, Failure, Io, Linking, Listed as _, args, family_of, main_on, relay,
    serve_experts_on, tok,
};
use rheon_testing::{cause, folder::Folder as Made};
use rheon_transport_jaccl::{Routed, builder::OnFabric, in_process_ranks};
use serde_json::{Value, json};
use tokio::sync::oneshot;

/// Parse the same argument list the program receives.
fn parse(args: &[&str]) -> Result<args::Command, Failure> {
    Ok(args::Command::try_parse_from(
        iter::once("rheon").chain(args.iter().copied()),
    )?)
}

/// What a run of the program wrote, and how it ended.
struct Ran {
    outcome: Result<(), Failure>,
    stdout: String,
    stderr: String,
}

/// The program, on the CPU, with `args` and `stdin`, its ranks linked as [`Here`] finds.
fn program(args: &[&str], stdin: &str) -> Ran {
    let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
    let mut io = Io {
        stdin: &mut stdin.as_bytes(),
        stdout: &mut stdout,
        stderr: &mut stderr,
        stop: None,
        listening: None,
    };
    let outcome = parse(args).and_then(|command| match &command {
        args::Command::Relay(given) => relay::<Here>(given, &mut io),
        args::Command::Run(run)
            if run.backend == Some(args::Chosen::Vulkan) && run.role == args::Role::Helper =>
        {
            serve_experts_on::<cpu::Backend, Here>(&command, &mut io)
        }
        _ => main_on::<cpu::Backend, Here>(&command, &mut io),
    });
    Ran {
        outcome,
        stdout: String::from_utf8(stdout).unwrap(),
        stderr: String::from_utf8(stderr).unwrap(),
    }
}

/// `path` as a string.
fn at(path: &Path) -> &str {
    path.to_str().unwrap()
}

/// The made-up GLM-5's settings: room for every expert, no extra layer.
const GLM5: [&str; 6] = [
    "--set",
    "store.gib=1",
    "--set",
    "store.slots=15",
    "--set",
    "model.drafts=false",
];

/// The file `name` of GLM-5's text fixtures.
fn text_fixture(name: &str) -> PathBuf {
    glm5_fixtures().path("text").join(name)
}

/// The made-up GLM-5 with the text files `files`, its config tagged as GLM-5's.
fn glm5(files: &[&str]) -> Made {
    let made = glm5_text_folder(&glm5_fixtures().path("text"), files);
    retag(&made, Some("glm5_next"), Some("glm5_next_text"));
    made
}

/// Generated four-bit expert matrices with no explicit format hint.
fn affine_glm5() -> Made {
    let mut text: Value = serde_json::from_str(steps::DOCUMENT).unwrap();
    text["model_type"] = json!("glm5_next_text");
    let config = json!({"model_type": "glm5_next", "text_config": text});
    let checkpoint = steps::Made::new(DType::BF16, steps::Format::FourBit);
    forms::folder("routed-affine", &config.to_string(), checkpoint.tensors())
}

/// `made`'s config with `outer` and `inner` as its tags.
fn retag(made: &Made, outer: Option<&str>, inner: Option<&str>) {
    edit(made, |document| {
        document["model_type"] = json!(outer);
        document["text_config"]["model_type"] = json!(inner);
    });
}

/// `made`'s config, changed by `change`; a tag set to null is left out.
fn edit(made: &Made, change: impl FnOnce(&mut Value)) {
    let path = made.0.join("config.json");
    let mut document: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    change(&mut document);
    let unset = |value: &mut Value| {
        if let Value::Object(fields) = value {
            fields.retain(|_, field| !field.is_null());
        }
    };
    unset(&mut document["text_config"]);
    unset(&mut document);
    fs::write(path, document.to_string()).unwrap();
}

/// GLM-5 run with `args` after its settings and folder.
fn glm5_run(made: &Made, args: &[&str], stdin: &str) -> Ran {
    let mut all = vec!["run", "--model", at(&made.0)];
    all.extend(GLM5);
    all.extend(args);
    program(&all, stdin)
}

/// The report in `path`.
fn report(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

/// The text fixtures' tokenizer.
fn tokens() -> Tokens {
    Tokens::from_tokenizer_json(text_fixture("tokenizer.json")).unwrap()
}

#[test]
fn a_prompt_from_a_file_or_standard_input_runs_through_the_chat_format() {
    let made = glm5(&TEXT_FILES);
    let out = Made::new("out");
    let prompt = out.0.join("prompt.txt");
    fs::write(&prompt, "Hello there!").unwrap();
    let (ids, reasoning, written) = (
        out.0.join("ids.tok"),
        out.0.join("reasoning.txt"),
        out.0.join("report.json"),
    );
    let args = [
        "--greedy",
        "--max-tokens",
        "6",
        "--output-tokens",
        at(&ids),
        "--reasoning",
        at(&reasoning),
        "--report",
        at(&written),
    ];
    let from_file = glm5_run(&made, &[&["--prompt", at(&prompt)][..], &args].concat(), "");
    from_file.outcome.unwrap();
    let picked = tok::read(&ids).unwrap();
    assert_eq!(picked.len(), 6);
    // GLM-5 begins its reply reasoning: the made-up model never closes it, so no content.
    assert_eq!(from_file.stdout, "");
    assert_ne!(fs::read_to_string(&reasoning).unwrap(), "");
    let read = report(&written);
    assert_eq!(read["version"], 1);
    assert_eq!(
        (read["family"].as_str(), read["role"].as_str()),
        (Some("glm5"), Some("alone"))
    );
    assert_eq!(read["turns"][0]["finish"], "limit");
    assert_eq!(read["turns"][0]["reply_tokens"], 6);
    assert_eq!(read["turns"][0]["reasoning_tokens"], 6);
    assert_eq!(read["turns"][0]["chooser"]["mode"], "greedy");
    assert_eq!(
        tok::parse(&read["turns"][0]["ids"].to_string()).unwrap(),
        picked
    );
    assert!(read["rank"]["room"].is_array());
    assert!(read["program"]["revision"].is_string());

    let from_stdin = glm5_run(&made, &args, "Hello there!");
    from_stdin.outcome.unwrap();
    assert_eq!(tok::read(&ids).unwrap(), picked);
}

/// The report of `model` run over a few ids with `args`.
fn reported(model: &Made, args: &[&str]) -> Value {
    let out = Made::new("out");
    let (input, written) = (out.0.join("in.tok"), out.0.join("report.json"));
    tok::write(&input, &[1, 7, 3, 2]).unwrap();
    let base = ["run", "--model", at(&model.0), "--input-tokens", at(&input)];
    let rest = ["--max-tokens", "1", "--report", at(&written)];
    let ran = program(&[&base[..], &rest, args].concat(), "");
    ran.outcome.unwrap();
    report(&written)
}

/// Reports list every setting of a run, with the values of its preset and the defaults for the rest. Only the size of the store is set here.
#[test]
fn a_report_lists_every_setting_with_its_default() {
    let glm5 = guessing_folder();
    retag(&glm5, Some("glm5_next"), Some("glm5_next_text"));
    let room = ["--set", "store.gib=1"];
    let glm5 = reported(&glm5, &room);
    let qwen4 = reported(&qwen4_folder_of("moe", |_| false), &room);
    let dense = reported(&qwen4_folder_of("dense", |_| false), &[]);

    let expected: Value = serde_json::from_str(include_str!("settings.json")).unwrap();
    for (name, report) in [("glm5", glm5), ("qwen4", qwen4), ("qwen4-dense", dense)] {
        let settings = &report["settings"];
        assert_eq!(settings, &expected[name], "{name}: {settings}");
    }
}

#[test]
fn a_report_has_the_settings_as_read_and_names_those_nothing_reads() {
    // A model with experts: the preset, the file, then the changes; every section with its defaults, its migration's too.
    let made = glm5(&[]);
    let host = made.0.join("host.toml");
    fs::write(&host, "[store]\nreaders = 2\nsoonest = true\n").unwrap();
    let args = [
        &GLM5[..],
        &["--settings", at(&host), "--set", "store.readers=3"],
        &["--set", "store.typo=1", "--set", "tables.threads=1"],
        &["--set", "link.routed_frames=9", "--set", "link.typo=1"],
    ];
    let told = reported(&made, &args.concat());
    let settings = &told["settings"];
    assert_eq!(settings["store"]["readers"], 3);
    assert_eq!(settings["store"]["soonest"], true);
    assert_eq!(settings["store"]["layout"], "equal");
    assert_eq!(settings["guesses"]["ahead"], json!([8, 6, 4, 2]));
    assert_eq!(settings["load"]["stay"], false);
    assert_eq!(told["rank"]["stays"], false);
    assert_eq!(settings["migrate"]["encoding"], "paletted");
    let link = json!({
        "large_frames": 33, "small_frames": [5, 9], "routed_frames": 9, "measure": false,
        "mapped": [false, false], "router_cpu": null,
    });
    assert_eq!(settings["link"], link);
    assert_eq!(told["unread"], json!(["link.typo", "store.typo", "tables"]));
    // One whose type may have tables reads them as the builder's, its preset's said, and leaves nothing unread.
    let routed = qwen4_folder_of("moe", |_| false);
    let told = reported(&routed, &["--set", "store.gib=1"]);
    assert_eq!(told["settings"]["tables"]["on_disk"], true);
    assert_eq!(told["rank"]["stays"], true);
    assert_eq!(told["unread"], json!([]));
    // One without reads no store.
    let dense = qwen4_folder_of("dense", |_| false);
    let told = reported(&dense, &["--set", "store.gib=1"]);
    assert_eq!(told["settings"]["model"], json!({"guessing": "auto"}));
    assert_eq!(told["settings"]["engine"]["choose_on_device"], true);
    assert_eq!(told["settings"]["store"], Value::Null);
    assert_eq!(told["unread"], json!(["store"]));
}

#[test]
fn a_store_that_records_marks_where_decoding_starts_and_each_id_returned() {
    let made = glm5(&[]);
    let out = Made::new("out");
    let (input, got, recorded) = (
        out.0.join("in.tok"),
        out.0.join("got.tok"),
        out.0.join("store.jsonl"),
    );
    tok::write(&input, &[1, 7, 3, 2]).unwrap();
    let record = format!("store.record={}", at(&recorded));
    let args = [
        &["--input-tokens", at(&input), "--max-tokens", "5"][..],
        &["--output-tokens", at(&got), "--set", &record],
        &GLM5,
    ];
    glm5_run(&made, &args.concat(), "").outcome.unwrap();

    let text = fs::read_to_string(&recorded).unwrap();
    let labels: Vec<String> = (text.lines().skip(1))
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .filter(|line| line["e"] == "mark")
        .map(|line| line["label"].as_str().unwrap().to_owned())
        .collect();
    let ids = tok::read(&got).unwrap().len();
    assert_eq!(labels[0], "decoding");
    assert_eq!(labels[1..], vec!["token"; ids]);
}

#[test]
fn a_conversation_runs_its_later_turns() {
    let made = glm5(&TEXT_FILES);
    let out = Made::new("out");
    let conversation = out.0.join("conversation.json");
    let file = json!({
        "messages": [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Hello there!"}],
        "max_tokens": 3, "temperature": 0,
        "then": [[{"role": "user", "content": "And again."}]],
    });
    fs::write(&conversation, file.to_string()).unwrap();
    let (ids, written) = (out.0.join("ids.tok"), out.0.join("report.json"));
    let ran = glm5_run(
        &made,
        &[
            "--conversation",
            at(&conversation),
            "--output-tokens",
            at(&ids),
            "--report",
            at(&written),
        ],
        "",
    );
    ran.outcome.unwrap();
    let turns = report(&written)["turns"].as_array().unwrap().clone();
    assert_eq!(turns.len(), 2);
    // The second turn's prompt holds the first, its reply and the new message.
    assert!(turns[1]["prompt_tokens"].as_u64() > turns[0]["prompt_tokens"].as_u64());
    assert_eq!(tok::read(&ids).unwrap().len(), 6);
}

#[test]
fn raw_text_and_ids_give_the_same_reply() {
    let made = glm5(&TEXT_FILES);
    let out = Made::new("out");
    // The rendered conversation, as raw text: its control tokens' spellings are those tokens.
    let expected: Value =
        serde_json::from_slice(&fs::read(text_fixture("text.json")).unwrap()).unwrap();
    let rendered = expected["cases"]["plain"]["text"].as_str().unwrap();
    let prompt = out.0.join("prompt.txt");
    fs::write(&prompt, rendered).unwrap();
    let raw_ids = out.0.join("raw.tok");
    let raw = glm5_run(
        &made,
        &[
            "--prompt",
            at(&prompt),
            "--raw",
            "--greedy",
            "--max-tokens",
            "5",
            "--output-tokens",
            at(&raw_ids),
        ],
        "",
    );
    raw.outcome.unwrap();
    let reply = tok::read(&raw_ids).unwrap();
    assert_eq!(raw.stdout, tokens().decode_kept(&reply).unwrap());

    // The same ids in, as lines and as a JSON array: the same ids out, decoded with `--text`, or not at all without.
    let ids = tokens().encode(rendered, Specials::Allowed).unwrap();
    let (lines, array) = (out.0.join("lines.tok"), out.0.join("array.tok"));
    tok::write(&lines, &ids).unwrap();
    fs::write(&array, serde_json::to_string(&ids).unwrap()).unwrap();
    for input in [&lines, &array] {
        let got = out.0.join("got.tok");
        let base = [
            "--input-tokens",
            at(input),
            "--greedy",
            "--max-tokens",
            "5",
            "--output-tokens",
            at(&got),
        ];
        let decoded = glm5_run(&made, &[&base[..], &["--text", at(&made.0)]].concat(), "");
        decoded.outcome.unwrap();
        assert_eq!(tok::read(&got).unwrap(), reply);
        assert_eq!(decoded.stdout, raw.stdout);
        let plain = glm5_run(&made, &base, "");
        plain.outcome.unwrap();
        assert_eq!(tok::read(&got).unwrap(), reply);
        assert_eq!(plain.stdout, "");
    }
}

#[test]
fn ids_need_no_text_files_and_keep_the_end_id() {
    let made = glm5(&[]);
    let out = Made::new("out");
    let (input, got, written) = (
        out.0.join("in.tok"),
        out.0.join("got.tok"),
        out.0.join("report.json"),
    );
    tok::write(&input, &[261, 263, 100, 101]).unwrap();
    let args = [
        "--input-tokens",
        at(&input),
        "--greedy",
        "--max-tokens",
        "4",
        "--output-tokens",
        at(&got),
        "--report",
        at(&written),
    ];
    glm5_run(&made, &args, "").outcome.unwrap();
    let first = tok::read(&got).unwrap()[0];
    // The model's first pick made its end: the reply is that id alone, kept among the output ids.
    fs::write(
        made.0.join("generation_config.json"),
        json!({"eos_token_id": [first]}).to_string(),
    )
    .unwrap();
    glm5_run(&made, &args, "").outcome.unwrap();
    assert_eq!(tok::read(&got).unwrap(), [first]);
    assert_eq!(
        report(&written)["turns"][0]["finish"],
        json!({"end": first})
    );
}

/// Help and usage failures must not go through the runtime failure path.
#[test]
fn command_output_and_exit_codes() {
    let invoke = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_rheon"))
            .args(args)
            .output()
            .unwrap()
    };
    let help = invoke(&["run", "--help"]);
    assert!(help.status.success());
    assert_eq!(help.stderr, b"");
    assert!(String::from_utf8(help.stdout).unwrap().contains("--prompt"));

    let bad = invoke(&["run", "--model", ".", "--raw", "--input-tokens", "a"]);
    assert_eq!(bad.status.code(), Some(2));
    assert_eq!(bad.stdout, b"");
    let message = String::from_utf8(bad.stderr).unwrap();
    assert!(message.contains("--raw") && message.contains("--input-tokens"));

    let empty = Made::new("no-checkpoint");
    let failed = invoke(&["run", "--model", at(&empty.0)]);
    assert_eq!(failed.status.code(), Some(1));
    assert_eq!(failed.stdout, b"");
    assert!(failed.stderr.starts_with(b"rheon: "));
}

#[test]
fn a_family_is_found_by_its_tags_or_its_name() {
    let detected = |made: &Made, family: Option<&str>| {
        let mut args = vec!["run", "--model", at(&made.0)];
        if let Some(family) = family {
            args.extend(["--family", family]);
        }
        family_of(&parse(&args).unwrap()).map_err(|error| error.to_string())
    };
    // Nested tags, outer and inner.
    let glm5 = glm5(&[]);
    assert_eq!(detected(&glm5, None), Ok(Glm5::OFFERED));
    let routed = qwen4_folder_of("moe", |_| false);
    assert_eq!(detected(&routed, None), Ok(Qwen4Moe::OFFERED));
    // An outer tag alone.
    let dense = qwen4_folder_of("dense", |_| false);
    retag(&dense, Some("qwen4"), None);
    assert_eq!(detected(&dense, None), Ok(Qwen4::OFFERED));
    // A name of two models: the config picks one.
    assert_eq!(detected(&dense, Some("qwen4")), Ok(Qwen4::OFFERED));
    assert_eq!(detected(&routed, Some("qwen4")), Ok(Qwen4Moe::OFFERED));
    // No tags: refused, naming `--family`; named, the family's parser reads it.
    retag(&glm5, None, None);
    let untagged = detected(&glm5, None).unwrap_err();
    assert!(untagged.contains("--family"), "{untagged}");
    assert_eq!(detected(&glm5, Some("glm5")), Ok(Glm5::OFFERED));
    // A foreign tag on a valid Qwen4: refused; named, Qwen4's parser refuses it, its error kept.
    retag(&routed, Some("mistral"), Some("mistral_text"));
    let foreign = detected(&routed, None).unwrap_err();
    assert!(foreign.contains("\"mistral\""), "{foreign}");
    let parsed = detected(&routed, Some("qwen4")).unwrap_err();
    assert!(parsed.contains("a model of type mistral"), "{parsed}");
    // A known tag over settings its parser refuses: its error kept.
    retag(&routed, Some("qwen4_moe"), Some("qwen4_moe_text"));
    edit(&routed, |document| {
        document["text_config"]["hidden_size"] = json!("wide");
    });
    let invalid = detected(&routed, None).unwrap_err();
    assert!(invalid.contains("qwen4's config"), "{invalid}");
    // A family that isn't built in.
    let unknown = detected(&dense, Some("mistral")).unwrap_err();
    assert!(unknown.contains("isn't built in"), "{unknown}");
}

#[test]
fn roles_a_family_or_backend_doesnt_take_are_refused() {
    let dense = qwen4_folder_of("dense", |_| false);
    let lead = program(&["run", "--model", at(&dense.0), "--role", "lead"], "");
    assert!(lead.outcome.unwrap_err().to_string().contains("is dense"));
    let glm5 = glm5(&TEXT_FILES);
    let helper = glm5_run(&glm5, &["--role", "helper"], "");
    assert!(
        helper
            .outcome
            .unwrap_err()
            .to_string()
            .contains("lead and helper link hosts")
    );
    let serve = program(&["serve", "--model", at(&glm5.0), "--role", "helper"], "");
    assert!(
        serve
            .outcome
            .unwrap_err()
            .to_string()
            .contains("rheon run --role helper")
    );
}

#[test]
fn serve_answers_a_chat_completion() {
    chat_completion(&[], main_on::<cpu::Backend, Here>);
}

/// Check that the engine thread reports the actual adapter after opening it.
#[cfg(all(target_os = "linux", feature = "backend-vulkan"))]
#[test]
#[ignore = "needs a Vulkan device"]
fn vulkan_serves_chat() {
    let events = chat_completion(
        &["--backend", "vulkan", "--vulkan-device", "0"],
        main_on::<vulkan::Backend, Here>,
    );
    let events: Vec<Value> = events
        .lines()
        .filter_map(|line| serde_json::from_str(line).ok())
        .collect();
    assert!(events.iter().any(|event| event["listening"].is_string()));
    let mut devices = events.iter().filter_map(|event| event.get("device"));
    let gpu = devices.next().unwrap();
    assert_eq!(gpu["index"], 0);
    let uuid = gpu["uuid"].as_str().unwrap();
    assert_eq!(
        uuid.parse::<rheon::builder::GpuUuid>().unwrap().to_string(),
        uuid
    );
    assert_eq!(gpu["sampled_tokens"], "host");
    assert!(devices.next().is_none());
}

/// Send a real request while the selected backend starts on its engine thread.
fn chat_completion(
    selection: &'static [&'static str],
    run: impl FnOnce(&args::Command, &mut Io<'_>) -> Result<(), Failure> + Send + 'static,
) -> String {
    let made = glm5(&TEXT_FILES);
    let (stop, stopped) = oneshot::channel();
    let (listening, address) = mpsc::channel();
    let dir = made.0.clone();
    let server = thread::spawn(move || {
        let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
        let mut io = Io {
            stdin: &mut &b""[..],
            stdout: &mut stdout,
            stderr: &mut stderr,
            stop: Some(stopped),
            listening: Some(listening),
        };
        let mut args = vec![
            "serve",
            "--model",
            at(&dir),
            "--id",
            "made",
            "--address",
            "127.0.0.1:0",
        ];
        args.extend(GLM5);
        args.extend_from_slice(selection);
        let command = parse(&args).unwrap();
        run(&command, &mut io).unwrap();
        String::from_utf8(stderr).unwrap()
    });
    let address = address.recv().unwrap();
    let body = json!({"model": "made", "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 2, "temperature": 0}).to_string();
    let mut stream = TcpStream::connect(address).unwrap();
    write!(
        stream,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: made\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut answer = String::new();
    stream.read_to_string(&mut answer).unwrap();
    assert!(answer.starts_with("HTTP/1.1 200"), "{answer}");
    let (_, json) = answer.split_once("\r\n\r\n").unwrap();
    let answer: Value = serde_json::from_str(json).unwrap();
    assert_eq!(answer["choices"][0]["finish_reason"], "length");
    stop.send(()).unwrap();
    server.join().unwrap()
}

/// `made`'s experts, stacked as an MLX folder of experts stores them, in a folder of their own.
fn stacked_experts(made: &Made) -> Made {
    let file = Safetensors::read(&made.0.join("model.safetensors")).unwrap();
    let mut stacks: BTreeMap<(String, String), BTreeMap<usize, String>> = BTreeMap::new();
    for name in file.names() {
        let Some((feed, rest)) = name.split_once(".experts.") else {
            continue;
        };
        let mut parts = rest.split('.');
        let (Some(expert), Some(matrix)) = (parts.next(), parts.next()) else {
            continue;
        };
        stacks
            .entry((feed.to_owned(), matrix.to_owned()))
            .or_default()
            .insert(expert.parse().unwrap(), name.to_owned());
    }
    let mut stacked = Vec::new();
    for ((feed, matrix), experts) in &stacks {
        let first = file.get(&experts[&0]).unwrap();
        let mut shape = vec![experts.len()];
        shape.extend(&first.desc().shape);
        let bytes: Vec<u8> = (experts.values())
            .flat_map(|name| file.get(name).unwrap().bytes().to_vec())
            .collect();
        stacked.push((
            format!("{feed}.switch_mlp.{matrix}.weight"),
            TensorDesc::new(first.desc().dtype, shape),
            bytes,
        ));
    }
    let views = (stacked.iter())
        .map(|(name, desc, bytes)| (name.as_str(), TensorView::new(desc.clone(), bytes).unwrap()));
    let folder = Made::new("experts");
    fs::write(
        folder.0.join("model.safetensors"),
        write(views, &BTreeMap::new()).unwrap(),
    )
    .unwrap();
    folder
}

#[test]
fn migrate_then_verify_each_family_with_routed_experts() {
    // Each migration goes to a folder of its own, made by it.
    let to = Made::new("to");
    let (glm5_copy, qwen4_copy) = (to.0.join("glm5"), to.0.join("qwen4"));
    let glm5 = glm5(&[]);
    let migrate = |command: &str, model: &Made, rest: &[&str]| {
        let mut args = vec![command, "--model", at(&model.0), "--to", at(&glm5_copy)];
        args.extend(rest);
        program(&args, "")
    };
    // Its preset asks for palettes, which its unquantized experts have no scales for.
    let refused = migrate("migrate", &glm5, &GLM5).outcome.unwrap_err();
    assert!(refused.to_string().contains("paletted"), "{refused}");
    let plain = [&GLM5[..], &["--set", "migrate.encoding=plain"]].concat();
    let migrated = migrate("migrate", &glm5, &plain);
    migrated.outcome.unwrap();
    let wrote: Value = serde_json::from_str(&migrated.stdout).unwrap();
    let verified = migrate("verify", &glm5, &plain);
    verified.outcome.unwrap();
    let read: Value = serde_json::from_str(&verified.stdout).unwrap();
    assert_eq!(read["verified"], wrote["migrated"]);
    assert!(wrote["migrated"].as_u64() > Some(0));

    let qwen4 = qwen4_folder_of("moe", |_| false);
    let experts = stacked_experts(&qwen4);
    let both = [
        "--experts",
        at(&experts.0),
        "--to",
        at(&qwen4_copy),
        "--set",
        "store.gib=1",
    ];
    let migrated = program(
        &[&["migrate", "--model", at(&qwen4.0)][..], &both].concat(),
        "",
    );
    migrated.outcome.unwrap();
    let wrote: Value = serde_json::from_str(&migrated.stdout).unwrap();
    let verified = program(
        &[&["verify", "--model", at(&qwen4.0)][..], &both].concat(),
        "",
    );
    verified.outcome.unwrap();
    let read: Value = serde_json::from_str(&verified.stdout).unwrap();
    assert_eq!(read["verified"], wrote["migrated"]);
    assert!(wrote["migrated"].as_u64() > Some(0));

    let dense = qwen4_folder_of("dense", |_| false);
    let refused = program(
        &[
            "migrate",
            "--model",
            at(&dense.0),
            "--to",
            at(&to.0.join("dense")),
        ],
        "",
    );
    assert!(
        refused
            .outcome
            .unwrap_err()
            .to_string()
            .contains("no routed experts")
    );
}

/// A migration takes the experts of a layer that guesses whether or not the model is to guess, and so tells the format by them too.
#[test]
fn a_migration_tells_the_format_by_every_expert_it_takes() {
    let qwen4 = qwen4_folder_of("moe", |_| false);
    let read = Safetensors::read(&qwen4.0.join("model.safetensors")).unwrap();
    let file = read.to_file().unwrap();
    let four = AffineParams::new(4, 32).unwrap();
    let own = |name: &str| name.starts_with("mtp.layers.0.mlp.experts.");
    let picks = |name: &str| own(name) && forms::in_groups(&file, name);
    let [quantized, _] = forms::copies(&file, four, DType::BF16, picks);
    assert!(
        quantized
            .tensors
            .keys()
            .any(|name| own(name) && name.ends_with(".scales"))
    );
    let config = fs::read_to_string(qwen4.0.join("config.json")).unwrap();
    let mixed = forms::folder("mixed", &config, &quantized);
    let to = Made::new("to");
    let copy = to.0.join("copy");
    for command in ["migrate", "verify"] {
        let args = [command, "--model", at(&mixed.0), "--to", at(&copy)];
        let sets = ["--set", "model.guessing=false", "--set", "store.gib=1"];
        program(&[&args[..], &sets].concat(), "").outcome.unwrap();
    }
}

/// A store's slots lie as the settings say, and either way it says the same, with room for few experts.
#[test]
fn slots_lie_as_the_settings_say() {
    let made = glm5(&[]);
    let out = Made::new("layouts");
    let (input, got, written) = (
        out.0.join("in.tok"),
        out.0.join("got.tok"),
        out.0.join("report.json"),
    );
    tok::write(&input, &[1, 7, 3, 2, 8, 4]).unwrap();
    let run = |sets: &[&str]| {
        let args = [
            &["--input-tokens", at(&input), "--max-tokens", "12"][..],
            &["--output-tokens", at(&got), "--report", at(&written)],
            &["--set", "engine.chunk=1"],
            sets,
        ];
        let ran = glm5_run(&made, &args.concat(), "");
        ran.outcome
            .map(|()| (tok::read(&got).unwrap(), report(&written)))
    };
    let few = ["--set", "store.slots=4"];
    let (want, all) = run(&[]).unwrap();
    assert_eq!(want.len(), 12);
    let (equal, told) = run(&few).unwrap();
    let (packed, arena) = run(&[&few[..], &["--set", "store.layout=arena"]].concat()).unwrap();
    assert_eq!((&equal, &packed), (&want, &want));

    // Four slots, and one room of as many pages, which experts leave and come back to.
    let rank = |told: &Value, of: &str| told["rank"][of].clone();
    assert_eq!(rank(&told, "room")[0], 4);
    assert_eq!(rank(&arena, "room"), json!([1, 4 * COPY_BLOCK]));
    let read = |told: &Value| rank(told, "read_bytes")[0].as_u64().unwrap();
    assert!(read(&told) > read(&all) && read(&arena) > read(&all));

    // As many slots of a size that is given, whatever `store.slots` says.
    let few_sizes = ["--set", "store.layout=sized"];
    let host = out.0.join("host.toml");
    let sizes = "[store]\nsizes = [{ kib = 1, slots = 3 }, { kib = 2, slots = 1 }]\n";
    fs::write(&host, sizes).unwrap();
    let (ids, told) = run(&[&few_sizes[..], &["--settings", at(&host)]].concat()).unwrap();
    assert_eq!(ids, want);
    assert_eq!(rank(&told, "room"), json!([1, 5 << 10]));

    let error = run(&few_sizes).unwrap_err().to_string();
    assert!(error.contains("sizes"), "{error}");
    let error = run(&["--set", "store.layout=tight"])
        .unwrap_err()
        .to_string();
    assert!(error.contains("store"), "{error}");
}

/// The format a folder is in is told by its tensors, and held to when `--stored-as` names it; a folder of experts that holds none tells
/// nothing, and what says it is named.
#[test]
fn a_folders_form_is_told_by_its_tensors_or_named() {
    let qwen4 = qwen4_folder_of("moe", |_| false);
    let ids = Made::new("ids");
    let prompt = ids.0.join("in.tok");
    fs::write(&prompt, "1 7 3 2 8 4").unwrap();
    let out = ids.0.join("out.tok");
    let run = |more: &[&str]| {
        let args = [
            &[
                "run",
                "--model",
                at(&qwen4.0),
                "--input-tokens",
                at(&prompt),
            ][..],
            &["--output-tokens", at(&out), "--max-tokens", "4", "--greedy"],
            &["--set", "store.gib=1", "--set", "store.slots=40"],
            more,
        ]
        .concat();
        let ran = program(&args, "");
        (ran.outcome).map(|()| fs::read_to_string(&out).unwrap())
    };
    let told = run(&[]).unwrap();
    for form in ["dense", "affine"] {
        assert_eq!(run(&["--stored-as", form]).unwrap(), told, "{form}");
    }
    let refused = |more: &[&str], parts: &[&str]| {
        let error = run(more).unwrap_err().to_string();
        for part in parts {
            assert!(error.contains(part), "{error}");
        }
    };
    refused(
        &["--stored-as", "block-float"],
        &["block-float", "isn't built in for qwen4", "dense, affine"],
    );
    let none = Made::new("none");
    let empty = write([], &BTreeMap::new()).unwrap();
    fs::write(none.0.join("model.safetensors"), empty).unwrap();
    let parts = ["holds no routed expert", "--stored-as", "dense, affine"];
    refused(&["--experts", at(&none.0)], &parts);
}

/// Reject a Vulkan index on every other backend before opening a model.
#[test]
fn vulkan_device_requires_vulkan() {
    let args = ["run", "--model", "missing-model", "--vulkan-device", "1"];
    assert_matches!(
        program(&args, "").outcome,
        Err(Failure::Command(CommandError::VulkanDevice))
    );

    for backend in [&[][..], &["--backend", "cuda"]] {
        let refused = Command::new(env!("CARGO_BIN_EXE_rheon"))
            .args(args)
            .args(backend)
            .output()
            .unwrap();

        assert_eq!(refused.status.code(), Some(1));
        let message = String::from_utf8(refused.stderr).unwrap();
        assert!(
            message.contains("--vulkan-device requires --backend vulkan"),
            "{message}"
        );
    }
}

/// An explicit Vulkan helper must never silently use the platform backend.
#[cfg(not(all(target_os = "linux", feature = "backend-vulkan")))]
#[test]
fn vulkan_requires_an_enabled_linux_build() {
    let refused = Command::new(env!("CARGO_BIN_EXE_rheon"))
        .args([
            "run",
            "--model",
            ".",
            "--backend",
            "vulkan",
            "--role",
            "helper",
            "--vulkan-device",
            "1",
        ])
        .output()
        .unwrap();

    assert!(!refused.status.success());
    assert!(
        String::from_utf8(refused.stderr)
            .unwrap()
            .contains("requires a Linux build")
    );
}

/// The Linux binary checks settings and the routed link before opening a device.
#[cfg(all(target_os = "linux", feature = "backend-vulkan"))]
#[test]
fn vulkan_checks_the_device_settings_before_connecting() {
    let made = affine_glm5();
    let refused = |extra: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_rheon"))
            .env_remove("JACCL_RS_ROUTED")
            .args([
                "run",
                "--role",
                "helper",
                "--backend",
                "vulkan",
                "--model",
                at(&made.0),
            ])
            .args(GLM5)
            .args(extra)
            .output()
            .unwrap();
        let error = String::from_utf8(output.stderr).unwrap();
        assert_eq!(output.status.code(), Some(1), "{error}");
        error
    };

    let error = refused(&["--set", "vulkan.min_picks_per_tile=0"]);
    assert!(
        error.contains("vulkan.min_picks_per_tile") && error.contains("expected 1..=8"),
        "{error}"
    );

    // With valid settings the detected affine format must reach the link check.
    let error = refused(&[]);
    assert!(
        error.contains(&CommandError::ExpertLink.to_string()),
        "{error}"
    );
}

/// The expert-only entry point requires a helper command even when called directly.
#[test]
fn expert_role() {
    let command = parse(&["run", "--model", ".", "--backend", "vulkan"]).unwrap();
    let mut io = Io {
        stdin: &mut &b""[..],
        stdout: &mut io::sink(),
        stderr: &mut io::sink(),
        stop: None,
        listening: None,
    };
    assert_matches!(
        serve_experts_on::<cpu::Backend, Here>(&command, &mut io),
        Err(Failure::Command(CommandError::ExpertRole))
    );
}

/// Lead and mismatched device choices fail before model detection.
#[test]
fn vulkan_roles() {
    for verb in ["run", "serve"] {
        for (args, reason) in [
            (
                &["--backend", "vulkan", "--role", "lead"][..],
                CommandError::VulkanRole,
            ),
            (
                &["--backend", "cuda", "--vulkan-device", "0"][..],
                CommandError::VulkanDevice,
            ),
        ] {
            let output = Command::new(env!("CARGO_BIN_EXE_rheon"))
                .args([verb, "--model", "missing-model"])
                .args(args)
                .output()
                .unwrap();
            assert_eq!(output.status.code(), Some(1));
            let error = String::from_utf8(output.stderr).unwrap();
            assert!(error.contains(&reason.to_string()), "{error}");
        }
    }
}

/// Reject a dense model, the wrong format and a missing routed set before connecting.
#[test]
fn an_expert_backend_needs_routed_affine_experts() {
    let dense = qwen4_folder_of("dense", |_| false);
    let routed = qwen4_folder_of("moe", |_| false);
    let refused = |folder: &Made, extra: &[&str]| {
        let args = [
            "run",
            "--backend",
            "vulkan",
            "--role",
            "helper",
            "--model",
            at(&folder.0),
            "--set",
            "store.gib=1",
        ];
        let args = [&args[..], extra].concat();
        program(&args, "").outcome.unwrap_err()
    };

    assert_matches!(
        refused(&dense, &[]),
        Failure::Command(CommandError::Dense(_, args::Role::Helper))
    );
    assert_matches!(
        refused(&routed, &[]),
        Failure::Command(CommandError::ExpertFormat)
    );

    let affine = affine_glm5();
    assert_matches!(
        refused(&affine, &["--stored-as", "dense"]),
        Failure::Command(CommandError::ExpertFormat)
    );
    assert_matches!(
        refused(&affine, &[]),
        Failure::Command(CommandError::ExpertLink)
    );
}

/// Explicit CUDA cannot fall back to another backend on builds without it.
#[cfg(not(all(target_os = "linux", feature = "backend-cuda")))]
#[test]
fn cuda_requires_an_enabled_linux_build() {
    for verb in ["run", "serve"] {
        let refused = Command::new(env!("CARGO_BIN_EXE_rheon"))
            .args([verb, "--model", ".", "--backend", "cuda"])
            .output()
            .unwrap();
        assert!(!refused.status.success());
        assert!(
            String::from_utf8(refused.stderr)
                .unwrap()
                .contains("requires a Linux build")
        );
    }
}

/// Compare the CLI's greedy IDs with the CPU on the same dense checkpoint.
#[cfg(all(target_os = "linux", feature = "backend-vulkan"))]
#[test]
#[ignore = "needs a Vulkan device"]
fn vulkan_runs_a_dense_family_alone() {
    let dense = qwen4_folder_of("dense", |_| false);
    let out = Made::new("outputs");
    let input = out.0.join("prompt.tok");
    tok::write(&input, &[1, 7, 3, 2]).unwrap();
    let run = |name, selection: &[&str]| {
        let tokens = out.0.join(name);
        let record = tokens.with_extension("json");
        let output = Command::new(env!("CARGO_BIN_EXE_rheon"))
            .args([
                "run",
                "--model",
                at(&dense.0),
                "--input-tokens",
                at(&input),
                "--greedy",
                "--max-tokens",
                "4",
                "--output-tokens",
                at(&tokens),
                "--report",
                at(&record),
            ])
            .args(selection)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        (tok::read(&tokens).unwrap(), report(&record))
    };

    let (expected, cpu) = run("cpu.tok", &[]);
    let (actual, gpu) = run("gpu.tok", &["--backend", "vulkan"]);
    assert_eq!(actual, expected);
    assert_eq!(expected.len(), 4);
    assert!(cpu.get("device").is_none());
    assert_eq!(gpu["device"]["index"], 0);
    assert!(gpu["device"]["name"].is_string());
    assert_eq!(gpu["device"]["sampled_tokens"], "host");

    // The UUID in the report chooses the same GPU.
    let uuid = gpu["device"]["uuid"].as_str().unwrap();
    let selection = ["--backend", "vulkan", "--vulkan-device", uuid];
    let (actual, chosen) = run("uuid.tok", &selection);
    assert_eq!(actual, expected);
    assert_eq!(chosen["device"]["uuid"], uuid);
}

/// The program itself, off macOS: a dense family's ids alone, on the CPU.
#[cfg(not(target_os = "macos"))]
#[test]
fn the_program_runs_a_dense_family_alone() {
    let dense = qwen4_folder_of("dense", |_| false);
    let out = Made::new("out");
    let (input, got) = (out.0.join("in.tok"), out.0.join("got.tok"));
    tok::write(&input, &[1, 7, 3, 2]).unwrap();
    let status = Command::new(env!("CARGO_BIN_EXE_rheon"))
        .args([
            "run",
            "--model",
            at(&dense.0),
            "--input-tokens",
            at(&input),
            "--greedy",
            "--max-tokens",
            "4",
        ])
        .args(["--output-tokens", at(&got)])
        .status()
        .unwrap();
    assert!(status.success());
    assert_eq!(tok::read(&got).unwrap().len(), 4);
    let refused = Command::new(env!("CARGO_BIN_EXE_rheon"))
        .args(["migrate", "--model", at(&dense.0), "--to", at(&out.0)])
        .output()
        .unwrap();
    assert!(!refused.status.success());
}

#[test]
fn outputs_go_where_they_are_asked_and_never_over_the_model() {
    let made = glm5(&TEXT_FILES);
    let out = Made::new("out");
    let prompt = out.0.join("prompt.txt");
    fs::write(&prompt, "Hello there!").unwrap();
    let (content, ids, warm_ids) = (
        out.0.join("content.txt"),
        out.0.join("ids.tok"),
        out.0.join("warm.tok"),
    );
    let raw = [
        "--prompt",
        at(&prompt),
        "--raw",
        "--greedy",
        "--max-tokens",
        "4",
    ];
    let to_file = glm5_run(
        &made,
        &[
            &raw[..],
            &["--output", at(&content), "--output-tokens", at(&ids)],
        ]
        .concat(),
        "",
    );
    to_file.outcome.unwrap();
    assert_eq!(to_file.stdout, "");
    let reply = tok::read(&ids).unwrap();
    assert_eq!(
        fs::read_to_string(&content).unwrap(),
        tokens().decode_kept(&reply).unwrap()
    );
    // Reading the prompt's first id before the run changes no id.
    let warm = glm5_run(
        &made,
        &[&raw[..], &["--warm", "--output-tokens", at(&warm_ids)]].concat(),
        "",
    );
    warm.outcome.unwrap();
    assert_eq!(tok::read(&warm_ids).unwrap(), reply);

    // An output that is a file of the model's, by any path, or two outputs that are one file: refused before anything is written.
    let shard = made.0.join("model.safetensors");
    let before = fs::read(&shard).unwrap();
    let alias = out.0.join("alias");
    std::os::unix::fs::symlink(&shard, &alias).unwrap();
    for path in [&shard, &alias] {
        let over = glm5_run(&made, &[&raw[..], &["--output", at(path)]].concat(), "");
        let error = over.outcome.unwrap_err().to_string();
        assert!(
            error.contains("is a file the model is read from"),
            "{error}"
        );
    }
    assert_eq!(fs::read(&shard).unwrap(), before);
    let same = out.0.join("same.json");
    let twice = glm5_run(
        &made,
        &[
            &raw[..],
            &["--report", at(&same), "--output-tokens", at(&same)],
        ]
        .concat(),
        "",
    );
    assert!(
        twice
            .outcome
            .unwrap_err()
            .to_string()
            .contains("are one file")
    );
}

#[test]
fn input_fails_before_the_engine_is_built() {
    let made = glm5(&TEXT_FILES);
    let missing = made.0.join("missing.tok");
    for option in ["--input-tokens", "--conversation"] {
        let error = glm5_run(&made, &[option, at(&missing)], "")
            .outcome
            .unwrap_err();
        assert_matches!(&error, Failure::File { path, .. } if path == &missing);
        assert_eq!(cause::<io::Error>(&error).kind(), io::ErrorKind::NotFound);
    }

    fs::write(&missing, "{").unwrap();
    let error = glm5_run(&made, &["--conversation", at(&missing)], "")
        .outcome
        .unwrap_err();
    let source = cause::<serde_json::Error>(&error);
    assert!(source.is_eof());
    assert_eq!(error.to_string().matches(&source.to_string()).count(), 1);
}

#[test]
fn a_prompt_longer_than_the_context_is_refused_on_every_path() {
    let made = glm5(&TEXT_FILES);
    edit(&made, |document| {
        document["text_config"]["max_position_embeddings"] = json!(3);
    });
    let out = Made::new("out");
    let (prompt, input) = (out.0.join("prompt.txt"), out.0.join("in.tok"));
    fs::write(&prompt, "Hello there!").unwrap();
    tok::write(&input, &[261, 263, 100, 101]).unwrap();
    for args in [
        &["--prompt", at(&prompt)][..],
        &["--prompt", at(&prompt), "--raw"],
        &["--input-tokens", at(&input)],
    ] {
        let ran = glm5_run(&made, args, "");
        let error = ran.outcome.unwrap_err().to_string();
        assert!(
            error.contains("which a context of 3 can't hold"),
            "{args:?}: {error}"
        );
    }
}

#[test]
fn choosing_options_override_the_conversation() {
    let made = glm5(&TEXT_FILES);
    let out = Made::new("out");
    let (conversation, written) = (out.0.join("conversation.json"), out.0.join("report.json"));
    let file = json!({"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 2, "temperature": 0.7, "top_k": 9, "seed": 1});
    fs::write(&conversation, file.to_string()).unwrap();
    let base = [
        "--conversation",
        at(&conversation),
        "--report",
        at(&written),
    ];
    glm5_run(&made, &base, "").outcome.unwrap();
    let chose = report(&written)["turns"][0]["chooser"]["mode"].clone();
    assert_eq!(
        (chose["top_k"].clone(), chose["seed"].clone()),
        (json!(9), json!(1))
    );
    glm5_run(
        &made,
        &[&base[..], &["--seed", "7", "--top-k", "3"]].concat(),
        "",
    )
    .outcome
    .unwrap();
    let chose = report(&written)["turns"][0]["chooser"]["mode"].clone();
    assert_eq!(
        (chose["top_k"].clone(), chose["seed"].clone()),
        (json!(3), json!(7))
    );
    glm5_run(&made, &[&base[..], &["--greedy"]].concat(), "")
        .outcome
        .unwrap();
    assert_eq!(report(&written)["turns"][0]["chooser"]["mode"], "greedy");
}

#[test]
fn thinking_takes_the_formats_levels() {
    let made = glm5(&TEXT_FILES);
    let base = ["--greedy", "--max-tokens", "1"];
    glm5_run(&made, &[&base[..], &["--thinking", "low"]].concat(), "Hi")
        .outcome
        .unwrap();
    // A level GLM-5's template can't express is refused, where the template would think at `max`.
    let refused = |level| {
        glm5_run(&made, &[&base[..], &["--thinking", level]].concat(), "Hi")
            .outcome
            .unwrap_err()
    };
    assert_matches!(cause::<Unsupported>(&refused("off")), Unsupported::Thinking);
    assert_matches!(cause::<Unsupported>(&refused("medium")), Unsupported::Level(level) if level == "medium");
}

#[test]
fn options_of_another_command_and_folders_a_family_doesnt_read_are_refused() {
    let made = glm5(&TEXT_FILES);
    let serve = program(&["serve", "--model", at(&made.0), "--raw"], "");
    assert!(serve.outcome.unwrap_err().to_string().contains("--raw"));
    let verify = program(
        &[
            "verify",
            "--model",
            at(&made.0),
            "--to",
            "x",
            "--role",
            "helper",
        ],
        "",
    );
    assert!(verify.outcome.unwrap_err().to_string().contains("--role"));
    let to = Made::new("to");
    let mut args = vec![
        "migrate",
        "--model",
        at(&made.0),
        "--experts",
        at(&made.0),
        "--to",
    ];
    let copy = to.0.join("copy");
    args.push(at(&copy));
    args.extend(GLM5);
    let migrate = program(&args, "");
    assert!(
        migrate
            .outcome
            .unwrap_err()
            .to_string()
            .contains("reads no folder of experts")
    );
}

#[test]
fn a_flat_config_is_found_by_its_text_models_tag() {
    let flat = qwen4_folder_of("dense", |_| false);
    edit(&flat, |document| {
        let text = document["text_config"].take();
        *document = text;
        document["model_type"] = json!("qwen4_text");
    });
    let command = parse(&["run", "--model", at(&flat.0)]).unwrap();
    assert_eq!(family_of(&command).unwrap(), Qwen4::OFFERED);
    // A null `text_config` is none.
    let path = flat.0.join("config.json");
    let mut document: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    document["text_config"] = Value::Null;
    fs::write(&path, document.to_string()).unwrap();
    assert_eq!(family_of(&command).unwrap(), Qwen4::OFFERED);
}

#[test]
fn outputs_never_write_over_text_files_sources_or_each_other_through_links() {
    let made = glm5(&TEXT_FILES);
    let out = Made::new("out");
    let prompt = out.0.join("prompt.txt");
    fs::write(&prompt, "Hello there!").unwrap();
    let raw = [
        "--prompt",
        at(&prompt),
        "--raw",
        "--greedy",
        "--max-tokens",
        "2",
    ];
    let refused = |args: &[&str]| {
        let ran = glm5_run(&made, &[&raw[..], args].concat(), "");
        ran.outcome.unwrap_err().to_string()
    };
    // A link to a file not made yet is that file.
    let (target, dangling) = (out.0.join("target.tok"), out.0.join("dangling.tok"));
    std::os::unix::fs::symlink(&target, &dangling).unwrap();
    let linked = refused(&["--report", at(&target), "--output-tokens", at(&dangling)]);
    assert!(linked.contains("are one file"), "{linked}");
    // The text files are read too.
    let text = glm5(&TEXT_FILES);
    let tokenizer = text.0.join("tokenizer.json");
    let over = refused(&["--text", at(&text.0), "--output", at(&tokenizer)]);
    assert!(over.contains("is a file the model is read from"), "{over}");
    assert_eq!(
        fs::read(&tokenizer).unwrap(),
        fs::read(text_fixture("tokenizer.json")).unwrap()
    );
    // So are the store's sources, and the store's recording is written over neither them nor an output.
    let source = Made::new("source");
    let shard = source.0.join("experts.safetensors");
    fs::write(&shard, b"records").unwrap();
    let sources = format!("store.sources=[{:?}, {:?}]", at(&made.0), at(&source.0));
    let over = refused(&["--set", &sources, "--output", at(&shard)]);
    assert!(over.contains("is a file the model is read from"), "{over}");
    let record = format!("store.record={:?}", at(&shard));
    let over = refused(&["--set", &sources, "--set", &record]);
    assert!(over.contains("store.record"), "{over}");
    assert_eq!(fs::read(&shard).unwrap(), b"records");
    let report = out.0.join("report.json");
    fs::write(&report, "{}").unwrap();
    let record = format!("store.record={:?}", at(&report));
    let over = refused(&["--report", at(&report), "--set", &record]);
    assert!(
        over.contains("--report and store.record are one file"),
        "{over}"
    );
    // A sink that isn't a regular file is written, not emptied.
    glm5_run(&made, &[&raw[..], &["--output", "/dev/null"]].concat(), "")
        .outcome
        .unwrap();
}

#[test]
fn serve_refused_for_its_files_leaves_nothing_behind() {
    let made = glm5(&TEXT_FILES);
    let out = Made::new("out");
    let (traces, record) = (out.0.join("traces.jsonl"), out.0.join("record.bin"));
    let serve = |record: &Path,
                 stop: Option<oneshot::Receiver<()>>,
                 listening: Option<mpsc::Sender<std::net::SocketAddr>>| {
        let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
        let mut io = Io {
            stdin: &mut &b""[..],
            stdout: &mut stdout,
            stderr: &mut stderr,
            stop,
            listening,
        };
        let record = format!("store.record={:?}", at(record));
        let mut args = vec![
            "serve",
            "--model",
            at(&made.0),
            "--id",
            "made",
            "--address",
            "127.0.0.1:0",
        ];
        args.extend(GLM5);
        args.extend(["--traces", at(&traces), "--set", &record]);
        let command = parse(&args).unwrap();
        main_on::<cpu::Backend, Here>(&command, &mut io)
    };
    // The recording and the traces in one file not made yet: refused, and the file isn't left there.
    let refused = serve(&traces, None, None).unwrap_err().to_string();
    assert!(refused.contains("traces.jsonl"), "{refused}");
    assert!(!traces.exists());
    // The same through a link not yet leading anywhere: the link stays, the file it would lead to doesn't.
    let link = out.0.join("record.link");
    std::os::unix::fs::symlink(&traces, &link).unwrap();
    let refused = serve(&link, None, None).unwrap_err().to_string();
    assert!(refused.contains("traces.jsonl"), "{refused}");
    assert!(!traces.exists());
    assert!(fs::symlink_metadata(&link).is_ok());
    // With the recording elsewhere, it serves.
    let (stop, stopped) = oneshot::channel();
    let (listening, address) = mpsc::channel();
    thread::scope(|scope| {
        let server = scope.spawn(|| serve(&record, Some(stopped), Some(listening)));
        address.recv().unwrap();
        stop.send(()).unwrap();
        server.join().unwrap().unwrap();
    });
    assert!(traces.exists());
}

thread_local! {
    /// The routed set of the rank on this thread, if it is of one.
    static HERE: RefCell<Option<(Routed, OnFabric)>> = const { RefCell::new(None) };
    /// The fabric of the host on this thread, and where others join it if it leads, if a file describes it.
    static HOST: RefCell<Option<(OnFabric, Arc<TcpListener>)>> = const { RefCell::new(None) };
}

/// What each rank's or host's thread was given, on the in-process fabric. One for all tests, as each has the whole program built for it.
struct Here;

impl Linking for Here {
    type Opens = OnFabric;

    fn routed() -> Result<Option<(Routed, OnFabric)>, Failure> {
        Ok(HERE.with(|here| here.borrow().clone()))
    }

    fn opens() -> OnFabric {
        let on = HOST.with(|host| host.borrow().as_ref().map(|(fabric, _)| fabric.clone()));
        on.unwrap_or_else(|| OnFabric(Arc::default()))
    }

    /// Bound for as long as a test goes on, so that whoever comes early waits.
    fn listen(address: &str) -> Listen {
        let on = HOST.with(|host| {
            host.borrow()
                .as_ref()
                .map(|(_, at)| at.try_clone().unwrap())
        });
        on.map_or_else(|| Listen::tcp(address), Listen::on)
    }
}

/// The changes that place the last routed layer of `made` on helper 1, by the use of its experts alone that `uses`, written here,
/// tells of, and the others on helper 2, by weight; and each layer with the helper that runs it.
fn last_layer_on_helper_1(made: &Made, uses: &Path) -> (Vec<String>, BTreeSet<(u64, u64)>) {
    let config: Value =
        serde_json::from_slice(&fs::read(made.0.join("config.json")).unwrap()).unwrap();
    let config = &config["text_config"];
    let layers = config["num_hidden_layers"].as_u64().unwrap();
    let experts = config["n_routed_experts"].as_u64().unwrap();
    let kinds = config["mlp_layer_types"].as_array().unwrap();
    let mut routed: Vec<u64> = (0..layers)
        .zip(kinds)
        .filter_map(|(layer, kind)| (kind == "sparse").then_some(layer))
        .collect();
    let last = routed.pop().unwrap();

    let counts: Vec<_> = (0..experts).map(|expert| (last, expert, 1)).collect();
    fs::write(uses, serde_json::to_vec(&counts).unwrap()).unwrap();
    let changes = [
        "placement.helper_share=1.0".to_owned(),
        "placement.weights=[0.0, 0.0, 1.0]".to_owned(),
        format!("placement.uses={:?}", at(uses)),
        format!("placement.rooms=[0, {experts}]"),
    ];
    let changes = changes
        .into_iter()
        .flat_map(|change| ["--set".to_owned(), change]);

    let mut placed = BTreeSet::from([(last, 1)]);
    placed.extend(routed.into_iter().map(|layer| (layer, 2)));
    (changes.collect(), placed)
}

/// Each layer with each helper that answered for it, in the lead's report.
fn asked(lead: &Value) -> BTreeSet<(u64, u64)> {
    let answers = &lead["rank"]["answers_step_layer_peer_rows_request_reply_landed_ns_at"];
    (answers.as_array().unwrap().iter())
        .map(|answer| (answer[1].as_u64().unwrap(), answer[2].as_u64().unwrap()))
        .collect()
}

/// Each helper of `reports` ran experts: none was left for the lead. The slots of the last one alone are packed, into one room, if
/// `packed_last`.
fn helpers_served(reports: &[PathBuf; 2], packed_last: bool) {
    for path in reports {
        let recorded = report(path);
        assert!(recorded["rank"].get("device").is_none());
        let served = recorded["rank"]["served"].as_u64().unwrap();
        assert!(served > 0, "{}: {served}", path.display());

        let packed = packed_last && *path == reports[1];
        assert_eq!(recorded["rank"]["room"][0] == 1, packed);
    }
}

/// Ranks of the program over a routed set give the ids of a lone rank: a lead, a helper beside it, and one reached through a rank that
/// only forwards, which reads no model.
#[test]
fn ranks_over_a_routed_set_give_the_lone_ranks_ids() {
    routed_ids(false);
}

/// Exercise the serving-only dispatch on the more distant rank with detected four-bit experts, in slots packed by its device's settings.
#[test]
fn a_serving_only_rank_gives_the_lone_ranks_ids() {
    routed_ids(true);
}

/// The CPU stand-in must reject a GPU index before creating or truncating the report.
fn check_rejected_index(args: &[&str], path: &Path) {
    let indexed = [args, &["--vulkan-device", "1"]].concat();
    for existing in [false, true] {
        if existing {
            fs::write(path, b"previous").unwrap();
        }
        assert_matches!(
            program(&indexed, "").outcome,
            Err(Failure::Command(CommandError::VulkanDevice))
        );
        if existing {
            assert_eq!(fs::read(path).unwrap(), b"previous");
        } else {
            assert!(!path.try_exists().unwrap());
        }
    }
}

/// The first CPU was kept for the router of the rank that reported `rank`, if there are two: its own threads run on the rest, and the
/// router there, as each read them back, the router's in each of `routers`.
#[cfg(target_os = "linux")]
fn router_kept_its_cpu<const N: usize>(rank: &Value, routers: [&Value; N]) {
    let cpus = rheon_transport_jaccl::affinity::allowed().unwrap();
    let [first, rest @ ..] = &cpus[..] else {
        panic!("no CPU");
    };
    if rest.is_empty() {
        return;
    }
    assert_eq!(
        rank["affinity"],
        json!({"router_cpu": first, "rank_cpus": rest})
    );
    for router in routers {
        assert_eq!(router["router_cpus"], json!([first]), "{router}");
    }
}

/// Compare both helpers' work and generated IDs with one rank, optionally using the affine helper entry point.
fn routed_ids(affine_helper: bool) {
    let (made, prompt) = if affine_helper {
        (affine_glm5(), steps::tokens(8))
    } else {
        (glm5(&TEXT_FILES), vec![261, 263, 100, 101])
    };
    let out = Made::new("routed");
    let input = out.0.join("in.tok");
    tok::write(&input, &prompt).unwrap();
    let ids = |name: &str| out.0.join(name);
    let run = |got: &Path| -> Vec<String> {
        let mut args = Vec::from(["run", "--model", at(&made.0)].map(str::to_owned));
        args.extend(GLM5.map(str::to_owned));
        if affine_helper {
            // The four-bit fixture has more experts than the text model.
            args.extend(["--set", "store.slots=24"].map(str::to_owned));
        }
        args.extend(["--input-tokens", at(&input), "--greedy"].map(str::to_owned));
        args.extend(["--max-tokens", "6", "--output-tokens", at(got)].map(str::to_owned));
        args
    };
    let alone = ids("alone.tok");
    let args = run(&alone);
    program(&args.iter().map(String::as_str).collect::<Vec<_>>(), "")
        .outcome
        .unwrap();

    // The lead (rank 0) asks rank 1 beside it, its helper 1, and rank 3 through rank 2, which only forwards, its helper 2. Every
    // expert runs on a helper.
    let (placed, want) = last_layer_on_helper_1(&made, &ids("uses.json"));
    let routed = ids("routed.tok");
    let mut lead = run(&routed);
    lead.extend(["--role", "lead"].map(str::to_owned));
    lead.extend(placed);
    let mut helper = run(&ids("unused.tok"));
    helper.extend(["--role", "helper"].map(str::to_owned));
    let relayed = ["relay".to_owned()];
    let fabric = Arc::new(Fabric::default());
    let on = OnFabric(Arc::clone(&fabric));
    let reports = [1, 3].map(|rank| ids(&format!("helper-{rank}.json")));
    let lead_report = ids("lead.json");
    lead.extend(["--report".to_owned(), at(&lead_report).to_owned()]);
    let report_files = reports.clone();
    let ranks = in_process_ranks(&fabric, 4, &[(0, 1), (0, 2), (2, 3)], move |config| {
        let rank = config.rank();
        let (peers, mut args): (Vec<usize>, Vec<String>) = match rank {
            0 => (vec![1, 3], lead.clone()),
            2 => (vec![], relayed.to_vec()),
            _ => (vec![0], helper.clone()),
        };
        if affine_helper && rank == 3 {
            args.extend(["--backend", "vulkan"].map(str::to_owned));
            args.extend(["--set", "store.layout=arena"].map(str::to_owned));
        }
        if let Some(report) = report_files.get(rank / 2).filter(|_| rank % 2 == 1) {
            args.extend(["--report".to_owned(), at(report).to_owned()]);
        }
        // On Linux, the lead and the relay each keep a CPU of their own for their router, when they have two.
        #[cfg(target_os = "linux")]
        if rank.is_multiple_of(2) && rheon_transport_jaccl::affinity::allowed()?.len() > 1 {
            let cpu = rheon_transport_jaccl::affinity::allowed()?[0];
            args.extend(["--set".to_owned(), format!("link.router_cpu={cpu}")]);
        }
        HERE.with(|here| *here.borrow_mut() = Some((Routed::new(config, 1, peers), on.clone())));
        let args: Vec<&str> = args.iter().map(String::as_str).collect();

        if affine_helper && rank == 3 {
            check_rejected_index(&args, &report_files[1]);
        }
        let ran = program(&args, "");
        Ok::<_, rheon::Error>((ran.outcome.map_err(|error| error.to_string()), ran.stdout))
    });
    for (rank, ran) in ranks.unwrap().into_iter().enumerate() {
        let (outcome, stdout) = ran.unwrap();
        outcome.unwrap_or_else(|error| panic!("rank {rank}: {error}"));
        if rank == 2 {
            let said: Value = serde_json::from_str(&stdout).unwrap();
            assert_eq!(said["relayed"], true);
            #[cfg(target_os = "linux")]
            router_kept_its_cpu(&said, [&said]);
        }
    }
    helpers_served(&reports, affine_helper);
    // Each ran the layers placed on it, and those alone.
    let lead = report(&lead_report);
    assert_eq!(asked(&lead), want);
    #[cfg(target_os = "linux")]
    {
        let ranks = &lead["link"]["exchanges"]["ranks"];
        router_kept_its_cpu(&lead, [&ranks["1"], &ranks["2"]]);
    }
    let said = tok::read(&routed).unwrap();
    assert_ne!(said.len(), 0);
    assert_eq!(said, tok::read(&alone).unwrap());
}
