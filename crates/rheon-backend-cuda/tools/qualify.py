"""Collect evidence for one CUDA device, keeping correctness and timing runs separate."""

import argparse
import csv
import json
import os
import shlex
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TOOLS = Path("crates/rheon-backend-cuda/tools")
# Resolve the two "suite" binaries separately so the target name is unambiguous.
FIXTURES = {
    ("rheon-backend-cuda", None): (
        "candidates::device_candidates",
        "warp::tests::device_kernel_bytes",
        "warp::tests::fused_routes_with_projections",
    ),
    ("rheon-backend-cuda", "picked"): ("mixed_sources_in_blocks_read_ranges_as_listed",),
    ("rheon-backend-cuda", "ssm"): ("zero_gate_distinguishes_sigmoid_from_silu",),
    ("rheon-arch-qwen4", "suite"): (
        "devices::cuda::the_models_are_near_the_cpus",
        "devices::cuda::the_packed_model_is_the_same_however_its_steps_are_cut",
    ),
    ("rheon-arch-deepseek4", "suite"): (
        "devices::cuda::each_layers_attention_from_the_same_inputs_is_near_the_cpus",
    ),
}
QUERY = [
    "nvidia-smi",
    (
        "--query-gpu=index,uuid,name,compute_cap,driver_version,"
        "memory.total,memory.free,clocks.sm,clocks.mem"
    ),
    "--format=csv,noheader,nounits",
]


def select(inventory, device):
    """Resolve an SMI index or UUID before CUDA renumbers visible devices."""
    rows = csv.reader(inventory.splitlines(), skipinitialspace=True)
    matches = [row[1] for row in rows if len(row) >= 2 and (device is None or device in row[:2])]
    if len(matches) != 1:
        raise ValueError("select one GPU with --device INDEX or --device GPU-UUID")
    return matches[0]


def check_device(run, uuid, out, env, log):
    """Sample device-wide memory during untimed fixtures only."""
    command = [
        "nvidia-smi",
        "-i",
        uuid,
        "--loop-ms=250",
        "--format=csv",
        "--query-gpu=timestamp,memory.total,memory.used,memory.free",
    ]
    print("+", shlex.join(command), file=log, flush=True)
    trace = out / "memory.csv"
    with (
        trace.open("x") as samples,
        (out / "monitor.log").open("x") as diagnostics,
        subprocess.Popen(command, cwd=ROOT, env=env, stdout=samples, stderr=diagnostics) as monitor,
    ):
        try:
            run("bash", str(TOOLS / "device-tests.sh"))
            if monitor.poll() is not None:
                raise RuntimeError("memory sampling stopped early")
        finally:
            monitor.terminate()
    with trace.open() as samples:
        if not any("," in line for line in samples if line[:1].isdigit()):
            raise RuntimeError("no device memory samples")


def test_binary(run, package, target, names):
    """Resolve a libtest executable and check all requested fixtures before invoking it."""
    selector = ("--test", target) if target else ("--lib",)
    build = run(
        "cargo",
        "test",
        "--locked",
        "-p",
        package,
        *selector,
        "--all-features",
        "--no-run",
        "--message-format=json",
    )
    binaries = [
        msg["executable"]
        for msg in map(json.loads, build.splitlines())
        if msg["reason"] == "compiler-artifact"
        and msg["profile"]["test"]
        and msg["target"]["name"] == (target or package.replace("-", "_"))
        and msg["executable"]
    ]
    if len(binaries) != 1:
        raise RuntimeError(f"expected one test executable for {package} {selector}")
    binary = binaries[0]
    tests = run(binary, "--list", "--ignored", "--format", "terse").splitlines()
    for name in names:
        if f"{name}: test" not in tests:
            raise RuntimeError(f"missing ignored CUDA fixture {name}")

    return binary


def sanitize(run):
    """Run only positive fixtures, in a fresh process for each check."""
    run("compute-sanitizer", "--version")
    cases = []
    for (package, target), names in FIXTURES.items():
        binary = test_binary(run, package, target, names)
        cases.extend((binary, name) for name in names)

    for tool in ("memcheck", "racecheck", "synccheck", "initcheck"):
        for binary, name in cases:
            result = run(
                "compute-sanitizer",
                "--tool",
                tool,
                "--error-exitcode",
                "86",
                binary,
                "--exact",
                "--ignored",
                name,
                "--test-threads=1",
            )
            if "test result: ok. 1 passed;" not in result:
                raise RuntimeError(f"expected one passing fixture for {tool} {name}")


def measure(run, mode, out):
    """Keep the target directories consistent with the paired benchmark manifest."""
    if mode == "ops":
        run(
            "cargo",
            "nextest",
            "run",
            "--locked",
            "--release",
            "-p",
            "rheon-backend-cuda",
            "--features",
            "quant-mlx",
            "--lib",
            "--run-ignored",
            "only",
            "-E",
            "test(=candidates::time_candidates)",
            "--success-output",
            "immediate",
        )
        return

    run(
        "cargo",
        "build",
        "--release",
        "--locked",
        "--manifest-path",
        "bench/Cargo.toml",
        "--target-dir",
        "bench/target",
        "--bin",
        "engine",
        "--bin",
        "experts",
    )
    run("cargo", "build", "--release", "--locked", "-p", "rheon-bench", "--target-dir", "target")
    blocks = ["--set", "run.blocks=2"] if mode == "pilot" else []
    run(
        "target/release/rheon-bench",
        "run",
        "bench/cuda-experts.toml",
        *blocks,
        "--to",
        str(out / "pairs"),
    )


def main(argv=None):
    """Run one phase and retain commands, output and failures in a fresh directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "sanitize", "ops", "pilot", "bench"))
    parser.add_argument("--device", help="nvidia-smi index or full GPU UUID")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    out = args.out.resolve()
    out.mkdir(parents=True)
    env = os.environ.copy()

    with (out / "run.log").open("x") as log:

        def run(*command):
            """Isolate stderr from machine-readable output and keep both on failure."""
            print("+", shlex.join(command), file=log, flush=True)
            print("+", shlex.join(command), flush=True)
            result = subprocess.run(
                command, check=False, cwd=ROOT, env=env, text=True, stdout=subprocess.PIPE, stderr=log
            )
            print(result.stdout, file=log, flush=True)
            result.check_returncode()
            return result.stdout

        run("git", "describe", "--always", "--abbrev=40", "--dirty")
        run("rustc", "-Vv")
        run("cargo", "--version")
        inventory = run(*QUERY)
        print(inventory, end="")
        device = args.device
        if device is None and "CUDA_VISIBLE_DEVICES" in env:
            device = env["CUDA_VISIBLE_DEVICES"]
            if not device.startswith("GPU-"):
                parser.error("use --device to select an SMI device when CUDA_VISIBLE_DEVICES is set")
        uuid = select(inventory, device)
        env["CUDA_VISIBLE_DEVICES"] = uuid
        print(f"CUDA_VISIBLE_DEVICES={uuid}", file=log, flush=True)
        run("nvidia-smi", "-i", uuid)

        if args.mode == "check":
            check_device(run, uuid, out, env, log)
        elif args.mode == "sanitize":
            sanitize(run)
        else:
            measure(run, args.mode, out)
        run(*QUERY, "-i", uuid)
        print("completed", args.mode, file=log)


if __name__ == "__main__":
    main()
