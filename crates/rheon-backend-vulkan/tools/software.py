"""Make a disposable CPU Vulkan diagnostic. Never install or benchmark these binaries."""

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parents[2]


def instrument(shader, dest):
    """Revalidate the relaxed module and check that reversing the edits restores every byte."""
    raw = subprocess.check_output(["spirv-dis", "--raw-id", shader], text=True)
    count = raw.count("OpFmaKHR")
    glsl = re.search(r'(%\d+) = OpExtInstImport "GLSL\.std\.450"', raw)
    if raw.count("DenormPreserve") != 2 or (count and not glsl):
        raise ValueError(f"unexpected capabilities in {shader.name}")
    instructions = ("DenormPreserve", "FMAKHR", '"SPV_KHR_fma"')
    altered = raw
    if count:
        altered = re.sub(r"OpFmaKHR (%\d+) ", rf"OpExtInst \1 {glsl[1]} Fma ", raw)
    altered = "".join(
        line for line in altered.splitlines(keepends=True)
        if not any(key in line for key in instructions)
    )
    assemble = ["spirv-as", "--preserve-numeric-ids", "--target-env", "vulkan1.3", "-o"]
    dst = dest / shader.name
    subprocess.run([*assemble, dst, "-"], input=altered, text=True, check=True)
    subprocess.run(["spirv-val", "--target-env", "vulkan1.3", dst], check=True)
    actual = subprocess.check_output(["spirv-dis", "--raw-id", dst], text=True)
    restored = actual
    if count:
        restored = re.sub(rf"OpExtInst (%\d+) {glsl[1]} Fma ", r"OpFmaKHR \1 ", actual)
    lines = restored.splitlines(keepends=True)
    for i, line in enumerate(raw.splitlines(keepends=True)):
        if any(key in line for key in instructions):
            lines.insert(i, line)
    strict = subprocess.check_output([*assemble, "-", "-"], input="".join(lines).encode())
    if strict != shader.read_bytes():
        raise ValueError(f"{shader.name} failed the round trip")
    print(shader.name, "roundtrip exact", count, "FMA substitutions")


def prepare(root):
    """Isolate the diagnostic loader and reassemble production shaders outside the checkout."""
    for name in ("Cargo.toml", "Cargo.lock", "rust-toolchain.toml", "clippy.toml"):
        shutil.copyfile(REPO / name, root / name)
    for name in ("crates", "examples"):
        shutil.copytree(REPO / name, root / name, ignore=shutil.ignore_patterns("target", ".git"))

    backend = root / "crates/rheon-backend-vulkan"
    env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(root))
    subprocess.run(["git", "apply", TOOLS / "cpu-device.patch"], cwd=backend, env=env, check=True)
    if "DIAGNOSTIC SOFTWARE ONLY" not in (backend / "src/device.rs").read_text():
        raise ValueError("diagnostic driver patch was not applied")
    strict = root / "strict"
    strict.mkdir()
    compiler = backend / "kernels/compile.py"
    subprocess.run([sys.executable, compiler, strict], check=True)
    modules = compiler.parent / "diagnostic"
    modules.mkdir()
    for shader in sorted(strict.glob("*.spv")):
        instrument(shader, modules)
    compiler.write_text('''"""Only in the disposable software checkout."""
from pathlib import Path
import shutil
import sys

for shader in Path(__file__).with_name("diagnostic").glob("*.spv"):
    shutil.copyfile(shader, Path(sys.argv[1]) / shader.name)
''')


def main():
    """Build a fresh copy or leave one for cross-compiling the test binaries."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", type=Path, help="create a new diagnostic source directory only")
    args = parser.parse_args()
    print("Software only. FMA may split and denormals may flush.", flush=True)
    if args.prepare:
        args.prepare.mkdir()
        prepare(args.prepare.resolve())
        return
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        prepare(root)
        # An inherited target directory could contaminate device builds.
        env = dict(os.environ, CARGO_TARGET_DIR=str(root / "target"))
        subprocess.run(["bash", TOOLS / "check.sh", "software"], cwd=root, env=env, check=True)


if __name__ == "__main__":
    main()
