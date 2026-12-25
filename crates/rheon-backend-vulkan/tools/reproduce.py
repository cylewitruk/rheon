"""Rebuild from two distinct paths and verify the complete shader manifest."""

import hashlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

KERNELS = Path(__file__).resolve().parents[1] / "kernels"


def build(root):
    """Use the production compiler and validate its outputs in an empty directory."""
    shutil.copytree(KERNELS, root / "kernels")
    out = root / "out"
    out.mkdir()
    subprocess.run([sys.executable, root / "kernels/compile.py", out], check=True)
    return {p.name: p.read_bytes() for p in sorted(out.glob("*.spv"))}


def main():
    """Print one digest per module and fail on missing, extra or changed bytes."""
    if sys.argv[1:] not in ([], ["--update"]):
        raise SystemExit("usage: reproduce.py [--update]")
    for tool in ("glslangValidator", "spirv-as", "spirv-val", "spirv-dis"):
        subprocess.run([tool, "--version"], check=True)
    with tempfile.TemporaryDirectory() as tmp:
        first = build(Path(tmp) / "first")
        second = build(Path(tmp) / "second")
    if not first or first != second:
        raise SystemExit("shader builds differ or are empty")
    manifest = "".join(f"{hashlib.sha256(data).hexdigest()}  {name}\n"
                       for name, data in first.items())
    print(manifest, end="")
    path = KERNELS / "modules.sha256"
    if sys.argv[1:] == ["--update"]:
        path.write_text(manifest)
    elif manifest != path.read_text():
        raise SystemExit("shader manifest differs; review the sources and toolchain")


if __name__ == "__main__":
    main()
