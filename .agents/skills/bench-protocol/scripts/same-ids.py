"""Whether two runs gave the same ids: two run folders' `.tok` files, by name, or two `.tok` files.

    python3 -I same-ids.py A B [--set SET]

A `.tok` file is ids in decimal, separated by white space, or a JSON array of them, each below 2^32, as `rheon` reads it. With
`--set`, a folder of `NN-name.txt` prompts, each prompt's `NN-name.tok` must be in both folders, so that two runs stopped at the same
prompt don't pass. Prints one line a file: `same`, or where the ids first part and each side's id there; then a summary. Exits 1
if any differ or is missing, 2 if nothing was compared, a file isn't ids, or the arguments aren't two files or two folders.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

LIMIT = 2**32


def ids(path: Path) -> list[int]:
    text = path.read_text()
    if text.lstrip().startswith("["):
        values = json.loads(text)
        if not all(type(v) is int and 0 <= v < LIMIT for v in values):
            raise ValueError(f"{path}: not a list of ids")
        return values
    words = text.split()
    if not all(re.fullmatch(r"\+?[0-9]+", w) and int(w) < LIMIT for w in words):
        raise ValueError(f"{path}: not ids in decimal")
    return [int(w) for w in words]


def compare(a: Path, b: Path) -> str | None:
    """None if `a` and `b` hold the same ids; else where they part."""
    x, y = ids(a), ids(b)
    if x == y:
        return None
    at = next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))
    left = x[at] if at < len(x) else "end"
    right = y[at] if at < len(y) else "end"
    return f"parts at {at} of {len(x)} and {len(y)}: {left} against {right}"


def main() -> int:
    """Compare files or folders and return 0 for a match, 1 for differences or 2 for invalid input."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("a", type=Path, metavar="A", help="first token file or run folder")
    parser.add_argument("b", type=Path, metavar="B", help="second token file or run folder")
    parser.add_argument("--set", type=Path, dest="prompts", metavar="SET", help="require every prompt in this folder")
    args = parser.parse_args()
    a, b, prompts = args.a, args.b, args.prompts

    if a.is_file() and b.is_file() and prompts is None:
        pairs = [(a.name, a, b)]
    elif a.is_dir() and b.is_dir():
        names = {p.name for p in a.glob("*.tok")} | {p.name for p in b.glob("*.tok")}
        if prompts is not None:
            if not prompts.is_dir():
                print(f"no set {prompts}", file=sys.stderr)
                return 2
            roster = {f"{p.stem}.tok" for p in prompts.glob("*.txt")}
            if not roster:
                print(f"no prompts in {prompts}", file=sys.stderr)
                return 2
            names |= roster
        pairs = [(name, a / name, b / name) for name in sorted(names)]
    else:
        parser.error("expected two existing .tok files or two run folders (--set requires folders)")
    if not pairs:
        print("nothing to compare", file=sys.stderr)
        return 2
    bad = 0
    for name, x, y in pairs:
        if not (x.is_file() and y.is_file()):
            print(f"{name}: missing from {a if not x.is_file() else b}")
            bad += 1
            continue
        try:
            parted = compare(x, y)
        except ValueError as error:
            print(error, file=sys.stderr)
            return 2
        print(f"{name}: {parted or 'same'}")
        bad += parted is not None
    print(f"{len(pairs) - bad} of {len(pairs)} the same")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
