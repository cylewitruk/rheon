#!/usr/bin/env bash
# Runs each prompt of a prompt set through `rheon run`, keeping each reply's ids and report in a new run folder.
#
#   run-set.sh SET OUT [--ids FAMILY] -- RHEON_RUN_ARGS...
#
# SET is a folder of `bench/prompts` (or any folder of `NN-name.txt`); OUT, a folder that doesn't exist yet, made by this run alone.
# Each prompt runs as text (`--prompt`), or, with `--ids FAMILY`, as its kept ids (`--input-tokens NN-name.FAMILY.tok`), the replay
# input of earlier measurements. Writes `OUT/NN-name.tok` (every id chosen) and `OUT/NN-name.json` (the report), and the reply's
# content, calls and reasoning in `OUT/content/NN-name.txt`, `OUT/calls/NN-name.jsonl` and `OUT/reasoning/NN-name.txt`; a prompt
# whose run fails stops it, leaving no `NN-name.tok`. The input and those outputs are this script's: RHEON_RUN_ARGS may not name them. `RHEON` names the
# program (default `rheon`).
set -euo pipefail

usage() { echo "usage: run-set.sh SET OUT [--ids FAMILY] -- RHEON_RUN_ARGS..." >&2; exit 2; }
[[ $# -ge 3 ]] || usage
set_dir=$1 out=$2
shift 2
family=""
while [[ $# -gt 0 && $1 != "--" ]]; do
    case $1 in
        --ids) [[ $# -ge 2 && -n $2 ]] || usage; family=$2; shift 2 ;;
        *) usage ;;
    esac
done
[[ ${1:-} == "--" ]] || usage
shift
for arg in "$@"; do
    case $arg in
        --prompt | --conversation | --input-tokens | --output | --output-tokens | --report | --calls | --reasoning)
            echo "$arg is run-set.sh's to give" >&2; exit 2 ;;
    esac
done

[[ -d $set_dir ]] || { echo "no set $set_dir" >&2; exit 2; }
shopt -s nullglob
prompts=("$set_dir"/*.txt)
[[ ${#prompts[@]} -gt 0 ]] || { echo "no prompts in $set_dir" >&2; exit 2; }
if [[ -n $family ]]; then
    for prompt in "${prompts[@]}"; do
        kept="${prompt%.txt}.$family.tok"
        [[ -f $kept ]] || { echo "no $kept" >&2; exit 2; }
    done
fi
# Made here, or not at all: a run folder is never another run's, nor changed afterwards.
mkdir -p "$(dirname "$out")"
mkdir "$out" || { echo "$out exists" >&2; exit 2; }
mkdir "$out/content" "$out/calls" "$out/reasoning"

for prompt in "${prompts[@]}"; do
    name=$(basename "$prompt" .txt)
    if [[ -n $family ]]; then
        input=(--input-tokens "${prompt%.txt}.$family.tok")
    else
        input=(--prompt "$prompt")
    fi
    echo "$name" >&2
    # The ids under another name until the run succeeds, so that a run that fails leaves no `NN-name.tok` to compare.
    "${RHEON:-rheon}" run "${input[@]}" --output-tokens "$out/.$name.tok.part" --report "$out/$name.json" \
        --output "$out/content/$name.txt" --calls "$out/calls/$name.jsonl" --reasoning "$out/reasoning/$name.txt" "$@"
    mv "$out/.$name.tok.part" "$out/$name.tok"
done
