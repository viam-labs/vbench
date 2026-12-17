#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 || -z $1 ]]; then
    echo "Usage: $0 RUNTIME [pi05_droid|pi05_droid_jointpos]" >&2
    exit 2
fi
checkpoint_name=${2:-pi05_droid_jointpos}
base=$(cd -- "$(dirname -- "$0")" && pwd)
mkdir -p -- "$1"
runtime=$(cd -- "$1" && pwd)
export GIT_LFS_SKIP_SMUDGE=1 GIT_TERMINAL_PROMPT=0
export UV_CACHE_DIR="$runtime/cache/uv" UV_PYTHON_INSTALL_DIR="$runtime/cache/python"
export UV_PROJECT_ENVIRONMENT="$runtime/openpi/.venv"

case "$checkpoint_name" in
    pi05_droid)
        manifest="$base/checkpoint.manifest"
        expected_lines=20
        ;;
    pi05_droid_jointpos)
        manifest="$base/checkpoint-jointpos.manifest"
        expected_lines=24
        ;;
    *)
        echo "Unsupported checkpoint: $checkpoint_name" >&2
        exit 2
        ;;
esac
awk -v prefix="checkpoints/$checkpoint_name/" -v expected="$expected_lines" '
    NF != 2 || index($1, prefix) != 1 || $1 !~ /^[a-zA-Z0-9_.\/-]+$/ ||
    $1 ~ /(^|\/)(\.{1,2})($|\/)/ || $1 ~ /\/\/|\/$/ ||
    $2 !~ /^[1-9][0-9]*$/ || seen[$1]++ { bad = 1 }
    END { exit(bad || NR != expected) }
' "$manifest" || { echo "Invalid checkpoint manifest: $manifest" >&2; exit 1; }

checkout() {
    local dir="$runtime/$1" url=$2 revision=$3
    if [[ ! -e $dir ]]; then git init -q "$dir"; fi
    if [[ ! -e $dir/.git ]]; then echo "Not a checkout: $dir" >&2; return 1; fi
    if ! git -C "$dir" cat-file -e "$revision^{commit}" 2>/dev/null; then
        git -C "$dir" fetch -q --depth=1 "$url" "$revision"
    fi
    git -C "$dir" checkout -q --detach "$revision"
    if [[ -n $(git -C "$dir" status --porcelain --untracked-files=no) ]]; then
        echo "Tracked changes in $dir; use a clean runtime" >&2
        return 1
    fi
}
checkout openpi https://github.com/Physical-Intelligence/openpi.git 215abfb217dbac7d5f1273282331b9b1866c0479
git -C "$runtime/openpi" submodule update --init --depth=1
checkout lerobot https://github.com/huggingface/lerobot.git 0cf864870cf29f4738d3ade893e6fd13fbd7cdb5
(cd "$runtime/openpi"; uv sync --locked --no-install-package lerobot --no-install-package evdev --no-install-package pynput)

mkdir -p -- "$runtime/direct"
(
    cd "$runtime/direct"
    xargs -P 6 -n 2 bash -euc '
        object=$1 size=$2
        if [[ -f $object && $(stat -c%s -- "$object") == "$size" ]]; then exit 0; fi
        mkdir -p -- "$(dirname -- "$object")"
        tmp=$(mktemp -- "$object.part.XXXXXX")
        trap '\''rm -f -- "$tmp"'\'' EXIT
        curl -q -fsS --retry 2 --connect-timeout 20 --max-time 1800 \
            -o "$tmp" "https://storage.googleapis.com/openpi-assets/$object"
        if [[ $(stat -c%s -- "$tmp") != "$size" ]]; then
            echo "Checkpoint size mismatch: $object (expected $size bytes)" >&2
            exit 1
        fi
        mv -fT -- "$tmp" "$object"
    ' download < "$manifest"
)
printf 'Python: %s\nLeRobot PYTHONPATH: %s\nCheckpoint: %s\n' \
    "$runtime/openpi/.venv/bin/python" "$runtime/lerobot" "$runtime/direct/checkpoints/$checkpoint_name"
