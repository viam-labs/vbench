#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$PATH:$HOME/.local/bin"
if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi

exec uv run --locked main.py "$@"
