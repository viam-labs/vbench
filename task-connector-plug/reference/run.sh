#!/usr/bin/env bash
set -euo pipefail
# allow invocation from arbitrary working directory:
cd "$(dirname "$0")"

export PATH="$PATH:$HOME/.local/bin"
if ! command -v uv >& /dev/null; then
	# todo: better way to manage min version of uv here
	curl -LsSf https://astral.sh/uv/install.sh | sh
fi

# In the repository the scorer and oracle share geometry; archives bundle it here.
export PYTHONPATH="$PWD/../task${PYTHONPATH:+:$PYTHONPATH}"
exec uv run main.py "$@"
