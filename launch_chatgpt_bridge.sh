#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PATH="$ROOT/.tools/bin:$ROOT/.venv/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"

exec "$ROOT/.venv/bin/elodin-workbench" chatgpt-bridge "$@"
