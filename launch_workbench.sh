#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PATH="$ROOT/.tools/bin:$ROOT/.venv/bin:$PATH"

HOST="${ELODIN_WORKBENCH_HOST:-127.0.0.1}"
PORT="${ELODIN_WORKBENCH_PORT:-8420}"

echo "Launching Elodin Workbench on http://${HOST}:${PORT}"
echo "Workspace root: ${ROOT}/workbench_projects"
exec "$ROOT/.venv/bin/elodin-workbench" serve --host "$HOST" --port "$PORT" "$@"
