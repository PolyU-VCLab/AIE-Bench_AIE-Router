#!/bin/bash
# Start the tool-server controller (worker registry / dispatcher).
# Usage: bash tool_server/scripts/start_controller.sh [port]
set -euo pipefail
PORT="${1:-20001}"
cd "$(dirname "$0")/../tool_workers/online_workers"
python controller.py --host 0.0.0.0 --port "$PORT"
