#!/usr/bin/env bash
# Linux equivalent of run.bat: starts a local Showdown server, then trains.
# Usage: ./run.sh [--encoder mlp|attention|gru]   (foreground)
#        nohup ./run.sh > train.log 2>&1 &    (survives SSH disconnect)
set -euo pipefail

cd "$(dirname "$0")"
SHOWDOWN_DIR="pokemon-showdown"
PORT=8000

for cmd in node npm git python3; do
    command -v "$cmd" >/dev/null || { echo "$cmd is required but not installed."; exit 1; }
done

if [ ! -d "$SHOWDOWN_DIR" ]; then
    git clone https://github.com/smogon/pokemon-showdown.git "$SHOWDOWN_DIR"
fi
if [ ! -d "$SHOWDOWN_DIR/node_modules" ]; then
    (cd "$SHOWDOWN_DIR" && npm install)
fi
if [ ! -f "$SHOWDOWN_DIR/config/config.js" ] && [ -f "$SHOWDOWN_DIR/config/config-example.js" ]; then
    cp "$SHOWDOWN_DIR/config/config-example.js" "$SHOWDOWN_DIR/config/config.js"
fi

# virtualenv with deps (torch's default Linux wheel already includes CUDA)
if [ ! -d .venv ]; then
    python3 -m venv .venv
    .venv/bin/pip install --upgrade pip
    .venv/bin/pip install -r requirements.txt
fi
PY=.venv/bin/python

# free the port if something is already listening
if command -v fuser >/dev/null; then fuser -k "$PORT/tcp" 2>/dev/null || true; fi

echo "Starting Showdown server on port $PORT..."
# exec so SERVER_PID is node itself and the EXIT trap really stops the server
(cd "$SHOWDOWN_DIR" && exec node pokemon-showdown start --no-security "$PORT") > showdown.log 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT
sleep 6

$PY -c "import torch; print('CUDA available:', torch.cuda.is_available())"
$PY -u train.py "$@"
