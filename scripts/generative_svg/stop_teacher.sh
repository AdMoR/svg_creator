#!/usr/bin/env bash
# Stops only the llama-server this project started (PID file).
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
[ -f "$ROOT/data/teacher.pid" ] && kill "$(cat "$ROOT/data/teacher.pid")" && rm "$ROOT/data/teacher.pid"
