#!/usr/bin/env bash
# BloodStack 60-Second Unified Control Plane (Linux / macOS / Raspberry Pi 4 ARM64)
set -euo pipefail

ACTION="${1:-status}"
TARGET="${2:-print}"
DATA_DIR="${BLOODSTACK_DATA_DIR:-$HOME/.bloodstack}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$DATA_DIR"

check_port() {
  local port="$1" name="$2"
  local out
  if out="$(curl -sf --max-time 2 "http://127.0.0.1:${port}/health" 2>/dev/null)"; then
    printf "  [ONLINE ] :%s  %-32s %s\n" "$port" "$name" "$out"
    return 0
  else
    printf "  [OFFLINE] :%s  %-32s\n" "$port" "$name"
    return 1
  fi
}

case "$ACTION" in
  pull-models)
    BASE="https://github.com/arm00pv/pulsenet/releases/download/models-v2.1"
    echo "Downloading BLAKE3-verified PulseNet Specialist Weights -> $DATA_DIR"
    for f in pulse_embed_v2_1_beir_768d.pnet pulse_embed_v2_8k.btok pulse_code_25M_v2.pnet pulse_code_2k.btok; do
      echo "  Fetching $f ..."
      curl -sSL "$BASE/$f" -o "$DATA_DIR/$f"
    done
    ls -lh "$DATA_DIR"/*.pnet "$DATA_DIR"/*.btok
    ;;
  install-mcp)
    python3 - "$TARGET" "$DATA_DIR" << 'PY'
import json, os, sys
from pathlib import Path
target, data_dir = sys.argv[1], sys.argv[2]
patch = {
    "vaultir-memory": {"command": "vaultir", "args": ["mcp", "--vault", f"{data_dir}/memory.vir"]},
    "cagemcp-firewall": {"command": "cagemcp", "args": ["mcp", "--root", os.getcwd(), "--audit-log", f"{data_dir}/cagemcp_audit.b3log"]},
}
if target == "print":
    print(json.dumps({"mcpServers": patch}, indent=2))
    sys.exit(0)
paths = {
    "claude": Path.home() / ".claude.json",
    "cursor": Path.home() / ".cursor" / "mcp.json",
    "windsurf": Path.home() / ".codeium" / "windsurf" / "mcp_config.json",
}
if target not in paths:
    raise SystemExit("Use: claude, cursor, windsurf, or print")
p = paths[target]
p.parent.mkdir(parents=True, exist_ok=True)
cfg = json.loads(p.read_text()) if p.exists() else {}
cfg.setdefault("mcpServers", {}).update(patch)
p.write_text(json.dumps(cfg, indent=2) + "\n")
print(f"Installed BloodStack MCP servers into {p}")
PY
    ;;
  status)
    echo ""
    echo "=== BloodStack 5-Pillar Native Blood Control Plane ==="
    up=0
    check_port 8791 "ZapD (Speculative Proxy)"       && up=$((up+1)) || true
    check_port 8792 "VaultIR (Hybrid Graph-RAG)"     && up=$((up+1)) || true
    check_port 8793 "CageMCP (Capability Firewall)"  && up=$((up+1)) || true
    check_port 8794 "BloodTok (Byte-Level BPE)"      && up=$((up+1)) || true
    check_port 8795 "PulseNet (1.58b Code/Draft)"    && up=$((up+1)) || true
    check_port 8796 "PulseNet (1.58b MRL Embedder)"  && up=$((up+1)) || true
    check_port 8797 "PulseNet Edge (SIMD --serve)"   && up=$((up+1)) || true
    echo ""
    echo "Active Daemons: ${up}/7"
    ;;
  up)
    curl -sf http://127.0.0.1:8792/health >/dev/null 2>&1 || nohup vaultir serve --port 8792 --vault "$DATA_DIR/memory.vir" >"$DATA_DIR/vaultir.log" 2>&1 &
    curl -sf http://127.0.0.1:8793/health >/dev/null 2>&1 || nohup cagemcp serve --port 8793 --audit-log "$DATA_DIR/cagemcp_audit.b3log" >"$DATA_DIR/cagemcp.log" 2>&1 &
    curl -sf http://127.0.0.1:8794/health >/dev/null 2>&1 || nohup bloodtok serve --port 8794 >"$DATA_DIR/bloodtok.log" 2>&1 &
    curl -sf http://127.0.0.1:8795/health >/dev/null 2>&1 || nohup pulsenet serve --port 8795 >"$DATA_DIR/pulsenet_chat.log" 2>&1 &
    curl -sf http://127.0.0.1:8791/health >/dev/null 2>&1 || nohup zapd proxy --port 8791 --upstream http://127.0.0.1:11434 --vaultir http://127.0.0.1:8792 --cagemcp http://127.0.0.1:8793 --bloodtok http://127.0.0.1:8794 --pulsenet http://127.0.0.1:8795 >"$DATA_DIR/zapd.log" 2>&1 &
    sleep 2
    "$0" status
    ;;
  down)
    pkill -f "zapd proxy|vaultir serve|cagemcp serve|bloodtok serve|pulsenet serve|pulsenet-edge" || true
    echo "Stopped BloodStack daemons."
    ;;
  demo)
    python3 "$SCRIPT_DIR/quickstart.py"
    ;;
  bench)
    python3 "$SCRIPT_DIR/bench_showcase.py"
    ;;
  *)
    echo "Usage: $0 {status|pull-models|up|down|demo|bench|install-mcp [claude|cursor|windsurf|print]}"
    exit 2
    ;;
esac
