#!/usr/bin/env bash
# BloodStack 60-Second Unified Control Plane (Linux / macOS / Raspberry Pi 4 ARM64)
set -euo pipefail

ACTION="${1:-status}"
DATA_DIR="${BLOODSTACK_DATA_DIR:-$HOME/.bloodstack}"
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
    echo ""
    echo "Active Daemons: ${up}/6"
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
    pkill -f "zapd proxy|vaultir serve|cagemcp serve|bloodtok serve|pulsenet serve" || true
    echo "Stopped BloodStack daemons."
    ;;
  demo)
    python3 "$(dirname "$0")/quickstart.py"
    ;;
  *)
    echo "Usage: $0 {status|up|down|demo}"
    exit 2
    ;;
esac
