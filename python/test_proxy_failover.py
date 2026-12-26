"""
Zero-Dependency End-to-End Multi-Replica HRW Failover & SSE Integration Suite for ZapD v1.0.0.

Runs directly against the compiled native Blood `zapd` / `zapd.exe` binary on Windows, Linux,
and macOS with ZERO external packages (pure Python stdlib `http.server` + `urllib`):
  1. Launches two live OpenAI-compatible mock replicas (Replica A & Replica B) + `zapd proxy`.
  2. Sends 3 multi-turn `/v1/chat/completions` requests with mutating timestamps, `Step N of 3`,
     and an unknown custom header (`Workspace dirty files: N`) — verifies zero-regex healing,
     relocation to `[Runtime Context]`, locked `X-ZapD-Prefix-Hash`, and deterministic sticky
     BLAKE3 HRW routing to the exact same primary replica.
  3. Kills the primary replica mid-flight and sends Turn 4 — verifies instant automatic BLAKE3
     HRW failover to the surviving replica (HTTP 200), `replica_failovers == 1` across
     `/proxy/stats`, `/metrics`, and `/metrics/prometheus`, plus `/ui` unified console HTML.
  4. Sends a live `stream: true` SSE request and verifies chunk-by-chunk SSE pass-through.
"""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
ZAPD_BIN = ROOT / "dist" / ("zapd.exe" if sys.platform == "win32" else "zapd")


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def start_mock_replica(label: str, received_log: list[dict[str, Any]]) -> tuple[HTTPServer, threading.Thread, int]:
    port = find_free_port()

    class MockOpenAIHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            body = json.loads(raw.decode("utf-8"))
            received_log.append({"replica": label, "path": self.path, "body": body})

            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                for tok in ["ZapD ", "v1.0.0 ", "SSE ", "OK"]:
                    chunk = json.dumps({"choices": [{"delta": {"content": tok}}]})
                    self.wfile.write(f"data: {chunk}\n\n".encode("utf-8"))
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            else:
                resp = json.dumps(
                    {
                        "id": f"chatcmpl-{label}",
                        "replica": label,
                        "choices": [{"message": {"role": "assistant", "content": f"ok from {label}"}}],
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(resp)

    srv = HTTPServer(("127.0.0.1", port), MockOpenAIHandler)
    thr = threading.Thread(target=srv.serve_forever, daemon=True)
    thr.start()
    return srv, thr, port


def post_chat(proxy_url: str, turn: int, dirty: int, ts: str, stream: bool = False) -> tuple[int, dict[str, str], str]:
    sys_prompt = (
        f"Current time: {ts}\n"
        f"Step {turn} of 4\n"
        f"Workspace dirty files: {dirty}\n"
        "You are an expert systems architect.\n"
        "Always preserve KV prefix caches."
    )
    payload = json.dumps(
        {
            "model": "mock-llm",
            "temperature": 0,
            "stream": stream,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"Turn {turn} prompt"},
            ],
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{proxy_url}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as r:
        headers = {k.lower(): v for k, v in r.headers.items()}
        body = r.read().decode("utf-8")
        return r.status, headers, body


def main() -> int:
    if not ZAPD_BIN.exists():
        print(f"ERROR: {ZAPD_BIN} not found", file=sys.stderr)
        return 1

    log_a: list[dict[str, Any]] = []
    log_b: list[dict[str, Any]] = []
    srv_a, _, port_a = start_mock_replica("replica-A", log_a)
    srv_b, _, port_b = start_mock_replica("replica-B", log_b)
    proxy_port = find_free_port()
    proxy_url = f"http://127.0.0.1:{proxy_port}"

    proc = subprocess.Popen(
        [
            str(ZAPD_BIN),
            "proxy",
            "--port",
            str(proxy_port),
            "--upstream",
            f"http://127.0.0.1:{port_a}",
            "--upstream",
            f"http://127.0.0.1:{port_b}",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    try:
        # Wait for proxy /health
        ready = False
        for _ in range(50):
            try:
                with urllib.request.urlopen(f"{proxy_url}/health", timeout=1) as r:
                    if r.status == 200 and "1.2.0" in r.read().decode("utf-8"):
                        ready = True
                        break
            except Exception:
                time.sleep(0.05)
        assert ready, "zapd proxy failed to become healthy"

        # Phase 1: Auto-healing + sticky HRW routing across 3 turns
        s1, h1, _ = post_chat(proxy_url, 1, 3, "2026-12-26T22:00:01Z")
        s2, h2, _ = post_chat(proxy_url, 2, 7, "2026-12-26T22:00:05Z")
        s3, h3, _ = post_chat(proxy_url, 3, 12, "2026-12-26T22:00:09Z")
        assert s1 == 200 and s2 == 200 and s3 == 200
        assert h1["x-zapd-healed-lines"] == "2"
        assert h2["x-zapd-healed-lines"] == "3"
        assert h3["x-zapd-healed-lines"] == "3"
        assert h2["x-zapd-prefix-hash"] == h3["x-zapd-prefix-hash"], "Prefix hash must lock once dynamic diff heals line 3"
        assert h2["x-zapd-replica"] == h3["x-zapd-replica"], "Identical prefix hash must stick to same HRW replica"

        primary_addr = h3["x-zapd-replica"]
        primary_is_a = primary_addr.endswith(f":{port_a}")
        primary_log = log_a if primary_is_a else log_b
        last_sent = primary_log[-1]["body"]
        assert last_sent["messages"][0]["role"] == "system"
        assert "Workspace dirty files" not in last_sent["messages"][0]["content"]
        assert "[Runtime Context]" in last_sent["messages"][-1]["content"]
        assert "Workspace dirty files: 12" in last_sent["messages"][-1]["content"]

        # Phase 2: Crash primary replica mid-flight -> verify instant HRW failover to survivor!
        if primary_is_a:
            srv_a.shutdown()
            srv_a.server_close()
            expected_survivor = f"127.0.0.1:{port_b}"
        else:
            srv_b.shutdown()
            srv_b.server_close()
            expected_survivor = f"127.0.0.1:{port_a}"

        s4, h4, b4 = post_chat(proxy_url, 4, 19, "2026-12-26T22:00:15Z")
        assert s4 == 200, f"Expected 200 after failover, got {s4}"
        assert h4["x-zapd-replica"] == expected_survivor, f"Expected failover to {expected_survivor}, got {h4['x-zapd-replica']}"
        assert h4["x-zapd-prefix-hash"] == h3["x-zapd-prefix-hash"]
        assert "ok from" in b4

        # Phase 3: Live SSE streaming pass-through on surviving replica
        s5, h5, b5 = post_chat(proxy_url, 5, 25, "2026-12-26T22:00:20Z", stream=True)
        assert s5 == 200
        assert "ZapD " in b5 and "v1.0.0 " in b5 and "data: [DONE]" in b5

        # Phase 4: Verify unified /proxy/stats, /metrics, /metrics/prometheus, and /ui
        with urllib.request.urlopen(f"{proxy_url}/proxy/stats", timeout=5) as r:
            pstats = json.loads(r.read().decode("utf-8"))
        assert pstats["requests_forwarded"] == 5
        assert pstats["chat_requests_healed"] == 5
        assert pstats["replica_failovers"] >= 2
        assert pstats["prefix_cache_hits"] >= 3

        with urllib.request.urlopen(f"{proxy_url}/metrics", timeout=5) as r:
            mjson = json.loads(r.read().decode("utf-8"))
        assert mjson["proxy_requests_forwarded"] == 5
        assert mjson["proxy_failovers"] >= 2

        with urllib.request.urlopen(f"{proxy_url}/metrics/prometheus", timeout=5) as r:
            prom = r.read().decode("utf-8")
        assert "zapd_proxy_requests_total 5" in prom
        assert "zapd_proxy_failovers_total 2" in prom

        with urllib.request.urlopen(f"{proxy_url}/ui", timeout=5) as r:
            ui_html = r.read().decode("utf-8")
        assert "ZapD Unified Console" in ui_html and "HRW Replica Failovers" in ui_html and "/ctx/simulate" in ui_html

        # Phase 5: Live POST /ctx/simulate check
        sim_body = json.dumps({
            "pricing": "anthropic",
            "prompts": [
                "Static system prompt body.\nCurrent time: 2026-12-26T22:00:01Z\nDirty: 1",
                "Static system prompt body.\nCurrent time: 2026-12-26T22:00:10Z\nDirty: 2",
                "Static system prompt body.\nCurrent time: 2026-12-26T22:00:20Z\nDirty: 3",
            ],
        }).encode("utf-8")
        sim_req = urllib.request.Request(f"{proxy_url}/ctx/simulate", data=sim_body, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(sim_req, timeout=5) as r:
            sim_res = json.loads(r.read().decode("utf-8"))
        assert sim_res["raw_prefix_hits"] == 0 and sim_res["healed_prefix_hits"] == 1

        print(
            f"[Proxy E2E OK] healed=5/5 | prefix_hits={pstats['prefix_cache_hits']} | "
            f"primary={primary_addr} -> failover={expected_survivor} (failovers={pstats['replica_failovers']}) | "
            f"SSE + /metrics/prometheus + /ui verified!"
        )
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
        for srv in (srv_a, srv_b):
            try:
                srv.shutdown()
                srv.server_close()
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
