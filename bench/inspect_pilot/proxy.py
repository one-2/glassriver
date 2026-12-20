"""A local OpenAI-compatible proxy that puts every OpenRouter call of an Inspect run under the capped client.

Inspect talks to http://127.0.0.1:<port>/v1. This proxy hands each request to glassriver.llm.Client.chat(),
which reserves the worst-case cost in a ledger, sends the call, and records the real cost. The key is read by
glassriver.config from .env. It never appears in a request, a log or an argument. The proxy forces the model,
caps max_tokens, and stops with HTTP 402 when the cap would pass. It binds to 127.0.0.1 only.

  python bench/inspect_pilot/proxy.py --port 8391 --cap 1.00

The pilot ledger is data/work/inspect_pilot/spend.json. It persists across runs, so the cap holds for the whole pilot.
Each call also counts against usd_cap in the shared ledger (glassriver/ledger.py).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from glassriver import config  # noqa: E402
from glassriver.llm import Budget, BudgetExceeded, Client  # noqa: E402


def build_client(cap: float, endpoint: str) -> Client:
    cfg = config.load()
    cfg["work_db"] = ROOT / "data" / "work" / "inspect_pilot" / "work.sqlite"  # ledger and call log live beside it
    ep = config.endpoint(cfg, "inspect_pilot", endpoint)
    if ep.get("budget"):  # the pilot's own cap, under the shared cap
        ep["budget"] = Budget(cfg["work_db"].parent / "spend.json", cap, parent=ep["budget"])
    return Client(ep)


def make_handler(client: Client, loop: asyncio.AbstractEventLoop, max_tokens: int):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, obj: dict) -> None:
            raw = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):  # noqa: N802 - http.server API
            if self.path.rstrip("/") == "/v1/spend":
                b = client.budget
                self._send(200, {"spent_usd": b.spent, "cap_usd": b.cap, "model": client.model})
            else:
                self._send(404, {"error": {"message": "only POST /v1/chat/completions"}})

        def do_POST(self):  # noqa: N802
            if self.path.rstrip("/") != "/v1/chat/completions":
                return self._send(404, {"error": {"message": "only POST /v1/chat/completions"}})
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                fut = asyncio.run_coroutine_threadsafe(client.chat(body, max_tokens_cap=max_tokens), loop)
                self._send(200, fut.result())
            except BudgetExceeded as e:
                self._send(402, {"error": {"message": f"budget cap reached: {e}", "type": "budget_exceeded"}})
            except Exception as e:  # noqa: BLE001
                self._send(502, {"error": {"message": f"{type(e).__name__}: {str(e)[:300]}"}})

        def log_message(self, *a):  # keep the console quiet
            pass

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8391)
    ap.add_argument("--cap", type=float, default=1.00, help="total USD cap for the pilot, all runs combined")
    ap.add_argument("--endpoint", default="api_haiku", help="endpoint name in config.yaml")
    ap.add_argument("--max-tokens", type=int, default=2048, help="upper bound on max_tokens per call")
    a = ap.parse_args()
    client = build_client(a.cap, a.endpoint)
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(client, loop, a.max_tokens))
    print(f"proxy on 127.0.0.1:{a.port}; model {client.model}; cap ${client.budget.cap:.2f}; spent ${client.budget.spent:.4f}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
