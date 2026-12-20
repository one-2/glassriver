"""Facts about the local model server, for speed. Standard library only (leads/ and gpuq/ import it too).

  server_slots(), agent_cap()   "Total concurrency N" and "concurrency per agent at N or less" from the note in gpu/STATUS.json (GR 61)
  local_concurrency()   requests in flight for one stage: for a local endpoint the server slots (or the cap the note names), else the configured limit
  request_priority()    the `priority` field of a request (vLLM priority policy, GA 119), or {} when the server does not run it
  RunLog                one log line per run: items per hour and the prefix cache hit rate from the server's /metrics

Thinking cap on a local vLLM server: send `thinking_token_budget` (docs.vllm.ai/en/latest/features/reasoning_outputs.html,
"Thinking Budget Control"). The server needs `--reasoning-parser qwen3` and/or `--reasoning-config`, else it answers HTTP 400.
`budget_unsupported()` recognises that answer, so a caller falls back to the client-side bound.
"""
from __future__ import annotations

import http.client
import ipaddress
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

STATUS_FILE = Path("/home/stephen/glassland/gpu/STATUS.json")
MIN_CONCURRENCY, MAX_CONCURRENCY = 1, 48
DEFAULT_AGENT_CAP = 16  # Limit for a local endpoint when STATUS.json names no slot count and no cap (the same as gpuq.runner.DEFAULT_CONCURRENCY).
ENV_CONCURRENCY = "GLASSRIVER_CONCURRENCY"  # An integer here lowers the limit. It never raises it.
ENV_PRIORITY = "GPU_PRIORITY"  # Job priority on the gpusched scale (higher is earlier). vLLM gets its negative. docs/GPU-SCHEDULER.md section 4.
DEFAULT_PRIORITY = -20  # An agent queue. Bulk backlog work uses -30. A person uses 10 or 20.


def _note(path=None) -> str:
    try:
        return str(json.loads(Path(path or STATUS_FILE).read_text()).get("note", ""))
    except (OSError, ValueError, AttributeError):
        return ""


def _status(path=None) -> dict:
    try:
        data = json.loads(Path(path or STATUS_FILE).read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def server_slots(path=None) -> int | None:
    """Slots the server has: "Total concurrency N" in the STATUS.json note, else the `max_num_seqs` field. None when neither is set."""
    found = re.search(r"Total concurrency (\d+)", _note(path))
    if found and int(found.group(1)) > 0:
        return int(found.group(1))
    seqs = _status(path).get("max_num_seqs")
    return seqs if isinstance(seqs, int) and not isinstance(seqs, bool) and seqs > 0 else None


def request_priority(base_url: str | None, path=None, env=None) -> dict:
    """`{"priority": N}` for a request to a local vLLM server that runs `--scheduling-policy priority` (STATUS.json `policy`), else {}.
    vLLM runs a lower number first. N is minus GPU_PRIORITY (gpusched scale, default -20, so 20 for an agent queue). A server on
    `fcfs` refuses a non-zero priority, so nothing is sent unless the file says `priority` for this server's URL. A bad GPU_PRIORITY gives the default."""
    status = _status(path)
    if not base_url or not is_loopback(base_url) or str(status.get("policy", "")).lower() != "priority":
        return {}
    served = str(status.get("base_url", "")).strip().rstrip("/")
    if any(u.strip().rstrip("/") != served for u in base_url.split("|")):
        return {}  # The policy is the one of the server in STATUS.json. Another server may run `fcfs`.
    raw = (os.environ if env is None else env).get(ENV_PRIORITY, "").strip()
    try:
        job = int(raw)
    except ValueError:
        job = DEFAULT_PRIORITY
    return {"priority": -max(-1000, min(job, 1000))}


def with_priority(body: dict, base_url: str | None, path=None, env=None) -> dict:
    """`body` with its `priority` set by the policy in STATUS.json. A `priority` server keeps the caller's value, or gets its own.
    Any other server (fcfs, no file, remote) drops the field: vLLM may refuse a non-zero priority under fcfs."""
    ours = request_priority(base_url, path, env)
    if not ours:
        return {k: v for k, v in body.items() if k != "priority"}
    return {**ours, **body}


def agent_cap(path=None) -> int | None:
    """Requests one agent may have in flight, from "concurrency per agent at N or less" in the note. None when the note names none."""
    found = re.search(r"concurrency per agent at (\d+) or less", _note(path))
    return int(found.group(1)) if found else None


def is_loopback(base_url: str) -> bool:
    try:
        return ipaddress.ip_address(urlsplit(base_url.split("|")[0].strip()).hostname or "").is_loopback
    except ValueError:
        return urlsplit(base_url.split("|")[0].strip()).hostname == "localhost"


def local_concurrency(configured: int, base_url: str | None, path=None) -> int:
    """Requests in flight for one stage. GA 119: the limit is the server's slots ("Total concurrency N" or `max_num_seqs`), so one
    stage can fill the server; vLLM queues extra requests itself. A per-agent cap in the note ("concurrency per agent at N or less")
    still lowers it when the orchestrator writes one. A local endpoint (loopback URL) uses this. Any other endpoint keeps `configured`.
    With no slot count and no cap the limit is DEFAULT_AGENT_CAP (16). `configured` does not raise a local limit.
    GLASSRIVER_CONCURRENCY (an integer) can lower the result. It never raises it. The result stays between MIN_CONCURRENCY and MAX_CONCURRENCY."""
    limit = int(configured)
    if base_url and is_loopback(base_url):
        slots = server_slots(path)
        limit = min(agent_cap(path) or slots or DEFAULT_AGENT_CAP, slots or MAX_CONCURRENCY)
    limit = max(MIN_CONCURRENCY, min(limit, MAX_CONCURRENCY))
    forced = os.environ.get(ENV_CONCURRENCY, "").strip()
    if forced.isdigit() and int(forced) > 0:
        limit = min(limit, int(forced))
    return limit


def budget_unsupported(status: int, text: str) -> bool:
    """True when a server refuses `thinking_token_budget` because it runs without a reasoning parser (HTTP 400)."""
    return status == 400 and "thinking_token_budget" in text


def metrics(base_url: str | None, opener=None) -> dict | None:
    """Prefix cache and token counters from a local vLLM server's /metrics, or None (not local, or not readable)."""
    if not base_url or not is_loopback(base_url):
        return None
    opener = opener or urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(base_url.split("|")[0].strip().rstrip("/").removesuffix("/v1") + "/metrics", timeout=3) as response:
            lines = response.read().decode().splitlines()
    except (OSError, ValueError, http.client.HTTPException):
        return None

    def total(name):
        rows = [line for line in lines if line.startswith((name + "_total{", name + "{", name + "_total "))]
        try:
            return sum(float(row.rsplit(" ", 1)[1]) for row in rows) if rows else None
        except ValueError:
            return None

    return {"queries": total("vllm:prefix_cache_queries"), "hits": total("vllm:prefix_cache_hits"),
            "generated": total("vllm:generation_tokens"), "prompt": total("vllm:prompt_tokens")}


class RunLog:
    """One log line for a run of model calls. Start it before the first call, call finish(items) after the last.
    The cache figures are the server's counters between the two readings. They include other clients that used the
    server at the same time. They are None when /metrics is not readable."""

    def __init__(self, label: str, base_url: str | None = None, sink=None, opener=None):
        self.label, self.base_url, self.opener = label, base_url, opener
        self.sink = sink if sink is not None else lambda text: print(text, file=sys.stderr, flush=True)
        self.start = time.monotonic()
        self.before = metrics(base_url, opener)

    def finish(self, items: int) -> dict:
        seconds = time.monotonic() - self.start
        after = metrics(self.base_url, self.opener)
        record = {"label": self.label, "items": items, "seconds": round(seconds, 1),
                  "items_per_hour": round(items / seconds * 3600, 1) if seconds > 0 and items else None,
                  "cache_queries": None, "cache_hits": None, "cache_hit_rate": None, "generated_tokens": None}
        if self.before and after:
            # A counter that fell is a server restart during the run. Its difference means nothing, so it is None.
            diff = {k: (after[k] - self.before[k]) if after[k] is not None and self.before[k] is not None and after[k] >= self.before[k] else None
                    for k in after}
            record.update(cache_queries=diff["queries"], cache_hits=diff["hits"], generated_tokens=diff["generated"])
            if diff["queries"] and diff["queries"] > 0 and diff["hits"] is not None and diff["hits"] <= diff["queries"]:
                record["cache_hit_rate"] = round(diff["hits"] / diff["queries"], 3)
        rate = f"{record['items_per_hour']:.0f}" if record["items_per_hour"] is not None else "unknown"
        hits = f"{record['cache_hit_rate'] * 100:.1f}% ({record['cache_hits']:.0f} of {record['cache_queries']:.0f} prompt tokens)" \
            if record["cache_hit_rate"] is not None else "unknown (/metrics not readable, no queries, or the server restarted)"
        self.sink(f"[serve-stats] {self.label}: {items} items in {seconds:.0f} s = {rate} items/hour; prefix cache hit rate {hits}")
        return record
