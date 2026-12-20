"""Load config.yaml into a plain dict with absolute paths."""

from __future__ import annotations

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
PATH_KEYS = ("db", "work_db", "source_cache", "export", "las_new_papers")


def _load_dotenv(path: Path) -> None:
    """KEY=VALUE lines into os.environ. An existing variable wins."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def load(path: str | os.PathLike | None = None) -> dict:
    path = Path(path) if path else ROOT / "config.yaml"
    _load_dotenv(path.resolve().parent / ".env")
    cfg = yaml.safe_load(path.read_text())
    base = path.resolve().parent
    for key in PATH_KEYS:
        p = Path(os.path.expanduser(cfg[key]))
        cfg[key] = p if p.is_absolute() else base / p
    cfg.setdefault("usd_cap", None)
    return cfg


def endpoint(cfg: dict, stage: str, name: str | None = None) -> dict:
    """The endpoint dict for an LLM stage, with `api_key` resolved."""
    ep = dict(cfg["endpoints"][name or cfg["stage_endpoint"][stage]])
    env = ep.get("key_env") or ""
    ep["api_key"] = os.environ.get(env, "") if env else "EMPTY"
    if env and not ep["api_key"]:
        raise SystemExit(f"{stage}: set ${env} for {ep['base_url']}")
    ep.setdefault("usd_per_m", [0, 0])
    if "openrouter.ai" in ep["base_url"] and not all(p > 0 for p in ep["usd_per_m"]):
        # No price means no ledger and no cap.
        raise SystemExit(f"{stage}: set usd_per_m [input, output] for {ep['model']} on OpenRouter")
    ep["call_log"] = cfg["work_db"].parent / "logs" / "api_calls.jsonl"
    if any(ep["usd_per_m"]):
        from . import ledger

        # One ledger for every checkout, so usd_cap caps their total spend.
        b = ledger.get_budget(ledger.shared_path(), cfg.get("usd_cap"))
        if "openrouter.ai" in ep["base_url"] and not getattr(b, "_floor_applied", False):
            # The account balance can be lower than the cap, and other projects share it.
            # Keep `usd_account_floor` dollars of account credit unspent.
            try:
                import httpx

                r = httpx.get(ep["base_url"].rstrip("/") + "/credits",
                              headers={"Authorization": f"Bearer {ep['api_key']}"}, timeout=20).json()["data"]
                left = r["total_credits"] - r["total_usage"]
                room = b.spent + max(0.0, left - cfg.get("usd_account_floor", 0.75))
                b.cap = room if b.cap is None else min(b.cap, room)
                print(f"api budget: account credit left ${left:.2f}; cap this session ${b.cap:.2f}", file=__import__("sys").stderr)
            except Exception as e:  # noqa: BLE001
                print(f"warning: could not read account credit ({e}); using usd_cap only", file=__import__("sys").stderr)
            b._floor_applied = True
        ep["budget"] = b
    return ep


def concurrency(cfg: dict, ep: dict) -> int:
    """Requests in flight for one stage. A local endpoint uses the per-agent cap of the gpu/STATUS.json note (8 when the note
    names none), at most the server's slots; any other endpoint uses cfg["concurrency"]. See serving.local_concurrency."""
    from . import serving

    return serving.local_concurrency(cfg["concurrency"], ep.get("base_url"))
