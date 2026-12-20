"""The USD spend ledger that the main checkout and all its git worktrees share, so usd_cap caps their total spend.

The file is data/work/spend_shared.json in the main checkout. It is not committed. A lock file serialises the
processes, and each call in flight is in the file, so parallel runs cannot pass the cap together. The standard
library is enough: leads/ scripts run without the package's dependencies.

Older code wrote one ledger per checkout. This module counts such a file but never writes it. The main
checkout's data/work/spend.json is counted by itself. Name any other one once:

  python3 -m glassriver.ledger adopt <checkout>/data/work/spend.json ...
  python3 -m glassriver.ledger                      # show the total

An adopted file is read again each time, so later spend in it counts too. The amount stays if the file goes.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import sys
import uuid
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHARED_NAME, OLD_NAME = "spend_shared.json", "spend.json"


class BudgetExceeded(RuntimeError):
    pass


def main_checkout(root: Path = ROOT) -> Path:
    """The main checkout of the repository that `root` is in. `root` itself when it is not a linked worktree."""
    pointer = root / ".git"
    if not pointer.is_file():
        return root
    gitdir = root / pointer.read_text().split("gitdir:", 1)[1].strip()  # an absolute path replaces root
    common = gitdir / "commondir"
    if not common.exists():
        return root
    return (gitdir / common.read_text().strip()).resolve().parent


def shared_path() -> Path:
    return main_checkout() / "data" / "work" / SHARED_NAME


def config_cap(path: Path = ROOT / "config.yaml") -> float | None:
    """usd_cap from config.yaml, for callers that do not load the whole config."""
    found = re.search(r"^usd_cap:[ \t]*([0-9.]+)", path.read_text(), re.M)
    return float(found[1]) if found else None


def spend(usage: dict, price: list, worst: float = 0.0) -> float:
    """USD that a response books against the ledger and cap: the larger of the token price (`price` is per million
    tokens) and the cost the API reports. The reported cost is lower than the token price when the provider discounts
    cached tokens. The cap stays conservative. A response that reports neither a cost nor both token counts books
    at least `worst`."""
    prompt, completion = usage.get("prompt_tokens"), usage.get("completion_tokens")
    tokens = ((prompt or 0) * price[0] + (completion or 0) * price[1]) / 1e6
    booked = max(tokens, float(usage.get("cost") or 0))
    reported = usage.get("cost") is not None or (prompt is not None and completion is not None)
    return booked if reported else max(booked, worst)


def _amount(path: Path) -> float:
    return float(json.loads(path.read_text()).get("spent_usd", 0.0))


def _alive(owner: str) -> bool:
    try:
        os.kill(int(owner.split(":")[0]), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def _refresh(state: dict, ledger: Path) -> None:
    # A process that died with calls in flight may have been billed: book the worst case.
    for owner in [o for o in state["reserved"] if not _alive(o)]:
        state["spent_usd"] += state["reserved"].pop(owner)
    old = ledger.with_name(OLD_NAME)
    if ledger.name == SHARED_NAME and old.exists():
        state["adopted"].setdefault(str(old.resolve()), 0.0)
    for path, seen in state["adopted"].items():
        try:
            state["adopted"][path] = max(seen, _amount(Path(path)))
        except (OSError, ValueError):
            pass  # The file is gone or half written. Keep the amount seen before.


@contextmanager
def _locked(ledger: Path):
    """The ledger's state, read and written back under an exclusive lock."""
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with open(ledger.with_name(ledger.name + ".lock"), "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        saved = json.loads(ledger.read_text()) if ledger.exists() else {}
        state = {"spent_usd": float(saved.get("spent_usd", 0.0)), "estimated_usd": float(saved.get("estimated_usd", 0.0)),
                 "reserved": dict(saved.get("reserved", {})), "adopted": dict(saved.get("adopted", {}))}
        _refresh(state, ledger)
        yield state
        out = {k: v for k, v in state.items() if k == "spent_usd" or v}  # estimated_usd is not written while 0
        if out != saved:
            tmp = ledger.with_name(f"{ledger.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(out))
            os.replace(tmp, ledger)


def _total(state: dict) -> float:
    return state["spent_usd"] + sum(state["adopted"].values())


_booked: dict[str, float] = {}


def booked(ledger: Path) -> float:
    """USD that this process has added to `ledger`."""
    return _booked.get(str(ledger), 0.0)


class Budget:
    """USD spend cap, kept in a ledger file so it holds across runs and processes.

    Before each call the client reserves the worst-case cost (estimated input
    tokens + max_tokens at output price). A call that would pass the cap
    raises BudgetExceeded and sends nothing. With `parent`, a call must also
    fit the parent's cap, and both ledgers record it."""

    def __init__(self, ledger: Path, cap: float | None, parent: "Budget | None" = None):
        self.ledger, self.cap, self.parent = Path(ledger), cap, parent
        self.owner = f"{os.getpid()}:{uuid.uuid4().hex[:8]}"

    def _read(self) -> dict:
        with _locked(self.ledger) as state:
            return state

    @property
    def spent(self) -> float:
        return _total(self._read())

    @property
    def reserved(self) -> float:
        """USD in flight, all processes."""
        own = sum(self._read()["reserved"].values())
        return max(own, self.parent.reserved) if self.parent else own

    def can_afford_eventually(self, worst: float) -> bool:
        """True when spent + worst fits in cap once in-flight reserves settle."""
        if self.parent and not self.parent.can_afford_eventually(worst):
            return False
        return self.cap is None or self.spent + worst <= self.cap

    def reserve(self, worst: float) -> None:
        if self.parent:
            self.parent.reserve(worst)
        try:
            with _locked(self.ledger) as state:
                spent, flying = _total(state), sum(state["reserved"].values())
                if self.cap is not None and spent + flying + worst > self.cap:
                    raise BudgetExceeded(
                        f"cap ${self.cap:.2f}: spent ${spent:.4f}, "
                        f"in flight ${flying:.4f}, next call up to ${worst:.4f}"
                    )
                state["reserved"][self.owner] = state["reserved"].get(self.owner, 0.0) + worst
        except BudgetExceeded:
            if self.parent:
                self.parent.settle(worst, 0.0)
            raise

    def settle(self, worst: float, actual: float, estimated: float = 0.0) -> None:
        """Release a reservation of `worst` and book `actual`. `estimated` is the part of `actual` that is a guess, not a
        measured or reported cost (a call that timed out may still be billed). The ledger keeps it in `estimated_usd`,
        a part of `spent_usd`, so the cap counts it and a reader can tell it from a reported cost."""
        with _locked(self.ledger) as state:
            left = state["reserved"].pop(self.owner, 0.0) - worst
            if left > 1e-12:
                state["reserved"][self.owner] = left
            state["spent_usd"] = round(state["spent_usd"] + actual, 9)
            state["estimated_usd"] = round(state["estimated_usd"] + estimated, 9)
            _booked[str(self.ledger)] = booked(self.ledger) + actual
        if self.parent:
            self.parent.settle(worst, actual, estimated)


_budgets: dict[str, Budget] = {}


def get_budget(ledger: Path, cap: float | None) -> Budget:
    key = str(ledger)
    if key not in _budgets:
        _budgets[key] = Budget(ledger, cap)
    return _budgets[key]


def adopt(paths: list[Path], ledger: Path | None = None) -> None:
    """Count the spend of older per-checkout ledgers. Reads them only."""
    ledger = ledger or shared_path()
    found = {}
    for path in map(Path, paths):
        if path.resolve() == ledger.resolve():
            raise ValueError(f"{path} is the shared ledger itself")
        found[str(path.resolve())] = _amount(path)  # raises before anything is recorded
    with _locked(ledger) as state:
        for path, amount in found.items():
            state["adopted"][path] = max(state["adopted"].get(path, 0.0), amount)


def main(argv: list[str]) -> None:
    ledger = shared_path()
    if argv[:1] == ["adopt"] and argv[1:]:
        adopt(argv[1:], ledger)
    elif argv:
        raise SystemExit("usage: python3 -m glassriver.ledger [adopt LEDGER...]")
    with _locked(ledger) as state:
        pass
    cap = config_cap()
    print(json.dumps({"ledger": str(ledger), "total_usd": round(_total(state), 6), "usd_cap": cap, **state}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
