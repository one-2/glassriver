"""Catalog gate jobs (glassbay #23). Each item runs the production gate, leads/catalog_gate.gate_lead, with the local model.

No ledger and no database is written. A verdict goes to results/<job>.jsonl. Set GLASSBAY_DIR before the import."""
import json
import os
import subprocess
import threading
from pathlib import Path

import catalog_gate
import openrouter
from catalog_collect import known_urls, rank
from common import canonical

from gpuq.runner import Deferred, Job

ROOT = Path(__file__).resolve().parent.parent
LEDGERS = ROOT / "leads/research/catalog-ledgers"
MODEL = "nvidia/Qwen3.6-35B-A3B-NVFP4"  # The GB 23 bake-off winner.
CATALOGS = ("evals", "guardrails", "interp", "incidents")
# GR 105: catalogues that have a gate job of their own. Their rules are in leads/catalog_gate.py and leads/docs/discovery-<catalogue>.md.
BACKFILL = ("mitigations", "taxonomies", "modelcards")
BACKFILL_JOBS = tuple(f"bf-{c}" for c in BACKFILL)
BUDGET = catalog_gate.THINK_TOKENS[MODEL]  # The production thinking bound.
EXTRA_NOTES = dict(catalog_gate.EXTRA)
# Provisional rules for the environments catalogue (glassbay #1). leads/catalog_gate.py has none yet.
ENV_USE = "run several language model agents together in it to study their behaviour (for example cooperation, collusion, deception or negotiation)"
ENV_NOTE = ("            A release that runs several language model agents in one setting, or builds such a setting, passes.\n"
            "            A paper without a public runnable release, static logs or single-agent tasks fail.")
# Verdicts of other runs that are not on origin/main yet. Read only. A lead judged there is not judged again.
OTHER_LEDGERS = [Path("/home/stephen/glassland/wt/gb11-gate-w4/leads/research/catalog-ledgers")]
LISTED_PASSED = 100  # Names of passed leads in the prompt. All of them could pass the context limit of the server.
DEFERRALS = 2
# The commit of the gate code that judges. It goes into every result row.
CODE = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()


def ledger(catalog, folder=LEDGERS):
    return json.loads((Path(folder) / f"{catalog}.json").read_text())["candidates"]


def merged_ledger(catalog):
    records = ledger(catalog)
    for folder in OTHER_LEDGERS:
        if not (folder / f"{catalog}.json").exists():
            continue
        for key, other in ledger(catalog, folder).items():
            if "gate" in other and key in records and "gate" not in records[key]:
                records[key]["gate"] = other["gate"]
    return records


def complete(record):
    """A lead with a paper and a release (the first key of rank())."""
    return not rank({"key": "", **record})[0]


def open_leads(want_complete):
    """Open leads with no gate verdict, best first, as the gate picks them (catalog_gate.gate_ledger)."""
    known = known_urls()
    rows = []
    for catalog in CATALOGS:
        for key, record in merged_ledger(catalog).items():
            if record.get("review") != "agent" or record.get("reason") != "candidate" or "gate" in record or "attempts" in record:
                continue
            if {canonical(u) for u in record["links"].values()} & known or complete(record) != want_complete:
                continue
            rows.append({"id": f"{catalog}|{key}", "catalog": catalog, "lead": {"key": key, **record}})
    rows.sort(key=lambda r: rank(r["lead"]))
    return rows


def catalog_leads(catalog, folder):
    """Open leads of one catalogue's ledger in `folder` (leads/catalog_collect.py writes it), best first."""
    records = ledger(catalog, folder)
    known = known_urls()
    rows = [{"id": f"{catalog}|{key}", "catalog": catalog, "lead": {"key": key, **record}}
            for key, record in records.items()
            if record.get("review") == "agent" and record.get("reason") == "candidate" and "gate" not in record
            and not {canonical(u) for u in record["links"].values()} & known]
    rows.sort(key=lambda r: rank(r["lead"]))
    return rows


def environment_leads(folder):
    """Open leads of the environments ledger in `folder`."""
    return catalog_leads("environments", folder)


def register_environments():
    catalog_gate.PAGES["environments"] = "environments"  # leads/docs/discovery-environments.md
    catalog_gate.USES["environments"] = ENV_USE
    EXTRA_NOTES["environments"] = catalog_gate.EXTRA["environments"] = ENV_NOTE


def results(folder, name):
    path = Path(folder) / "results" / f"{name}.jsonl"
    out = []
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


GB23_JOBS = ("gb23-paper-release", "gb23-rest")


def gb23_items(folder):
    out = []
    for name in GB23_JOBS:
        path = Path(folder) / "items" / f"{name}.json"
        out += json.loads(path.read_text()) if path.exists() else []
    return out


def judged(folder, verdict):
    """Leads with this verdict: from the ledgers on origin/main and from this queue. A lead that no page loaded for is left out.
    The verdicts of the GB 11 run are not here; that run judges its leads again."""
    rows = {}
    for catalog in CATALOGS:
        for key, record in ledger(catalog).items():
            gate = record.get("gate", {})
            if gate.get("verdict") == verdict and gate.get("reason") != "unread":
                rows[f"{catalog}|{key}"] = {"id": f"{catalog}|{key}", "catalog": catalog, "lead": {"key": key, **record}, "source": "ledger"}
    mine = {r["id"] for name in GB23_JOBS for r in results(folder, name) if r["verdict"] == verdict and r["reason"] != "unread"}
    for item in gb23_items(folder):
        if item["id"] in mine:
            rows[item["id"]] = {**item, "source": "queue"}
    return list(rows.values())


def flipped_items(folder):
    """Rejected leads that the second judge lets in. They get a third vote."""
    flips = {r["id"] for r in results(folder, "audit-rejected") if r["verdict"] == "in"}
    path = Path(folder) / "items" / "audit-rejected.json"
    return [i for i in (json.loads(path.read_text()) if path.exists() else []) if i["id"] in flips]


def labelled_items(repeats):
    """The hand-labelled leads (leads/research/gate-labels.json), once per repeat."""
    data = json.loads((ROOT / "leads/research/gate-labels.json").read_text())
    ledgers = {c: ledger(c) for c in CATALOGS}
    rows = [{"catalog": c, "lead": {"key": key, **ledgers[c][key]}, "label": label, "split": split}
            for split in ("labels", "heldout") for c, leads in data[split].items() for key, label in leads.items()
            if label != "either" and key in ledgers[c]]
    return [{"id": f"{r['catalog']}|{r['lead']['key']}|r{n}", "repeat": n, **r} for n in range(repeats) for r in rows]


def use_local(ep):
    """Point the gate at the served model and nowhere else. It never has an OpenRouter key."""
    os.environ.pop("OPENROUTER_API_KEY", None)
    os.environ["GATE_LOCAL_MODELS"] = f"{ep['model']}={ep['base_url']}"
    os.environ.setdefault("LLM_TIMEOUT", "900")
    if not openrouter.local_url(ep["model"]):
        raise RuntimeError("refused: the model is not local")


def recorded_send(calls, extra=None, post=None):
    """openrouter.post that keeps every raw answer in `calls`."""
    def send(body):
        result = (post or openrouter.post)({**body, **(extra or {})})
        choice = result["choices"][0]
        message = choice["message"]
        # "continued" is the second request of a bounded answer (catalog_gate.bounded_think). The first one was cut by design.
        calls.append({"finish": choice.get("finish_reason"), "usage": result.get("usage"), "temperature": body.get("temperature"),
                      "continued": bool(body.get("continue_final_message")), "server_cap": "thinking_token_budget" in body, "content": message.get("content") or "",
                      "reasoning": message.get("reasoning_content") or message.get("reasoning")})
        return result
    return send


class GateJob(Job):
    model = MODEL
    fetchers = 8  # pages.Pages keeps the gap per host, so this is at most one request per host at a time.
    calls_per_item = 1.2

    def __init__(self, name, items, pages, folder, raw_folder, note="", sec_per_item=None, rate_source="not measured",
                 budget=BUDGET, temperature=None, thinking=True, extra_notes=True, hide_self=False, est_items=None):
        self.name, self._items, self.pages, self.note = name, items, pages, note
        # A variant of the production gate. The defaults are the production gate.
        self.budget = budget if thinking else None
        self.extra_body = {} if temperature is None else {"temperature": temperature}
        if not thinking:
            self.extra_body["chat_template_kwargs"] = {"enable_thinking": False}
        self.extra_notes, self.hide_self, self.est_items = extra_notes, hide_self, est_items
        self.folder, self.raw = Path(folder), Path(raw_folder)
        self.raw.mkdir(parents=True, exist_ok=True)
        self.sec_per_item, self.rate_source = sec_per_item, rate_source
        self.lock = threading.Lock()
        self.deferred = {}
        self._passed = None

    def items(self):
        return self._items()

    def passed(self, catalog):
        """Names of the leads that passed, so the judge does not list them twice (as gate_ledger does)."""
        with self.lock:
            if self._passed is None:
                self._passed = {c: [r.get("name", k) for k, r in merged_ledger(c).items() if r.get("gate", {}).get("verdict") == "in"]
                                for c in CATALOGS}
                for c in ("environments", *BACKFILL):
                    self._passed[c] = []
                # The first pass of each lead only. The gb23-vote* files repeat these leads, so they are not read.
                for name in (*GB23_JOBS, "env-gate", *BACKFILL_JOBS):
                    for row in results(self.folder, name):
                        if row.get("verdict") == "in":
                            self._passed[row["catalog"]].append(row["name"])
                self._passed = {c: list(dict.fromkeys(names)) for c, names in self._passed.items()}
            return self._passed[catalog][-LISTED_PASSED:]

    def add_passed(self, catalog, name):
        with self.lock:
            if name not in self._passed[catalog]:
                self._passed[catalog].append(name)

    def prepare(self, item):
        """Fetch the pages ahead of the model."""
        self.pages.start()
        catalog_gate.read_pages(item["lead"], self.pages.read)
        if self.pages.transient():
            self.deferred[item["id"]] = self.deferred.get(item["id"], 0) + 1
            if self.deferred[item["id"]] <= DEFERRALS:
                raise Deferred("a page failed for now")
        return item

    def configure(self):
        """Set the module settings that judge() reads. Jobs run one at a time, so all threads want the same values."""
        if self.budget:
            catalog_gate.THINK_TOKENS[MODEL] = self.budget
        else:
            catalog_gate.THINK_TOKENS.pop(MODEL, None)
        for catalog, note in EXTRA_NOTES.items():
            catalog_gate.EXTRA[catalog] = note if self.extra_notes else ""

    def verdict(self, item, ep):
        use_local(ep)
        self.configure()
        calls = []
        lead, catalog = item["lead"], item["catalog"]
        name = lead.get("name", lead["key"])

        def ask(listed):
            send = recorded_send(calls, self.extra_body)
            if not self.hide_self:
                return catalog_gate.gate_lead(catalog, lead, [ep["model"]], read=self.pages.read, send=send, listed=listed)
            pages = catalog_gate.read_pages(lead, self.pages.read)  # Scoring: the lead may be a listed entry by now.
            if not pages:
                return {"verdict": "out", "reason": "unread", "why": "No page of the lead loaded.", "judges": []}
            answer = catalog_gate.judge(ep["model"], catalog, lead, pages, send=send, hide_self=True)
            return {**answer, "judges": [answer]}

        try:
            out = ask([] if self.hide_self else [n for n in self.passed(catalog) if n != name])
        except RuntimeError as error:
            if "context length" not in str(error):
                raise
            out = ask([])
        return out, calls

    def run(self, item, ep):
        out, calls = self.verdict(item, ep)
        lead, catalog = item["lead"], item["catalog"]
        with self.lock:
            with open(self.raw / f"{self.name}.jsonl", "a") as f:
                f.write(json.dumps({"id": item["id"], "calls": calls}) + "\n")
        name = lead.get("name", lead["key"])
        if out["verdict"] == "in" and self.name in (*GB23_JOBS, "env-gate", *BACKFILL_JOBS):
            self.add_passed(catalog, name)
        judge = out["judges"][-1] if out["judges"] else {}
        think_cut = sum(c["continued"] for c in calls)
        tags = {k: item[k] for k in ("label", "split", "repeat", "source") if k in item}
        return {**tags, "catalog": catalog, "key": lead["key"], "name": name, "verdict": out["verdict"], "reason": out["reason"],
                "why": out["why"], "quote": out.get("quote", ""), "reputable": judge.get("reputable"), "attempts": judge.get("attempts", 0),
                "calls": len(calls), "think_cut": think_cut, "cut": sum(c["finish"] == "length" for c in calls) - think_cut,
                "think_tokens": self.budget, "think_cap": "none" if not (self.budget and calls) else "server" if any(c.get("server_cap") for c in calls) else "client", "code": CODE,
                "output_tokens": sum((c["usage"] or {}).get("completion_tokens", 0) for c in calls)}
