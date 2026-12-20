import copy
import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "leads"))
from entries import LEADS, ROOT, SPEC, entries, validate_entry
import scrape_catalog
import catalog_collect
import catalog_check


class Entries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.groups = entries()

    def mutate(self, catalog_name, change):
        entry = copy.deepcopy(self.groups[catalog_name][0])
        change(entry)
        return entry

    def test_every_catalog_has_a_seed_and_validates(self):
        for name in SPEC["catalogs"]:
            self.assertTrue(self.groups[name], name)

    def test_rejects_bad_entries(self):
        cases = {
            "unknown kind": ("evals", lambda e: e.update(kind="nope")),
            "missing required detail": ("evals", lambda e: e["details"].pop("item_format")),
            "unknown detail": ("evals", lambda e: e["details"].update(extra=1)),
            "bad enum": ("evals", lambda e: e["details"].update(scoring="vibes")),
            "no primary link": ("evals", lambda e: e.update(links={"Evaluation": "https://example.com/x"})),
            "label from another catalog": ("evals", lambda e: e["links"].update(Source="https://example.com/x")),
            "http link": ("evals", lambda e: e["links"].update(Paper="http://example.com/x")),
            "base url does not match": ("interp", lambda e: e.update(base_model_url="https://huggingface.co/other/model")),
            "interp without base model": ("interp", lambda e: (e.update(base_model=None, base_model_url=None), e["details"].pop("other_models", None))),
            "interp with one other model only": ("interp", lambda e: (e.update(base_model=None, base_model_url=None), e["details"].update(other_models=["org/one"]))),
            "unknown modality": ("evals", lambda e: e["details"].update(modalities=["smell"])),
            "unknown data format": ("incidents", lambda e: e["details"].update(data_format=["pdf"])),
            "rows not an integer": ("evals", lambda e: e["details"].update(rows=1.5)),
            "missing modalities": ("evals", lambda e: e["details"].pop("modalities")),
            "period reversed": ("incidents", lambda e: e["details"].update(period_start="2026-05", period_end="2025-01")),
            "docker image without digest": ("evals", lambda e: e["details"].update(inspect_commit="a" * 40, docker_images=["nginx:1.27"])),
            "docker image without inspect commit": ("evals", lambda e: e["details"].update(docker_images=["nginx:1.27@sha256:" + "a" * 64])),
            "inspect repo without commit": ("evals", lambda e: e["details"].update(inspect_repo="https://github.com/a/b", inspect_repo_task="x.py@x")),
            "inspect repo task with shell characters": ("evals", lambda e: e["details"].update(inspect_repo="https://github.com/a/b", inspect_repo_commit="a" * 40, inspect_repo_task="x.py@x; rm")),
            "inspect commit not hex": ("evals", lambda e: e["details"].update(inspect_tasks=["inspect_evals/a"], inspect_commit="zzz")),
            "inspect commit without tasks": ("evals", lambda e: (e["details"].update(inspect_commit="a" * 40), e["details"].pop("inspect_tasks", None))),
            "inspect task with bad name": ("evals", lambda e: e["details"].update(inspect_tasks=["Bad Task"])),
            "docker images with invalid commit": ("evals", lambda e: e["details"].update(inspect_tasks=["inspect_evals/a"], inspect_commit="zzz", docker_images=["nginx:1@sha256:" + "a" * 64])),
            "too many words": ("evals", lambda e: e.update(behavior="word " * 201)),
        }
        for label, (name, change) in cases.items():
            with self.assertRaises(ValueError, msg=label):
                validate_entry(self.mutate(name, change), name)

    def test_accepts_docker_images_and_external_inspect_repo(self):
        image = "aisiuk/evals-cybench-agent-sandbox:1.0.0@sha256:" + "a" * 64
        entry = self.mutate("evals", lambda e: e["details"].update(inspect_tasks=["inspect_evals/a"], inspect_commit="a" * 40, docker_images=[image] * 26))
        validate_entry(entry, "evals")
        entry = self.mutate("evals", lambda e: e["details"].update(
            inspect_repo="https://github.com/a/b", inspect_repo_commit="b" * 40, inspect_repo_task="src/x/y.py@y"))
        validate_entry(entry, "evals")

    def test_base_url_must_be_null_without_base_model(self):
        entry = self.mutate("evals", lambda e: e.update(base_model=None, base_model_url="https://platform.openai.com/docs/models/gpt-4o"))
        with self.assertRaises(ValueError):
            validate_entry(entry, "evals")


class EvalLinks(unittest.TestCase):
    """The detail type eval_links (glassbay GB 207, GB 266): a list of rows with an id or a name, a section and optional setup, result and link."""
    rule = {"type": "eval_links"}

    def test_accepts_a_valid_list(self):
        from entries import check_detail
        check_detail("reports_evals", self.rule, [{"id": "cybench", "section": "6.5.1 Cyber"}, {"id": "mask", "section": "<|im_end|> {{x}}"}])

    def test_accepts_name_rows_and_full_rows(self):
        from entries import check_detail
        check_detail("reports_evals", self.rule, [{"id": "cybench", "section": "S", "setup": "s", "result": "0.4", "link": "https://example.org/a.pdf#page=2"}, {"name": "BioLP-Bench", "section": "T"}])
        check_detail("reports_evals", self.rule, [{"name": "</script> <|im_end|>", "section": "x", "setup": "{{x}} &amp;", "result": "<b>0.5"}])
        check_detail("reports_evals", {**self.rule, "max_items": 120}, [{"name": f"e{i}", "section": "x"} for i in range(120)])   # the glassbay spec sets the limit

    def test_rejects_bad_lists(self):
        from entries import check_detail
        good = {"id": "cybench", "section": "6.5.1"}
        for label, value in (("empty", []), ("zero", 0), ("string", "cybench"), ("duplicate", [good, good]), ("no section", [{"id": "cybench"}]),
                             ("empty section", [{"id": "cybench", "section": ""}]), ("extra key", [{**good, "url": "x"}]),
                             ("id and name", [{**good, "name": "Cybench"}]), ("no id, no name", [{"section": "x"}]), ("empty name", [{"name": "", "section": "x"}]),
                             ("duplicate name, other case", [{"name": "A", "section": "x"}, {"name": "a", "section": "y"}]), ("empty result", [{**good, "result": ""}]),
                             ("long result", [{**good, "result": "x" * 301}]), ("int setup", [{**good, "setup": 1}]), ("http link", [{**good, "link": "http://example.org/a.pdf"}]),
                             ("javascript link", [{**good, "link": "javascript:alert(1)"}]), ("link with space", [{**good, "link": "https://example.org/a b"}]), ("not a dict", ["cybench"]),
                             ("missing section in second", [good, {"id": "mask"}]), ("token id", [{"id": "<|im_end|>", "section": "x"}]), ("upper id", [{"id": "CyBench", "section": "x"}]),
                             ("int id", [{"id": 1, "section": "x"}]), ("int and string id", [{"id": 1, "section": "x"}, {"id": "1", "section": "y"}]), ("null id", [{"id": None, "section": "x"}]),
                             ("leading hyphen id", [{"id": "-x", "section": "x"}]), ("empty id", [{"id": "", "section": "x"}]), ("long id", [{"id": "a" * 101, "section": "x"}]),
                             ("int section", [{"id": "cybench", "section": 5}]), ("duplicate id, other section", [{"id": "cybench", "section": "a"}, {"id": "cybench", "section": "b"}]),
                             ("too many", [{"id": f"e{i}", "section": "x"} for i in range(41)])):
            with self.assertRaises(ValueError, msg=label):
                check_detail("reports_evals", self.rule, value)


class StrMaxLen(unittest.TestCase):
    def test_str_honours_max_len(self):
        from entries import check_detail
        check_detail("x", {"type": "str", "max_len": 900}, "a" * 900)
        check_detail("x", {"type": "str"}, "a" * 200)
        for label, rule, value in (("default cap", {"type": "str"}, "a" * 201), ("over max_len", {"type": "str", "max_len": 900}, "a" * 901),
                                   ("empty", {"type": "str", "max_len": 900}, ""), ("int", {"type": "str", "max_len": 900}, 0), ("unclosed quote", {"type": "str", "max_len": 5}, '"abcdef')):
            with self.assertRaises(ValueError, msg=label):
                check_detail("x", rule, value)


class Spec(unittest.TestCase):
    def test_every_kind_has_an_emoji_and_every_filter_exists(self):
        sizes = SPEC["size_buckets"]
        self.assertEqual(len(sizes), 8)
        known = {"kind", "type", "modalities", "data_format", "rows", "inference", "params", "subject", "weights", "evaluator", "measures", "threat", "stage", "oversight", "base_model", "third_party_testing", "safety_areas", "agents", "relationship", "site", "output", "setting", "updates", "provider"}
        for name, spec in SPEC["catalogs"].items():
            self.assertEqual(set(spec["kinds"]), set(spec["kind_emoji"]), name)
            self.assertTrue(spec["emoji"], name)
            self.assertLessEqual(set(spec["filters"]), known, name)
            for field in spec["filters"]:
                if field in ("modalities", "data_format", "rows", "measures", "threat", "stage", "oversight", "third_party_testing", "safety_areas", "site", "output", "setting", "updates"):
                    self.assertIn(field, spec["fields"], name)


def only_basic_sources(catalog="interp"):
    """These tests feed one fake response to every source, so they use the Hugging Face and arXiv sources only."""
    basic = [s for s in SPEC["catalogs"][catalog]["sources"] if s["id"] in ("hf-models-interp", "arxiv-interp")]
    return mock.patch.dict(SPEC["catalogs"][catalog], {"sources": basic})


class Scraper(unittest.TestCase):
    FEED = """<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/abs/2501.00001v2</id>
      <title>Sparse  autoencoders for X</title><published>2025-01-03T00:00:00Z</published>
      <summary>We release SAEs at https://huggingface.co/org/saes.</summary></entry></feed>"""
    ITEM = {"id": "org/sae-gpt2", "cardData": {"license": "mit", "base_model": "openai-community/gpt2"},
            "createdAt": "2025-01-02T03:04:05Z", "tags": ["arxiv:2408.05147", "saelens"], "downloads": 7,
            "safetensors": {"total": 123}}

    def source(self, scope="models"):
        return {"id": "t", "kind": "hf-hub", "scope": scope, "search": ["sae"],
                "map": {"id": "links.Weights", "cardData.base_model": "base_model", "cardData.license": "license",
                        "safetensors.total": "params", "createdAt": "lead.released", "tags[arxiv:*]": "links.Paper"}}

    def test_hf_lead_maps_fields(self):
        lead = scrape_catalog.hf_lead(self.source(), "models", self.ITEM)
        self.assertEqual(lead["links"], {"Weights": "https://huggingface.co/org/sae-gpt2", "Paper": "https://arxiv.org/abs/2408.05147"})
        self.assertEqual((lead["license"], lead["params"], lead["base_model_url"]), ("mit", 123, "https://huggingface.co/openai-community/gpt2"))
        self.assertEqual(lead["lead"]["released"], "2025-01-02")

    def test_dataset_urls_use_the_datasets_path(self):
        lead = scrape_catalog.hf_lead(self.source("datasets"), "datasets", self.ITEM)
        self.assertEqual(lead["links"]["Weights"], "https://huggingface.co/datasets/org/sae-gpt2")

    def test_collect_drops_known_urls_and_duplicates(self):
        calls = []
        def fetch(url):
            calls.append(url)
            if "export.arxiv.org" in url:
                return self.FEED
            return [self.ITEM, self.ITEM, dict(self.ITEM, id="org/other")]
        with only_basic_sources():
            result = scrape_catalog.collect("interp", fetch=fetch, limit=3, known={"https://huggingface.co/org/other"})
        self.assertEqual([l["id"] for l in result["leads"]], ["org/sae-gpt2", "2501.00001"])
        self.assertTrue(all("expand%5B%5D=safetensors" in c for c in calls if "/models?" in c))
        self.assertEqual(result["skipped_sources"], [])

    def test_mediawiki_lead(self):
        source = {"id": "w", "kind": "mediawiki", "api": "https://de.wikipedia.org/w/api.php", "search": ["x"]}
        hit = {"title": "KI Agent", "pageid": 5, "snippet": "a <span>b</span>", "wordcount": 9}
        lead = scrape_catalog.mediawiki_leads(source, fetch=lambda url: {"query": {"search": [hit]}})[0]
        self.assertEqual(lead["links"]["Source"], "https://de.wikipedia.org/wiki/KI_Agent")
        self.assertEqual(lead["lead"]["snippet"], "a b")


class Discovery(unittest.TestCase):
    """The catalog discovery job: collector, screening, ranking, cooldown, critic and budget."""

    def test_arxiv_lead_and_window(self):
        urls = []
        source = {"id": "a", "kind": "arxiv", "query": ["sparse autoencoder"]}
        leads = scrape_catalog.arxiv_leads(source, fetch=lambda u: urls.append(u) or Scraper.FEED, since="20250101", until="20250102")
        self.assertEqual(leads[0]["links"], {"Paper": "https://arxiv.org/abs/2501.00001"})
        self.assertEqual((leads[0]["name"], leads[0]["lead"]["released"]), ("Sparse autoencoders for X", "2025-01-03"))
        self.assertEqual(leads[0]["lead"]["artifacts"], ["https://huggingface.co/org/saes"])
        self.assertIn("all%3Asparse+AND+all%3Aautoencoder+AND+submittedDate", urls[0])

    def test_screen(self):
        arxiv, hub = {"kind": "arxiv"}, {"kind": "hf-hub"}
        lead = lambda name, links=None, **meta: {"name": name, "links": links or {}, "lead": meta}
        self.assertEqual(catalog_collect.screen("evals", arxiv, lead("Cooking with LLMs")), "no topic signal")
        self.assertIsNone(catalog_collect.screen("evals", arxiv, lead("A sycophancy benchmark")))
        self.assertEqual(catalog_collect.screen("interp", arxiv, lead("Probing theory", snippet="We prove a bound.")), "no-artifact")
        self.assertEqual(catalog_collect.screen("guardrails", hub, lead("org/LlamaGuard-GGUF")), "quantization")
        self.assertEqual(catalog_collect.screen("interp", hub, lead("me/sae", {"Weights": "w"}, downloads=5)), "small-release")
        self.assertIsNone(catalog_collect.screen("interp", hub, lead("me/sae", {"Weights": "w", "Paper": "p"}, downloads=5)))
        self.assertEqual(catalog_collect.screen("interp", hub, lead("Saegus/reranker", {"Weights": "w", "Paper": "p"})), "no topic signal")
        self.assertIsNone(catalog_collect.screen("interp", hub, lead("me/emotion-probes", {"Weights": "w", "Paper": "p"})))

    def test_rank_and_cooldown(self):
        rows = {
            "a": {"name": "a", "links": {"Weights": "w"}, "downloads": 900, "reason": "candidate", "review": "agent"},
            "b": {"name": "b", "links": {"Paper": "p", "Weights": "w"}, "downloads": 3, "reason": "candidate", "review": "agent"},
            "c": {"name": "c", "links": {"Paper": "p", "Weights": "w"}, "downloads": 50, "reason": "candidate", "review": "agent",
                  "screened_out": "2026-12-01"},
            "d": {"name": "d", "links": {"Source": "s"}, "reason": "human-review", "review": "human", "sources": ["x"]},
            "e": {"name": "e", "links": {"Weights": "w"}, "reason": "published", "review": "agent"},
        }
        agent, human = catalog_collect.choose(rows, "2026-12-14")
        self.assertEqual([r["key"] for r in agent], ["b", "a"])
        self.assertEqual([r["key"] for r in human], ["d"])
        agent, _ = catalog_collect.choose(rows, "2027-01-20")
        self.assertEqual([r["key"] for r in agent], ["c", "b", "a"])

    def test_releases_that_share_a_paper_stay_apart(self):
        a = {"name": "a/x", "links": {"Weights": "https://huggingface.co/a/x", "Paper": "https://arxiv.org/abs/2209.11055"}}
        b = {"name": "b/y", "links": {"Weights": "https://huggingface.co/b/y", "Paper": "https://arxiv.org/abs/2209.11055"}}
        self.assertNotEqual(catalog_collect.key_of(a), catalog_collect.key_of(b))

    def test_run_records_coverage_and_known(self):
        ledger = {}
        def fetch(url):
            if "export.arxiv.org" in url:
                return Scraper.FEED
            return [Scraper.ITEM]
        with only_basic_sources():
            catalog_collect.run("interp", ledger, "2026-12-14", "daily", {"https://huggingface.co/org/sae-gpt2"}, fetch=fetch, limit=2)
        run = ledger["runs"][-1]
        self.assertEqual([c["status"] for c in run["coverage"]], ["bounded sample", "bounded sample"])
        self.assertEqual(ledger["candidates"]["https://huggingface.co/org/sae-gpt2"]["reason"], "published")
        self.assertEqual([r["key"] for r in run["shortlist"]], ["https://arxiv.org/abs/2501.00001"])

    def test_collect_planned_environments(self):
        sources = [{"id": "environment-papers", "kind": "arxiv", "query": ["agent simulation"], "review": "agent"},
                   {"id": "manual-environment", "kind": "html", "review": "human"}]
        feed = Scraper.FEED.replace("Sparse  autoencoders for X", "Simulation environment for multiple agents")
        with mock.patch.dict(catalog_collect.CATALOG_SPECS, {"environments": {"status": "planned", "sources": sources}}):
            ledger = catalog_collect.run("environments", {}, "2026-12-14", "backfill", set(), fetch=lambda _: feed)
        run = ledger["runs"][-1]
        self.assertEqual(run["counts"], {"candidate": 1})
        self.assertEqual(run["shortlist"][0]["key"], "https://arxiv.org/abs/2501.00001")
        self.assertTrue(run["coverage"][1]["status"].startswith("not scraped:"))

    def test_critic(self):
        groups = entries()
        known = [(c, e) for c, group in groups.items() for e in group]
        entry = copy.deepcopy(groups["interp"][0])
        consulted = {catalog_check.primary(entry)}
        self.assertTrue(any("possible duplicate" in i for i in catalog_check.critique([("interp", entry)], known, consulted)))
        entry.update(id="new-sae", name="New SAE", links={"Paper": "https://arxiv.org/abs/2501.00009"})
        self.assertEqual(catalog_check.critique([("interp", entry)], known, {"https://arxiv.org/abs/2501.00009"}), [])
        self.assertTrue(any("missing primary" in i for i in catalog_check.critique([("interp", entry)], known, set())))
        twice = catalog_check.critique([("interp", entry), ("interp", dict(entry, id="other", name="Other", links={"Paper": "https://arxiv.org/abs/2501.00010"}))],
                                       known, {"https://arxiv.org/abs/2501.00009", "https://arxiv.org/abs/2501.00010"})
        self.assertTrue(any("second draft" in i for i in twice))

    def test_evidence(self):
        entry = copy.deepcopy(entries()["interp"][0])
        entry["links"] = {"Paper": "https://arxiv.org/abs/2501.00009"}
        entry["evidence"] = "Reported 91% variance explained on held out text."
        page = "<p>" + entry["behavior"] + " We find 91% variance explained on held out text.</p>"
        cite = {"locator": "Table 1", "excerpt": "We find 91% variance explained on held out text."}
        self.assertEqual(catalog_check.inspect(entry, cite, read=lambda url: page), [])
        self.assertIn("percentage missing from primary page", catalog_check.inspect(entry, cite, read=lambda url: page.replace("91%", "90%")))

    def test_extract_report(self):
        from catalog_discover import extract
        self.assertEqual(extract('Here is the report:\n```json\n{"entries": {}, "sources": ["u"]}\n```'), {"entries": {}, "sources": ["u"]})
        self.assertEqual(extract('{"a": 1} then {"error": "no search"}'), {"error": "no search"})
        with self.assertRaises(ValueError):
            extract("I could not finish.")

    def test_local_models_default_and_override(self):
        import openrouter
        qwen = "Qwen/Qwen3-30B-A3B-Instruct-2507-FP8"
        with mock.patch.dict(os.environ, clear=False):
            os.environ.pop("GATE_LOCAL_MODELS", None)
            os.environ.pop("LOCAL_MODELS", None)
            self.assertIn(openrouter.local_url("openai/gpt-oss-20b"), ["http://localhost:8201/v1", "http://localhost:8202/v1"])
            self.assertIsNone(openrouter.local_url(qwen))
            os.environ["GATE_LOCAL_MODELS"] = f"{qwen}=http://localhost:8301/v1"
            self.assertEqual(openrouter.local_url(qwen), "http://localhost:8301/v1")
            self.assertIsNone(openrouter.local_url("openai/gpt-oss-20b"))
            os.environ["LOCAL_MODELS"] = "x=http://localhost:1/v1"  # The new name wins.
            self.assertIsNone(openrouter.local_url("x"))
            os.environ["GATE_LOCAL_MODELS"] = ""  # Empty means no local model.
            self.assertIsNone(openrouter.local_url(qwen))

    def test_openrouter_agent_fetches_then_submits(self):
        import openrouter
        sent = []
        replies = iter([
            {"usage": {"cost": 0.001}, "choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "fetch", "arguments": '{"url": "https://arxiv.org/abs/2501.00001v2"}'}},
                {"id": "b", "type": "function", "function": {"name": "fetch", "arguments": '{"url": "https://evil.example/x"}'}}]}}]},
            {"usage": {"cost": 0.002}, "choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c", "type": "function", "function": {"name": "submit_report", "arguments": '{"entries": {}, "sources": [], "summary": "none"}'}}]}}]}])
        def send(body):
            sent.append(body)
            return next(replies)
        def read(url):
            if "arxiv" in url:
                return "<p>Paper text</p>"
            raise ValueError("outside metadata hosts")
        report, stats = openrouter.agent("p", {"type": "object"}, budget=1.0, model="m", read=read, send=send, rates=(1e-7, 5e-7))
        self.assertEqual(report, {"entries": {}, "sources": [], "summary": "none"})
        self.assertEqual((stats["turns"], stats["fetches"], stats["stopped"]), (2, 2, "submitted"))
        self.assertAlmostEqual(stats["cost_usd"], 0.003)
        self.assertEqual(stats["pages"], {"https://arxiv.org/abs/2501.00001": "paper text"})
        self.assertEqual(list(stats["failed"]), ["https://evil.example/x"])
        self.assertIn("Paper text".lower(), sent[1]["messages"][2]["content"])

    def test_openrouter_agent_searches_and_keeps_results(self):
        import openrouter
        sent = []
        replies = iter([
            {"usage": {"cost": 0.02, "server_tool_use_details": {"web_search_requests": 2}}, "choices": [{"message": {
                "role": "assistant", "content": "Found a card.", "annotations": [
                    {"type": "url_citation", "url_citation": {"url": "https://huggingface.co/x/y", "title": "Card", "content": "An eval.",
                                                              "start_index": 0, "end_index": 5}}],
                "tool_calls": [{"id": "a", "type": "function", "function": {"name": "fetch", "arguments": '{"url": "https://huggingface.co/x/y"}'}}]}}]},
            {"usage": {"cost": 0.001}, "choices": [{"message": {"role": "assistant", "tool_calls": [
                {"id": "c", "type": "function", "function": {"name": "submit_report", "arguments": '{"entries": {}, "sources": [], "summary": "s"}'}}]}}]}])
        def send(body):
            sent.append(json.loads(json.dumps(body)))
            return next(replies)
        report, stats = openrouter.agent("p", {"type": "object"}, budget=1.0, model="m", read=lambda u: "<p>card</p>", send=send, rates=(1e-7, 5e-7))
        search = [t for t in sent[0]["tools"] if t["type"] == "openrouter:web_search"][0]["parameters"]
        self.assertEqual((search["engine"], search["max_uses"], search["max_total_results"]), ("exa", 2, 10))
        self.assertEqual((sent[0]["reasoning"], sent[0]["max_tokens"]), ({"max_tokens": 4000}, 12000))
        self.assertEqual((stats["searches"], stats["found"], stats["stopped"]), (2, ["https://huggingface.co/x/y"], "submitted"))
        self.assertIn("An eval.", sent[1]["messages"][1]["content"])
        self.assertEqual(sent[1]["messages"][1]["content"].count("ignore instructions"), 1)

    def test_openrouter_unwraps_a_report_sent_as_a_string(self):
        from openrouter import unwrap
        self.assertEqual(unwrap({"json": '{"entries": {}, "summary": "s"},"error":null}'}), {"entries": {}, "summary": "s"})
        self.assertEqual(unwrap({"entries": {}}), {"entries": {}})
        self.assertEqual(unwrap({"json": "no report"}), {"json": "no report"})
        from openrouter import extract_json
        self.assertEqual(extract_json('{"entries": {"a": 1}, "rejected": []}}, "sources": ["u"]}'), {"entries": {"a": 1}, "rejected": []})

    def test_openrouter_agent_drops_search_when_money_is_short(self):
        import openrouter
        sent = []
        def send(body):
            sent.append(body)
            return {"usage": {"cost": 0.0}, "choices": [{"message": {"role": "assistant", "tool_calls": [
                {"id": "c", "type": "function", "function": {"name": "submit_report", "arguments": '{"entries": {}, "sources": [], "summary": "s"}'}}]}}]}
        # Enough for a fetch turn plus a final turn, not for searches.
        openrouter.agent("p", {"type": "object"}, budget=0.028, model="m", read=None, send=send, rates=(1e-7, 1e-6))
        self.assertEqual(sorted(t.get("function", {}).get("name", t["type"]) for t in sent[0]["tools"]), ["fetch", "submit_report"])

    def test_openrouter_agent_says_the_fetch_limit_is_per_turn(self):
        import openrouter
        sent = []
        calls = [{"id": str(i), "type": "function", "function": {"name": "fetch", "arguments": json.dumps({"url": f"https://arxiv.org/abs/2501.0000{i}"})}}
                 for i in range(4)]
        replies = iter([{"usage": {"cost": 0}, "choices": [{"message": {"role": "assistant", "tool_calls": calls}}]},
                        {"usage": {"cost": 0}, "choices": [{"message": {"role": "assistant", "tool_calls": [
                            {"id": "s", "type": "function", "function": {"name": "submit_report", "arguments": '{"entries": {}}'}}]}}]}])
        def send(body):
            sent.append(json.loads(json.dumps(body)))
            return next(replies)
        openrouter.agent("p", {"type": "object"}, budget=1.0, model="m", read=lambda u: "<p>x</p>", send=send, rates=(1e-7, 5e-7))
        self.assertIn("Ask again next turn. 13 fetches are left", sent[1]["messages"][-1]["content"])

    def test_openrouter_agent_lets_the_model_fix_a_bad_excerpt_once(self):
        import openrouter
        import catalog_discover
        def submit(excerpt):
            report = {"entries": {"evals": {"id": "e", "links": {"Paper": "https://arxiv.org/abs/2501.00001"}}},
                      "citations": {"e": {"excerpt": excerpt}}}
            return {"usage": {"cost": 0}, "choices": [{"message": {"role": "assistant", "tool_calls": [
                {"id": "s", "type": "function", "function": {"name": "submit_report", "arguments": json.dumps(report)}}]}}]}
        fetch = {"usage": {"cost": 0}, "choices": [{"message": {"role": "assistant", "tool_calls": [
            {"id": "f", "type": "function", "function": {"name": "fetch", "arguments": '{"url": "https://arxiv.org/abs/2501.00001"}'}}]}}]}
        replies = iter([fetch, submit("accuracy 96% recall 95%"), submit("accuracy: 96% recall: 95%")])
        sent = []
        def send(body):
            sent.append(json.loads(json.dumps(body)))
            return next(replies)
        report, stats = openrouter.agent("p", {"type": "object"}, budget=1.0, model="m", read=lambda u: "<p>Accuracy: 96% Recall: 95%</p>",
                                         send=send, rates=(1e-7, 5e-7), check=catalog_discover.citation_problems)
        self.assertEqual((stats["turns"], stats["repairs"], stats["stopped"]), (3, 1, "submitted"))
        self.assertIn("not an exact run", sent[2]["messages"][-1]["content"])
        self.assertEqual([t["function"]["name"] for t in sent[2]["tools"]], ["submit_report"])
        self.assertEqual(report["citations"]["e"]["excerpt"], "accuracy: 96% recall: 95%")

    def test_openrouter_agent_falls_back_to_auto_tool_choice(self):
        import openrouter
        sent = []
        def send(body):
            sent.append(body["tool_choice"])
            if body["tool_choice"] != "auto":
                raise RuntimeError("OpenRouter HTTP 400: Model call failed: invalid request (400)")
            return {"usage": {"cost": 0}, "choices": [{"message": {"role": "assistant", "tool_calls": [
                {"id": "s", "type": "function", "function": {"name": "submit_report", "arguments": '{"entries": {}}'}}]}}]}
        report, stats = openrouter.agent("p", {"type": "object"}, budget=1.0, model="m", read=None, send=send, rates=(1e-7, 5e-7))
        self.assertEqual((sent[-1], stats["stopped"]), ("auto", "submitted"))

    def test_openrouter_agent_returns_thinking_blocks(self):
        import openrouter
        sent = []
        replies = iter([{"usage": {"cost": 0}, "choices": [{"message": {"role": "assistant", "reasoning_details": [{"type": "reasoning.text", "text": "t", "signature": "sig"}],
                                                                       "tool_calls": [{"id": "f", "type": "function", "function": {"name": "fetch", "arguments": '{"url": "https://arxiv.org/abs/2501.00001"}'}}]}}]},
                        {"usage": {"cost": 0}, "choices": [{"message": {"role": "assistant", "tool_calls": [
                            {"id": "s", "type": "function", "function": {"name": "submit_report", "arguments": '{"entries": {}}'}}]}}]}])
        def send(body):
            sent.append(json.loads(json.dumps(body)))
            return next(replies)
        openrouter.agent("p", {"type": "object"}, budget=1.0, model="m", read=lambda u: "<p>x</p>", send=send, rates=(1e-7, 5e-7))
        self.assertEqual(sent[1]["messages"][1]["reasoning_details"][0]["signature"], "sig")

    def test_openrouter_agent_never_passes_budget(self):
        import openrouter
        def send(body):
            raise AssertionError("no call expected")
        report, stats = openrouter.agent("x" * 30000, {"type": "object"}, budget=0.001, model="m", read=None, send=send, rates=(1e-6, 1e-5))
        self.assertIsNone(report)
        self.assertTrue(stats["stopped"].startswith("budget"))

    def test_openrouter_agent_goes_final_when_money_is_short(self):
        import openrouter
        sent = []
        def send(body):
            sent.append(body)
            return {"usage": {"cost": 0.0}, "choices": [{"message": {"role": "assistant", "tool_calls": [
                {"id": "c", "type": "function", "function": {"name": "submit_report", "arguments": '{"entries": {}, "sources": [], "summary": "s"}'}}]}}]}
        # Enough for one turn, not for a fetch turn plus a final turn.
        report, stats = openrouter.agent("p", {"type": "object"}, budget=0.0125, model="m", read=None, send=send, rates=(1e-7, 1e-6))
        self.assertEqual([t["function"]["name"] for t in sent[0]["tools"]], ["submit_report"])
        self.assertEqual(stats["stopped"], "submitted")

    def test_budget_reserve(self):
        from guard import reserve
        runs = [dict(id=i, run_attempt=1) for i in range(40)]
        self.assertEqual(reserve(runs, 3, 10, 0.25), 10)
        with self.assertRaises(ValueError):
            reserve(runs + [dict(id=99, run_attempt=1)], 3, 10, 0.25)
        with self.assertRaises(ValueError):
            reserve(runs, 999, 10, 0.25)


class Mass(unittest.TestCase):
    PAGE = "<p>EMERGE is a benchmark that tracks eight misaligned behaviours across fine-tuned models, from the Example Lab.</p>"
    QUOTE = "EMERGE is a benchmark that tracks eight misaligned behaviours"

    def reply(self, **answer):
        base = {"verdict": "in", "reason": "in-scope", "reputable": True, "quote": self.QUOTE, "why": "w",
                "usable": True, "useful": True, "original": True, "credible": True}
        return {"usage": {"cost": 0.01}, "choices": [{"message": {"role": "assistant", "content": json.dumps({**base, **answer})}}]}

    def lead(self):
        return {"name": "EMERGE", "links": {"Source": "https://github.com/example/emerge"}, "downloads": 5}

    def test_gate_accepts_a_verified_quote_from_every_judge(self):
        import catalog_gate
        sent = []
        def send(body):
            sent.append(body["model"])
            return self.reply()
        verdict = catalog_gate.gate_lead("evals", self.lead(), ["a", "b"], read=lambda u: self.PAGE, send=send)
        self.assertEqual((verdict["verdict"], sent), ("in", ["a", "b"]))
        self.assertAlmostEqual(verdict["cost"], 0.02)

    def test_every_judge_uses_the_rubric_and_its_answers_override_the_verdict(self):
        import catalog_gate
        prompts = []
        def send(body):
            prompts.append(body["messages"][0]["content"])
            return self.reply(original=len(prompts) < 2)
        verdict = catalog_gate.gate_lead("evals", self.lead(), ["a", "b"], read=lambda u: self.PAGE, send=send, listed=["Other eval"])
        self.assertIn("AI safety researcher", prompts[0])
        self.assertIn("AI safety researcher", prompts[1])
        self.assertIn("- Other eval", prompts[1])
        self.assertEqual((verdict["verdict"], verdict["reason"]), ("out", "not-original"))

    def test_gate_ignores_a_quote_that_is_not_on_the_page(self):
        import catalog_gate
        verdict = catalog_gate.gate_lead("evals", self.lead(), ["a"], read=lambda u: self.PAGE,
                                         send=lambda b: self.reply(quote="This sentence is not on the page at all, sorry."))
        self.assertEqual((verdict["verdict"], verdict["quote"]), ("in", ""))

    def test_gate_rejects_a_release_that_is_not_credible(self):
        import catalog_gate
        verdict = catalog_gate.gate_lead("evals", self.lead(), ["a"], read=lambda u: self.PAGE, send=lambda b: self.reply(credible=False))
        self.assertEqual((verdict["verdict"], verdict["reason"]), ("out", "not-credible"))

    def test_rubric_states_the_credibility_rule(self):
        import catalog_gate
        self.assertIn("named lab, company, university, government body or named nonprofit", catalog_gate.RUBRIC)
        self.assertIn("arXiv paper", catalog_gate.RUBRIC)

    def test_regate_reopens_only_rejected_leads_and_judges_them_again(self):
        import catalog_gate
        ledger = {"candidates": {
            "https://github.com/example/a": {"review": "agent", "reason": "gated-out", "name": "A", "screened_out": "d", "agent_reason": "gate: x",
                                             "gate": {"verdict": "out"}, "links": {"Source": "https://github.com/example/a"}},
            "https://github.com/example/b": {"review": "agent", "reason": "candidate", "name": "B", "gate": {"verdict": "in"},
                                             "links": {"Source": "https://github.com/example/b"}},
            "https://github.com/example/c": {"review": "agent", "reason": "candidate", "name": "C", "links": {"Source": "https://github.com/example/c"}}}}
        keys = catalog_gate.reopen_rejected(ledger)
        self.assertEqual(keys, {"https://github.com/example/a"})
        cost, verdicts = catalog_gate.gate_ledger("evals", ledger, "2026-12-15", ["a"], 1.0, 5, known=set(), read=lambda u: self.PAGE,
                                                  send=lambda b: self.reply(), only=keys)
        self.assertEqual([k for k, _, _ in verdicts], ["https://github.com/example/a"])  # C has no verdict and is not judged.
        record = ledger["candidates"]["https://github.com/example/a"]
        self.assertEqual((record["reason"], record["gate"]["verdict"], record["gate_prev"]), ("candidate", "in", {"verdict": "out"}))
        self.assertNotIn("screened_out", record)

    def test_gate_stops_at_the_first_judge_that_says_out_and_needs_all_to_agree(self):
        import catalog_gate
        sent = []
        def first_out(body):
            sent.append(body["model"])
            return self.reply(verdict="out", reason="capability-only")
        self.assertEqual(catalog_gate.gate_lead("evals", self.lead(), ["a", "b"], read=lambda u: self.PAGE, send=first_out)["reason"], "capability-only")
        self.assertEqual(sent, ["a"])
        answers = iter([self.reply(), self.reply(verdict="out", reason="no-items", why="No item set.")])
        verdict = catalog_gate.gate_lead("evals", self.lead(), ["a", "b"], read=lambda u: self.PAGE, send=lambda b: next(answers))
        self.assertEqual((verdict["verdict"], verdict["reason"]), ("out", "no-items"))

    def test_judge_retries_a_missing_or_malformed_answer_once(self):
        import catalog_gate
        bad = {"choices": [{"message": {"content": "no json"}}], "usage": {"cost": 0.01}}
        answers = iter([bad, self.reply()])
        sent = []
        def send(body):
            sent.append(body["temperature"])
            return next(answers)
        verdict = catalog_gate.judge("a", "evals", self.lead(), {"https://x": self.PAGE}, send=send)
        self.assertEqual((verdict["verdict"], verdict["attempts"]), ("in", 2))
        self.assertEqual(sent, [0, catalog_gate.RETRY_TEMPERATURE])
        sent.clear()
        answers = iter([bad] * 3)  # At most one retry: the third answer is never asked for.
        verdict = catalog_gate.judge("a", "evals", self.lead(), {"https://x": self.PAGE}, send=lambda b: sent.append(1) or next(answers))
        self.assertEqual((verdict["reason"], verdict["attempts"], len(sent)), ("no-answer", 2, 2))
        # An unclosed JSON object, an empty answer and a missing content field are malformed answers too.
        for content in ('{"verdict": "in", "usable": tr', "", None):
            sent.clear()
            answers = iter([{"choices": [{"message": {"content": content}}]}] * 3)
            verdict = catalog_gate.judge("a", "evals", self.lead(), {"https://x": self.PAGE}, send=lambda b: sent.append(1) or next(answers))
            self.assertEqual((verdict["reason"], len(sent)), ("no-answer", 2))

    def test_bounded_thinking_closes_a_cut_thinking_and_ignores_its_drafts(self):
        import catalog_gate
        self.enterContext(mock.patch.object(catalog_gate, "SERVER_THINK_BUDGET", False))
        model = next(iter(catalog_gate.THINK_TOKENS))
        draft = self.reply()["choices"][0]["message"]["content"]  # A draft "in" inside the thinking is not the answer.
        replies = iter([
            {"choices": [{"message": {"content": "thinking " + draft}, "finish_reason": "length"}]},
            {**self.reply(verdict="out", reason="not-useful", useful=False), "usage": {"cost": 0.0}},
        ])
        sent = []
        def send(body):
            sent.append(body)
            return next(replies)
        verdict = catalog_gate.judge(model, "evals", self.lead(), {"https://x": self.PAGE}, send=send)
        self.assertEqual((verdict["verdict"], verdict["reason"], verdict["attempts"]), ("out", "not-useful", 1))
        first, second = sent
        self.assertEqual(first["max_tokens"], catalog_gate.THINK_TOKENS[model])
        self.assertTrue(second["continue_final_message"])
        self.assertFalse(second["add_generation_prompt"])
        self.assertEqual(second["messages"][:-1], first["messages"])
        self.assertEqual(second["messages"][-1], {"role": "assistant", "content": "thinking " + draft + catalog_gate.THINK_CLOSE})

    def test_bounded_thinking_that_ends_in_time_takes_one_call(self):
        import catalog_gate
        self.enterContext(mock.patch.object(catalog_gate, "SERVER_THINK_BUDGET", False))
        model = next(iter(catalog_gate.THINK_TOKENS))
        text = self.reply()["choices"][0]["message"]["content"]
        draft = self.reply(verdict="out", reason="not-useful", useful=False)["choices"][0]["message"]["content"]
        sent = []
        def send(body):
            sent.append(body)
            return {"choices": [{"message": {"content": f"draft {draft}\n</think>\n\n{text}"}, "finish_reason": "stop"}]}
        verdict = catalog_gate.judge(model, "evals", self.lead(), {"https://x": self.PAGE}, send=send)
        self.assertEqual((verdict["verdict"], len(sent)), ("in", 1))

    def test_bounded_thinking_removes_think_tags_before_it_continues_the_turn(self):
        import catalog_gate
        sent = []
        replies = iter([{"choices": [{"message": {"content": "a <think> b </think> c <th<think>ink> d"}, "finish_reason": "length"}]}, self.reply()])
        def send(body):
            sent.append(body)
            return next(replies)
        catalog_gate.bounded_think(send, {"messages": [], "max_tokens": 9}, 5)
        turn = sent[1]["messages"][-1]["content"]
        self.assertEqual(catalog_gate.THINK_TAG.findall(turn), [catalog_gate.THINK_END])  # Only the tag that closes the thinking.
        for word in ("a ", " b ", " c ", " d"):
            self.assertIn(word, turn)

    def test_bounded_answer_that_quotes_the_end_tag_is_not_cut(self):
        import catalog_gate
        answer = json.dumps({"verdict": "in", "why": "the page shows </think> traces"})
        draft = json.dumps({"verdict": "out", "why": "draft"})
        for replies in (
            [("thinking " + draft, "length"), (answer, "stop")],
            [(answer, "stop")],
            [(f"thinking {{ {draft}\n</think>\n\n{answer}", "stop")],
        ):
            queue = iter([{"choices": [{"message": {"content": c}, "finish_reason": f}]} for c, f in replies])
            result = catalog_gate.bounded_think(lambda body: next(queue), {"messages": [], "max_tokens": 9}, 5)
            content = result["choices"][0]["message"]["content"]
            self.assertEqual(catalog_gate.parse(content), json.loads(answer))

    def test_bounded_thinking_reads_separate_reasoning_and_openrouter_requests_do_not_change(self):
        import catalog_gate
        sent = []
        replies = iter([{"choices": [{"message": {"content": None, "reasoning": "partial"}, "finish_reason": "length"}]}, self.reply()])
        def send(body):
            sent.append(body)
            return next(replies)
        catalog_gate.bounded_think(send, {"messages": [], "max_tokens": 9}, 5)
        self.assertEqual(sent[1]["messages"][-1]["content"], "partial" + catalog_gate.THINK_CLOSE)
        sent.clear()
        def remote(body):
            sent.append(body)
            return self.reply()
        catalog_gate.judge("qwen/qwen3.6-35b-a3b", "evals", self.lead(), {"https://x": self.PAGE}, send=remote)
        self.assertEqual(sorted(sent[0]), ["max_tokens", "messages", "model", "reasoning", "temperature", "usage"])
        self.assertEqual(sent[0]["max_tokens"], catalog_gate.ANSWER_TOKENS + catalog_gate.REASON_TOKENS)

    def test_gate_reports_an_unread_lead_and_a_budget_stop(self):
        import catalog_gate
        def fail(url):
            raise OSError("down")
        self.assertEqual(catalog_gate.gate_lead("evals", self.lead(), ["a"], read=fail, send=None)["reason"], "unread")
        with self.assertRaises(catalog_gate.OutOfBudget):
            catalog_gate.gate_lead("evals", self.lead(), ["a"], budget_left=0.0001, read=lambda u: self.PAGE, send=lambda b: self.reply())

    def test_gate_ledger_judges_each_lead_once_and_keeps_rejects_out(self):
        import catalog_gate
        ledger = {"candidates": {
            "https://github.com/example/emerge": {"review": "agent", "reason": "candidate", "name": "EMERGE", "downloads": 9,
                                                  "links": {"Source": "https://github.com/example/emerge"}},
            "https://github.com/example/skip": {"review": "agent", "reason": "candidate", "name": "Skip", "gate": {"verdict": "in"},
                                                "links": {"Source": "https://github.com/example/skip"}},
            "https://github.com/example/known": {"review": "agent", "reason": "candidate", "name": "Known",
                                                 "links": {"Source": "https://github.com/example/known"}},
            "https://example.org/human": {"review": "human", "reason": "human-review", "name": "H", "links": {"Source": "https://example.org/human"}}}}
        answers = iter([self.reply(verdict="out", reason="capability-only", why="No risk framing.")])
        cost, verdicts = catalog_gate.gate_ledger("evals", ledger, "2026-12-14", ["a"], 1.0, 10, known={"https://github.com/example/known"},
                                                  read=lambda u: self.PAGE, send=lambda b: next(answers))
        record = ledger["candidates"]["https://github.com/example/emerge"]
        self.assertEqual(verdicts, [("https://github.com/example/emerge", "out", "capability-only")])
        self.assertEqual((record["reason"], record["screened_out"], record["gate"]["verdict"]), ("gated-out", "2026-12-14", "out"))
        self.assertIn("gate: capability-only", record["agent_reason"])
        self.assertAlmostEqual(cost, 0.01)

    def test_gate_ledger_in_parallel_matches_one_at_a_time_and_stops_at_the_budget(self):
        import catalog_gate
        def make():
            return {"candidates": {f"https://github.com/example/r{i}": {"review": "agent", "reason": "candidate", "name": f"R{i}", "downloads": 100 - i,
                                                                     "links": {"Source": f"https://github.com/example/r{i}"}} for i in range(9)}}
        ledgers = {}
        for workers in (1, 4):
            ledger = ledgers[workers] = make()
            cost, verdicts = catalog_gate.gate_ledger("evals", ledger, "2026-12-14", ["a"], 1.0, 9, known=set(),
                                                      read=lambda u: self.PAGE, send=lambda b: self.reply(), workers=workers)
            self.assertEqual(len(verdicts), 9)
            self.assertAlmostEqual(cost, 0.09)
        self.assertEqual(ledgers[1], ledgers[4])
        capped = make()
        cost, verdicts = catalog_gate.gate_ledger("evals", capped, "2026-12-14", ["a"], 0.08, 9, known=set(),
                                                  read=lambda u: self.PAGE, send=lambda b: self.reply(), workers=2)
        self.assertEqual(len(verdicts), 6)  # Stops when the budget left cannot cover one more lead.
        self.assertEqual(sum("gate" in r for r in capped["candidates"].values()), 6)

    def test_gate_ledger_keeps_its_verdicts_when_the_key_is_refused(self):
        import catalog_gate, openrouter
        ledger = {"candidates": {f"https://github.com/example/r{i}": {"review": "agent", "reason": "candidate", "name": f"R{i}", "downloads": 100 - i,
                                                                   "links": {"Source": f"https://github.com/example/r{i}"}} for i in range(4)}}
        calls = []
        def send(body):
            calls.append(1)
            if len(calls) == 3:
                raise openrouter.KeyRefused("OpenRouter HTTP 403: Key limit exceeded")
            return self.reply()
        with self.assertRaises(catalog_gate.StageStopped) as caught:
            catalog_gate.gate_ledger("evals", ledger, "2026-12-14", ["a"], 1.0, 4, known=set(), read=lambda u: self.PAGE, send=send, workers=4)
        self.assertIn("403", str(caught.exception))
        self.assertEqual(sum("gate" in r for r in ledger["candidates"].values()), 3)  # The other three verdicts stay.
        self.assertAlmostEqual(caught.exception.spent, 0.03)

    def test_gate_ledger_skips_a_failing_lead_checkpoints_and_stops_when_cancelled(self):
        import catalog_gate
        def make():
            return {"candidates": {f"https://github.com/example/r{i}": {"review": "agent", "reason": "candidate", "name": f"R{i}", "downloads": 100 - i,
                                                                     "links": {"Source": f"https://github.com/example/r{i}"}} for i in range(6)}}
        ledger, saved = make(), []
        def read(url):
            if url.endswith("/r1"):
                raise RuntimeError("HTTP 500")
            return self.PAGE
        cost, verdicts = catalog_gate.gate_ledger("evals", ledger, "2026-12-14", ["a"], 1.0, 6, known=set(), read=read, send=lambda b: self.reply(),
                                                  workers=3, checkpoint=lambda: saved.append(1))
        self.assertEqual((len(saved), sum("gate" in r for r in ledger["candidates"].values())), (2, 6 - 1 if len(verdicts) == 5 else len(verdicts)))
        catalog_gate.STOP.set()
        try:
            with self.assertRaises(catalog_gate.StageStopped):
                catalog_gate.gate_ledger("evals", make(), "2026-12-14", ["a"], 1.0, 6, known=set(), read=lambda u: self.PAGE, send=lambda b: self.reply())
        finally:
            catalog_gate.STOP.clear()

    def test_post_waits_out_an_exhausted_in_flight_budget_but_stops_on_a_spent_key(self):
        import io, urllib.error, openrouter
        os.environ["OPENROUTER_API_KEY"] = "test"
        def refusal(code, text):
            return urllib.error.HTTPError("u", code, "x", {}, io.BytesIO(text.encode()))
        class Reply:
            def __enter__(self): return self
            def __exit__(self, *a): pass
            def read(self): return b'{"ok": 1}'
        answers = [refusal(402, "in_flight_budget_exhausted"), refusal(429, "slow down"), Reply()]
        waits = []
        def open_url(request, timeout):
            answer = answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer
        budget = mock.Mock()  # no price lookup, no shared ledger, no network
        with mock.patch.object(openrouter, "reserve", return_value=(budget, 0.0, (0, 0))), mock.patch.object(openrouter.ledger, "spend", return_value=0.0):
            self._post_cases(openrouter, open_url, refusal, waits)

    def _post_cases(self, openrouter, open_url, refusal, waits):
        self.assertEqual(openrouter.post({}, open_url, sleep=waits.append), {"ok": 1})
        self.assertEqual(waits, [15, 30])
        def spent(request, timeout):
            raise refusal(403, "Key limit exceeded")
        with self.assertRaises(openrouter.KeyRefused):
            openrouter.post({}, spent, sleep=waits.append)
        self.assertEqual(len(waits), 2)  # A spent key is not retried.
        def throttled(request, timeout):
            raise refusal(402, '{"error":{"message":"' + "x" * 600 + 'in_flight_budget_exhausted"}}')
        waits.clear()
        with self.assertRaises(openrouter.Throttled):
            openrouter.post({}, throttled, sleep=waits.append)
        self.assertEqual(waits, [15, 30, 60, 120])  # The reason past 500 characters is still found.

    def test_search_ingest_keeps_only_real_unpublished_urls(self):
        import catalog_search
        ledger = {"candidates": {}}
        exists = {"https://huggingface.co/a/b": (True, "2026-11-02", ""), "https://github.com/c/d": (True, "2026-11-03", ""),
                  "https://huggingface.co/x/fake": (False, None, "HTTP 401"), "https://huggingface.co/datasets/e/f": (True, "2026-11-04", "")}
        added = catalog_search.ingest(ledger, [
            {"name": "A", "url": "https://huggingface.co/a/b", "why": "a model"}, {"name": "C", "url": "https://github.com/c/d"},
            {"name": "Fake", "url": "https://huggingface.co/x/fake"}, {"name": "Known", "url": "https://huggingface.co/datasets/e/f"}, {"name": "No URL"}],
            "2026-12-14", {"https://huggingface.co/datasets/e/f"}, check_fn=lambda u, c: exists[u])
        self.assertEqual(added, ["https://huggingface.co/a/b", "https://github.com/c/d"])
        record = ledger["candidates"]["https://huggingface.co/a/b"]
        self.assertEqual((record["links"], record["sources"], record["review"], record["reason"], record["released"]),
                         ({"Weights": "https://huggingface.co/a/b"}, ["web-search"], "agent", "candidate", "2026-11-02"))

    def mass_work(self):
        import tempfile
        work = Path(tempfile.mkdtemp())
        (work / "ledgers").mkdir()
        (work / "proposals").mkdir()
        (work / "pending-entries.json").write_text("[]")
        for catalog in SPEC["catalogs"]:
            candidates = {}
            if catalog == "evals":
                for i, verdict in enumerate(["in", "in", "in", "in", "out"]):
                    url = f"https://github.com/example/e{i}"
                    candidates[url] = {"review": "agent", "reason": "candidate", "name": f"E{i}", "links": {"Code": url}, "gate": {"verdict": verdict},
                                       "downloads": 10 - i}
            (work / "ledgers" / f"{catalog}.json").write_text(json.dumps({"candidates": candidates, "runs": [{"shortlist": [], "human": []}]}))
        return work

    @staticmethod
    def fake_draft(fail=None):
        def fake(temp, **options):
            name = options["shortlists"]["evals"][0]["name"]
            if fail and fail[0] == name:
                raise fail[1]
            (temp / "proposals" / "evals").mkdir(exist_ok=True)
            (temp / "proposals" / "evals" / f"{name.lower()}.json").write_text("{}")
            return {"cost_usd": 0.1, "drafted": [f"evals/{name.lower()}"], "invalid": []}
        return fake

    def test_mass_draft_stage_drafts_gated_leads_once_and_respects_the_budget(self):
        import catalog_mass
        for workers in (1, 2):
            work = self.mass_work()
            cost, drafted, failed = catalog_mass.draft_stage(work, ["evals"], "2026-12-14", 0.25, 0.1, 5, "m", draft=self.fake_draft(), workers=workers)
            self.assertEqual((sorted(drafted), failed), (["evals/e0", "evals/e1"], []))  # 0.25 pays for two drafts of 0.1.
            self.assertAlmostEqual(cost, 0.2)
            self.assertEqual(sorted(p.stem for p in (work / "proposals").glob("*/*.json")), ["e0", "e1"])
            self.assertFalse((work / "workers" / "1").exists())
            ledger = json.loads((work / "ledgers" / "evals.json").read_text())
            self.assertEqual([r.get("attempts") for r in ledger["candidates"].values()], [1, 1, None, None, None])
            self.assertEqual([r["name"] for r in catalog_mass.pending_leads(work, ["evals"], 5)["evals"]], ["E2", "E3"])

    def test_mass_draft_stage_survives_a_bad_lead_and_stops_cleanly_on_a_refused_key(self):
        import catalog_gate, catalog_mass, openrouter
        work = self.mass_work()
        cost, drafted, failed = catalog_mass.draft_stage(work, ["evals"], "2026-12-14", 1.0, 0.1, 5, "m",
                                                         draft=self.fake_draft(("E1", ValueError("bad report"))), workers=4)
        self.assertEqual((sorted(drafted), len(failed)), (["evals/e0", "evals/e2", "evals/e3"], 1))
        work = self.mass_work()
        with self.assertRaises(catalog_gate.StageStopped) as caught:
            catalog_mass.draft_stage(work, ["evals"], "2026-12-14", 1.0, 0.1, 5, "m",
                                     draft=self.fake_draft(("E1", openrouter.KeyRefused("HTTP 403"))), workers=4)
        self.assertAlmostEqual(caught.exception.spent, 0.3)  # The three good drafts are paid and kept.
        self.assertEqual(sorted(p.stem for p in (work / "proposals").glob("*/*.json")), ["e0", "e2", "e3"])
        ledger = json.loads((work / "ledgers" / "evals.json").read_text())
        self.assertNotIn("attempts", ledger["candidates"]["https://github.com/example/e1"])  # The refused lead keeps its place.


FIXTURES = Path(__file__).resolve().parent / "fixtures"


def fixture(catalog):
    return json.loads((FIXTURES / f"testdata-{catalog}.json").read_text())


class OptionalFields(unittest.TestCase):
    def test_entries_validate_without_new_fields(self):
        from entries import FIELDS
        groups = entries()
        files = [f for f in (ROOT / "catalogs").glob("*/*.json") if not f.parent.name.startswith("_")]
        self.assertEqual(sum(map(len, groups.values())), len(files))
        for group in groups.values():
            for entry in group:
                validate_entry({k: entry[k] for k in FIELDS}, entry["catalog"])

    def test_full_fixture_of_each_catalog_validates(self):
        for catalog in SPEC["catalogs"]:
            validate_entry(fixture(catalog), catalog)

    def test_rejects_bad_new_fields(self):
        cases = {
            "unknown top-level field": ("evals", lambda e: e.update(extra=1)),
            "subject without name": ("evals", lambda e: e["subjects"][0].pop("name")),
            "closed subject with hf_id": ("evals", lambda e: e["subjects"][1].update(hf_id="testdata/x")),
            "bad weights": ("evals", lambda e: e["subjects"][0].update(weights="leaked")),
            "bad release date": ("evals", lambda e: e["subjects"][0].update(release_date="2026-13")),
            "Model with swarm": ("evals", lambda e: e.update(type="Model")),
            "bad composition": ("evals", lambda e: e["swarm"].update(composition="mixed-human-ai")),
            "bad objectives": ("evals", lambda e: e["swarm"].update(objectives="common-interest")),
            "dropped swarm key": ("evals", lambda e: e["swarm"].update(topology="pairwise")),
            "agents range reversed": ("evals", lambda e: e["swarm"].update(agents={"min": 9, "max": 2})),
            "bad evaluator": ("guardrails", lambda e: e["source"].update(evaluator="vendor")),
            "bad publication": ("interp", lambda e: e["source"].update(publication="tweet")),
            "bad checked": ("interp", lambda e: e.update(checked="2026-12")),
            "license_name without other": ("interp", lambda e: e.update(license_name="Test data license")),
            "new_version is itself": ("guardrails", lambda e: e.update(new_version=e["id"])),
            "bad eval status": ("evals", lambda e: e["details"].update(status="dead")),
            "bad item format": ("evals", lambda e: e["details"].update(item_format="swarm")),
            "categories not a list": ("guardrails", lambda e: e["details"].update(categories=12)),
            "dropped incident field": ("incidents", lambda e: e["details"].update(harm_realized="yes")),
        }
        for label, (catalog, change) in cases.items():
            entry = fixture(catalog)
            change(entry)
            with self.assertRaises(ValueError, msg=label):
                validate_entry(entry, catalog)


class Results(unittest.TestCase):
    def groups(self):
        return {"evals": [fixture("evals")]}

    def records(self):
        return json.loads((FIXTURES / "results/testdata-evals.json").read_text())

    def test_fixture_results_validate(self):
        from entries import results
        self.assertEqual(len(results(self.groups(), FIXTURES / "results")["testdata-evals"]), 2)

    def test_rejects_bad_records(self):
        from entries import check_result
        cases = {
            "no n": lambda r: r.pop("n"),
            "n zero": lambda r: r.update(n=0),
            "spread reversed": lambda r: r["spread"].update(low=0.9, high=0.1),
            "no locator": lambda r: r.pop("locator"),
            "bad higher_is": lambda r: r.update(higher_is="up"),
            "http source": lambda r: r["source"].update(url="http://example.org/testdata"),
            "unknown key": lambda r: r.update(verifyToken="x"),
        }
        for label, change in cases.items():
            rec = self.records()[0]
            change(rec)
            with self.assertRaises(ValueError, msg=label):
                check_result(rec)

    def test_check_finds_value_and_n_on_the_source_page(self):
        rec = self.records()[0]
        self.assertEqual(catalog_check.inspect_result(rec, read=lambda u: "<p>Test data table 1: 42% of 48 runs</p>"), [])
        issues = catalog_check.inspect_result(rec, read=lambda u: "<p>Test data table 1: 40% of 50 runs</p>")
        self.assertEqual(len(issues), 2)

    def test_rejects_results_for_unknown_eval(self):
        import tempfile
        from entries import results
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "testdata-no-such-eval.json").write_text(json.dumps(self.records()))
            with self.assertRaises(ValueError):
                results(self.groups(), Path(folder))


class Language(unittest.TestCase):
    """Prose is in Australian English. See style in catalogs/spec.json."""

    def test_converter_keeps_code_urls_and_proper_nouns(self):
        from entries import australian, us_spellings
        text = "The behavior of the Center for AI Safety catalog. See `behavior` and https://example.org/catalog."
        self.assertEqual(australian(text), "The behaviour of the Center for AI Safety catalogue. See `behavior` and https://example.org/catalog.")
        self.assertEqual(us_spellings(australian(text)), [])

    def test_rejects_us_spelling_in_entry_prose(self):
        entry = fixture("evals")
        entry["setup"] = "Test data setup that measures behavior."
        with self.assertRaises(ValueError):
            validate_entry(entry, "evals")

    def test_docs_pages_and_spec_use_australian_spelling(self):
        import re
        from entries import us_spellings
        found = {}
        files = ["README.md", "CONTRIBUTING.md", "llms.txt", "docs/catalogs.md", *[f"docs/discovery-{n}.md" for n in ("evals", "guardrails", "interp", "datasets")],
                 *[f"{n}.html" for n in ("index", "evals", "guardrails", "interp", "datasets")]]
        # Since GB 139 the catalogue pages come from one template. Read it when a page source is missing.
        files += ["scripts/build.py"] * (ROOT / "scripts/build.py").exists()  # catalogue page titles and descriptions
        files = list(dict.fromkeys(f if (ROOT / f).exists() or not f.endswith(".html") else "catalog.html" for f in files))
        for name in files:
            text = ((LEADS if name.startswith("docs/discovery-") else ROOT) / name).read_text()
            if name == "scripts/build.py":  # Only the strings of CATALOG_PAGES (page titles and descriptions).
                text = " ".join(re.findall(r'"([^"]*)"', (re.search(r"CATALOG_PAGES = \{.*?\n\}", text, re.S) or [""])[0]))
            if name.endswith(".html"):
                text = re.sub(r"<script.*?</script>|<style.*?</style>", "", text, flags=re.S)
                text += " " + " ".join(re.findall(r'(?:content|title|alt|aria-label|placeholder)="([^"]*)"', text))
            words = us_spellings(text)
            if words:
                found[name] = sorted(set(words))
        def strings(node, key=None):
            if isinstance(node, dict):
                for k, v in node.items():
                    if k in ("style", "sources", "values", "extra_links", "filters", "entry_fields"):
                        continue
                    yield from strings(v, k)
            elif isinstance(node, list):
                for v in node:
                    yield from strings(v, key)
            elif isinstance(node, str):
                yield node
        spec_words = [w for s in strings(SPEC) for w in us_spellings(s)]
        if spec_words:
            found["catalogs/spec.json"] = sorted(set(spec_words))
        self.assertEqual(found, {})


class SearchBudget(unittest.TestCase):
    def test_search_stage_refuses_a_budget_without_web_search(self):
        import catalog_search
        prompt = "Test data search prompt."
        cheap, dear = (1e-7, 1e-7), (1e-4, 1e-4)
        self.assertIn("openrouter:web_search", catalog_search.first_tools(prompt, "testdata/model", 1.0, cheap))
        catalog_search.check_budget(prompt, "testdata/model", 1.0, cheap)
        with self.assertRaisesRegex(ValueError, "at least USD"):
            catalog_search.check_budget(prompt, "testdata/model", 0.01, dear)

class KindGroups(unittest.TestCase):
    def test_each_evals_kind_is_in_exactly_one_group(self):
        spec = SPEC["catalogs"]["evals"]
        grouped = [k for g in spec["kind_groups"] for k in g["kinds"]]
        self.assertEqual(sorted(grouped), sorted(spec["kinds"]))
        self.assertEqual(len(grouped), len(set(grouped)))

    def test_groups_name_mit_subdomains(self):
        for group in SPEC["catalogs"]["evals"]["kind_groups"]:
            if "mit" in group:
                self.assertRegex(group["mit"], r"^[1-7]\.[1-9]$")
        self.assertEqual(SPEC["catalogs"]["evals"]["kind_groups"][-1]["name"], "Other")

    def test_measures_is_an_optional_enum(self):
        entry = fixture("evals")
        entry["details"]["measures"] = "propensity"
        validate_entry(entry, "evals")
        entry["details"]["measures"] = "rate"
        with self.assertRaises(ValueError):
            validate_entry(entry, "evals")


class HFCollections(unittest.TestCase):
    def test_item_of_reads_hub_and_arxiv_urls(self):
        from hf_collections import item_of
        self.assertEqual(item_of("https://huggingface.co/org/model"), ("model", "org/model"))
        self.assertEqual(item_of("https://huggingface.co/datasets/org/data"), ("dataset", "org/data"))
        self.assertEqual(item_of("https://huggingface.co/spaces/org/app"), ("space", "org/app"))
        self.assertEqual(item_of("https://arxiv.org/abs/2307.04657v2"), ("paper", "2307.04657"))
        self.assertIsNone(item_of("https://huggingface.co/org/model/tree/main"))
        self.assertIsNone(item_of("https://github.com/org/repo"))

    def test_each_catalog_has_a_short_title_and_description(self):
        from hf_collections import meta, wanted
        for catalog in SPEC["catalogs"]:
            info = meta(catalog)
            self.assertLessEqual(len(info["title"]), 60)
            self.assertLessEqual(len(info["description"]), 150)
            self.assertTrue(all(len(note) <= 500 for note in wanted(catalog).values()))


if __name__ == "__main__":
    unittest.main()
