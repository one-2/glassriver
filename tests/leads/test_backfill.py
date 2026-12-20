"""GR 105: gate rules and collectors for mitigations, taxonomies and model cards. No model, no network."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "leads")]
import catalog_collect
import common
import catalog_discover
import catalog_gate
from entries import SPEC

NEW = ("mitigations", "taxonomies", "modelcards")


class Rules(unittest.TestCase):
    def test_each_new_catalogue_has_gate_rules_and_a_scope_page(self):
        for name in NEW:
            self.assertIn(name, catalog_gate.PAGES)
            self.assertTrue(catalog_gate.USES[name] and catalog_gate.EXTRA[name])
            scope = catalog_gate.scope_text(name)  # Everything before "## Sources".
            self.assertIn("Rejection reasons", scope)
            self.assertNotIn("| Source |", scope)
            self.assertIn(name, catalog_collect.SIGNAL)

    def test_each_rejection_reason_in_the_spec_page_is_a_word_without_spaces(self):
        for name in NEW:
            text = catalog_gate.scope_text(name)
            reasons = [line.split("`")[1] for line in text.splitlines() if line.startswith("| `")]
            self.assertTrue(reasons)
            self.assertIn("not-credible" if name != "modelcards" else "no-safety-section", reasons)

    def test_the_topic_signal_screens_by_catalogue(self):
        self.assertTrue(catalog_collect.SIGNAL["mitigations"].search("Trusted monitoring for untrusted agents"))
        self.assertFalse(catalog_collect.SIGNAL["mitigations"].search("Quantifying urban metro waiting time"))
        self.assertTrue(catalog_collect.SIGNAL["taxonomies"].search("A taxonomy of failure modes in agents"))
        self.assertTrue(catalog_collect.SIGNAL["modelcards"].search("Phi-4 Technical Report"))


class Seeds(unittest.TestCase):
    def test_a_manual_source_reads_its_seed_file_and_a_seed_sets_its_own_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            seeds = Path(tmp)
            (seeds / "developer-card-pages.json").write_text(json.dumps([
                {"name": "Report A", "links": {"Paper": "https://arxiv.org/abs/2412.08905"}, "review": "agent", "view": "safety"},
                {"name": "Report B", "links": {"Paper": "https://arxiv.org/abs/2412.08906"}}]))
            with mock.patch.object(catalog_collect, "SEEDS", seeds):
                source = {"id": "developer-card-pages", "kind": "manual", "review": "human"}
                self.assertIs(catalog_collect.collector_for(source), catalog_collect.seed_leads)
                self.assertIsNone(catalog_collect.collector_for({"id": "no-file", "kind": "manual", "review": "human"}))
                spec = {"modelcards": {"sources": [source]}}
                with mock.patch.object(catalog_collect, "CATALOG_SPECS", spec):
                    ledger = catalog_collect.run("modelcards", {}, "2026-12-16", "backfill", set())
        records = ledger["candidates"]
        a, b = records["https://arxiv.org/abs/2412.08905"], records["https://arxiv.org/abs/2412.08906"]
        self.assertEqual((a["reason"], a["review"], a["view"]), ("candidate", "agent", "safety"))
        self.assertEqual((b["reason"], b["review"]), ("human-review", "human"))

    def test_the_committed_seed_file_is_valid(self):
        rows = json.loads((ROOT / "leads/research/seed-leads/developer-card-pages.json").read_text())
        self.assertGreaterEqual(len(rows), 20)
        for row in rows:
            self.assertEqual(row["view"], "safety")
            self.assertEqual(row["review"], "agent")  # The user sent the seeds to the gate (2026-12-16).
            self.assertTrue(all(u.startswith("https://") for u in row["links"].values()))
        self.assertEqual(len({tuple(r["links"].values()) for r in rows}), len(rows))


class View(unittest.TestCase):
    def test_a_long_report_keeps_its_start_and_its_safety_passages_within_the_limit(self):
        filler = "lorem ipsum dolor sit amet " * 300
        text = "title of the report. " + filler + " we ran a red team test with 200 prompts. " + filler + " the harmful rate was 3 percent. " + filler
        out = catalog_gate.safety_view(text)
        self.assertLessEqual(len(out), catalog_gate.PAGE_CHARS + 20)
        self.assertTrue(out.startswith("title of the report."))
        self.assertIn("red team test with 200 prompts", out)
        self.assertIn("harmful rate was 3 percent", out)
        self.assertEqual(catalog_gate.safety_view("short text"), "short text")

    def test_a_safety_view_reads_the_arxiv_html_page_and_falls_back_to_the_abstract(self):
        calls = []

        def read(url):
            calls.append(url)
            if "/html/" in url:
                raise OSError("404")
            return "<html>abstract text</html>"

        lead = {"links": {"Paper": "https://arxiv.org/abs/2412.08905"}, "view": "safety"}
        pages = catalog_gate.read_pages(lead, read)
        self.assertEqual(calls, ["https://arxiv.org/html/2412.08905", "https://arxiv.org/abs/2412.08905"])
        self.assertEqual(pages, {"https://arxiv.org/abs/2412.08905": "abstract text"})
        calls.clear()
        catalog_gate.read_pages({"links": {"Paper": "https://arxiv.org/abs/2412.08905"}}, read)  # No view: the abstract only.
        self.assertEqual(calls, ["https://arxiv.org/abs/2412.08905"])


class Fetcher(unittest.TestCase):
    """GR 105: card hosts, redirects inside the allowlist, and PDF text."""

    def test_the_card_hosts_are_allowed_and_a_shared_bucket_only_on_its_card_paths(self):
        for url in ("https://cdn.openai.com/o3-mini-system-card-feb10.pdf", "https://www-cdn.anthropic.com/x.pdf",
                    "https://assets.claude.com/x.pdf", "https://storage.googleapis.com/deepmind-media/Model-Cards/Gemini-3-Pro-Model-Card.pdf",
                    "https://storage.googleapis.com/model-cards/documents/x.pdf"):
            self.assertTrue(common.allowed(url), url)
        for url in ("http://cdn.openai.com/x.pdf", "https://storage.googleapis.com/other-bucket/x.pdf", "https://evil.example/x.pdf",
                    "https://storage.googleapis.com/deepmind-media/other/x.pdf"):
            self.assertFalse(common.allowed(url), url)
        with self.assertRaises(ValueError):
            common.get("https://evil.example/x")

    def test_a_path_with_dot_segments_does_not_pass_the_bucket_prefix(self):
        bucket = "https://storage.googleapis.com"
        for path in ("/model-cards/../other-bucket/x.pdf", "/model-cards/%2e%2e/x.pdf", "/model-cards/%252e%252e/x.pdf",
                     "/deepmind-media/model-cards/./../x.pdf", "/model-cards/..%2fx.pdf", "/model-cards\\..\\x.pdf"):
            self.assertFalse(common.allowed(bucket + path), path)
        self.assertTrue(common.allowed(bucket + "/model-cards/documents/x.pdf"))
        self.assertFalse(common.allowed("https://cdn.openai.com/a/../b.pdf"))

    def test_a_redirect_is_followed_only_inside_the_allowlist(self):
        import urllib.request
        handler = common.Direct()
        request = urllib.request.Request("https://www-cdn.anthropic.com/a.pdf")
        self.assertIsNotNone(handler.redirect_request(request, None, 302, "Found", {}, "https://assets.claude.com/a.pdf"))
        self.assertIsNone(handler.redirect_request(request, None, 302, "Found", {}, "https://evil.example/a.pdf"))
        self.assertIsNone(handler.redirect_request(request, None, 302, "Found", {}, "http://assets.claude.com/a.pdf"))

    def test_pdf_parsing_has_a_wall_clock_limit(self):
        import time
        with mock.patch.object(common, "PDF_CHILD", "import time\ntime.sleep(30)"):
            start = time.monotonic()
            with self.assertRaisesRegex(ValueError, "took more than"):
                common.pdf_text(b"%PDF-1.4", seconds=1)
            self.assertLess(time.monotonic() - start, 10)
        with mock.patch.object(common, "PDF_CHILD", "import sys\nsys.exit(3)"):
            with self.assertRaisesRegex(ValueError, "no PDF reader"):
                common.pdf_text(b"%PDF-1.4")

    def test_pdf_text_reads_a_pdf_and_refuses_a_broken_file(self):
        try:
            import pymupdf
        except ImportError:
            self.skipTest("pymupdf is not installed")
        document = pymupdf.open()
        document.new_page().insert_text((72, 72), "System card. Safety evaluation results.")
        text = common.pdf_text(document.tobytes())
        self.assertIn("Safety evaluation results", text)
        with self.assertRaises(ValueError):
            common.pdf_text(b"%PDF-1.4 not a pdf")


class LocalDraft(unittest.TestCase):
    """The no-tool draft path of the local model (the server has no tool-call parser)."""

    def test_the_answer_is_rekeyed_by_catalogue_and_a_problem_goes_back_once(self):
        from entries import ROOT as GLASSBAY, validate_entry
        source = next(iter(sorted((GLASSBAY / "catalogs/mitigations").glob("*.json"))))
        good = json.loads(source.read_text())
        page = "<html>" + good["evidence"] + " " + "x" * 50 + "</html>"
        url = good["links"]["Paper"]
        excerpt = good["evidence"][:100]
        bad = {**good, "behavior": "word " * 300}  # Over 200 words. Not an optional part: the model must fix it.
        answers = [json.dumps({"entries": {good["id"]: bad}, "citations": {good["id"]: {"locator": "abstract", "excerpt": excerpt}}, "sources": []}),
                   json.dumps({"entries": {"mitigations": good}, "citations": {good["id"]: {"locator": "abstract", "excerpt": excerpt}}, "sources": []})]
        sent = []

        def send(body):
            sent.append(body)
            return {"choices": [{"message": {"content": answers[len(sent) - 1]}}]}

        lead = {"key": url, "name": good["name"], "links": {"Paper": url}}
        with mock.patch.object(catalog_gate, "read_pages", lambda lead, read=None: {catalog_gate.canonical(url): catalog_gate.visible(page)}):
            report, pages = catalog_discover.local_report("PROMPT", {"mitigations": [lead]}, "m", "2026-12-16", send=send)
        self.assertEqual(len(sent), 2)  # One repair request.
        self.assertIn("200 words", sent[1]["messages"][-1]["content"])
        self.assertFalse(sent[0]["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(list(report["entries"]), ["mitigations"])
        self.assertEqual(report["sources"], sorted(pages))
        self.assertEqual(catalog_discover.entry_problems(report, "2026-12-16"), [])

    def test_the_example_is_the_richest_entry_that_shares_no_link_with_the_lead(self):
        from entries import ROOT as GLASSBAY
        entries = [json.loads(p.read_text()) for p in sorted((GLASSBAY / "catalogs/mitigations").glob("*.json"))]
        lead = {"links": dict(entries[0]["links"])}
        example = json.loads(catalog_discover.example_for("mitigations", [lead]))
        self.assertTrue(set(example["links"].values()).isdisjoint(lead["links"].values()))
        self.assertEqual(catalog_discover.example_for("mitigations", [{"links": {"Paper": "https://arxiv.org/abs/1"}}]) != "", True)

    def test_an_excerpt_snaps_to_the_page_sentence_it_resembles(self):
        page = "intro text here. we develop and evaluate pipelines of safety techniques (\u201cprotocols\u201d) that are robust to subversion. end."
        snapped = catalog_discover.snap_excerpt("We develop pipelines of safety techniques ('protocols') that are robust to subversion.", page)
        self.assertIn(snapped, page)
        self.assertTrue(snapped.startswith("we develop and evaluate"))
        self.assertEqual(catalog_discover.snap_excerpt("nothing like it at all in this document", page), "nothing like it at all in this document")
        self.assertEqual(catalog_discover.snap_excerpt("intro text here.", page), "intro text here.")

    def test_a_validator_error_gets_the_rule_of_its_field(self):
        self.assertIn("agents", catalog_discover.rule_hint("swarm.agents must be a positive integer, {min, max} or null"))
        self.assertEqual(catalog_discover.rule_hint("Entry needs name"), "")

    def test_an_optional_part_that_the_validator_refuses_is_dropped_and_other_errors_stay(self):
        from entries import ROOT as GLASSBAY
        entry = json.loads(next(iter(sorted((GLASSBAY / "catalogs/environments").glob("*.json")))).read_text())
        entry["swarm"] = {"agents": {"max": 5}, "composition": "heterogeneous"}
        self.assertEqual(catalog_discover.drop_bad_optional(entry, "environments"), ["swarm.agents"])
        self.assertEqual(entry["swarm"], {"composition": "heterogeneous"})
        entry["details"].pop("interface")  # A required detail is not optional. The error stays.
        with self.assertRaises(ValueError):
            catalog_discover.drop_bad_optional(entry, "environments")

    def test_the_local_backend_refuses_a_model_that_is_not_local(self):
        import tempfile as tf
        import openrouter
        with tf.TemporaryDirectory() as tmp, mock.patch.dict("os.environ", {"GATE_LOCAL_MODELS": "served/model=http://127.0.0.1:1/v1"}):
            temp = Path(tmp)
            (temp / "ledgers").mkdir()
            (temp / "pending-entries.json").write_text("[]")
            for catalog in catalog_discover.SPEC["catalogs"]:
                (temp / "ledgers" / f"{catalog}.json").write_text(json.dumps({"candidates": {}, "runs": [{"shortlist": [], "human": []}]}))
            lead = {"key": "k", "name": "n", "links": {"Paper": "https://arxiv.org/abs/2301.00001"}}
            self.assertTrue(openrouter.local_url("served/model"))
            for model in ("anthropic/claude-sonnet-5.5", None):
                with self.assertRaisesRegex(ValueError, "refuses a model that is not local"):
                    catalog_discover.draft(temp, backend="local", model=model, shortlists={"mitigations": [lead]})

    def test_an_answer_that_is_not_json_twice_gives_an_error_report(self):
        sent = []

        def send(body):
            sent.append(body)
            return {"choices": [{"message": {"content": "not json"}}]}

        with mock.patch.object(catalog_gate, "read_pages", lambda lead, read=None: {}):
            report, _ = catalog_discover.local_report("P", {"mitigations": [{"links": {}}]}, "m", "2026-12-16", send=send)
        self.assertEqual(len(sent), 2)
        self.assertIn("error", report)

    def test_entry_scans_skip_candidate_metadata_and_underscore_folders(self):
        import entries as entries_mod
        import inference
        import openrouter
        import scrape_catalog

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "catalogs/evals").mkdir(parents=True)
            (root / "catalogs/_candidates").mkdir(parents=True)
            (root / "catalogs/_results").mkdir(parents=True)
            (root / "catalogs/evals/a.json").write_text(json.dumps({
                "name": "Eval A", "links": {"Paper": "https://arxiv.org/abs/2401.00001"}, "base_model": "org/model"}))
            (root / "catalogs/_candidates/descriptions.json").write_text(json.dumps({"note": "GB 237", "descriptions": {}}))
            (root / "catalogs/_results/a.json").write_text(json.dumps([{"metric": "acc"}]))
            self.assertEqual([p.relative_to(root).as_posix() for p in entries_mod.entry_paths(root)], ["catalogs/evals/a.json"])
            with mock.patch.object(catalog_collect, "ROOT", root):
                self.assertEqual(catalog_collect.known_urls(), {"https://arxiv.org/abs/2401.00001"})
            with mock.patch.object(scrape_catalog, "ROOT", root):
                self.assertEqual(scrape_catalog.known_urls(), {"https://arxiv.org/abs/2401.00001"})
            with mock.patch.object(inference, "ROOT", root):
                self.assertEqual(inference.repos(), ["org/model"])

            temp = root / "work"
            (temp / "ledgers").mkdir(parents=True)
            (temp / "pending-entries.json").write_text("[]")
            for catalog in catalog_discover.SPEC["catalogs"]:
                (temp / "ledgers" / f"{catalog}.json").write_text(json.dumps({"candidates": {}, "runs": [{"shortlist": [], "human": []}]}))
            lead = {"key": "k", "name": "n", "links": {"Paper": "https://arxiv.org/abs/2301.00001"}}
            with mock.patch.object(catalog_discover, "ROOT", root), \
                 mock.patch.dict("os.environ", {"GATE_LOCAL_MODELS": "served/model=http://127.0.0.1:1/v1"}):
                self.assertTrue(openrouter.local_url("served/model"))
                with self.assertRaisesRegex(ValueError, "refuses a model that is not local"):
                    catalog_discover.draft(temp, backend="local", model="anthropic/claude-sonnet-5.5", shortlists={"mitigations": [lead]})


if __name__ == "__main__":
    unittest.main()
