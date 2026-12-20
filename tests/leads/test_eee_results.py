"""GB 260: the Every Eval Ever reader. A fake fetch, no network."""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "leads")]
import eee_results as e

RUN = {"source_metadata": {"source_type": "evaluation_run", "evaluator_relationship": "third_party"},
       "model_info": {"id": "a/b", "name": "a/b"},
       "evaluation_results": [{"evaluation_name": "x", "source_data": {"url": ["https://g/x"]},
                               "metric_config": {"metric_name": "Score", "lower_is_better": False, "min_score": 0, "max_score": 1},
                               "score_details": {"score": 0.5}}]}
P = "data/f1/a/b/u.json"


class Reader(unittest.TestCase):
    def test_row(self):
        r = e.rows_of(RUN, P)[0]
        self.assertEqual((r["src_folder"], r["metric"], r["score"], r["source_url"], r["run_file"]), ("f1", "Score", 0.5, "https://g/x", P))

    def test_empty_and_malformed(self):
        for bad in ({}, [], None, {"evaluation_results": []}, {"evaluation_results": ["x", None]}):
            self.assertEqual(e.rows_of(bad, P), [])

    def test_zero_score_kept_and_missing_blank(self):
        run = json.loads(json.dumps(RUN))
        run["evaluation_results"][0]["score_details"]["score"] = 0
        self.assertEqual(e.rows_of(run, P)[0]["score"], 0)
        del run["evaluation_results"][0]["score_details"]
        self.assertEqual(e.rows_of(run, P)[0]["score"], "")

    def test_collect_with_fake_fetch_failure_and_unclosed_json_and_special_tokens(self):
        texts = {e.BASE + P: json.dumps(RUN), e.BASE + "data/f1/a/b/bad.json": '{"x": ',
                 e.BASE + "data/f2/a/b/t.json": json.dumps({**RUN, "model_info": {"id": "<|im_end|>", "name": "{{x}}"}})}
        def fake(url):
            if url not in texts:
                raise OSError("404")
            return texts[url]
        folders = {"f1": [P, "data/f1/a/b/bad.json", "data/f1/a/b/missing.json"], "f2": ["data/f2/a/b/t.json"], "f3": []}
        with tempfile.TemporaryDirectory() as d:
            rows, failed = e.collect(folders, fetch=fake, cache=Path(d))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[1]["model_id"], "<|im_end|>")
            self.assertEqual(sorted(p for p, _ in failed), ["data/f1/a/b/bad.json", "data/f1/a/b/missing.json"])
            out = Path(d) / "o.csv"
            e.write_csv(rows, out)
            self.assertEqual(len(list(csv.DictReader(open(out, newline="")))), 2)
            self.assertTrue((Path(d) / P.replace("/", "__")).exists())  # cache written

    def test_zero_folders(self):
        self.assertEqual(e.collect({}, fetch=lambda u: ""), ([], []))


if __name__ == "__main__":
    unittest.main()
