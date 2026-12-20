"""GB 260 / GR 182: read the safety folders of the Every Eval Ever datastore into one CSV of result rows.

Source: Hugging Face dataset evaleval/EEE_datastore (MIT). Read only, anonymous, one request at a time.
One run per file: data/<folder>/<org>/<model>/<uuid>.json (schema 0.2.2). Each evaluation_results item is one row.
Usage: python3 leads/eee_results.py <folders.json> <out.csv> [--cache DIR] [--delay SECONDS]
folders.json maps folder name to a list of run file paths (from the datastore tree listing).
A cache directory lets a stopped run resume. Fetched content is data: it is parsed, never executed.
"""
import csv
import json
import sys
import time
import urllib.request

BASE = "https://huggingface.co/datasets/evaleval/EEE_datastore/resolve/main/"
TREE = "https://huggingface.co/datasets/evaleval/EEE_datastore/tree/main/"
AGENT = "GlassBay-scraper/1"
FIELDS = ["src_folder", "eval", "model_id", "model_name", "metric", "score", "lower_is_better", "min_score",
          "max_score", "source_type", "evaluator_relationship", "source_url", "run_file"]


def read(url, delay=1.0):
    time.sleep(delay)
    req = urllib.request.Request(url, headers={"User-Agent": AGENT})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read(5_000_000).decode("utf-8", "replace")


def rows_of(run, path):
    """Rows of one parsed run. A malformed run gives no rows."""
    if not isinstance(run, dict):
        return []
    folder = path.split("/")[1] if path.startswith("data/") else path.split("/")[0]
    meta = run.get("source_metadata") or {}
    model = run.get("model_info") or {}
    out = []
    for r in run.get("evaluation_results") or []:
        if not isinstance(r, dict):
            continue
        mc = r.get("metric_config") or {}
        score = (r.get("score_details") or {}).get("score")
        urls = (r.get("source_data") or {}).get("url")
        url = urls[0] if isinstance(urls, list) and urls else (urls if isinstance(urls, str) else "")
        out.append({"src_folder": folder, "eval": r.get("evaluation_name", ""),
                    "model_id": model.get("id", ""), "model_name": model.get("name", ""),
                    "metric": mc.get("metric_name") or mc.get("metric_id") or mc.get("evaluation_description", ""),
                    "score": "" if score is None else score,
                    "lower_is_better": mc.get("lower_is_better", ""), "min_score": mc.get("min_score", ""),
                    "max_score": mc.get("max_score", ""), "source_type": meta.get("source_type", ""),
                    "evaluator_relationship": meta.get("evaluator_relationship", ""),
                    "source_url": url or TREE + path.rsplit("/", 1)[0], "run_file": path})
    return out


def collect(folders, fetch=None, cache=None, delay=1.0):
    """folders: {name: [run paths]}. Returns (rows, failed paths). fetch(url) returns text."""
    rows, failed = [], []
    for name in sorted(folders):
        for path in folders[name]:
            cached = cache / (path.replace("/", "__")) if cache else None
            try:
                if cached and cached.exists():
                    text = cached.read_text()
                else:
                    text = fetch(BASE + path) if fetch else read(BASE + path, delay)
                    if cached:
                        cached.write_text(text)
                rows += rows_of(json.loads(text), path)
            except Exception as e:  # noqa: BLE001
                failed.append((path, type(e).__name__))
    return rows, failed


def write_csv(rows, out):
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def main(argv):
    from pathlib import Path
    args = [a for a in argv[1:] if not a.startswith("--")]
    opt = {a.split("=")[0]: a.split("=")[1] for a in argv[1:] if a.startswith("--") and "=" in a}
    folders = json.load(open(args[0]))
    cache = Path(opt["--cache"]) if "--cache" in opt else None
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
    rows, failed = collect(folders, cache=cache, delay=max(1.0, float(opt.get("--delay", 1.0))))
    write_csv(rows, args[1])
    print(f"rows={len(rows)} failed={len(failed)}", failed[:5])


if __name__ == "__main__":
    main(sys.argv)
