"""Refresh inference.json: which inference providers serve each Hugging Face repository the site links.

The build reads inference.json and makes no network calls. Run this by hand to refresh it.
It checks the Weights repository and the base model of every catalog entry.
It sends one request per second and waits when Hugging Face answers 429. It saves as it goes,
so an interrupted run resumes. Usage: python3 scripts/inference.py [--limit N]
"""
import argparse
import datetime
import json
import re
import time
import urllib.error
import urllib.request

from entries import ROOT, entry_paths

OUT = ROOT / "inference.json"
HF_REPO = re.compile(r"https://huggingface\.co/(?!collections/|datasets/|spaces/)([^/]+/[^/#?]+)")


def repos():
    found = set()
    for path in entry_paths(ROOT):
        card = json.loads(path.read_text())
        if (m := HF_REPO.match(card["links"].get("Weights", ""))):
            found.add(m[1])
        if card.get("base_model"):
            found.add(card["base_model"])
    return sorted(found)


def providers(repo, open_url=urllib.request.urlopen):
    url = f"https://huggingface.co/api/models/{repo}?expand[]=inferenceProviderMapping"
    for attempt in range(6):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "GlassBay-inference/1"})
            with open_url(request, timeout=30) as response:
                data = json.loads(response.read())
            return sorted((data.get("inferenceProviderMapping") or {}).keys())
        except urllib.error.HTTPError as error:
            if error.code == 429:
                time.sleep(int(error.headers.get("Retry-After") or 60))
            elif error.code in (401, 403, 404):
                return None
            else:
                time.sleep(5)
        except OSError:
            time.sleep(5)
    return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    snapshot = json.loads(OUT.read_text()) if OUT.exists() else {"checked": "", "providers": {}, "unavailable": []}
    todo = [r for r in repos() if r not in snapshot["providers"] and r not in snapshot["unavailable"]]
    if args.limit:
        todo = todo[:args.limit]
    for index, repo in enumerate(todo, 1):
        found = providers(repo)
        if found is None:
            snapshot["unavailable"].append(repo)
        elif found:
            snapshot["providers"][repo] = found
        else:
            snapshot["providers"][repo] = []
        if index % 25 == 0 or index == len(todo):
            snapshot["checked"] = datetime.date.today().isoformat()
            OUT.write_text(json.dumps(snapshot, indent=1, sort_keys=True) + "\n")
            print(f"{index}/{len(todo)}", flush=True)
        time.sleep(1)
