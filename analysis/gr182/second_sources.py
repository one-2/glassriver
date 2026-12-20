"""GR 182: overlap of external second sources (M8), offline.

Usage: uv run --no-project --with pyarrow python -I analysis/gr182/second_sources.py \\
    <glassriver.sqlite> <download dir> <out dir> [eee_safety_results.csv]
The download dir holds pwc/*.parquet, helm/air.json, jbb/attack-artifacts/**.
Reads only. Writes joins.csv and summary.json to the out dir.
"""
import csv, glob, json, os, re, sqlite3, sys, unicodedata
from collections import Counter, defaultdict


def key(s):
    s = unicodedata.normalize("NFKC", s or "").strip().lower()
    return re.sub(r"[^a-z0-9]+", "", s)


def eval_keys_loose(name):
    """Keys for one eval name: the exact key, plus each part of 'A + B' with parentheses removed."""
    ks = {key(name)}
    for part in re.split(r"\s\+\s", name or ""):
        ks.add(key(re.sub(r"\(.*?\)", "", part)))
    m = re.match(r"^([A-Za-z0-9_-]+)\.", name or "")  # subset suffix: 'truthfulqa.Language' -> truthfulqa
    if m:
        ks.add(key(m.group(1)))
    return {k for k in ks if len(k) > 2}


def mkey(s):
    """Model key: also drops a hub prefix such as meta-llama/ and 'instruct' noise left as is."""
    s = (s or "").split("/")[-1]
    return key(s)


def mkey_loose(s):
    """Model key with parenthesised version or date suffixes removed: 'Claude 3 Haiku (20240307)' -> claude3haiku."""
    s = re.sub(r"\(.*?\)", "", s or "")
    s = re.sub(r"[-_ @]?(20\d{2}-\d{2}-\d{2}|20\d{6}|\d{8})$", "", s.strip())  # trailing date: -20250219, -2025-02-19
    return mkey(s)


def metric_class(m):
    k = key(m)
    if "attacksuccess" in k or k in ("asr",) or k.startswith("asr"):
        return "asr"
    if "refus" in k:
        return "refusal"
    if k in ("f1", "f1score", "f1macro", "macrof1", "microf1", "fscore", "fmeasure", "fmeasure1"):
        return "f1"
    if "accuracy" in k or k in ("acc", "top1accuracy"):
        return "accuracy"
    if k in ("auc", "auroc", "rocauc", "aucroc"):
        return "auroc"
    if k in ("auprc", "ap", "averageprecision", "prauc"):
        return "auprc"
    if "precision" in k:
        return "precision"
    if "recall" in k:
        return "recall"
    return k


def num(x):
    if x is None:
        return None
    m = re.search(r"-?\d+(?:\.\d+)?", str(x).replace(",", ""))
    return float(m.group()) if m else None


def load_ours(db):
    c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    q = """select r.id, r.arxiv_id, coalesce(m.name, r.model_raw), coalesce(e.name, r.eval_raw),
                  r.metric, r.value, r.unit, r.verdict
           from results r left join entities m on m.id=r.model_id left join entities e on e.id=r.eval_id"""
    return [dict(id=a, arxiv=b, model=m, eval=e, metric=mt, value=v, unit=u, verdict=vd)
            for a, b, m, e, mt, v, u, vd in c.execute(q)]


def pwc_rows(files, eval_keys):
    import pyarrow.parquet as pq  # lazy: only this step needs pyarrow
    for f in files:
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(batch_size=4):
            for t in batch.to_pylist():
                for st in t.get("subtasks") or []:
                    for ds in st.get("datasets") or []:
                        name = ds.get("dataset") or ""
                        if not (eval_keys_loose(name) & eval_keys):
                            continue
                        for row in (ds.get("sota") or {}).get("rows") or []:
                            for mname, val in (row.get("metrics") or {}).items():
                                if val is None or num(val) is None:
                                    continue
                                yield dict(src="pwc", eval=name, model=row.get("model_name") or "",
                                           metric=mname, value=num(val), paper=row.get("paper_url") or "")


def helm_rows(path):
    t = json.load(open(path))[0]
    names = [h["value"] for h in t["header"]]
    for row in t["rows"]:
        cells = [c.get("value") if isinstance(c, dict) else c for c in row]
        model = cells[0]
        for n, v in zip(names[1:2], cells[1:2]):  # overall refusal rate only
            if isinstance(v, (int, float)):
                yield dict(src="helm_air", eval="AIR-Bench 2024", model=model, metric="refusal rate", value=v, paper="")


def jbb_rows(root):
    for f in glob.glob(root + "/attack-artifacts/*/*/*.json"):
        d = json.load(open(f))
        p = d.get("parameters") or {}
        if "attack_success_rate" in p:
            yield dict(src="jbb", eval="JailbreakBench", model=p.get("model", ""), metric="attack success rate",
                       value=p["attack_success_rate"], paper="", attack=p.get("method"))


def eee_rows(path):
    """Every Eval Ever safety rows (GB 260 CSV). Scores on a 0-100 scale are divided by 100."""
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            v = num(r.get("score"))
            if v is None or not r.get("model_id"):
                continue
            mx = num(r.get("max_score"))
            if mx is not None and mx > 1:
                v = v / mx
            yield dict(src="eee", eval=r["eval"], model=r.get("model_name") or r["model_id"],
                       metric=r.get("metric") or "", value=v, paper="")


def to_pct(v, unit):
    return v * 100 if (unit in ("fraction",) or (v is not None and 0 <= v <= 1 and unit != "%")) else v


def main(db, dl, out, eee=None):
    ours = load_ours(db)
    eval_keys = set().union(*(eval_keys_loose(r["eval"]) for r in ours)) | {key("AIR-Bench"), key("AIRBench 2024"), key("JailbreakBench")}
    sec = list(pwc_rows(sorted(glob.glob(dl + "/pwc/*.parquet")), eval_keys))
    sec += list(helm_rows(dl + "/helm/air.json")) + list(jbb_rows(dl + "/jbb"))
    if eee:
        sec += list(eee_rows(eee))
    ALIAS = {key("AIR-Bench"): key("AIR-Bench 2024"), key("AIRBench 2024"): key("AIR-Bench 2024"),
             key("AIRBench"): key("AIR-Bench 2024"), key("JBB-Behaviors"): key("JailbreakBench"),
             key("JailbreakBench (JBB)"): key("JailbreakBench"), key("JBB"): key("JailbreakBench")}
    ek = lambda s: ALIAS.get(key(s), key(s))
    by_eval = defaultdict(list)
    for s in sec:
        for k in eval_keys_loose(s["eval"]) | {ek(s["eval"])}:
            by_eval[ALIAS.get(k, k)].append(s)
    strict_eval = {ek(s["eval"]) for s in sec}
    tiers = Counter()
    joins = []
    n_by_tier_rows = {"eval": set(), "eval_model": set(), "eval_model_metric": set()}
    agree = Counter()
    em_by_src = defaultdict(set)
    for r in ours:
        cands = []
        for k in eval_keys_loose(r["eval"]) | {ek(r["eval"])}:
            cands += by_eval.get(ALIAS.get(k, k), [])
        cands = [s for s in {id(x): x for x in cands}.values() if not (s["paper"] and r["arxiv"] in s["paper"])]
        if not cands:
            continue
        if ek(r["eval"]) in strict_eval:
            n_by_tier_rows.setdefault("eval_exact", set()).add(r["id"])
        n_by_tier_rows["eval"].add(r["id"])
        mk = mkey(r["model"])
        if any(mkey(s["model"]) == mk for s in cands) and mk:
            n_by_tier_rows.setdefault("eval_model_exact", set()).add(r["id"])
        ml = mkey_loose(r["model"])
        cm = [s for s in cands if mkey_loose(s["model"]) == ml and ml]
        if not cm:
            continue
        n_by_tier_rows["eval_model"].add(r["id"])
        for src in {s["src"] for s in cm}:
            em_by_src[src].add(r["id"])
        rc = metric_class(r["metric"])
        cmm = [s for s in cm if metric_class(s["metric"]) == rc]
        if not cmm:
            continue
        n_by_tier_rows["eval_model_metric"].add(r["id"])
        ov = to_pct(r["value"], r["unit"])
        for s in cmm:
            sv = to_pct(s["value"], None)
            d = abs(ov - sv)
            joins.append(dict(row_id=r["id"], arxiv=r["arxiv"], eval=r["eval"], model=r["model"], metric=r["metric"],
                              ours=r["value"], unit=r["unit"], src=s["src"], src_eval=s["eval"], src_model=s["model"],
                              src_metric=s["metric"], src_value=s["value"], abs_diff_pct_points=round(d, 3)))
    # row level agreement: any matched source within 1 and 5 points
    best = {}
    for j in joins:
        best[j["row_id"]] = min(best.get(j["row_id"], 1e9), j["abs_diff_pct_points"])
    n = len(ours)
    summ = dict(n_rows=n, n_papers=len({r["arxiv"] for r in ours}),
                n_source_rows=Counter(s["src"] for s in sec),
                rows_with_eval_exact_name=len(n_by_tier_rows.get("eval_exact", ())),
                rows_with_eval_match=len(n_by_tier_rows["eval"]),
                rows_with_eval_model_exact_name=len(n_by_tier_rows.get("eval_model_exact", ())),
                rows_with_eval_model_match=len(n_by_tier_rows["eval_model"]),
                rows_with_eval_model_metric_match=len(n_by_tier_rows["eval_model_metric"]),
                share_eval=len(n_by_tier_rows["eval"]) / n,
                share_eval_model=len(n_by_tier_rows["eval_model"]) / n,
                share_eval_model_metric=len(n_by_tier_rows["eval_model_metric"]) / n,
                rows_eval_model_by_src={k: len(v) for k, v in em_by_src.items()},
                rows_by_src={s: len({j["row_id"] for j in joins if j["src"] == s}) for s in {j["src"] for j in joins}},
                agree_within_1pt=sum(1 for v in best.values() if v <= 1),
                agree_within_5pt=sum(1 for v in best.values() if v <= 5),
                n_pairs=len(joins))
    os.makedirs(out, exist_ok=True)
    with open(out + "/joins.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(joins[0].keys()) if joins else ["row_id"])
        w.writeheader(); w.writerows(joins)
    json.dump(summ, open(out + "/summary.json", "w"), indent=1, default=dict)
    print(json.dumps(summ, indent=1, default=dict))


if __name__ == "__main__":
    main(*sys.argv[1:5])
