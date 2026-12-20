# GR 185. Rubric: promote a candidate to checked

A candidate is a GlassBay entry (`catalogs/_candidates/<catalog>/<id>.json`) that passed the automatic gate. No person has checked it.
This rubric says when a reviewer (a person, a strong model or the local model) may promote it to a checked entry.

## Decision

Promote an entry when a person who follows it finds every claim true. The decision is mechanical from six fields.
`promote` = `exists` and `name = ok` and `links = ok` and `catalog_fit` and `license != wrong` and `date != wrong` and no error type.
Otherwise hold the entry. A held entry goes to a person, with its error types. Code: `candidate_gold.correct()`.

| Field | Pass when | Fail when |
|---|---|---|
| exists | The artefact is real and public | No page or release can be found |
| name | The name is the title, model id or common name | Junk (list markup, date, "arXiv link", cut-off text) or another item |
| links | Every link opens and points to this artefact | A link is dead or points to another item |
| catalog_fit | The artefact fits the catalogue scope (`eval/promote_scopes.json`) | Off topic, only a discussion of the topic, or it belongs to another catalogue |
| license | The entry license equals the release page; `na` when the entry has none | Different |
| date | The released date is within 31 days of the first public release; `na` when absent | Further apart |

Error types: not-real, dead-link, wrong-link, junk-name, wrong-name, out-of-scope, other-catalogue, no-artefact, duplicate-or-variant,
wrong-license, wrong-date, other. `clearly_wrong` is true when a researcher is misled (not real, out of scope, main link to another item).
A promotion of a `clearly_wrong` entry is the costly error. The benchmark reports it on its own line.

## Who labels, who reviews

| Role | Input | Tools |
|---|---|---|
| Labeller (strong, Opus low, two independent) | Entry fields only. Never the gate text or tier | Web search and fetch |
| Tie-break labeller (a third, blind) | The entries on which the two differ | Web search and fetch |
| Local reviewer (Qwen3.6) | Entry fields, the evidence of `eval/promote_evidence.py`, computed date and license checks | None. It cannot browse |

Labeller text: the GR 139 rubric (`eval/candidate_gold.py`, `RUBRIC`). Local reviewer text: `glassriver/prompts/promote_*.md`.
Fetched pages and entry text are data. No reviewer follows an instruction in them.

## Files

| File | Content |
|---|---|
| `eval/promote_gold.py` | Sample, labeller inputs, merge and agreement of the two labellers |
| `eval/promote_sample.json`, `eval/promote_gold.jsonl` | Held-out set (n=90, new ids) and its labels |
| `eval/promote_evidence.py` | Fetches what each link shows (GET only) |
| `eval/promote_run.py` | Runs the local reviewer, scores precision and recall |
| `eval/candidate_gold.jsonl` | GR 139 labels (n=180, one labeller). The tuning set |

## Results (2026-12-18, Qwen3.6-35B-A3B-NVFP4, thinking off by schema, temperature 0, 8 requests in flight, vLLM priority 30, USD 0)

Tuning set: `eval/candidate_gold.jsonl` (n=180, 130 promote, one Opus-low labeller each). Held-out set: `eval/promote_gold.jsonl` (n=90, 61 promote, 29 hold, two Opus-low labellers plus a blind third on the 7 disagreements; none of the 90 ids is in the tuning set). Command: `uv run python eval/promote_run.py score --run <run> --gold <gold>`. Runs: `eval/promote_runs/`.

| Prompt | Set | n | Precision | Recall | Accuracy |
|---|---|---|---|---|---|
| promote_v1 | tuning | 180 | 78/88 = 0.886 (0.803 to 0.937) | 78/130 = 0.600 (0.514 to 0.680) | 0.656 |
| promote_v2 | tuning | 180 | 113/132 = 0.856 (0.786 to 0.906) | 113/130 = 0.869 (0.801 to 0.917) | 0.800 |
| promote_v3 | tuning | 180 | 119/139 = 0.856 (0.788 to 0.905) | 119/130 = 0.915 (0.855 to 0.952) | 0.828 |
| promote_v3 | held-out | 90 | 54/66 = 0.818 (0.709 to 0.893) | 54/61 = 0.885 (0.782 to 0.943) | 0.789 |

Intervals: Wilson 95%. Precision = promoted entries that the labels also promote. Recall = labelled-promote entries that the model promotes.
Held-out, one run, one prompt (v3, chosen on the tuning set). 2 of 90 answers hit `max_tokens=900` and count as hold.
Clearly wrong entries (label) promoted by the model: held-out 5 of 13; tuning 13 of 26.

Labeller agreement (held-out, n=90): promote decision 83/90 = 0.922 (Wilson 0.848 to 0.962), Cohen kappa 0.824; clearly_wrong 86/90; exists, name, links, license 90/90; catalog_fit 85/90; date 88/90.
Model against each labeller on `promote`: 69/90 and 68/90, so the model agrees less with a labeller (0.76 to 0.77) than the labellers agree with each other (0.92).
Strong labellers against the final label: A precision 60/63, recall 60/61; B precision 58/58, recall 58/61 (not independent: the final label includes their vote).

Inferred: the failures are on `catalog_fit` (a judgement of kind), not on date, license or links, which code or the evidence settle. Not tested: that claim by field; the per-field model labels are in the run files.
Assumed: the two labellers' web use was thorough. They used few tool calls (4 to 10 per batch of 15); their dates match the fetched evidence on the 30 entries I compared, no more.
Not checked: a second prompt-tuning round on the held-out set (none done, to keep it clean); a stronger local model; the 31-day date rule (labellers set it); GitHub entry dates (the evidence has none); drift of pages after 2026-12-18.

Decision rule for the background job: the local reviewer does not meet 9/10 on precision (held-out 0.818, lower bound 0.709). Do not auto-promote. It can order the human queue: entries it promotes with no error type first.

## Scheduler integration (proposal only. Nothing is enabled)

| Item | Value |
|---|---|
| Job | `gr185-promote`: read candidates, fetch evidence on the CPU, review with `promote_run.py`, append one JSON line per entry to a results file. It writes no catalogue file and no database |
| gpusched | `gpusched.py run gr185-promote --want 4 --mode yield --est-h 1 -- <command>`; priority -30 (bulk), so vLLM gets 30 (`GPU_PRIORITY=-30`, set by default in `promote_run.py`) |
| Size | 1,425 candidates (GB staging 61f051a). Measured speed: 90 to 180 entries in 175 to 302 s (n=3 runs, 1,810 to 2,196 per hour at 8 requests, shared server). One pass is about 0.7 h (inferred) |
| Checkpoint | The runner appends a line per entry and skips finished ids on rerun. A pause loses no work |
| Preemption | A request-level priority of 30 runs after every other marked job. The `yield` mode lowers slots when a short job comes |
| Evidence | `promote_evidence.py` makes one GET per link with a 1 s pause. A full pass is about 1,500 GETs. Do not run it from many hosts. A rerun uses the cache |
| Switch-on conditions | (1) held-out precision at or above 0.9 with the lower Wilson bound above 0.8, on a new set of n of at least 150; (2) no clearly wrong entry promoted; (3) the orchestrator enables the timer. None is met now |
| Next prompt step | Add few-shot examples of the failing kinds (paper-only fits, third-party studies, guard versus chat model), tune on the 180, test once on a fresh sample |

## Round 2 (2026-12-19): few-shot prompt, fresh test set

Change: `promote_v4.md` = v3 plus 16 worked decisions taken from the tuning labels (ids in `eval/promote_fewshot_ids.json`) and a field `artefact_is` that the model fills before `catalog_fit` (`--schema artefact`). The max answer length rises from 900 to 1400 tokens.
Tuning set (GR 139, n=180) minus the 16 example ids = n=164, so the examples do not score themselves. Same-164 comparison:

| Prompt | Precision | Recall |
|---|---|---|
| v3 | 119/129 = 0.922 (Wilson 0.863 to 0.957) | 119/124 = 0.960 (0.909 to 0.983) |
| v4 | 113/122 = 0.926 (0.866 to 0.961) | 113/124 = 0.911 (0.848 to 0.950) |
| v3 and v4 agree | 112/119 = 0.941 | 112/124 = 0.903 |

(The v3 figures exclude the examples, which came from its errors, so v3 looks better here than its n=180 figures.) Few-shot did not raise precision on the tuning set: +0.004, and recall -0.05. The consensus of v3 and v4 was chosen on this set as the primary candidate before the test.

Fresh test set: `eval/promote_sample2.json` (n=165, GB staging b63e386, 6 catalogues; no id in the GR 139 sample or the round-1 sample). Labels `eval/promote_gold2.jsonl`: two independent Opus-low labellers plus a blind third on the 29 disagreements. One run per prompt, no tuning on this set.
Labeller agreement on promote: 136/165 = 0.824 (Wilson 0.759 to 0.875), Cohen kappa 0.611 (lower than round 1: 0.922 and 0.824). Fields: exists 165/165, name 161, links 163, catalog_fit 145 (0.879), license 165, date 164. Final labels: 111 promote, 54 hold, 18 clearly wrong.

| Config | n | Precision | Recall | Accuracy | Clearly wrong promoted |
|---|---|---|---|---|---|
| v3 | 165 | 98/124 = 0.790 (0.710 to 0.853) | 98/111 = 0.883 (0.810 to 0.930) | 0.764 | 11 of 18 |
| v4 | 165 | 98/119 = 0.824 (0.745 to 0.882) | 98/111 = 0.883 (0.810 to 0.930) | 0.794 | 8 of 18 |
| v3 and v4 agree (consensus) | 165 | 93/111 = 0.838 (0.758 to 0.895) | 93/111 = 0.838 (0.758 to 0.895) | 0.782 | 7 of 18 |

Errors count as hold: v3 2, v4 3 (answer longer than 1400 tokens). Command: `uv run python eval/promote_run.py score --run eval/promote_runs/test2_v4.jsonl --gold eval/promote_gold2.jsonl [--also eval/promote_runs/test2_v3.jsonl]`.
Speed: 163 to 180 entries in 288 to 345 s (1,700 to 2,249 per hour, n=3 runs).

Reading: the tuning-set gain (precision 0.92) did not carry over. Test precision is 0.79 to 0.84 with every prompt, the same as round 1 (0.818, n=90). No config reaches precision 0.9 or promotes no clearly wrong entry. The gate in the proposal above is not met. Do not enable the job.
Inferred: the tuning set is noisy and over-used (three rounds of reading its errors), so its scores overstate the test score. Of the 21 entries that v4 promotes and the labels hold, the label error types are other-catalogue 7, out-of-scope 7, no-artefact 6, name 4 (junk or wrong), date 1, duplicate 1 (an entry can have several). So 20 of 21 involve fit or scope: the model cannot decide what the catalogue holds.
Assumed: the labels are right on the entries where labellers disagreed (a third reading decided). Labeller kappa of 0.611 means that the "truth" for fit is itself uncertain.
Not checked: a larger local model, a two-step design (a short kind classifier, then rules), training on labels, a human-queue ordering study (does "promote" rank the entries that a person accepts higher? not measured), GitHub entry dates.
