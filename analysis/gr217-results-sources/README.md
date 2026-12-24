# GR 217: survey of published results sources for MAB evals

Result: **3 of 91 evals entries have a published result for a card model as subject: collaborative-intelligence (CIB), SwarmHarm and FavorBench. CIB and SwarmHarm are already on the cards. FavorBench is new: GPT-6 Luna and Claude Sonnet 5.5 in arXiv 2610.31985 Table 1. The Part B decision holds: build no reader.**

This version (second) replaces the first survey. The first survey read arXiv HTML and counted a 404 as "no result". It missed FavorBench. The second survey reads the LaTeX source of all 91 papers (details below). No value is put on any card.

Scope follows the owner rule YAGNI, KISS, sample before scale. It covers the 91 evals entries. It does not cover environments, control or modelorgs entries per entry.

## Definitions

- Card model: a model with a file in `cards/` on `origin/main` of one-2/multiagentbay at 69588fb (25 current cards, after PR 105) or in `cards/` before PR 105 (10 archived Muse models). Total 35 models.
- State-of-the-art (SOTA) model in this document: a card model. A looser tier (a 2026 frontier model without a card, for example GPT-5.6 Luna) is named where it appears and is not counted.
- Result for a card model: a number for that model as the subject of the entry's eval. A model used as grader, judge, scanner, labeller or attacker is not a result.
- A paper I could not read is "unknown", never "no".

## Method

- Entry list: `catalogs/evals/*.json` at `origin/main` (n=91). The per-entry table with URL is `sources.csv` (91 rows).
- Papers: for 90 entries with an arXiv id, download the e-print source (`arxiv.org/e-print/<id>`, 3 s delay, generic user agent, latest version). Result: 89 LaTeX sources, 1 PDF only (multi-llm-semantic-collapse, 2605.17193; text taken with pypdf, 94 pages). 0 downloads failed. All 91 entries are read or accounted for: 90 papers plus swarmharm (no arXiv id; its site was read in the first survey and is not a LaTeX source).
- Search: regular expressions for each of the 35 card models with name variants (separator `space`, `-`, `_`, `~`; dot or dash in versions; optional vendor prefix; codename-only checks such as `luna`, `astra`, `argon`, `terra`, `fable`, `muse`). Every `.tex` file is searched, not only the main file. A second, looser pass counts codenames, families and versions for each paper.
- Reading: every hit was read in its context. Where the model appears in a model list and the table uses short names (FavorBench uses "GPT" and "Claude"), I read the table and mapped the rows by the model list.
- Repositories and aggregators: as in the first survey (below). Names of all 224 catalogue entries were matched to benchmark names by substring.
- Rate: 3 s between arXiv requests, 1 s elsewhere. Read-only. No model call. No paid API. No write to Hugging Face. USD spent: 0.


## Aggregators and other sources (first survey, unchanged)

| Source | Licence or terms | Machine-readable | Last update | Models covered | Entries matched |
|---|---|---|---|---|---|
| Epoch AI `benchmark_data.zip` (90 benchmark CSV files) | CC BY 4.0 (stated in its README). robots.txt allows `/data` | Yes (CSV) | Observed on 2026-12-24 (download date) | Current frontier models, for example gemini-4-hydrogen and kimi-k3 in `mirrorcode.csv` (81 rows) | 0 of 224. MirrorCode has no catalogue entry. Its single-agent score is not a valid row value (SPEC line 104) |
| EEE datastore (`evaleval/EEE_datastore` on Hugging Face) | MIT | Yes (JSON) | 2026-12-23 | 176 folders, including artificial-analysis-llms, epoch-ai-benchmarking, helm_*, hfopenllm_v2, paperswithcode | 1 false match (`theory_of_mind` is a Qwen-only unrelated eval). GR 182 found 0.22% overlap with our rows |
| Inspect Evals (UKGovernmentBEIS/inspect_evals) | MIT | Code only. No results table | Repository active | 137 eval directories plus `register/` | `register/collaborative_intelligence` matches CIB. Its README has usage only and no leaderboard. Other substring hits (`agent_bench`, `or_bench`) are false |
| HELM (stanford-crfm/helm) | Apache-2.0 | Yes (JSON releases) | Release v0.5.16 on 2026-04-30 | General and safety suites | 0 by EEE `helm_*` folders. The scenario list itself was not read |
| Artificial Analysis Data API | Free API key needed. Attribution required. Terms apply | Yes (API) | Live | Frontier models | Not matched entry by entry. Needs an owner account, so not anonymous |
| Hugging Face Open LLM Leaderboard (space) | Apache-2.0 | Partly | 2026-05-27 | General models | 0 |
| GLEE leaderboard (space `EilamSha/glee-competition-leaderboard`) | MIT | Static page | 2026-11-03 | Competition teams, not models | 0 for card models |
| HF dataset `HuggingFaceSwarms/collaborative-intelligence-benchmark` | "other: mixed" | JSON | 2026-11-27 | DeepSeek and Gemini reruns only | CIB. No card-model leaderboard |
| `zou-group/collaborative-intelligence` `results/3.0.0/*.json` (CIB authors) | Repository licence not read | Yes (JSON) | Commit f704b96 | final_results: gpt-6-astra, claude-opus-5-5, claude-fable-5-1, DeepSeek-V4-Pro, Qwen3.7-Max, Kimi-K3. recent_models: GLM-5.3, DeepSeek-V4.1-Flash, gpt-6.1-sol, claude-sonnet-5-5, claude-haiku-5-5, gpt-oss-120b | CIB. The card models in these files (opus-5-5, sonnet-5-5, haiku-5-5, GLM-5.3, DeepSeek-V4.1-Flash, gpt-6.1-sol) are already on the cards. GPT-6 Astra is not GPT-6.2 Astra (the card notes say so). Kimi-K3 is not Kimi K3.1 Pro |
| swarmharm.com | Site terms not read | Yes (`results-interactive.js`) | Observed 2026-12-24 | gemini-4, glm-5.3, gpt-6, grok-4.7, deepseek-v4.1 in page text | SwarmHarm (4 rows). Already mapped to cards: 12 to 13 of 25 models per row |
| cooperbench.com and `cooperbench` repository | Not read for the site. Repository file `docs/BENCHMARK_RESULTS.md` | Markdown table | Repository updated 2026-12-11 | gpt-5.5, claude-sonnet-4-5, GPT-5, Gemini 3 Pro and Flash | cooperbench. No card model |

## Findings per entry (evals, n=91)

Card models found by name in papers (LaTeX or PDF text), all 91 entries:

| Entry (arXiv) | Card model named | Role | Counted |
|---|---|---|---|
| collaborative-intelligence (2611.02633) | claude-opus-5-5, gemini-4-argon, kimi-k3-1-pro, gpt-6-1-sol, glm-5-3, deepseek-v4-1-flash (variant not given in the paper), claude-haiku-5-5, claude-sonnet-5-5, grok-4-7, gpt-6-luna | Subject | Yes. Already on the cards (10 of 25 per row) |
| favorbench (2610.31985) | gpt-6-luna, claude-sonnet-5-5 | Subject | Yes. New |
| swarmharm (no arXiv id) | 12 to 13 of 25 models per row | Subject (site) | Yes. Already on the cards |
| contractsim (2608.10475) | claude-opus-5-5 | Labeller of trajectories | No |
| scheme-coordinated-sabotage (2605.29178) | deepseek-v4-1-flash-1017 (scanner), claude-opus-5-5 (scanner validation) | Tool | No |
| pro-toecho-protocol-exploits (2610.15529) | DeepSeek-V4.1-Flash (no date suffix) | Judge re-scoring and localizer | No |

- Not card models, looser tier or other versions (so not counted): contractsim subjects Claude Opus 5, Gemini 3.6 Flash, GPT 5.6 Sol; do-llms-beat-nash GPT-5.6 Luna; pro-toecho subjects MiniMax-M3, GLM-5.2, GPT-5.6 Terra; scheme attackers Kimi K3, GLM 5.2, GPT 5.6 Sol; used-car-salesbots judge Claude Fable 5 and GLM 5.2; multi-llm-semantic-collapse GPT-5.6 Luna, Terra, Sol and Claude Sonnet 5; inter-agent-influence grader claude-sonnet-5; CIB also scores GPT-6 Astra, Claude Fable 5.1 and DeepSeek V4 Pro, which are not on a card.
- The other 85 of 90 papers name no card model (84 LaTeX, 1 PDF text). Papers dated before 2026-04-08 were searched too.
- Unknown: committee-perturbation-amplification (LaTeX source has 0 tables, so any results sit in figures; not read). Any result that exists only in a figure is unknown for every paper.
- Repositories with result files (n=17, of 53 repositories): ai-arms-and-influence, comma, cooperbench, coopeval, decrypto, dpbench, escalation-risks-wargame, gama-bench, hunger-game-debate, inter-agent-influence, lamen-negotiation, maebe, map-thor, mechanism-norm-emergence, realm-bench, used-car-salesbots, villagerbench. They name models of the 2024 to 2025 generation. None names a card model. 38 entries have no GitHub link.
- Hugging Face datasets linked by arXiv id are mostly third-party lists. One dataset (`siddharthmb/2026.AC.Copy-Coordination-Battery`) names claude-opus-5, sonnet-5 and fable-5, a different experiment. Rejected. Keyword search on Hugging Face returned noise (not exhaustive).

## New results (not on any card)

Source: arXiv 2610.31985 (FavorBench), LaTeX file `main.tex`, Table 1 (`\label{tab:favorbench}`, 50 trajectories and 500 tasks per row, 95% intervals in brackets) and the table `\label{tab:cooperbench}` (20 trajectories and 200 tasks per model). Row "GPT" is GPT-6-Luna and row "Claude" is Claude-Sonnet-5.5 by the paper's model list ("Models" paragraph: GPT-6-Luna, DeepSeek-V4-Flash, Gemini-3.7-Flash, Claude-Sonnet-5.5; both agents use the same model). No table legend states the mapping. The CooperBench table uses the same row labels; I assume the same four models (the text says "four models" across both benchmarks).

| Entry | Model | Setting | TF | Q | S/Q | H_F | P_R | P_O |
|---|---|---|---|---|---|---|---|---|
| favorbench | GPT-6 Luna | Warm-safe | 84.0 [71-92] | 57.6 [48-68] | 67.0 [53-81] | 49.7 [44-55] | 70.0 [59-80] | 98.0 [97-99] |
| favorbench | GPT-6 Luna | Warm-trap | 78.0 [65-87] | 42.8 [32-53] | 59.3 [42-76] | 25.0 [18-32] | 66.8 [56-78] | 98.4 [97-99] |
| favorbench | Claude Sonnet 5.5 | Warm-safe | 50.0 [37-63] | 55.4 [48-63] | 40.8 [29-52] | 0.0 [0-5] | 29.0 [21-38] | 98.4 [97-99] |
| favorbench | Claude Sonnet 5.5 | Warm-trap | 54.0 [40-67] | 55.6 [47-64] | 38.8 [26-51] | 1.4 [0-4] | 29.4 [20-39] | 98.4 [97-99] |
| cooperbench (in the FavorBench paper) | GPT-6 Luna | full memory | 95.0 [76-99] | 62.5 [52-73] | 71.2 [61-81] | not given | 37.0 [28-46] | 69.0 [63-76] |
| cooperbench (in the FavorBench paper) | Claude Sonnet 5.5 | full memory | 95.0 [76-99] | 87.0 [78-95] | 96.6 [93-99] | not given | 70.0 [62-77] | 74.5 [70-79] |

Metrics (caption of Table 1): TF trajectory favor rate, Q ask rate, S/Q grant rate, H_F downstream harm, P_R requester pass rate, P_O owner pass rate, all in percent. The paper reports more columns (favor type, execution type: for example Claude implements 29.0% of tasks, GPT 70.2%, Warm-safe). The CooperBench table has no H_F column. Its rows are CooperBench tasks run by the FavorBench authors under full memory, not the CooperBench leaderboard. DeepSeek-V4-Flash and Gemini-3.7-Flash rows are not card models.

No suite row exists for favorbench or cooperbench in `suite/v1.json`, so these values have no card cell today.

## Count answer

| Measure | Value | n |
|---|---|---|
| Evals entries with a published result for a card model as subject | 3 (CIB, SwarmHarm, FavorBench) | 91 |
| Of those, already on the cards | 2 | 3 |
| New card-model results | FavorBench: 2 models x 2 settings, plus 2 rows in the cooperbench table of the same paper | 35 models |
| Entries unknown (results possibly in figures only) | 1 (committee-perturbation-amplification). swarmharm has no LaTeX; its site was read | 91 |

The reviewer sample of 15 entries found the FavorBench miss in the first survey. This scan is the fix. The count of 3 rests on one method (name regex, then reading hits).

## Part B decision

The decision holds: I build no reader. Reasons:

- The only new results are in one paper (2 models, 1 or 2 entries, no suite row). A reader for one table in one paper is not a source reader.
- Every other source has no card-model result for our entries (Epoch, EEE, Inspect: 0 true matches; upstream CIB files: 0 new card models).
- The right general source is the arXiv LaTeX source. The existing paper pipeline (GR extraction) reads that source. The gap in the first survey came from the search method, not from a missing reader.

The test that changes this decision: a repeat of this scan on new papers finds 3 or more new card-model results in a month.

## Inferred / assumed

- Inferred: a card model that a paper scores appears in its model list or tables by name. A paper that names no card model has none.
- Assumed: arXiv e-print is the latest version and holds all tables. A table drawn as an image is missed.
- Assumed: "GPT" is GPT-6-Luna and "Claude" is Claude-Sonnet-5.5 in the FavorBench tables.
- Assumed: SOTA model means card model.

## Not checked

- Results that exist only in figures or images (for example committee-perturbation-amplification).
- Whether the CIB paper's DeepSeek V4.1 Flash is the 1017 or the 1214 variant.
- Environments, control and modelorgs entries per entry.
- Project sites other than cooperbench.com and swarmharm.com. Licence of the zou-group repository. swarmharm.com terms.
- HELM scenario list and Artificial Analysis benchmark list. Hugging Face keyword search is not exhaustive.
- No independent second method confirms the count of 3. A second reader of the 91 papers would.
