# GR 217: survey of published results sources for MAB evals

Result: **2 of 91 evals entries have a published result for a model that has a MAB card (collaborative-intelligence and SwarmHarm). Both are already on the cards. No source holds a new card-model result for our entries. Decision for Part B: build no reader.**

Scope follows the owner rule YAGNI, KISS, sample before scale. This survey covers the 91 evals entries and the 25 models with a card. It does not cover environments, control or modelorgs entries per entry.

## Definitions

- Card model: a model with a file in `cards/` on `origin/main` of one-2/multiagentbay (25 models, release dates 2026-04-08 to 2026-12-18).
- State-of-the-art (SOTA) model in this document: a card model. This is a working definition. A looser tier (a 2026 frontier model without a card) is named where it appears and is not counted.
- Result for a card model: a number for that model as the subject of the entry's eval, in a paper, a repository, a dataset or a leaderboard. A model used as grader, judge, scanner or attacker is not a result.

## Method

- Entry list: `catalogs/evals/*.json` at `origin/main` (n=91). Fields used: `links`, `source.published`.
- Links per entry: 90 of 91 have an arXiv paper link. 53 GitHub repositories. 20 entries have a Hugging Face dataset or space found through the arXiv id (`/api/arxiv/<id>/repos`). 7 more have Hugging Face models only.
- Repositories: `gh api` for licence, last push, archive flag and file tree. Search of the tree for result-like files (csv, json, md with "result", "leaderboard", "summary").
- Papers: of 91 papers, only 24 were published on or after 2026-04-08. The other 66 cannot hold a card model unless revised later (inferred from dates). For the 24, the arXiv HTML page (`arxiv.org/html/<id>`, 3 s delay) was searched for card model names with a regular expression. Each hit was read in context.
- Aggregators: Epoch AI benchmark data, Every Eval Ever (EEE) datastore, Inspect Evals, HELM, Artificial Analysis, Hugging Face leaderboard spaces. Names of all 224 catalogue entries (all categories) were matched to benchmark names by substring, then each hit was read.
- Rate: 1 s delay between requests to one host. Read-only. No model call. No paid API. No write to Hugging Face. USD spent: 0.

## Sources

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

- 24 papers are dated on or after the first card release. Regular-expression probe of their HTML: one paper reports card models as subjects. It is arXiv 2611.02633 (CIB). It scores Claude Haiku, Opus and Sonnet 5.5, DeepSeek V4.1, Gemini 4, GLM-5.3 and GPT-6 and 6.1. The cards already hold 10 of 25 models for each of the 3 CIB rows.
- SwarmHarm: no arXiv date. Its site reports card models. The cards already hold 12 to 13 of 25 per row.
- Hits that are not subject results:

| Entry (arXiv) | Model named | Role |
|---|---|---|
| contractsim (2608.10475) | Claude Opus 5, Gemini 3.6 Flash, GPT-5.6-Sol | Subjects, but none has a card (looser tier) |
| scheme-coordinated-sabotage (2605.29178) | Claude Opus 5.5, DeepSeek V4.1 Flash, Kimi K3 | Scanner validation, scanner, attacker |
| inter-agent-influence (2611.04556) | claude-sonnet-5 | Grader |
| pro-toecho (2610.15529) | DeepSeek-V4.1-Flash | Judge |
| when-agents-lie | "gpt 6" | False positive from table numbers |

- Repositories with result files (n=17, of 53 repositories): ai-arms-and-influence (21 CSV, licence NOASSERTION), comma, cooperbench, coopeval, decrypto, dpbench (MIT), escalation-risks-wargame, gama-bench (GPL-3.0), hunger-game-debate, inter-agent-influence (MIT), lamen-negotiation, maebe, map-thor, mechanism-norm-emergence, realm-bench, used-car-salesbots (MIT), villagerbench. All name models from the 2024 to 2025 generation (for example gpt-5, claude-sonnet-4, grok-4). None names a card model. The inter-agent-influence results are already in `catalogs/_verified/results.json` (15 rows).
- 38 entries have no GitHub link.
- Hugging Face datasets linked by arXiv id are mostly third-party lists (for example `molmohsen/awesome-ai-agent-papers`). One dataset (`siddharthmb/2026.AC.Copy-Coordination-Battery`) names claude-opus-5, sonnet-5 and fable-5. It links to secret-collusion by citation only and runs a different experiment. Rejected.
- Keyword search on Hugging Face spaces and datasets (multi-agent, collusion, negotiation, hanabi) returned only noise. This is not an exhaustive search.

## Count answer

| Measure | Value | n |
|---|---|---|
| Evals entries with a published result for a card model | 2 | 91 |
| Of those, already on the cards | 2 | 2 |
| Evals entries with a result for a 2026 frontier model without a card (looser tier) | 1 more (contractsim) | 91 |
| New card-model values found in any source | 0 | 25 models x 14 rows |

The cards hold 350 values: 82 sourced, 257 none, 11 placeholder. All 82 sourced values come from swarmharm.com (51), arxiv.org (30) and generality.org (1).

## Part B decision

I do not build a reader. The rule is: build one only if one source holds results for current frontier models on our entries. The survey finds no such source.

- Epoch has current frontier models but 0 matched entries.
- EEE and Inspect have 0 true matches.
- The only sources with card models on our entries are the CIB paper, the CIB repository and swarmharm.com. Their card-model values are already on the cards.
- Upstream CIB files list 12 models. Six are card models already sourced. The rest have no card.

A reader would add no new value now. The test that would change this decision: a new frontier card appears, or one of the sources above adds a card model. A repeat of this survey on those two sources takes about 20 minutes and no model call.

## Inferred / assumed

- Inferred: papers dated before 2026-04-08 contain no card model. A revised version could break this.
- Assumed: "card model" is the right definition of SOTA for this goal.
- Assumed: a regular expression on arXiv HTML finds subject models in a paper. It finds names in text and tables. It misses a figure-only result.
- Assumed: a name match by substring finds an entry in an aggregator. A renamed benchmark is missed.

## Not checked

- Environments, control and modelorgs entries per entry (narrowed scope). They were only name-matched to Epoch, EEE and Inspect (0 true matches).
- Two papers: favorbench (2610.31985) and multi-llm-semantic-collapse (2605.17193). Their arXiv HTML returns 404.
- Paper tables beyond the HTML regular expression. Results that exist only in a PDF figure.
- Artificial Analysis benchmark list. HELM scenario list.
- Project sites other than cooperbench.com and swarmharm.com.
- Licence of the zou-group repository and the swarmharm.com terms.
- Hugging Face keyword search is not exhaustive.
- No second method confirms the count of 2. The regular-expression probe is one method.
