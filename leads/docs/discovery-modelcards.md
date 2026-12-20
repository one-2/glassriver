# Discovery: Model cards

This spec says how the catalogue job finds and drafts entries for the Model cards page. The catalogue key is `modelcards`. The fields and kinds are in the GlassBay `docs/catalogs.md`. The scope is in GlassBay `docs/catalogues/modelcards.md` (GB 4).

## Scope

In scope: a model card or system card that the developer of the model published, with at least one safety evaluation that the card reports.

An entry passes when all of these hold.

1. The developer of the model or system published the document.
2. The document reports at least one safety evaluation.
3. A public HTTPS link opens the document without an account.

The developer is the credible source. A technical report by the developer that reports safety evaluations counts as a model card, with kind `other` (decision of 2026-12-16). The reader opens PDF files on the OpenAI, Anthropic and Google card hosts.

Rejection reasons:

| Reason | Use it when |
| --- | --- |
| `not-developer` | Someone other than the developer wrote the document. |
| `no-safety-section` | The document reports no safety evaluation. |
| `login-required` | The document needs an account. |
| `duplicate-version` | An entry for the same card version exists. |
| `export` | The card is a GlassBay-made export of an entry. |

## Sources

| Source | Kind | Review | Handling |
| --- | --- | --- | --- |
| arxiv-modelcards | arxiv | agent | The agent drafts from the abstract and the paper. |
| hf-models-modelcards | hf-hub | human | Leads only. |
| developer-card-pages | manual | human | Leads from `research/seed-leads/developer-card-pages.json`. Every seed sets `review: agent` (user decision of 2026-12-16): the gate judges them and the user reads only what passes. A seed without `review` is a human lead; the gate and the drafter skip it. |

## Drafting

One entry is one document at one version. A later card for the same model is a new entry. Put each covered model in `subjects`. Put the developer in `source.organisation` and the release date in `source.published`. Use `source.evaluator` `developer`. Set `base_model` only when the card covers one open-weights model. Quote only short excerpts.

## Status

The collector and gate rules exist (GR 105). No entry is drafted from them yet.
