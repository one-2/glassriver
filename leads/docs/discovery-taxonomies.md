# Discovery: Taxonomies

This spec says how the catalogue job finds and drafts entries for the Taxonomies page. The catalogue key is `taxonomies`. The fields and kinds are in the GlassBay `docs/catalogs.md`. The scope is in GlassBay `docs/catalogues/taxonomies.md` (GB 3).

## Scope

In scope: a threat model or risk taxonomy for AI systems. Examples: the MIT AI Risk Repository (arXiv:2408.12622) and "Multi-Agent Risks from Advanced AI" (arXiv:2502.14143).

An entry passes when all of these hold.

1. The source classifies AI risks, failure modes or attacks, or describes one pathway to harm in enough detail to name its steps.
2. The classes or steps are explicit: a list, a hierarchy, a matrix or a numbered narrative.
3. A public HTTPS link names the source. A paper or a named organisation stands behind it.

For this catalogue the paper or the page that holds the classification is the release. Code is not required.

Rejection reasons:

| Reason | Use it when |
| --- | --- |
| `no-classes` | The source gives no explicit classes or steps. |
| `policy-document` | The lead is a company safety policy, a regulation or a standard that holds no list of AI risks, failure modes or attacks. The OWASP Top 10 for LLM applications, MITRE ATLAS and the NIST AI RMF and AI 100-2 lists count as taxonomies. |
| `survey-only` | The lead surveys other work and adds no classification of its own. |
| `single-incident` | The lead is one incident. It may belong in Datasets. |
| `benchmark-only` | The lead is a benchmark that uses a taxonomy. It belongs in Evals. |
| `not-credible` | No paper and no named organisation. |

## Sources

| Source | Kind | Review | Handling |
| --- | --- | --- | --- |
| arxiv-taxonomies | arxiv | agent | The agent drafts from the abstract and the paper. |
| openalex-taxonomies | openalex | agent | Same. |
| hf-datasets-taxonomies | hf-hub | agent | Same, from the dataset card. |
| evals-taxonomy-field | manual | human | Leads only. Not scraped. |

## Drafting

One entry is one taxonomy or one named threat model. Versions are one entry. Put the number of top-level categories in `top_level_categories` only when the source states it. Use `Dataset` for a spreadsheet or database, and `Tool` for other sources. `base_model` is null.

## Status

The collector and gate rules exist (GR 105). No entry is drafted from them yet.
