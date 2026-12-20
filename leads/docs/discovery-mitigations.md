# Discovery: Mitigations

This spec says how the catalogue job finds and drafts entries for the Mitigations page. The catalogue key is `mitigations`. The fields and kinds are in the GlassBay `docs/catalogs.md`. The scope is in GlassBay `docs/catalogues/mitigations.md` (GB 2).

## Scope

In scope: a named method, protocol or system that acts on an AI model's actions, outputs or reasoning to prevent or detect bad behaviour. Examples: trusted monitoring, defer to trusted, chain-of-thought monitoring, sandboxes, permission systems, runtime defences against prompt injection and human approval flows.

An entry passes when all of these hold.

1. The release describes a method, protocol or system that acts on a model's actions, outputs or reasoning.
2. The source names the bad behaviour it targets and says when the mitigation acts.
3. A public HTTPS link names the release. A paper or a named organisation stands behind it.

For this catalogue a public paper that describes the method in enough detail is the release. Code is not required.

Rejection reasons:

| Reason | Use it when |
| --- | --- |
| `no-threat` | The source names no bad behaviour that it targets. |
| `classifier-only` | The lead is a released classifier, rule set or safety-monitor model (weights or an API that flags unsafe input, output or actions). It belongs in Guardrails. Mitigations holds methods and protocols. |
| `training-only` | The method changes training and does not act at run time or on outputs. |
| `no-method` | The lead is an opinion, a position, a survey or a policy document with no method. |
| `evaluation-only` | The lead tests a mitigation or attacks one and proposes none. It belongs in Evals. |
| `not-credible` | No paper and no named organisation. |

## Sources

| Source | Kind | Review | Handling |
| --- | --- | --- | --- |
| arxiv-mitigations | arxiv | agent | The agent drafts from the abstract and the paper. |
| openalex-mitigations | openalex | agent | Same. |
| github-mitigations | github-search | agent | Same. |
| alignment-forum-control | html | human | Leads only. Not scraped. |

## Drafting

One entry is one named method or protocol. A paper that compares five protocols gives five entries only when each has its own name. Fill `threat`, `stage` and `oversight` from the source. Use `Tool` for software. Use `Guardrail` only when the entry is also a released guardrail. Leave `base_model` null.

## Status

The collector and gate rules exist (GR 105). No entry is drafted from them yet.
