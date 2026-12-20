# GR 49: multi-agent eval runners and inspect_harbor (desk research)

Method: read public README and docs pages by WebFetch and WebSearch on 2026-12-16. No package installed. No model run. USD 0. Each fact comes from one page read by a small summariser model. I did not read source code. Treat all rows as observed-from-docs, not verified by running.

## Answer

| Question | Answer |
|---|---|
| Runner for multi-agent evals | Inspect AI plus ORBIT (Apache-2.0, built on Inspect). |
| Runner for container agent tasks | Inspect AI plus inspect_harbor (MIT). |
| Is inspect_harbor multi-agent? | Not stated in its docs. It maps one Harbor task to one Inspect sample and uses one ReAct agent by default. Inferred: single agent. |
| Run a pilot now? | Not done. It needs `pip install`, which is denied. Needs user approval. |

## Findings

| Tool | What it is | License | Maturity signal | Multi-agent | Sandbox |
|---|---|---|---|---|---|
| inspect_harbor (meridianlabs-ai) | Runs Harbor tasks as Inspect tasks. Needs Python 3.12+, Docker. | MIT | 30 stars, 252 commits, versions to 0.7.2 on PyPI; README asks for `>=1.0`; releases before 1.0 pin conflicting dependencies | Not stated | Docker default, or any Inspect sandbox provider |
| Harbor (harbor-framework) | Framework for agent evals and rollouts. From the Terminal-Bench authors. Official harness for Terminal-Bench 2.0. | Apache-2.0 | about 8.1k stars | Not stated | Docker local; Daytona, Modal and others by `--env` |
| ORBIT (wlanderson0) | Multi-agent safety and security evals on Inspect. Sets topology, memory, scheduling, roles. 11 integrations in 5 families (SWE-Bench, OSWorld/OS-Harm, BrowserART, tau2-Bench, JiraTicket and others). | Apache-2.0 | 60 stars, 65 commits, release 2.2.0 (2026-11-20). Pins a development commit of Inspect. | Yes, its purpose | Inspect sandboxes. Channel permissions do not isolate shared files or Python tools. |
| MASEval (parameterlab) | Library that wraps existing multi-agent systems (smolagents, LangGraph, LlamaIndex) and collects traces. | MIT | 45 stars, 84 commits | Yes | Not stated |
| Inspect AI built-ins | `handoff()`, `as_tool()`, `run()`, `as_solver()` for multi-agent designs. | not checked | UK AISI standard | Yes | Docker Compose, Kubernetes plugin, Proxmox VM plugin |

## Details that matter for glassland

1. Inspect multi-agent: handoff shares history; `as_tool()` passes one string; `run()` works on a copy, so from a solver copy `messages` and `output` back into `TaskState` or the scorer sees nothing. Inspect docs advise a baseline `react()` agent first, because multi-agent designs often do not beat it.
2. ORBIT known limits (its README): BrowserART and desktop have scoring limits; integration present does not mean the scorer is validated; start with JiraTicket; Inspect is pinned to a dev commit, so it can conflict with the version in our pilot.
3. Isolation: AISI says Inspect runs outside the sandbox and sends only model-requested commands. Use Proxmox VMs for high-risk evals. Our host Docker is rootful (GR 49 pilot comment), so cyber or untrusted-code tasks need rootless Docker or a VM first. Egress control mechanism is not described in the pages I read.
4. A search result snippet says MASEval rates Inspect as weak on "multiple cooperating agents". ORBIT, which builds on Inspect, shows Inspect can host them with extra scheduling code.
5. Searches for Vivaria, MALT and AgentBench returned nothing. The GR 49 memo says METR moved from Vivaria to inspect_ai. I did not verify that claim.

## Not checked

- Any code, tests or install. Pin conflicts between inspect_harbor, ORBIT and inspect_evals are unknown.
- inspect_harbor dataset catalog and counts (the docs page links to a registry I did not read).
- Whether Harbor tasks run with a local or proxy model endpoint.
- Network egress options. Resource and timeout settings.
- MASEval and ORBIT result quality.
- Alternatives I did not search: AgentBench, tau-bench harness, OpenHands, SWE-rex.

## Next test (needs approval to install packages)

In a fresh venv in a worktree: `pip install inspect-harbor` and `inspect eval inspect_harbor/hello_world` with the capped proxy and `anthropic/claude-haiku-5.5`, n=5 samples, 2 runs. Then check coexistence with `inspect_evals` and ORBIT, which pins a dev Inspect. Expected cost under USD 0.10 (assumed).

## Sources

- https://github.com/meridianlabs-ai/inspect_harbor
- https://meridianlabs-ai.github.io/inspect_harbor/
- https://github.com/harbor-framework/harbor
- https://github.com/wlanderson0/orbit and https://arxiv.org/abs/2609.33102
- https://github.com/parameterlab/MASEval
- https://inspect.aisi.org.uk/multi-agent.html
- https://aisi.gov.uk/blog/the-inspect-sandboxing-toolkit-scalable-and-secure-ai-agent-evaluations
