# Elodin Workbench Engineering Wiki

Karpathy-style persistent knowledge index. Raw source materials remain in `upstream/elodin/` and `.harness/IMMUTABLE_MISSION.md`.

## Core Pages
- [[research-synthesis]] — Actionable engineering synthesis from Rieseberg, Anthropic harness/tools/skills/evals, Karpathy LLM Wiki, SWE-agent, AWM, GEPA, CMU `2607.08938`, HarnessOpt-Bench `2608.06301`, Cost-Efficient Harnesses `2611.12122`, and HarnessFlow `2611.06254`.
- [[elodin-internals]] — Empirically verified Elodin v0.21.1 internals (`elodin`, `elodin-db`, `nox-py`, `elodin.ui`, KDL schematics, `elodin monte-carlo`, `ELODIN_SCREENSHOT`).
- [[failed-approaches]] — Recorded failed attempts, empirical traps, and known limitations.
- [[harness-distillation]] — Empirical V1 -> V2 -> V3 distillation log from `gpt-6-luna` trajectories.
- [[post-training-harness-principles]] — RLVR, Agent-RLVR, GEPA, and Test-Time Harness Evolution principles compiled into V4 runtime software.
- [[chatgpt-mcp-integration]] — Zero-hosting architecture for running local open-source Elodin Foundry in ChatGPT Web Chat Mode via Streamable HTTP MCP + `openai/tunnel-client` / `cloudflared` + Apps SDK widgets.
- [[v5-frontier-agent-research]] — 2025–2026 frontier research synthesis (ACE `2510.04618`, Auto-Ontology / Palantir AIP, AlphaEvolve / Karpathy loops, Agency `2611.12122`, CMU `2607.08938`, Meta-Harness `2603.28052`, HarnessFlow `2611.06254`).
- [[v5-frontier-benchmark-research]] — Frontier benchmark credibility synthesis (Anthropic Evals 2026, Berkeley RDI anti-exploitation, SWE-bench Pro V2, τ-bench, METR time-horizon, statistical rigor).
- [[selene-master-project-plan]] — Frontier 6-turn ChatGPT Web Chat Mode (`GPT-6.2`, `$0` API spend) master project protocol (Project SELENE-6DoF).

## Architecture Decisions
- `../adrs/ADR-001-architecture.md` — Separable companion + typed semantic tools + MCP + native Elodin Editor integration.
- `../adrs/ADR-002-v4-distillation-and-showcase.md` — V4 RLVR/GEPA upgrades, Monte Carlo & GNC analytics, Streamable HTTP MCP, and 10-case human-prompted showcase.
- `../adrs/ADR-003-v5-frontier-elevation.md` — V5 Frontier Elevation (Auto-Ontology, Closed-Loop Optimizer, ACE Playbook, Compiler/Build-Repair/Output-Budget fixes, Compact Interop Profile, ElodinBench v2; UI strictly frozen at `70efd5f`).

## State & Governance
- `../CURRENT_STATE.md` — Active milestone, git commit, next action.
- `../requirements.json` — Machine-readable acceptance registry (R01–R23).
- `../tasks.json` — Dependency-aware execution queue (T01–T30).
- `../ledger.json` — Durable API budget ledger ($40.00 ceiling, $12.00 held-out reserve).
