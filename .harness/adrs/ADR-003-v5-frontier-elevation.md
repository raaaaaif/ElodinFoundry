# ADR-003: Elodin Foundry V5 Frontier Elevation & ElodinBench v2 (UI Frozen)

- **Date:** 2026-12-03
- **Status:** Accepted
- **Frozen Invariant:** `elodin_workbench/ui/{index.html,styles.css,app.js}` committed at `70efd5f` is **STRICTLY FROZEN** — zero UI modifications permitted.

## Context
Following V4.1 (`ffe2e4d`) and the finalized Hybrid UI + ChatGPT Web MCP bridge (`70efd5f`), empirical audit of Showcase Cases 06 & 09, `ho_11`, and `gpt-4.1-mini` interop alongside 2025–2026 frontier research (`ACE arXiv:2510.04618`, `Auto-Ontology / Palantir AIP`, `AlphaEvolve / Karpathy AutoResearch`, `Better Harnesses arXiv:2607.08938`, `Agency arXiv:2611.12122`, `Berkeley RDI`, `Anthropic Evals 2026`) revealed high-leverage backend, compiler, runtime, and benchmark upgrades that lift Elodin Foundry to SOTA engineering utility without adding tool clutter or modifying the UI.

## Architectural Decisions
1. **Deterministic Physical Simulation Auto-Ontology Compiler (`elodin_workbench/ontology.py`)**:
   - Compiles any Elodin `.py` simulation + optional DB schema into Entities/Archetypes, Physical Scale, Causal ECS Dataflow DAG (`reads -> writes`), Static Audits (Sensor/Controller Isolation proof, Unspawned Components, GraphQuery Force-Ordering hazard, Variable-Mass detection), Inferred Physical Regime, and Recommended Verification Invariants.
   - Surfaced seamlessly inside `workspace_inspect` and `sim_validate` (preserving the lean 16-tool Thin-Harness surface).
2. **Closed-Loop Autonomous Design Optimizer (`elodin_workbench/analysis/optimizer.py`, `sim_sweep(sampling_mode="optimize")`)**:
   - Multi-generation Latin-Hypercube + Adaptive Elitist Evolutionary / Coordinate Refinement over parallel 4-port-safe real Elodin v0.21.1 simulations, supporting hard feasibility constraints, target tracking, Spearman sensitivity, and convergence plots at $0 extra LLM tokens per physics evaluation.
3. **ACE Living Delta Playbook (`elodin_workbench/knowledge/playbook.py`, `playbook.json`)**:
   - Atomic, helpful/harmful-scored Elodin v0.21.1 tactical playbook rules retrieved progressively inside `skill_retrieve` (top-3 bullets) + deterministic `curate_from_trace` reflector/curator.
4. **Compiler-Grade AST/ECS Validator + Output-Budget & Build-Repair Fixes**:
   - Add 4 deterministic AST rules: `world_spawn_varargs`, `archetype_missing_dataclass`, `missing_elodin_system_annotation`, `annotated_component_called_as_archetype`, plus ontology hazard diagnostics.
   - Increase `max_output_tokens` in `engine.py` from `1400` → `4096` to eliminate mid-code truncation on reasoning models (`gpt-6-luna`) at $0 extra cost on normal turns.
   - Add bounded `<= 2` **Build-Repair Gate** in `engine.py` when a fixable `sim_create_or_edit` error immediately precedes premature exit (without blocking genuine clarification/impossible/safety refusals).
   - Add **Agency-style Prefix-Preserving Superseding Tool Compaction** in `runtime/middleware.py`.
   - Add **Compact Tool-Schema Profile** in `tools/registry.py` for `/v1/chat/completions` small models (`gpt-4.1-mini`, Ollama, local SLMs).
5. **General Frontier Physics Analyzers (`physics.py`, `verifier.py`)**:
   - Add `powered_descent` (touchdown detection, touchdown speed, peak g-load, remaining propellant, delta-v) and `system_id` (inverse parameter estimation from telemetry) across `physics_analyze` & `verify_contract`.
6. **ElodinBench v2 (`elodin_bench/`)**:
   - Preserve all 18 `held_out` v1 tasks untouched; add 12 sealed `held_out_v2_frontier` tasks (30 held-out / 48 total), Wilson 95% CIs + paired McNemar's test (`elodin_bench/stats.py`), False-Ready Rate tracking, and Berkeley-RDI anti-exploitation grader tests (`tests/test_benchmark_integrity.py`).

## Verification
- Full deterministic + real-Elodin `pytest` suite passes (targeting 110+ passing tests).
- `git diff 70efd5f HEAD -- elodin_workbench/ui/` is strictly empty (UI frozen).
- Held-out ElodinBench v1 (`18×3` on `gpt-6-luna`) + v2 Frontier (`12×2` on `gpt-6-luna` + `gpt-5.4-nano` + `gpt-4.1-mini` + frontier baseline) evaluated within `$40.00` ceiling.
- 30-case human-prompted Showcase Portfolio (including Cases 06 & 09 fully resolved + 20 new diverse cases) verified end-to-end with fresh new-UI screenshots.
- Multi-turn frontier master project executed live via ChatGPT Web Chat Mode (`chatgpt.com` in ChatGPT Web) over `./launch_chatgpt_bridge.sh` at `$0.00` OpenAI API spend.
