# ADR-001: Elodin Workbench Architecture

## Status
Accepted (2026-12-03)

## Context
Elodin v0.21.1 ships as a compiled Rust/Bevy/Metal desktop Editor (`elodin`), high-performance telemetry database (`elodin-db`), and JAX/Cranelift Python SDK (`elodin`). The mission requires an agent-native engineering environment where inexpensive models (e.g., `gpt-6-luna` at $0.10/M in, $0.50/M out) reliably accomplish real simulation, analysis, visualization, sweep, debugging, and verification workflows — delivered as an operational daily-driver product rapidly while staying minimally invasive and upstream-compatible.

## Decision
Build **Elodin Workbench** (`elodin_workbench/`) as a cleanly separated, upstream-compatible engineering runtime, semantic tool layer, MCP server, CLI, and Palantir-inspired technical companion UI that integrates directly with unmodified official `elodin` v0.21.1 & `elodin-db` v0.21.1 binaries:

1. **Zero-Fork Upstream Integration**:
   - Executes real Elodin Python SDK (`elodin==0.21.1`) simulations with Cranelift/JAX backends.
   - Manages isolated `elodin-db` recordings on dynamically allocated consecutive `(port, port+1)` pairs.
   - Uses `elodin-db info`, `list-components`, `query --eql/--sql`, and `export --format parquet --flatten` natively.
   - Generates native `elodin.ui` Python schematics & KDL schematics, captures real GPU-rendered Bevy 3D Editor screenshots via `ELODIN_SCREENSHOT`, and provides one-click native `elodin editor` launch on any run.
   - Supports `elodin monte-carlo` and parallel parameterized sweeps.

2. **Model-Agnostic, Cache-Optimized Runtime (`elodin_workbench/runtime/`)**:
   - Unified provider interface (`OpenAICompatibleProvider` supporting OpenAI, xAI/Grok, Gemini OpenAI-compat, Ollama/vLLM, plus native Gemini adapter).
   - Shared atomic USD API budget ledger (`.harness/ledger.json` during sprint, `~/.elodin-workbench/ledger.json` or workspace ledger in user runtime) with hard per-task and global spending ceilings.
   - Stable system + tool prefix ordering to maximize 90% prompt-cache discounts (`$0.01/M` cached input on `gpt-6-luna`).
   - SQLite durable execution store (`tasks`, `steps`, `artifacts`, `verifications`, `checkpoints`) enabling pause/cancel/interruption resume and zero idle tokens.
   - `AntiLoopGuard` & progress detector + untrusted-data framing + workspace jail + safety policy engine.

3. **Compiled Semantic Tool Layer (`elodin_workbench/tools/`) + MCP Server**:
   - 16 typed, bounded, strictly validated Elodin tools (workspace inspection, progressive skill retrieval, AST/SDK-validated reversible simulation authoring, pre-flight static validator, isolated execution, parameter sweep, DB inspection, bounded EQL/DuckDB query, deterministic scientific physics analyzer, independent contract verifier, schematic generator, native/plot renderer, checkpoint manager, validated AWM workflow runner, sandboxed scientific Python, clarification tool).
   - Exposed cleanly via Model Context Protocol (MCP stdio JSON-RPC) via `elodin-workbench mcp`.

4. **Palantir-Grade Technical Web Workbench (`elodin_workbench/server/` + `ui/`)**:
   - FastAPI backend + clean, high-density dark-surface React/TypeScript (or modern ES module + Canvas/SVG/Three/WebGL) UI with zero AI-slop, real interactive 3D trajectory viewport, synced multi-channel telemetry plots, live Task Contract + execution trace + independent verification badges + experiment comparison + Monte Carlo sweep explorer + knowledge provenance + live USD cost meter + one-click "Open in Native Elodin Editor" & native 3D Editor screenshot gallery.

## Consequences
- **Pros**: Works immediately with official Elodin releases with zero Rust fork maintenance; blazing fast iteration; 100% real Elodin execution and data; installable via `pip`/`uv` and launchable via a single `elodin-workbench` command.
- **Trade-offs**: Companion web UI runs alongside native `elodin editor` rather than inside Bevy/Egui panels; bridged via live native screenshot captures, shared DB directories, `--schematic` handoff, and one-click native launch.
