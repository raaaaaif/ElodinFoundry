# ADR-002: V4 RLVR/GEPA Harness Upgrades, Streamable HTTP MCP, and 10-Case Research Showcase

## Status
Accepted (2026-12-03)

## Context
Elodin Workbench V3 (`de4cea6`, audited on `6faa89c`) achieved 85.2% held-out pass rate (46/54) and 100% pass@3 on `gpt-6-luna` at $0.00227/success (99.1% cheaper than generic frontier `gpt-6-astra`), with 49/49 pytest passing. However:
1. `pass^3` on `gpt-6-luna` was 72.2% (8/54 failures: 4 `premature_completion_unverified`, 2 novel from-scratch JAX/entity errors on `ho_11`, 2 single-trial parameter transcription slips).
2. Multi-model interop (`gpt-5.4-nano`, `gpt-4.1-mini`) was 33.3% due to the same premature-unverified exit gap plus tool-schema fragility and opaque raw Elodin/JAX tracebacks.
3. Elodin's flagship Monte Carlo stochastic dispersion campaigns, closed-loop Kalman estimation, Dzhanibekov asymmetric 6DOF, J2 perturbations, and multi-entity 3D visualization can be elevated to first-class composable capabilities.
4. Users want to connect open-source local Elodin Foundry to ChatGPT Web Chat Mode via their own subscription with zero hosting (requiring MCP `readOnlyHint` annotations + opt-in Streamable HTTP `/mcp`).

## Decision
1. **Preserve V3 Baseline Cleanly**: Never overwrite `.harness/evidence/held_out_full_report.json` (`de4cea6`). Archive all V4 benchmark outputs separately in `.harness/evidence/v4_held_out_report.{json,md}`.
2. **Compile Four General Post-Training / RLVR Upgrades Into Runtime Software**:
   - **Verifier-Guided Self-Repair Gate (`runtime/engine.py`)**: If `verify_contract` returns `passed=False`, inject exact failed check diagnostics and require bounded repair (`<= 2` retries) unless the task is physically impossible; forbid weakening tolerances.
   - **Fast 2-Tick Pre-Flight Dry Trace + Deterministic Error Translator (`elodin_bridge/validator.py`, `runner.py`)**: For custom-authored sims, execute a 2-tick dry trace to catch JAX tracing / Rust panics before full execution and translate raw stack traces into actionable 1-line Elodin v0.21.1 fixes.
   - **AST Module Constants Echo (`elodin_bridge/runner.py`, `tools/implementations.py`)**: Echo parsed numeric constants from `sim.py` in `sim_create_or_edit` and `sim_run` results to prevent parameter transcription slips.
   - **Ergonomic Schema Normalization + Expanded Scientific Analyzers (`tools/`, `analysis/`)**: Add forgiving alias normalization for interop models; extend `sim_sweep` with seeded stochastic Monte Carlo sampling (`monte_carlo_distributions`, `num_samples`, `seed`, `pass_threshold`) producing mean/std/P95/pass-rate/Spearman sensitivity; add `step_response`, `estimation_error`, and `angular_momentum` analytics.
3. **UI & Opt-In Streamable HTTP MCP (`/mcp`)**:
   - Upgrade Web UI with multi-provider/custom-endpoint selector, multi-entity color-coded 3D viewport trails, and schematic inspector/editor.
   - Add MCP tool `annotations` (`readOnlyHint`, `destructiveHint`) to `mcp_server.py` and an opt-in, session-token-protected Streamable HTTP `/mcp` JSON-RPC endpoint in `server/app.py` (localhost-only, disabled by default) ready for `openai/tunnel-client` or `cloudflared`/`ngrok`.
4. **10-Case Human-Prompted Showcase (`docs/showcase/`)**:
   - Run 10 genuinely human-phrased prompts (Easy Layman -> Frontier Aerospace/GNC/Chaos) end-to-end on `gpt-6-luna`, saving real `sim.py`, transcripts, SHA-256 verification evidence, plots, and native Metal 3D renders.
