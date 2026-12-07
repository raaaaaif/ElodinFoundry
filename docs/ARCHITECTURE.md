# Elodin Foundry (Elodin Workbench) — Technical Architecture (V5)

## 1. Design Philosophy & Upstream Boundary
Elodin Foundry is intentionally architected as a **separable, zero-fork extension** over unmodified upstream **Elodin v0.21.1** (`elodin`, `elodin-db`, PyPI `elodin==0.21.1`). All architectural trade-offs are recorded in [ADR-001](../.harness/adrs/ADR-001-architecture.md), [ADR-002](../.harness/adrs/ADR-002-v4-distillation-and-showcase.md), and [ADR-003](../.harness/adrs/ADR-003-v5-frontier-elevation.md).

Rather than asking language models to repeatedly rediscover Elodin's ECS/JAX/Cranelift conventions or self-certify raw logs, Elodin Foundry compiles simulation intelligence directly into deterministic software subsystems:

```text
User Objective (Frozen Hybrid Web UI / CLI / Local stdio MCP / ChatGPT Web MCP-Only Bridge)
        │
        ▼
┌──────────────────────────────────────────────────────────────────────┐
│  Safety Gate & Explicit TaskContract (SQLite WAL DurableStore)       │
└──────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────────────────────────────┐
│  Model-Agnostic Provider (Responses, Chat Completions, Compact Mode) │
│  + Atomic File-Locked USD Ledger + Prompt-Cache Prefix Stability     │
│  + AntiLoopGuard + Agency Prefix-Preserving Stale-Output GC          │
│  + Bounded Build-Repair (<=2) & RLVR Verifier-Repair (<=2) Gates     │
└──────────────────────────────────────────────────────────────────────┘
        │  16 Typed Pydantic Semantic Tools (JSON Schema / MCP + Hints)
        ▼
┌──────────────────────┬───────────────────────┬───────────────────────┐
│ Elodin v0.21.1       │ Deterministic         │ Versioned Runtime KB, │
│ Bridge & Compiler    │ Scientific Engine     │ ACE Playbook & AWM    │
│ • Auto-Ontology DAG  │ • DuckDB/PyArrow      │ • 12 v0.21.1 Docs     │
│ • 11 AST/ECS Guards  │ • Powered Descent &   │ • 20-Rule ACE Delta   │
│ • 2-Tick Dry Trace   │   Kalman / N-Body /   │   Playbook + Curator  │
│ • Error Translator   │   System-ID Analyzers │ • BM25 Progressive    │
│ • 4-Port gRPC Pool   │ • Closed-Loop Design  │   Disclosure          │
│ • 9 Blueprints       │   Optimizer + MC UQ   │ • 9 Regression-Gated  │
│ • elodin.ui / Metal  │ • SHA-256 Verifier    │   AWM Workflows       │
└──────────────────────┴───────────────────────┴───────────────────────┘
```

---

## 2. Subsystems

### 2.1 Auto-Ontology Simulation Compiler (`elodin_workbench/ontology.py`)
- Pure-AST + optional DB schema compiler transforming any Elodin `sim.py` into a structured domain ontology (`SimulationOntology`) without executing untrusted code:
  - Extracts entities, archetypes, custom components, `@el.map`/`@el.system` causal ECS DAG (`reads -> writes`), `physical_scale` (`terrestrial|orbital|cislunar|planetary`), and 8 inferred physics regimes (`six_dof_rigid_body`, `variable_mass_edl`, `state_estimation_kf`, `orbital_keplerian`, `n_body_graph`, `closed_loop_control`, `aerodynamic_drag`, `contact_bounce`).
  - Runs deterministic **structural engineering audits**:
    - **`sensor_isolation`**: formally proves whether feedback/guidance controllers read strictly from estimator components (`strict_estimate_only=True`) or leak ground-truth `el.WorldPos`/`el.WorldVel`.
    - **`dynamic_inertia_writer`**: detects variable-mass systems updating `el.Inertia`.
    - **`edge_fold_ordering_hazard`** & **`unspawned_custom_components`**.
  - Emits compact (`<= 1,200` char) ontology summaries automatically inside `workspace_inspect`, `db_inspect`, and `sim_validate`.

### 2.2 Model-Agnostic Provider & Cost Accounting (`elodin_workbench/providers/`)
- **`OpenAICompatibleProvider`**: Routes OpenAI reasoning+tool models (`gpt-6-*`, `gpt-5-*`, `o3*`) through `/v1/responses` and routes GPT-4.1, xAI Grok, Gemini OpenAI-compat, Ollama, and vLLM through `/v1/chat/completions`.
- **CMU Compact Tool-Schema Profile (`tools/registry.py`)**: Serves concise tool descriptions for `/v1/chat/completions` models to reduce tool-schema token pressure while keeping full typed validation.
- **`SharedAPILedger`**: `fcntl.flock` atomic locking with temp-file rename, pre-call bounds, post-call reconciliation (uncached input, 90%-discounted cached input, output tokens), separate soft working budget vs held-out evaluation reserve, and hard global + per-task ceilings.
- **Zero Silent Frontier Escalation**: `create_provider()` raises `PermissionError` if a frontier model (`gpt-6-astra`, `gpt-5.5-pro`, etc.) is requested without explicit `allow_frontier=True`.

### 2.3 Real Upstream Elodin Bridge & Compiler Guards (`elodin_workbench/elodin_bridge/`)
- **`ElodinRunner`**:
  - Allocates stride-4 consecutive free TCP port blocks `(P..P+3)` via a thread-safe pool (`_PORT_LOCK`) because Elodin v0.21.1 binds Impeller TCP on `P`, DB Asset HTTP on `P+1`, and gRPC on `P+2`.
  - Runs simulations in isolated subprocess groups (`start_new_session=True`) with environment stripped of all `*API_KEY*`/`*SECRET*`/`*TOKEN*` variables.
  - Wraps official `elodin-db info`, `list-components`, `query --eql`, `export --format parquet --flatten --mono-us`, `elodin editor --schematic`, and `ELODIN_SCREENSHOT` Metal GPU capture (`ELODIN_SCREENSHOT_TIME=0.5` default).
- **`validator.py`**: Pre-flight AST + safety + dry `python sim.py components` + **2-tick dry-run JAX/Cranelift trace** + deterministic `diagnose_elodin_error()` translator catching recurring Elodin v0.21.1 traps before full execution:
  - `force_written_outside_six_dof` (catches Elodin's silent `el.six_dof` `clear_forces` wipe when `el.Force` is written outside `six_dof(sys=...)`).
  - `state_update_inside_six_dof` (warns when discrete fuel/KF/PRNG state is mutated inside RK4's 4×/tick `six_dof(sys=...)` effectors).
  - `world_spawn_varargs`, `archetype_missing_dataclass`, `missing_elodin_system_annotation`, `annotated_component_called_as_archetype`, `invalid_module_run_call`, `world_run_invalid_kwarg`, `uncalled_world_run_entrypoint`, `SpatialMotion`/`WorldVel` Rust panic (`world.rs:258`), `graph_query_edge_fold_signature`, and numbered 9-line `SyntaxError` snippets.
  - Pure-AST effective `constants_echo` merged with runtime `ELODIN_WORKBENCH_PARAMS_JSON` overrides.
- **`templates.py` & `schematics.py`**: **9 composable, parameterized Elodin v0.21.1 blueprints** (including `powered_descent_lander` and `kalman_hover_gnc`) plus automatic fixed-decimal `elodin.ui` schematic generation.

### 2.4 Deterministic Scientific Engine, Closed-Loop Optimizer & Verifier (`elodin_workbench/analysis/`)
- **`telemetry.py`**: Cached parallel Parquet export, exact physical `time_s` recovery, and sandboxed read-only DuckDB SQL (`enable_external_access = false`, `lock_configuration = true`).
- **`physics.py`**: Deterministic scientific analyzers over real telemetry: `kinematics`, `step_response`, `conservation` (incl. torque-free world-frame spin $\mathbf{L}$ and pairwise $N$-body gravitational $E$/$\mathbf{L}$), `orbital`, `spectrum` (Hann FFT + log-decrement), `estimation_error` (Kalman/observer RMSE reduction with `<comp>_<axis>` resolution), `powered_descent` (touchdown-interpolated speed, propellant, max decel g), `system_id` (nonlinear least squares via `scipy.optimize.least_squares` for damped oscillator, ballistic drag, first-order step), `monte_carlo_stats`, `compare_runs`, `convergence`, and `scipy_crosscheck` (`DOP853`, `rtol=1e-10`).
- **`optimizer.py` (AlphaEvolve/Karpathy Closed-Loop Optimizer)**: Exposed as `sim_sweep(sampling_mode="optimize")`. Runs seeded Gen-0 Latin Hypercube + Adaptive Elitist Evolutionary / Shrink-Box search over 4-port-safe parallel Elodin executions with lexicographic hard constraints, `target_value` matching, Spearman sensitivities, and 2-panel convergence PNG plotting at `$0` extra LLM tokens per simulation evaluation.
- **`verifier.py`**: Completely decoupled from LLM self-assessment. Enforces automatic finiteness across all exported components, evaluates 13 deterministic check types (including `powered_descent` and `system_id_match`), and seals outputs with a canonical SHA-256 `evidence_hash`.

### 2.5 Versioned Knowledge Base, ACE Playbook & AWM Workflows (`elodin_workbench/knowledge/`)
- **12 source-verified Elodin v0.21.1 markdown cards** indexed by progressive-disclosure BM25 retrieval (`skill_retrieve`).
- **ACE Living Delta Playbook (`playbook.py`, `playbook.json`)**: 20 empirically verified tactical Elodin rules scored and retrieved progressively alongside KB cards, plus non-collapsing `curate_from_trace(...)` reflection/curation.
- **9 regression-gated AWM workflows** (`workflow_run`) promoted only after deterministic testing.

### 2.6 Durable Runtime, Middleware & Safety (`elodin_workbench/runtime/`, `safety.py`)
- **`DurableStore`**: WAL-mode SQLite storing `tasks`, `steps`, `sim_runs`, `artifacts`, and `checkpoints`. Zero idle inference cost.
- **`AgentEngine` & `middleware.py`**: `max_output_tokens=4096` with truncation recovery, bounded (`<=2`) **Build-Repair Gate** + bounded (`<=2`) **RLVR Verifier-Repair Gate**, **Agency-style prefix-preserving superseding tool GC**, `AntiLoopGuard`, and structured `needs_clarification` pause/resume.
- **`safety.py`**: Non-weaponized / non-live-actuation policy enforcement, workspace path jail, `.env*` secret blocking, regex secret scrubbing, `<untrusted_data>` prompt-injection framing, and read-only scientific Python sandbox.

### 2.7 Frozen Hybrid UI & MCP / ChatGPT Web Bridge (`elodin_workbench/server/`, `ui/`, `mcp_server.py`, `chatgpt_bridge.py`)
- **Frozen Hybrid Web UI (`elodin_workbench/ui/`, frozen at `70efd5f`)**: Minimal 42px matte-graphite Elodin Native topbar, conversational left centerpiece with collapsible SSE trace & inline verification chips, slide-out Workspace/KB drawer, and right multi-tab Engineering Workbench (`Viewport`, `Split 3D + Code`, full multi-file folder-tree `Code` IDE, `Verify`, `Compare`, `Artifacts` + native Metal 3D preview & `Open in Elodin`).
- **Stdio MCP & One-Command MCP-Only ChatGPT Web Bridge**: `elodin-workbench mcp` (16 tools over stdio JSON-RPC 2.0) and `./launch_chatgpt_bridge.sh` (`create_mcp_bridge_app`, 15 tools with `readOnlyHint`/`destructiveHint`, `sandbox_python` OFF by default, `/`, `/api/*`, `/docs` returning `404`, 192-bit token-protected `/mcp/{token}`, ephemeral `cloudflared`/`ngrok` HTTPS tunnel).
