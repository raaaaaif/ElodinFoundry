# Actionable Research Synthesis

Distilled exclusively into concrete engineering decisions, limitations, implementation mappings, and validation criteria.

## 1. Felix Rieseberg — *How to Be More Ambitious*
- **Source**: https://felixrieseberg.com/how-to-be-more-ambitious-a-tutorial-for-humans-with-models/
- **Actionable insight**: Operate at high **Altitude** (deliver verified engineering outcomes, not low-level Elodin boilerplate), **Depth** (use raw Elodin DB telemetry, real compilers/simulators, SciPy/NumPy numerical invariants, and zero self-grading), and **Range** (combine aerospace dynamics, numerical analysis, compiler/static validation, agent harness engineering, and Palantir-grade technical UI).
- **Limitation**: High ambition without deterministic verification creates brittle demos.
- **Implementation**: Independent deterministic physics verifier (`verify_contract` + `physics_analyze`), pre-flight AST/SDK validator (`sim_validate`), native `elodin editor` 3D renders, and real ElodinBench held-out evaluation.
- **Validation**: All R02, R06, R09, R10 acceptance tests.

## 2. Anthropic Harness, Context, Tool, Skill & Eval Guides
- **Sources**:
  - `building-always-on-agents`, `effective-harnesses-for-long-running-agents`, `harness-design-long-running-apps`
  - `effective-context-engineering-for-ai-agents`, `writing-tools-for-agents`, `equipping-agents-for-the-real-world-with-agent-skills`, `demystifying-evals-for-ai-agents`
- **Actionable insights**:
  1. **Minimal high-leverage tool surface**: ~14–16 typed, strictly validated semantic tools with actionable error messages beat 100 raw endpoints.
  2. **Bounded tool responses**: Never dump raw telemetry tables or large logs into context; return structured statistics, extrema, bounded slices, and artifact paths.
  3. **Progressive disclosure skills**: Load only lightweight skill metadata initially; pull full domain guides/recipes/scripts on demand via `skill_retrieve`.
  4. **Transcript-level multi-turn evals + `pass@k` / `pass^k`**: Grade deterministic artifacts (DB telemetry, numerical invariants, workspace state), not model self-reports; measure repeated-run consistency.
  5. **Long-running state & clean handoffs**: SQLite durable execution state + Git checkpoints + task contracts + context compiler.
- **Limitation**: Over-engineering handoff machinery slows delivery; keep harness lightweight and SQLite/JSON-backed.
- **Implementation**: `elodin_workbench/tools/`, `elodin_workbench/runtime/engine.py`, `elodin_workbench/knowledge/`, `elodin_bench/`.
- **Validation**: Unit + integration + interruption-recovery tests + ElodinBench repeated-run consistency.

## 3. Karpathy — *LLM Wiki* (`442a6bf555914893e9891c11519de94f`)
- **Actionable insight**: Keep raw immutable sources separate from LLM-maintained interlinked markdown wiki pages (`[[links]]`), avoiding brittle vector-DB-only retrieval when curated structured markdown + lightweight search suffices.
- **Implementation**: `.harness/wiki/` for development memory; separate versioned `elodin_workbench/knowledge/` runtime KB with BM25/tag progressive disclosure for the cheap runtime agent.
- **Validation**: Context compiler unit test + runtime KB retrieval recall test.

## 4. SWE-agent (`2405.15793`), AWM (`2409.07429`), GEPA (`2507.19457`)
- **Actionable insights**:
  - **SWE-agent (ACI)**: Agent-Computer Interface design (linter-gated edits, bounded viewing, concise error diagnostics) dramatically raises reliability of weaker models.
  - **AWM**: Extract parameterized, environment-agnostic reusable workflows (`description + parameterized steps`) from verified trajectories so routine tasks reuse validated procedures at minimal token cost.
  - **GEPA**: Reflective prompt & harness evolution using natural-language failure diagnosis and Pareto selection under tight evaluation budgets (no RL fine-tuning needed).
- **Limitation**: Workflows must act as accelerators, not rigid capability walls; novel tasks must compose arbitrary semantic tools.
- **Implementation**: Linter/validator-gated `sim_write_and_validate`, AWM workflow library (`elodin_workbench/workflows/`), failure-classified GEPA-style reflective optimization pass in Stage C.
- **Validation**: Dev → optimized ablation in ElodinBench showing measurable pass-rate lift and cost reduction on `gpt-6-luna`.

## 5. Harness Optimization Papers (`2607.08938`, `2608.06301`, `2611.12122`, HarnessFlow `2611.06254`)
- **Actionable insights**:
  - **CMU `2607.08938` (Better Harnesses, Smaller Models)**: Map recurring small-model failure modes directly to structural harness fixes (anti-loop middleware, pre-flight parameter/code validators, higher-level domain wrappers, procedure checklists).
  - **`2611.12122` (Cost-Efficient Harnesses)**: Harness design shifts cost by 2.6×+ via prompt-cache-friendly stable prefixes, compact tool outputs, avoiding redundant turns, and offloading computation to deterministic tools.
  - **`2608.06301` & HarnessFlow `2611.06254`**: Keep evaluation budget strictly bounded; evaluate harness diffs against held-out tasks rather than overfitting to training examples.
- **Implementation**: Stable prompt prefix for OpenAI 90% prompt caching (`$0.01/M` cached input on `gpt-6-luna`), `AntiLoopGuard` middleware, deterministic `physics_analyze` & `verify_contract` offloading math from tokens, and held-out ElodinBench split.
- **Validation**: Cost-per-task metrics & ablation study in final ElodinBench report.
