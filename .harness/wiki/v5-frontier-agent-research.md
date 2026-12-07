# V5 Frontier Agent & Post-Training Research Synthesis (2025–2026)

Focused, implementation-oriented synthesis of frontier arXiv research, lab engineering blogs (Anthropic, DeepMind, NVIDIA, OpenAI), Karpathy loops, Auto-Ontology architectures, and AI power-user community practices for **Elodin Foundry V5** (with `elodin_workbench/ui/*` strictly frozen).

---

## 1. Key Sources, Applicable Insights, Limitations & V5 Implementations

### 1.1 Agentic Context Engineering (ACE) — `arXiv:2510.04618` (Stanford / SambaNova)
- **Insight:** Treats context as an evolving structured **Playbook** maintained by *Generator → Reflector → Curator* via atomic, incremental delta updates tracked with `helpful`/`harmful` counters — preventing both *brevity bias* (over-summarizing away critical technical traps) and *context collapse* (recursive prompt erosion). Delivered +10.6% on agent benchmarks using smaller models without weight updates.
- **Limitation:** Unbounded playbook growth can hurt small-model attention; requires strict top-k retrieval rather than dumping the entire playbook into the system prompt.
- **V5 Implementation:** `elodin_workbench/knowledge/playbook.py` + `playbook.json` — atomic, scored Elodin v0.21.1 tactical rules retrieved dynamically inside `skill_retrieve` (top-3 relevant bullets, ~120 tokens) + deterministic `curate_from_trace(...)` reflector/curator for outer-loop Karpathy distillation.
- **Validation:** `tests/test_knowledge.py` + held-out ElodinBench V5 ablation.

### 1.2 Auto-Ontology & Palantir AIP / NVIDIA Auto Ontology (2025–2026)
- **Insight:** Raw tables/code force LLMs to hallucinate system structure and physics relationships. Compiling raw schemas & code into a typed, live **Ontology** (Objects/Entities, Properties, Causal Action Graphs, Invariants, Governance) gives agents and power users a machine-readable world model.
- **Limitation:** LLM-generated ontologies risk semantic drift unless grounded deterministically in executable AST + DB schemas.
- **V5 Implementation:** `elodin_workbench/ontology.py` — 100% deterministic **Physical Simulation Auto-Ontology Compiler** parsing Elodin `.py` AST + live `elodin-db` schema into:
  - Entities/Archetypes + physical scale classification (`micro`, `lab`, `atmospheric`, `orbital`, `celestial`)
  - Causal ECS Dataflow DAG (`system -> reads -> writes` + `el.six_dof` + `GraphQuery` edge-folds)
  - Static Structural Proofs: (a) **Sensor/Controller Isolation Proof** (proves whether closed-loop GNC reads estimated state vs leaking truth `WorldPos`/`WorldVel`), (b) **Unspawned Component Audit**, (c) **GraphQuery Force-Ordering Hazard Check**, (d) **Dynamic Inertia / Variable-Mass Detection**
  - Auto-inferred physical regime & recommended `verify_contract` invariants + tunable `PARAMS` handles.
  - Surfaced progressively inside `workspace_inspect` and `sim_validate` (zero new tool bloat!).
- **Validation:** `tests/test_ontology.py` on real Elodin sims (Kalman GNC isolation, variable-mass lander, 3-body graph, orbital).

### 1.3 AlphaEvolve (DeepMind) / OpenEvolve / Karpathy `autoresearch` Loop (2025–2026)
- **Insight:** Pairing a generator/mutator with a fast deterministic evaluator & automated keep/revert loop enables autonomous closed-loop optimization over executable programs and engineering designs (recovering massive compute/performance gains without backpropagation).
- **Limitation:** Unbounded outer loops burn tokens if every trial calls an LLM. Moving parametric search inside a deterministic parallel simulation optimizer delivers 20–32 real physics evaluations in ~4 seconds at **$0.00 extra LLM tokens**.
- **V5 Implementation:** `elodin_workbench/analysis/optimizer.py` wired into `sim_sweep(sampling_mode="optimize")` — seeded multi-generation **Latin Hypercube + Adaptive Elitist Evolutionary / Coordinate Refinement** optimizer over real parallel 4-port-safe Elodin v0.21.1 simulations, supporting hard feasibility constraints, target matching, Spearman parameter sensitivity, and auto-rendered convergence plots.
- **Validation:** `tests/test_analysis.py` + ElodinBench v2 constrained control optimization task + Showcase power-user cases.

### 1.4 Better Harnesses, Smaller Models (`arXiv:2607.08938`, CMU) & Thin-Harness Community Consensus
- **Insight:** Small models fail on frontier harnesses due to tool-schema complexity, unguided validation errors, and truncated output budgets — NOT lack of physics knowledge. Mapping concrete failure modes to deterministic compiler/validator guards, compact schemas, and bounded repair loops unlocks frontier accuracy at 90%+ lower cost.
- **Empirical Evidence from Elodin Foundry V4.1 (`Case 06`, `Case 09`, `ho_11`, `gpt-4.1-mini`):**
  1. `max_output_tokens=1400` in `engine.py` starved `gpt-6-luna` (a `/v1/responses` reasoning model whose output budget covers *both* reasoning tokens and JSON code payload!), literally truncating 50–70 line custom sims mid-expression or forcing broken 1-line minification! Raising to `4096` costs **$0.00 extra** on short turns while ending mid-code truncation.
  2. 4 exact AST/ECS traps caused 100% of custom authoring failures: `w.spawn(a, b, name=...)` varargs instead of list `[a, b]`; `class Foo(el.Archetype):` missing `@el.dataclass`; `@el.map`/`@el.system` missing `-> ReturnType` annotation; calling an `Annotated` component alias directly inside `w.spawn(...)`.
  3. `engine.py` had a bounded Verification-Repair loop (`<=2`), but **no Build-Repair loop** — so `gpt-6-luna` gave up at step 6–7/20 after a single fixable AST/dry-trace error!
  4. `gpt-4.1-mini` (`/v1/chat/completions`) degraded (`16.7%`) under verbose 16-tool nested JSON schemas; a **Compact Tool-Schema Profile** + richer alias coercion lifts small non-reasoning models cleanly.
- **V5 Implementation:** `validator.py` (4 new AST rules + ontology checks + error diagnoses), `engine.py` (`max_output_tokens=4096`, bounded `<=2` Build-Repair gate), `tools/registry.py` (compact schema profile for Chat Completions + enhanced coercion).

### 1.5 System Optimizations for Cost-Efficient Agent Harnesses ("Agency", `arXiv:2611.12122`, UC Berkeley)
- **Insight:** Up to 35% of agent token cost comes from retaining stale/superseded intermediate tool outputs (failed edit previews, superseded simulation runs, raw error traces already resolved) inside the active context window.
- **Limitation:** Naive compaction breaks prefix prompt-caching (`71.8%` hit rate in V4!).
- **V5 Implementation:** Prefix-preserving **Superseding Garbage Collection** in `runtime/middleware.py`: keeps `messages[:2]` (static `SYSTEM_PROMPT_V1` + initial objective) bit-identical for prompt-cache stability while compacting superseded failed `sim_create_or_edit` tool outputs once a subsequent edit to the same file succeeds, and trimming superseded read previews beyond the active tail window.
- **Validation:** `tests/test_core_runtime.py` verifying bit-identical cache prefix + measurable token reduction on multi-edit traces.

### 1.6 Meta-Harness (`arXiv:2603.28052`), TTHE (`arXiv:2607.08124`), HarnessFlow (`arXiv:2611.06254`)
- **Insight:** Iterative harness improvement grounded in raw execution traces (not recursive summaries) outperforms manual prompt guessing.
- **V5 Implementation:** Every failure encountered during V5 development and the 30-case Showcase campaign is inspected at raw transcript + `main.py` level, distilled into deterministic AST/ontology/playbook fixes (never case-specific hardcoding!), and regression-tested via `pytest` before committing.
