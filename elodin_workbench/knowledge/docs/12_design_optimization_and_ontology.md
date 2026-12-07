---
id: "12_design_optimization_and_ontology"
title: "Closed-Loop Design Optimization, Auto-Ontology Causal Graphs & Inverse System ID"
elodin_version: "0.21.1"
tags: ["optimization", "optimize", "lhs", "evolutionary", "constraints", "ontology", "causal-dag", "isolation", "system-id", "inverse", "spearman"]
summary: "Closed-loop sim_sweep(sampling_mode='optimize'), Auto-Ontology ECS causal DAG & isolation proofs, and inverse system_id."
---

# Closed-Loop Design Optimization, Auto-Ontology & Inverse System ID

Autonomous V5 workflows built on deterministic Elodin v0.21.1 telemetry, parallel 4-port-safe execution, and static ECS AST compilation.

## 1. Closed-Loop Autonomous Design Optimizer (`sim_sweep(sampling_mode="optimize")`)

Instead of spending LLM turns manually guessing gains or trajectory parameters, delegate multi-parameter constrained search to the deterministic evolutionary optimizer at **$0.00 extra LLM tokens per physics evaluation**:

- **Algorithm (100% reproducible given `seed`)**:
  - **Gen 0**: Stratified Latin Hypercube Sampling (LHS) across `parameter_bounds` (`population_size` parallel runs).
  - **Gen 1..G**: Adaptive Elitist Evolutionary + Shrink-Box Local Refinement around top-2 elites (shrink radius `0.35 -> 0.18 -> 0.08` of bound span), arithmetic crossover between top-2 elites, plus 1 exploratory sample per generation to avoid local optima.
- **Exact Lexicographic Feasibility Ranking**:
  - Feasible designs (satisfying every `{"metric", "min"?, "max"?}` in `constraints`) **always** outrank infeasible ones.
  - Infeasible designs rank by sum of normalized violations; feasible designs rank by `minimize`, `maximize`, or `abs(metric - target_value)`.
- **Outputs**: `best_run_id`, `best_params`, `best_metric`, `best_feasible`, `generation_history`, Spearman `parameter_sensitivity`, and an auto-rendered 2-panel convergence + sensitivity PNG.

### Constrained PID Control Optimization Example

```json
{
  "sim_file": "main.py",
  "sampling_mode": "optimize",
  "entity": "drone",
  "parameter_bounds": {"kp": [4.0, 28.0], "kd": [1.5, 16.0]},
  "analysis_type": "step_response",
  "analysis_params": {"target_value": 10.0, "axis": "z"},
  "metric_key": "settling_time_s",
  "objective": "minimize",
  "constraints": [{"metric": "overshoot_pct", "max": 15.0}],
  "max_evaluations": 18,
  "population_size": 6,
  "seed": 42,
  "workers": 4
}
```

### Standard Post-Optimization Verification Flow

1. Run `sim_sweep(sampling_mode="optimize", ...)` — inspect `best_feasible`, `best_metric`, `best_params`, and `parameter_sensitivity`.
2. Verify the winning `best_run_id` directly with `verify_contract` (e.g. `finiteness`, `min_ticks`, `step_response`, or `powered_descent`) — all evaluated runs are persisted in the run store and DB directory.
3. Optionally bake `best_params` back into `PARAMS` in `main.py` via `sim_create_or_edit(mode="patch_replace")` and confirm reproducibility.

## 2. Physical Simulation Auto-Ontology & Causal ECS Proofs

`workspace_inspect` and `sim_validate` deterministically compile any Elodin `.py` file (plus live DB schema when available) into a typed **Physical Simulation Ontology** with zero LLM hallucination:

- **Entities & Archetypes**: spawned `el.Body` + `@el.dataclass` custom `el.Archetype` bindings and tunable `PARAMS` handles.
- **Physical Scale & Regime**: classifies `micro`, `lab`, `atmospheric`, `orbital`, or `celestial` scales and recommends domain-appropriate `verify_contract` checks.
- **Causal ECS Dataflow DAG**: maps every `@el.map`, `@el.map_seq`, `@el.system`, `el.six_dof`, and `GraphQuery.edge_fold` as `system -> reads -> writes`.
- **Static Structural Proofs**:
  1. **Sensor/Controller Isolation Proof**: proves whether a closed-loop controller reads ONLY estimated state (`KfState`/`Est*`) vs leaking ground-truth `el.WorldPos`/`el.WorldVel` (split sensor/estimator and controller into separate `@el.map` systems to pass!).
  2. **Unspawned Component Audit**: flags custom components read by a system that were never spawned on an entity.
  3. **GraphQuery Force-Ordering Hazard**: detects `per_body | graph_force` inside `el.six_dof` where `edge_fold` overwrites prior forces.
  4. **Dynamic Inertia / Variable-Mass Check**: confirms whether `el.Inertia` is actively updated prior to `el.six_dof` for propulsion/staging sims.

## 3. Inverse System Identification (`physics_analyze(analysis_type="system_id")`)

Recover unknown or effective physical parameters directly from recorded Elodin telemetry without guessing:

- **Supported inverse fits**: linear/quadratic aerodynamic drag (`drag_coeff` / `cd`), harmonic oscillator stiffness & damping (`k/m`, `c/m`, natural frequency $\omega_n$, damping ratio $\zeta$), uniform gravity acceleration (`g`), and thrust-to-mass acceleration profiles.
- **Workflow**:
  1. Run `sim_run` (or inspect an existing telemetry DB) to capture high-rate `world_pos` and `world_vel`.
  2. Call `physics_analyze(run_id=..., analysis_type="system_id", entity="<ent>", params={"model": "..."})` to fit physical constants via deterministic least-squares / differential-residual regression and report `r_squared` and residual RMSE.
  3. Cross-validate fitted parameters by re-simulating with `sim_run(params=fitted)` and comparing trajectories via `physics_analyze(analysis_type="compare_runs")` + `verify_contract`.
