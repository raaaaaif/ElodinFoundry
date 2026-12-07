---
id: "11_multibody_graphs_and_monte_carlo"
title: "Multi-Body GraphQuery Patterns, Parameterized Monte Carlo & Chaos Sensitivity"
elodin_version: "0.21.1"
tags: ["multibody", "GraphQuery", "edge_fold", "n-body", "figure-eight", "spring", "constellation", "monte-carlo", "dispersion", "chaos", "sensitivity", "params"]
summary: "GraphQuery.edge_fold for 3-body figure-eight, springs & constellations, ELODIN_WORKBENCH_PARAMS_JSON Monte Carlo, and chaos compare_runs."
---

# Multi-Body Graphs, Stochastic Monte Carlo & Chaos Studies

Verified Elodin v0.21.1 patterns for pairwise `GraphQuery` physics, workbench-compatible stochastic Monte Carlo campaigns, and chaos/perturbation sensitivity runs.

## 1. Bidirectional `el.Edge` + `el.GraphQuery.edge_fold` Rules

`edge_fold` accumulates pairwise interactions onto the **left** entity of each directed edge.

- **Spawn BOTH directions** `(a, b)` and `(b, a)` for every interacting pair so Newton's 3rd law acts symmetrically.
- **CRITICAL effector ordering (verified v0.21.1)**: `graph.edge_fold(..., return_type=el.Force, init_value=el.SpatialForce())` **overwrites** `el.Force`! When combining pairwise graph forces with per-body forces (drag, gravity, J2), ALWAYS place the `edge_fold` system **FIRST** inside `el.six_dof`:
  ```python
  # CORRECT: per-body effector adds onto edge_fold's output
  sys = el.six_dof(sys=pairwise_graph_force | per_body_gravity_or_drag, integrator=el.Integrator.Rk4)
  # WRONG: pairwise_graph_force overwrites per_body_gravity_or_drag!
  ```
- **Softening / zero-norm guard**: always clamp `dist = jnp.maximum(jnp.linalg.norm(r), 1e-6)` to prevent `0/0` NaNs on close approaches.

## 2. Canonical Multi-Body Examples

### Chenciner-Montgomery Periodic 3-Body Figure-Eight (`G = 1, m = 1, T ≈ 6.32591398`)

```python
import typing as ty
import elodin as el
import jax.numpy as jnp

G = 1.0
GravEdge = ty.Annotated[el.Edge, el.Component("grav_edge", el.ComponentType.Edge)]

@el.dataclass
class GravLink(el.Archetype):
    edge: GravEdge

@el.system
def nbody_gravity(graph: el.GraphQuery[GravEdge], q: el.Query[el.WorldPos, el.Inertia]) -> el.Query[el.Force]:
    def fold_fn(acc, pos_l, in_l, pos_r, in_r):
        r = pos_l.linear() - pos_r.linear()
        d = jnp.maximum(jnp.linalg.norm(r), 1e-6)
        return acc + el.SpatialForce(linear=-G * in_l.mass() * in_r.mass() * r / (d ** 3))
    return graph.edge_fold(q, q, el.Force, el.SpatialForce(), fold_fn)

# Exact figure-eight ICs (add tiny `ic_eps` to x1 for chaos sensitivity studies!)
x1, y1 = 0.97000436 + IC_EPS, -0.24308753
vx3, vy3 = -0.93240737, -0.86473146
b1 = w.spawn(el.Body(world_pos=el.SpatialTransform(linear=jnp.array([x1, y1, 0.0])), world_vel=el.SpatialMotion(linear=jnp.array([-vx3/2, -vy3/2, 0.0])), inertia=el.SpatialInertia(mass=1.0)), name="b1")
b2 = w.spawn(el.Body(world_pos=el.SpatialTransform(linear=jnp.array([-x1, -y1, 0.0])), world_vel=el.SpatialMotion(linear=jnp.array([-vx3/2, -vy3/2, 0.0])), inertia=el.SpatialInertia(mass=1.0)), name="b2")
b3 = w.spawn(el.Body(world_pos=el.SpatialTransform(linear=jnp.array([0.0, 0.0, 0.0])), world_vel=el.SpatialMotion(linear=jnp.array([vx3, vy3, 0.0])), inertia=el.SpatialInertia(mass=1.0)), name="b3")
for s, d, nm in [(b1, b2, "12"), (b2, b1, "21"), (b1, b3, "13"), (b3, b1, "31"), (b2, b3, "23"), (b3, b2, "32")]:
    w.spawn(GravLink(el.Edge(s, d)), name=nm)
```

### Spring-Damper Coupled Oscillators & Satellite Constellations

```python
@el.system
def spring_damper(graph: el.GraphQuery[SpringEdge], q: el.Query[el.WorldPos, el.WorldVel]) -> el.Query[el.Force]:
    def fold_fn(acc, pl, vl, pr, vr):
        d = pl.linear() - pr.linear()
        dist = jnp.linalg.norm(d)
        u = jnp.where(dist > 1e-12, d / jnp.maximum(dist, 1e-12), jnp.zeros(3))
        v_rel = jnp.dot(vl.linear() - vr.linear(), u)
        return acc + el.SpatialForce(linear=(-K_SPRING * (dist - L0) - C_DAMP * v_rel) * u)
    return graph.edge_fold(q, q, el.Force, el.SpatialForce(), fold_fn)
```

For Walker/phased satellite constellations, spawn `N` `el.Body` entities (`sat_0`, `sat_1`, ...) rotated across true anomaly / RAAN, apply a shared `@el.map` central-gravity + J2 effector (automatically vectorized over all satellites), and optionally attach `GraphQuery` edges for inter-satellite range or tether dynamics.

## 3. Parameterizing Any Custom `sim.py` for `sim_sweep` & Monte Carlo

Add this 5-line block at the top of **every** custom simulation so both `sim_run(params=...)` and `sim_sweep` work without editing source files between runs:

```python
import json, os

PARAMS = {
    "mass": 1.5,
    "cd": 0.47,
    "wind_x": 0.0,
    "ic_eps": 0.0,
    "rate_hz": 120.0,
    "duration_s": 8.0,
}
_ov = os.environ.get("ELODIN_WORKBENCH_PARAMS_JSON")
if _ov:
    PARAMS.update(json.loads(_ov))

MASS = float(PARAMS["mass"])
CD = float(PARAMS["cd"])
IC_EPS = float(PARAMS["ic_eps"])
RATE_HZ = float(PARAMS["rate_hz"])
MAX_TICKS = int(round(float(PARAMS["duration_s"]) * RATE_HZ))
```

### Running Deterministic Grids vs Stochastic Monte Carlo Dispersion

- **Deterministic grid trade study**: `sim_sweep(sim_file="main.py", parameter_grid={"cd": [0.2, 0.47, 0.8]}, entity="projectile", analysis_type="kinematics", metric_key="range_xy", objective="maximize")`.
- **Stochastic Monte Carlo dispersion**: pass `sampling_mode="monte_carlo"`, `num_samples=16`, `seed=42`, and `monte_carlo_distributions`:
  ```json
  {
    "sampling_mode": "monte_carlo",
    "num_samples": 16,
    "seed": 42,
    "monte_carlo_distributions": {
      "mass": {"dist": "normal", "mean": 1.5, "std": 0.1},
      "cd": {"dist": "uniform", "low": 0.35, "high": 0.65},
      "wind_x": {"dist": "normal", "mean": 0.0, "std": 1.5}
    },
    "pass_min": 0.0,
    "pass_max": 50.0,
    "target_value": 25.0
  }
  ```
  `sim_sweep` automatically isolates ports `(P, P+1)` and DB directories per worker and returns ensemble `mean`, `std`, `p05`/`p50`/`p95`, pass rate, and Spearman parameter sensitivity rankings.

## 4. Chaos & Initial-Condition Sensitivity Study Workflow

1. Expose a perturbation parameter (`"ic_eps": 0.0`) added to one initial state component (e.g., `x1 = 0.97000436 + IC_EPS`).
2. Run nominal baseline: `sim_run(sim_file="main.py", run_name="nominal", params={"ic_eps": 0.0})`.
3. Run perturbed trajectory: `sim_run(sim_file="main.py", run_name="perturbed", params={"ic_eps": 1e-4})`.
4. Quantify divergence: `physics_analyze(run_id=nominal_id, analysis_type="compare_runs", entity="b1", params={"compare_run_ids": [nominal_id, perturbed_id]})` (checks max/final position divergence and energy drift).
5. Visualize divergence overlay: `render_visual(run_id=nominal_id, kind="comparison", entities=["b1"], compare_run_ids=[nominal_id, perturbed_id])`.
