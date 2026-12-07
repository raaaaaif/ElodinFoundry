---
id: "03_systems_queries_and_graphs"
title: "Elodin Systems, Queries, GraphQuery.edge_fold, Composition & JAX Control Flow"
elodin_version: "0.21.1"
tags: ["systems", "map", "map_seq", "Query", "GraphQuery", "edge_fold", "pipe", "SimulationTick", "Seed", "jax"]
summary: "@el.map/@el.map_seq/@el.system, GraphQuery.edge_fold, pipe composition, JAX conditionals, and SimulationTick/Seed."
---

# Systems, Queries & Graph Queries

## Three System Decorators

| Decorator | When to Use | Supports `GraphQuery`? | `jax.lax.cond` Behavior |
|-----------|-------------|------------------------|-------------------------|
| `@el.map` | Vectorized per-entity transform (simplest, default) | No | Lowered to `lax.select` (evaluates **both** branches!) |
| `@el.map_seq` | Per-entity sequential loop; big kernels (EKF) or true `lax.cond` short-circuit | No | Preserves `lax.cond` short-circuit |
| `@el.system` | Multi-query joins, global singletons (`SimulationTick`), or `GraphQuery.edge_fold` | Yes | Uses `q.map(...)` or `q.map_seq(...)` |

### `@el.map` Single and Multi-Component Returns

```python
import elodin as el
import jax.numpy as jnp

@el.map
def linear_drag(vel: el.WorldVel, f: el.Force) -> el.Force:
    return f + el.SpatialForce(linear=-0.2 * vel.linear())

# Return multiple updated components via tuple[...]
@el.map
def integrate_fuel(mass_fuel: FuelMass, throttle: Throttle) -> tuple[FuelMass, BurnActive]:
    new_fuel = jnp.maximum(mass_fuel - 0.5 * throttle * DT, 0.0)
    return (new_fuel, (new_fuel > 0.0).astype(jnp.float64))
```

## Pipe Composition (`|` and `.pipe(...)`)

Order is strictly left-to-right. **Only effectors passed inside `el.six_dof(sys=...)` contribute to acceleration**, because `six_dof` runs `clear_forces` before every stage:

```python
# CORRECT: sensors/controllers update state/commands; effectors accumulate el.Force inside six_dof
effectors = gravity | aero_drag | thruster_force
sys = sample_wind | guidance_controller | el.six_dof(sys=effectors, integrator=el.Integrator.Rk4) | log_metrics

# WRONG: gravity outside six_dof is wiped by clear_forces before integration!
# bad_sys = gravity | el.six_dof(sys=aero_drag)
```

Every effector inside `six_dof` after the first MUST read `f: el.Force` and return `f + el.SpatialForce(...)` rather than overwriting `el.Force`.

## Multi-Query `@el.system` & Global Clock Components

Built-in singleton components accessible via `el.Query[...]`:
- `el.SimulationTick` (`tick`, `F64`): incremented before systems run (1, 2, ...).
- `el.SimulationTimeStep` (`simulation_time_step`, `F64`): `dt = 1 / simulation_rate`.
- `el.StageTime` (`stage_time`, `F64`): seconds past step start inside `six_dof` RK stages (`0` outside). Exact effector time is `(tick[0] - 1.0) * dt[0] + stage_time[0]`.

```python
@el.system
def timed_thrust(
    tick: el.Query[el.SimulationTick],
    dt_q: el.Query[el.SimulationTimeStep],
    stage_t: el.Query[el.StageTime],
    bodies: el.Query[el.Force],
) -> el.Query[el.Force]:
    t = (tick[0] - 1.0) * dt_q[0] + stage_t[0]
    thrust_z = jnp.where(t < 5.0, 25.0, 0.0)
    return bodies.map(el.Force, lambda f: f + el.SpatialForce(linear=jnp.array([0.0, 0.0, thrust_z])))
```

## Pairwise Interactions with `el.GraphQuery.edge_fold`

Use `GraphQuery` for N-body gravity, spring networks, joints, or sensor/actuator graphs:

```python
import typing as ty
import elodin as el
import jax.numpy as jnp

G = 6.6743e-11
GravityEdge = ty.Annotated[el.Edge, el.Component("gravity_edge", el.ComponentType.Edge)]

@el.dataclass
class GravityLink(el.Archetype):
    edge: GravityEdge

# Spawn directed edges for BOTH directions (fold writes to LEFT entity of each edge)
w.spawn(GravityLink(el.Edge(body_a, body_b)), name="a_to_b")
w.spawn(GravityLink(el.Edge(body_b, body_a)), name="b_to_a")

@el.system
def nbody_gravity(
    graph: el.GraphQuery[GravityEdge],
    q: el.Query[el.WorldPos, el.Inertia],
) -> el.Query[el.Force]:
    def fold_fn(acc, pos_l, in_l, pos_r, in_r):
        r = pos_l.linear() - pos_r.linear()
        dist = jnp.maximum(jnp.linalg.norm(r), 1e-9)
        f_vec = -G * in_l.mass() * in_r.mass() * r / (dist ** 3)
        return acc + el.SpatialForce(linear=f_vec)

    return graph.edge_fold(
        left_query=q,
        right_query=q,
        return_type=el.Force,
        init_value=el.SpatialForce(),
        fold_fn=fold_fn,
    )
```

- `edge_fold` writes `return_type` to the **left** entity of each edge and gives no ordering guarantee — always use associative accumulation (`+`).
- To traverse edges in reverse (writing to the right entity), annotate `el.GraphQuery[ty.Annotated[MyEdge, el.RevEdge]]`.

## JAX-Safe Conditionals & Reproducible PRNG (`el.Seed`)

Never use Python `if`/`elif` on traced values or in-place array writes (`x[0] = 1`):

```python
# Safe vectorized conditional (guard BOTH branches against 0/0!)
speed = jnp.linalg.norm(v)
safe_speed = jnp.maximum(speed, 1e-12)
unit_v = jnp.where(speed > 1e-12, v / safe_speed, jnp.zeros(3))

# Safe branch selection (use @el.map_seq if one branch is expensive)
new_v = jax.lax.cond(
    (p.linear()[2] < 0.0) & (v.linear()[2] < 0.0),
    lambda _: el.SpatialMotion(linear=v.linear() * jnp.array([1.0, 1.0, -0.85])),
    lambda _: v,
    operand=None,
)

# Functional array update
vec = vec.at[2].set(0.0)

# Deterministic per-tick randomness with el.Seed (ComponentType.U64)
@el.map
def sample_noise(seed: el.Seed, _prev: Wind) -> Wind:
    return jax.random.normal(jax.random.key(seed), shape=(3,))
```
