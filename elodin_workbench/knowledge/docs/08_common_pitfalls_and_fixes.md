---
id: "08_common_pitfalls_and_fixes"
title: "Common Elodin v0.21.1 Pitfalls & Concrete Error-to-Fix Reference"
elodin_version: "0.21.1"
tags: ["pitfalls", "debugging", "errors", "fixes", "NaN", "norm", "division", "2240", "interactive", "tracer", "SpatialForce"]
summary: "Error-to-fix table: run CLI arg, port 2240, interactive hang, JAX tracers, SpatialForce kwargs, NaN norm, Force zeroing."
---

# Common Elodin v0.21.1 Pitfalls & Fixes

Use this error-to-fix table before editing or debugging a failing Elodin simulation.

| # | Symptom / Error | Root Cause | Verified v0.21.1 Fix |
|---|-----------------|------------|----------------------|
| 1 | `python sim.py` exits immediately with CLI usage error | `w.run()` parses subcommands (`run`, `components`, `params`, `bench`) via clap | Run `python sim.py run --no-s10 127.0.0.1:<port>` (or `elodin run sim.py`) |
| 2 | `Address already in use` on port `2240` or `2241` | Default port is `2240`; DB Asset HTTP Server also binds `port + 1`! | Allocate a free consecutive pair `(N, N+1)` and pass `127.0.0.1:<N>` |
| 3 | Headless run hangs forever after finishing ticks | `w.run(..., interactive=True)` is the default and waits for Editor | Pass `interactive=False` and explicit `max_ticks=...` to `w.run(...)` |
| 4 | `TracerBoolConversionError` inside `@el.map` / `@el.system` | Python `if x > 0:` cannot branch on traced JAX arrays | Replace with `jnp.where(cond, a, b)`, `jax.lax.select`, or `jax.lax.cond` |
| 5 | `TypeError: JAX arrays are immutable` | In-place mutation `arr[i] = val` inside a system | Use functional update: `arr = arr.at[i].set(val)` |
| 6 | `NaN` in drag/gravity/normalization when vector is `[0,0,0]` | Dividing by `la.norm(v)` at zero gives `0/0 = NaN` (note: `@el.map` lowers `lax.cond` to `lax.select`, evaluating BOTH branches!) | Always guard denominator: `safe_n = jnp.maximum(jnp.linalg.norm(v), 1e-12)` and `jnp.where(n > 1e-12, v / safe_n, 0.0)` |
| 7 | `SpatialForce.__new__() got an unexpected keyword argument 'force'` | v0.21.1 constructor kwarg is `linear=`, NOT `force=` (getters are `.force()` and `.linear()`) | Use `el.SpatialForce(linear=jnp.array([...]), torque=jnp.array([...]))` |
| 8 | `SpatialTransform`/`SpatialMotion` unexpected keyword `position`/`velocity` | Constructors use `linear=` and `angular=` | Use `SpatialTransform(angular=..., linear=jnp.array(...))` and `SpatialMotion(angular=..., linear=jnp.array(...))` |
| 9 | `TypeError: Error interpreting argument to concatenate as a JAX value` (`<class 'list'>`) | Passing a Python `list` to `SpatialForce`/`SpatialTransform`/`SpatialMotion` | Wrap vectors in `jnp.array([x, y, z], dtype=jnp.float64)` |
| 10 | Applied force/gravity has zero effect on body motion | Force system was piped BEFORE `el.six_dof(...)`, where `clear_forces` zeros `el.Force` | Pass ALL force effectors INSIDE `el.six_dof(sys=eff1 \| eff2)` |
| 11 | Second effector erases first effector's force (e.g., drag erases gravity) | Effector returned `el.SpatialForce(...)` instead of accumulating `f + ...` | Take `f: el.Force` as input and return `f + el.SpatialForce(...)` |
| 12 | Wrong rotation/torque axis or `ValueError` on `SpatialInertia` | `SpatialInertia` is **body-frame** (must be positive-definite with `λ1+λ2>=λ3`); `Force`/`WorldVel` are **world-frame** | Rotate body vectors via `q @ v_body` (`q = pos.angular()`); negate CAD products of inertia `I_xy = -P_xy` |
| 13 | Dtype mismatch (`float32` vs `float64` or `int64` vs `uint64`) | Built-in Elodin spatial types are `F64`; `el.Seed` is `U64`; traced `SpatialInertia` requires `float64` | Pass `dtype=jnp.float64` (or `.astype(jnp.float64)`); check `ComponentType` dtype |
| 14 | Cranelift compilation failure on linear algebra op (e.g. `pinv`/SVD) | Cranelift lowers core StableHLO ops; exotic LAPACK ops need XLA | Set `backend="jax-cpu"` in `w.run(...)` or `ELODIN_BACKEND=jax-cpu` |
| 15 | Spinning asymmetric body gains energy with `SemiImplicit` | Semi-implicit Euler steps gyroscopic `ω×Iω` explicitly | Switch to `integrator=el.Integrator.Rk4` (or `Verlet` for conservative orbits) |
| 16 | Blank 3D Editor / missing `main.kdl` or missing GLB mesh | No `w.schematic(...)` called or `db_path` omitted (temp DB skipped asset ingest) | Call `w.schematic(build_schematic(), "main.kdl")` with explicit `db_path`, or pass `--schematic schematic.py` to `elodin editor` |
| 17 | Rust panic `libs/nox-py/src/world.rs:258 Option::unwrap() on None` | `@el.map` / `@el.system` annotated a value class (`el.SpatialMotion`, `el.SpatialTransform`, `el.SpatialForce`, `el.SpatialInertia`) instead of ECS component (`el.WorldVel`, `el.WorldPos`, `el.Force`, `el.Inertia`) | Annotate system signatures ONLY with `el.WorldPos`, `el.WorldVel`, `el.Force`, `el.Inertia`; construct return values with `el.Spatial*` |
| 18 | `AttributeError: 'ForwardRef' object has no attribute '__metadata__'` | `from __future__ import annotations` stringifies `@el.map`/`@el.system` type hints | Remove `from __future__ import annotations` from simulation files (Elodin inspects live `Annotated` component types) |

## Fast Copy-Paste Fixes for the Top 3 Bugs

### Safe Norm Division (Zero-Safe Even Inside `@el.map`)

```python
# BAD: produces NaN when v == [0, 0, 0], even inside jnp.where(norm > 0, v/norm, 0)!
# unit_v = v / jnp.linalg.norm(v)

# GOOD: denominator is NEVER zero in either branch
norm = jnp.linalg.norm(v)
safe_norm = jnp.maximum(norm, 1e-12)
unit_v = jnp.where(norm > 1e-12, v / safe_norm, jnp.zeros_like(v))
```

### Force Accumulation Inside `el.six_dof`

```python
@el.map
def gravity(f: el.Force, inertia: el.Inertia) -> el.Force:
    return f + el.SpatialForce(linear=inertia.mass() * jnp.array([0.0, 0.0, -9.81]))

@el.map
def drag(f: el.Force, vel: el.WorldVel) -> el.Force:
    v = vel.linear()
    speed = jnp.linalg.norm(v)
    return f + el.SpatialForce(linear=-0.5 * 1.225 * 0.47 * 0.03 * speed * v)

# Notice: drag uses `speed * v` (avoids dividing by speed altogether!)
sys = el.six_dof(sys=gravity | drag, integrator=el.Integrator.Rk4)
```

### Body-Frame Torque -> World-Frame `el.Force`

```python
@el.map
def attitude_pd(pos: el.WorldPos, vel: el.WorldVel, f: el.Force) -> el.Force:
    q = pos.angular()
    omega_b = q.inverse() @ vel.angular()
    q_err = q.vector()  # error relative to identity [0, 0, 0, 1]
    sign = jnp.where(q_err[3] >= 0.0, 1.0, -1.0)
    tau_b = -2.0 * sign * q_err[:3] - 0.8 * omega_b
    return f + el.SpatialForce(torque=q @ tau_b)
```
