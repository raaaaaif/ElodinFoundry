---
id: "01_sdk_core"
title: "Elodin v0.21.1 SDK Core: World, Components, Archetypes, CLI & Backends"
elodin_version: "0.21.1"
tags: ["sdk", "world", "body", "component", "archetype", "run", "cli", "cranelift", "jax-cpu", "max_ticks"]
summary: "World, Body, Component & Archetype APIs, headless w.run() flags, CLI subcommands, and backend selection."
---

# Elodin v0.21.1 SDK Core

Elodin simulations are Python scripts that build an ECS `el.World`, spawn entities from archetypes, compose JAX-traced systems, and execute via Cranelift (default) or JAX. `import elodin` automatically enables `jax_enable_x64 = True`.

## Minimal Copy-Paste Simulation

```python
import os
import elodin as el
import jax.numpy as jnp

w = el.World()
w.spawn(
    el.Body(
        world_pos=el.SpatialTransform(linear=jnp.array([0.0, 0.0, 10.0])),
        world_vel=el.SpatialMotion(linear=jnp.array([5.0, 0.0, 0.0])),
        inertia=el.SpatialInertia(mass=1.0),
    ),
    name="ball",
)

@el.map
def gravity(f: el.Force, inertia: el.Inertia) -> el.Force:
    return f + el.SpatialForce(linear=inertia.mass() * jnp.array([0.0, 0.0, -9.81]))

sys = el.six_dof(sys=gravity, integrator=el.Integrator.Rk4)
w.run(
    sys,
    simulation_rate=120.0,
    max_ticks=600,
    db_path=os.environ.get("ELODIN_DB_PATH", "sim_db"),
    interactive=False,
)
```

## World, Body, Components & Archetypes

- **World**:
  - `eid = w.spawn(archetype_or_list, name="sat", id="sat")` returns `el.EntityId`.
  - `w.insert(eid, more_archetypes)` attaches extra components to an existing entity.
  - `w.schematic(ui_schematic, "main.kdl")` embeds a schematic into the recorded DB.
  - `w.build(sys, ...)` compiles without starting the server; `w.to_jax(sys, ...)` exports a pure JAX `JaxSim`.
- **Built-in `el.Body` archetype** provides five world/body 6DoF components:
  - `world_pos: el.WorldPos` (`SpatialTransform`, shape `(7,)`)
  - `world_vel: el.WorldVel` (`SpatialMotion`, shape `(6,)`)
  - `inertia: el.Inertia` (`SpatialInertia`, shape `(7,)`, **body frame**)
  - `force: el.Force` (`SpatialForce`, shape `(6,)`)
  - `world_accel: el.WorldAccel` (`SpatialMotion`, shape `(6,)`)
- **Custom `el.Component`** uses `typing.Annotated` + `el.ComponentType(dtype, shape)`:

```python
import typing as ty
from dataclasses import field
import elodin as el
import jax
import jax.numpy as jnp

Wind = ty.Annotated[
    jax.Array,
    el.Component(
        "wind",
        el.ComponentType(el.PrimitiveType.F64, (3,)),
        metadata={"element_names": "x,y,z"},
    ),
]
ScalarTemp = ty.Annotated[
    jax.Array,
    el.Component("temp_k", el.ComponentType.F64),  # scalar ()
]
```

- **Reserved component metadata keys**:
  - `element_names`: comma-separated labels (`"x,y,z"`) used by Inspector and `--flatten` exports.
  - `external_control`: `"true"` prevents simulation systems from overwriting externally written data.
  - `private`: `"true"` hides component from default `elodin-db export` (include via `--include-private`).
  - `transient`: `"true"` keeps state in RAM only (never written to DB).
  - `record_every_tick`: `"true"` disables default sparse (`on_change()`) recording.
- **Custom `el.Archetype`** or ad-hoc `el.C(CompType, value)`:

```python
@el.dataclass
class AeroState(el.Archetype):
    wind: Wind = field(default_factory=lambda: jnp.zeros(3, dtype=jnp.float64))
    temp: ScalarTemp = field(default_factory=lambda: jnp.float64(300.0))

# Or spawn inline without a class:
# w.spawn([el.Body(...), el.C(Wind, jnp.zeros(3))], name="probe")
```

## Headless `w.run(...)` Options

| Argument | Default | Notes |
|----------|---------|-------|
| `system` | required | Composed `el.System` pipeline |
| `simulation_rate` | `120.0` | Physics tick rate in Hz (`dt = 1 / simulation_rate`) |
| `max_ticks` | `None` | Always set explicitly for bounded headless runs |
| `db_path` | `None` | DB directory (falls back to `ELODIN_DB_PATH` env var) |
| `interactive` | `True` | **Set `interactive=False`** so headless runs exit at `max_ticks` |
| `telemetry_rate` | `None` | DB commit Hz; defaults to `simulation_rate` (must divide it) |
| `generate_real_time` | `False` | `False` runs as fast as CPU allows; `True` paces wall-clock |
| `start_timestamp` | `None` | Starting epoch in microseconds (`0` for zero-based time) |
| `backend` | `"cranelift"` | `"cranelift"`, `"jax-cpu"`, or `"jax-gpu"` |
| `optimize` | `False` | Extra compiler optimization (slower startup, faster long runs) |
| `workers` | `1` | Cranelift worker threads for parallel entity chunks |

## CLI Subcommands (Direct Python & `elodin` Binary)

Running a script that calls `w.run(...)` directly invokes Elodin's embedded CLI parser:

```bash
# Headless execution on an isolated port (NOTE: port+1 is bound by DB Asset HTTP server!)
python sim.py run --no-s10 127.0.0.1:14200

# Dry ECS schema inspection as JSON (fast, runs 0 ticks — great pre-flight check)
python sim.py components

# Dump declared el.monte_carlo.params_spec schema as JSON
python sim.py params

# Fixed-tick performance benchmark
python sim.py bench --ticks 1000 --detail

# Via native Elodin CLI wrappers
elodin run sim.py
elodin editor sim.py
```

## Backend Selection: `cranelift` vs `jax-cpu`

- **`"cranelift"` (default)**: Pure-Rust StableHLO JIT compiling each tick into a single native CPU call with zero Python overhead in the hot loop. Fastest for almost all physics simulations.
- **`"jax-cpu"`**: Runs via JAX XLA on CPU. Use when a system calls JAX ops Cranelift does not lower (e.g., `jnp.linalg.pinv` / matrix factorizations as in `examples/cube-sat/main.py`).
- **`ELODIN_BACKEND`** env var (`cranelift`, `jax-cpu`, `jax-gpu`) overrides the `backend=` argument in Python.
