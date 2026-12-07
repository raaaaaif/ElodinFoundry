# Elodin v0.21.1 Verified Internals

All facts below were empirically verified against installed `elodin 0.21.1+ac897fa`, `elodin-db 0.21.1+ac897fa`, and PyPI `elodin==0.21.1` (Python 3.13.13, JAX 0.10.0, macOS ARM64 Apple M5 Pro).

## Binaries & Paths
- `elodin`: `.tools/bin/elodin` (`0.21.1+ac897fa`)
- `elodin-db`: `.tools/bin/elodin-db` (`0.21.1+ac897fa`)
- Python SDK: `.venv/bin/python` (`elodin==0.21.1`, `jax==0.10.0`, `duckdb==2.0.1`, `polars==2.2.0`, `pyarrow==26.0.1`, `scipy==1.18.1`)

## Key CLI & Runtime Behaviors (Verified!)
1. **Simulation scripts parse `sys.argv` inside `w.run()`**:
   - Subcommands: `run [--no-s10] [ADDR]`, `plan`, `params`, `components`.
   - `python sim.py components` outputs JSON schema of all entities, components, dtypes, shapes, `element_names`, and metadata!
   - Running `python sim.py` with no args prints usage and exits with code 2! Always invoke with `run --no-s10 127.0.0.1:<port>`.
   - Port `N` is Impeller TCP, port `N+1` is DB Asset HTTP Server, and port `N+2` is the gRPC server (`v0.21.1`). Always allocate a disjoint 4-port stride `(P..P+3)` for isolated concurrent runs (`allocate_port_pair` in `runner.py`) so parallel Monte Carlo / sweep workers never hit `os error 48` gRPC bind collisions!
   - Always pass `interactive=False` and explicit `max_ticks` + `db_path` for headless runs, otherwise the simulation stays open waiting for editor connections!
2. **Elodin-DB CLI (v0.21.1)**:
   - `elodin-db info <db_path>` — prints recording metadata.
   - `elodin-db list-components <db_path>` — lists all entity/component names.
   - `elodin-db query --eql "<expr>" [--offset ...] [--limit ...] [--flatten] [-f table|csv|parquet|arrow-ipc] <db_path>` — offline EQL or `--sql` query without starting a server!
   - `elodin-db export --format parquet|csv|arrow-ipc|mcap --flatten [--join] [--mono-us] -o <out_dir> <db_path>` — fast parallel offline export (one `.parquet`/`.csv` per component, or joined per entity).
   - `elodin-db merge`, `prune`, `compact`, `trim`, `truncate`, `time-align`, `drop`.
3. **Elodin Editor CLI & Native Screenshot Harness (v0.21.1)**:
   - `elodin editor [--addr HOST:PORT] [--schematic PATH(.kdl|.py)] [--replay] [--offline] <db_or_sim_path>`
   - Note: `--read-only` is NOT present in released `v0.21.1` (only on post-release `main`). Never pass `--read-only` to v0.21.1 `elodin editor`!
   - Native Metal GPU screenshot capture works out of the box via env vars:
     - `ELODIN_SCREENSHOT=/abs/path/out.png`
     - `ELODIN_SCREENSHOT_DELAY=6`
     - `ELODIN_SCREENSHOT_EXIT=1`
     - Optional: `ELODIN_SCREENSHOT_TIME=<seconds>`, `ELODIN_SCREENSHOT_TAB=<name>`
   - Always pass `--schematic <file.py|.kdl>` (or ensure `world.schematic(..., "main.kdl")` / default name) so the editor doesn't display `Failed to Load Active Schematic: schematics/main.kdl HTTP 400`.
4. **Python SDK Spatial Types & Gotchas**:
   - `el.WorldPos` = `el.SpatialTransform(angular=Quaternion, linear=jnp.array([x,y,z]))` -> shape `(7,)`, `element_names="q0,q1,q2,q3,x,y,z"` (identity quaternion has `q3=1.0`).
   - `el.WorldVel` = `el.SpatialMotion(angular=..., linear=...)` -> shape `(6,)`, `element_names="ωx,ωy,ωz,x,y,z"`.
   - `el.Force` = `el.SpatialForce(torque=..., linear=...)` -> shape `(6,)`, `element_names="τx,τy,τz,x,y,z"`. Passing `force=` raises `TypeError` in `v0.21.1`!
   - `el.Inertia` = `el.SpatialInertia(mass=..., inertia=jnp.array([Ix, Iy, Iz]))` -> shape `(7,)`, **BODY FRAME** (all other spatial types are WORLD FRAME!). Enforces triangle inequality `I1 + I2 >= I3` at construction time (e.g., `[1.0, 2.5, 3.0]` is valid). Empirically verified frame transform: `omega_body = q.inverse() @ omega_world`, `L_world = q @ (I_body @ omega_body)` (conserved to `< 1e-7%` on torque-free Dzhanibekov flips).
   - `el.Quaternion` exposes `identity`, `from_axis_angle`, `inverse`, `normalize`, `vector`, `integrate_body`, `*`, and `@` (NO `.conjugate()` or `.conj()`!).
   - **PEP 563 Trap**: NEVER place `from __future__ import annotations` in an Elodin simulation file — stringified hints break `@el.map`/`@el.system` with `AttributeError: 'ForwardRef' object has no attribute '__metadata__'`.
   - **`el.GraphQuery.edge_fold` Ordering**: `edge_fold(..., return_type=el.Force, init_value=el.SpatialForce())` **overwrites** `el.Force`; place it FIRST in `el.six_dof(sys=graph_force | per_body_force)`.
   - **Deterministic PRNG on Cranelift**: `jax.random.fold_in(jax.random.key(SEED), step.astype(jnp.uint32))` + `jax.random.normal(..., dtype=jnp.float64)` compiles natively on Cranelift (~100 ms).
   - `el.six_dof(sys=effectors, integrator=el.Integrator.Rk4 | el.Integrator.SemiImplicit)` integrates `el.Force` into `el.WorldVel` and `el.WorldPos`.
   - Systems use `@el.map`, `@el.map_seq`, or `@el.system` (with `el.Query` / `el.GraphQuery.edge_fold`) and compose via `|`.
   - Schematics can be authored cleanly in Python via `import elodin.ui as ui` (`ui.schematic`, `ui.viewport`, `ui.graph`, `ui.object_3d`, `ui.line_3d`, `ui.sphere`, `ui.box`, `ui.coordinate`) and attached via `w.schematic(..., "main.kdl")`! (`ui.cuboid` does NOT exist in `v0.21.1`.)
   - Cranelift JIT compiles tiny worlds in ~100ms (`backend="cranelift"` default; `"jax-cpu"` fallback for unsupported JAX ops).
5. **Elodin Monte Carlo**:
   - `el.monte_carlo.params_spec(...)`, `el.monte_carlo.params(...)`, `el.monte_carlo.result(...)`, plus `elodin monte-carlo quickstart|template|sample|run|resume|report`.
