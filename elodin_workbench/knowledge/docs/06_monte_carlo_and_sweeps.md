---
id: "06_monte_carlo_and_sweeps"
title: "Monte Carlo Campaigns, Parameter Specs & Isolated Parallel Sweeps"
elodin_version: "0.21.1"
tags: ["monte-carlo", "params_spec", "params", "result", "spec.toml", "campaign.toml", "sweep", "parallel", "lhs"]
summary: "el.monte_carlo.params_spec/params/result, spec.toml & campaign.toml, and collision-free parallel sweeps."
---

# Monte Carlo Campaigns & Parameter Sweeps

Elodin v0.21.1 includes native campaign orchestration (`el.monte_carlo` + `elodin monte-carlo`) and supports clean isolated parallel sweeps without mutating simulation source files.

## Declaring & Reading Parameters (`el.monte_carlo`)

Outside a campaign, `el.monte_carlo.params(PARAMS)` returns the declared defaults so the same script runs identically for single runs and campaigns.

```python
import os
import elodin as el
import jax.numpy as jnp

PARAMS = el.monte_carlo.params_spec(
    mass=el.monte_carlo.Param(float, default=1.5, min=0.5, max=5.0),
    drag_cd=el.monte_carlo.Param(float, default=0.47, min=0.2, max=1.2),
    thrust_gain=el.monte_carlo.Param(float, default=1.0, min=0.8, max=1.2),
)

params = el.monte_carlo.params(PARAMS)
mass = float(params["mass"])
drag_cd = float(params.get("drag_cd", 0.47))
# Metadata attributes on `params`:
#   params.run_id, params.seed, params.db_path, params.db_addr, params.run_dir

# Verify declared schema from CLI (prints JSON):
#   python sim.py params
```

Emit scalar per-run outputs at the end of a run (e.g., in `post_step` on the final tick) to write `result.json`, automatically merged into the campaign's `results.csv`:

```python
def post_step(tick: int, ctx: el.StepContext) -> None:
    if tick >= MAX_TICKS - 1:
        pos = ctx.read_component("vehicle.world_pos")
        el.monte_carlo.result(
            final_x=float(pos[4]),
            final_z=float(pos[6]),
        )

w.run(
    sys,
    simulation_rate=120.0,
    max_ticks=MAX_TICKS,
    db_path=params.db_path or os.environ.get("ELODIN_DB_PATH"),
    post_step=post_step,
    interactive=False,
)
```

For SITL external controllers, allocate per-worker UDP/TCP ports via `el.monte_carlo.port("state", 9003)` (reads `ELODIN_MC_PORT_STATE`).

## Sampling Spec (`spec.toml`) & Campaign Config (`campaign.toml`)

```toml
# spec.toml — Latin Hypercube Sampling (LHS) with fixed seed for reproducibility
[monte_carlo]
n_samples = 30
seed = 42
method = "lhs"

[monte_carlo.variables]
mass = { dist = "uniform", min = 1.0, max = 2.0 }
drag_cd = { dist = "uniform", min = 0.3, max = 0.8 }
wind = { dist = "normal", mean = 0.0, std = 0.5 }
```

```toml
# campaign.toml — worker pool, dynamic ports, retention, and scoring hooks
workers = 4
timeout = "90s"
retries = 0
continue_on_error = true

[resources]
db_port = "auto"        # allocates collision-free (db_port, db_port+1) asset port pair
port_stride = 40

[resources.ports]
state = "auto"
command = "auto"

[retention]
keep_run_db = "on-fail" # "always" | "on-fail" | "never"
compact_run_db = true

[hooks]
post_run = "hooks/score.py"
post_campaign = "hooks/report.py"
```

## Native Campaign CLI Commands

```bash
# Scaffold spec.toml + campaign.toml + hooks from a sim's params_spec
elodin monte-carlo quickstart sim.py campaigns/my_study

# Materialize a plan.csv from spec.toml
elodin monte-carlo sample campaigns/my_study/spec.toml -o campaigns/my_study/plan.csv

# Execute campaign (produces results.csv, perf.csv, summary.json, campaign_summary.txt)
elodin monte-carlo run sim.py \
  --campaign campaigns/my_study/campaign.toml \
  --spec campaigns/my_study/spec.toml \
  --out dbs/my_campaign \
  --workers 4

# Re-run only missing or failed runs
elodin monte-carlo resume dbs/my_campaign
```

## Isolated Parallel Sweeps & Performance Hygiene

1. **Port isolation**: Every concurrent Elodin process binds TWO consecutive TCP ports: `N` (Impeller DB) and `N+1` (DB Asset HTTP server). Never launch two workers on the same port or adjacent ports (`N` and `N+1`).
2. **DB isolation**: Always assign each run its own fresh `db_path` (e.g., `runs/sweep_001/db`).
3. **Env-based parameter overrides**: Support `ELODIN_WORKBENCH_PARAMS_JSON` (or `el.monte_carlo.params`) in simulation scripts so workbench sweeps execute parameterized grids cleanly in parallel without editing Python files per run.
4. **Shared Cranelift constant cache**: Large immutable JAX lookup tables (>1 MB) closed over in systems are content-addressed and mmap-shared via `ELODIN_CACHE_DIR` across workers — preventing N-copy RAM blowups.
5. **Reproducibility**: Keep the LHS `seed` fixed across model iterations so campaign distribution deltas reflect physics/control changes rather than sampling noise.
