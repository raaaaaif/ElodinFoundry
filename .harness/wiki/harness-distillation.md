# Empirical Harness Distillation Log (V1 -> V2)

Distilled directly from `gpt-6-luna` execution trajectories on the 18-task ElodinBench Dev Split (`dev_B_generic_luna.json` and `dev_C0_workbench_v1_luna.json`).

## Baseline Results (18 Dev Tasks, `gpt-6-luna`)
- **B (`B_generic_cheap`)**: `3 / 18` (**16.7%**), `$0.0290` total (`$0.00967` / success), 13/18 failed with `execution_or_sdk_failure`.
- **C0 (`C0_workbench_v1_cheap`)**: `8 / 18` (**44.4%** raw; 4 tasks had valid physics but hit flat-key mismatch in `analyze_kinematics`/grader, and 6 tasks revealed genuine systemic harness friction!), `$0.0672` total (`$0.00373` mean cost, 65.5% prompt cache hit, 0 safety violations).

## Systemic Failure Modes Discovered & Compiled Into Software (V2)
1. **Rust Panic (`world.rs:258`) from ECS Component vs Value Class Confusion (`dev_12_novel_mars_drop`)**:
   - *Observed*: `gpt-6-luna` authored `@el.map def gravity_drag(..., vel: el.SpatialMotion)` instead of `vel: el.WorldVel`, passing dry-schema check and panicking Rust at runtime.
   - *Compiled Fix*: Added deterministic AST rule `spatial_value_as_component_annotation` to `validator.py` catching `SpatialTransform/Motion/Force/Inertia` in system annotations with exact replacement hints, plus added pitfall #17 to runtime KB `08_common_pitfalls_and_fixes.md`.
2. **Parallel Port Race & Metric Key Mismatch in `sim_sweep` (`dev_08_multistep_sweep_angle`)**:
   - *Observed*: Concurrent sweep workers raced on `allocate_port_pair()` (TOCTOU) and `analyze_kinematics` returned `apogee_z` without flat `max_z`.
   - *Compiled Fix*: Thread-safe monotonic `_PORT_LOCK` port-pair allocator in `runner.py`; added flat convenience aliases (`max_z`, `min_z`, `final_z`, `max_x`, `final_speed`, `final_angular_speed`, `has_nan`, `has_inf`, `max_quat_norm_error`) in `physics.py`.
3. **Verification Check Schema Friction (`dev_01`, `dev_04`, `dev_06`, `dev_07`)**:
   - *Observed*: Cheap model naturally guessed `target_value`, `tolerance`, `max_value`, `max_drift_pct`, `max_ecc`, `max_steady_state_err`, `max_pos_error`, omitted `entity` when single-entity DB existed, wanted virtual norm columns (`ω_norm`, `speed`), and expected `range_bound` to support peak/final stat checks.
   - *Compiled Fix*: Extended `verifier.py` with entity auto-inference, canonical alias resolution, virtual norm series (`omega_norm`/`speed`/`pos_norm`), `stat` selector (`all|max|min|final|initial`), and exact 1-line check schema guide in `schemas.py` + `SYSTEM_PROMPT_V2`.
4. **PID Integral Windup Physics Defect (`dev_04_routine_drone_pid`)**:
   - *Observed*: Independent verifier caught real physical overshoot (`final_z = 10.347 m` vs `10.0 ± 0.3 m`) caused by integral windup during climb.
   - *Compiled Fix*: Added conditional anti-windup (`|err| < 4.0`, clamped `[-3.0, 3.0]`) to `altitude_pid_drone` blueprint.
5. **DuckDB SQL `read_parquet()` Friction (`dev_06`)**:
   - *Observed*: Model attempted `FROM read_parquet(...)` instead of querying registered DuckDB views (`entity_component`).
   - *Compiled Fix*: Clarified `DbQueryInput.sql` schema description and prompt guidance.
6. **Redundant Turn Elimination (Cost Optimization)**:
   - *Observed*: Model called `checkpoint_manage` and `sim_validate` redundantly around `sim_create_or_edit`, wasting 2 turns (~25–30% cost).
   - *Compiled Fix*: GEPA-refined `SYSTEM_PROMPT_V2` stating `sim_create_or_edit` already checkpoints and dry-validates.
