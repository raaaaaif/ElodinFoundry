---
id: "10_estimation_control_and_gnc"
title: "Closed-Loop GNC: Kalman Estimation, Deterministic Noise, Cascaded PID & Disturbances"
elodin_version: "0.21.1"
tags: ["gnc", "kalman", "filter", "estimation", "noise", "prng", "pid", "cascaded", "anti-windup", "gust", "disturbance", "observer", "rmse"]
summary: "Persistent Kalman filter & PID state in el.Component, Cranelift-safe PRNG noise, wind gusts, and estimation_error RMSE grading."
---

# Closed-Loop GNC, Kalman Estimation & Disturbance Rejection

Author self-contained closed-loop Guidance, Navigation & Control (GNC) loops in pure JAX inside Elodin v0.21.1—running natively on Cranelift (`~100 ms` compile) without breaking JAX tracing.

## 1. Persistent State Components & Reproducible Sensor Noise

Never call Python `random` or `np.random` inside `@el.map`—JAX traces the function once and freezes a single constant! Instead, store a per-entity `U64` step counter and `SimTime` as custom `el.Component`s:

```python
import typing as ty
import elodin as el
import jax
import jax.numpy as jnp

SimTime   = ty.Annotated[jax.Array, el.Component("sim_time", el.ComponentType.F64)]
RngStep   = ty.Annotated[jax.Array, el.Component("rng_step", el.ComponentType.U64)]
MeasZ     = ty.Annotated[jax.Array, el.Component("meas_z", el.ComponentType.F64)]
KfState   = ty.Annotated[jax.Array, el.Component("kf_state", el.ComponentType(el.PrimitiveType.F64, (2,)), metadata={"element_names": "z_hat,vz_hat"})]
KfCov     = ty.Annotated[jax.Array, el.Component("kf_cov", el.ComponentType(el.PrimitiveType.F64, (2, 2)))]
IntErr    = ty.Annotated[jax.Array, el.Component("int_err", el.ComponentType.F64)]
ThrustCmd = ty.Annotated[jax.Array, el.Component("thrust_cmd", el.ComponentType.F64)]
GustForce = ty.Annotated[jax.Array, el.Component("gust_force", el.ComponentType.F64)]
```

**Deterministic Gaussian sensor noise (verified on Cranelift v0.21.1):**

```python
# Recommended: fold uint32 tick counter into fixed seed key
next_step = step + jnp.uint64(1)
key = jax.random.fold_in(jax.random.key(SEED), next_step.astype(jnp.uint32))
noise = SIGMA_MEAS * jax.random.normal(key, shape=(), dtype=jnp.float64)

# Pure-arithmetic fallback (zero PRNG ops): LCG uint64 hash + Box-Muller
# h1 = next_step * jnp.uint64(6364136223846793005) + jnp.uint64(1442695040888963407)
# h2 = h1 * jnp.uint64(6364136223846793005) + jnp.uint64(1442695040888963407)
# u1 = jnp.clip((h1 >> jnp.uint64(11)).astype(jnp.float64) * (1.0 / (1 << 53)), 1e-12, 1.0 - 1e-12)
# u2 = (h2 >> jnp.uint64(11)).astype(jnp.float64) * (1.0 / (1 << 53))
# noise = SIGMA_MEAS * jnp.sqrt(-2.0 * jnp.log(u1)) * jnp.cos(2.0 * jnp.pi * u2)
```

## 2. Separated Sensor/Kalman Estimator vs Estimate-Only Controller

Key engineering principles for closed-loop Kalman GNC in Elodin v0.21.1:
1. **Strict sensor/control separation (passes Auto-Ontology isolation proof)**: keep truth `el.WorldPos` strictly inside `sense_and_estimate`; `estimate_only_controller` MUST read ONLY estimated state (`KfState`, `IntErr`, `SimTime`) — never truth `WorldPos`/`WorldVel`!
2. **Include known control input `B * u_acc`** in Kalman prediction and use the **Joseph-form covariance update** `(I - K H) P_pred (I - K H)^T + K R K^T` for PSD stability.
3. **Mandatory annotations & `@el.dataclass` Archetype**: annotate every parameter and return type (`-> tuple[...]`), wrap custom fields in `@el.dataclass class GncState(el.Archetype):`, and spawn as a list `w.spawn([el.Body(...), GncState()], name="drone")`.

```python
from dataclasses import field
MASS, G, TARGET_Z, DT, SEED, SIGMA_MEAS = 1.5, 9.81, 10.0, 0.02, 42, 0.5
GUST_T0, GUST_T1, GUST_N = 4.0, 5.5, -4.0
EstZ = ty.Annotated[jax.Array, el.Component("est_z", el.ComponentType.F64)]

@el.dataclass
class GncState(el.Archetype):
    sim_time: SimTime = field(default_factory=lambda: jnp.float64(0.0))
    rng_step: RngStep = field(default_factory=lambda: jnp.uint64(0))
    meas_z: MeasZ = field(default_factory=lambda: jnp.float64(0.0))
    est_z: EstZ = field(default_factory=lambda: jnp.float64(0.0))
    kf_state: KfState = field(default_factory=lambda: jnp.array([0.0, 0.0], dtype=jnp.float64))
    kf_cov: KfCov = field(default_factory=lambda: jnp.eye(2, dtype=jnp.float64) * 0.25)
    int_err: IntErr = field(default_factory=lambda: jnp.float64(0.0))
    thrust_cmd: ThrustCmd = field(default_factory=lambda: jnp.float64(MASS * G))
    gust_force: GustForce = field(default_factory=lambda: jnp.float64(0.0))

@el.map
def sense_and_estimate(
    pos: el.WorldPos, t: SimTime, step: RngStep, x_hat: KfState, P: KfCov, prev_cmd: ThrustCmd,
) -> tuple[SimTime, RngStep, MeasZ, EstZ, KfState, KfCov]:
    next_step = step + jnp.uint64(1)
    key = jax.random.fold_in(jax.random.key(SEED), next_step.astype(jnp.uint32))
    z_meas = pos.linear()[2] + SIGMA_MEAS * jax.random.normal(key, shape=(), dtype=jnp.float64)
    u_acc = (prev_cmd - MASS * G) / MASS
    F = jnp.array([[1.0, DT], [0.0, 1.0]], dtype=jnp.float64)
    B = jnp.array([0.5 * DT * DT, DT], dtype=jnp.float64)
    Q = jnp.array([[0.25 * DT**4, 0.5 * DT**3], [0.5 * DT**3, DT**2]], dtype=jnp.float64) * 16.0
    H = jnp.array([[1.0, 0.0]], dtype=jnp.float64)
    R = jnp.float64(SIGMA_MEAS ** 2)
    x_pred = F @ x_hat + B * u_acc
    P_pred = F @ P @ F.T + Q
    K = (P_pred @ H.T)[:, 0] / ((H @ P_pred @ H.T)[0, 0] + R)
    x_upd = x_pred + K * (z_meas - x_pred[0])
    I_KH = jnp.eye(2, dtype=jnp.float64) - jnp.outer(K, H[0])
    P_upd = I_KH @ P_pred @ I_KH.T + jnp.outer(K, K) * R
    return t + DT, next_step, z_meas, x_upd[0], x_upd, P_upd

@el.map
def estimate_only_controller(x_hat: KfState, ie: IntErr, t: SimTime) -> tuple[IntErr, ThrustCmd, GustForce]:
    z_err = TARGET_Z - x_hat[0]
    vz_ref = jnp.clip(1.6 * z_err, -5.0, 5.0)
    ie_next = jnp.clip(ie + jnp.where(jnp.abs(z_err) < 4.0, z_err * DT, 0.0), -6.0, 6.0)
    cmd = jnp.clip(MASS * G + 6.0 * (vz_ref - x_hat[1]) + 3.0 * ie_next, 0.0, 45.0)
    gust = jnp.where((t >= GUST_T0) & (t <= GUST_T1), GUST_N, 0.0)
    return ie_next, cmd, gust

@el.map
def apply_gnc_forces(f: el.Force, inertia: el.Inertia, cmd: ThrustCmd, gust: GustForce) -> el.Force:
    return f + el.SpatialForce(linear=jnp.array([0.0, 0.0, cmd + gust - inertia.mass() * G], dtype=jnp.float64))

# Spawn multi-archetype entity as a list and compose separated systems:
w.spawn([el.Body(world_pos=el.SpatialTransform(linear=jnp.zeros(3)), inertia=el.SpatialInertia(mass=MASS)), GncState()], name="drone")
sys = sense_and_estimate | estimate_only_controller | el.six_dof(sys=apply_gnc_forces, integrator=el.Integrator.Rk4)
```

Scalar sequential updates compile natively on **Cranelift**; for multi-axis `jnp.linalg.solve`/`pinv` (e.g. 6-state MEKF), pass `backend="jax-cpu"`.

## 3. Recording Truth, Measurement & Estimate for Deterministic Grading

Match component shapes so `physics_analyze(analysis_type="estimation_error")` and `verify_contract` (`estimation_rmse_improvement`) auto-align with zero column-mismatch errors:
- **3D layout (recommended for 6DoF)**: `truth_component="<entity>.world_pos"` (built-in 7-col `SpatialTransform`), `measurement_component="<entity>.meas_pos"` (`(3,)`, `element_names="x,y,z"`), `estimate_component="<entity>.est_pos"` (`(3,)`, `element_names="x,y,z"`).
- **1D scalar layout**: `truth_component="<entity>.truth_z"`, `measurement_component="<entity>.meas_z"`, `estimate_component="<entity>.est_z"` (all scalar `el.ComponentType.F64`; emit `pos.linear()[2]` and `x_upd[0]` alongside `kf_state`).

### Verification Pattern (`physics_analyze` + `verify_contract`)

1. Run `physics_analyze(run_id=..., analysis_type="estimation_error", entity="drone", params={"truth_component": "drone.world_pos", "measurement_component": "drone.meas_pos", "estimate_component": "drone.est_pos"})` (or scalar `truth_z`/`meas_z`/`est_z`) to confirm `estimate_rmse < measurement_rmse` (typical 50%–80% reduction even under gusts).
2. Run `verify_contract` with `finiteness`, `min_ticks`, `estimation_rmse_improvement({truth_component, estimate_component, measurement_component, min_factor: 1.5})`, and `step_response` (settling time, overshoot, steady-state error after gust recovery).
3. Plot `truth` vs `measurement` vs `estimate` via `render_visual(kind="timeseries", components=["drone.world_pos", "drone.meas_pos", "drone.est_pos"])`.
