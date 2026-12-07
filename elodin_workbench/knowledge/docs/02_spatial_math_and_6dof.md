---
id: "02_spatial_math_and_6dof"
title: "Spatial Vector Algebra, Quaternions, Frames & 6DoF Rigid-Body Physics"
elodin_version: "0.21.1"
tags: ["spatial", "SpatialTransform", "SpatialMotion", "SpatialForce", "SpatialInertia", "Quaternion", "six_dof", "Rk4", "6dof"]
summary: "Spatial vector layouts, constructor kwargs, body vs world frames, Quaternion ops, and el.six_dof integrators."
---

# Spatial Vector Algebra & 6DoF Physics

Elodin uses Featherstone spatial vector algebra for 6DoF rigid bodies. **Every spatial constructor requires `jax.Array` (`jnp.array([...])`) arguments — raw Python `list` inputs fail at runtime.**

## Spatial Types & Exact Memory Layouts (v0.21.1)

| Class | Component | Shape | Flat Layout (`element_names`) | Frame |
|-------|-----------|-------|-------------------------------|-------|
| `el.SpatialTransform` | `el.WorldPos` | `(7,)` | `[q0, q1, q2, q3, x, y, z]` (`q3 = w`) | **World** |
| `el.SpatialMotion` | `el.WorldVel` | `(6,)` | `[ωx, ωy, ωz, vx, vy, vz]` | **World** |
| `el.SpatialMotion` | `el.WorldAccel` | `(6,)` | `[αx, αy, αz, ax, ay, az]` | **World** |
| `el.SpatialForce` | `el.Force` | `(6,)` | `[τx, τy, τz, fx, fy, fz]` | **World** |
| `el.SpatialInertia` | `el.Inertia` | `(7,)` | `[Ixx, Iyy, Izz, Ixy, Ixz, Iyz, mass]` | **Body** |

### Constructors & Accessors (Verified v0.21.1)

```python
import elodin as el
import jax.numpy as jnp

# SpatialTransform: angular=Quaternion, linear=jnp.array(3,)  (NOT position= / pos=)
pos = el.SpatialTransform(
    angular=el.Quaternion.identity(),
    linear=jnp.array([0.0, 0.0, 10.0]),
)
q = pos.angular()       # -> el.Quaternion
xyz = pos.linear()      # -> jax.Array shape (3,)
arr7 = pos.asarray()    # -> [0., 0., 0., 1., 0., 0., 10.]

# SpatialMotion: angular=jnp.array(3,), linear=jnp.array(3,)  (NOT velocity= / vel=)
vel = el.SpatialMotion(
    angular=jnp.array([0.0, 0.0, 0.5]),
    linear=jnp.array([10.0, 0.0, 0.0]),
)
omega_w = vel.angular() # -> jax.Array shape (3,)
v_w = vel.linear()      # -> jax.Array shape (3,)

# SpatialForce: torque=jnp.array(3,), linear=jnp.array(3,)
# IMPORTANT: constructor kwarg is `linear=` (passing `force=` raises TypeError!)
f = el.SpatialForce(
    torque=jnp.array([0.0, 0.0, 0.1]),
    linear=jnp.array([0.0, 0.0, -9.81]),
)
tau_w = f.torque()      # -> jax.Array shape (3,)
f_w = f.force()         # -> jax.Array shape (3,) (f.linear() is an alias)

# SpatialInertia (BODY frame about COM)
# Off-diagonals are signed tensor entries I_xy = -∫xy dm (negate CAD products of inertia).
inertia = el.SpatialInertia(
    mass=2.5,
    inertia=jnp.array([0.08, 0.11, 0.16]),
    # inertia_off_diag=jnp.array([0.0, 0.0, 0.0]),  # optional
)
m = inertia.mass()                # scalar jax.Array
i_diag = inertia.inertia_diag()   # shape (3,)
i_mat = inertia.inertia_matrix()  # shape (3, 3)
```

Concrete `SpatialInertia` inputs are validated at construction: `mass > 0`, finite entries, positive-definite inertia tensor, and principal moments must satisfy the physical triangle inequality `λ1 + λ2 >= λ3`.

## Body Frame vs World Frame Conversions

- **`el.Inertia` is expressed in the BODY frame.**
- **`el.WorldPos`, `el.WorldVel`, `el.Force`, and `el.WorldAccel` are ALL in the WORLD frame.**
- `pos.angular()` maps **body -> world**; `pos.angular().inverse()` maps **world -> body**.

```python
@el.map
def body_thruster_and_damping(
    pos: el.WorldPos, vel: el.WorldVel, f: el.Force
) -> el.Force:
    q = pos.angular()
    q_inv = q.inverse()

    # World -> Body
    omega_body = q_inv @ vel.angular()

    # Compute thruster force & PD torque in body frame
    thrust_body = jnp.array([0.0, 0.0, 15.0])
    torque_body = -0.2 * omega_body

    # Body -> World before returning el.Force
    return f + el.SpatialForce(
        linear=q @ thrust_body,
        torque=q @ torque_body,
    )
```

## Quaternion Operations

Elodin quaternions use **scalar-last** `[x, y, z, w]` (`q0, q1, q2, q3`), so `Quaternion.identity().vector()` is `[0, 0, 0, 1]`:

```python
q_id = el.Quaternion.identity()
q_rot = el.Quaternion.from_axis_angle(jnp.array([0.0, 0.0, 1.0]), jnp.pi / 4.0)
q_inv = q_rot.inverse()
q_unit = q_rot.normalize()
q_vec = q_rot.vector()          # shape (4,) -> [qx, qy, qz, qw]
q_comp = q_rot * q_id           # compose rotations (NOT +)
v_rot = q_rot @ jnp.array([1.0, 0.0, 0.0])  # rotate 3D vector or Spatial*
q_next = q_rot.integrate_body(omega_body * dt)

# Attitude error (body frame) from current q to goal quaternion q_goal:
q_err_vec = (q.inverse() * q_goal).vector()
att_err = jnp.sign(jnp.where(q_err_vec[3] >= 0.0, 1.0, -1.0)) * q_err_vec[:3]
```

## 6DoF Dynamics: `el.six_dof(...)`

```python
sys = el.six_dof(
    sys=gravity | drag | thrust,       # effector pipeline computing el.Force
    integrator=el.Integrator.Rk4,      # default: Rk4
    # time_step=None,                  # defaults to 1.0 / simulation_rate
)
```

Inside each integrator stage, `el.six_dof` automatically runs `clear_forces | effectors | calc_accel`:
1. Zeros `el.Force` for all bodies before evaluating `sys=effectors`.
2. Rotates `vel.angular()` and `force` into body frame, automatically includes the Euler gyroscopic term `-ω_b × (I ω_b)`, solves `I α_b = τ_b - ω_b × (I ω_b)` and `a_w = F_w / m`, and normalizes quaternions.

### Choosing an `el.Integrator`

| Integrator | Order / Evals | Best Use Case |
|------------|---------------|---------------|
| `Integrator.Rk4` | 4th / 4 evals | **Default**: smooth general 6DoF, control, ballistics, short/medium orbits |
| `Integrator.Verlet` | 2nd / 2 evals | Symplectic for position-only conservative forces (long-term N-body / orbits) |
| `Integrator.Dp54` | 5th / 7 evals | Fixed-step Dormand-Prince; populates optional `el.StepError` |
| `Integrator.Rk78` | 8th / 13 evals | Ultra-accurate long smooth orbital propagations; populates `el.StepError` |
| `Integrator.Rk2` / `Rk3` | 2nd / 3rd | Fast low-cost or discontinuous contact dynamics |
| `Integrator.SemiImplicit` | 1st / 1 eval | Cheap explicit angular step — **avoid for fast-spinning asymmetric bodies** |
