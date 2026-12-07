---
id: "09_custom_rigid_body_and_orbital_dynamics"
title: "Custom 6DoF Rigid-Body Dynamics, J2 Orbital Perturbations & Variable-Mass Descent"
elodin_version: "0.21.1"
tags: ["rigid-body", "dzhanibekov", "inertia", "euler", "angular-momentum", "j2", "oblateness", "lunar", "mars", "descent", "variable-mass", "staging"]
summary: "Asymmetric 3D inertia & Dzhanibekov flips, custom-mu/J2 gravity, and variable-mass powered descent with touchdown clamps."
---

# Custom 6DoF Rigid-Body, Orbital & Variable-Mass Dynamics

Reusable Elodin v0.21.1 patterns for authoring custom aerospace & rigid-body simulations from scratch (`write_file`). **Never** put `from __future__ import annotations` in Elodin simulation scripts (PEP 563 turns `@el.map` component annotations into `ForwardRef` and crashes).

## 1. Asymmetric 3D Rigid Body & Torque-Free Euler / Dzhanibekov Effect

A rigid body with distinct principal moments `Ix < Iy < Iz` (body frame) is unstable when spun near its intermediate axis `Iy` (Dzhanibekov / tennis-racket flip). `el.six_dof` solves Euler's gyroscopic equation `I α_b = τ_b - ω_b × (I ω_b)` automatically—even with zero external forces (`sys=None`).

- **Quaternion API (verified v0.21.1)**: use `q.inverse()` (**NOT** `.conjugate()` or `.conj()`), `q1 * q2` for composition, and `q @ vec` for rotating 3D vectors (`body -> world`; `q.inverse() @ vec` maps `world -> body`).
- **Integrator rule**: use `el.Integrator.Rk4` (or `Dp54` with `el.StepError`) and small `dt` (e.g., `240 Hz`). **Never** use `SemiImplicit` on asymmetric spinners—explicit gyroscopic stepping leaks rotational energy.
- **Physical inertia check**: `el.SpatialInertia(mass=m, inertia=jnp.array([Ix, Iy, Iz]))` enforces `mass > 0`, positive-definiteness, and triangle inequality `Ix + Iy >= Iz`.

```python
import typing as ty
import elodin as el
import jax
import jax.numpy as jnp

I_DIAG = jnp.array([0.08, 0.14, 0.20], dtype=jnp.float64)   # Ix < Iy < Iz (body frame)
W0 = jnp.array([0.08, 8.0, 0.08], dtype=jnp.float64)        # spin on Iy + small perturbation

BodyOmega = ty.Annotated[jax.Array, el.Component("body_omega", el.ComponentType(el.PrimitiveType.F64, (3,)), metadata={"element_names": "wx,wy,wz"})]
AngMomW = ty.Annotated[jax.Array, el.Component("ang_mom_w", el.ComponentType(el.PrimitiveType.F64, (3,)), metadata={"element_names": "lx,ly,lz"})]
RotEnergy = ty.Annotated[jax.Array, el.Component("rot_energy", el.ComponentType.F64)]

@el.map
def rigid_body_diagnostics(pos: el.WorldPos, vel: el.WorldVel, inertia: el.Inertia) -> tuple[BodyOmega, AngMomW, RotEnergy]:
    q = pos.angular()
    omega_b = q.inverse() @ vel.angular()              # world -> body angular rate
    L_b = inertia.inertia_diag() * omega_b             # principal-axis body angular momentum
    L_w = q @ L_b                                      # conserved world-frame angular momentum
    T_rot = 0.5 * jnp.dot(omega_b, L_b)                # conserved rotational kinetic energy
    return omega_b, L_w, T_rot

w = el.World()
w.spawn([
    el.Body(
        world_pos=el.SpatialTransform(angular=el.Quaternion.identity(), linear=jnp.zeros(3)),
        world_vel=el.SpatialMotion(angular=W0),
        inertia=el.SpatialInertia(mass=2.0, inertia=I_DIAG),
    ),
    el.C(BodyOmega, W0),
    el.C(AngMomW, I_DIAG * W0),
    el.C(RotEnergy, 0.5 * jnp.dot(W0, I_DIAG * W0)),
], name="rigid_body")

sys = el.six_dof(integrator=el.Integrator.Rk4) | rigid_body_diagnostics
```

Under RK4 at 240 Hz, `body_omega[1]` flips cleanly between `+8` and `-8 rad/s` while `rot_energy` and `||ang_mom_w||` remain conserved to `< 1e-8` relative drift (verify via `verify_contract` `angular_momentum_drift_max` and `quat_norm_tol`).

## 2. Central-Body Gravity (Custom $\mu$) & J2 Oblateness Perturbation

Use standard gravitational constants for non-Earth bodies without hardcoding Earth parameters:

| Body | $\mu = GM$ ($\text{m}^3/\text{s}^2$) | Equatorial Radius $R_{\text{eq}}$ (m) | $J_2$ | Surface $g_0$ ($\text{m}/\text{s}^2$) |
|------|--------------------------------------|---------------------------------------|-------|---------------------------------------|
| Earth | `3.986004418e14` | `6_378_137.0` | `1.08262668e-3` | `9.80665` |
| Moon | `4.9048695e12` | `1_737_400.0` | `2.027e-4` | `1.622` |
| Mars | `4.282837e13` | `3_396_190.0` | `1.96045e-3` | `3.721` |

For periapsis radius $r_p = R_{\text{eq}} + h_p$ and eccentricity $e \in [0, 1)$, initialize `pos = [r_p, 0, 0]` and `vel = [0, v_p*cos(inc), v_p*sin(inc)]` with $v_p = \sqrt{\mu (1 + e) / r_p}$ and orbital period $T = 2\pi \sqrt{a^3 / \mu}$, $a = r_p / (1 - e)$.

```python
MU = 3.986004418e14
R_EQ = 6_378_137.0
J2 = 1.08262668e-3  # set 0.0 for pure Keplerian two-body

@el.map
def central_gravity_j2(pos: el.WorldPos, f: el.Force, inertia: el.Inertia) -> el.Force:
    r_vec = pos.linear()
    r = jnp.maximum(jnp.linalg.norm(r_vec), 1.0)       # zero-safe radius guard
    m = inertia.mass()
    a_newton = -MU * r_vec / (r ** 3)
    x, y, z = r_vec[0], r_vec[1], r_vec[2]
    z2_r2 = 5.0 * (z * z) / (r * r)
    a_j2 = (-1.5 * J2 * MU * (R_EQ ** 2) / (r ** 5)) * jnp.array(
        [x * (1.0 - z2_r2), y * (1.0 - z2_r2), z * (3.0 - z2_r2)], dtype=jnp.float64
    )
    return f + el.SpatialForce(linear=m * (a_newton + a_j2))
```

Verify J2 physics via secular nodal precession $\dot{\Omega} = -\frac{3}{2} J_2 \left(\frac{R_{\text{eq}}}{a(1 - e^2)}\right)^2 n \cos i$ with $n = 2\pi / T$.

## 3. Variable-Mass Powered Descent, Custom Archetypes & Touchdown Clamp

Mandatory ECS rules for custom multi-archetype entities (verified v0.21.1):
- Decorate every `class MyArch(el.Archetype):` with `@el.dataclass` and spawn as a **list**: `w.spawn([el.Body(...), LanderState()], name="lander")` (never varargs, never call an `Annotated` alias like `PropellantMass(200.0)`).
- Every `@el.map` / `@el.system` MUST annotate ALL inputs and its return type (`-> el.Force` or `-> tuple[ThrustCmd, PropellantMass, el.Inertia]`).
- Update `el.Inertia` with dynamic `el.SpatialInertia(mass=next_mass, inertia=...)` **before** `el.six_dof`, apply forces **inside** `el.six_dof`, and latch touchdown **after** `el.six_dof`:

```python
from dataclasses import field
DRY_MASS, PROP0, G_BODY, ISP, G0, T_MAX, DT = 500.0, 200.0, 1.622, 311.0, 9.80665, 3500.0, 0.02
I0 = jnp.array([200.0, 200.0, 150.0], dtype=jnp.float64)

PropellantMass = ty.Annotated[jax.Array, el.Component("propellant_mass", el.ComponentType.F64)]
ThrustCmd = ty.Annotated[jax.Array, el.Component("thrust_cmd", el.ComponentType.F64)]
Landed = ty.Annotated[jax.Array, el.Component("landed", el.ComponentType.F64)]

@el.dataclass
class LanderState(el.Archetype):
    propellant_mass: PropellantMass = field(default_factory=lambda: jnp.float64(PROP0))
    thrust_cmd: ThrustCmd = field(default_factory=lambda: jnp.float64(0.0))
    landed: Landed = field(default_factory=lambda: jnp.float64(0.0))

@el.map
def guidance_and_mass(
    pos: el.WorldPos, vel: el.WorldVel, prop: PropellantMass, landed: Landed
) -> tuple[ThrustCmd, PropellantMass, el.Inertia]:
    z = jnp.maximum(pos.linear()[2], 0.0)
    vz = vel.linear()[2]
    m_curr = DRY_MASS + prop
    vz_ref = -jnp.clip(0.25 * z, 0.5, 15.0)
    active = (prop > 0.0) & (landed < 0.5)
    thrust = jnp.where(active, jnp.clip(m_curr * (G_BODY + 1.5 * (vz_ref - vz)), 0.0, T_MAX), 0.0)
    next_prop = jnp.maximum(prop - (thrust / (ISP * G0)) * DT, 0.0)
    next_mass = DRY_MASS + next_prop
    return thrust, next_prop, el.SpatialInertia(mass=next_mass, inertia=I0 * (next_mass / (DRY_MASS + PROP0)))

@el.map
def descent_forces(pos: el.WorldPos, f: el.Force, inertia: el.Inertia, thrust: ThrustCmd, landed: Landed) -> el.Force:
    net = (pos.angular() @ jnp.array([0.0, 0.0, thrust], dtype=jnp.float64)) + jnp.array([0.0, 0.0, -G_BODY]) * inertia.mass()
    return f + el.SpatialForce(linear=jnp.where(landed < 0.5, net, jnp.zeros(3, dtype=jnp.float64)))

@el.map
def touchdown_clamp(pos: el.WorldPos, vel: el.WorldVel, landed: Landed) -> tuple[el.WorldPos, el.WorldVel, Landed]:
    hit = (landed > 0.5) | (pos.linear()[2] <= 0.0)
    lin_p = jnp.where(hit, pos.linear().at[2].set(0.0), pos.linear())
    lin_v = jnp.where(hit, jnp.zeros(3, dtype=jnp.float64), vel.linear())
    ang_v = jnp.where(hit, jnp.zeros(3, dtype=jnp.float64), vel.angular())
    return el.SpatialTransform(angular=pos.angular(), linear=lin_p), el.SpatialMotion(angular=ang_v, linear=lin_v), jnp.where(hit, 1.0, 0.0)

# Spawn multi-archetype entity as a LIST:
w.spawn([el.Body(world_pos=el.SpatialTransform(linear=jnp.array([0.0, 0.0, 500.0])), inertia=el.SpatialInertia(mass=DRY_MASS + PROP0, inertia=I0)), LanderState()], name="lander")
sys = guidance_and_mass | el.six_dof(sys=descent_forces, integrator=el.Integrator.Rk4) | touchdown_clamp
```

For multi-stage rockets, drop dry mass cleanly with `jnp.where(t >= T_SEP, M_DRY_2 + prop2, M_DRY_1 + prop1)`—never branch on traced time with Python `if`.
