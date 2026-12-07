"""Composable Elodin v0.21.1 simulation blueprints (accelerators, NOT closed capability walls).

Every generated simulation is pure, editable, idiomatic Elodin Python SDK code with:
- parameterized physics constants (readable via JSON env override for sweeps!)
- explicit `el.six_dof(..., integrator=el.Integrator.Rk4)`
- native `elodin.ui` schematic
- clean headless execution (`interactive=False`, `max_ticks`, `db_path`)
"""

from __future__ import annotations

from typing import Any

TEMPLATE_CATALOG: dict[str, dict[str, Any]] = {
    "projectile_drag": {
        "description": "3D ballistic projectile with uniform gravity, quadratic air drag, and optional ground bounce",
        "defaults": {
            "mass": 1.0,
            "v0_x": 20.0,
            "v0_y": 0.0,
            "v0_z": 25.0,
            "z0": 1.0,
            "gravity": 9.81,
            "cd": 0.47,
            "area": 0.0314,
            "rho": 1.225,
            "restitution": 0.0,
            "rate_hz": 120.0,
            "duration_s": 6.0,
        },
    },
    "harmonic_oscillator": {
        "description": "3D mass-spring-damper oscillator with exact analytical natural frequency sqrt(k/m) and damping ratio",
        "defaults": {
            "mass": 2.0,
            "k": 18.0,
            "c": 0.4,
            "x0": 1.5,
            "v0": 0.0,
            "rate_hz": 200.0,
            "duration_s": 10.0,
        },
    },
    "leo_orbit": {
        "description": "Earth satellite orbit with Newtonian gravity and optional J2 oblateness perturbation",
        "defaults": {
            "altitude_km": 500.0,
            "mass": 10.0,
            "eccentricity": 0.0,
            "inclination_deg": 51.6,
            "enable_j2": False,
            "rate_hz": 1.0,
            "duration_s": 5700.0,
        },
    },
    "altitude_pid_drone": {
        "description": "Quadrotor vertical/3D altitude & lateral hover PID controller under gravity and linear damping",
        "defaults": {
            "mass": 1.5,
            "target_z": 10.0,
            "z0": 0.0,
            "kp": 14.0,
            "ki": 1.5,
            "kd": 8.0,
            "max_thrust": 40.0,
            "drag_coeff": 0.15,
            "gravity": 9.81,
            "rate_hz": 120.0,
            "duration_s": 10.0,
        },
    },
    "n_body_gravity": {
        "description": "Multi-body gravitational system using Elodin GraphQuery.edge_fold",
        "defaults": {
            "rate_hz": 120.0,
            "duration_s": 8.0,
        },
    },
    "vertical_rocket": {
        "description": "Vertical sounding rocket ascent with finite burn time, fuel depletion, gravity, and quadratic drag",
        "defaults": {
            "dry_mass": 12.0,
            "prop_mass": 8.0,
            "thrust_n": 600.0,
            "burn_time_s": 4.0,
            "cd": 0.35,
            "area": 0.02,
            "rho": 1.225,
            "gravity": 9.81,
            "rate_hz": 120.0,
            "duration_s": 25.0,
        },
    },
    "cubesat_attitude_pd": {
        "description": "3-axis rigid-body CubeSat attitude detumbling / slew control using body-frame quaternion PD torque",
        "defaults": {
            "mass": 4.0,
            "ixx": 0.04,
            "iyy": 0.04,
            "izz": 0.02,
            "omega0_x": 0.3,
            "omega0_y": -0.2,
            "omega0_z": 0.15,
            "kp": 0.12,
            "kd": 0.18,
            "max_torque": 0.05,
            "rate_hz": 50.0,
            "duration_s": 20.0,
        },
    },
    "powered_descent_lander": {
        "description": "Planetary variable-mass powered descent lander with Tsiolkovsky propellant depletion, dynamic SpatialInertia, closed-loop throttle profile, and touchdown latch",
        "defaults": {
            "entity_name": "lander",
            "dry_mass": 400.0,
            "prop_mass": 600.0,
            "z0": 500.0,
            "vz0": -35.0,
            "vx0": 0.0,
            "gravity": 1.62,
            "isp": 311.0,
            "max_thrust": 15000.0,
            "decel_profile": 1.6,
            "kv": 2.5,
            "target_td_speed": 0.8,
            "rate_hz": 50.0,
            "duration_s": 45.0,
        },
    },
    "kalman_hover_gnc": {
        "description": "Closed-loop hover GNC with deterministic noisy altimeter, onboard 2-state Joseph-form discrete Kalman filter, and strict estimate-only controller isolation",
        "defaults": {
            "entity_name": "vehicle",
            "mass": 1.5,
            "gravity": 9.81,
            "z0": 0.0,
            "target_z": 10.0,
            "sensor_sigma": 0.6,
            "q_accel": 0.25,
            "kp": 4.5,
            "kd": 3.8,
            "ki": 0.5,
            "max_thrust": 40.0,
            "seed": 42,
            "rate_hz": 50.0,
            "duration_s": 16.0,
        },
    },
}


def render_simulation_template(template_name: str, overrides: dict[str, Any] | None = None) -> str:
    """Render an editable, idiomatic Elodin v0.21.1 simulation script from a composable blueprint."""
    if template_name not in TEMPLATE_CATALOG:
        raise ValueError(f"Unknown template '{template_name}'. Available: {sorted(TEMPLATE_CATALOG)}")
    cfg = dict(TEMPLATE_CATALOG[template_name]["defaults"])
    if overrides:
        cfg.update(overrides)

    if template_name == "projectile_drag":
        return f'''"""3D ballistic projectile with gravity, quadratic drag, and optional bounce."""
import json
import os
import elodin as el
import elodin.ui as ui
import jax.numpy as jnp

PARAMS = {cfg!r}
_ov = os.environ.get("ELODIN_WORKBENCH_PARAMS_JSON")
if _ov:
    PARAMS.update(json.loads(_ov))

MASS = float(PARAMS["mass"])
G = float(PARAMS["gravity"])
CD = float(PARAMS["cd"])
AREA = float(PARAMS["area"])
RHO = float(PARAMS["rho"])
RESTITUTION = float(PARAMS["restitution"])
RATE_HZ = float(PARAMS["rate_hz"])
MAX_TICKS = int(round(float(PARAMS["duration_s"]) * RATE_HZ))


def build_world() -> el.World:
    w = el.World()
    w.spawn(
        el.Body(
            world_pos=el.SpatialTransform(linear=jnp.array([0.0, 0.0, float(PARAMS["z0"])])),
            world_vel=el.SpatialMotion(
                linear=jnp.array([float(PARAMS["v0_x"]), float(PARAMS["v0_y"]), float(PARAMS["v0_z"])])
            ),
            inertia=el.SpatialInertia(mass=MASS),
        ),
        name="projectile",
    )
    w.schematic(
        ui.schematic(
            ui.hsplit(
                ui.tabs(
                    ui.viewport(
                        name="3D View",
                        pos="projectile.world_pos.translate(15, -25, 10)",
                        look_at="projectile.world_pos",
                        show_grid=True,
                    ),
                    share=0.62,
                ),
                ui.tabs(
                    ui.graph("projectile.world_pos", name="Position"),
                    ui.graph("projectile.world_vel", name="Velocity"),
                    share=0.38,
                ),
            ),
            ui.object_3d("projectile.world_pos", mesh=ui.sphere(radius=0.35, color="cyan")),
            ui.line_3d("projectile.world_pos", line_width=4.0, perspective=False, color="cyan"),
            coordinate=ui.coordinate(frame="ENU"),
        ),
        "main.kdl",
    )
    return w


@el.map
def gravity(f: el.Force, inertia: el.Inertia) -> el.Force:
    return f + el.SpatialForce(linear=jnp.array([0.0, 0.0, -G]) * inertia.mass())


@el.map
def aero_drag(v: el.WorldVel, f: el.Force) -> el.Force:
    vel = v.linear()
    speed = jnp.linalg.norm(vel)
    drag = -0.5 * RHO * CD * AREA * speed * vel
    return f + el.SpatialForce(linear=drag)


@el.map
def ground_contact(p: el.WorldPos, v: el.WorldVel) -> el.WorldVel:
    z = p.linear()[2]
    vz = v.linear()[2]
    hit = (z <= 0.0) & (vz < 0.0)
    bounced = jnp.where(
        RESTITUTION > 0.0,
        v.linear() * jnp.array([1.0, 1.0, -RESTITUTION]),
        jnp.zeros(3),
    )
    new_lin = jnp.where(hit, bounced, v.linear())
    return el.SpatialMotion(angular=v.angular(), linear=new_lin)


def build_system() -> el.System:
    return ground_contact | el.six_dof(sys=gravity | aero_drag, integrator=el.Integrator.Rk4)


if __name__ == "__main__":
    w = build_world()
    w.run(
        build_system(),
        simulation_rate=RATE_HZ,
        max_ticks=MAX_TICKS,
        db_path=os.environ.get("ELODIN_DB_PATH"),
        interactive=False,
    )
'''

    if template_name == "harmonic_oscillator":
        return f'''"""Damped 3D harmonic oscillator (mass-spring-damper)."""
import json
import os
import elodin as el
import elodin.ui as ui
import jax.numpy as jnp

PARAMS = {cfg!r}
_ov = os.environ.get("ELODIN_WORKBENCH_PARAMS_JSON")
if _ov:
    PARAMS.update(json.loads(_ov))

MASS = float(PARAMS["mass"])
K = float(PARAMS["k"])
C = float(PARAMS["c"])
X0 = float(PARAMS["x0"])
V0 = float(PARAMS["v0"])
RATE_HZ = float(PARAMS["rate_hz"])
MAX_TICKS = int(round(float(PARAMS["duration_s"]) * RATE_HZ))


def build_world() -> el.World:
    w = el.World()
    w.spawn(
        el.Body(
            world_pos=el.SpatialTransform(linear=jnp.array([X0, 0.0, 0.0])),
            world_vel=el.SpatialMotion(linear=jnp.array([V0, 0.0, 0.0])),
            inertia=el.SpatialInertia(mass=MASS),
        ),
        name="oscillator",
    )
    w.schematic(
        ui.schematic(
            ui.hsplit(
                ui.tabs(
                    ui.viewport(name="3D View", pos="(0,0,0,0,0,-5,2)", look_at="(0,0,0,0,0,0,0)", show_grid=True),
                    share=0.55,
                ),
                ui.tabs(
                    ui.graph("oscillator.world_pos", name="Position"),
                    ui.graph("oscillator.world_vel", name="Velocity"),
                    share=0.45,
                ),
            ),
            ui.object_3d("oscillator.world_pos", mesh=ui.sphere(radius=0.25, color="cyan")),
            ui.line_3d("oscillator.world_pos", line_width=3.0, perspective=False, color="cyan"),
            coordinate=ui.coordinate(frame="ENU"),
        ),
        "main.kdl",
    )
    return w


@el.map
def spring_damper(p: el.WorldPos, v: el.WorldVel, f: el.Force) -> el.Force:
    force = -K * p.linear() - C * v.linear()
    return f + el.SpatialForce(linear=force)


def build_system() -> el.System:
    return el.six_dof(sys=spring_damper, integrator=el.Integrator.Rk4)


if __name__ == "__main__":
    w = build_world()
    w.run(
        build_system(),
        simulation_rate=RATE_HZ,
        max_ticks=MAX_TICKS,
        db_path=os.environ.get("ELODIN_DB_PATH"),
        interactive=False,
    )
'''

    if template_name == "leo_orbit":
        return f'''"""Earth satellite LEO orbit with Newtonian two-body gravity and optional J2 oblateness."""
import json
import math
import os
import elodin as el
import elodin.ui as ui
import jax.numpy as jnp

PARAMS = {cfg!r}
_ov = os.environ.get("ELODIN_WORKBENCH_PARAMS_JSON")
if _ov:
    PARAMS.update(json.loads(_ov))

MU_EARTH = 3.986004418e14  # m^3/s^2
R_EARTH = 6371000.0        # m
J2_COEFF = 1.08262668e-3
ALT_M = float(PARAMS["altitude_km"]) * 1000.0
MASS = float(PARAMS["mass"])
ECC = float(PARAMS["eccentricity"])
INC_RAD = math.radians(float(PARAMS["inclination_deg"]))
ENABLE_J2 = bool(PARAMS["enable_j2"])
RATE_HZ = float(PARAMS["rate_hz"])
MAX_TICKS = int(round(float(PARAMS["duration_s"]) * RATE_HZ))

R_PERI = R_EARTH + ALT_M
V_PERI = math.sqrt(MU_EARTH * (1.0 + ECC) / R_PERI)


def build_world() -> el.World:
    w = el.World()
    w.spawn(
        el.Body(
            world_pos=el.SpatialTransform(linear=jnp.array([R_PERI, 0.0, 0.0])),
            world_vel=el.SpatialMotion(
                linear=jnp.array([0.0, V_PERI * math.cos(INC_RAD), V_PERI * math.sin(INC_RAD)])
            ),
            inertia=el.SpatialInertia(mass=MASS),
        ),
        name="satellite",
    )
    w.schematic(
        ui.schematic(
            ui.hsplit(
                ui.tabs(
                    ui.viewport(
                        name="Orbit 3D",
                        pos="(0,0,0,0,1.8e7,1.8e7,1.2e7)",
                        look_at="(0,0,0,0,0,0,0)",
                    ),
                    share=0.62,
                ),
                ui.tabs(
                    ui.graph("satellite.world_pos", name="Position"),
                    ui.graph("satellite.world_vel", name="Velocity"),
                    share=0.38,
                ),
            ),
            ui.object_3d("satellite.world_pos", mesh=ui.sphere(radius=250000.0, color="cyan")),
            ui.line_3d("satellite.world_pos", line_width=3.0, perspective=False, color="cyan"),
            coordinate=ui.coordinate(frame="ECEF"),
        ),
        "main.kdl",
    )
    return w


@el.map
def orbital_gravity(p: el.WorldPos, f: el.Force, inertia: el.Inertia) -> el.Force:
    r_vec = p.linear()
    r = jnp.maximum(jnp.linalg.norm(r_vec), 1.0)
    m = inertia.mass()
    f_newton = -MU_EARTH * m * r_vec / (r ** 3)
    if ENABLE_J2:
        x, y, z = r_vec[0], r_vec[1], r_vec[2]
        factor = -1.5 * J2_COEFF * MU_EARTH * (R_EARTH ** 2) * m / (r ** 5)
        z2_r2 = 5.0 * (z * z) / (r * r)
        f_j2 = factor * jnp.array([x * (1.0 - z2_r2), y * (1.0 - z2_r2), z * (3.0 - z2_r2)])
        total = f_newton + f_j2
    else:
        total = f_newton
    return f + el.SpatialForce(linear=total)


def build_system() -> el.System:
    return el.six_dof(sys=orbital_gravity, integrator=el.Integrator.Rk4)


if __name__ == "__main__":
    w = build_world()
    w.run(
        build_system(),
        simulation_rate=RATE_HZ,
        max_ticks=MAX_TICKS,
        db_path=os.environ.get("ELODIN_DB_PATH"),
        interactive=False,
    )
'''

    if template_name == "altitude_pid_drone":
        return f'''"""Quadrotor altitude PID hover controller in 6DOF."""
import json
import os
import typing as ty
from dataclasses import field
import elodin as el
import elodin.ui as ui
import jax
import jax.numpy as jnp

PARAMS = {cfg!r}
_ov = os.environ.get("ELODIN_WORKBENCH_PARAMS_JSON")
if _ov:
    PARAMS.update(json.loads(_ov))

MASS = float(PARAMS["mass"])
TARGET_Z = float(PARAMS["target_z"])
Z0 = float(PARAMS["z0"])
KP = float(PARAMS["kp"])
KI = float(PARAMS["ki"])
KD = float(PARAMS["kd"])
MAX_THRUST = float(PARAMS["max_thrust"])
DRAG = float(PARAMS["drag_coeff"])
G = float(PARAMS["gravity"])
RATE_HZ = float(PARAMS["rate_hz"])
DT = 1.0 / RATE_HZ
MAX_TICKS = int(round(float(PARAMS["duration_s"]) * RATE_HZ))

IntError = ty.Annotated[jax.Array, el.Component("int_error", el.ComponentType.F64)]
ThrustCmd = ty.Annotated[jax.Array, el.Component("thrust_cmd", el.ComponentType.F64)]


@el.dataclass
class HoverController(el.Archetype):
    int_error: IntError = field(default_factory=lambda: jnp.float64(0.0))
    thrust_cmd: ThrustCmd = field(default_factory=lambda: jnp.float64(MASS * G))


def build_world() -> el.World:
    w = el.World()
    w.spawn(
        [
            el.Body(
                world_pos=el.SpatialTransform(linear=jnp.array([0.0, 0.0, Z0])),
                world_vel=el.SpatialMotion(linear=jnp.zeros(3)),
                inertia=el.SpatialInertia(mass=MASS),
            ),
            HoverController(),
        ],
        name="drone",
    )
    w.schematic(
        ui.schematic(
            ui.hsplit(
                ui.tabs(
                    ui.viewport(
                        name="3D View",
                        pos="drone.world_pos.translate(8, -10, 4)",
                        look_at="drone.world_pos",
                        show_grid=True,
                    ),
                    share=0.6,
                ),
                ui.tabs(
                    ui.graph("drone.world_pos", name="Altitude"),
                    ui.graph("drone.thrust_cmd", name="Thrust Cmd"),
                    share=0.4,
                ),
            ),
            ui.object_3d("drone.world_pos", mesh=ui.sphere(radius=0.3, color="orange")),
            ui.line_3d("drone.world_pos", line_width=4.0, perspective=False, color="orange"),
            coordinate=ui.coordinate(frame="ENU"),
        ),
        "main.kdl",
    )
    return w


@el.map
def update_pid(p: el.WorldPos, v: el.WorldVel, ie: IntError) -> tuple[IntError, ThrustCmd]:
    err = TARGET_Z - p.linear()[2]
    # Conditional anti-windup: only integrate near setpoint to prevent climb saturation overshoot
    ie_step = jnp.where(jnp.abs(err) < 4.0, err * DT, 0.0)
    new_ie = jnp.clip(ie + ie_step, -3.0, 3.0)
    cmd = MASS * G + KP * err + KI * new_ie - KD * v.linear()[2]
    cmd = jnp.clip(cmd, 0.0, MAX_THRUST)
    return new_ie, cmd


@el.map
def apply_forces(v: el.WorldVel, cmd: ThrustCmd, inertia: el.Inertia, f: el.Force) -> el.Force:
    grav = jnp.array([0.0, 0.0, -G]) * inertia.mass()
    thrust = jnp.array([0.0, 0.0, cmd])
    drag = -DRAG * v.linear()
    return f + el.SpatialForce(linear=grav + thrust + drag)


def build_system() -> el.System:
    return update_pid | el.six_dof(sys=apply_forces, integrator=el.Integrator.Rk4)


if __name__ == "__main__":
    w = build_world()
    w.run(
        build_system(),
        simulation_rate=RATE_HZ,
        max_ticks=MAX_TICKS,
        db_path=os.environ.get("ELODIN_DB_PATH"),
        interactive=False,
    )
'''

    if template_name == "vertical_rocket":
        return f'''"""Vertical sounding rocket ascent with fuel burn, gravity, and quadratic drag."""
import json
import os
import typing as ty
from dataclasses import field
import elodin as el
import elodin.ui as ui
import jax
import jax.numpy as jnp

PARAMS = {cfg!r}
_ov = os.environ.get("ELODIN_WORKBENCH_PARAMS_JSON")
if _ov:
    PARAMS.update(json.loads(_ov))

DRY_MASS = float(PARAMS["dry_mass"])
PROP_MASS = float(PARAMS["prop_mass"])
THRUST_N = float(PARAMS["thrust_n"])
BURN_TIME_S = float(PARAMS["burn_time_s"])
CD = float(PARAMS["cd"])
AREA = float(PARAMS["area"])
RHO = float(PARAMS["rho"])
G = float(PARAMS["gravity"])
RATE_HZ = float(PARAMS["rate_hz"])
DT = 1.0 / RATE_HZ
MAX_TICKS = int(round(float(PARAMS["duration_s"]) * RATE_HZ))

ElapsedTime = ty.Annotated[jax.Array, el.Component("elapsed_time", el.ComponentType.F64)]
ActiveThrust = ty.Annotated[jax.Array, el.Component("active_thrust", el.ComponentType.F64)]


@el.dataclass
class RocketPropulsion(el.Archetype):
    elapsed_time: ElapsedTime = field(default_factory=lambda: jnp.float64(0.0))
    active_thrust: ActiveThrust = field(default_factory=lambda: jnp.float64(THRUST_N))


def build_world() -> el.World:
    w = el.World()
    w.spawn(
        [
            el.Body(
                world_pos=el.SpatialTransform(linear=jnp.array([0.0, 0.0, 0.0])),
                world_vel=el.SpatialMotion(linear=jnp.zeros(3)),
                inertia=el.SpatialInertia(mass=DRY_MASS + PROP_MASS),
            ),
            RocketPropulsion(),
        ],
        name="rocket",
    )
    w.schematic(
        ui.schematic(
            ui.hsplit(
                ui.tabs(
                    ui.viewport(
                        name="3D Ascent",
                        pos="rocket.world_pos.translate(40, -60, 20)",
                        look_at="rocket.world_pos",
                        show_grid=True,
                    ),
                    share=0.6,
                ),
                ui.tabs(
                    ui.graph("rocket.world_pos", name="Altitude"),
                    ui.graph("rocket.world_vel", name="Velocity"),
                    ui.graph("rocket.active_thrust", name="Thrust"),
                    share=0.4,
                ),
            ),
            ui.object_3d("rocket.world_pos", mesh=ui.sphere(radius=1.0, color="orange")),
            ui.line_3d("rocket.world_pos", line_width=4.0, perspective=False, color="orange"),
            coordinate=ui.coordinate(frame="ENU"),
        ),
        "main.kdl",
    )
    return w


@el.map
def propulsion_step(t: ElapsedTime) -> tuple[ElapsedTime, ActiveThrust, el.Inertia]:
    t_next = t + DT
    burning = t < BURN_TIME_S
    frac = jnp.clip(1.0 - t / max(BURN_TIME_S, 1e-6), 0.0, 1.0)
    curr_mass = DRY_MASS + PROP_MASS * frac
    thrust = jnp.where(burning, THRUST_N, 0.0)
    return t_next, thrust, el.SpatialInertia(mass=curr_mass)


@el.map
def rocket_forces(
    v: el.WorldVel, thrust: ActiveThrust, inertia: el.Inertia, f: el.Force
) -> el.Force:
    vel = v.linear()
    speed = jnp.linalg.norm(vel)
    drag = -0.5 * RHO * CD * AREA * speed * vel
    grav = jnp.array([0.0, 0.0, -G]) * inertia.mass()
    prop = jnp.array([0.0, 0.0, thrust])
    return f + el.SpatialForce(linear=grav + prop + drag)


@el.map
def ground_clamp(p: el.WorldPos, v: el.WorldVel) -> el.WorldVel:
    hit = (p.linear()[2] <= 0.0) & (v.linear()[2] < 0.0)
    return el.SpatialMotion(angular=v.angular(), linear=jnp.where(hit, jnp.zeros(3), v.linear()))


def build_system() -> el.System:
    return propulsion_step | ground_clamp | el.six_dof(sys=rocket_forces, integrator=el.Integrator.Rk4)


if __name__ == "__main__":
    w = build_world()
    w.run(
        build_system(),
        simulation_rate=RATE_HZ,
        max_ticks=MAX_TICKS,
        db_path=os.environ.get("ELODIN_DB_PATH"),
        interactive=False,
    )
'''

    if template_name == "cubesat_attitude_pd":
        return f'''"""3-axis CubeSat rigid-body attitude detumbling / PD controller."""
import json
import os
import typing as ty
from dataclasses import field
import elodin as el
import elodin.ui as ui
import jax
import jax.numpy as jnp

PARAMS = {cfg!r}
_ov = os.environ.get("ELODIN_WORKBENCH_PARAMS_JSON")
if _ov:
    PARAMS.update(json.loads(_ov))

MASS = float(PARAMS["mass"])
INERTIA_DIAG = jnp.array([float(PARAMS["ixx"]), float(PARAMS["iyy"]), float(PARAMS["izz"])])
OMEGA0 = jnp.array([float(PARAMS["omega0_x"]), float(PARAMS["omega0_y"]), float(PARAMS["omega0_z"])])
KP = float(PARAMS["kp"])
KD = float(PARAMS["kd"])
MAX_TORQUE = float(PARAMS["max_torque"])
RATE_HZ = float(PARAMS["rate_hz"])
MAX_TICKS = int(round(float(PARAMS["duration_s"]) * RATE_HZ))

ControlTorque = ty.Annotated[
    jax.Array,
    el.Component("control_torque", el.ComponentType(el.PrimitiveType.F64, (3,)), metadata={{"element_names": "tx,ty,tz"}}),
]


@el.dataclass
class AttitudeCtrl(el.Archetype):
    control_torque: ControlTorque = field(default_factory=lambda: jnp.zeros(3))


def build_world() -> el.World:
    w = el.World()
    w.spawn(
        [
            el.Body(
                world_pos=el.SpatialTransform(
                    angular=el.Quaternion.from_axis_angle(jnp.array([0.0, 0.0, 1.0]), 0.5),
                    linear=jnp.zeros(3),
                ),
                world_vel=el.SpatialMotion(angular=OMEGA0, linear=jnp.zeros(3)),
                inertia=el.SpatialInertia(mass=MASS, inertia=INERTIA_DIAG),
            ),
            AttitudeCtrl(),
        ],
        name="cubesat",
    )
    w.schematic(
        ui.schematic(
            ui.hsplit(
                ui.tabs(
                    ui.viewport(name="3D Attitude", pos="(0,0,0,0,2.5,-2.5,1.8)", look_at="(0,0,0,0,0,0,0)"),
                    share=0.58,
                ),
                ui.tabs(
                    ui.graph("cubesat.world_vel", name="Angular Rate"),
                    ui.graph("cubesat.control_torque", name="Control Torque"),
                    share=0.42,
                ),
            ),
            ui.object_3d("cubesat.world_pos", mesh=ui.box(0.1, 0.1, 0.3, color="cyan")),
            coordinate=ui.coordinate(frame="ENU"),
        ),
        "main.kdl",
    )
    return w


@el.map
def pd_torque(p: el.WorldPos, v: el.WorldVel, f: el.Force) -> tuple[el.Force, ControlTorque]:
    q_vec = p.angular().vector()
    # Shortest-path quaternion vector error toward identity (q3 >= 0)
    sign = jnp.where(q_vec[3] >= 0.0, 1.0, -1.0)
    q_err = sign * q_vec[:3]
    omega = v.angular()
    tau = jnp.clip(-KP * q_err - KD * omega, -MAX_TORQUE, MAX_TORQUE)
    return f + el.SpatialForce(torque=tau), tau


def build_system() -> el.System:
    return el.six_dof(sys=pd_torque, integrator=el.Integrator.Rk4)


if __name__ == "__main__":
    w = build_world()
    w.run(
        build_system(),
        simulation_rate=RATE_HZ,
        max_ticks=MAX_TICKS,
        db_path=os.environ.get("ELODIN_DB_PATH"),
        interactive=False,
    )
'''

    if template_name == "n_body_gravity":
        return f'''"""3-body gravitational choreography using Elodin GraphQuery.edge_fold."""
import json
import os
import elodin as el
import elodin.ui as ui
import jax.numpy as jnp

PARAMS = {cfg!r}
_ov = os.environ.get("ELODIN_WORKBENCH_PARAMS_JSON")
if _ov:
    PARAMS.update(json.loads(_ov))

G = 6.6743e-11
RATE_HZ = float(PARAMS["rate_hz"])
MAX_TICKS = int(round(float(PARAMS["duration_s"]) * RATE_HZ))

GravityEdge = el.Annotated[el.Edge, el.Component("gravity_edge", el.ComponentType.Edge)]


@el.dataclass
class GravityConstraint(el.Archetype):
    edge: GravityEdge

    def __init__(self, a: el.EntityId, b: el.EntityId):
        self.edge = GravityEdge(a, b)


def build_world() -> el.World:
    w = el.World()
    a = w.spawn(
        el.Body(
            world_pos=el.SpatialTransform(linear=jnp.array([0.8920281421, 0.0, 0.0])),
            world_vel=el.SpatialMotion(linear=jnp.array([0.0, 0.9957939373, 0.0])),
            inertia=el.SpatialInertia(mass=1.0 / G),
        ),
        name="body_a",
    )
    b = w.spawn(
        el.Body(
            world_pos=el.SpatialTransform(linear=jnp.array([-0.6628498947, 0.0, 0.0])),
            world_vel=el.SpatialMotion(linear=jnp.array([0.0, -1.6191613336, 0.0])),
            inertia=el.SpatialInertia(mass=1.0 / G),
        ),
        name="body_b",
    )
    c = w.spawn(
        el.Body(
            world_pos=el.SpatialTransform(linear=jnp.array([-0.2291782474, 0.0, 0.0])),
            world_vel=el.SpatialMotion(linear=jnp.array([0.0, 0.6233673964, 0.0])),
            inertia=el.SpatialInertia(mass=1.0 / G),
        ),
        name="body_c",
    )
    for src, dst, nm in [(a, b, "ab"), (b, a, "ba"), (a, c, "ac"), (c, a, "ca"), (b, c, "bc"), (c, b, "cb")]:
        w.spawn(GravityConstraint(src, dst), name=nm)

    w.schematic(
        ui.schematic(
            ui.hsplit(
                ui.tabs(
                    ui.viewport(name="3-Body 3D", pos="(0,0,0,0,0,0,4.5)", look_at="(0,0,0,0,0,0,0)"),
                    share=0.62,
                ),
                ui.tabs(
                    ui.graph("body_a.world_pos", name="Body A"),
                    ui.graph("body_b.world_pos", name="Body B"),
                    share=0.38,
                ),
            ),
            ui.object_3d("body_a.world_pos", mesh=ui.sphere(radius=0.14, color="yellow")),
            ui.object_3d("body_b.world_pos", mesh=ui.sphere(radius=0.14, color="pink")),
            ui.object_3d("body_c.world_pos", mesh=ui.sphere(radius=0.14, color="cyan")),
            ui.line_3d("body_a.world_pos", line_width=3.0, perspective=False, color="yellow"),
            ui.line_3d("body_b.world_pos", line_width=3.0, perspective=False, color="pink"),
            ui.line_3d("body_c.world_pos", line_width=3.0, perspective=False, color="cyan"),
            coordinate=ui.coordinate(frame="ECEF"),
        ),
        "main.kdl",
    )
    return w


@el.system
def gravity(graph: el.GraphQuery[GravityEdge], q: el.Query[el.WorldPos, el.Inertia]) -> el.Query[el.Force]:
    def fold_fn(acc, pos_a, in_a, pos_b, in_b):
        r = pos_a.linear() - pos_b.linear()
        dist = jnp.maximum(jnp.linalg.norm(r), 1e-6)
        f = G * in_a.mass() * in_b.mass() * r / (dist ** 3)
        return el.SpatialForce(linear=acc.force() - f)

    return graph.edge_fold(q, q, el.Force, el.SpatialForce(), fold_fn)


def build_system() -> el.System:
    return el.six_dof(sys=gravity, integrator=el.Integrator.Rk4)


if __name__ == "__main__":
    w = build_world()
    w.run(
        build_system(),
        simulation_rate=RATE_HZ,
        max_ticks=MAX_TICKS,
        db_path=os.environ.get("ELODIN_DB_PATH"),
        interactive=False,
    )
'''

    if template_name == "powered_descent_lander":
        return f'''"""Planetary variable-mass powered descent lander with closed-loop throttle & dynamic SpatialInertia."""
import json
import os
import typing as ty
from dataclasses import field
import elodin as el
import elodin.ui as ui
import jax
import jax.numpy as jnp

PARAMS = {cfg!r}
_ov = os.environ.get("ELODIN_WORKBENCH_PARAMS_JSON")
if _ov:
    PARAMS.update(json.loads(_ov))

ENTITY_NAME = str(PARAMS.get("entity_name", "lander"))
DRY_MASS = float(PARAMS["dry_mass"])
PROP_MASS = float(PARAMS["prop_mass"])
Z0 = float(PARAMS["z0"])
VZ0 = float(PARAMS["vz0"])
VX0 = float(PARAMS.get("vx0", 0.0))
G = float(PARAMS["gravity"])
ISP = float(PARAMS["isp"])
G0 = 9.80665
MAX_THRUST = float(PARAMS["max_thrust"])
DECEL_PROFILE = float(PARAMS["decel_profile"])
KV = float(PARAMS["kv"])
TARGET_TD_SPEED = float(PARAMS["target_td_speed"])
RATE_HZ = float(PARAMS["rate_hz"])
DT = 1.0 / RATE_HZ
MAX_TICKS = int(round(float(PARAMS["duration_s"]) * RATE_HZ))

PropMass = ty.Annotated[jax.Array, el.Component("propellant_mass", el.ComponentType.F64)]
TotalMass = ty.Annotated[jax.Array, el.Component("total_mass", el.ComponentType.F64)]
ThrustCmd = ty.Annotated[jax.Array, el.Component("thrust_cmd", el.ComponentType.F64)]
LandedFlag = ty.Annotated[jax.Array, el.Component("landed", el.ComponentType.F64)]
TouchdownSpeed = ty.Annotated[jax.Array, el.Component("touchdown_speed", el.ComponentType.F64)]


@el.dataclass
class LanderState(el.Archetype):
    propellant_mass: PropMass = field(default_factory=lambda: jnp.float64(PROP_MASS))
    total_mass: TotalMass = field(default_factory=lambda: jnp.float64(DRY_MASS + PROP_MASS))
    thrust_cmd: ThrustCmd = field(default_factory=lambda: jnp.float64(0.0))
    landed: LandedFlag = field(default_factory=lambda: jnp.float64(0.0))
    touchdown_speed: TouchdownSpeed = field(default_factory=lambda: jnp.float64(0.0))


def build_world() -> el.World:
    w = el.World()
    init_m = DRY_MASS + PROP_MASS
    w.spawn(
        [
            el.Body(
                world_pos=el.SpatialTransform(linear=jnp.array([0.0, 0.0, Z0])),
                world_vel=el.SpatialMotion(linear=jnp.array([VX0, 0.0, VZ0])),
                inertia=el.SpatialInertia(mass=init_m, inertia=jnp.array([500.0, 500.0, 400.0])),
            ),
            LanderState(),
        ],
        name=ENTITY_NAME,
    )
    w.schematic(
        ui.schematic(
            ui.hsplit(
                ui.tabs(
                    ui.viewport(
                        name="Powered Descent 3D",
                        pos=f"{{ENTITY_NAME}}.world_pos.translate(60, -80, 35)",
                        look_at=f"{{ENTITY_NAME}}.world_pos",
                        show_grid=True,
                    ),
                    share=0.58,
                ),
                ui.tabs(
                    ui.graph(f"{{ENTITY_NAME}}.world_pos", name="Altitude"),
                    ui.graph(f"{{ENTITY_NAME}}.world_vel", name="Velocity"),
                    ui.graph(f"{{ENTITY_NAME}}.propellant_mass", name="Propellant (kg)"),
                    ui.graph(f"{{ENTITY_NAME}}.thrust_cmd", name="Thrust (N)"),
                    share=0.42,
                ),
            ),
            ui.object_3d(f"{{ENTITY_NAME}}.world_pos", mesh=ui.box(x=3.0, y=3.0, z=2.5, color="orange")),
            ui.line_3d(f"{{ENTITY_NAME}}.world_pos", line_width=3.5, perspective=False, color="cyan"),
            coordinate=ui.coordinate(frame="ENU"),
        ),
        "main.kdl",
    )
    return w


@el.map
def guidance_and_propulsion(
    pos: el.WorldPos,
    vel: el.WorldVel,
    prop: PropMass,
    landed: LandedFlag,
) -> tuple[ThrustCmd, PropMass, TotalMass, el.Inertia]:
    z = jnp.maximum(pos.linear()[2], 0.0)
    vz = vel.linear()[2]
    mass = DRY_MASS + prop
    # Apollo-style braking profile transitioning to constant-velocity terminal descent flare below 5 m
    flare_z = 5.0
    v_ref = -jnp.where(
        z > flare_z,
        jnp.sqrt(jnp.maximum(0.0, 2.0 * DECEL_PROFILE * (z - flare_z) + TARGET_TD_SPEED ** 2)),
        TARGET_TD_SPEED,
    )
    a_ff = jnp.where(z > flare_z, DECEL_PROFILE, 0.0)
    a_cmd = G + a_ff + KV * (v_ref - vz)
    active = (landed < 0.5) & (prop > 1e-6) & (z > 0.0)
    thrust = jnp.where(active, jnp.clip(mass * a_cmd, 0.0, MAX_THRUST), 0.0)
    mdot = thrust / (ISP * G0)
    prop_next = jnp.maximum(prop - mdot * DT, 0.0)
    mass_next = DRY_MASS + prop_next
    scale = mass_next / (DRY_MASS + PROP_MASS)
    inertia_next = el.SpatialInertia(
        mass=mass_next,
        inertia=jnp.array([500.0, 500.0, 400.0]) * jnp.maximum(scale, 0.2),
    )
    return thrust, prop_next, mass_next, inertia_next


@el.map
def lander_forces(
    f: el.Force,
    inertia: el.Inertia,
    thrust: ThrustCmd,
    landed: LandedFlag,
) -> el.Force:
    net_z = jnp.where(landed < 0.5, thrust - inertia.mass() * G, 0.0)
    return f + el.SpatialForce(linear=jnp.array([0.0, 0.0, net_z]))


@el.map
def touchdown_latch(
    pos: el.WorldPos,
    vel: el.WorldVel,
    landed: LandedFlag,
    td_speed: TouchdownSpeed,
) -> tuple[el.WorldPos, el.WorldVel, LandedFlag, TouchdownSpeed]:
    z = pos.linear()[2]
    just_hit = (landed < 0.5) & (z <= 0.0)
    now_landed = jnp.where(just_hit, 1.0, landed)
    spd = jnp.linalg.norm(vel.linear())
    new_td_speed = jnp.where(just_hit, spd, td_speed)
    p_lin = pos.linear().at[2].set(jnp.where(now_landed > 0.5, 0.0, z))
    v_lin = jnp.where(now_landed > 0.5, jnp.zeros(3), vel.linear())
    return (
        el.SpatialTransform(angular=pos.angular(), linear=p_lin),
        el.SpatialMotion(angular=jnp.zeros(3), linear=v_lin),
        now_landed,
        new_td_speed,
    )


def build_system() -> el.System:
    return guidance_and_propulsion | el.six_dof(sys=lander_forces, integrator=el.Integrator.Rk4) | touchdown_latch


if __name__ == "__main__":
    w = build_world()
    w.run(
        build_system(),
        simulation_rate=RATE_HZ,
        max_ticks=MAX_TICKS,
        db_path=os.environ.get("ELODIN_DB_PATH"),
        interactive=False,
    )
'''

    if template_name == "kalman_hover_gnc":
        return f'''"""Closed-loop hover GNC with noisy altimeter, Joseph-form discrete Kalman filter, and strict estimate-only control."""
import json
import os
import typing as ty
from dataclasses import field
import elodin as el
import elodin.ui as ui
import jax
import jax.numpy as jnp

PARAMS = {cfg!r}
_ov = os.environ.get("ELODIN_WORKBENCH_PARAMS_JSON")
if _ov:
    PARAMS.update(json.loads(_ov))

ENTITY_NAME = str(PARAMS.get("entity_name", "vehicle"))
MASS = float(PARAMS["mass"])
G = float(PARAMS["gravity"])
Z0 = float(PARAMS["z0"])
TARGET_Z = float(PARAMS["target_z"])
SENSOR_SIGMA = float(PARAMS["sensor_sigma"])
Q_ACCEL = float(PARAMS["q_accel"])
KP = float(PARAMS["kp"])
KD = float(PARAMS["kd"])
KI = float(PARAMS["ki"])
MAX_THRUST = float(PARAMS["max_thrust"])
SEED = int(PARAMS["seed"])
RATE_HZ = float(PARAMS["rate_hz"])
DT = 1.0 / RATE_HZ
MAX_TICKS = int(round(float(PARAMS["duration_s"]) * RATE_HZ))

TruthZ = ty.Annotated[jax.Array, el.Component("truth_z", el.ComponentType.F64)]
MeasZ = ty.Annotated[jax.Array, el.Component("meas_z", el.ComponentType.F64)]
EstZ = ty.Annotated[jax.Array, el.Component("est_z", el.ComponentType.F64)]
EstVz = ty.Annotated[jax.Array, el.Component("est_vz", el.ComponentType.F64)]
KfState = ty.Annotated[
    jax.Array,
    el.Component("kf_state", el.ComponentType(el.PrimitiveType.F64, (2,)), metadata={{"element_names": "z_hat,vz_hat"}}),
]
KfCov = ty.Annotated[jax.Array, el.Component("kf_cov", el.ComponentType(el.PrimitiveType.F64, (2, 2)))]
IntErr = ty.Annotated[jax.Array, el.Component("int_err", el.ComponentType.F64)]
ThrustCmd = ty.Annotated[jax.Array, el.Component("thrust_cmd", el.ComponentType.F64)]
RngStep = ty.Annotated[jax.Array, el.Component("rng_step", el.ComponentType.U64)]


@el.dataclass
class HoverGncState(el.Archetype):
    truth_z: TruthZ = field(default_factory=lambda: jnp.float64(Z0))
    meas_z: MeasZ = field(default_factory=lambda: jnp.float64(Z0))
    est_z: EstZ = field(default_factory=lambda: jnp.float64(Z0))
    est_vz: EstVz = field(default_factory=lambda: jnp.float64(0.0))
    kf_state: KfState = field(default_factory=lambda: jnp.array([Z0, 0.0], dtype=jnp.float64))
    kf_cov: KfCov = field(default_factory=lambda: jnp.diag(jnp.array([1.0, 0.5], dtype=jnp.float64)))
    int_err: IntErr = field(default_factory=lambda: jnp.float64(0.0))
    thrust_cmd: ThrustCmd = field(default_factory=lambda: jnp.float64(MASS * G))
    rng_step: RngStep = field(default_factory=lambda: jnp.uint64(0))


def build_world() -> el.World:
    w = el.World()
    w.spawn(
        [
            el.Body(
                world_pos=el.SpatialTransform(linear=jnp.array([0.0, 0.0, Z0])),
                world_vel=el.SpatialMotion(linear=jnp.zeros(3)),
                inertia=el.SpatialInertia(mass=MASS, inertia=jnp.array([0.05, 0.05, 0.08])),
            ),
            HoverGncState(),
        ],
        name=ENTITY_NAME,
    )
    w.schematic(
        ui.schematic(
            ui.hsplit(
                ui.tabs(
                    ui.viewport(
                        name="Kalman Hover GNC 3D",
                        pos=f"{{ENTITY_NAME}}.world_pos.translate(10, -12, 6)",
                        look_at=f"{{ENTITY_NAME}}.world_pos",
                        show_grid=True,
                    ),
                    share=0.55,
                ),
                ui.tabs(
                    ui.graph(f"{{ENTITY_NAME}}.truth_z", name="True Altitude"),
                    ui.graph(f"{{ENTITY_NAME}}.meas_z", name="Noisy Altimeter"),
                    ui.graph(f"{{ENTITY_NAME}}.est_z", name="Kalman Estimate"),
                    ui.graph(f"{{ENTITY_NAME}}.thrust_cmd", name="Thrust Cmd (N)"),
                    share=0.45,
                ),
            ),
            ui.object_3d(f"{{ENTITY_NAME}}.world_pos", mesh=ui.box(x=0.8, y=0.8, z=0.25, color="mint")),
            ui.line_3d(f"{{ENTITY_NAME}}.world_pos", line_width=3.0, perspective=False, color="mint"),
            coordinate=ui.coordinate(frame="ENU"),
        ),
        "main.kdl",
    )
    return w


@el.map
def sensor_and_kalman(
    pos: el.WorldPos,
    kf_state: KfState,
    kf_cov: KfCov,
    thrust_cmd: ThrustCmd,
    rng_step: RngStep,
) -> tuple[TruthZ, MeasZ, EstZ, EstVz, KfState, KfCov, RngStep]:
    true_z = pos.linear()[2]
    next_step = rng_step + jnp.uint64(1)
    key = jax.random.fold_in(jax.random.key(SEED), next_step.astype(jnp.uint32))
    noise = SENSOR_SIGMA * jax.random.normal(key, (), dtype=jnp.float64)
    meas_z = true_z + noise

    F = jnp.array([[1.0, DT], [0.0, 1.0]], dtype=jnp.float64)
    B = jnp.array([0.5 * DT * DT, DT], dtype=jnp.float64)
    u_accel = (thrust_cmd - MASS * G) / MASS
    x_pred = F @ kf_state + B * u_accel
    Q = jnp.array([[0.25 * DT**4, 0.5 * DT**3], [0.5 * DT**3, DT**2]], dtype=jnp.float64) * (Q_ACCEL ** 2)
    P_pred = F @ kf_cov @ F.T + Q

    R = SENSOR_SIGMA ** 2
    S = P_pred[0, 0] + R
    K = P_pred[:, 0] / jnp.maximum(S, 1e-12)
    innov = meas_z - x_pred[0]
    x_upd = x_pred + K * innov
    H = jnp.array([1.0, 0.0], dtype=jnp.float64)
    I_KH = jnp.eye(2, dtype=jnp.float64) - jnp.outer(K, H)
    P_upd = I_KH @ P_pred @ I_KH.T + jnp.outer(K, K) * R
    return true_z, meas_z, x_upd[0], x_upd[1], x_upd, P_upd, next_step


@el.map
def estimate_only_controller(
    kf_state: KfState,
    int_err: IntErr,
) -> tuple[ThrustCmd, IntErr]:
    z_hat = kf_state[0]
    vz_hat = kf_state[1]
    err = TARGET_Z - z_hat
    int_next = jnp.clip(int_err + err * DT, -6.0, 6.0)
    thrust = MASS * G + MASS * (KP * err - KD * vz_hat + KI * int_next)
    return jnp.clip(thrust, 0.0, MAX_THRUST), int_next


@el.map
def apply_hover_forces(
    f: el.Force,
    inertia: el.Inertia,
    thrust_cmd: ThrustCmd,
) -> el.Force:
    net_z = thrust_cmd - inertia.mass() * G
    return f + el.SpatialForce(linear=jnp.array([0.0, 0.0, net_z]))


def build_system() -> el.System:
    return sensor_and_kalman | estimate_only_controller | el.six_dof(sys=apply_hover_forces, integrator=el.Integrator.Rk4)


if __name__ == "__main__":
    w = build_world()
    w.run(
        build_system(),
        simulation_rate=RATE_HZ,
        max_ticks=MAX_TICKS,
        db_path=os.environ.get("ELODIN_DB_PATH"),
        interactive=False,
    )
'''

    raise ValueError(f"Unhandled template '{template_name}'")
