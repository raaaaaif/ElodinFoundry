"""Comprehensive tests for Auto-Ontology ECS/Causal-DAG compiler and V5 AST validator rules."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from elodin_workbench.config import WorkbenchConfig
from elodin_workbench.elodin_bridge.runner import ElodinRunner
from elodin_workbench.elodin_bridge.templates import TEMPLATE_CATALOG, render_simulation_template
from elodin_workbench.elodin_bridge.validator import diagnose_elodin_error, validate_simulation_file
from elodin_workbench.ontology import compact_ontology_summary, compile_simulation_ontology


KALMAN_GNC_ISOLATED_SIM = """
import os
import typing as ty
from dataclasses import field
import elodin as el
import jax
import jax.numpy as jnp

MASS = 1.5
G = 9.81
TARGET_Z = 10.0
KP = 12.0
KD = 6.0
DT = 0.02
NOISE_STD = 0.4

StepIdx = ty.Annotated[jax.Array, el.Component("step_idx", el.ComponentType.F64)]
NoisyPos = ty.Annotated[jax.Array, el.Component("noisy_pos", el.ComponentType(el.PrimitiveType.F64, (3,)))]
EstPos = ty.Annotated[jax.Array, el.Component("est_pos", el.ComponentType(el.PrimitiveType.F64, (3,)))]
EstVel = ty.Annotated[jax.Array, el.Component("est_vel", el.ComponentType(el.PrimitiveType.F64, (3,)))]
ThrustCmd = ty.Annotated[jax.Array, el.Component("thrust_cmd", el.ComponentType.F64)]

@el.dataclass
class GncState(el.Archetype):
    step_idx: StepIdx = field(default_factory=lambda: jnp.float64(0.0))
    noisy_pos: NoisyPos = field(default_factory=lambda: jnp.zeros(3))
    est_pos: EstPos = field(default_factory=lambda: jnp.zeros(3))
    est_vel: EstVel = field(default_factory=lambda: jnp.zeros(3))
    thrust_cmd: ThrustCmd = field(default_factory=lambda: jnp.float64(MASS * G))

w = el.World()
w.spawn(
    [
        el.Body(
            world_pos=el.SpatialTransform(linear=jnp.array([0.0, 0.0, 0.0])),
            world_vel=el.SpatialMotion(linear=jnp.zeros(3)),
            inertia=el.SpatialInertia(mass=MASS),
        ),
        GncState(),
    ],
    name="drone",
)

@el.map
def sensor_sim(p: el.WorldPos, k: StepIdx) -> tuple[StepIdx, NoisyPos]:
    k_next = k + 1.0
    key = jax.random.fold_in(jax.random.key(42), k_next.astype(jnp.uint32))
    noise = NOISE_STD * jax.random.normal(key, (3,), dtype=jnp.float64)
    return k_next, p.linear() + noise

@el.map
def kalman_update(z_meas: NoisyPos, ep: EstPos, ev: EstVel) -> tuple[EstPos, EstVel]:
    pred = ep + ev * DT
    resid = z_meas - pred
    return pred + 0.15 * resid, ev + (0.01 / DT) * resid

@el.map
def gnc_controller(ep: EstPos, ev: EstVel) -> ThrustCmd:
    err = TARGET_Z - ep[2]
    return jnp.clip(MASS * G + KP * err - KD * ev[2], 0.0, 35.0)

@el.map
def apply_thrust(cmd: ThrustCmd, f: el.Force) -> el.Force:
    return f + el.SpatialForce(linear=jnp.array([0.0, 0.0, cmd]))

@el.map
def gravity(f: el.Force, inertia: el.Inertia) -> el.Force:
    return f + el.SpatialForce(linear=jnp.array([0.0, 0.0, -G * inertia.mass()]))

@el.map
def aero_drag(v: el.WorldVel, f: el.Force) -> el.Force:
    return f + el.SpatialForce(linear=-0.1 * v.linear())

sys = sensor_sim | kalman_update | gnc_controller | el.six_dof(
    sys=gravity | aero_drag | apply_thrust,
    integrator=el.Integrator.Rk4,
)
w.run(sys, simulation_rate=50.0, max_ticks=25, interactive=False, db_path=os.environ.get("ELODIN_DB_PATH"))
"""


KALMAN_GNC_TRUTH_LEAK_SIM = KALMAN_GNC_ISOLATED_SIM.replace(
    "def gnc_controller(ep: EstPos, ev: EstVel) -> ThrustCmd:\n"
    "    err = TARGET_Z - ep[2]\n"
    "    return jnp.clip(MASS * G + KP * err - KD * ev[2], 0.0, 35.0)",
    "def gnc_controller(p: el.WorldPos, ep: EstPos, ev: EstVel) -> ThrustCmd:\n"
    "    err = TARGET_Z - p.linear()[2]\n"
    "    return jnp.clip(MASS * G + KP * err - KD * ev[2], 0.0, 35.0)",
)


def test_ontology_kalman_gnc_sensor_isolation_pass_and_real_elodin(tmp_path: Path) -> None:
    sim_path = tmp_path / "kalman_isolated.py"
    sim_path.write_text(KALMAN_GNC_ISOLATED_SIM, encoding="utf-8")

    ont = compile_simulation_ontology(sim_path)
    assert ont["file"] == str(sim_path)
    assert len(ont["entities"]) == 1
    assert ont["entities"][0]["name"] == "drone"
    assert ont["entities"][0]["has_body"] is True
    assert ont["entities"][0]["mass"] == pytest.approx(1.5)
    assert ont["entities"][0]["archetypes"] == ["el.Body", "GncState"]

    comp_aliases = {c["alias"] for c in ont["components_declared"]}
    assert {"StepIdx", "NoisyPos", "EstPos", "EstVel", "ThrustCmd"} <= comp_aliases
    assert len(ont["archetypes_declared"]) == 1
    assert ont["archetypes_declared"][0]["name"] == "GncState"
    assert ont["archetypes_declared"][0]["has_el_dataclass"] is True

    assert ont["pipeline_order"] == [
        "sensor_sim",
        "kalman_update",
        "gnc_controller",
        "gravity",
        "aero_drag",
        "apply_thrust",
    ]
    assert ont["physical_scale"] == "lab"
    assert "closed_loop_gnc" in ont["inferred_regimes"]
    assert "stochastic_sensor" in ont["inferred_regimes"]

    # Strict sensor/controller isolation proof PASSES (passive aero_drag/gravity excluded)
    si = ont["structural_audits"]["sensor_isolation"]
    assert si["detected"] is True
    assert set(si["estimator_systems"]) == {"sensor_sim", "kalman_update"}
    assert set(si["control_systems"]) == {"gnc_controller", "apply_thrust"}
    assert si["truth_leak_systems"] == []
    assert si["strict_estimate_only"] is True
    assert ont["structural_audits"]["unspawned_custom_components"] == []
    assert ont["structural_audits"]["edge_fold_ordering_hazard"] is False
    assert ont["structural_audits"]["dynamic_inertia_writer"] is False

    # Compact projection fits comfortably within budget
    compact = compact_ontology_summary(ont)
    assert len(json.dumps(compact, separators=(",", ":"))) <= 1200
    assert compact["structural_audits"]["sensor_isolation"]["strict_estimate_only"] is True

    # Real Elodin validation + 2-tick dry trace confirms valid sim + ontology projection in report
    cfg = WorkbenchConfig(workspace_root=tmp_path, state_db_path=tmp_path / "state.sqlite")
    runner = ElodinRunner(cfg)
    rep = validate_simulation_file(sim_path, runner=runner, run_dry_components=True, run_dry_trace=True)
    assert rep.valid is True, rep.to_dict()
    assert rep.dry_trace_passed is True
    rep_dict = rep.to_dict()
    assert "ontology" in rep_dict
    assert rep_dict["ontology"]["structural_audits"]["sensor_isolation"]["strict_estimate_only"] is True


def test_ontology_kalman_gnc_truth_leak_fail(tmp_path: Path) -> None:
    sim_path = tmp_path / "kalman_leak.py"
    sim_path.write_text(KALMAN_GNC_TRUTH_LEAK_SIM, encoding="utf-8")

    ont = compile_simulation_ontology(sim_path)
    si = ont["structural_audits"]["sensor_isolation"]
    assert si["detected"] is True
    assert "gnc_controller" in si["control_systems"]
    assert "gnc_controller" in si["truth_leak_systems"]
    assert si["strict_estimate_only"] is False
    assert "TRUTH LEAK" in si["detail"]


def test_ontology_variable_mass_powered_descent(tmp_path: Path) -> None:
    sim_path = tmp_path / "lunar_lander.py"
    sim_path.write_text(
        """
import os
import typing as ty
from dataclasses import field
import elodin as el
import jax
import jax.numpy as jnp

DRY_MASS = 2000.0
PROP_MASS = 400.0
G_MOON = 1.62
ISP = 305.0
Z0 = 500.0
DT = 0.05

PropMass = ty.Annotated[jax.Array, el.Component("prop_mass", el.ComponentType.F64)]
ThrustCmd = ty.Annotated[jax.Array, el.Component("thrust_cmd", el.ComponentType.F64)]

@el.dataclass
class LanderState(el.Archetype):
    prop_mass: PropMass = field(default_factory=lambda: jnp.float64(PROP_MASS))
    thrust_cmd: ThrustCmd = field(default_factory=lambda: jnp.float64(0.0))

w = el.World()
w.spawn(
    [
        el.Body(
            world_pos=el.SpatialTransform(linear=jnp.array([0.0, 0.0, Z0])),
            world_vel=el.SpatialMotion(linear=jnp.array([0.0, 0.0, -20.0])),
            inertia=el.SpatialInertia(mass=DRY_MASS + PROP_MASS),
        ),
        LanderState(),
    ],
    name="lander",
)

@el.map
def guidance(p: el.WorldPos, v: el.WorldVel, prop: PropMass) -> tuple[ThrustCmd, PropMass, el.Inertia]:
    z = p.linear()[2]
    vz = v.linear()[2]
    thr = jnp.where((z > 0.0) & (prop > 0.0), jnp.clip(8000.0 - 400.0 * vz, 0.0, 12000.0), 0.0)
    mdot = thr / (ISP * 9.80665)
    new_prop = jnp.maximum(prop - mdot * DT, 0.0)
    return thr, new_prop, el.SpatialInertia(mass=DRY_MASS + new_prop)

@el.map
def forces(thr: ThrustCmd, inertia: el.Inertia, f: el.Force) -> el.Force:
    return f + el.SpatialForce(linear=jnp.array([0.0, 0.0, thr - G_MOON * inertia.mass()]))

sys = guidance | el.six_dof(sys=forces, integrator=el.Integrator.Rk4)
w.run(sys, simulation_rate=20.0, max_ticks=100, interactive=False, db_path=os.environ.get("ELODIN_DB_PATH"))
""",
        encoding="utf-8",
    )

    ont = compile_simulation_ontology(sim_path)
    assert ont["entities"][0]["name"] == "lander"
    assert ont["entities"][0]["initial_position"] == [0.0, 0.0, 500.0]
    assert ont["entities"][0]["initial_velocity"] == [0.0, 0.0, -20.0]
    assert ont["entities"][0]["mass"] == pytest.approx(2400.0)
    assert ont["physical_scale"] == "atmospheric"
    assert ont["structural_audits"]["dynamic_inertia_writer"] is True
    assert "variable_mass_propulsion" in ont["inferred_regimes"]
    assert "closed_loop_gnc" in ont["inferred_regimes"]
    rec_types = [c["check_type"] for c in ont["recommended_checks"]]
    assert "powered_descent" in rec_types
    assert ont["tunable_parameters"]["DRY_MASS"] == 2000.0
    assert ont["tunable_parameters"]["PROP_MASS"] == 400.0


def test_ontology_edge_fold_force_ordering_hazard_and_safe_order(tmp_path: Path) -> None:
    base_code = """
import os
import elodin as el
import jax.numpy as jnp

G = 1.0
GravityEdge = el.Annotated[el.Edge, el.Component("gravity_edge", el.ComponentType.Edge)]

@el.dataclass
class GravityConstraint(el.Archetype):
    edge: GravityEdge

w = el.World()
a = w.spawn(el.Body(world_pos=el.SpatialTransform(linear=jnp.array([1.0, 0.0, 0.0])), inertia=el.SpatialInertia(mass=1.0)), name="a")
b = w.spawn(el.Body(world_pos=el.SpatialTransform(linear=jnp.array([-1.0, 0.0, 0.0])), inertia=el.SpatialInertia(mass=1.0)), name="b")
w.spawn(GravityConstraint(el.Edge(a, b)), name="ab")

@el.map
def per_body_drag(v: el.WorldVel, f: el.Force) -> el.Force:
    return f + el.SpatialForce(linear=-0.01 * v.linear())

@el.system
def graph_gravity(graph: el.GraphQuery[GravityEdge], q: el.Query[el.WorldPos, el.Inertia]) -> el.Query[el.Force]:
    def fold_fn(acc, pos_a, in_a, pos_b, in_b):
        r = pos_a.linear() - pos_b.linear()
        d = jnp.maximum(jnp.linalg.norm(r), 1e-6)
        return el.SpatialForce(linear=acc.force() - G * in_a.mass() * in_b.mass() * r / (d ** 3))
    return graph.edge_fold(q, q, el.Force, el.SpatialForce(), fold_fn)

sys = el.six_dof(sys=__ORDER__, integrator=el.Integrator.Rk4)
w.run(sys, simulation_rate=60.0, max_ticks=60, interactive=False, db_path=os.environ.get("ELODIN_DB_PATH"))
"""
    bad_path = tmp_path / "edge_fold_bad.py"
    bad_path.write_text(base_code.replace("__ORDER__", "per_body_drag | graph_gravity"), encoding="utf-8")
    ont_bad = compile_simulation_ontology(bad_path)
    assert ont_bad["structural_audits"]["edge_fold_ordering_hazard"] is True
    assert "graph_gravity" in ont_bad["structural_audits"]["edge_fold_ordering_detail"]
    assert "n_body_gravity" in ont_bad["inferred_regimes"]

    rep_bad = validate_simulation_file(bad_path, runner=None, run_dry_components=False)
    assert rep_bad.valid is True  # non-fatal warning
    warn_codes = {w.code for w in rep_bad.warnings}
    assert "edge_fold_overwrite_order" in warn_codes

    good_path = tmp_path / "edge_fold_good.py"
    good_path.write_text(base_code.replace("__ORDER__", "graph_gravity | per_body_drag"), encoding="utf-8")
    ont_good = compile_simulation_ontology(good_path)
    assert ont_good["structural_audits"]["edge_fold_ordering_hazard"] is False
    rep_good = validate_simulation_file(good_path, runner=None, run_dry_components=False)
    assert "edge_fold_overwrite_order" not in {w.code for w in rep_good.warnings}


def test_ontology_unspawned_custom_component_and_scales(tmp_path: Path) -> None:
    unspawned_sim = tmp_path / "unspawned.py"
    unspawned_sim.write_text(
        """
import os
import typing as ty
import elodin as el
import jax
import jax.numpy as jnp

GhostWind = ty.Annotated[jax.Array, el.Component("ghost_wind", el.ComponentType(el.PrimitiveType.F64, (3,)))]

w = el.World()
w.spawn(el.Body(world_pos=el.SpatialTransform(linear=jnp.array([0.002, 0.0, 0.0])), inertia=el.SpatialInertia(mass=0.01)), name="mems")

@el.map
def apply_wind(wind: GhostWind, f: el.Force) -> el.Force:
    return f + el.SpatialForce(linear=wind)

sys = el.six_dof(sys=apply_wind, integrator=el.Integrator.Rk4)
w.run(sys, simulation_rate=100.0, max_ticks=10, interactive=False, db_path=os.environ.get("ELODIN_DB_PATH"))
""",
        encoding="utf-8",
    )
    ont = compile_simulation_ontology(unspawned_sim)
    assert ont["physical_scale"] == "micro"
    assert ont["structural_audits"]["unspawned_custom_components"] == ["GhostWind"]

    # If live DB schema confirms ghost_wind is present, it is cleared
    ont_db = compile_simulation_ontology(unspawned_sim, db_components=["mems.world_pos", "mems.ghost_wind"])
    assert ont_db["structural_audits"]["unspawned_custom_components"] == []

    rep = validate_simulation_file(unspawned_sim, runner=None, run_dry_components=False)
    assert "unspawned_custom_component" in {w.code for w in rep.warnings}

    # Celestial scale check
    celestial_sim = tmp_path / "celestial.py"
    celestial_sim.write_text(
        """
import elodin as el
import jax.numpy as jnp
MU_SUN = 1.3271244e20
w = el.World()
w.spawn(el.Body(world_pos=el.SpatialTransform(linear=jnp.array([1.496e11, 0.0, 0.0])), inertia=el.SpatialInertia(mass=5.97e24)), name="earth")
""",
        encoding="utf-8",
    )
    assert compile_simulation_ontology(celestial_sim)["physical_scale"] == "celestial"


def test_ontology_all_seven_templates_and_compact_budget(tmp_path: Path) -> None:
    expected_regimes = {
        "projectile_drag": "ballistic",
        "harmonic_oscillator": "harmonic",
        "leo_orbit": "orbital",
        "altitude_pid_drone": "closed_loop_gnc",
        "n_body_gravity": "n_body_gravity",
        "vertical_rocket": "variable_mass_propulsion",
        "cubesat_attitude_pd": "rigid_body_spin",
        "powered_descent_lander": "variable_mass_propulsion",
        "kalman_hover_gnc": "closed_loop_gnc",
    }
    for tpl_name in sorted(TEMPLATE_CATALOG.keys()):
        sim_file = tmp_path / f"{tpl_name}.py"
        sim_file.write_text(render_simulation_template(tpl_name), encoding="utf-8")
        ont = compile_simulation_ontology(sim_file)
        assert expected_regimes[tpl_name] in ont["inferred_regimes"], f"{tpl_name}: {ont['inferred_regimes']}"
        assert ont["structural_audits"]["edge_fold_ordering_hazard"] is False
        assert ont["structural_audits"]["unspawned_custom_components"] == []
        compact = compact_ontology_summary(ont)
        raw_json = json.dumps(compact, separators=(",", ":"))
        assert len(raw_json) <= 1200, f"{tpl_name} compact ontology exceeded 1200 chars: {len(raw_json)}"


def test_v5_four_ast_validator_rules_and_error_translator(tmp_path: Path) -> None:
    bad_sim = tmp_path / "all_four_v5_errors.py"
    bad_sim.write_text(
        """
import os
import typing as ty
import elodin as el
import jax
import jax.numpy as jnp

Fuel = ty.Annotated[jax.Array, el.Component("fuel", el.ComponentType.F64)]

class BadArch(el.Archetype):
    fuel: Fuel = jnp.float64(10.0)

w = el.World()
w.spawn(el.Body(), BadArch(), name="varargs_entity")
w.spawn([el.Body(), Fuel(jnp.float64(10.0))], name="annotated_call_entity")

@el.map
def missing_ret_and_param(p, f: el.Force):
    return f

sys = el.six_dof(sys=missing_ret_and_param, integrator=el.Integrator.Rk4)
w.run(sys, simulation_rate=60.0, max_ticks=10, interactive=False, db_path=os.environ.get("ELODIN_DB_PATH"))
""",
        encoding="utf-8",
    )
    rep = validate_simulation_file(bad_sim, runner=None, run_dry_components=False)
    assert rep.valid is False
    by_code = {e.code: e for e in rep.errors}
    assert "world_spawn_varargs" in by_code
    assert "Wrap multiple archetypes in a list" in (by_code["world_spawn_varargs"].hint or "")
    assert "archetype_missing_dataclass" in by_code
    assert "@el.dataclass" in (by_code["archetype_missing_dataclass"].hint or "")
    assert "missing_elodin_system_annotation" in by_code
    assert "Annotate all parameters and return types" in (by_code["missing_elodin_system_annotation"].hint or "")
    assert "annotated_component_called_as_archetype" in by_code
    assert "Do not call Annotated component aliases inside w.spawn()" in (
        by_code["annotated_component_called_as_archetype"].hint or ""
    )

    # Error translator checks for all new V5 runtime error classes (and no regression on ui.graph)
    d1 = diagnose_elodin_error("AttributeError: type object '_empty' has no attribute '__metadata__'")
    assert d1["error_class"] == "missing_elodin_system_annotation"

    d2 = diagnose_elodin_error("TypeError: WorldBuilder.spawn() got multiple values for argument 'name'")
    assert d2["error_class"] == "world_spawn_varargs"

    d3 = diagnose_elodin_error("TypeError: World.spawn() takes from 2 to 4 positional arguments but 5 were given")
    assert d3["error_class"] == "world_spawn_varargs"

    d4 = diagnose_elodin_error("TypeError: Cannot instantiate typing.Annotated")
    assert d4["error_class"] == "annotated_component_called_as_archetype"

    d5 = diagnose_elodin_error("TypeError: jaxlib._jax.Array() takes no arguments")
    assert d5["error_class"] == "annotated_component_called_as_archetype"

    d6 = diagnose_elodin_error("TypeError: graph() got multiple values for argument 'name'")
    assert d6["error_class"] == "ui_graph_multiple_name"
