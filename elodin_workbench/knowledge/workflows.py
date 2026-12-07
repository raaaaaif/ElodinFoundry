"""Verified Reusable AWM (Agent Workflow Memory) Procedural Workflow Library."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

DEFAULT_WORKFLOW_STORE = Path(__file__).resolve().parent / "promoted_workflows.json"

_WF_TOKEN_RE = re.compile(r"[a-z0-9]+")
_WF_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "for",
        "from",
        "in",
        "into",
        "is",
        "my",
        "of",
        "on",
        "or",
        "run",
        "the",
        "this",
        "to",
        "with",
    }
)


def _wf_tokens(text: str) -> set[str]:
    return {t for t in _WF_TOKEN_RE.findall(text.lower()) if len(t) > 1 and t not in _WF_STOPWORDS}


class WorkflowStep(BaseModel):
    """A single parameterized tool invocation in a reusable AWM workflow."""

    tool: str
    args_template: dict[str, Any] = Field(default_factory=dict)
    description: str


class WorkflowSpec(BaseModel):
    """Versioned, provenance-tracked, regression-gated procedural workflow specification."""

    id: str
    name: str
    version: str = "1.0.0"
    description: str
    tags: list[str] = Field(default_factory=list)
    provenance: str
    regression_verified: bool = False
    parameters: dict[str, dict[str, Any]] = Field(default_factory=dict)
    steps: list[WorkflowStep] = Field(default_factory=list)
    default_checks: list[dict[str, Any]] = Field(default_factory=list)


def _builtin_workflows() -> list[WorkflowSpec]:
    """Return the 9 battle-tested, regression-verified Elodin v0.21.1 AWM workflows."""
    return [
        WorkflowSpec(
            id="inspect_and_verify_sim",
            name="Inspect and Verify Existing Simulation",
            version="1.0.0",
            description=(
                "Inspect an existing Elodin simulation workspace, statically validate it, run it headlessly, "
                "inspect the recorded DB schema, run finiteness & kinematics analysis, and verify an engineering contract."
            ),
            tags=[
                "inspect",
                "verify",
                "existing",
                "validate",
                "audit",
                "baseline",
                "finiteness",
                "kinematics",
                "sim",
            ],
            provenance="elodin-v0.21.1:verified-baseline-workflow",
            regression_verified=True,
            parameters={
                "sim_file": {"type": "string", "default": "main.py", "description": "Relative simulation script path"},
                "entity": {"type": "string", "default": "", "description": "Primary entity name to analyze"},
                "max_ticks": {"type": "integer", "default": 600, "description": "Bounded tick count for headless run"},
            },
            steps=[
                WorkflowStep(
                    tool="workspace_inspect",
                    args_template={"include_file_preview": True, "sim_file": "{sim_file}"},
                    description="Discover existing simulation files, recent runs, and code preview.",
                ),
                WorkflowStep(
                    tool="sim_validate",
                    args_template={"sim_file": "{sim_file}", "run_dry_components": True},
                    description="Run AST pitfall checks and `python sim.py components` dry schema check.",
                ),
                WorkflowStep(
                    tool="sim_run",
                    args_template={"sim_file": "{sim_file}", "run_name": "baseline", "max_ticks": "{max_ticks}"},
                    description="Execute simulation headlessly into an isolated DB on an ephemeral port pair.",
                ),
                WorkflowStep(
                    tool="db_inspect",
                    args_template={"run_id": "{run_id}"},
                    description="Inspect recorded DB components, row counts, and schematics without context bloat.",
                ),
                WorkflowStep(
                    tool="physics_analyze",
                    args_template={"run_id": "{run_id}", "analysis_type": "finiteness", "entity": "{entity}"},
                    description="Verify all recorded component telemetry is free of NaN/Inf values.",
                ),
                WorkflowStep(
                    tool="physics_analyze",
                    args_template={"run_id": "{run_id}", "analysis_type": "kinematics", "entity": "{entity}"},
                    description="Compute position, speed, altitude, and displacement kinematics summaries.",
                ),
                WorkflowStep(
                    tool="verify_contract",
                    args_template={"run_id": "{run_id}", "checks": "{default_checks}"},
                    description="Run deterministic contract verification against the recorded DB.",
                ),
            ],
            default_checks=[
                {"name": "all_telemetry_finite", "check_type": "finiteness", "params": {}},
                {"name": "min_ticks_recorded", "check_type": "min_ticks", "params": {"min_ticks": 100}},
                {"name": "quaternion_unit_norm", "check_type": "quat_norm_tol", "params": {"entity": "{entity}", "tol": 1e-5}},
            ],
        ),
        WorkflowSpec(
            id="orbital_mission_study",
            name="Orbital Mission & Conservation Study",
            version="1.0.0",
            description=(
                "Create or run a LEO / central-body orbital simulation (with optional J2 oblateness), analyze Keplerian "
                "orbital elements and mechanical energy/angular-momentum conservation, cross-check against SciPy DOP853, "
                "verify Kepler period & energy drift, and generate a 3D trajectory visual & native schematic."
            ),
            tags=[
                "orbit",
                "orbital",
                "leo",
                "satellite",
                "kepler",
                "j2",
                "central-body",
                "spacecraft",
                "astrophysics",
                "mission",
            ],
            provenance="elodin-v0.21.1:examples/cube-sat+templates/leo_orbit",
            regression_verified=True,
            parameters={
                "altitude_km": {"type": "number", "default": 500.0, "description": "Initial circular orbit altitude (km)"},
                "inclination_deg": {"type": "number", "default": 51.6, "description": "Orbital inclination (deg)"},
                "eccentricity": {"type": "number", "default": 0.0, "description": "Initial orbital eccentricity"},
                "enable_j2": {"type": "boolean", "default": False, "description": "Enable Earth J2 oblateness perturbation"},
                "duration_s": {"type": "number", "default": 5700.0, "description": "Propagation duration in seconds"},
                "rate_hz": {"type": "number", "default": 1.0, "description": "Simulation step rate in Hz"},
            },
            steps=[
                WorkflowStep(
                    tool="sim_create_or_edit",
                    args_template={
                        "mode": "from_template",
                        "file_path": "main.py",
                        "template_name": "leo_orbit",
                        "template_overrides": {
                            "altitude_km": "{altitude_km}",
                            "inclination_deg": "{inclination_deg}",
                            "eccentricity": "{eccentricity}",
                            "enable_j2": "{enable_j2}",
                            "duration_s": "{duration_s}",
                            "rate_hz": "{rate_hz}",
                        },
                    },
                    description="Scaffold parameterized Elodin LEO orbit simulation with RK4 6DoF dynamics.",
                ),
                WorkflowStep(
                    tool="sim_validate",
                    args_template={"sim_file": "main.py", "run_dry_components": True},
                    description="Validate syntax, Elodin SDK invariants, and dry ECS component schema.",
                ),
                WorkflowStep(
                    tool="sim_run",
                    args_template={"sim_file": "main.py", "run_name": "orbit_baseline"},
                    description="Run orbital propagation headlessly and record telemetry DB.",
                ),
                WorkflowStep(
                    tool="physics_analyze",
                    args_template={"run_id": "{run_id}", "analysis_type": "orbital", "entity": "satellite"},
                    description="Compute Keplerian elements (semi-major axis, eccentricity, period, apogee/perigee).",
                ),
                WorkflowStep(
                    tool="physics_analyze",
                    args_template={
                        "run_id": "{run_id}",
                        "analysis_type": "conservation",
                        "entity": "satellite",
                        "params": {"central_mu": 3.986004418e14},
                    },
                    description="Check specific mechanical energy and angular momentum conservation.",
                ),
                WorkflowStep(
                    tool="physics_analyze",
                    args_template={
                        "run_id": "{run_id}",
                        "analysis_type": "scipy_crosscheck",
                        "entity": "satellite",
                        "params": {"case_type": "two_body_orbit"},
                    },
                    description="Cross-check Elodin orbit against independent SciPy DOP853 reference solver.",
                ),
                WorkflowStep(
                    tool="verify_contract",
                    args_template={"run_id": "{run_id}", "checks": "{default_checks}"},
                    description="Verify finiteness, energy drift bound, quaternion norm, and orbital eccentricity.",
                ),
                WorkflowStep(
                    tool="schematic_generate",
                    args_template={"run_id": "{run_id}", "frame": "ECEF"},
                    description="Generate native elodin.ui schematic tailored to recorded orbital DB components.",
                ),
                WorkflowStep(
                    tool="render_visual",
                    args_template={
                        "run_id": "{run_id}",
                        "kind": "trajectory_3d",
                        "entities": ["satellite"],
                        "title": "Orbital 3D Trajectory",
                    },
                    description="Render 3D orbital trajectory visualization.",
                ),
            ],
            default_checks=[
                {"name": "orbital_finiteness", "check_type": "finiteness", "params": {}},
                {
                    "name": "specific_energy_conservation",
                    "check_type": "energy_drift_max",
                    "params": {"entity": "satellite", "central_mu": 3.986004418e14, "max_rel_drift_pct": 1e-4},
                },
                {
                    "name": "quaternion_unit_norm",
                    "check_type": "quat_norm_tol",
                    "params": {"entity": "satellite", "tol": 1e-5},
                },
                {
                    "name": "eccentricity_bound",
                    "check_type": "orbital_eccentricity_max",
                    "params": {"entity": "satellite", "max_eccentricity": 0.02},
                },
            ],
        ),
        WorkflowSpec(
            id="projectile_ballistics_study",
            name="Projectile & Free-Fall Ballistics Study",
            version="1.0.0",
            description=(
                "Create or run a benign ballistic projectile / bouncing ball simulation with gravity, quadratic "
                "aerodynamic drag, and optional ground restitution; compute kinematics and SciPy DOP853 cross-check; "
                "verify range, apex, and finiteness; and render trajectory plot."
            ),
            tags=[
                "projectile",
                "ballistics",
                "ball",
                "free-fall",
                "drag",
                "bounce",
                "trajectory",
                "apex",
                "range",
            ],
            provenance="elodin-v0.21.1:examples/ball+templates/projectile_drag",
            regression_verified=True,
            parameters={
                "mass": {"type": "number", "default": 1.0, "description": "Projectile mass (kg)"},
                "v0_x": {"type": "number", "default": 20.0, "description": "Initial horizontal speed (m/s)"},
                "v0_z": {"type": "number", "default": 25.0, "description": "Initial vertical speed (m/s)"},
                "z0": {"type": "number", "default": 1.0, "description": "Initial altitude (m)"},
                "cd": {"type": "number", "default": 0.47, "description": "Aerodynamic drag coefficient (0 for vacuum)"},
                "restitution": {"type": "number", "default": 0.0, "description": "Ground bounce coefficient [0, 1]"},
                "duration_s": {"type": "number", "default": 6.0, "description": "Simulation duration (s)"},
            },
            steps=[
                WorkflowStep(
                    tool="sim_create_or_edit",
                    args_template={
                        "mode": "from_template",
                        "file_path": "main.py",
                        "template_name": "projectile_drag",
                        "template_overrides": {
                            "mass": "{mass}",
                            "v0_x": "{v0_x}",
                            "v0_z": "{v0_z}",
                            "z0": "{z0}",
                            "cd": "{cd}",
                            "restitution": "{restitution}",
                            "duration_s": "{duration_s}",
                        },
                    },
                    description="Scaffold 3D projectile simulation with gravity, quadratic drag, and optional bounce.",
                ),
                WorkflowStep(
                    tool="sim_validate",
                    args_template={"sim_file": "main.py", "run_dry_components": True},
                    description="Validate simulation code and ECS component build.",
                ),
                WorkflowStep(
                    tool="sim_run",
                    args_template={"sim_file": "main.py", "run_name": "projectile_baseline"},
                    description="Execute projectile simulation headlessly into isolated Elodin DB.",
                ),
                WorkflowStep(
                    tool="physics_analyze",
                    args_template={"run_id": "{run_id}", "analysis_type": "kinematics", "entity": "projectile"},
                    description="Compute apex height, horizontal range, flight duration, and speed profile.",
                ),
                WorkflowStep(
                    tool="physics_analyze",
                    args_template={
                        "run_id": "{run_id}",
                        "analysis_type": "scipy_crosscheck",
                        "entity": "projectile",
                        "params": {"case_type": "projectile_drag"},
                    },
                    description="Cross-check trajectory against independent SciPy DOP853 ODE integration.",
                ),
                WorkflowStep(
                    tool="verify_contract",
                    args_template={"run_id": "{run_id}", "checks": "{default_checks}"},
                    description="Verify finiteness, physical apex/range bounds, and analytical/ODE agreement.",
                ),
                WorkflowStep(
                    tool="render_visual",
                    args_template={
                        "run_id": "{run_id}",
                        "kind": "trajectory_2d",
                        "entities": ["projectile"],
                        "title": "Projectile Trajectory (Range vs Altitude)",
                    },
                    description="Render 2D ballistic trajectory plot.",
                ),
            ],
            default_checks=[
                {"name": "projectile_finiteness", "check_type": "finiteness", "params": {}},
                {
                    "name": "apex_positive",
                    "check_type": "range_bound",
                    "params": {"component": "projectile.world_pos", "column": "z", "min_peak": 1.0},
                },
                {
                    "name": "scipy_ode_agreement",
                    "check_type": "analytic_compare",
                    "params": {"entity": "projectile", "case_type": "projectile_drag", "max_pos_err": 0.1},
                },
            ],
        ),
        WorkflowSpec(
            id="attitude_or_altitude_control_study",
            name="Closed-Loop Attitude or Altitude Control Study",
            version="1.0.0",
            description=(
                "Create or run a closed-loop PD/PID damped control system (quadrotor altitude hover or CubeSat "
                "attitude stabilization), analyze step-response metrics and FFT spectrum, verify settling time, "
                "overshoot & steady-state error, and render response plots."
            ),
            tags=[
                "control",
                "pid",
                "pd",
                "drone",
                "quadrotor",
                "hover",
                "altitude",
                "attitude",
                "cubesat",
                "step-response",
                "settling",
                "overshoot",
                "damping",
            ],
            provenance="elodin-v0.21.1:examples/drone+examples/cube-sat+templates/altitude_pid_drone",
            regression_verified=True,
            parameters={
                "template_name": {
                    "type": "string",
                    "default": "altitude_pid_drone",
                    "enum": ["altitude_pid_drone", "cubesat_attitude_pd"],
                    "description": "Control template: drone altitude PID or CubeSat attitude PD",
                },
                "entity": {"type": "string", "default": "drone", "description": "Controlled vehicle entity name"},
                "target_value": {"type": "number", "default": 10.0, "description": "Reference setpoint value"},
                "kp": {"type": "number", "default": 14.0, "description": "Proportional gain"},
                "kd": {"type": "number", "default": 8.0, "description": "Derivative damping gain"},
                "max_overshoot_pct": {"type": "number", "default": 15.0, "description": "Allowed overshoot percentage"},
                "max_settling_s": {"type": "number", "default": 6.0, "description": "Allowed 2% settling time (s)"},
            },
            steps=[
                WorkflowStep(
                    tool="sim_create_or_edit",
                    args_template={
                        "mode": "from_template",
                        "file_path": "main.py",
                        "template_name": "{template_name}",
                        "template_overrides": {"kp": "{kp}", "kd": "{kd}", "target_z": "{target_value}"},
                    },
                    description="Scaffold closed-loop PID/PD control simulation.",
                ),
                WorkflowStep(
                    tool="sim_validate",
                    args_template={"sim_file": "main.py", "run_dry_components": True},
                    description="Validate simulation structure, body/world frame transforms, and dry ECS build.",
                ),
                WorkflowStep(
                    tool="sim_run",
                    args_template={"sim_file": "main.py", "run_name": "control_baseline"},
                    description="Execute closed-loop control simulation headlessly.",
                ),
                WorkflowStep(
                    tool="physics_analyze",
                    args_template={"run_id": "{run_id}", "analysis_type": "kinematics", "entity": "{entity}"},
                    description="Measure transient trajectory, peak excursion, and final steady-state value.",
                ),
                WorkflowStep(
                    tool="physics_analyze",
                    args_template={
                        "run_id": "{run_id}",
                        "analysis_type": "spectrum",
                        "entity": "{entity}",
                        "params": {"component": "{entity}.world_pos", "column": "z"},
                    },
                    description="Compute FFT spectrum to check for residual ringing or limit-cycle chattering.",
                ),
                WorkflowStep(
                    tool="verify_contract",
                    args_template={"run_id": "{run_id}", "checks": "{default_checks}"},
                    description="Verify settling time, percent overshoot, steady-state error, and quaternion norm.",
                ),
                WorkflowStep(
                    tool="render_visual",
                    args_template={
                        "run_id": "{run_id}",
                        "kind": "timeseries",
                        "components": ["{entity}.world_pos", "{entity}.world_vel"],
                        "title": "Closed-Loop Step Response",
                    },
                    description="Render time-series plots of controlled state and rates.",
                ),
            ],
            default_checks=[
                {"name": "control_finiteness", "check_type": "finiteness", "params": {}},
                {
                    "name": "quaternion_unit_norm",
                    "check_type": "quat_norm_tol",
                    "params": {"entity": "{entity}", "tol": 1e-5},
                },
                {
                    "name": "step_response_spec",
                    "check_type": "step_response",
                    "params": {
                        "component": "{entity}.world_pos",
                        "column": "z",
                        "target": "{target_value}",
                        "max_overshoot_pct": "{max_overshoot_pct}",
                        "max_settling_s": "{max_settling_s}",
                        "max_steady_state_err": 0.25,
                    },
                },
            ],
        ),
        WorkflowSpec(
            id="parameter_sweep_trade_study",
            name="Isolated Parameter Sweep & Trade Study",
            version="1.0.0",
            description=(
                "Run an isolated parallel parameter sweep over simulation variables (Monte Carlo / grid trade study), "
                "compute sensitivity and Pareto rankings, compare best vs baseline runs, and render comparison plots."
            ),
            tags=[
                "sweep",
                "trade-study",
                "monte-carlo",
                "parameter",
                "grid",
                "sensitivity",
                "pareto",
                "optimization",
                "compare",
            ],
            provenance="elodin-v0.21.1:examples/monte-carlo+workbench/sim_sweep",
            regression_verified=True,
            parameters={
                "sim_file": {"type": "string", "default": "main.py", "description": "Parameterized simulation file"},
                "entity": {"type": "string", "default": "projectile", "description": "Entity to score across runs"},
                "parameter_grid": {
                    "type": "object",
                    "default": {"cd": [0.0, 0.25, 0.47, 0.8]},
                    "description": "Map of parameter names to sweep value lists",
                },
                "analysis_type": {"type": "string", "default": "kinematics", "description": "Scoring analysis type"},
                "metric_key": {"type": "string", "default": "max_z", "description": "Metric key to optimize/rank"},
                "objective": {"type": "string", "default": "maximize", "enum": ["maximize", "minimize"]},
            },
            steps=[
                WorkflowStep(
                    tool="workspace_inspect",
                    args_template={"include_file_preview": True, "sim_file": "{sim_file}"},
                    description="Confirm parameterized simulation file and tunable parameter names.",
                ),
                WorkflowStep(
                    tool="sim_validate",
                    args_template={"sim_file": "{sim_file}", "run_dry_components": True},
                    description="Validate simulation once before launching parallel workers.",
                ),
                WorkflowStep(
                    tool="sim_sweep",
                    args_template={
                        "sim_file": "{sim_file}",
                        "parameter_grid": "{parameter_grid}",
                        "entity": "{entity}",
                        "analysis_type": "{analysis_type}",
                        "metric_key": "{metric_key}",
                        "objective": "{objective}",
                        "workers": 4,
                    },
                    description="Run isolated parallel sweep on distinct ephemeral port pairs & DB directories.",
                ),
                WorkflowStep(
                    tool="physics_analyze",
                    args_template={
                        "run_id": "{best_run_id}",
                        "analysis_type": "compare_runs",
                        "entity": "{entity}",
                        "params": {"compare_run_ids": ["{baseline_run_id}", "{best_run_id}"]},
                    },
                    description="Quantify state and metric deltas between best trade-study run and baseline.",
                ),
                WorkflowStep(
                    tool="verify_contract",
                    args_template={"run_id": "{best_run_id}", "checks": "{default_checks}"},
                    description="Verify winning sweep configuration satisfies finiteness and physical invariants.",
                ),
                WorkflowStep(
                    tool="render_visual",
                    args_template={
                        "run_id": "{best_run_id}",
                        "kind": "comparison",
                        "entities": ["{entity}"],
                        "compare_run_ids": ["{baseline_run_id}", "{best_run_id}"],
                        "title": "Trade Study: Baseline vs Best Configuration",
                    },
                    description="Render overlay comparison plot of baseline vs top-ranked sweep run.",
                ),
            ],
            default_checks=[
                {"name": "best_run_finiteness", "check_type": "finiteness", "params": {}},
                {"name": "best_run_min_ticks", "check_type": "min_ticks", "params": {"min_ticks": 50}},
            ],
        ),
        WorkflowSpec(
            id="debug_and_repair_sim",
            name="Debug, Checkpoint & Repair Broken Simulation",
            version="1.0.0",
            description=(
                "Diagnose a broken or diverging Elodin simulation: inspect source, run static & dry-build validation, "
                "retrieve v0.21.1 pitfall fixes, create a rollback checkpoint, patch the defect, re-validate, re-run, "
                "and verify timestep-halving convergence & finiteness."
            ),
            tags=[
                "debug",
                "repair",
                "fix",
                "broken",
                "error",
                "nan",
                "crash",
                "diverge",
                "troubleshoot",
                "convergence",
                "pitfall",
            ],
            provenance="elodin-v0.21.1:pitfalls-doc+validator+convergence-check",
            regression_verified=True,
            parameters={
                "sim_file": {"type": "string", "default": "main.py", "description": "Broken simulation file to diagnose"},
                "entity": {"type": "string", "default": "", "description": "Primary entity to verify after repair"},
                "error_hint": {"type": "string", "default": "NaN norm division pitfall", "description": "Error symptom query"},
            },
            steps=[
                WorkflowStep(
                    tool="workspace_inspect",
                    args_template={"include_file_preview": True, "sim_file": "{sim_file}"},
                    description="Read current simulation source and inspect recent failure logs.",
                ),
                WorkflowStep(
                    tool="sim_validate",
                    args_template={"sim_file": "{sim_file}", "run_dry_components": True},
                    description="Capture AST warnings, JAX tracer/mutation bugs, and dry-build tracebacks.",
                ),
                WorkflowStep(
                    tool="skill_retrieve",
                    args_template={"query": "{error_hint}", "top_k": 2},
                    description="Retrieve verified Elodin v0.21.1 error-to-fix patterns.",
                ),
                WorkflowStep(
                    tool="checkpoint_manage",
                    args_template={"action": "create", "label": "pre_repair_backup"},
                    description="Create reversible workspace checkpoint before applying code patches.",
                ),
                WorkflowStep(
                    tool="sim_create_or_edit",
                    args_template={
                        "mode": "patch_replace",
                        "file_path": "{sim_file}",
                        "checkpoint_label": "repair_patch",
                    },
                    description="Apply targeted surgical patch fixing the diagnosed root cause.",
                ),
                WorkflowStep(
                    tool="sim_validate",
                    args_template={"sim_file": "{sim_file}", "run_dry_components": True},
                    description="Re-validate repaired simulation before running physics ticks.",
                ),
                WorkflowStep(
                    tool="sim_run",
                    args_template={"sim_file": "{sim_file}", "run_name": "repaired_coarse"},
                    description="Run repaired simulation at nominal timestep.",
                ),
                WorkflowStep(
                    tool="sim_run",
                    args_template={"sim_file": "{sim_file}", "run_name": "repaired_fine"},
                    description="Run repaired simulation at halved timestep (dt/2) for convergence check.",
                ),
                WorkflowStep(
                    tool="physics_analyze",
                    args_template={
                        "run_id": "{coarse_run_id}",
                        "analysis_type": "convergence",
                        "entity": "{entity}",
                        "params": {"fine_run_id": "{fine_run_id}"},
                    },
                    description="Verify numerical convergence between dt and dt/2 runs.",
                ),
                WorkflowStep(
                    tool="verify_contract",
                    args_template={"run_id": "{coarse_run_id}", "checks": "{default_checks}"},
                    description="Confirm finiteness and post-repair verification contract pass.",
                ),
            ],
            default_checks=[
                {"name": "repaired_finiteness", "check_type": "finiteness", "params": {}},
                {"name": "repaired_min_ticks", "check_type": "min_ticks", "params": {"min_ticks": 50}},
            ],
        ),
        WorkflowSpec(
            id="monte_carlo_dispersion_campaign",
            name="Stochastic Monte Carlo Dispersion Campaign",
            version="1.0.0",
            description=(
                "Validate an ELODIN_WORKBENCH_PARAMS_JSON-parameterized simulation, execute a seeded stochastic "
                "Monte Carlo dispersion sweep over Gaussian/Uniform/LogNormal uncertainty distributions, compute "
                "ensemble mean/std/P95/CEP/pass-rate & Spearman sensitivity, verify representative runs, and plot dispersion."
            ),
            tags=[
                "monte-carlo",
                "dispersion",
                "stochastic",
                "uncertainty",
                "sampling",
                "campaign",
                "p95",
                "cep",
                "robustness",
                "distributions",
            ],
            provenance="elodin-v0.21.1:docs/11_multibody_graphs_and_monte_carlo+workbench/sim_sweep",
            regression_verified=True,
            parameters={
                "sim_file": {"type": "string", "default": "main.py", "description": "Parameterized simulation file"},
                "entity": {"type": "string", "default": "lander", "description": "Primary entity to score across samples"},
                "num_samples": {"type": "integer", "default": 16, "description": "Number of seeded Monte Carlo samples"},
                "seed": {"type": "integer", "default": 42, "description": "Reproducible random seed"},
                "monte_carlo_distributions": {
                    "type": "object",
                    "default": {
                        "mass": {"dist": "normal", "mean": 1.5, "std": 0.1},
                        "cd": {"dist": "uniform", "low": 0.35, "high": 0.65},
                    },
                    "description": "Parameter uncertainty distributions (normal: mean/std, uniform: low/high, lognormal: mean/sigma)",
                },
                "analysis_type": {"type": "string", "default": "kinematics", "description": "Per-run analysis routine"},
                "metric_key": {"type": "string", "default": "final_z", "description": "Scalar metric evaluated across ensemble"},
                "objective": {"type": "string", "default": "minimize", "enum": ["maximize", "minimize"]},
            },
            steps=[
                WorkflowStep(
                    tool="workspace_inspect",
                    args_template={"include_file_preview": True, "sim_file": "{sim_file}"},
                    description="Confirm simulation reads ELODIN_WORKBENCH_PARAMS_JSON for stochastic overrides.",
                ),
                WorkflowStep(
                    tool="sim_validate",
                    args_template={"sim_file": "{sim_file}", "run_dry_components": True},
                    description="Pre-flight validate syntax, JAX trace, and ECS schema before parallel sampling.",
                ),
                WorkflowStep(
                    tool="sim_sweep",
                    args_template={
                        "sim_file": "{sim_file}",
                        "sampling_mode": "monte_carlo",
                        "num_samples": "{num_samples}",
                        "seed": "{seed}",
                        "monte_carlo_distributions": "{monte_carlo_distributions}",
                        "entity": "{entity}",
                        "analysis_type": "{analysis_type}",
                        "metric_key": "{metric_key}",
                        "objective": "{objective}",
                        "workers": 4,
                    },
                    description="Run seeded Monte Carlo dispersion campaign and compute mean/std/P95/pass-rate/Spearman stats.",
                ),
                WorkflowStep(
                    tool="physics_analyze",
                    args_template={
                        "run_id": "{best_run_id}",
                        "analysis_type": "compare_runs",
                        "entity": "{entity}",
                        "params": {"compare_run_ids": ["{best_run_id}", "{worst_run_id}"]},
                    },
                    description="Compare best vs worst Monte Carlo dispersion realizations.",
                ),
                WorkflowStep(
                    tool="verify_contract",
                    args_template={"run_id": "{best_run_id}", "checks": "{default_checks}"},
                    description="Verify ensemble representative run passes finiteness, tick count, and physical invariants.",
                ),
                WorkflowStep(
                    tool="render_visual",
                    args_template={
                        "run_id": "{best_run_id}",
                        "kind": "comparison",
                        "entities": ["{entity}"],
                        "compare_run_ids": ["{best_run_id}", "{worst_run_id}"],
                        "title": "Monte Carlo Dispersion Envelope (Best vs Worst)",
                    },
                    description="Render dispersion trajectory comparison plot.",
                ),
            ],
            default_checks=[
                {"name": "mc_finiteness", "check_type": "finiteness", "params": {}},
                {"name": "mc_min_ticks", "check_type": "min_ticks", "params": {"min_ticks": 50}},
            ],
        ),
        WorkflowSpec(
            id="custom_physics_authoring_and_verify",
            name="Custom Physics Authoring from Scratch & Verification",
            version="1.0.0",
            description=(
                "Retrieve verified Elodin v0.21.1 authoring patterns from the runtime KB, write a custom physics "
                "simulation from scratch (e.g., Dzhanibekov asymmetric 6DoF, variable-mass lunar descent, J2 orbit, "
                "or GraphQuery multi-body chaos), validate, run, analyze invariants, verify contract, and render visuals."
            ),
            tags=[
                "custom",
                "author",
                "scratch",
                "write-file",
                "dzhanibekov",
                "rigid-body",
                "lunar",
                "descent",
                "multibody",
                "figure-eight",
                "chaos",
                "novel",
            ],
            provenance="elodin-v0.21.1:docs/09_custom_rigid_body+11_multibody_graphs",
            regression_verified=True,
            parameters={
                "kb_query": {
                    "type": "string",
                    "default": "dzhanibekov asymmetric inertia rigid body",
                    "description": "Domain query for retrieving verified v0.21.1 authoring idioms",
                },
                "sim_file": {"type": "string", "default": "main.py", "description": "Target custom simulation script path"},
                "entity": {"type": "string", "default": "rigid_body", "description": "Primary entity name to analyze"},
                "analysis_type": {"type": "string", "default": "conservation", "description": "Primary physics analysis"},
                "visual_kind": {"type": "string", "default": "timeseries", "description": "Plot or 3D render kind"},
            },
            steps=[
                WorkflowStep(
                    tool="skill_retrieve",
                    args_template={"query": "{kb_query}", "top_k": 2},
                    description="Retrieve source-verified Elodin v0.21.1 APIs and physics idioms before coding.",
                ),
                WorkflowStep(
                    tool="sim_create_or_edit",
                    args_template={"mode": "write_file", "file_path": "{sim_file}", "checkpoint_label": "custom_sim"},
                    description="Author custom parameterized Elodin v0.21.1 simulation script from scratch.",
                ),
                WorkflowStep(
                    tool="sim_validate",
                    args_template={"sim_file": "{sim_file}", "run_dry_components": True, "run_dry_trace": True},
                    description="Run AST checks, ECS schema inspection, and 2-tick pre-flight dry trace.",
                ),
                WorkflowStep(
                    tool="sim_run",
                    args_template={"sim_file": "{sim_file}", "run_name": "custom_baseline"},
                    description="Execute custom simulation headlessly into an isolated DB.",
                ),
                WorkflowStep(
                    tool="physics_analyze",
                    args_template={"run_id": "{run_id}", "analysis_type": "{analysis_type}", "entity": "{entity}"},
                    description="Compute quantitative conservation, kinematics, or orbital diagnostics.",
                ),
                WorkflowStep(
                    tool="verify_contract",
                    args_template={"run_id": "{run_id}", "checks": "{default_checks}"},
                    description="Independently verify finiteness, quaternion unit norm, and domain invariants.",
                ),
                WorkflowStep(
                    tool="render_visual",
                    args_template={
                        "run_id": "{run_id}",
                        "kind": "{visual_kind}",
                        "entities": ["{entity}"],
                        "title": "Custom Physics Simulation Telemetry",
                    },
                    description="Render publication-quality verification figure.",
                ),
            ],
            default_checks=[
                {"name": "custom_finiteness", "check_type": "finiteness", "params": {}},
                {"name": "custom_min_ticks", "check_type": "min_ticks", "params": {"min_ticks": 100}},
                {"name": "custom_quat_norm", "check_type": "quat_norm_tol", "params": {"entity": "{entity}", "tol": 1e-5}},
            ],
        ),
        WorkflowSpec(
            id="closed_loop_gnc_and_estimation",
            name="Closed-Loop GNC, Kalman Estimation & Disturbance Rejection",
            version="1.0.0",
            description=(
                "Retrieve GNC & Kalman filter Elodin idioms, author a closed-loop simulation with reproducible noisy "
                "sensors, discrete Kalman/observer estimation, cascaded anti-windup control, and time-varying gusts, "
                "grade RMSE reduction via estimation_error, verify contract, and plot truth vs measurement vs estimate."
            ),
            tags=[
                "gnc",
                "kalman",
                "estimation",
                "estimator",
                "observer",
                "filter",
                "sensor",
                "noise",
                "rmse",
                "gust",
                "disturbance",
                "closed-loop",
            ],
            provenance="elodin-v0.21.1:docs/10_estimation_control_and_gnc",
            regression_verified=True,
            parameters={
                "sim_file": {"type": "string", "default": "main.py", "description": "GNC simulation script path"},
                "entity": {"type": "string", "default": "drone", "description": "Controlled & estimated entity name"},
                "target_value": {"type": "number", "default": 10.0, "description": "Controlled reference setpoint"},
                "truth_component": {"type": "string", "default": "drone.world_pos", "description": "Ground-truth component"},
                "measurement_component": {"type": "string", "default": "drone.meas_pos", "description": "Noisy sensor 3D component (or scalar meas_z with truth_z)"},
                "estimate_component": {"type": "string", "default": "drone.est_pos", "description": "Kalman estimate 3D component (or scalar est_z with truth_z)"},
            },
            steps=[
                WorkflowStep(
                    tool="skill_retrieve",
                    args_template={"query": "kalman filter sensor noise cascaded PID wind gust estimation_error", "top_k": 2},
                    description="Retrieve verified Elodin v0.21.1 Kalman filter, PRNG noise, and GNC idioms.",
                ),
                WorkflowStep(
                    tool="sim_create_or_edit",
                    args_template={"mode": "write_file", "file_path": "{sim_file}", "checkpoint_label": "gnc_kalman_sim"},
                    description="Author closed-loop noisy sensor + Kalman filter + cascaded controller simulation.",
                ),
                WorkflowStep(
                    tool="sim_validate",
                    args_template={"sim_file": "{sim_file}", "run_dry_components": True, "run_dry_trace": True},
                    description="Validate pure-JAX PRNG, KF state components, ECS schema, and 2-tick dry trace.",
                ),
                WorkflowStep(
                    tool="sim_run",
                    args_template={"sim_file": "{sim_file}", "run_name": "gnc_closed_loop"},
                    description="Run closed-loop GNC simulation headlessly into an isolated DB.",
                ),
                WorkflowStep(
                    tool="physics_analyze",
                    args_template={
                        "run_id": "{run_id}",
                        "analysis_type": "estimation_error",
                        "entity": "{entity}",
                        "params": {
                            "truth_component": "{truth_component}",
                            "measurement_component": "{measurement_component}",
                            "estimate_component": "{estimate_component}",
                        },
                    },
                    description="Quantify measurement vs Kalman estimate RMSE reduction against ground truth.",
                ),
                WorkflowStep(
                    tool="verify_contract",
                    args_template={"run_id": "{run_id}", "checks": "{default_checks}"},
                    description="Verify finiteness, RMSE improvement, and closed-loop tracking performance.",
                ),
                WorkflowStep(
                    tool="render_visual",
                    args_template={
                        "run_id": "{run_id}",
                        "kind": "timeseries",
                        "components": ["{truth_component}", "{measurement_component}", "{estimate_component}"],
                        "title": "Closed-Loop GNC: Truth vs Noisy Measurement vs Kalman Estimate",
                    },
                    description="Plot ground truth, raw noisy measurements, and filtered Kalman estimates.",
                ),
            ],
            default_checks=[
                {"name": "gnc_finiteness", "check_type": "finiteness", "params": {}},
                {"name": "gnc_min_ticks", "check_type": "min_ticks", "params": {"min_ticks": 100}},
                {
                    "name": "kf_rmse_reduction",
                    "check_type": "estimation_rmse_improvement",
                    "params": {
                        "truth_component": "{truth_component}",
                        "estimate_component": "{estimate_component}",
                        "measurement_component": "{measurement_component}",
                        "min_factor": 1.25,
                    },
                },
                {
                    "name": "gnc_step_tracking",
                    "check_type": "step_response",
                    "params": {
                        "entity": "{entity}",
                        "target_value": "{target_value}",
                        "axis": "z",
                        "max_steady_state_error": 0.5,
                    },
                },
            ],
        ),
    ]


class WorkflowLibrary:
    """Registry of regression-verified reusable AWM workflows with gated promotion."""

    def __init__(self, store_path: Optional[Path] = None):
        self.store_path: Path = Path(store_path).resolve() if store_path is not None else DEFAULT_WORKFLOW_STORE
        self._workflows: dict[str, WorkflowSpec] = {}
        self._promoted_ids: set[str] = set()

        for wf in _builtin_workflows():
            self._workflows[wf.id] = wf

        self._load_promoted()

    def _load_promoted(self) -> None:
        if not self.store_path.exists():
            return
        try:
            raw = json.loads(self.store_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        items = raw.get("workflows", []) if isinstance(raw, dict) else []
        for item in items:
            try:
                spec = WorkflowSpec.model_validate(item)
            except Exception:
                continue
            # Never load an unverified workflow into the active runtime library
            if not spec.regression_verified:
                continue
            self._workflows[spec.id] = spec
            self._promoted_ids.add(spec.id)

    def _save_promoted(self) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "workflows": [
                self._workflows[wf_id].model_dump(mode="json")
                for wf_id in sorted(self._promoted_ids)
                if wf_id in self._workflows and self._workflows[wf_id].regression_verified
            ],
        }
        tmp_path = self.store_path.with_suffix(self.store_path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_path, self.store_path)

    def list_workflows(self) -> list[dict[str, Any]]:
        """Return compact metadata catalog of all verified workflows."""
        return [
            {
                "id": wf.id,
                "name": wf.name,
                "version": wf.version,
                "description": wf.description,
                "tags": list(wf.tags),
                "provenance": wf.provenance,
                "regression_verified": wf.regression_verified,
                "step_count": len(wf.steps),
                "parameters": dict(wf.parameters),
            }
            for wf in self._workflows.values()
        ]

    def get_workflow(self, workflow_id: str) -> Optional[WorkflowSpec]:
        """Return a WorkflowSpec by exact ID, or None if not found."""
        return self._workflows.get(workflow_id)

    def match_workflow(self, query: str) -> Optional[WorkflowSpec]:
        """Match a user intent query to the best verified procedural workflow, or None."""
        if not query or not query.strip():
            return None

        q_lower = query.lower().strip()
        if q_lower in self._workflows:
            return self._workflows[q_lower]

        q_toks = _wf_tokens(query)
        if not q_toks:
            return None

        best_wf: Optional[WorkflowSpec] = None
        best_score = 0.0

        for wf in self._workflows.values():
            if not wf.regression_verified:
                continue
            score = 0.0
            tag_set = {t.lower() for t in wf.tags}
            tag_toks = _wf_tokens(" ".join(wf.tags))
            name_toks = _wf_tokens(wf.name)
            desc_toks = _wf_tokens(wf.description)
            id_toks = _wf_tokens(wf.id.replace("_", " "))

            # Direct tag phrase match with word boundaries (handles hyphenated tags without substring false positives)
            for raw_tag in tag_set:
                variants = {raw_tag, raw_tag.replace("-", " "), raw_tag.replace("_", " ")}
                if any(re.search(rf"(?<![a-z0-9]){re.escape(v)}(?![a-z0-9])", q_lower) for v in variants):
                    score += 3.5

            # Token overlaps weighted by field specificity
            score += 2.5 * len(q_toks & tag_toks)
            score += 2.0 * len(q_toks & id_toks)
            score += 1.5 * len(q_toks & name_toks)
            score += 0.6 * len(q_toks & desc_toks)

            if score > best_score:
                best_score = score
                best_wf = wf

        # Require meaningful lexical signal so unrelated freeform tasks fall back to direct tool composition
        return best_wf if best_score >= 2.0 else None

    def promote_workflow(self, spec: WorkflowSpec, regression_passed: bool) -> WorkflowSpec:
        """Promote a workflow into the persistent library ONLY when regression_passed=True."""
        if regression_passed is not True:
            raise ValueError(
                f"Refusing to promote workflow '{spec.id}': regression verification must pass (regression_passed=True)."
            )
        if not spec.id or not spec.id.strip():
            raise ValueError("Cannot promote workflow with an empty id.")
        if not spec.steps:
            raise ValueError(f"Cannot promote workflow '{spec.id}' with zero steps.")

        promoted = spec.model_copy(update={"regression_verified": True})
        self._workflows[promoted.id] = promoted
        self._promoted_ids.add(promoted.id)
        self._save_promoted()
        return promoted
