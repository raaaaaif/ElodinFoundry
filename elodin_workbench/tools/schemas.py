"""Strict Pydantic input schemas for all 16 Elodin semantic tools."""

from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


class WorkspaceInspectInput(BaseModel):
    include_file_preview: bool = Field(default=False, description="Include first 80 lines of primary sim file.")
    sim_file: Optional[str] = Field(default=None, description="Optional relative path to a specific simulation file to inspect in detail.")


class SkillRetrieveInput(BaseModel):
    query: str = Field(..., description="Topic, Elodin API, error message, or physics domain to look up.")
    top_k: int = Field(default=2, ge=1, le=5)


class SimCreateOrEditInput(BaseModel):
    mode: Literal["from_template", "write_file", "patch_replace"] = Field(
        ..., description="Create from composable template, write full Python simulation file, or apply exact patch replacement."
    )
    file_path: str = Field(default="main.py", description="Relative path inside workspace.")
    template_name: Optional[str] = Field(
        default=None,
        description="Template name when mode='from_template': projectile_drag, harmonic_oscillator, leo_orbit, altitude_pid_drone, vertical_rocket, cubesat_attitude_pd, n_body_gravity, powered_descent_lander, kalman_hover_gnc.",
    )
    template_overrides: Optional[dict[str, Any]] = Field(default=None, description="Parameter overrides for template.")
    content: Optional[str] = Field(default=None, description="Full file source when mode='write_file'.")
    target: Optional[str] = Field(default=None, description="Exact substring to replace when mode='patch_replace'.")
    replacement: Optional[str] = Field(default=None, description="Replacement substring when mode='patch_replace'.")
    checkpoint_label: str = Field(default="auto_edit", description="Checkpoint label recorded before mutation.")
    dry_run_preview: bool = Field(default=False, description="Preview unified diff without writing.")


class SimValidateInput(BaseModel):
    sim_file: str = Field(default="main.py", description="Relative path to simulation Python file.")
    run_dry_components: bool = Field(default=True, description="Execute `python sim.py components` to verify ECS world builds cleanly.")
    run_dry_trace: bool = Field(default=False, description="Run a fast 2-tick isolated JAX/Cranelift dry-run trace to catch runtime/tracing bugs.")


class SimRunInput(BaseModel):
    sim_file: str = Field(default="main.py", description="Relative path to simulation file.")
    run_name: Optional[str] = Field(default=None, description="Short semantic run name (e.g., baseline, dt_half, j2_on).")
    max_ticks: Optional[int] = Field(default=None, ge=10, le=200000, description="Optional override for max simulation ticks.")
    params: Optional[dict[str, Any]] = Field(default=None, description="Optional parameter overrides injected via ELODIN_WORKBENCH_PARAMS_JSON.")
    backend: Optional[Literal["cranelift", "jax-cpu"]] = Field(default=None, description="Execution backend override.")
    timeout_s: int = Field(default=90, ge=5, le=300)


class SimSweepInput(BaseModel):
    sim_file: str = Field(default="main.py", description="Relative path to simulation file.")
    sampling_mode: Literal["grid", "monte_carlo", "optimize"] = Field(
        default="grid",
        description="Use 'grid' for Cartesian parameter_grid sweeps, 'monte_carlo' for seeded stochastic sampling, or 'optimize' for closed-loop multi-generation evolutionary design optimization.",
    )
    parameter_grid: Optional[dict[str, list[Any]]] = Field(
        default=None,
        description="Map of parameter name to list of values to sweep when sampling_mode='grid' (Cartesian product, capped at 24 runs).",
    )
    parameter_bounds: Optional[dict[str, list[float]]] = Field(
        default=None,
        description="Map of parameter name to [low, high] continuous bounds when sampling_mode='optimize'.",
    )
    constraints: Optional[list[dict[str, Any]]] = Field(
        default=None,
        description="Optional hard feasibility constraints for sampling_mode='optimize': [{'metric': 'overshoot_pct', 'max': 5.0}, ...].",
    )
    fixed_params: Optional[dict[str, Any]] = Field(
        default=None,
        description="Optional fixed simulation parameter overrides merged into every trial during optimization.",
    )
    max_evaluations: int = Field(default=18, ge=4, le=32, description="Total parallel simulation evaluations when sampling_mode='optimize'.")
    population_size: int = Field(default=6, ge=3, le=12, description="Population size per generation when sampling_mode='optimize'.")
    monte_carlo_distributions: Optional[dict[str, dict[str, Any]]] = Field(
        default=None,
        description=(
            "Per-parameter distributions when sampling_mode='monte_carlo': "
            "{param: {'dist': 'normal', 'mean': ..., 'std': ...} | {'dist': 'uniform', 'low': ..., 'high': ...} | "
            "{'dist': 'lognormal', 'mean': ..., 'sigma': ...}}."
        ),
    )
    num_samples: int = Field(default=12, ge=3, le=32, description="Number of trials when sampling_mode='monte_carlo'.")
    seed: int = Field(default=42, description="Deterministic RNG seed when sampling_mode='monte_carlo' or 'optimize'.")
    pass_min: Optional[float] = Field(default=None, description="Optional lower acceptance bound for Monte Carlo pass rate.")
    pass_max: Optional[float] = Field(default=None, description="Optional upper acceptance bound for Monte Carlo pass rate.")
    target_value: Optional[float] = Field(default=None, description="Optional target value for Monte Carlo bias/CEP, step_response, or target-matching optimization.")
    entity: str = Field(..., description="Primary entity name to score across sweep runs.")
    analysis_type: Literal[
        "kinematics",
        "conservation",
        "orbital",
        "step_response",
        "estimation_error",
        "powered_descent",
        "system_id",
    ] = Field(default="kinematics")
    metric_key: str = Field(default="max_z", description="Metric key from analysis to rank/optimize runs.")
    objective: Literal["minimize", "maximize"] = Field(default="maximize")
    max_ticks: Optional[int] = Field(default=None, ge=10, le=100000)
    analysis_params: Optional[dict[str, Any]] = Field(default=None)
    workers: int = Field(default=4, ge=1, le=8)


class DbInspectInput(BaseModel):
    run_id: str = Field(..., description="Run ID returned by sim_run or workspace_inspect.")


class DbQueryInput(BaseModel):
    run_id: str = Field(..., description="Run ID of recorded Elodin DB.")
    mode: Literal["component_summary", "eql", "sql"] = Field(default="component_summary")
    component: Optional[str] = Field(default=None, description="Component name (e.g., 'projectile.world_pos') for component_summary.")
    eql: Optional[str] = Field(default=None, description="EQL query string for mode='eql'.")
    sql: Optional[str] = Field(
        default=None,
        description="Read-only DuckDB SQL over registered view names (e.g. `SELECT * FROM satellite_world_pos LIMIT 10`). NEVER call read_parquet().",
    )
    limit: int = Field(default=30, ge=1, le=200)
    offset: Optional[str] = Field(default=None, description="EQL row/duration offset (e.g., '-10', '2.0s').")


class PhysicsAnalyzeInput(BaseModel):
    run_id: str = Field(..., description="Primary run ID to analyze.")
    analysis_type: Literal[
        "kinematics",
        "step_response",
        "conservation",
        "orbital",
        "spectrum",
        "estimation_error",
        "powered_descent",
        "system_id",
        "monte_carlo_stats",
        "compare_runs",
        "convergence",
        "scipy_crosscheck",
        "finiteness",
    ] = Field(..., description="Deterministic scientific analysis routine.")
    entity: str = Field(default="", description="Entity name (e.g., 'satellite', 'projectile', 'drone', 'lander').")
    params: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Analysis-specific parameters (e.g. gravity_g, central_mu, spring_k, target_value, axis, "
            "dry_mass, prop_component, model_type, mass, truth_component, estimate_component, "
            "measurement_component, runs_data, metric_key, compare_run_ids, fine_run_id, case_type, component, column)."
        ),
    )


class VerifyContractInput(BaseModel):
    run_id: str = Field(..., description="Run ID to independently verify.")
    checks: list[dict[str, Any]] = Field(
        ...,
        description=(
            "List of deterministic checks: {name, check_type, params}. Key param schemas: "
            "finiteness({}); min_ticks({min_ticks}); "
            "range_bound({component, column, min?, max?, stat?='all'|'max'|'min'|'final'}); "
            "final_value_tol({component, column, target, tol}) [column supports x/y/z/omega_norm/speed]; "
            "energy_drift_max({entity, central_mu?|spring_k?|gravity_g?, max_rel_drift_pct} or {entities, n_body_G, max_rel_drift_pct}); "
            "angular_momentum_drift_max({entity, max_rel_drift_pct, central_mu?} or {entities, n_body_G, max_rel_drift_pct}); "
            "quat_norm_tol({entity, tol}); orbital_eccentricity_max({entity, max_ecc, central_mu?}); "
            "step_response({entity, target_value, axis='z', max_steady_state_error?, max_overshoot_pct?}); "
            "estimation_rmse_improvement({truth_component, estimate_component, measurement_component?, min_factor?, max_est_rmse?}); "
            "powered_descent({entity, dry_mass?, prop_component?, require_touchdown?, max_touchdown_speed?, min_remaining_propellant?, max_decel_g?}); "
            "system_id_match({entity, model_type?, mass?, k_target?, c_target?, tol_pct?, min_r2?}); "
            "analytic_compare({case_type='projectile_drag'|'two_body_orbit'|'damped_oscillator'|'free_fall'|'pd_altitude_hold'|'rocket_vertical', entity, tol?})."
        ),
    )
    assumptions: list[str] = Field(default_factory=list, description="Explicit engineering assumptions & caveats.")


class SchematicGenerateInput(BaseModel):
    run_id: str = Field(..., description="Run ID whose DB schema drives schematic generation.")
    frame: Literal["ENU", "NED", "ECEF"] = Field(default="ENU")
    camera_pos: list[float] = Field(default_factory=lambda: [12.0, -14.0, 8.0], min_length=3, max_length=3)
    sphere_radius: float = Field(default=0.35, gt=0.0)


class RenderVisualInput(BaseModel):
    run_id: str = Field(..., description="Primary run ID to visualize.")
    kind: Literal["timeseries", "trajectory_3d", "trajectory_2d", "comparison", "native_editor"] = Field(
        default="timeseries",
        description="Plot type or native Metal-rendered Elodin Editor 3D screenshot.",
    )
    components: list[str] = Field(default_factory=list, description="Components to plot for timeseries.")
    entities: list[str] = Field(default_factory=list, description="Entities to plot for trajectory.")
    compare_run_ids: list[str] = Field(default_factory=list, description="Run IDs for comparison overlay.")
    column: Optional[str] = Field(default=None, description="Column name for comparison overlay.")
    title: str = Field(default="", description="Figure title.")


class CheckpointManageInput(BaseModel):
    action: Literal["create", "list", "restore"] = Field(...)
    label: str = Field(default="manual_checkpoint")
    checkpoint_id: Optional[str] = Field(default=None, description="Required for action='restore'.")
    approved: bool = Field(default=False, description="Confirmation flag for restoring over existing files.")


class WorkflowRunInput(BaseModel):
    action: Literal["list", "get_plan"] = Field(default="list")
    workflow_id: Optional[str] = Field(default=None, description="Workflow ID when action='get_plan'.")
    query: Optional[str] = Field(default=None, description="Optional intent query to match best workflow.")


class SandboxPythonInput(BaseModel):
    code: str = Field(..., description="Read-only deterministic Python calculation (numpy/scipy/math/json/duckdb/pyarrow) over workspace/run Parquet exports.")
    run_id: Optional[str] = Field(default=None, description="Optional run_id whose exported Parquet dir is provided as `PARQUET_DIR`.")


class AskClarificationInput(BaseModel):
    question: str = Field(..., description="Concise, specific clarification question for the user.")
    missing_parameters: list[str] = Field(default_factory=list)
    proposed_defaults: dict[str, Any] = Field(default_factory=dict)
