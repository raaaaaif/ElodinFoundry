"""Elodin Workbench analysis engine: telemetry, physics computing, verification, and plotting."""

from __future__ import annotations

from elodin_workbench.analysis.physics import (
    analyze_conservation,
    analyze_finiteness,
    analyze_kinematics,
    analyze_orbital,
    analyze_powered_descent,
    analyze_spectrum,
    analyze_sweep,
    analyze_system_id,
    check_convergence,
    compare_runs,
    dispatch_physics_analysis,
    scipy_crosscheck,
)
from elodin_workbench.analysis.optimizer import run_design_optimization
from elodin_workbench.analysis.plotting import (
    plot_comparison,
    plot_monte_carlo,
    plot_optimization_convergence,
    plot_sweep,
    plot_timeseries,
    plot_trajectory,
)
from elodin_workbench.analysis.telemetry import (
    ensure_parquet_export,
    list_exported_components,
    load_component_table,
    query_telemetry_duckdb,
    summarize_component,
)
from elodin_workbench.analysis.verifier import (
    SUPPORTED_CHECK_TYPES,
    CheckResult,
    VerificationCheck,
    VerificationReport,
    verify_run,
)

__all__ = [
    # telemetry
    "ensure_parquet_export",
    "load_component_table",
    "list_exported_components",
    "query_telemetry_duckdb",
    "summarize_component",
    # physics
    "analyze_finiteness",
    "analyze_kinematics",
    "analyze_conservation",
    "analyze_orbital",
    "analyze_powered_descent",
    "analyze_spectrum",
    "analyze_system_id",
    "compare_runs",
    "check_convergence",
    "scipy_crosscheck",
    "analyze_sweep",
    "dispatch_physics_analysis",
    # verifier
    "SUPPORTED_CHECK_TYPES",
    "VerificationCheck",
    "CheckResult",
    "VerificationReport",
    "verify_run",
    # optimizer & plotting
    "run_design_optimization",
    "plot_timeseries",
    "plot_trajectory",
    "plot_comparison",
    "plot_sweep",
    "plot_monte_carlo",
    "plot_optimization_convergence",
]
