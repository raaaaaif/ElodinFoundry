"""Tests for AlphaEvolve / Karpathy Autonomous Closed-Loop Design Optimizer & Convergence Plotting."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from elodin_workbench.analysis.optimizer import (
    _trial_rank_key,
    compute_objective_score,
    evaluate_constraints,
    extract_metric_value,
    run_design_optimization,
)
from elodin_workbench.analysis.physics import dispatch_physics_analysis
from elodin_workbench.analysis.plotting import plot_optimization_convergence
from elodin_workbench.config import WorkbenchConfig
from elodin_workbench.elodin_bridge.runner import ElodinRunner
from elodin_workbench.elodin_bridge.templates import render_simulation_template
from elodin_workbench.runtime.store import DurableStore

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def test_extract_metric_and_lexicographic_feasibility_ranking() -> None:
    nested = {
        "max_z": 11.2,
        "step_response": {
            "overshoot_pct": 12.5,
            "settling_time_s": 2.45,
            "abs_steady_state_error": 0.03,
        },
    }
    assert extract_metric_value(nested, "max_z") == pytest.approx(11.2)
    assert extract_metric_value(nested, "step_response.overshoot_pct") == pytest.approx(12.5)
    assert extract_metric_value(nested, "overshoot_pct") == pytest.approx(12.5)
    assert extract_metric_value(nested, "settling_time_s") == pytest.approx(2.45)
    assert extract_metric_value(nested, "missing_key") is None

    # Constraint checks
    feas_ok, viol_ok = evaluate_constraints(nested, [{"metric": "overshoot_pct", "max": 15.0}])
    assert feas_ok is True
    assert viol_ok == 0.0

    feas_bad, viol_bad = evaluate_constraints(
        nested,
        [
            {"metric": "step_response.overshoot_pct", "max": 10.0},
            {"metric": "max_z", "min": 12.0},
        ],
    )
    assert feas_bad is False
    assert viol_bad == pytest.approx((12.5 - 10.0) / 10.0 + (12.0 - 11.2) / 12.0)

    # Objective scores
    assert compute_objective_score(5.0, objective="minimize") == pytest.approx(5.0)
    assert compute_objective_score(5.0, objective="maximize") == pytest.approx(-5.0)
    assert compute_objective_score(12.5, objective="minimize", target_value=10.0) == pytest.approx(2.5)

    # Lexicographic ranking: feasible MUST always beat infeasible even with worse raw score
    infeas_fast = {
        "eval_index": 0,
        "success": True,
        "metric": 1.0,
        "score": 1.0,
        "feasible": False,
        "violation": 0.25,
    }
    feas_slower = {
        "eval_index": 1,
        "success": True,
        "metric": 3.5,
        "score": 3.5,
        "feasible": True,
        "violation": 0.0,
    }
    infeas_worse_viol = {
        "eval_index": 2,
        "success": True,
        "metric": 0.5,
        "score": 0.5,
        "feasible": False,
        "violation": 0.80,
    }
    failed_run = {
        "eval_index": 3,
        "success": False,
        "metric": None,
        "score": None,
        "feasible": False,
        "violation": 100.0,
    }
    ordered = sorted(
        [failed_run, infeas_worse_viol, infeas_fast, feas_slower],
        key=_trial_rank_key,
    )
    assert [t["eval_index"] for t in ordered] == [1, 0, 2, 3]


def test_real_elodin_constrained_pid_optimization_converges(tmp_path: Path) -> None:
    """Run real parallel Elodin v0.21.1 closed-loop constrained PID tuning & convergence plot."""
    cfg = WorkbenchConfig()
    runner = ElodinRunner(cfg)
    store = DurableStore(tmp_path / "workbench.sqlite")

    ws_dir = tmp_path / "pid_opt_ws"
    ws_dir.mkdir(parents=True, exist_ok=True)
    sim_path = ws_dir / "main.py"
    sim_path.write_text(
        render_simulation_template(
            "altitude_pid_drone",
            {
                "mass": 1.5,
                "target_z": 10.0,
                "z0": 0.0,
                "ki": 1.5,
                "max_thrust": 40.0,
                "drag_coeff": 0.15,
                "gravity": 9.81,
                "rate_hz": 60.0,
                "duration_s": 8.0,
            },
        ),
        encoding="utf-8",
    )

    result = run_design_optimization(
        runner,
        sim_path,
        ws_dir,
        entity="drone",
        parameter_bounds={"kp": [4.0, 28.0], "kd": [1.5, 16.0]},
        analysis_type="step_response",
        metric_key="settling_time_s",
        objective="minimize",
        constraints=[{"metric": "overshoot_pct", "max": 15.0}],
        analysis_params={"target_value": 10.0, "axis": "z"},
        max_evaluations=15,
        population_size=5,
        seed=42,
        workers=4,
        store=store,
        workspace_id="ws_pid_opt",
        task_id="task_pid_opt",
    )

    # Strict JSON serializability (no NaN / Infinity)
    encoded = json.dumps(result, allow_nan=False)
    assert len(encoded) > 100

    assert result["ok"] is True
    assert result["entity"] == "drone"
    assert result["analysis_type"] == "step_response"
    assert result["metric_key"] == "settling_time_s"
    assert result["objective"] == "minimize"
    assert result["total_evaluations"] == 15
    assert result["succeeded_count"] == 15
    assert result["feasible_count"] >= 1
    assert result["best_feasible"] is True
    assert result["best_violation"] == 0.0
    assert result["best_run_id"] is not None
    assert result["best_metric"] is not None and result["best_metric"] < 5.0
    assert 4.0 <= result["best_params"]["kp"] <= 28.0
    assert 1.5 <= result["best_params"]["kd"] <= 16.0

    # Independently verify winning run satisfies hard constraint overshoot_pct <= 15%
    best_rec = store.get_sim_run(result["best_run_id"])
    assert best_rec is not None
    assert best_rec["success"] is True
    verified_sr = dispatch_physics_analysis(
        Path(best_rec["db_path"]),
        "step_response",
        {"entity": "drone", "target_value": 10.0, "axis": "z"},
    )
    assert verified_sr["overshoot_pct"] <= 15.0
    assert verified_sr["settling_time_s"] == pytest.approx(result["best_metric"], rel=1e-6)
    assert verified_sr["abs_steady_state_error"] < 0.25

    # Verify monotonic convergence across generation_history
    gh = result["generation_history"]
    assert len(gh) == 3
    assert [g["generation"] for g in gh] == [0, 1, 2]
    assert [g["eval_count"] for g in gh] == [5, 10, 15]
    for prev, cur in zip(gh, gh[1:]):
        prev_rank = (
            0 if prev["best_feasible"] else 1,
            float(prev["best_violation"]),
            float(prev["best_metric"]) if prev["best_metric"] is not None else float("inf"),
        )
        cur_rank = (
            0 if cur["best_feasible"] else 1,
            float(cur["best_violation"]),
            float(cur["best_metric"]) if cur["best_metric"] is not None else float("inf"),
        )
        assert cur_rank <= prev_rank

    # Spearman sensitivities computed for both optimized parameters
    sens = result["parameter_sensitivity"]
    assert set(sens.keys()) == {"kp", "kd"}
    for pname in ("kp", "kd"):
        assert sens[pname]["n"] >= 3
        assert sens[pname]["spearman_rho"] is not None
        assert -1.0 <= sens[pname]["spearman_rho"] <= 1.0

    # All 15 runs recorded in DurableStore
    recorded = store.list_sim_runs(workspace_id="ws_pid_opt", limit=30)
    assert len(recorded) == 15

    # Render convergence + sensitivity PNG and confirm > 5 KB
    out_png = ws_dir / "artifacts" / "pid_convergence.png"
    ret_path = plot_optimization_convergence(result, out_png, title="PID Altitude Constrained Optimization")
    assert isinstance(ret_path, Path)
    assert ret_path == out_png
    assert out_png.exists()
    raw = out_png.read_bytes()
    assert raw[:8] == PNG_SIGNATURE
    assert len(raw) > 5000


def test_real_elodin_target_value_determinism_and_1d_plot(tmp_path: Path) -> None:
    """Verify exact seeded determinism, target_value tracking, and 1D convergence plot."""
    cfg = WorkbenchConfig()
    runner = ElodinRunner(cfg)

    sim_code = render_simulation_template(
        "projectile_drag",
        {
            "mass": 1.0,
            "v0_x": 18.0,
            "v0_y": 0.0,
            "v0_z": 18.0,
            "z0": 0.5,
            "cd": 0.45,
            "rate_hz": 60.0,
            "duration_s": 4.5,
        },
    )

    ws1 = tmp_path / "run1"
    ws2 = tmp_path / "run2"
    ws1.mkdir()
    ws2.mkdir()
    sim1 = ws1 / "main.py"
    sim2 = ws2 / "main.py"
    sim1.write_text(sim_code, encoding="utf-8")
    sim2.write_text(sim_code, encoding="utf-8")

    common_kwargs = dict(
        entity="projectile",
        parameter_bounds={"cd": [0.1, 1.2]},
        analysis_type="kinematics",
        metric_key="range_at_impact",
        objective="minimize",
        target_value=42.0,
        max_evaluations=8,
        population_size=4,
        seed=123,
        workers=4,
    )

    r1 = run_design_optimization(runner, sim1, ws1, **common_kwargs)
    r2 = run_design_optimization(runner, sim2, ws2, **common_kwargs)

    assert r1["ok"] is True
    assert r1["target_value"] == pytest.approx(42.0)
    assert r1["best_score"] == pytest.approx(abs(r1["best_metric"] - 42.0))
    assert r1["best_score"] < 3.0

    # Exact bit-for-bit determinism given the same seed
    assert r1["best_run_id"] == r2["best_run_id"]
    assert r1["best_params"] == r2["best_params"]
    assert r1["best_metric"] == pytest.approx(r2["best_metric"], abs=1e-12)
    assert [x["params"] for x in r1["runs"]] == [x["params"] for x in r2["runs"]]

    # 1D parameter sensitivity scatter branch in plot_optimization_convergence
    out_png = ws1 / "artifacts" / "projectile_1d_opt.png"
    ret_path = plot_optimization_convergence(r1, out_png, title="Projectile Range Target Tracking")
    assert ret_path == out_png
    assert out_png.exists()
    raw = out_png.read_bytes()
    assert raw[:8] == PNG_SIGNATURE
    assert len(raw) > 5000
