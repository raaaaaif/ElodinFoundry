"""Comprehensive pytest suite for elodin_workbench.analysis using real Elodin v0.21.1 runs."""

from __future__ import annotations

import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from elodin_workbench.analysis import (
    CheckResult,
    VerificationCheck,
    VerificationReport,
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
    ensure_parquet_export,
    list_exported_components,
    load_component_table,
    plot_comparison,
    plot_sweep,
    plot_timeseries,
    plot_trajectory,
    query_telemetry_duckdb,
    scipy_crosscheck,
    summarize_component,
    verify_run,
)
from elodin_workbench.elodin_bridge.runner import allocate_port_pair

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_BIN = REPO_ROOT / ".venv" / "bin" / "python"
if not PYTHON_BIN.exists():
    PYTHON_BIN = Path(sys.executable)

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _run_elodin_sim(script_dir: Path, name: str, code: str) -> Path:
    """Write and run a real headless Elodin simulation into a fresh DB path."""
    sim_path = script_dir / f"{name}.py"
    db_path = script_dir / f"{name}_db"
    sim_path.write_text(code, encoding="utf-8")

    port, _http_port = allocate_port_pair(start=24000, end=28800)
    env = {
        k: v
        for k, v in os.environ.items()
        if not any(tok in k.upper() for tok in ("API_KEY", "SECRET", "TOKEN", "PASSWORD"))
    }
    env["ELODIN_DB_PATH"] = str(db_path)

    proc = subprocess.run(
        [str(PYTHON_BIN), str(sim_path), "run", "--no-s10", f"127.0.0.1:{port}"],
        cwd=str(script_dir),
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Elodin sim '{name}' failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert db_path.exists(), f"Expected Elodin DB directory at {db_path}"
    return db_path


@pytest.fixture(scope="module")
def sim_dbs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Run a small suite of fast, real Elodin v0.21.1 simulations once per test module."""
    base = tmp_path_factory.mktemp("elodin_analysis_sims")

    free_fall_code = """
import os
import elodin as el
import jax.numpy as jnp

w = el.World()
w.spawn(
    el.Body(
        world_pos=el.SpatialTransform(linear=jnp.array([0.0, 0.0, 50.0])),
        world_vel=el.SpatialMotion(
            angular=jnp.array([0.0, 0.0, 2.0]),
            linear=jnp.array([5.0, 0.0, 0.0]),
        ),
        inertia=el.SpatialInertia(mass=2.5, inertia=jnp.array([0.4, 0.5, 0.6])),
    ),
    name="ball",
)

@el.map
def gravity(f: el.Force, inertia: el.Inertia) -> el.Force:
    return f + el.SpatialForce(linear=jnp.array([0.0, 0.0, -9.81 * inertia.mass()]))

sys = el.six_dof(sys=gravity, integrator=el.Integrator.Rk4)
w.run(sys, simulation_rate=100.0, max_ticks=350, interactive=False, db_path=os.environ["ELODIN_DB_PATH"])
"""

    bouncing_code = """
import os
import elodin as el
import jax.numpy as jnp

w = el.World()
w.spawn(
    el.Body(
        world_pos=el.SpatialTransform(linear=jnp.array([0.0, 0.0, 5.0])),
        world_vel=el.SpatialMotion(linear=jnp.array([2.0, 0.0, 0.0])),
        inertia=el.SpatialInertia(mass=1.0),
    ),
    name="bouncer",
)

@el.map
def gravity(f: el.Force, inertia: el.Inertia) -> el.Force:
    return f + el.SpatialForce(linear=jnp.array([0.0, 0.0, -9.81 * inertia.mass()]))

@el.map
def bounce(p: el.WorldPos, v: el.WorldVel) -> el.WorldVel:
    hit = (p.linear()[2] <= 0.0) & (v.linear()[2] < 0.0)
    new_v = jnp.where(hit, v.linear() * jnp.array([1.0, 1.0, -0.75]), v.linear())
    return el.SpatialMotion(angular=v.angular(), linear=new_v)

sys = bounce | el.six_dof(sys=gravity, integrator=el.Integrator.Rk4)
w.run(sys, simulation_rate=100.0, max_ticks=350, interactive=False, db_path=os.environ["ELODIN_DB_PATH"])
"""

    def make_osc_code(c_val: float, rate_hz: float, duration_s: float) -> str:
        ticks = int(round(rate_hz * duration_s))
        return f"""
import os
import elodin as el
import jax.numpy as jnp

w = el.World()
w.spawn(
    el.Body(
        world_pos=el.SpatialTransform(linear=jnp.array([2.0, 0.0, 0.0])),
        world_vel=el.SpatialMotion(linear=jnp.zeros(3)),
        inertia=el.SpatialInertia(mass=2.0),
    ),
    name="oscillator",
)

@el.map
def spring_damper(p: el.WorldPos, v: el.WorldVel, f: el.Force) -> el.Force:
    force = -32.0 * p.linear() - {c_val} * v.linear()
    return f + el.SpatialForce(linear=force)

sys = el.six_dof(sys=spring_damper, integrator=el.Integrator.Rk4)
w.run(sys, simulation_rate={rate_hz}, max_ticks={ticks}, interactive=False, db_path=os.environ["ELODIN_DB_PATH"])
"""

    orbit_code = """
import math
import os
import elodin as el
import jax.numpy as jnp

MU = 3.986004418e14
R_EARTH = 6371000.0
R0 = R_EARTH + 500000.0
V0 = math.sqrt(MU / R0)
INC = math.radians(51.6)

w = el.World()
w.spawn(
    el.Body(
        world_pos=el.SpatialTransform(linear=jnp.array([R0, 0.0, 0.0])),
        world_vel=el.SpatialMotion(linear=jnp.array([0.0, V0 * math.cos(INC), V0 * math.sin(INC)])),
        inertia=el.SpatialInertia(mass=10.0),
    ),
    name="satellite",
)

@el.map
def orbital_gravity(p: el.WorldPos, f: el.Force, inertia: el.Inertia) -> el.Force:
    r_vec = p.linear()
    r = jnp.maximum(jnp.linalg.norm(r_vec), 1.0)
    return f + el.SpatialForce(linear=-MU * inertia.mass() * r_vec / (r ** 3))

sys = el.six_dof(sys=orbital_gravity, integrator=el.Integrator.Rk4)
w.run(sys, simulation_rate=0.2, max_ticks=400, interactive=False, db_path=os.environ["ELODIN_DB_PATH"])
"""

    pd_hover_code = """
import os
import elodin as el
import jax.numpy as jnp

MASS = 1.5
G = 9.81
TARGET_Z = 10.0
KP = 14.0
KD = 8.0
MAX_THRUST = 30.0

w = el.World()
w.spawn(
    el.Body(
        world_pos=el.SpatialTransform(linear=jnp.array([0.0, 0.0, 0.0])),
        world_vel=el.SpatialMotion(linear=jnp.zeros(3)),
        inertia=el.SpatialInertia(mass=MASS),
    ),
    name="drone",
)

@el.map
def hover_pd(p: el.WorldPos, v: el.WorldVel, f: el.Force, inertia: el.Inertia) -> el.Force:
    err = TARGET_Z - p.linear()[2]
    thrust = MASS * G + KP * err - KD * v.linear()[2]
    thrust = jnp.clip(thrust, 0.0, MAX_THRUST)
    net_z = thrust - inertia.mass() * G
    return f + el.SpatialForce(linear=jnp.array([0.0, 0.0, net_z]))

sys = el.six_dof(sys=hover_pd, integrator=el.Integrator.Rk4)
w.run(sys, simulation_rate=100.0, max_ticks=600, interactive=False, db_path=os.environ["ELODIN_DB_PATH"])
"""

    projectile_drag_code = """
import os
import elodin as el
import jax.numpy as jnp

w = el.World()
w.spawn(
    el.Body(
        world_pos=el.SpatialTransform(linear=jnp.array([0.0, 0.0, 1.0])),
        world_vel=el.SpatialMotion(linear=jnp.array([20.0, 0.0, 20.0])),
        inertia=el.SpatialInertia(mass=1.0),
    ),
    name="projectile",
)

@el.map
def forces(v: el.WorldVel, f: el.Force, inertia: el.Inertia) -> el.Force:
    vel = v.linear()
    spd = jnp.linalg.norm(vel)
    drag = -0.5 * 1.225 * 0.47 * 0.0314 * spd * vel
    grav = jnp.array([0.0, 0.0, -9.81 * inertia.mass()])
    return f + el.SpatialForce(linear=grav + drag)

sys = el.six_dof(sys=forces, integrator=el.Integrator.Rk4)
w.run(sys, simulation_rate=100.0, max_ticks=250, interactive=False, db_path=os.environ["ELODIN_DB_PATH"])
"""

    rocket_code = """
import os
import typing as ty
from dataclasses import field
import elodin as el
import jax
import jax.numpy as jnp

DRY_MASS = 12.0
PROP_MASS = 8.0
THRUST_N = 600.0
BURN_TIME_S = 2.0
DT = 0.01

Elapsed = ty.Annotated[jax.Array, el.Component("elapsed_time", el.ComponentType.F64)]
Thrust = ty.Annotated[jax.Array, el.Component("active_thrust", el.ComponentType.F64)]

@el.dataclass
class Prop(el.Archetype):
    elapsed_time: Elapsed = field(default_factory=lambda: jnp.float64(0.0))
    active_thrust: Thrust = field(default_factory=lambda: jnp.float64(THRUST_N))

w = el.World()
w.spawn(
    [
        el.Body(
            world_pos=el.SpatialTransform(linear=jnp.zeros(3)),
            world_vel=el.SpatialMotion(linear=jnp.zeros(3)),
            inertia=el.SpatialInertia(mass=DRY_MASS + PROP_MASS),
        ),
        Prop(),
    ],
    name="rocket",
)

@el.map
def prop_step(t: Elapsed) -> tuple[Elapsed, Thrust, el.Inertia]:
    t_next = t + DT
    burning = t < BURN_TIME_S
    frac = jnp.clip(1.0 - t / BURN_TIME_S, 0.0, 1.0)
    m = DRY_MASS + PROP_MASS * frac
    thr = jnp.where(burning, THRUST_N, 0.0)
    return t_next, thr, el.SpatialInertia(mass=m)

@el.map
def rocket_forces(v: el.WorldVel, thr: Thrust, inertia: el.Inertia, f: el.Force) -> el.Force:
    vel = v.linear()
    spd = jnp.linalg.norm(vel)
    drag = -0.5 * 1.225 * 0.35 * 0.02 * spd * vel
    grav = jnp.array([0.0, 0.0, -9.81 * inertia.mass()])
    return f + el.SpatialForce(linear=grav + jnp.array([0.0, 0.0, thr]) + drag)

sys = prop_step | el.six_dof(sys=rocket_forces, integrator=el.Integrator.Rk4)
w.run(sys, simulation_rate=100.0, max_ticks=400, interactive=False, db_path=os.environ["ELODIN_DB_PATH"])
"""

    return {
        "free_fall": _run_elodin_sim(base, "free_fall", free_fall_code),
        "free_fall_dup": _run_elodin_sim(base, "free_fall_dup", free_fall_code),
        "bouncing": _run_elodin_sim(base, "bouncing", bouncing_code),
        "osc_undamped": _run_elodin_sim(base, "osc_undamped", make_osc_code(0.0, 100.0, 4.0)),
        "osc_damped_fine": _run_elodin_sim(base, "osc_damped_fine", make_osc_code(0.6, 100.0, 8.0)),
        "osc_damped_coarse": _run_elodin_sim(base, "osc_damped_coarse", make_osc_code(0.6, 20.0, 8.0)),
        "orbit": _run_elodin_sim(base, "orbit", orbit_code),
        "pd_hover": _run_elodin_sim(base, "pd_hover", pd_hover_code),
        "projectile_drag": _run_elodin_sim(base, "projectile_drag", projectile_drag_code),
        "rocket": _run_elodin_sim(base, "rocket", rocket_code),
    }


# ---------------------------------------------------------------------------
# 1. Telemetry module tests
# ---------------------------------------------------------------------------


def test_parquet_export_caching_and_list(sim_dbs: dict[str, Path]) -> None:
    db = sim_dbs["free_fall"]
    exp_dir = ensure_parquet_export(db)
    assert exp_dir == (db.parent / f"{db.name}_parquet").resolve()
    pq_file = exp_dir / "ball.world_pos.parquet"
    assert pq_file.exists()
    first_mtime = pq_file.stat().st_mtime

    # Second call should hit cache without rewriting parquet files
    time.sleep(0.05)
    exp_dir_2 = ensure_parquet_export(db)
    assert exp_dir_2 == exp_dir
    assert pq_file.stat().st_mtime == first_mtime

    comps = list_exported_components(db)
    comp_map = {c["component"]: c for c in comps}
    assert "ball.world_pos" in comp_map
    assert "ball.world_vel" in comp_map
    assert "ball.inertia" in comp_map
    assert comp_map["ball.world_pos"]["rows"] == 351
    assert abs(comp_map["ball.world_pos"]["duration_s"] - 3.5) < 1e-6
    assert "ball.world_pos_z" in comp_map["ball.world_pos"]["columns"]


def test_load_component_table_and_case_fallback(sim_dbs: dict[str, Path]) -> None:
    db = sim_dbs["free_fall"]
    tbl = load_component_table(db, "ball.world_pos")
    tbl_ci = load_component_table(db, "BALL.WORLD_POS")

    assert "time_s" in tbl and "time_us" in tbl
    assert tbl["time_s"][0] == pytest.approx(0.0, abs=1e-12)
    assert tbl["time_s"][-1] == pytest.approx(3.5, abs=1e-6)
    assert np.all(np.diff(tbl["time_s"]) > 0.0)
    assert np.allclose(tbl["ball.world_pos_z"], tbl_ci["ball.world_pos_z"])
    # Exact analytical free-fall check at t = 3.5s
    z_expected = 50.0 - 0.5 * 9.81 * (3.5 ** 2)
    assert tbl["ball.world_pos_z"][-1] == pytest.approx(z_expected, abs=1e-6)


def test_summarize_component(sim_dbs: dict[str, Path]) -> None:
    db = sim_dbs["free_fall"]
    summary = summarize_component(db, "ball.world_pos", downsample_points=50)
    assert summary["component"] == "ball.world_pos"
    assert summary["row_count"] == 351
    assert summary["duration_s"] == pytest.approx(3.5, abs=1e-6)

    z_stats = summary["columns"]["ball.world_pos_z"]
    assert z_stats["initial"] == pytest.approx(50.0, abs=1e-9)
    assert z_stats["max"] == pytest.approx(50.0, abs=1e-9)
    assert z_stats["argmin_t"] == pytest.approx(3.5, abs=1e-6)
    assert z_stats["argmax_t"] == pytest.approx(0.0, abs=1e-9)
    assert z_stats["has_nan"] is False
    assert z_stats["has_inf"] is False

    ds = summary["downsampled"]
    assert ds is not None
    assert len(ds["t"]) == 50
    assert ds["t"][0] == pytest.approx(0.0)
    assert ds["t"][-1] == pytest.approx(3.5, abs=1e-6)


def test_query_telemetry_duckdb_and_security(sim_dbs: dict[str, Path]) -> None:
    db = sim_dbs["free_fall"]
    exp_dir = ensure_parquet_export(db)

    # Sanitized view name + truncation enforcement
    res = query_telemetry_duckdb(
        db,
        'SELECT time_s, "ball.world_pos_x", "ball.world_pos_z" FROM ball_world_pos ORDER BY time_s ASC',
        max_rows=5,
    )
    assert res["columns"] == ["time_s", "ball.world_pos_x", "ball.world_pos_z"]
    assert res["row_count"] == 5
    assert res["truncated"] is True
    assert "ball_world_pos" in res["available_tables"]
    assert res["rows"][0][2] == pytest.approx(50.0)

    # Quoted dotted view name
    res_q = query_telemetry_duckdb(
        db,
        'SELECT COUNT(*) AS n, MAX("ball.world_pos_x") AS max_x FROM "ball.world_pos"',
        max_rows=10,
    )
    assert res_q["truncated"] is False
    assert res_q["rows"][0][0] == 351
    assert res_q["rows"][0][1] == pytest.approx(17.5, abs=1e-6)

    # Allowed read_parquet inside export_dir works
    inside_pq = exp_dir / "ball.world_pos.parquet"
    res_in = query_telemetry_duckdb(
        db,
        f"SELECT COUNT(*) FROM read_parquet('{inside_pq}')",
    )
    assert res_in["rows"][0][0] == 351

    # Forbidden DDL / mutating / exfiltration queries MUST be rejected
    bad_queries = [
        "DROP TABLE ball_world_pos",
        "DELETE FROM ball_world_pos",
        "COPY ball_world_pos TO '/tmp/leak.csv'",
        "ATTACH '/tmp/evil.db' AS evil",
        "SELECT * FROM read_csv('/etc/passwd')",
        "SELECT * FROM read_parquet('/etc/passwd')",
        "SELECT * FROM read_parquet('../outside.parquet')",
        "SELECT 1; DROP TABLE ball_world_pos",
        "PRAGMA version",
    ]
    for bad_sql in bad_queries:
        with pytest.raises(ValueError):
            query_telemetry_duckdb(db, bad_sql)


# ---------------------------------------------------------------------------
# 2. Physics analysis module tests
# ---------------------------------------------------------------------------


def test_analyze_kinematics_free_fall_bounce_and_step(sim_dbs: dict[str, Path]) -> None:
    # Free-fall exact ground crossing & horizontal range
    kin = analyze_kinematics(sim_dbs["free_fall"], entity="ball")
    t_hit_analytic = math.sqrt(2.0 * 50.0 / 9.81)
    assert kin["first_ground_crossing_t"] == pytest.approx(t_hit_analytic, abs=2e-3)
    assert kin["flight_time"] == pytest.approx(t_hit_analytic, abs=2e-3)
    assert kin["range_at_impact"] == pytest.approx(5.0 * t_hit_analytic, abs=2e-2)
    assert kin["apogee_z"] == pytest.approx(50.0, abs=1e-6)
    assert kin["speed"]["max"] > kin["speed"]["initial"]

    # Bouncing ball detects ground crossings and bounce peaks
    kin_b = analyze_kinematics(sim_dbs["bouncing"], entity="bouncer")
    assert len(kin_b["ground_crossings"]) >= 2
    assert kin_b["bounce_count"] >= 1
    # First bounce height should be approx e^2 * h0 = 0.75^2 * 5.0 = 2.8125 m
    assert kin_b["bounce_peaks"][0]["z"] == pytest.approx(0.75 ** 2 * 5.0, abs=0.25)

    # PD altitude hover step-response metrics
    kin_pd = analyze_kinematics(sim_dbs["pd_hover"], entity="drone", target_value=10.0, axis="z")
    sr = kin_pd["step_response"]
    assert sr["final_value"] == pytest.approx(10.0, abs=0.05)
    assert sr["abs_steady_state_error"] < 0.05
    assert sr["rise_time_10_90_s"] is not None and 0.1 < sr["rise_time_10_90_s"] < 3.0
    assert sr["settling_time_s"] is not None and sr["settling_time_s"] < 5.0
    assert sr["overshoot_pct"] >= 0.0


def test_analyze_conservation_gravity_spring_and_orbit(sim_dbs: dict[str, Path]) -> None:
    # 1. Free-fall + spinning body (linear + rotational KE + m*g*z) with auto-read mass=2.5
    cons_ff = analyze_conservation(sim_dbs["free_fall"], entity="ball", gravity_g=9.81)
    assert cons_ff["mass"] == pytest.approx(2.5)
    assert cons_ff["mass_source"] == "inertia_component"
    # Initial energy = 0.5*2.5*25 + 0.5*0.6*4 + 2.5*9.81*50 = 31.25 + 1.2 + 1226.25 = 1258.7 J
    assert cons_ff["initial_energy"] == pytest.approx(1258.7, abs=1e-6)
    assert cons_ff["max_ke_rot"] == pytest.approx(1.2, abs=1e-6)
    assert cons_ff["rel_drift_pct"] < 1e-6
    assert cons_ff["quat_norm_max_error"] < 1e-10

    # 2. Undamped harmonic oscillator (0.5*m*v^2 + 0.5*k*x^2)
    cons_osc = analyze_conservation(sim_dbs["osc_undamped"], entity="oscillator", spring_k=32.0)
    assert cons_osc["mass"] == pytest.approx(2.0)
    # E0 = 0.5 * 32 * 2^2 = 64.0 J
    assert cons_osc["initial_energy"] == pytest.approx(64.0, abs=1e-6)
    assert cons_osc["rel_drift_pct"] < 1e-4

    # 3. Circular LEO orbit (central gravity energy + angular momentum L)
    cons_orb = analyze_conservation(sim_dbs["orbit"], entity="satellite", central_mu=3.986004418e14)
    assert cons_orb["mass"] == pytest.approx(10.0)
    assert cons_orb["rel_drift_pct"] < 1e-4
    assert "angular_momentum" in cons_orb
    assert cons_orb["angular_momentum"]["rel_drift_pct"] < 1e-4


def test_analyze_orbital(sim_dbs: dict[str, Path]) -> None:
    orb = analyze_orbital(sim_dbs["orbit"], entity="satellite")
    r0 = 6371000.0 + 500000.0
    t_kepler = 2.0 * math.pi * math.sqrt((r0 ** 3) / 3.986004418e14)

    assert orb["is_bound"] is True
    assert orb["is_circular"] is True
    assert orb["is_impacting"] is False
    assert orb["orbit_regime"] == "circular"
    assert orb["eccentricity"] < 1e-5
    assert orb["semi_major_axis_m"] == pytest.approx(r0, rel=1e-5)
    assert orb["periapsis_altitude_m"] == pytest.approx(500000.0, abs=500.0)
    assert orb["apoapsis_altitude_m"] == pytest.approx(500000.0, abs=500.0)
    assert orb["orbital_period_s"] == pytest.approx(t_kepler, rel=1e-5)
    assert orb["inclination_deg"] == pytest.approx(51.6, abs=1e-4)
    assert orb["energy_rel_drift_pct"] < 1e-4
    assert orb["angular_momentum_rel_drift_pct"] < 1e-4


def test_analyze_spectrum_damped_oscillator(sim_dbs: dict[str, Path]) -> None:
    spec = analyze_spectrum(sim_dbs["osc_damped_fine"], component="oscillator.world_pos", column="x")
    wn = math.sqrt(32.0 / 2.0)  # 4.0 rad/s
    zeta_true = 0.6 / (2.0 * math.sqrt(32.0 * 2.0))  # 0.0375
    wd = wn * math.sqrt(1.0 - zeta_true ** 2)
    fd_true = wd / (2.0 * math.pi)

    assert spec["dominant_freq_hz"] == pytest.approx(fd_true, rel=0.03)
    assert spec["estimated_period_s"] == pytest.approx(1.0 / fd_true, rel=0.03)
    assert len(spec["peaks"]) >= 1
    assert spec["damping"]["available"] is True
    assert spec["damping"]["damping_ratio"] == pytest.approx(zeta_true, rel=0.08)


def test_compare_runs_and_convergence(sim_dbs: dict[str, Path]) -> None:
    # Identical runs compare with ~0 difference
    cmp_same = compare_runs(
        {"run1": sim_dbs["free_fall"], "run2": sim_dbs["free_fall_dup"]},
        entity="ball",
        component="world_pos",
        columns=["x", "y", "z"],
    )
    pair = cmp_same["pairwise"]["run1__vs__run2"]
    assert pair["l2_rmse"] == pytest.approx(0.0, abs=1e-12)
    assert pair["linf_max_dev"] == pytest.approx(0.0, abs=1e-12)

    # Coarse vs fine damped oscillator convergence check
    conv = check_convergence(
        sim_dbs["osc_damped_coarse"],
        sim_dbs["osc_damped_fine"],
        entity="oscillator",
        component="world_pos",
    )
    assert conv["coarse_dt"] == pytest.approx(0.05, abs=1e-6)
    assert conv["fine_dt"] == pytest.approx(0.01, abs=1e-6)
    assert conv["dt_ratio"] == pytest.approx(5.0, rel=1e-3)
    assert conv["rmse"] < 1e-2
    assert conv["rel_err"] < 1e-2


def test_scipy_crosscheck_all_canonical_cases(sim_dbs: dict[str, Path]) -> None:
    r_ff = scipy_crosscheck("free_fall", {"gravity": 9.81, "tolerance": 1e-5}, sim_dbs["free_fall"], "ball")
    assert r_ff["passed_tolerance"] is True
    assert r_ff["max_pos_error"] < 1e-6

    r_osc = scipy_crosscheck(
        "damped_oscillator",
        {"mass": 2.0, "k": 32.0, "c": 0.6, "tolerance": 1e-4},
        sim_dbs["osc_damped_fine"],
        "oscillator",
    )
    assert r_osc["passed_tolerance"] is True
    assert r_osc["max_pos_error"] < 1e-4

    r_orb = scipy_crosscheck(
        "two_body_orbit",
        {"central_mu": 3.986004418e14, "tolerance": 5.0},
        sim_dbs["orbit"],
        "satellite",
    )
    assert r_orb["passed_tolerance"] is True
    assert r_orb["rel_pos_error"] < 1e-6

    r_pd = scipy_crosscheck(
        "pd_altitude_hold",
        {
            "mass": 1.5,
            "target_z": 10.0,
            "kp": 14.0,
            "kd": 8.0,
            "max_thrust": 30.0,
            "gravity": 9.81,
            "tolerance": 1e-2,
        },
        sim_dbs["pd_hover"],
        "drone",
    )
    assert r_pd["passed_tolerance"] is True
    assert r_pd["max_pos_error"] < 1e-2

    r_drag = scipy_crosscheck(
        "projectile_drag",
        {"mass": 1.0, "gravity": 9.81, "cd": 0.47, "area": 0.0314, "rho": 1.225, "tolerance": 1e-3},
        sim_dbs["projectile_drag"],
        "projectile",
    )
    assert r_drag["passed_tolerance"] is True
    assert r_drag["max_pos_error"] < 1e-3

    r_rkt = scipy_crosscheck(
        "rocket_vertical",
        {
            "dry_mass": 12.0,
            "prop_mass": 8.0,
            "thrust_n": 600.0,
            "burn_time_s": 2.0,
            "cd": 0.35,
            "area": 0.02,
            "rho": 1.225,
            "gravity": 9.81,
            "tolerance": 1.5,
        },
        sim_dbs["rocket"],
        "rocket",
    )
    assert r_rkt["passed_tolerance"] is True
    assert r_rkt["rel_pos_error"] < 0.02


def test_analyze_sweep_stats_sensitivity_and_pareto() -> None:
    runs = [
        {"run_id": "r0", "params": {"kp": 5.0, "kd": 2.0}, "metrics": {"settling_s": 4.2, "energy_j": 12.0}},
        {"run_id": "r1", "params": {"kp": 10.0, "kd": 4.0}, "metrics": {"settling_s": 2.8, "energy_j": 18.0}},
        {"run_id": "r2", "params": {"kp": 15.0, "kd": 6.0}, "metrics": {"settling_s": 1.9, "energy_j": 25.0}},
        {"run_id": "r3", "params": {"kp": 20.0, "kd": 8.0}, "metrics": {"settling_s": 1.4, "energy_j": 40.0}},
        {"run_id": "r4", "params": {"kp": 12.0, "kd": 3.0}, "metrics": {"settling_s": 3.5, "energy_j": 30.0}},  # dominated
        {"run_id": "r_bad", "params": {"kp": 99.0, "kd": 0.0}, "metrics": {"settling_s": float("nan"), "energy_j": 1.0}},
    ]
    sw = analyze_sweep(
        runs,
        metric_key="settling_s",
        objective="minimize",
        secondary_metric_key="energy_j",
        secondary_objective="minimize",
    )
    assert sw["count"] == 6
    assert sw["valid_count"] == 5
    assert sw["best_run_id"] == "r3"
    assert sw["worst_run_id"] == "r0"
    assert sw["stats"]["min"] == pytest.approx(1.4)
    assert sw["stats"]["max"] == pytest.approx(4.2)
    assert sw["sensitivity"]["kp"]["spearman_rho"] < -0.7
    pareto_ids = {item["run_id"] for item in sw["pareto_frontier"]}
    assert pareto_ids == {"r0", "r1", "r2", "r3"}
    assert "r4" not in pareto_ids


def test_dispatch_physics_analysis(sim_dbs: dict[str, Path]) -> None:
    fin = dispatch_physics_analysis(sim_dbs["free_fall"], "finiteness", {})
    assert fin["passed"] is True

    orb = dispatch_physics_analysis(sim_dbs["orbit"], "orbital", {"entity": "satellite"})
    assert orb["is_circular"] is True

    kin = dispatch_physics_analysis(sim_dbs["free_fall"], "kinematics", {"entity": "ball"})
    assert kin["apogee_z"] == pytest.approx(50.0)

    cons = dispatch_physics_analysis(
        sim_dbs["free_fall"], "conservation", {"entity": "ball", "gravity_g": 9.81}
    )
    assert cons["rel_drift_pct"] < 1e-5

    spec = dispatch_physics_analysis(
        sim_dbs["osc_damped_fine"], "spectrum", {"component": "oscillator.world_pos", "column": "x"}
    )
    assert spec["dominant_freq_hz"] > 0.5

    conv = dispatch_physics_analysis(
        sim_dbs["osc_damped_coarse"],
        "convergence",
        {"fine_db": sim_dbs["osc_damped_fine"], "entity": "oscillator"},
    )
    assert conv["rmse"] < 1e-2

    cmp_res = dispatch_physics_analysis(
        sim_dbs["free_fall"],
        "compare_runs",
        {"other_db": sim_dbs["free_fall_dup"], "entity": "ball"},
    )
    assert cmp_res["pairwise"]["primary__vs__other"]["l2_rmse"] == pytest.approx(0.0, abs=1e-12)

    xc = dispatch_physics_analysis(
        sim_dbs["free_fall"],
        "scipy_crosscheck",
        {"case_type": "free_fall", "entity": "ball", "ode_params": {"gravity": 9.81, "tolerance": 1e-5}},
    )
    assert xc["passed_tolerance"] is True

    with pytest.raises(ValueError):
        dispatch_physics_analysis(sim_dbs["free_fall"], "nonexistent_mode", {})


# ---------------------------------------------------------------------------
# 3. Verifier engine tests (passing AND deliberately failing)
# ---------------------------------------------------------------------------


def test_verifier_passing_suite_and_evidence_hash(sim_dbs: dict[str, Path]) -> None:
    checks = [
        VerificationCheck(
            name="ball_components_present",
            check_type="component_exists",
            params={"components": ["ball.world_pos", "ball.world_vel", "ball.inertia"]},
        ),
        VerificationCheck(
            name="enough_ticks",
            check_type="min_ticks",
            params={"min_ticks": 350},
        ),
        VerificationCheck(
            name="x_range",
            check_type="range_bound",
            params={"component": "ball.world_pos", "column": "x", "min": 0.0, "max": 20.0},
        ),
        VerificationCheck(
            name="final_x_exact",
            check_type="final_value_tol",
            params={"component": "ball.world_pos", "column": "x", "expected": 17.5, "tol": 1e-4},
        ),
        VerificationCheck(
            name="energy_conserved",
            check_type="energy_drift_max",
            params={"entity": "ball", "gravity_g": 9.81, "max_rel_drift_pct": 1e-4},
        ),
        VerificationCheck(
            name="quat_unit_norm",
            check_type="quat_norm_tol",
            params={"entity": "ball", "tol": 1e-9},
        ),
        VerificationCheck(
            name="scipy_free_fall",
            check_type="analytic_compare",
            params={"case_type": "free_fall", "entity": "ball", "gravity": 9.81, "tol": 1e-5},
        ),
        VerificationCheck(
            name="closed_form_z",
            check_type="analytic_compare",
            params={"component": "ball.world_pos", "column": "z", "formula": "free_fall_z", "gravity": 9.81, "tol": 1e-5},
        ),
        VerificationCheck(
            name="reproducible_run",
            check_type="reproducibility",
            params={"other_db_path": str(sim_dbs["free_fall_dup"]), "tol": 1e-12},
        ),
    ]
    report = verify_run(
        sim_dbs["free_fall"],
        checks=checks,
        assumptions=["Uniform gravity g=9.81 m/s^2", "Vacuum (no drag)"],
    )
    assert isinstance(report, VerificationReport)
    assert report.passed is True
    # Auto finiteness prepended -> 1 + 9 = 10 checks
    assert report.total_checks == 10
    assert report.passed_checks == 10
    assert report.failed_checks == 0
    assert report.checks[0].name == "auto_finiteness"
    assert report.checks[0].passed is True
    assert len(report.evidence_hash) == 64

    # Repeated call produces identical deterministic evidence hash
    report_2 = verify_run(
        sim_dbs["free_fall"],
        checks=checks,
        assumptions=["Uniform gravity g=9.81 m/s^2", "Vacuum (no drag)"],
    )
    assert report_2.evidence_hash == report.evidence_hash

    # Orbital + step_response passing checks
    orb_rep = verify_run(
        sim_dbs["orbit"],
        checks=[
            {"name": "circular_ecc", "check_type": "orbital_eccentricity_max", "params": {"entity": "satellite", "max_eccentricity": 1e-4}},
            {"name": "orbital_energy", "check_type": "energy_drift_max", "params": {"entity": "satellite", "central_mu": 3.986004418e14, "max_rel_drift_pct": 1e-3}},
        ],
    )
    assert orb_rep.passed is True

    pd_rep = verify_run(
        sim_dbs["pd_hover"],
        checks=[
            {
                "name": "hover_step",
                "check_type": "step_response",
                "params": {
                    "entity": "drone",
                    "target_value": 10.0,
                    "axis": "z",
                    "max_overshoot_pct": 30.0,
                    "max_settling_time_s": 5.0,
                    "max_steady_state_error": 0.1,
                },
            }
        ],
    )
    assert pd_rep.passed is True


def test_verifier_deliberately_failing_checks(sim_dbs: dict[str, Path], tmp_path: Path) -> None:
    bad_checks = [
        {"name": "missing_comp", "check_type": "component_exists", "params": {"component": "nonexistent.comp"}},
        {"name": "impossible_ticks", "check_type": "min_ticks", "params": {"min_ticks": 999999}},
        {"name": "violated_range", "check_type": "range_bound", "params": {"component": "ball.world_pos", "column": "z", "min": 10.0, "max": 60.0}},
        {"name": "wrong_final", "check_type": "final_value_tol", "params": {"component": "ball.world_pos", "column": "x", "expected": 999.0, "tol": 1e-3}},
        {"name": "wrong_gravity_energy", "check_type": "energy_drift_max", "params": {"entity": "ball", "gravity_g": 1.62, "max_rel_drift_pct": 0.01}},
        {"name": "wrong_gravity_ode", "check_type": "analytic_compare", "params": {"case_type": "free_fall", "entity": "ball", "gravity": 1.62, "tol": 1e-2}},
        {"name": "impossible_repro", "check_type": "reproducibility", "params": {"other_db_path": str(sim_dbs["bouncing"]), "tol": 1e-9}},
    ]
    report = verify_run(sim_dbs["free_fall"], checks=bad_checks)
    assert report.passed is False
    # auto_finiteness passes (1), all 7 deliberately bad checks fail (7)
    assert report.passed_checks == 1
    assert report.failed_checks == 7
    by_name = {c.name: c for c in report.checks}
    assert by_name["auto_finiteness"].passed is True
    for name in (
        "missing_comp",
        "impossible_ticks",
        "violated_range",
        "wrong_final",
        "wrong_gravity_energy",
        "wrong_gravity_ode",
        "impossible_repro",
    ):
        assert by_name[name].passed is False

    # Same-schema different-physics reproducibility check must also fail
    repro_val_fail = verify_run(
        sim_dbs["osc_undamped"],
        checks=[
            {
                "name": "diff_damping_repro",
                "check_type": "reproducibility",
                "params": {"other_db_path": str(sim_dbs["osc_damped_fine"]), "entity": "oscillator", "tol": 1e-6},
            }
        ],
    )
    assert repro_val_fail.passed is False
    assert repro_val_fail.checks[1].passed is False

    # Tight step_response overshoot/settling constraint must fail
    step_fail = verify_run(
        sim_dbs["pd_hover"],
        checks=[
            {
                "name": "impossible_step",
                "check_type": "step_response",
                "params": {"entity": "drone", "target_value": 10.0, "axis": "z", "max_settling_time_s": 0.1},
            }
        ],
    )
    assert step_fail.passed is False
    assert step_fail.checks[1].passed is False

    # Verify auto_finiteness catches NaN inside telemetry
    fake_db = tmp_path / "nan_db"
    fake_db.mkdir()
    fake_exp = tmp_path / "nan_export"
    fake_exp.mkdir()
    pq.write_table(
        pa.table(
            {
                "time_us": [0, 10000, 20000],
                "test.world_pos_z": [1.0, float("nan"), 3.0],
            }
        ),
        fake_exp / "test.world_pos.parquet",
    )
    nan_report = verify_run(fake_db, checks=[], export_dir=fake_exp)
    assert nan_report.passed is False
    assert nan_report.checks[0].name == "auto_finiteness"
    assert nan_report.checks[0].passed is False


def test_verifier_flat_params_and_min_ticks_zero_indexed(sim_dbs: dict[str, Path]) -> None:
    # Flat parameters (model_validator lifting) + 0-indexed row-count tolerance
    # free_fall runs max_ticks=350 -> tick 0..350 (351 rows)
    rep_pass = verify_run(
        sim_dbs["free_fall"],
        checks=[
            {"name": "flat_range", "check_type": "range_bound", "component": "ball.world_pos", "column": "x", "min": 0.0, "max": 20.0},
            {"name": "ticks_350", "check_type": "min_ticks", "min_ticks": 350},
            {"name": "ticks_351", "check_type": "min_ticks", "min_ticks": 351},
        ],
    )
    assert rep_pass.passed is True
    assert rep_pass.total_checks == 4

    rep_fail = verify_run(
        sim_dbs["free_fall"],
        checks=[{"name": "ticks_352", "check_type": "min_ticks", "min_ticks": 352}],
    )
    assert rep_fail.passed is False
    assert rep_fail.checks[1].passed is False


# ---------------------------------------------------------------------------
# 4. Plotting module tests
# ---------------------------------------------------------------------------


def _assert_valid_png(path: Path, meta: dict) -> None:
    assert path.exists()
    data = path.read_bytes()
    assert len(data) > 5000
    assert data[:8] == PNG_SIGNATURE
    assert meta["size_bytes"] == len(data)
    assert meta["width_px"] > 400
    assert meta["height_px"] > 300


def test_plotting_all_renderers(sim_dbs: dict[str, Path], tmp_path: Path) -> None:
    p_ts = tmp_path / "timeseries.png"
    m_ts = plot_timeseries(
        sim_dbs["free_fall"],
        components=["ball.world_pos", "ball.world_vel"],
        out_path=p_ts,
        title="Free Fall Kinematics",
    )
    _assert_valid_png(p_ts, m_ts)

    p_3d = tmp_path / "traj_3d.png"
    m_3d = plot_trajectory(sim_dbs["orbit"], entities=["satellite"], out_path=p_3d, mode="3d", title="LEO 3D Orbit")
    _assert_valid_png(p_3d, m_3d)

    p_2d = tmp_path / "traj_xz.png"
    m_2d = plot_trajectory(sim_dbs["bouncing"], entities=["bouncer"], out_path=p_2d, mode="xz", title="Bounce XZ")
    _assert_valid_png(p_2d, m_2d)

    p_cmp = tmp_path / "comparison.png"
    m_cmp = plot_comparison(
        {"fine_100hz": sim_dbs["osc_damped_fine"], "coarse_20hz": sim_dbs["osc_damped_coarse"]},
        component="oscillator.world_pos",
        column="x",
        out_path=p_cmp,
        title="Timestep Convergence",
    )
    _assert_valid_png(p_cmp, m_cmp)

    p_sw = tmp_path / "sweep.png"
    m_sw = plot_sweep(
        [
            {"run_id": "r0", "params": {"kp": 5.0}, "metrics": {"settling_s": 4.2}},
            {"run_id": "r1", "params": {"kp": 10.0}, "metrics": {"settling_s": 2.8}},
            {"run_id": "r2", "params": {"kp": 15.0}, "metrics": {"settling_s": 1.9}},
            {"run_id": "r3", "params": {"kp": 20.0}, "metrics": {"settling_s": 1.4}},
        ],
        x_param="kp",
        y_metric="settling_s",
        out_path=p_sw,
        title="PID Gain Sweep",
    )
    _assert_valid_png(p_sw, m_sw)


# ---------------------------------------------------------------------------
# 5. V4 Advanced Physics, Estimation, Angular Momentum & Monte Carlo Tests
# ---------------------------------------------------------------------------


def test_asymmetric_rigid_body_dzhanibekov_conservation_and_verifier(tmp_path: Path) -> None:
    """Real Elodin torque-free asymmetric rigid body (Dzhanibekov effect) conserves L_world and KE_rot."""
    dz_code = """
import os
import elodin as el
import jax.numpy as jnp

w = el.World()
axis = jnp.array([1.0, 0.5, -0.3])
axis = axis / jnp.linalg.norm(axis)
w.spawn(
    el.Body(
        world_pos=el.SpatialTransform(
            angular=el.Quaternion.from_axis_angle(axis, 0.7),
            linear=jnp.zeros(3),
        ),
        world_vel=el.SpatialMotion(angular=jnp.array([0.05, 5.0, 0.05]), linear=jnp.zeros(3)),
        inertia=el.SpatialInertia(mass=3.0, inertia=jnp.array([1.0, 2.5, 3.0])),
    ),
    name="wingnut",
)

@el.map
def torque_free(f: el.Force) -> el.Force:
    return f

sys = el.six_dof(sys=torque_free, integrator=el.Integrator.Rk4)
w.run(sys, simulation_rate=200.0, max_ticks=600, interactive=False, db_path=os.environ["ELODIN_DB_PATH"])
"""
    db = _run_elodin_sim(tmp_path, "dzhanibekov", dz_code)
    cons = analyze_conservation(db, entity="wingnut")

    assert cons["mass"] == pytest.approx(3.0)
    assert cons["rotational_ke"]["initial"] > 20.0
    assert cons["rotational_ke"]["rel_drift_pct"] < 1e-4
    assert cons["angular_momentum_max_rel_drift_pct"] is not None
    assert cons["angular_momentum_max_rel_drift_pct"] < 1e-4
    assert cons["spin_angular_momentum"]["mag_rel_drift_pct"] < 1e-4
    assert cons["quat_norm_max_error"] < 1e-9

    # Verifier check_type="angular_momentum_drift_max" passes on torque-free body
    rep_ok = verify_run(
        db,
        checks=[
            {
                "name": "spin_L_conserved",
                "check_type": "angular_momentum_drift_max",
                "params": {"entity": "wingnut", "max_rel_drift_pct": 0.01},
            },
            {
                "name": "rot_energy_conserved",
                "check_type": "energy_drift_max",
                "params": {"entity": "wingnut", "max_rel_drift_pct": 0.01},
            },
        ],
    )
    assert rep_ok.passed is True

    # Deliberately impossible threshold fails cleanly
    rep_fail = verify_run(
        db,
        checks=[
            {
                "name": "impossible_L",
                "check_type": "angular_momentum_drift_max",
                "params": {"entity": "wingnut", "max_rel_drift_pct": 1e-12},
            }
        ],
    )
    assert rep_fail.passed is False
    assert rep_fail.checks[1].passed is False


def test_estimation_error_and_verifier_real_elodin(tmp_path: Path) -> None:
    """Real Elodin noisy sensor + 1D Kalman/alpha-beta filter achieves clear RMSE reduction."""
    from elodin_workbench.analysis.physics import analyze_estimation_error

    kf_code = """
import os
import typing as ty
from dataclasses import field
import elodin as el
import jax
import jax.numpy as jnp

DT = 0.02
NOISE_AMP = 1.2

StepIdx = ty.Annotated[jax.Array, el.Component("step_idx", el.ComponentType.F64)]
NoisyPos = ty.Annotated[jax.Array, el.Component("noisy_pos", el.ComponentType(el.PrimitiveType.F64, (3,)), metadata={"element_names": "x,y,z"})]
EstPos = ty.Annotated[jax.Array, el.Component("est_pos", el.ComponentType(el.PrimitiveType.F64, (3,)), metadata={"element_names": "x,y,z"})]
EstVel = ty.Annotated[jax.Array, el.Component("est_vel", el.ComponentType(el.PrimitiveType.F64, (3,)), metadata={"element_names": "x,y,z"})]

@el.dataclass
class EstimatorState(el.Archetype):
    step_idx: StepIdx = field(default_factory=lambda: jnp.float64(0.0))
    noisy_pos: NoisyPos = field(default_factory=lambda: jnp.zeros(3))
    est_pos: EstPos = field(default_factory=lambda: jnp.zeros(3))
    est_vel: EstVel = field(default_factory=lambda: jnp.array([2.0, 0.0, 0.0]))

w = el.World()
w.spawn(
    [
        el.Body(
            world_pos=el.SpatialTransform(linear=jnp.zeros(3)),
            world_vel=el.SpatialMotion(linear=jnp.array([2.0, 0.0, 0.0])),
            inertia=el.SpatialInertia(mass=1.0),
        ),
        EstimatorState(),
    ],
    name="tracker",
)

@el.map
def zero_force(f: el.Force) -> el.Force:
    return f

@el.map
def filter_step(p: el.WorldPos, k: StepIdx, ep: EstPos, ev: EstVel) -> tuple[StepIdx, NoisyPos, EstPos, EstVel]:
    k_next = k + 1.0
    # Deterministic high-frequency pseudo-noise (zero-mean sinusoids)
    noise = NOISE_AMP * jnp.array([
        jnp.sin(13.7 * k_next) + 0.6 * jnp.cos(29.3 * k_next),
        jnp.cos(17.1 * k_next),
        jnp.sin(23.9 * k_next),
    ])
    meas = p.linear() + noise
    pred_p = ep + ev * DT
    resid = meas - pred_p
    # Steady-state alpha-beta Kalman gains (strong noise rejection)
    alpha = 0.08
    beta = 0.004
    new_ep = pred_p + alpha * resid
    new_ev = ev + (beta / DT) * resid
    return k_next, meas, new_ep, new_ev

sys = el.six_dof(sys=zero_force, integrator=el.Integrator.Rk4) | filter_step
w.run(sys, simulation_rate=50.0, max_ticks=300, interactive=False, db_path=os.environ["ELODIN_DB_PATH"])
"""
    db = _run_elodin_sim(tmp_path, "kalman_tracker", kf_code)
    est = analyze_estimation_error(
        db,
        truth_component="tracker.world_pos",
        estimate_component="tracker.est_pos",
        measurement_component="tracker.noisy_pos",
    )
    assert est["columns"] == ["x", "y", "z"]
    assert est["raw_rmse"] > 1.0
    assert est["est_rmse"] < est["raw_rmse"]
    assert est["rmse_reduction_factor"] > 2.0
    assert est["rmse_improvement_pct"] > 50.0

    # Also test via dispatch_physics_analysis
    est_d = dispatch_physics_analysis(
        db,
        "estimation_error",
        {
            "truth_component": "tracker.world_pos",
            "estimate_component": "tracker.est_pos",
            "measurement_component": "tracker.noisy_pos",
        },
    )
    assert est_d["rmse_reduction_factor"] == pytest.approx(est["rmse_reduction_factor"])

    # Verifier check_type="estimation_rmse_improvement" passes and catches impossible factor
    rep_ok = verify_run(
        db,
        checks=[
            {
                "name": "kf_noise_reduction",
                "check_type": "estimation_rmse_improvement",
                "params": {
                    "truth_component": "tracker.world_pos",
                    "estimate_component": "tracker.est_pos",
                    "measurement_component": "tracker.noisy_pos",
                    "min_factor": 2.0,
                    "max_est_rmse": 0.8,
                },
            }
        ],
    )
    assert rep_ok.passed is True

    rep_fail = verify_run(
        db,
        checks=[
            {
                "name": "impossible_kf",
                "check_type": "estimation_rmse_improvement",
                "params": {
                    "truth_component": "tracker.world_pos",
                    "estimate_component": "tracker.est_pos",
                    "measurement_component": "tracker.noisy_pos",
                    "min_factor": 500.0,
                },
            }
        ],
    )
    assert rep_fail.passed is False
    assert rep_fail.checks[1].passed is False


def test_step_response_dispatch_and_ergonomic_verifier_aliases(sim_dbs: dict[str, Path]) -> None:
    sr = dispatch_physics_analysis(
        sim_dbs["pd_hover"],
        "step_response",
        {"entity": "drone", "target_value": 10.0, "axis": "z"},
    )
    assert sr["final_value"] == pytest.approx(10.0, abs=0.05)
    assert sr["rise_time_10_90_s"] is not None
    assert sr["settling_time_s"] is not None
    assert sr["overshoot_pct"] >= 0.0

    # Ergonomic aliases (type, entity_name, lower, upper, tolerance, max_error) work without weakening checks
    rep_ok = verify_run(
        sim_dbs["free_fall"],
        checks=[
            {
                "name": "alias_range",
                "type": "range_bound",
                "component": "ball.world_pos",
                "column": "x",
                "lower": 0.0,
                "upper": 20.0,
            },
            {
                "name": "alias_final",
                "type": "final_value_tol",
                "component": "ball.world_pos",
                "column": "x",
                "expected": 17.5,
                "max_error": 1e-4,
            },
            {
                "name": "alias_quat",
                "type": "quat_norm_tol",
                "entity_name": "ball",
                "tolerance": 1e-9,
            },
        ],
    )
    assert rep_ok.passed is True

    # Ensure aliases still strictly enforce bounds!
    rep_bad = verify_run(
        sim_dbs["free_fall"],
        checks=[
            {
                "name": "alias_bad_range",
                "type": "range_bound",
                "component": "ball.world_pos",
                "column": "x",
                "lower": 5.0,
                "upper": 10.0,
            }
        ],
    )
    assert rep_bad.passed is False


def test_monte_carlo_dispersion_analyzer_and_plot(tmp_path: Path) -> None:
    from elodin_workbench.analysis.physics import analyze_monte_carlo_dispersion
    from elodin_workbench.analysis.plotting import plot_monte_carlo

    runs = [
        {"run_id": f"mc_{i}", "success": True, "params": {"v0": 20.0 + i, "cd": 0.4 + 0.01 * i}, "metrics": {"max_z": 18.0 + 1.8 * i}}
        for i in range(10)
    ]
    mc = analyze_monte_carlo_dispersion(runs, metric_key="max_z", target_value=26.0, pass_min=20.0, pass_max=32.0)
    assert mc["n_trials"] == 10
    assert mc["n_succeeded"] == 10
    assert mc["p05"] < mc["p50"] < mc["p95"]
    assert mc["three_sigma_halfwidth"] == pytest.approx(3.0 * mc["std"])
    assert mc["pass_rate"] == pytest.approx(0.6)
    assert mc["sensitivity"]["v0"]["spearman_rho"] == pytest.approx(1.0)

    mc_disp = dispatch_physics_analysis(
        tmp_path,
        "monte_carlo_stats",
        {"runs_data": runs, "metric_key": "max_z", "pass_min": 20.0, "pass_max": 32.0},
    )
    assert mc_disp["n_succeeded"] == 10

    p_mc = tmp_path / "mc_dispersion.png"
    meta = plot_monte_carlo(runs, metric_key="max_z", out_path=p_mc, dispersion=mc, pass_min=20.0, pass_max=32.0, target_value=26.0)
    _assert_valid_png(p_mc, meta)


def test_v41_n_body_conservation_and_verifier_real_elodin(tmp_path: Path) -> None:
    """Verify V4.1 pairwise N-body gravitational energy and orbital L conservation on real Elodin 3-body run."""
    from elodin_workbench.elodin_bridge.templates import render_simulation_template
    from elodin_workbench.elodin_bridge.runner import ElodinRunner
    from elodin_workbench.config import WorkbenchConfig

    sim_file = tmp_path / "nbody.py"
    sim_file.write_text(render_simulation_template("n_body_gravity", {"duration_s": 2.0, "rate_hz": 120.0}), encoding="utf-8")
    runner = ElodinRunner(WorkbenchConfig())
    db_path = tmp_path / "db"
    res = runner.run_simulation(sim_file, db_path=db_path, run_id="nbody_cons_test")
    assert res.success, res.stderr_tail

    g_si = 6.6743e-11
    cons = dispatch_physics_analysis(db_path, "conservation", {"n_body_G": g_si})
    assert len(cons["entities"]) == 3
    assert cons["rel_drift_pct"] < 1e-4
    assert cons["angular_momentum_max_rel_drift_pct"] < 1e-4

    vrep = verify_run(
        db_path,
        checks=[
            {"name": "nbody_energy", "check_type": "energy_drift_max", "params": {"n_body_G": g_si, "max_rel_drift_pct": 1e-3}},
            {"name": "nbody_ang_mom", "check_type": "angular_momentum_drift_max", "params": {"n_body_G": g_si, "max_rel_drift_pct": 1e-3}},
        ],
    )
    assert vrep.passed is True


# ---------------------------------------------------------------------------
# 6. V5 Powered Descent & System Identification Tests (Real Elodin v0.21.1)
# ---------------------------------------------------------------------------


def test_v5_powered_descent_real_elodin_variable_mass_lunar_lander(sim_dbs: dict[str, Path], tmp_path: Path) -> None:
    """Real variable-mass lunar powered descent sim verified via analyze_powered_descent & verify_run."""
    lander_code = """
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
G0 = 9.80665
MAX_THRUST = 15000.0
Z0 = 300.0
VZ0 = -18.0
DT = 0.05

PropMass = ty.Annotated[jax.Array, el.Component("prop_mass", el.ComponentType.F64)]
ThrustCmd = ty.Annotated[jax.Array, el.Component("thrust_cmd", el.ComponentType.F64)]

@el.dataclass
class LanderProp(el.Archetype):
    prop_mass: PropMass = field(default_factory=lambda: jnp.float64(PROP_MASS))
    thrust_cmd: ThrustCmd = field(default_factory=lambda: jnp.float64(0.0))

w = el.World()
w.spawn(
    [
        el.Body(
            world_pos=el.SpatialTransform(linear=jnp.array([0.0, 0.0, Z0])),
            world_vel=el.SpatialMotion(linear=jnp.array([0.0, 0.0, VZ0])),
            inertia=el.SpatialInertia(mass=DRY_MASS + PROP_MASS),
        ),
        LanderProp(),
    ],
    name="lander",
)

@el.map
def guidance_and_prop(p: el.WorldPos, v: el.WorldVel, prop: PropMass) -> tuple[ThrustCmd, PropMass, el.Inertia]:
    z = p.linear()[2]
    vz = v.linear()[2]
    m_cur = DRY_MASS + prop
    # Smooth reference vertical descent velocity: fast up high, ~0.8 m/s terminal touchdown
    v_ref = -jnp.maximum(0.8, jnp.sqrt(jnp.maximum(2.0 * 0.65 * jnp.maximum(z, 0.0), 0.0)))
    a_cmd = G_MOON + 1.4 * (v_ref - vz)
    thr_raw = jnp.clip(m_cur * a_cmd, 0.0, MAX_THRUST)
    active = (z > 0.0) & (prop > 0.0)
    thr = jnp.where(active, thr_raw, 0.0)
    mdot = thr / (ISP * G0)
    new_prop = jnp.maximum(prop - mdot * DT, 0.0)
    return thr, new_prop, el.SpatialInertia(mass=DRY_MASS + new_prop)

@el.map
def lander_forces(p: el.WorldPos, thr: ThrustCmd, inertia: el.Inertia, f: el.Force) -> el.Force:
    airborne = p.linear()[2] > 0.0
    net_z = jnp.where(airborne, thr - G_MOON * inertia.mass(), 0.0)
    return f + el.SpatialForce(linear=jnp.array([0.0, 0.0, net_z]))

@el.map
def surface_clamp(p: el.WorldPos, v: el.WorldVel) -> tuple[el.WorldPos, el.WorldVel]:
    hit = p.linear()[2] <= 0.0
    new_pos = jnp.where(hit, jnp.array([p.linear()[0], p.linear()[1], 0.0]), p.linear())
    new_vel = jnp.where(hit, jnp.zeros(3), v.linear())
    return (
        el.SpatialTransform(angular=p.angular(), linear=new_pos),
        el.SpatialMotion(angular=v.angular(), linear=new_vel),
    )

sys = guidance_and_prop | el.six_dof(sys=lander_forces, integrator=el.Integrator.Rk4) | surface_clamp
w.run(sys, simulation_rate=20.0, max_ticks=900, interactive=False, db_path=os.environ["ELODIN_DB_PATH"])
"""
    db = _run_elodin_sim(tmp_path, "lunar_lander", lander_code)

    pd = analyze_powered_descent(db, entity="lander", dry_mass=2000.0, gravity_g=1.62)
    assert pd["has_nan"] is False
    assert pd["initial_z"] == pytest.approx(300.0, abs=1e-6)
    assert pd["final_z"] == pytest.approx(0.0, abs=1e-6)
    assert pd["touchdown_detected"] is True
    assert pd["touchdown_time_s"] is not None and 10.0 < pd["touchdown_time_s"] < 45.0
    # Because surface_clamp runs AFTER six_dof and zeroes velocity right on touchdown tick,
    # analyze_powered_descent must recover the real pre-contact speed (~0.8 m/s), NOT 0.0!
    assert pd["touchdown_velocity_clamped"] is True
    assert pd["touchdown_speed_m_s"] is not None and 0.3 < pd["touchdown_speed_m_s"] < 1.8
    assert pd["touchdown_vz_m_s"] is not None and -1.8 < pd["touchdown_vz_m_s"] < -0.3
    # Peak deceleration must reflect thruster decel (< 2.0 g), NOT a clamp spike (> 5 g)!
    assert 0.05 < pd["max_decel_g"] < 2.0
    assert pd["max_sensed_g"] is not None and pd["max_sensed_g"] > pd["max_decel_g"]
    # Variable-mass & propellant accounting
    assert pd["initial_mass"] == pytest.approx(2400.0, abs=1e-3)
    assert pd["final_mass"] is not None and pd["final_mass"] < 2380.0
    assert pd["propellant_source"] == "lander.prop_mass"
    assert pd["remaining_propellant_kg"] is not None and pd["remaining_propellant_kg"] > 200.0
    assert pd["propellant_used_kg"] is not None and pd["propellant_used_kg"] > 20.0
    # Cross-check inertia-derived mass loss vs propellant_used_kg
    assert abs((pd["initial_mass"] - pd["final_mass"]) - pd["propellant_used_kg"]) < 1.0

    # Dispatch wiring matches direct call
    pd_disp = dispatch_physics_analysis(db, "powered_descent", {"entity": "lander", "dry_mass": 2000.0, "gravity_g": 1.62})
    assert pd_disp["touchdown_speed_m_s"] == pytest.approx(pd["touchdown_speed_m_s"])
    assert pd_disp["remaining_propellant_kg"] == pytest.approx(pd["remaining_propellant_kg"])

    # Verifier check_type="powered_descent" passes with forgiving aliases
    rep_ok = verify_run(
        db,
        checks=[
            {
                "name": "soft_lunar_touchdown",
                "check_type": "powered_descent",
                "params": {
                    "entity": "lander",
                    "dry_mass": 2000.0,
                    "max_impact_speed": 2.0,
                    "max_g_load": 2.5,
                    "min_fuel_kg": 100.0,
                },
            }
        ],
    )
    assert rep_ok.passed is True

    # Deliberately impossible touchdown speed / fuel margin fails cleanly
    rep_fail = verify_run(
        db,
        checks=[
            {
                "name": "impossible_touchdown",
                "check_type": "powered_descent",
                "params": {
                    "entity": "lander",
                    "max_touchdown_speed_m_s": 0.05,
                    "min_remaining_propellant_kg": 9999.0,
                },
            }
        ],
    )
    assert rep_fail.passed is False
    assert rep_fail.checks[1].passed is False

    # Explicit prop_component works identically
    pd_exp = analyze_powered_descent(db, entity="lander", prop_component="prop_mass", gravity_g=1.62)
    assert pd_exp["remaining_propellant_kg"] == pytest.approx(pd["remaining_propellant_kg"])

    # Un-clamped smooth crossing + inertia_minus_dry_mass fallback (using real free_fall DB)
    pd_ff = analyze_powered_descent(sim_dbs["free_fall"], entity="ball", dry_mass=2.0, gravity_g=9.81)
    assert pd_ff["touchdown_detected"] is True
    assert pd_ff["touchdown_velocity_clamped"] is False
    v_impact_analytic = math.sqrt(5.0 ** 2 + 2.0 * 9.81 * 50.0)
    assert pd_ff["touchdown_speed_m_s"] == pytest.approx(v_impact_analytic, abs=0.05)
    assert pd_ff["propellant_source"] == "inertia_minus_dry_mass"
    assert pd_ff["remaining_propellant_kg"] == pytest.approx(0.5, abs=1e-6)


def test_v5_system_id_real_elodin_all_models_and_verifier(sim_dbs: dict[str, Path], tmp_path: Path) -> None:
    """Real Elodin system identification recovers k, c (<3%), g, k_drag/m, and first-order tau."""
    # 1. Damped oscillator (true m=2.0, k=32.0, c=0.6 -> wn=4.0, zeta=0.0375)
    sid_osc = analyze_system_id(sim_dbs["osc_damped_fine"], entity="oscillator", model_type="damped_oscillator", axis="x")
    assert sid_osc["converged"] is True
    assert sid_osc["r2"] > 0.999
    assert sid_osc["fit_rmse"] < 1e-2
    assert sid_osc["omega_n"] == pytest.approx(4.0, rel=0.01)
    assert sid_osc["zeta"] == pytest.approx(0.0375, rel=0.02)
    assert sid_osc["k_est"] == pytest.approx(32.0, rel=0.03)
    assert sid_osc["c_est"] == pytest.approx(0.6, rel=0.03)

    # 2. Ballistic drag (true g=9.81, k_drag_over_m = 0.5*1.225*0.47*0.0314 / 1.0 = 0.009039275)
    true_k_drag_m = 0.5 * 1.225 * 0.47 * 0.0314 / 1.0
    sid_drag = analyze_system_id(sim_dbs["projectile_drag"], entity="projectile", model_type="ballistic_drag")
    assert sid_drag["converged"] is True
    assert sid_drag["r2"] > 0.999
    assert sid_drag["g_est"] == pytest.approx(9.81, rel=0.01)
    assert sid_drag["k_drag_over_m"] == pytest.approx(true_k_drag_m, rel=0.02)

    # 3. First-order step response on real Elodin (dv/dt = (10 - v) / 1.5 -> vx(t) = 10*(1 - exp(-t/1.5)))
    fo_code = """
import os
import elodin as el
import jax.numpy as jnp

TAU = 1.5
V_SS = 10.0

w = el.World()
w.spawn(
    el.Body(
        world_pos=el.SpatialTransform(linear=jnp.zeros(3)),
        world_vel=el.SpatialMotion(linear=jnp.zeros(3)),
        inertia=el.SpatialInertia(mass=2.0),
    ),
    name="actuator",
)

@el.map
def first_order_force(v: el.WorldVel, inertia: el.Inertia, f: el.Force) -> el.Force:
    ax = (V_SS - v.linear()[0]) / TAU
    return f + el.SpatialForce(linear=jnp.array([inertia.mass() * ax, 0.0, 0.0]))

sys = el.six_dof(sys=first_order_force, integrator=el.Integrator.Rk4)
w.run(sys, simulation_rate=100.0, max_ticks=800, interactive=False, db_path=os.environ["ELODIN_DB_PATH"])
"""
    fo_db = _run_elodin_sim(tmp_path, "first_order", fo_code)
    sid_fo = analyze_system_id(fo_db, entity="actuator", model_type="first_order_step", axis="vx")
    assert sid_fo["converged"] is True
    assert sid_fo["r2"] > 0.9999
    assert sid_fo["tau_s"] == pytest.approx(1.5, rel=0.01)
    assert sid_fo["steady_state"] == pytest.approx(10.0, rel=0.01)

    # Dispatch + verifier system_id_match (passing and deliberately failing)
    disp_osc = dispatch_physics_analysis(
        sim_dbs["osc_damped_fine"],
        "system_id",
        {"entity": "oscillator", "model_type": "damped_oscillator", "axis": "x"},
    )
    assert disp_osc["k_est"] == pytest.approx(sid_osc["k_est"])

    rep_ok = verify_run(
        sim_dbs["osc_damped_fine"],
        checks=[
            {
                "name": "osc_param_match",
                "check_type": "system_id_match",
                "params": {
                    "entity": "oscillator",
                    "model_type": "damped_oscillator",
                    "axis": "x",
                    "expected_k": 32.0,
                    "expected_c": 0.6,
                    "rel_tol": 0.03,
                    "min_r2": 0.99,
                },
            }
        ],
    )
    assert rep_ok.passed is True

    rep_fail = verify_run(
        sim_dbs["osc_damped_fine"],
        checks=[
            {
                "name": "osc_wrong_k",
                "check_type": "system_id_match",
                "params": {
                    "entity": "oscillator",
                    "model_type": "damped_oscillator",
                    "expected_k": 99.0,
                    "rel_tol": 0.03,
                },
            }
        ],
    )
    assert rep_fail.passed is False
    assert rep_fail.checks[1].passed is False


