"""Deterministic scientific computing and physics analysis routines for Elodin telemetry."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Optional

import numpy as np
from scipy import integrate, optimize, signal, stats

from elodin_workbench.analysis.telemetry import (
    ensure_parquet_export,
    extract_inertia_data,
    extract_spatial_pos,
    extract_spatial_vel,
    list_exported_components,
    load_component_table,
    resolve_column_name,
)

MU_EARTH_M3_S2 = 3.986004418e14
R_EARTH_M = 6371000.0
J2_EARTH = 1.08262668e-3


def _finite_float(val: Any) -> Optional[float]:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return f


def _quat_rotate(quat_xyzw: np.ndarray, vec_xyz: np.ndarray) -> np.ndarray:
    """Rotate body-frame vectors into world frame via quaternion [qx, qy, qz, qw] (Elodin body->world)."""
    norms = np.linalg.norm(quat_xyzw, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    q = quat_xyzw / safe_norms
    u = q[:, 0:3]
    w = q[:, 3:4]
    uxv = np.cross(u, vec_xyz)
    return vec_xyz + 2.0 * w * uxv + 2.0 * np.cross(u, uxv)


def _quat_inv_rotate(quat_xyzw: np.ndarray, vec_xyz: np.ndarray) -> np.ndarray:
    """Rotate world-frame vectors into body frame via inverse of quaternion [qx, qy, qz, qw]."""
    norms = np.linalg.norm(quat_xyzw, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    q = quat_xyzw / safe_norms
    u = q[:, 0:3]
    w = q[:, 3:4]
    uxv = np.cross(u, vec_xyz)
    return vec_xyz - 2.0 * w * uxv + 2.0 * np.cross(u, uxv)


def _align_series(target_t: np.ndarray, src_t: np.ndarray, src_y: np.ndarray) -> np.ndarray:
    """Align a 1D or 2D series onto `target_t` (broadcasting length-1 static series)."""
    if len(src_y) == len(target_t) and (len(src_t) == 0 or np.allclose(src_t, target_t, atol=1e-9)):
        return src_y
    if len(src_y) == 1:
        if src_y.ndim == 1:
            return np.full(len(target_t), float(src_y[0]), dtype=np.float64)
        return np.repeat(src_y, len(target_t), axis=0)
    if src_y.ndim == 1:
        return np.interp(target_t, src_t, src_y)
    cols = [np.interp(target_t, src_t, src_y[:, j]) for j in range(src_y.shape[1])]
    return np.column_stack(cols)


def _load_entity_kinematics(
    db_path: Path,
    entity: str,
    export_dir: Optional[Path] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load `(time_s, pos_xyz, quat_xyzw, vel_xyz, omega_xyz)` for an entity."""
    exp_dir = ensure_parquet_export(db_path, export_dir=export_dir)
    pos_comp = f"{entity}.world_pos"
    pos_tbl = load_component_table(db_path, pos_comp, export_dir=exp_dir)
    time_s = pos_tbl["time_s"]
    pos, quat = extract_spatial_pos(pos_tbl, pos_comp)

    vel_comp = f"{entity}.world_vel"
    try:
        vel_tbl = load_component_table(db_path, vel_comp, export_dir=exp_dir)
        vel_raw, omega_raw = extract_spatial_vel(vel_tbl, vel_comp)
        vel = _align_series(time_s, vel_tbl["time_s"], vel_raw)
        omega = _align_series(time_s, vel_tbl["time_s"], omega_raw)
    except FileNotFoundError:
        if len(time_s) >= 2:
            vel = np.gradient(pos, time_s, axis=0)
        else:
            vel = np.zeros_like(pos)
        omega = np.zeros_like(pos)

    return time_s, pos, quat, vel, omega


def _first_threshold_crossing(t: np.ndarray, u: np.ndarray, level: float) -> Optional[float]:
    """Linearly interpolate first time where normalized signal `u` reaches `>= level`."""
    idx = np.flatnonzero(u >= level)
    if len(idx) == 0:
        return None
    k = int(idx[0])
    if k == 0:
        return float(t[0])
    u0, u1 = float(u[k - 1]), float(u[k])
    t0, t1 = float(t[k - 1]), float(t[k])
    if abs(u1 - u0) < 1e-15:
        return t1
    alpha = (level - u0) / (u1 - u0)
    return float(t0 + np.clip(alpha, 0.0, 1.0) * (t1 - t0))


def analyze_finiteness(
    db_path: Path,
    export_dir: Optional[Path] = None,
    min_rows: int = 2,
    component: Optional[str] = None,
) -> dict[str, Any]:
    """Verify zero NaN/Inf values across exported telemetry and sufficient simulation steps."""
    exp_dir = ensure_parquet_export(db_path, export_dir=export_dir)
    comp_infos = list_exported_components(db_path, export_dir=exp_dir)
    if component is not None:
        comp_infos = [c for c in comp_infos if c["component"].lower() == component.lower()]
        if not comp_infos:
            return {
                "passed": False,
                "total_components": 0,
                "min_rows": 0,
                "max_rows": 0,
                "bad_components": [component],
                "detail": f"Component '{component}' not found.",
            }

    if not comp_infos:
        return {
            "passed": False,
            "total_components": 0,
            "min_rows": 0,
            "max_rows": 0,
            "bad_components": [],
            "detail": "No exported components found.",
        }

    bad_components: list[dict[str, Any]] = []
    row_counts: list[int] = []
    tick_rows: Optional[int] = None

    for info in comp_infos:
        cname = info["component"]
        tbl = load_component_table(db_path, cname, export_dir=exp_dir)
        rows = int(len(tbl["time_s"]))
        row_counts.append(rows)
        if cname == "globals.tick":
            tick_rows = rows
        nan_cols: list[str] = []
        inf_cols: list[str] = []
        for col, arr in tbl.items():
            if col in ("time_s", "time_us"):
                continue
            if np.issubdtype(arr.dtype, np.number):
                f_arr = arr.astype(np.float64, copy=False)
                if np.isnan(f_arr).any():
                    nan_cols.append(col)
                if np.isinf(f_arr).any():
                    inf_cols.append(col)
        if nan_cols or inf_cols:
            bad_components.append(
                {"component": cname, "nan_columns": nan_cols, "inf_columns": inf_cols}
            )

    max_rows = max(row_counts) if row_counts else 0
    min_rows_obs = min(row_counts) if row_counts else 0
    effective_rows = (
        row_counts[0]
        if component is not None
        else (tick_rows if tick_rows is not None else max_rows)
    )
    rows_ok = effective_rows >= min_rows
    passed = (len(bad_components) == 0) and rows_ok

    return {
        "passed": passed,
        "total_components": len(comp_infos),
        "min_rows": min_rows_obs,
        "max_rows": max_rows,
        "effective_rows": effective_rows,
        "required_min_rows": int(min_rows),
        "bad_components": bad_components,
    }


def analyze_kinematics(
    db_path: Path,
    entity: str,
    target_value: Optional[float] = None,
    axis: str = "z",
    export_dir: Optional[Path] = None,
    settling_band_pct: float = 2.0,
) -> dict[str, Any]:
    """Compute position/velocity extrema, speed, ground crossings, bounce peaks, and step response."""
    time_s, pos, _quat, vel, _omega = _load_entity_kinematics(db_path, entity, export_dir=export_dir)
    n = len(time_s)
    if n == 0:
        raise ValueError(f"Entity '{entity}' has 0 telemetry rows.")

    speed = np.linalg.norm(vel, axis=1)
    duration_s = float(time_s[-1] - time_s[0]) if n >= 2 else 0.0

    axis_names = ("x", "y", "z")
    pos_extrema: dict[str, dict[str, float]] = {}
    vel_extrema: dict[str, dict[str, float]] = {}
    for i, ax in enumerate(axis_names):
        p = pos[:, i]
        v = vel[:, i]
        p_min_i = int(np.argmin(p))
        p_max_i = int(np.argmax(p))
        v_min_i = int(np.argmin(v))
        v_max_i = int(np.argmax(v))
        pos_extrema[ax] = {
            "initial": float(p[0]),
            "final": float(p[-1]),
            "min": float(p[p_min_i]),
            "max": float(p[p_max_i]),
            "argmin_t": float(time_s[p_min_i]),
            "argmax_t": float(time_s[p_max_i]),
        }
        vel_extrema[ax] = {
            "initial": float(v[0]),
            "final": float(v[-1]),
            "min": float(v[v_min_i]),
            "max": float(v[v_max_i]),
            "argmin_t": float(time_s[v_min_i]),
            "argmax_t": float(time_s[v_max_i]),
        }

    max_spd_i = int(np.argmax(speed))
    min_spd_i = int(np.argmin(speed))
    tail_n = max(1, int(math.ceil(0.05 * n)))
    terminal_speed = float(np.mean(speed[-tail_n:]))

    horiz_disp = np.hypot(pos[:, 0] - pos[0, 0], pos[:, 1] - pos[0, 1])
    horizontal_range = float(horiz_disp[-1])
    max_horizontal_range = float(np.max(horiz_disp))
    path_length = float(np.sum(np.linalg.norm(np.diff(pos, axis=0), axis=1))) if n >= 2 else 0.0

    # Downward ground crossings (z crosses from > 0 to <= 0)
    z = pos[:, 2]
    ground_crossings: list[dict[str, Any]] = []
    for k in range(1, n):
        if z[k - 1] > 0.0 and z[k] <= 0.0:
            dz = float(z[k] - z[k - 1])
            alpha = float(-z[k - 1] / dz) if abs(dz) > 1e-15 else 1.0
            alpha = float(np.clip(alpha, 0.0, 1.0))
            t_cross = float(time_s[k - 1] + alpha * (time_s[k] - time_s[k - 1]))
            x_cross = float(pos[k - 1, 0] + alpha * (pos[k, 0] - pos[k - 1, 0]))
            y_cross = float(pos[k - 1, 1] + alpha * (pos[k, 1] - pos[k - 1, 1]))
            vz_cross = float(vel[k - 1, 2] + alpha * (vel[k, 2] - vel[k - 1, 2]))
            hr = float(math.hypot(x_cross - pos[0, 0], y_cross - pos[0, 1]))
            ground_crossings.append(
                {
                    "index": k,
                    "time_s": t_cross,
                    "x": x_cross,
                    "y": y_cross,
                    "horizontal_range": hr,
                    "vz": vz_cross,
                }
            )

    first_ground_t = ground_crossings[0]["time_s"] if ground_crossings else None
    range_at_impact = ground_crossings[0]["horizontal_range"] if ground_crossings else horizontal_range

    # Takeoff time (if starts at z <= 0 and later rises above 0)
    takeoff_t = float(time_s[0])
    if z[0] <= 0.0:
        above = np.flatnonzero(z > 1e-9)
        if len(above) > 0:
            takeoff_t = float(time_s[max(0, int(above[0]) - 1)])
    flight_time = (first_ground_t - takeoff_t) if first_ground_t is not None else None

    # Bounce peaks: local maxima of z occurring after first downward ground crossing
    bounce_peaks: list[dict[str, Any]] = []
    if ground_crossings and n >= 3:
        start_idx = ground_crossings[0]["index"]
        if start_idx + 2 < n:
            z_post = z[start_idx:]
            z_scale = max(float(np.max(z)) - float(np.min(z)), 1e-6)
            peaks, _ = signal.find_peaks(z_post, prominence=max(1e-4, 0.005 * z_scale))
            for pk in peaks:
                abs_idx = int(start_idx + pk)
                if z[abs_idx] > 1e-4:
                    bounce_peaks.append(
                        {
                            "index": abs_idx,
                            "time_s": float(time_s[abs_idx]),
                            "z": float(z[abs_idx]),
                        }
                    )

    omega_speed = np.linalg.norm(_omega, axis=1) if _omega is not None else np.zeros(n, dtype=np.float64)
    has_nan = bool(np.isnan(pos).any() or np.isnan(vel).any() or np.isnan(omega_speed).any())
    has_inf = bool(np.isinf(pos).any() or np.isinf(vel).any() or np.isinf(omega_speed).any())

    result: dict[str, Any] = {
        "entity": entity,
        "row_count": n,
        "duration_s": duration_s,
        "has_nan": has_nan,
        "has_inf": has_inf,
        "max_z": pos_extrema["z"]["max"],
        "min_z": pos_extrema["z"]["min"],
        "final_z": pos_extrema["z"]["final"],
        "max_x": pos_extrema["x"]["max"],
        "min_x": pos_extrema["x"]["min"],
        "final_x": pos_extrema["x"]["final"],
        "final_speed": float(speed[-1]),
        "final_angular_speed": float(omega_speed[-1]),
        "position": pos_extrema,
        "velocity": vel_extrema,
        "speed": {
            "initial": float(speed[0]),
            "final": float(speed[-1]),
            "min": float(speed[min_spd_i]),
            "max": float(speed[max_spd_i]),
            "mean": float(np.mean(speed)),
            "argmax_t": float(time_s[max_spd_i]),
            "terminal_speed": terminal_speed,
        },
        "apogee_z": pos_extrema["z"]["max"],
        "apogee_t": pos_extrema["z"]["argmax_t"],
        "horizontal_range": horizontal_range,
        "max_horizontal_range": max_horizontal_range,
        "range_at_impact": range_at_impact,
        "path_length": path_length,
        "ground_crossings": ground_crossings,
        "first_ground_crossing_t": first_ground_t,
        "flight_time": flight_time,
        "bounce_peaks": bounce_peaks,
        "bounce_count": len(bounce_peaks),
    }

    if target_value is not None:
        ax_lower = axis.lower()
        if ax_lower == "x":
            sig = pos[:, 0]
        elif ax_lower == "y":
            sig = pos[:, 1]
        elif ax_lower == "z":
            sig = pos[:, 2]
        elif ax_lower == "speed":
            sig = speed
        elif ax_lower == "r":
            sig = np.linalg.norm(pos, axis=1)
        elif ax_lower in ("vx", "vy", "vz"):
            sig = vel[:, {"vx": 0, "vy": 1, "vz": 2}[ax_lower]]
        else:
            raise ValueError(f"Unsupported kinematics axis '{axis}'. Use x, y, z, vx, vy, vz, speed, or r.")

        target = float(target_value)
        y0 = float(sig[0])
        step = target - y0
        err = sig - target
        rmse = float(np.sqrt(np.mean(err ** 2)))
        steady_state_value = float(np.mean(sig[-tail_n:]))
        steady_state_error = float(sig[-1] - target)

        rise_time_10_90_s: Optional[float] = None
        overshoot_pct: float = 0.0
        peak_idx = int(np.argmax(sig)) if step >= 0 else int(np.argmin(sig))
        peak_val = float(sig[peak_idx])
        peak_t = float(time_s[peak_idx])

        if abs(step) > 1e-12:
            u = (sig - y0) / step
            t10 = _first_threshold_crossing(time_s, u, 0.1)
            t90 = _first_threshold_crossing(time_s, u, 0.9)
            if t10 is not None and t90 is not None and t90 >= t10:
                rise_time_10_90_s = float(t90 - t10)
            peak_u = float(np.max(u))
            overshoot_pct = float(max(0.0, (peak_u - 1.0) * 100.0))

        band_ref = abs(step) if abs(step) > 1e-12 else max(abs(target), 1.0)
        band = (float(settling_band_pct) / 100.0) * band_ref
        outside = np.flatnonzero(np.abs(err) > band)
        if len(outside) == 0:
            settling_time_s: Optional[float] = 0.0
        elif int(outside[-1]) == n - 1:
            settling_time_s = None
        else:
            k = int(outside[-1])
            # Interpolate crossing into settling band between k (outside) and k+1 (inside)
            e0 = abs(float(err[k]))
            e1 = abs(float(err[k + 1]))
            if e0 > e1:
                alpha = (e0 - band) / (e0 - e1)
                settling_time_s = float(time_s[k] + np.clip(alpha, 0.0, 1.0) * (time_s[k + 1] - time_s[k]))
            else:
                settling_time_s = float(time_s[k + 1])

        result["step_response"] = {
            "axis": axis,
            "target_value": target,
            "initial_value": y0,
            "final_value": float(sig[-1]),
            "steady_state_value": steady_state_value,
            "steady_state_error": steady_state_error,
            "abs_steady_state_error": abs(steady_state_error),
            "rmse": rmse,
            "rise_time_10_90_s": rise_time_10_90_s,
            "overshoot_pct": overshoot_pct,
            "peak_value": peak_val,
            "peak_time_s": peak_t,
            "settling_band_pct": float(settling_band_pct),
            "settling_band_abs": float(band),
            "settling_time_s": settling_time_s,
        }

    return result


def analyze_conservation(
    db_path: Path,
    entity: str,
    gravity_g: Optional[float] = None,
    central_mu: Optional[float] = None,
    spring_k: Optional[float] = None,
    rest_pos: Optional[list[float]] = None,
    mass: Optional[float] = None,
    export_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Compute linear+rotational kinetic energy, potential energy, drift, quaternion norm error, and L drift."""
    exp_dir = ensure_parquet_export(db_path, export_dir=export_dir)
    time_s, pos, quat, vel, omega = _load_entity_kinematics(db_path, entity, export_dir=exp_dir)
    n = len(time_s)
    if n == 0:
        raise ValueError(f"Entity '{entity}' has 0 telemetry rows.")

    inertia_data = extract_inertia_data(db_path, entity, export_dir=exp_dir)
    if mass is not None:
        mass_arr = np.full(n, float(mass), dtype=np.float64)
        mass_source = "explicit"
    elif inertia_data is not None:
        mass_arr = _align_series(time_s, inertia_data["time_s"], inertia_data["mass"])
        mass_source = "inertia_component"
    else:
        mass_arr = np.ones(n, dtype=np.float64)
        mass_source = "default_1.0"

    ke_linear = 0.5 * mass_arr * np.sum(vel ** 2, axis=1)

    spin_ang_mom_dict: Optional[dict[str, Any]] = None
    if inertia_data is not None:
        i_diag = _align_series(time_s, inertia_data["time_s"], inertia_data["inertia_diag"])
        i_off = _align_series(time_s, inertia_data["time_s"], inertia_data["inertia_off_diag"])
        omega_body = _quat_inv_rotate(quat, omega)
        # Body-frame angular momentum L_body = I_body @ omega_body for symmetric 3x3 inertia
        # with diag=[Ixx, Iyy, Izz] and off-diag=[Ixy, Ixz, Iyz]
        lx_b = (
            i_diag[:, 0] * omega_body[:, 0]
            + i_off[:, 0] * omega_body[:, 1]
            + i_off[:, 1] * omega_body[:, 2]
        )
        ly_b = (
            i_off[:, 0] * omega_body[:, 0]
            + i_diag[:, 1] * omega_body[:, 1]
            + i_off[:, 2] * omega_body[:, 2]
        )
        lz_b = (
            i_off[:, 1] * omega_body[:, 0]
            + i_off[:, 2] * omega_body[:, 1]
            + i_diag[:, 2] * omega_body[:, 2]
        )
        l_body = np.column_stack([lx_b, ly_b, lz_b])
        l_world = _quat_rotate(quat, l_body)
        # Rotational KE = 0.5 * omega_body^T I_body omega_body = 0.5 * dot(omega_body, L_body)
        ke_rot = 0.5 * np.sum(omega_body * l_body, axis=1)

        l_spin_mag = np.linalg.norm(l_world, axis=1)
        max_spin_mag = float(np.max(l_spin_mag))
        if max_spin_mag > 1e-12:
            ls0 = l_world[0]
            ls0_mag = float(l_spin_mag[0])
            ls_scale = max(ls0_mag, max_spin_mag, 1e-12)
            ls_vec_max_drift = float(np.max(np.linalg.norm(l_world - ls0[None, :], axis=1)))
            ls_mag_max_drift = float(np.max(np.abs(l_spin_mag - ls0_mag)))
            spin_ang_mom_dict = {
                "frame": "world_spin",
                "initial_L": [float(v) for v in ls0],
                "final_L": [float(v) for v in l_world[-1]],
                "initial_L_mag": ls0_mag,
                "final_L_mag": float(l_spin_mag[-1]),
                "abs_drift": float(l_spin_mag[-1] - ls0_mag),
                "max_vec_drift": ls_vec_max_drift,
                "max_mag_drift": ls_mag_max_drift,
                "rel_drift_pct": float(ls_vec_max_drift / ls_scale * 100.0),
                "mag_rel_drift_pct": float(ls_mag_max_drift / ls_scale * 100.0),
            }
    else:
        ke_rot = np.zeros(n, dtype=np.float64)

    ke_total = ke_linear + ke_rot

    ke_rot_0 = float(ke_rot[0])
    ke_rot_max = float(np.max(ke_rot))
    ke_rot_max_drift = float(np.max(np.abs(ke_rot - ke_rot_0)))
    ke_rot_scale = max(abs(ke_rot_0), abs(ke_rot_max), 1e-12)
    rotational_ke_info = {
        "initial": ke_rot_0,
        "final": float(ke_rot[-1]),
        "min": float(np.min(ke_rot)),
        "max": ke_rot_max,
        "max_abs_drift": ke_rot_max_drift,
        "rel_drift_pct": float(ke_rot_max_drift / ke_rot_scale * 100.0) if ke_rot_max > 1e-12 else 0.0,
    }

    pe_total = np.zeros(n, dtype=np.float64)
    potentials_used: list[str] = []
    if gravity_g is not None:
        pe_total = pe_total + mass_arr * float(gravity_g) * pos[:, 2]
        potentials_used.append(f"uniform_gravity(g={gravity_g})")
    if central_mu is not None:
        r = np.maximum(np.linalg.norm(pos, axis=1), 1e-12)
        pe_total = pe_total - float(central_mu) * mass_arr / r
        potentials_used.append(f"central_gravity(mu={central_mu})")
    if spring_k is not None:
        r0 = np.asarray(rest_pos if rest_pos is not None else [0.0, 0.0, 0.0], dtype=np.float64)
        if r0.shape != (3,):
            raise ValueError(f"rest_pos must be a 3-element vector, got shape {r0.shape}.")
        pe_total = pe_total + 0.5 * float(spring_k) * np.sum((pos - r0[None, :]) ** 2, axis=1)
        potentials_used.append(f"harmonic(k={spring_k})")

    total_e = ke_total + pe_total
    e0 = float(total_e[0])
    e_final = float(total_e[-1])
    abs_drift = float(e_final - e0)
    max_abs_drift = float(np.max(np.abs(total_e - e0)))
    energy_scale = max(abs(e0), float(np.max(np.abs(ke_total))), float(np.max(np.abs(pe_total))), 1e-12)
    rel_drift_pct = float(max_abs_drift / energy_scale * 100.0)
    final_rel_drift_pct = float(abs(abs_drift) / energy_scale * 100.0)

    q_norms = np.linalg.norm(quat, axis=1)
    quat_norm_max_error = float(np.max(np.abs(q_norms - 1.0)))

    result: dict[str, Any] = {
        "entity": entity,
        "row_count": n,
        "duration_s": float(time_s[-1] - time_s[0]) if n >= 2 else 0.0,
        "mass": float(mass_arr[0]),
        "mass_final": float(mass_arr[-1]),
        "mass_source": mass_source,
        "potentials": potentials_used,
        "initial_energy": e0,
        "final_energy": e_final,
        "min_energy": float(np.min(total_e)),
        "max_energy": float(np.max(total_e)),
        "abs_drift": abs_drift,
        "max_abs_drift": max_abs_drift,
        "rel_drift_pct": rel_drift_pct,
        "final_rel_drift_pct": final_rel_drift_pct,
        "initial_ke": float(ke_total[0]),
        "final_ke": float(ke_total[-1]),
        "max_ke_rot": ke_rot_max,
        "rotational_ke": rotational_ke_info,
        "initial_pe": float(pe_total[0]),
        "final_pe": float(pe_total[-1]),
        "quat_norm_max_error": quat_norm_max_error,
        "max_quat_norm_error": quat_norm_max_error,
        "angular_momentum_max_rel_drift_pct": None,
    }

    if spin_ang_mom_dict is not None:
        result["spin_angular_momentum"] = spin_ang_mom_dict

    if central_mu is not None:
        lin_mom = mass_arr[:, None] * vel
        ang_mom = np.cross(pos, lin_mom)
        l_mag = np.linalg.norm(ang_mom, axis=1)
        l0 = ang_mom[0]
        l0_mag = float(l_mag[0])
        l_vec_max_drift = float(np.max(np.linalg.norm(ang_mom - l0[None, :], axis=1)))
        l_mag_max_drift = float(np.max(np.abs(l_mag - l0_mag)))
        l_mag_drift = float(l_mag[-1] - l0_mag)
        l_rel_drift_pct = float(l_vec_max_drift / max(l0_mag, 1e-12) * 100.0)
        l_mag_rel_drift_pct = float(l_mag_max_drift / max(l0_mag, 1e-12) * 100.0)
        result["angular_momentum"] = {
            "frame": "world_orbital",
            "initial_L": [float(v) for v in l0],
            "final_L": [float(v) for v in ang_mom[-1]],
            "initial_L_mag": l0_mag,
            "final_L_mag": float(l_mag[-1]),
            "abs_drift": l_mag_drift,
            "max_vec_drift": l_vec_max_drift,
            "max_mag_drift": l_mag_max_drift,
            "rel_drift_pct": l_rel_drift_pct,
            "mag_rel_drift_pct": l_mag_rel_drift_pct,
        }
        result["angular_momentum_max_rel_drift_pct"] = l_rel_drift_pct
    elif spin_ang_mom_dict is not None:
        result["angular_momentum"] = spin_ang_mom_dict
        result["angular_momentum_max_rel_drift_pct"] = spin_ang_mom_dict["rel_drift_pct"]

    return result


def analyze_n_body_conservation(
    db_path: Path,
    entities: Optional[list[str]] = None,
    G: float = 1.0,
    masses: Optional[dict[str, float]] = None,
    softening: float = 0.0,
    export_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Compute total pairwise N-body gravitational mechanical energy E = T + U and orbital angular momentum L."""
    db_p = Path(db_path)
    ent_list = list(entities) if entities else []
    if not ent_list:
        comps = list_exported_components(db_p, export_dir=export_dir)
        ent_list = sorted({c["component"].rsplit(".", 1)[0] for c in comps if c["component"].endswith(".world_pos")})
    if len(ent_list) < 2:
        raise ValueError(f"N-body conservation requires >= 2 entities with world_pos, found {ent_list}.")

    pos_list: list[np.ndarray] = []
    vel_list: list[np.ndarray] = []
    mass_list: list[np.ndarray] = []
    time_ref: Optional[np.ndarray] = None
    min_len: Optional[int] = None

    for ent in ent_list:
        t_arr, pos, _q, vel, _w = _load_entity_kinematics(db_p, ent, export_dir=export_dir)
        if time_ref is None:
            time_ref = t_arr
        min_len = len(t_arr) if min_len is None else min(min_len, len(t_arr))
        m_override = masses.get(ent) if isinstance(masses, dict) else None
        if m_override is not None:
            m_arr = np.full(len(t_arr), float(m_override), dtype=np.float64)
        else:
            idata = extract_inertia_data(db_p, ent, export_dir=export_dir)
            if idata is not None:
                m_arr = _align_series(t_arr, idata["time_s"], idata["mass"])
            else:
                m_arr = np.ones(len(t_arr), dtype=np.float64)
        pos_list.append(pos)
        vel_list.append(vel)
        mass_list.append(m_arr)

    assert time_ref is not None and min_len is not None and min_len > 0
    n = min_len
    time_s = time_ref[:n]
    pos_arr = np.stack([p[:n] for p in pos_list], axis=0)   # (B, n, 3)
    vel_arr = np.stack([v[:n] for v in vel_list], axis=0)   # (B, n, 3)
    m_arr_all = np.stack([m[:n] for m in mass_list], axis=0)  # (B, n)

    ke_total = 0.5 * np.sum(m_arr_all * np.sum(vel_arr * vel_arr, axis=2), axis=0)  # (n,)
    pe_total = np.zeros(n, dtype=np.float64)
    g_val = float(G)
    eps2 = float(softening) ** 2
    b_count = len(ent_list)
    for i in range(b_count):
        for j in range(i + 1, b_count):
            diff = pos_arr[i] - pos_arr[j]
            dist = np.sqrt(np.maximum(np.sum(diff * diff, axis=1) + eps2, 1e-24))
            pe_total -= g_val * m_arr_all[i] * m_arr_all[j] / dist

    total_e = ke_total + pe_total
    e0 = float(total_e[0])
    e_final = float(total_e[-1])
    abs_drift = float(e_final - e0)
    max_abs_drift = float(np.max(np.abs(total_e - e0)))
    energy_scale = max(abs(e0), float(np.max(np.abs(ke_total))), float(np.max(np.abs(pe_total))), 1e-12)
    rel_drift_pct = float(max_abs_drift / energy_scale * 100.0)

    # Total orbital angular momentum L(t) = sum_i r_i x (m_i v_i)
    ang_mom = np.sum(np.cross(pos_arr, m_arr_all[:, :, None] * vel_arr), axis=0)  # (n, 3)
    l0 = ang_mom[0]
    l_mag = np.linalg.norm(ang_mom, axis=1)
    l0_mag = float(l_mag[0])
    l_vec_max_drift = float(np.max(np.linalg.norm(ang_mom - l0[None, :], axis=1)))
    l_mag_max_drift = float(np.max(np.abs(l_mag - l0_mag)))
    # Use characteristic sum(|r_i| * m_i * |v_i|) when net L0 ~ 0 (e.g. figure-eight choreography)
    char_l = float(
        np.max(np.sum(np.linalg.norm(pos_arr, axis=2) * m_arr_all * np.linalg.norm(vel_arr, axis=2), axis=0))
    )
    l_scale = max(l0_mag, char_l, 1e-12)
    l_rel_drift_pct = float(l_vec_max_drift / l_scale * 100.0)
    l_mag_rel_drift_pct = float(l_mag_max_drift / l_scale * 100.0)

    return {
        "entity": ",".join(ent_list),
        "entities": ent_list,
        "row_count": n,
        "duration_s": float(time_s[-1] - time_s[0]) if n >= 2 else 0.0,
        "potentials": [f"n_body_gravity(G={g_val}, bodies={b_count})"],
        "initial_energy": e0,
        "final_energy": e_final,
        "min_energy": float(np.min(total_e)),
        "max_energy": float(np.max(total_e)),
        "abs_drift": abs_drift,
        "max_abs_drift": max_abs_drift,
        "rel_drift_pct": rel_drift_pct,
        "final_rel_drift_pct": float(abs(abs_drift) / energy_scale * 100.0),
        "initial_ke": float(ke_total[0]),
        "final_ke": float(ke_total[-1]),
        "initial_pe": float(pe_total[0]),
        "final_pe": float(pe_total[-1]),
        "angular_momentum": {
            "frame": "world_n_body_orbital",
            "initial_L": [float(v) for v in l0],
            "final_L": [float(v) for v in ang_mom[-1]],
            "initial_L_mag": l0_mag,
            "final_L_mag": float(l_mag[-1]),
            "characteristic_L_scale": l_scale,
            "abs_drift": float(l_mag[-1] - l0_mag),
            "max_vec_drift": l_vec_max_drift,
            "max_mag_drift": l_mag_max_drift,
            "rel_drift_pct": l_rel_drift_pct,
            "mag_rel_drift_pct": l_mag_rel_drift_pct,
        },
        "angular_momentum_max_rel_drift_pct": l_rel_drift_pct,
    }


def analyze_orbital(
    db_path: Path,
    entity: str,
    central_mu: float = MU_EARTH_M3_S2,
    planet_radius_m: float = R_EARTH_M,
    export_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Compute classical Keplerian orbital elements, invariants, drift, and orbit classification."""
    time_s, pos, _quat, vel, _omega = _load_entity_kinematics(db_path, entity, export_dir=export_dir)
    n = len(time_s)
    if n == 0:
        raise ValueError(f"Entity '{entity}' has 0 telemetry rows.")

    mu = float(central_mu)
    r_planet = float(planet_radius_m)

    r = np.linalg.norm(pos, axis=1)
    r_safe = np.maximum(r, 1e-12)
    v2 = np.sum(vel ** 2, axis=1)

    # Specific orbital energy: eps = v^2 / 2 - mu / r
    eps = 0.5 * v2 - mu / r_safe

    # Specific angular momentum: h = r x v
    h_vec = np.cross(pos, vel)
    h_mag = np.linalg.norm(h_vec, axis=1)

    # Eccentricity vector: e_vec = (v x h) / mu - r_vec / r
    e_vec = np.cross(vel, h_vec) / mu - pos / r_safe[:, None]
    e_mag = np.linalg.norm(e_vec, axis=1)

    # Semi-major axis: a = -mu / (2 * eps)
    eps0 = float(eps[0])
    a0: Optional[float] = float(-mu / (2.0 * eps0)) if abs(eps0) > 1e-15 else None
    e0 = float(e_mag[0])
    e_mean = float(np.mean(e_mag))
    e_max = float(np.max(e_mag))

    is_bound = bool(eps0 < 0.0 and e0 < 1.0)
    is_circular = bool(is_bound and e_mean < 0.01)
    is_elliptical = bool(is_bound and not is_circular)
    is_parabolic = bool(abs(e0 - 1.0) <= 1e-6)
    is_hyperbolic = bool(e0 > 1.0 + 1e-6)

    if is_circular:
        regime = "circular"
    elif is_elliptical:
        regime = "elliptical"
    elif is_parabolic:
        regime = "parabolic"
    else:
        regime = "hyperbolic"

    periapsis_radius_m: Optional[float] = None
    apoapsis_radius_m: Optional[float] = None
    periapsis_altitude_m: Optional[float] = None
    apoapsis_altitude_m: Optional[float] = None
    orbital_period_s: Optional[float] = None

    if a0 is not None and a0 > 0.0 and is_bound:
        periapsis_radius_m = float(a0 * (1.0 - e0))
        apoapsis_radius_m = float(a0 * (1.0 + e0))
        periapsis_altitude_m = float(periapsis_radius_m - r_planet)
        apoapsis_altitude_m = float(apoapsis_radius_m - r_planet)
        orbital_period_s = float(2.0 * math.pi * math.sqrt((a0 ** 3) / mu))
    elif float(h_mag[0]) > 0.0:
        # Conic periapsis r_p = h^2 / (mu * (1 + e))
        periapsis_radius_m = float((h_mag[0] ** 2) / (mu * (1.0 + e0)))
        periapsis_altitude_m = float(periapsis_radius_m - r_planet)

    obs_min_r = float(np.min(r))
    obs_max_r = float(np.max(r))
    is_impacting = bool(
        obs_min_r <= r_planet
        or (periapsis_radius_m is not None and periapsis_radius_m <= r_planet)
    )

    h0_mag = float(h_mag[0])
    if h0_mag > 1e-12:
        inc_rad = float(math.acos(float(np.clip(h_vec[0, 2] / h0_mag, -1.0, 1.0))))
        inc_deg = float(math.degrees(inc_rad))
    else:
        inc_rad = 0.0
        inc_deg = 0.0

    energy_abs_drift = float(np.max(np.abs(eps - eps[0])))
    energy_rel_drift_pct = float(energy_abs_drift / max(abs(eps0), 1e-12) * 100.0)
    h_abs_drift = float(np.max(np.linalg.norm(h_vec - h_vec[0:1, :], axis=1)))
    h_rel_drift_pct = float(h_abs_drift / max(h0_mag, 1e-12) * 100.0)
    ecc_drift = float(np.max(np.abs(e_mag - e0)))

    return {
        "entity": entity,
        "central_mu": mu,
        "planet_radius_m": r_planet,
        "row_count": n,
        "duration_s": float(time_s[-1] - time_s[0]) if n >= 2 else 0.0,
        "specific_energy_j_per_kg": eps0,
        "specific_energy_final": float(eps[-1]),
        "specific_angular_momentum_vec": [float(v) for v in h_vec[0]],
        "specific_angular_momentum_mag": h0_mag,
        "eccentricity_vec": [float(v) for v in e_vec[0]],
        "eccentricity": e0,
        "eccentricity_mean": e_mean,
        "eccentricity_max": e_max,
        "eccentricity_drift": ecc_drift,
        "semi_major_axis_m": a0,
        "periapsis_radius_m": periapsis_radius_m,
        "apoapsis_radius_m": apoapsis_radius_m,
        "periapsis_altitude_m": periapsis_altitude_m,
        "apoapsis_altitude_m": apoapsis_altitude_m,
        "observed_min_radius_m": obs_min_r,
        "observed_max_radius_m": obs_max_r,
        "observed_min_altitude_m": float(obs_min_r - r_planet),
        "observed_max_altitude_m": float(obs_max_r - r_planet),
        "orbital_period_s": orbital_period_s,
        "inclination_rad": inc_rad,
        "inclination_deg": inc_deg,
        "energy_abs_drift": energy_abs_drift,
        "energy_rel_drift_pct": energy_rel_drift_pct,
        "angular_momentum_abs_drift": h_abs_drift,
        "angular_momentum_rel_drift_pct": h_rel_drift_pct,
        "is_bound": is_bound,
        "is_circular": is_circular,
        "is_elliptical": is_elliptical,
        "is_hyperbolic": is_hyperbolic,
        "is_impacting": is_impacting,
        "orbit_regime": regime,
    }


def analyze_spectrum(
    db_path: Path,
    component: str,
    column: str,
    export_dir: Optional[Path] = None,
    top_k: int = 5,
) -> dict[str, Any]:
    """Compute FFT dominant frequencies, amplitudes, oscillation period, and log-decrement damping."""
    table = load_component_table(db_path, component, export_dir=export_dir)
    col_name = resolve_column_name(table, column, component)
    t_raw = table["time_s"].astype(np.float64, copy=False)
    y_raw = table[col_name].astype(np.float64, copy=False)

    n = len(t_raw)
    if n < 4:
        raise ValueError(f"Spectrum analysis requires at least 4 samples; got {n}.")
    if not (np.isfinite(t_raw).all() and np.isfinite(y_raw).all()):
        raise ValueError(f"Non-finite values found in {component}:{col_name}.")

    duration = float(t_raw[-1] - t_raw[0])
    if duration <= 0.0:
        raise ValueError(f"Non-positive time span ({duration}) for {component}:{col_name}.")

    diffs = np.diff(t_raw)
    dt_med = float(np.median(diffs))
    if dt_med <= 0.0 or float(np.std(diffs)) / max(float(np.mean(diffs)), 1e-12) > 1e-3:
        t = np.linspace(float(t_raw[0]), float(t_raw[-1]), n)
        y = np.interp(t, t_raw, y_raw)
        dt = float(t[1] - t[0])
        resampled = True
    else:
        t = t_raw
        y = y_raw
        dt = float(np.mean(diffs))
        resampled = False

    y_mean = float(np.mean(y))
    y_ac = y - y_mean
    window = np.hanning(n)
    win_sum = float(np.sum(window))
    fft_vals = np.fft.rfft(y_ac * window)
    freqs = np.fft.rfftfreq(n, d=dt)
    amps = np.abs(fft_vals) * (2.0 / max(win_sum, 1e-12))

    # Ignore DC bin (index 0)
    ac_freqs = freqs[1:]
    ac_amps = amps[1:]
    df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 0.0

    peaks_list: list[dict[str, float]] = []
    if len(ac_amps) > 0 and float(np.max(ac_amps)) > 0.0:
        pk_idx, _ = signal.find_peaks(ac_amps)
        if len(pk_idx) == 0:
            pk_idx = np.array([int(np.argmax(ac_amps))], dtype=int)
        # Sort by descending amplitude
        order = pk_idx[np.argsort(ac_amps[pk_idx])[::-1]]
        for idx in order[: max(1, int(top_k))]:
            k = int(idx)
            f_est = float(ac_freqs[k])
            a_est = float(ac_amps[k])
            # Parabolic log-magnitude sub-bin interpolation when interior peak
            if 0 < k < len(ac_amps) - 1 and ac_amps[k - 1] > 0 and ac_amps[k] > 0 and ac_amps[k + 1] > 0:
                alpha = math.log(float(ac_amps[k - 1]))
                beta = math.log(float(ac_amps[k]))
                gamma = math.log(float(ac_amps[k + 1]))
                denom = alpha - 2.0 * beta + gamma
                if abs(denom) > 1e-12:
                    delta = float(np.clip(0.5 * (alpha - gamma) / denom, -0.5, 0.5))
                    f_est = float(ac_freqs[k] + delta * df)
            peaks_list.append(
                {
                    "freq_hz": f_est,
                    "period_s": float(1.0 / f_est) if f_est > 0.0 else 0.0,
                    "amplitude": a_est,
                }
            )

    dom_freq = peaks_list[0]["freq_hz"] if peaks_list else 0.0
    dom_amp = peaks_list[0]["amplitude"] if peaks_list else 0.0
    est_period = (1.0 / dom_freq) if dom_freq > 0.0 else None

    # Logarithmic decrement damping estimation from positive decaying peaks
    min_dist = max(2, int(0.45 * est_period / dt)) if (est_period is not None and dt > 0) else 2
    sig_std = float(np.std(y_ac))
    damping_info: dict[str, Any] = {
        "available": False,
        "log_decrement": None,
        "damping_ratio": None,
        "damped_period_s": None,
        "natural_freq_hz": None,
        "num_peaks": 0,
    }
    if sig_std > 1e-12:
        t_peaks, _ = signal.find_peaks(y_ac, distance=min_dist, prominence=0.02 * sig_std)
        pos_peaks = [int(i) for i in t_peaks if y_ac[i] > 0.0]
        if len(pos_peaks) >= 2:
            pk_t = t[pos_peaks]
            pk_y = y_ac[pos_peaks]
            # Check decaying trend
            if pk_y[-1] < pk_y[0] and np.mean(np.diff(pk_y)) < 0.0:
                t_d = float(np.median(np.diff(pk_t)))
                if len(pos_peaks) >= 3:
                    # Linear fit to ln(peak_amplitude) = a - sigma * t -> delta = sigma * T_d
                    slope, _intercept = np.polyfit(pk_t - pk_t[0], np.log(pk_y), 1)
                    sigma = float(-slope)
                    log_dec = float(sigma * t_d)
                else:
                    log_dec = float(math.log(float(pk_y[0]) / float(pk_y[1])))
                if log_dec > 0.0 and t_d > 0.0:
                    zeta = float(log_dec / math.sqrt(4.0 * math.pi ** 2 + log_dec ** 2))
                    omega_d = 2.0 * math.pi / t_d
                    omega_n = omega_d / math.sqrt(max(1.0 - zeta ** 2, 1e-12))
                    damping_info = {
                        "available": True,
                        "log_decrement": log_dec,
                        "damping_ratio": zeta,
                        "damped_period_s": t_d,
                        "natural_freq_hz": float(omega_n / (2.0 * math.pi)),
                        "num_peaks": len(pos_peaks),
                    }

    return {
        "component": component,
        "column": col_name,
        "sample_count": n,
        "sample_rate_hz": float(1.0 / dt) if dt > 0.0 else 0.0,
        "duration_s": duration,
        "resampled_uniform": resampled,
        "dc_offset": y_mean,
        "dominant_freq_hz": dom_freq,
        "dominant_amplitude": dom_amp,
        "estimated_period_s": est_period,
        "peaks": peaks_list,
        "damping": damping_info,
    }


def _resolve_entity_component(db_path: Path, entity: str, component: str) -> str:
    """Resolve `component` directly if dotted, else `<entity>.<component>`."""
    if "." in component:
        return component
    candidate = f"{entity}.{component}"
    try:
        load_component_table(db_path, candidate)
        return candidate
    except FileNotFoundError:
        return component


def compare_runs(
    db_paths: dict[str, Path],
    entity: str,
    component: str = "world_pos",
    columns: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Time-interpolate multiple runs onto a common relative time grid and compute pairwise metrics."""
    if not db_paths:
        raise ValueError("db_paths must contain at least one run.")

    run_names = list(db_paths.keys())
    loaded: dict[str, dict[str, np.ndarray]] = {}
    resolved_comp_name = ""

    for name, path in db_paths.items():
        p = Path(path)
        comp_full = _resolve_entity_component(p, entity, component)
        resolved_comp_name = comp_full
        loaded[name] = load_component_table(p, comp_full)

    # Determine selected columns across runs
    first_tbl = loaded[run_names[0]]
    if columns is not None:
        canonical_cols = list(columns)
        col_map: dict[str, list[str]] = {}
        for name in run_names:
            col_map[name] = [
                resolve_column_name(loaded[name], c, resolved_comp_name) for c in canonical_cols
            ]
    else:
        common_numeric = [
            c
            for c, arr in first_tbl.items()
            if c not in ("time_s", "time_us")
            and np.issubdtype(arr.dtype, np.number)
            and all(c in loaded[rn] for rn in run_names[1:])
        ]
        if not common_numeric:
            raise ValueError(f"No common numeric columns found for component '{resolved_comp_name}'.")
        canonical_cols = common_numeric
        col_map = {name: list(common_numeric) for name in run_names}

    t_start = max(float(loaded[name]["time_s"][0]) for name in run_names)
    t_end = min(float(loaded[name]["time_s"][-1]) for name in run_names)
    if t_end < t_start:
        raise ValueError(f"Runs have no overlapping relative time span ({t_start}..{t_end}).")

    max_len = max(len(loaded[name]["time_s"]) for name in run_names)
    n_grid = min(max(max_len, 2), 20000)
    t_common = np.linspace(t_start, t_end, n_grid) if t_end > t_start else np.array([t_start])

    interp_data: dict[str, np.ndarray] = {}
    run_summaries: dict[str, dict[str, Any]] = {}

    for name in run_names:
        tbl = loaded[name]
        t = tbl["time_s"]
        mat_cols = []
        col_summary: dict[str, dict[str, float]] = {}
        for canon, actual in zip(canonical_cols, col_map[name]):
            arr = tbl[actual].astype(np.float64, copy=False)
            interp_col = np.interp(t_common, t, arr)
            mat_cols.append(interp_col)
            col_summary[canon] = {
                "initial": float(arr[0]),
                "final": float(arr[-1]),
                "min": float(np.min(arr)),
                "max": float(np.max(arr)),
                "mean": float(np.mean(arr)),
            }
        interp_data[name] = np.column_stack(mat_cols)
        run_summaries[name] = {
            "rows": int(len(t)),
            "duration_s": float(t[-1] - t[0]) if len(t) >= 2 else 0.0,
            "columns": col_summary,
        }

    pairwise: dict[str, dict[str, Any]] = {}
    for i in range(len(run_names)):
        for j in range(i + 1, len(run_names)):
            a_name, b_name = run_names[i], run_names[j]
            diff = interp_data[b_name] - interp_data[a_name]
            vec_err = np.linalg.norm(diff, axis=1)
            l2_rmse = float(np.sqrt(np.mean(vec_err ** 2)))
            linf_max = float(np.max(np.abs(diff)))
            max_vec_err = float(np.max(vec_err))
            per_col: dict[str, dict[str, float]] = {}
            for k, canon in enumerate(canonical_cols):
                d_k = diff[:, k]
                scale_k = max(float(np.max(np.abs(interp_data[a_name][:, k]))), 1e-12)
                rmse_k = float(np.sqrt(np.mean(d_k ** 2)))
                per_col[canon] = {
                    "rmse": rmse_k,
                    "max_abs_diff": float(np.max(np.abs(d_k))),
                    "final_delta": float(d_k[-1]),
                    "rel_rmse": float(rmse_k / scale_k),
                }
            pairwise[f"{a_name}__vs__{b_name}"] = {
                "run_a": a_name,
                "run_b": b_name,
                "l2_rmse": l2_rmse,
                "linf_max_dev": linf_max,
                "max_vec_err": max_vec_err,
                "per_column": per_col,
            }

    return {
        "entity": entity,
        "component": resolved_comp_name,
        "columns": canonical_cols,
        "overlap_time_s": [t_start, t_end],
        "grid_points": int(len(t_common)),
        "runs": run_summaries,
        "pairwise": pairwise,
    }


def check_convergence(
    coarse_db: Path,
    fine_db: Path,
    entity: str,
    component: str = "world_pos",
) -> dict[str, Any]:
    """Compare coarse vs fine timestep runs over overlapping relative time for discretization error."""
    coarse_p = Path(coarse_db)
    fine_p = Path(fine_db)
    comp_c = _resolve_entity_component(coarse_p, entity, component)
    comp_f = _resolve_entity_component(fine_p, entity, component)

    tbl_c = load_component_table(coarse_p, comp_c)
    tbl_f = load_component_table(fine_p, comp_f)

    t_c = tbl_c["time_s"]
    t_f = tbl_f["time_s"]
    t_start = max(float(t_c[0]), float(t_f[0]))
    t_end = min(float(t_c[-1]), float(t_f[-1]))
    if t_end < t_start:
        raise ValueError(f"Coarse and fine runs have no overlapping time span ({t_start}..{t_end}).")

    mask = (t_c >= t_start - 1e-12) & (t_c <= t_end + 1e-12)
    t_eval = t_c[mask]
    if len(t_eval) == 0:
        raise ValueError("No coarse timestamps fall inside the overlapping time window.")

    common_cols = [
        c
        for c, arr in tbl_c.items()
        if c not in ("time_s", "time_us")
        and np.issubdtype(arr.dtype, np.number)
        and c in tbl_f
    ]
    if not common_cols:
        raise ValueError(f"No common numeric columns between coarse and fine runs for '{comp_c}'.")

    # Prefer spatial position columns (x, y, z) for primary convergence norm when comparing world_pos
    pos_cols = [c for c in common_cols if c.endswith(("_x", "_y", "_z"))]
    norm_cols = pos_cols if (len(pos_cols) == 3 and component.endswith("world_pos")) else common_cols

    diff_mat = []
    ref_mat = []
    per_column: dict[str, dict[str, float]] = {}

    for col in common_cols:
        y_c = tbl_c[col].astype(np.float64, copy=False)[mask]
        y_f_interp = np.interp(t_eval, t_f, tbl_f[col].astype(np.float64, copy=False))
        d = y_c - y_f_interp
        rmse_c = float(np.sqrt(np.mean(d ** 2)))
        max_c = float(np.max(np.abs(d)))
        scale_c = max(float(np.max(np.abs(y_f_interp))), float(np.ptp(y_f_interp)), 1e-12)
        per_column[col] = {
            "rmse": rmse_c,
            "max_abs_err": max_c,
            "rel_err": float(max_c / scale_c),
        }
        if col in norm_cols:
            diff_mat.append(d)
            ref_mat.append(y_f_interp)

    diff_arr = np.column_stack(diff_mat)
    ref_arr = np.column_stack(ref_mat)
    vec_err = np.linalg.norm(diff_arr, axis=1)
    rmse = float(np.sqrt(np.mean(vec_err ** 2)))
    max_abs_err = float(np.max(vec_err))
    ref_scale = max(float(np.max(np.linalg.norm(ref_arr, axis=1))), float(np.ptp(ref_arr)), 1e-12)
    rel_err = float(max_abs_err / ref_scale)
    rel_rmse = float(rmse / ref_scale)

    def _read_dt(db: Path) -> Optional[float]:
        try:
            dt_tbl = load_component_table(db, "globals.simulation_time_step")
            cols = [c for c in dt_tbl if c not in ("time_s", "time_us")]
            return float(dt_tbl[cols[0]][0]) if cols else None
        except Exception:
            return None

    coarse_dt = _read_dt(coarse_p)
    fine_dt = _read_dt(fine_p)
    dt_ratio = (coarse_dt / fine_dt) if (coarse_dt and fine_dt and fine_dt > 0) else None

    return {
        "entity": entity,
        "component": comp_c,
        "coarse_dt": coarse_dt,
        "fine_dt": fine_dt,
        "dt_ratio": dt_ratio,
        "overlap_time_s": [t_start, t_end],
        "samples_compared": int(len(t_eval)),
        "norm_columns": norm_cols,
        "rmse": rmse,
        "max_abs_err": max_abs_err,
        "rel_err": rel_err,
        "rel_rmse": rel_rmse,
        "per_column": per_column,
    }


def _detect_ground_discontinuity_idx(pos: np.ndarray, vel: np.ndarray) -> Optional[int]:
    """Detect first index where a ground-contact clamp/bounce alters vz at z <= 0."""
    z = pos[:, 2]
    vz = vel[:, 2]
    for k in range(1, len(z)):
        if z[k] <= 0.0 and (vz[k - 1] < -1e-6) and (vz[k] >= -1e-6 or vz[k] > vz[k - 1] + 0.5):
            return k
    return None


def scipy_crosscheck(
    case_type: str,
    params: dict[str, Any],
    db_path: Path,
    entity: str,
    export_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Compare Elodin trajectory against an independent SciPy DOP853 ODE reference solver."""
    exp_dir = ensure_parquet_export(db_path, export_dir=export_dir)
    time_s, pos, _quat, vel, _omega = _load_entity_kinematics(db_path, entity, export_dir=exp_dir)
    if len(time_s) < 2:
        raise ValueError(f"Entity '{entity}' needs at least 2 samples for scipy_crosscheck.")

    inertia_data = extract_inertia_data(db_path, entity, export_dir=exp_dir)
    inferred_mass = float(inertia_data["mass"][0]) if inertia_data is not None else 1.0
    mass = float(params.get("mass", inferred_mass))

    r0 = np.asarray(params.get("r0", pos[0]), dtype=np.float64)
    v0 = np.asarray(params.get("v0", vel[0]), dtype=np.float64)

    case = case_type.lower().strip()
    t_eval = time_s
    pos_cmp = pos
    vel_cmp = vel

    # For ground-clamped/bouncing templates, compare airborne segment before discontinuous impact
    if case in ("projectile_drag", "free_fall", "rocket_vertical"):
        if params.get("stop_at_ground", False):
            # Cut at first downward z <= 0 after takeoff
            idx_list = [k for k in range(1, len(pos)) if pos[k - 1, 2] > 0.0 and pos[k, 2] <= 0.0]
            if idx_list:
                cut = idx_list[0]
                t_eval, pos_cmp, vel_cmp = time_s[:cut], pos[:cut], vel[:cut]
        else:
            disc_idx = _detect_ground_discontinuity_idx(pos, vel)
            if disc_idx is not None and disc_idx >= 2:
                t_eval, pos_cmp, vel_cmp = time_s[:disc_idx], pos[:disc_idx], vel[:disc_idx]

    t_span = (float(t_eval[0]), float(t_eval[-1]))

    if case == "free_fall":
        g = float(params.get("gravity", params.get("g", 9.81)))

        def rhs(_t: float, y: np.ndarray) -> np.ndarray:
            return np.array([y[3], y[4], y[5], 0.0, 0.0, -g], dtype=np.float64)

        sol = integrate.solve_ivp(rhs, t_span, np.concatenate([r0, v0]), method="DOP853", t_eval=t_eval, rtol=1e-10, atol=1e-12)
        pos_ref = sol.y[0:3, :].T
        vel_ref = sol.y[3:6, :].T

    elif case == "projectile_drag":
        g = float(params.get("gravity", params.get("g", 9.81)))
        cd = float(params.get("cd", 0.47))
        area = float(params.get("area", 0.0314))
        rho = float(params.get("rho", 1.225))
        drag_k = 0.5 * rho * cd * area / mass

        def rhs(_t: float, y: np.ndarray) -> np.ndarray:
            v = y[3:6]
            spd = float(np.linalg.norm(v))
            a = np.array([0.0, 0.0, -g], dtype=np.float64) - drag_k * spd * v
            return np.concatenate([v, a])

        sol = integrate.solve_ivp(rhs, t_span, np.concatenate([r0, v0]), method="DOP853", t_eval=t_eval, rtol=1e-10, atol=1e-12)
        pos_ref = sol.y[0:3, :].T
        vel_ref = sol.y[3:6, :].T

    elif case == "two_body_orbit":
        mu = float(params.get("central_mu", params.get("mu", MU_EARTH_M3_S2)))
        enable_j2 = bool(params.get("enable_j2", False))
        j2_coeff = float(params.get("j2", J2_EARTH))
        r_planet = float(params.get("planet_radius_m", R_EARTH_M))

        def rhs(_t: float, y: np.ndarray) -> np.ndarray:
            r_vec = y[0:3]
            r_norm = max(float(np.linalg.norm(r_vec)), 1.0)
            a = -mu * r_vec / (r_norm ** 3)
            if enable_j2:
                rx, ry, rz = r_vec[0], r_vec[1], r_vec[2]
                factor = -1.5 * j2_coeff * mu * (r_planet ** 2) / (r_norm ** 5)
                z2_r2 = 5.0 * (rz * rz) / (r_norm * r_norm)
                a = a + factor * np.array([rx * (1.0 - z2_r2), ry * (1.0 - z2_r2), rz * (3.0 - z2_r2)])
            return np.concatenate([y[3:6], a])

        sol = integrate.solve_ivp(rhs, t_span, np.concatenate([r0, v0]), method="DOP853", t_eval=t_eval, rtol=1e-10, atol=1e-12)
        pos_ref = sol.y[0:3, :].T
        vel_ref = sol.y[3:6, :].T

    elif case == "damped_oscillator":
        k_spring = float(params.get("k", params.get("spring_k", 18.0)))
        c_damp = float(params.get("c", params.get("damping_c", 0.0)))
        rest = np.asarray(params.get("rest_pos", [0.0, 0.0, 0.0]), dtype=np.float64)

        def rhs(_t: float, y: np.ndarray) -> np.ndarray:
            r_vec = y[0:3]
            v_vec = y[3:6]
            a = (-k_spring * (r_vec - rest) - c_damp * v_vec) / mass
            return np.concatenate([v_vec, a])

        sol = integrate.solve_ivp(rhs, t_span, np.concatenate([r0, v0]), method="DOP853", t_eval=t_eval, rtol=1e-10, atol=1e-12)
        pos_ref = sol.y[0:3, :].T
        vel_ref = sol.y[3:6, :].T

    elif case == "pd_altitude_hold":
        g = float(params.get("gravity", params.get("g", 9.81)))
        target_z = float(params.get("target_z", 10.0))
        kp = float(params.get("kp", 14.0))
        kd = float(params.get("kd", 8.0))
        ki = float(params.get("ki", 0.0))
        max_thrust = float(params.get("max_thrust", float("inf")))
        drag_coeff = float(params.get("drag_coeff", 0.0))
        ie_limit = float(params.get("ie_limit", 15.0))

        def rhs(_t: float, y: np.ndarray) -> np.ndarray:
            r_vec = y[0:3]
            v_vec = y[3:6]
            ie = float(np.clip(y[6], -ie_limit, ie_limit))
            err_z = target_z - r_vec[2]
            cmd = mass * g + kp * err_z + ki * ie - kd * v_vec[2]
            cmd = float(np.clip(cmd, 0.0, max_thrust))
            a = (np.array([0.0, 0.0, cmd - mass * g]) - drag_coeff * v_vec) / mass
            # Anti-windup derivative
            die = err_z
            if (ie >= ie_limit and err_z > 0.0) or (ie <= -ie_limit and err_z < 0.0):
                die = 0.0
            return np.concatenate([v_vec, a, np.array([die])])

        y0 = np.concatenate([r0, v0, np.array([0.0])])
        sol = integrate.solve_ivp(rhs, t_span, y0, method="DOP853", t_eval=t_eval, rtol=1e-10, atol=1e-12)
        pos_ref = sol.y[0:3, :].T
        vel_ref = sol.y[3:6, :].T

    elif case == "rocket_vertical":
        dry_mass = float(params.get("dry_mass", 12.0))
        prop_mass = float(params.get("prop_mass", 8.0))
        thrust_n = float(params.get("thrust_n", 600.0))
        burn_time_s = float(params.get("burn_time_s", 4.0))
        cd = float(params.get("cd", 0.35))
        area = float(params.get("area", 0.02))
        rho = float(params.get("rho", 1.225))
        g = float(params.get("gravity", params.get("g", 9.81)))

        def make_rhs(burning: bool):
            def rhs(t_cur: float, y: np.ndarray) -> np.ndarray:
                v_vec = y[3:6]
                spd = float(np.linalg.norm(v_vec))
                frac = float(np.clip(1.0 - t_cur / max(burn_time_s, 1e-6), 0.0, 1.0)) if burning else 0.0
                m_cur = dry_mass + prop_mass * frac
                thr = thrust_n if burning else 0.0
                drag = -0.5 * rho * cd * area * spd * v_vec
                a = np.array([0.0, 0.0, thr / m_cur - g]) + drag / m_cur
                return np.concatenate([v_vec, a])

            return rhs

        t0, t1 = t_span
        y0 = np.concatenate([r0, v0])
        if t0 < burn_time_s < t1:
            mask_burn = t_eval <= burn_time_s
            mask_coast = ~mask_burn
            t_burn_eval = t_eval[mask_burn]
            sol1 = integrate.solve_ivp(
                make_rhs(True),
                (t0, burn_time_s),
                y0,
                method="DOP853",
                t_eval=t_burn_eval if len(t_burn_eval) > 0 else None,
                rtol=1e-10,
                atol=1e-12,
            )
            # Get exact state at burn_time_s
            sol_end = integrate.solve_ivp(make_rhs(True), (t0, burn_time_s), y0, method="DOP853", rtol=1e-10, atol=1e-12)
            y_burn_end = sol_end.y[:, -1]
            t_coast_eval = t_eval[mask_coast]
            sol2 = integrate.solve_ivp(
                make_rhs(False),
                (burn_time_s, t1),
                y_burn_end,
                method="DOP853",
                t_eval=t_coast_eval,
                rtol=1e-10,
                atol=1e-12,
            )
            pos_ref = np.vstack([sol1.y[0:3, :].T, sol2.y[0:3, :].T])
            vel_ref = np.vstack([sol1.y[3:6, :].T, sol2.y[3:6, :].T])
        else:
            burning = t1 <= burn_time_s
            sol = integrate.solve_ivp(make_rhs(burning), t_span, y0, method="DOP853", t_eval=t_eval, rtol=1e-10, atol=1e-12)
            pos_ref = sol.y[0:3, :].T
            vel_ref = sol.y[3:6, :].T

    else:
        supported = (
            "free_fall",
            "projectile_drag",
            "two_body_orbit",
            "damped_oscillator",
            "pd_altitude_hold",
            "rocket_vertical",
        )
        raise ValueError(f"Unknown scipy_crosscheck case_type '{case_type}'. Supported: {supported}")

    pos_err = np.linalg.norm(pos_cmp - pos_ref, axis=1)
    vel_err = np.linalg.norm(vel_cmp - vel_ref, axis=1)
    max_pos_error = float(np.max(pos_err))
    rmse_pos_error = float(np.sqrt(np.mean(pos_err ** 2)))
    max_vel_error = float(np.max(vel_err))
    rmse_vel_error = float(np.sqrt(np.mean(vel_err ** 2)))

    char_scale = max(
        float(np.max(np.linalg.norm(pos_ref, axis=1))),
        float(np.ptp(pos_ref)),
        1.0,
    )
    rel_pos_error = float(max_pos_error / char_scale)

    if "tolerance" in params and params["tolerance"] is not None:
        tol = float(params["tolerance"])
        passed_tol = max_pos_error <= tol
    elif "rel_tolerance" in params and params["rel_tolerance"] is not None:
        rel_tol = float(params["rel_tolerance"])
        tol = rel_tol * char_scale
        passed_tol = rel_pos_error <= rel_tol
    else:
        tol = max(1e-2, 1e-3 * char_scale)
        passed_tol = max_pos_error <= tol

    return {
        "case_type": case,
        "entity": entity,
        "solver": "scipy.integrate.solve_ivp(DOP853)",
        "samples_compared": int(len(t_eval)),
        "time_span_s": [float(t_eval[0]), float(t_eval[-1])],
        "max_pos_error": max_pos_error,
        "rmse_pos_error": rmse_pos_error,
        "rel_pos_error": rel_pos_error,
        "max_vel_error": max_vel_error,
        "rmse_vel_error": rmse_vel_error,
        "tolerance_used": float(tol),
        "passed_tolerance": bool(passed_tol),
    }


def _extract_nested_value(record: dict[str, Any], key: str) -> Any:
    """Resolve a direct, nested dot-path, `metrics`, or `params` value from a sweep run dict."""
    if key in record:
        return record[key]
    for sub in ("metrics", "params"):
        sub_d = record.get(sub)
        if isinstance(sub_d, dict) and key in sub_d:
            return sub_d[key]
    # Dot-path lookup across record, metrics, params
    if "." in key:
        parts = key.split(".")
        for root in (record, record.get("metrics"), record.get("params")):
            cur: Any = root
            for part in parts:
                if isinstance(cur, dict) and part in cur:
                    cur = cur[part]
                else:
                    cur = None
                    break
            if cur is not None:
                return cur
    return None


def analyze_sweep(
    runs: list[dict[str, Any]],
    metric_key: str,
    objective: str = "minimize",
    secondary_metric_key: Optional[str] = None,
    secondary_objective: str = "minimize",
) -> dict[str, Any]:
    """Compute sweep distribution stats, Pearson/Spearman parameter sensitivity, best/worst, and Pareto frontier."""
    obj = objective.lower().strip()
    if obj not in ("minimize", "maximize"):
        raise ValueError(f"objective must be 'minimize' or 'maximize'; got '{objective}'.")
    sec_obj = secondary_objective.lower().strip()
    if sec_obj not in ("minimize", "maximize"):
        raise ValueError(f"secondary_objective must be 'minimize' or 'maximize'; got '{secondary_objective}'.")

    valid_entries: list[tuple[str, float, dict[str, Any], dict[str, Any]]] = []
    for idx, run in enumerate(runs):
        run_id = str(run.get("run_id", f"run_{idx}"))
        val = _finite_float(_extract_nested_value(run, metric_key))
        if val is None:
            continue
        params_dict = run.get("params") if isinstance(run.get("params"), dict) else {}
        valid_entries.append((run_id, val, params_dict, run))

    count = len(runs)
    valid_count = len(valid_entries)
    if valid_count == 0:
        return {
            "metric_key": metric_key,
            "objective": obj,
            "count": count,
            "valid_count": 0,
            "stats": None,
            "best_run_id": None,
            "best_value": None,
            "worst_run_id": None,
            "worst_value": None,
            "sensitivity": {},
            "pareto_frontier": [] if secondary_metric_key else None,
        }

    vals = np.array([e[1] for e in valid_entries], dtype=np.float64)
    dist_stats = {
        "count": count,
        "valid_count": valid_count,
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals)),
        "min": float(np.min(vals)),
        "p50": float(np.percentile(vals, 50)),
        "p95": float(np.percentile(vals, 95)),
        "max": float(np.max(vals)),
    }

    if obj == "minimize":
        best_i = int(np.argmin(vals))
        worst_i = int(np.argmax(vals))
    else:
        best_i = int(np.argmax(vals))
        worst_i = int(np.argmin(vals))

    best_entry = valid_entries[best_i]
    worst_entry = valid_entries[worst_i]

    # Collect numeric parameter keys for sensitivity analysis
    excluded_top = {
        metric_key,
        secondary_metric_key,
        "run_id",
        "exit_code",
        "port",
        "wall_time_s",
        "success",
    }
    param_keys: set[str] = set()
    for _rid, _val, p_dict, raw_run in valid_entries:
        for k, v in p_dict.items():
            if not isinstance(v, bool) and _finite_float(v) is not None:
                param_keys.add(k)
        if not p_dict:
            for k, v in raw_run.items():
                if k not in excluded_top and not isinstance(v, bool) and _finite_float(v) is not None:
                    param_keys.add(k)

    sensitivity: dict[str, dict[str, Any]] = {}
    for pkey in sorted(param_keys):
        xs: list[float] = []
        ys: list[float] = []
        for _rid, yval, p_dict, raw_run in valid_entries:
            raw_x = p_dict.get(pkey) if pkey in p_dict else raw_run.get(pkey)
            fx = _finite_float(raw_x)
            if fx is not None:
                xs.append(fx)
                ys.append(yval)
        if len(xs) >= 3:
            x_arr = np.asarray(xs, dtype=np.float64)
            y_arr = np.asarray(ys, dtype=np.float64)
            if float(np.std(x_arr)) > 0.0 and float(np.std(y_arr)) > 0.0:
                pr = stats.pearsonr(x_arr, y_arr)
                sr = stats.spearmanr(x_arr, y_arr)
                sensitivity[pkey] = {
                    "n": len(xs),
                    "pearson_r": _finite_float(pr.statistic),
                    "pearson_p": _finite_float(pr.pvalue),
                    "spearman_rho": _finite_float(sr.statistic),
                    "spearman_p": _finite_float(sr.pvalue),
                }

    # Sort sensitivity dict by descending |spearman_rho|
    sensitivity = dict(
        sorted(
            sensitivity.items(),
            key=lambda kv: abs(kv[1].get("spearman_rho") or 0.0),
            reverse=True,
        )
    )

    pareto_frontier: Optional[list[dict[str, Any]]] = None
    if secondary_metric_key is not None:
        pts: list[tuple[str, float, float, dict[str, Any]]] = []
        for rid, m1, p_dict, raw_run in valid_entries:
            m2 = _finite_float(_extract_nested_value(raw_run, secondary_metric_key))
            if m2 is not None:
                pts.append((rid, m1, m2, p_dict))
        s1 = 1.0 if obj == "minimize" else -1.0
        s2 = 1.0 if sec_obj == "minimize" else -1.0
        pareto: list[dict[str, Any]] = []
        for i, (rid_i, a1, a2, p_i) in enumerate(pts):
            dominated = False
            for j, (_rid_j, b1, b2, _p_j) in enumerate(pts):
                if i == j:
                    continue
                if (s1 * b1 <= s1 * a1 and s2 * b2 <= s2 * a2) and (
                    s1 * b1 < s1 * a1 or s2 * b2 < s2 * a2
                ):
                    dominated = True
                    break
            if not dominated:
                pareto.append(
                    {
                        "run_id": rid_i,
                        metric_key: a1,
                        secondary_metric_key: a2,
                        "params": p_i,
                    }
                )
        pareto.sort(key=lambda item: s1 * float(item[metric_key]))
        pareto_frontier = pareto

    return {
        "metric_key": metric_key,
        "objective": obj,
        "count": count,
        "valid_count": valid_count,
        "stats": dist_stats,
        "best_run_id": best_entry[0],
        "best_value": best_entry[1],
        "best_params": best_entry[2],
        "worst_run_id": worst_entry[0],
        "worst_value": worst_entry[1],
        "worst_params": worst_entry[2],
        "sensitivity": sensitivity,
        "pareto_frontier": pareto_frontier,
    }


def analyze_step_response(
    db_path: Path,
    entity: str,
    target_value: float,
    axis: str = "z",
    settling_band_pct: float = 2.0,
    export_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Compute step-response rise time, settling time, peak overshoot %, steady-state error, and final value."""
    kin = analyze_kinematics(
        db_path=db_path,
        entity=entity,
        target_value=float(target_value),
        axis=axis,
        export_dir=export_dir,
        settling_band_pct=settling_band_pct,
    )
    sr = dict(kin["step_response"])
    sr["entity"] = entity
    sr["row_count"] = kin["row_count"]
    sr["duration_s"] = kin["duration_s"]
    sr["rise_time_s"] = sr["rise_time_10_90_s"]
    sr["peak_overshoot_pct"] = sr["overshoot_pct"]
    return sr


def _select_aligned_component_columns(
    truth_tbl: dict[str, np.ndarray],
    truth_comp: str,
    other_tbl: dict[str, np.ndarray],
    other_comp: str,
    columns: Optional[list[str]] = None,
) -> tuple[list[str], list[str], list[str]]:
    """Resolve matching numeric columns between truth and estimate/measurement component tables."""
    if columns is not None and len(columns) > 0:
        canon = [str(c) for c in columns]
        t_cols = [resolve_column_name(truth_tbl, c, truth_comp) for c in canon]
        o_cols = [resolve_column_name(other_tbl, c, other_comp) for c in canon]
        return canon, t_cols, o_cols

    t_num = [
        c for c, arr in truth_tbl.items()
        if c not in ("time_s", "time_us") and np.issubdtype(arr.dtype, np.number)
    ]
    o_num = [
        c for c, arr in other_tbl.items()
        if c not in ("time_s", "time_us") and np.issubdtype(arr.dtype, np.number)
    ]
    if not t_num or not o_num:
        raise ValueError(
            f"No numeric columns available for estimation error ({truth_comp}: {t_num}, {other_comp}: {o_num})."
        )

    # Common case: truth is SpatialTransform (*.world_pos with 7 cols) and estimate is a 3D position vector
    if len(t_num) == 7 and len(o_num) == 3 and truth_comp.lower().endswith("world_pos"):
        t_xyz = [resolve_column_name(truth_tbl, ax, truth_comp) for ax in ("x", "y", "z")]
        try:
            o_xyz = [resolve_column_name(other_tbl, ax, other_comp) for ax in ("x", "y", "z")]
        except KeyError:
            o_xyz = o_num
        return ["x", "y", "z"], t_xyz, o_xyz

    # Common case: truth is SpatialMotion (*.world_vel with 6 cols) and estimate is a 3D velocity vector
    if len(t_num) == 6 and len(o_num) == 3 and truth_comp.lower().endswith("world_vel"):
        t_xyz = [resolve_column_name(truth_tbl, ax, truth_comp) for ax in ("x", "y", "z")]
        try:
            o_xyz = [resolve_column_name(other_tbl, ax, other_comp) for ax in ("x", "y", "z")]
        except KeyError:
            o_xyz = o_num
        return ["x", "y", "z"], t_xyz, o_xyz

    if len(t_num) == len(o_num):
        if len(t_num) == 1:
            return ["value"], t_num, o_num
        labels = [c.split("_")[-1] if "_" in c else f"c{i}" for i, c in enumerate(t_num)]
        return labels, t_num, o_num

    raise ValueError(
        f"Column count mismatch between truth '{truth_comp}' ({len(t_num)} cols: {t_num}) and "
        f"'{other_comp}' ({len(o_num)} cols: {o_num}). Specify explicit `columns=[...]`."
    )


def _load_component_or_column_spec(
    db_path: Path,
    spec: str,
    exp_dir: Path,
) -> tuple[dict[str, np.ndarray], str]:
    """Load a component table, or gracefully resolve column-qualified shorthand like `hover.world_pos_z` / `hover.world_pos:z` / `hover.kf_state_0`."""
    try:
        return load_component_table(db_path, spec, export_dir=exp_dir), spec
    except FileNotFoundError:
        pass

    avail = list_exported_components(db_path, export_dir=exp_dir)
    spec_low = spec.strip().lower()
    # Try explicit delimiters `:` or `.` or `_` matching a known exported component prefix
    for info in sorted(avail, key=lambda c: len(c["component"]), reverse=True):
        cname = str(info["component"])
        cname_low = cname.lower()
        if spec_low.startswith(cname_low) and len(spec_low) > len(cname_low):
            sep = spec_low[len(cname_low)]
            if sep in (":", ".", "_"):
                col_hint = spec[len(cname) + 1 :]
                tbl = load_component_table(db_path, cname, export_dir=exp_dir)
                # Try exact column name (`hover.world_pos_z`) or suffix (`z`, `0`)
                resolved = None
                if spec in tbl:
                    resolved = spec
                else:
                    try:
                        resolved = resolve_column_name(tbl, cname, col_hint)
                    except KeyError:
                        resolved = None
                if resolved is not None and resolved in tbl:
                    proj = {
                        "time_s": tbl["time_s"],
                        "time_us": tbl.get("time_us", np.zeros_like(tbl["time_s"])),
                        spec: tbl[resolved],
                    }
                    return proj, spec

    # Fallback: raise the standard informative FileNotFoundError
    return load_component_table(db_path, spec, export_dir=exp_dir), spec


def analyze_estimation_error(
    db_path: Path,
    truth_component: str,
    estimate_component: str,
    measurement_component: Optional[str] = None,
    columns: Optional[list[str]] = None,
    export_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Compute RMSE/MAE of state estimate vs truth and optional noise-reduction factor vs raw measurement."""
    exp_dir = ensure_parquet_export(db_path, export_dir=export_dir)
    truth_tbl, truth_name = _load_component_or_column_spec(db_path, truth_component, exp_dir)
    est_tbl, est_name = _load_component_or_column_spec(db_path, estimate_component, exp_dir)

    t_truth = truth_tbl["time_s"].astype(np.float64, copy=False)
    if len(t_truth) == 0:
        raise ValueError(f"Truth component '{truth_component}' has 0 rows.")

    canon_cols, t_cols, e_cols = _select_aligned_component_columns(
        truth_tbl, truth_name, est_tbl, est_name, columns=columns
    )
    truth_mat = np.column_stack([truth_tbl[c].astype(np.float64, copy=False) for c in t_cols])
    est_raw = np.column_stack([est_tbl[c].astype(np.float64, copy=False) for c in e_cols])
    est_mat = _align_series(t_truth, est_tbl["time_s"].astype(np.float64, copy=False), est_raw)

    est_diff = est_mat - truth_mat
    est_norms = np.linalg.norm(est_diff, axis=1)
    est_rmse = float(np.sqrt(np.mean(est_norms ** 2)))
    est_mae = float(np.mean(est_norms))
    est_max_err = float(np.max(est_norms))
    est_final_err = float(est_norms[-1])

    per_column: dict[str, dict[str, Any]] = {}
    for idx, cname in enumerate(canon_cols):
        d = est_diff[:, idx]
        per_column[cname] = {
            "est_rmse": float(np.sqrt(np.mean(d ** 2))),
            "est_mae": float(np.mean(np.abs(d))),
            "est_max_abs_err": float(np.max(np.abs(d))),
            "est_bias": float(np.mean(d)),
            "est_final_err": float(d[-1]),
        }

    raw_rmse: Optional[float] = None
    raw_mae: Optional[float] = None
    raw_max_err: Optional[float] = None
    rmse_reduction_factor: Optional[float] = None
    mae_reduction_factor: Optional[float] = None
    rmse_improvement_pct: Optional[float] = None

    if measurement_component:
        meas_tbl, meas_name = _load_component_or_column_spec(db_path, measurement_component, exp_dir)
        _mc, _tc, m_cols = _select_aligned_component_columns(
            truth_tbl, truth_name, meas_tbl, meas_name, columns=columns
        )
        meas_raw = np.column_stack([meas_tbl[c].astype(np.float64, copy=False) for c in m_cols])
        meas_mat = _align_series(t_truth, meas_tbl["time_s"].astype(np.float64, copy=False), meas_raw)
        raw_diff = meas_mat - truth_mat
        raw_norms = np.linalg.norm(raw_diff, axis=1)
        raw_rmse = float(np.sqrt(np.mean(raw_norms ** 2)))
        raw_mae = float(np.mean(raw_norms))
        raw_max_err = float(np.max(raw_norms))
        rmse_reduction_factor = float(raw_rmse / max(est_rmse, 1e-15))
        mae_reduction_factor = float(raw_mae / max(est_mae, 1e-15))
        rmse_improvement_pct = float((1.0 - est_rmse / max(raw_rmse, 1e-15)) * 100.0)
        for idx, cname in enumerate(canon_cols):
            rd = raw_diff[:, idx]
            c_raw_rmse = float(np.sqrt(np.mean(rd ** 2)))
            per_column[cname]["raw_rmse"] = c_raw_rmse
            per_column[cname]["raw_mae"] = float(np.mean(np.abs(rd)))
            per_column[cname]["rmse_reduction_factor"] = float(
                c_raw_rmse / max(per_column[cname]["est_rmse"], 1e-15)
            )

    return {
        "truth_component": truth_component,
        "estimate_component": estimate_component,
        "measurement_component": measurement_component,
        "columns": canon_cols,
        "samples": int(len(t_truth)),
        "duration_s": float(t_truth[-1] - t_truth[0]) if len(t_truth) >= 2 else 0.0,
        "est_rmse": est_rmse,
        "est_mae": est_mae,
        "est_max_error": est_max_err,
        "est_final_error": est_final_err,
        "raw_rmse": raw_rmse,
        "raw_mae": raw_mae,
        "raw_max_error": raw_max_err,
        "rmse_reduction_factor": rmse_reduction_factor,
        "mae_reduction_factor": mae_reduction_factor,
        "rmse_improvement_pct": rmse_improvement_pct,
        "per_column": per_column,
    }


def analyze_monte_carlo_dispersion(
    runs_data: list[dict[str, Any]],
    metric_key: str,
    target_value: Optional[float] = None,
    pass_min: Optional[float] = None,
    pass_max: Optional[float] = None,
) -> dict[str, Any]:
    """Compute stochastic Monte Carlo dispersion statistics, 3-sigma bounds, pass rate, and Spearman sensitivities."""
    n_trials = len(runs_data)
    valid_entries: list[tuple[str, float, dict[str, Any], dict[str, Any]]] = []
    for idx, run in enumerate(runs_data):
        if run.get("success") is False:
            continue
        rid = str(run.get("run_id", f"trial_{idx}"))
        val = _finite_float(_extract_nested_value(run, metric_key))
        if val is None:
            continue
        p_dict = run.get("params") if isinstance(run.get("params"), dict) else {}
        valid_entries.append((rid, val, p_dict, run))

    n_succeeded = len(valid_entries)
    if n_succeeded == 0:
        return {
            "metric_key": metric_key,
            "n_trials": n_trials,
            "n_succeeded": 0,
            "mean": None,
            "std": None,
            "median": None,
            "min": None,
            "max": None,
            "p05": None,
            "p50": None,
            "p95": None,
            "three_sigma_halfwidth": None,
            "pass_rate": None,
            "sensitivity": {},
        }

    vals = np.array([e[1] for e in valid_entries], dtype=np.float64)
    mean_v = float(np.mean(vals))
    std_v = float(np.std(vals, ddof=1)) if n_succeeded >= 2 else 0.0
    p05_v = float(np.percentile(vals, 5))
    p50_v = float(np.percentile(vals, 50))
    p95_v = float(np.percentile(vals, 95))
    three_sigma = float(3.0 * std_v)

    pass_rate: Optional[float] = None
    n_passed: Optional[int] = None
    if pass_min is not None or pass_max is not None:
        n_passed = sum(
            1
            for v in vals
            if (pass_min is None or v >= float(pass_min)) and (pass_max is None or v <= float(pass_max))
        )
        pass_rate = float(n_passed / n_succeeded)

    target_metrics: dict[str, Any] = {}
    if target_value is not None:
        tv = float(target_value)
        errs = vals - tv
        target_metrics = {
            "target_value": tv,
            "mean_bias": float(mean_v - tv),
            "rmse_to_target": float(np.sqrt(np.mean(errs ** 2))),
            "cep50": float(np.percentile(np.abs(errs), 50)),
        }

    # Spearman rank correlation sensitivity per randomized parameter
    param_keys: set[str] = set()
    for _rid, _val, p_dict, _raw in valid_entries:
        for k, v in p_dict.items():
            if not isinstance(v, bool) and _finite_float(v) is not None:
                param_keys.add(k)

    sensitivity: dict[str, dict[str, Any]] = {}
    for pkey in sorted(param_keys):
        xs: list[float] = []
        ys: list[float] = []
        for _rid, yval, p_dict, _raw in valid_entries:
            fx = _finite_float(p_dict.get(pkey))
            if fx is not None:
                xs.append(fx)
                ys.append(yval)
        if len(xs) >= 3:
            x_arr = np.asarray(xs, dtype=np.float64)
            y_arr = np.asarray(ys, dtype=np.float64)
            if float(np.std(x_arr)) > 0.0 and float(np.std(y_arr)) > 0.0:
                sr = stats.spearmanr(x_arr, y_arr)
                pr = stats.pearsonr(x_arr, y_arr)
                sensitivity[pkey] = {
                    "n": len(xs),
                    "spearman_rho": _finite_float(sr.statistic),
                    "spearman_p": _finite_float(sr.pvalue),
                    "pearson_r": _finite_float(pr.statistic),
                    "pearson_p": _finite_float(pr.pvalue),
                }

    sensitivity = dict(
        sorted(
            sensitivity.items(),
            key=lambda kv: abs(kv[1].get("spearman_rho") or 0.0),
            reverse=True,
        )
    )

    out: dict[str, Any] = {
        "metric_key": metric_key,
        "n_trials": n_trials,
        "n_succeeded": n_succeeded,
        "mean": mean_v,
        "std": std_v,
        "median": p50_v,
        "min": float(np.min(vals)),
        "max": float(np.max(vals)),
        "p05": p05_v,
        "p50": p50_v,
        "p95": p95_v,
        "three_sigma_halfwidth": three_sigma,
        "three_sigma_interval": [mean_v - three_sigma, mean_v + three_sigma],
        "pass_rate": pass_rate,
        "sensitivity": sensitivity,
    }
    if n_passed is not None:
        out["n_passed"] = n_passed
        out["pass_bounds"] = {"min": pass_min, "max": pass_max}
    if target_metrics:
        out.update(target_metrics)
    return out


def analyze_powered_descent(
    db_path: Path,
    entity: str,
    *,
    dry_mass: Optional[float] = None,
    prop_component: Optional[str] = None,
    gravity_g: Optional[float] = None,
    ground_z: float = 0.0,
    export_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Analyze powered descent / landing telemetry: touchdown state, peak g-load, and propellant margin."""
    exp_dir = ensure_parquet_export(db_path, export_dir=export_dir)
    time_s, pos, _quat, vel, _omega = _load_entity_kinematics(db_path, entity, export_dir=exp_dir)
    n = len(time_s)
    if n == 0:
        raise ValueError(f"Entity '{entity}' has 0 telemetry rows.")

    z = pos[:, 2]
    vz = vel[:, 2]
    speed = np.linalg.norm(vel, axis=1)
    gz = float(ground_z)

    has_nan = bool(
        np.isnan(pos).any()
        or np.isnan(vel).any()
        or np.isinf(pos).any()
        or np.isinf(vel).any()
    )

    initial_z = float(z[0])
    min_z = float(np.min(z))
    final_z = float(z[-1])
    initial_vz = float(vz[0])

    # Detect touchdown crossing (or settled contact near ground_z)
    touchdown_detected = False
    td_idx: Optional[int] = None
    was_clamped = False
    touchdown_time_s: Optional[float] = None
    touchdown_speed_m_s: Optional[float] = None
    touchdown_vz_m_s: Optional[float] = None
    horiz_td_speed: Optional[float] = None

    if initial_z > gz + 1e-3:
        below = np.flatnonzero(z[1:] <= gz + 1e-3)
        if len(below) > 0:
            td_idx = int(below[0] + 1)
            touchdown_detected = True
        elif initial_z > gz + 1.0 and min_z <= gz + 0.1 and final_z <= gz + 0.1 and abs(float(vz[-1])) <= 0.05:
            near_g = np.flatnonzero((z[1:] <= gz + 0.1) & ((np.abs(vz[1:]) <= 0.05) | (z[1:] <= min_z + 1e-4)))
            if len(near_g) > 0:
                td_idx = int(near_g[0] + 1)
                touchdown_detected = True

    if touchdown_detected and td_idx is not None:
        spd_prev = float(speed[td_idx - 1])
        spd_at = float(speed[td_idx])
        vz_prev = float(vz[td_idx - 1])
        vz_at = float(vz[td_idx])

        # Detect abrupt ground-contact velocity clamp or bounce reversal right on the touchdown tick
        was_clamped = bool(
            (spd_prev > 0.02 and spd_at < 0.25 * spd_prev)
            or (vz_prev < -0.02 and abs(vz_at) < 0.25 * abs(vz_prev))
            or (vz_prev < -0.02 and vz_at > 0.0)
        )

        if z[td_idx - 1] > gz and z[td_idx] < gz:
            alpha = float(np.clip((z[td_idx - 1] - gz) / max(float(z[td_idx - 1] - z[td_idx]), 1e-15), 0.0, 1.0))
            touchdown_time_s = float(time_s[td_idx - 1] + alpha * (time_s[td_idx] - time_s[td_idx - 1]))
        else:
            alpha = 1.0
            touchdown_time_s = float(time_s[td_idx])

        if was_clamped:
            # Report pre-contact impact speed from the tick immediately preceding velocity clamp
            touchdown_speed_m_s = spd_prev
            touchdown_vz_m_s = vz_prev
            horiz_td_speed = float(math.hypot(float(vel[td_idx - 1, 0]), float(vel[td_idx - 1, 1])))
        elif z[td_idx - 1] > gz and z[td_idx] < gz:
            v_td = vel[td_idx - 1] + alpha * (vel[td_idx] - vel[td_idx - 1])
            touchdown_speed_m_s = float(np.linalg.norm(v_td))
            touchdown_vz_m_s = float(v_td[2])
            horiz_td_speed = float(math.hypot(float(v_td[0]), float(v_td[1])))
        else:
            touchdown_speed_m_s = spd_at
            touchdown_vz_m_s = vz_at
            horiz_td_speed = float(math.hypot(float(vel[td_idx, 0]), float(vel[td_idx, 1])))

    # Peak deceleration (dv/dt vs 9.80665) computed strictly on pre-clamp airborne segment
    if touchdown_detected and td_idx is not None:
        seg_end = td_idx if was_clamped else min(td_idx + 1, n)
        seg_end = max(seg_end, min(2, n))
    else:
        seg_end = n

    max_decel_g = 0.0
    max_vertical_decel_g = 0.0
    max_sensed_g: Optional[float] = None
    delta_v_m_s = 0.0
    if seg_end >= 2:
        dt_seg = np.diff(time_s[:seg_end])
        dv_seg = np.diff(vel[:seg_end], axis=0)
        valid_dt = dt_seg > 1e-12
        if np.any(valid_dt):
            acc = dv_seg[valid_dt] / dt_seg[valid_dt, None]
            acc_mag = np.linalg.norm(acc, axis=1)
            max_decel_g = float(np.max(acc_mag) / 9.80665)
            max_vertical_decel_g = float(np.max(np.maximum(acc[:, 2], 0.0)) / 9.80665)
            delta_v_m_s = float(np.sum(np.linalg.norm(dv_seg[valid_dt], axis=1)))
            if gravity_g is not None:
                acc_sensed = acc + np.array([0.0, 0.0, float(gravity_g)], dtype=np.float64)[None, :]
                max_sensed_g = float(np.max(np.linalg.norm(acc_sensed, axis=1)) / 9.80665)

    # Mass & propellant accounting (evaluated at touchdown_time_s when touchdown occurred!)
    inertia_data = extract_inertia_data(db_path, entity, export_dir=exp_dir)
    initial_mass: Optional[float] = None
    final_mass: Optional[float] = None
    touchdown_mass: Optional[float] = None
    if inertia_data is not None and len(inertia_data["mass"]) > 0:
        m_arr = inertia_data["mass"]
        m_t = inertia_data["time_s"]
        if np.isnan(m_arr).any() or np.isinf(m_arr).any():
            has_nan = True
        initial_mass = float(m_arr[0])
        final_mass = float(m_arr[-1])
        if touchdown_detected and touchdown_time_s is not None and len(m_t) > 0:
            touchdown_mass = float(np.interp(float(touchdown_time_s), m_t, m_arr))
        else:
            touchdown_mass = final_mass

    remaining_propellant_kg: Optional[float] = None
    propellant_used_kg: Optional[float] = None
    propellant_source: Optional[str] = None

    resolved_prop_comp: Optional[str] = None
    if prop_component is not None:
        resolved_prop_comp = _resolve_entity_component(db_path, entity, prop_component)
    else:
        ent_prefix = f"{entity}.".lower()
        comp_infos = list_exported_components(db_path, export_dir=exp_dir)
        preferred: list[str] = []
        fallback: list[str] = []
        for info in comp_infos:
            cname = info["component"]
            clow = cname.lower()
            if not clow.startswith(ent_prefix):
                continue
            suffix = clow[len(ent_prefix):]
            if "prop" in suffix or "fuel" in suffix:
                if any(ex in suffix for ex in ("thrust", "flow", "rate", "isp", "cmd", "valve", "mdot")):
                    fallback.append(cname)
                else:
                    preferred.append(cname)
        if preferred:
            resolved_prop_comp = preferred[0]
        elif fallback:
            resolved_prop_comp = fallback[0]

    if resolved_prop_comp is not None:
        try:
            prop_tbl = load_component_table(db_path, resolved_prop_comp, export_dir=exp_dir)
            num_cols = [
                c
                for c, arr in prop_tbl.items()
                if c not in ("time_s", "time_us") and np.issubdtype(arr.dtype, np.number)
            ]
            if num_cols:
                p_arr = prop_tbl[num_cols[0]].astype(np.float64, copy=False)
                p_t = prop_tbl["time_s"].astype(np.float64, copy=False)
                if len(p_arr) > 0:
                    if np.isnan(p_arr).any() or np.isinf(p_arr).any():
                        has_nan = True
                    init_p = float(p_arr[0])
                    if touchdown_detected and touchdown_time_s is not None and len(p_t) > 0:
                        rem_p = float(np.interp(float(touchdown_time_s), p_t, p_arr))
                    else:
                        rem_p = float(p_arr[-1])
                    remaining_propellant_kg = rem_p
                    propellant_used_kg = float(init_p - rem_p)
                    propellant_source = resolved_prop_comp
        except FileNotFoundError:
            if prop_component is not None:
                raise

    if remaining_propellant_kg is None:
        ref_mass = touchdown_mass if touchdown_mass is not None else final_mass
        if ref_mass is not None and dry_mass is not None:
            remaining_propellant_kg = float(ref_mass - float(dry_mass))
            propellant_used_kg = float(initial_mass - ref_mass) if initial_mass is not None else None
            propellant_source = "inertia_minus_dry_mass"
        elif initial_mass is not None and ref_mass is not None:
            propellant_used_kg = float(initial_mass - ref_mass)
            propellant_source = "inertia_delta_only"

    return {
        "entity": entity,
        "row_count": n,
        "duration_s": float(time_s[-1] - time_s[0]) if n >= 2 else 0.0,
        "ground_z": gz,
        "initial_z": initial_z,
        "min_z": min_z,
        "final_z": final_z,
        "initial_vz": initial_vz,
        "touchdown_detected": touchdown_detected,
        "touchdown_time_s": touchdown_time_s,
        "touchdown_speed_m_s": touchdown_speed_m_s,
        "touchdown_vz_m_s": touchdown_vz_m_s,
        "horizontal_touchdown_speed_m_s": horiz_td_speed,
        "touchdown_velocity_clamped": was_clamped,
        "max_decel_g": max_decel_g,
        "max_vertical_decel_g": max_vertical_decel_g,
        "max_sensed_g": max_sensed_g,
        "delta_v_m_s": delta_v_m_s,
        "initial_mass": initial_mass,
        "touchdown_mass": touchdown_mass,
        "final_mass": final_mass,
        "remaining_propellant_kg": remaining_propellant_kg,
        "propellant_used_kg": propellant_used_kg,
        "propellant_source": propellant_source,
        "has_nan": has_nan,
    }


def _load_scalar_series(
    db_path: Path,
    entity: str,
    axis: str,
    component: Optional[str],
    column: Optional[str],
    export_dir: Path,
) -> tuple[np.ndarray, np.ndarray, str, str]:
    """Load a 1D `(time_s, y, component_name, column_name)` series for system identification."""
    if component is not None:
        comp_full = _resolve_entity_component(db_path, entity, component)
        tbl = load_component_table(db_path, comp_full, export_dir=export_dir)
        col_req = column if column is not None else axis
        try:
            col_name = resolve_column_name(tbl, col_req, comp_full)
        except KeyError:
            num_cols = [
                c for c, arr in tbl.items()
                if c not in ("time_s", "time_us") and np.issubdtype(arr.dtype, np.number)
            ]
            if column is None and len(num_cols) == 1:
                col_name = num_cols[0]
            else:
                raise
        return tbl["time_s"].astype(np.float64, copy=False), tbl[col_name].astype(np.float64, copy=False), comp_full, col_name

    time_s, pos, _q, vel, _w = _load_entity_kinematics(db_path, entity, export_dir=export_dir)
    ax = axis.lower().strip()
    if ax in ("x", "y", "z"):
        idx = {"x": 0, "y": 1, "z": 2}[ax]
        return time_s, pos[:, idx].astype(np.float64, copy=False), f"{entity}.world_pos", ax
    if ax in ("vx", "vy", "vz"):
        idx = {"vx": 0, "vy": 1, "vz": 2}[ax]
        return time_s, vel[:, idx].astype(np.float64, copy=False), f"{entity}.world_vel", ax
    if ax == "speed":
        return time_s, np.linalg.norm(vel, axis=1).astype(np.float64, copy=False), f"{entity}.world_vel", "speed"
    raise ValueError(f"Unsupported axis '{axis}' for analyze_system_id. Use x, y, z, vx, vy, vz, speed, or pass component.")


def analyze_system_id(
    db_path: Path,
    entity: str,
    *,
    model_type: str = "damped_oscillator",
    axis: str = "x",
    component: Optional[str] = None,
    column: Optional[str] = None,
    mass: Optional[float] = None,
    export_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Deterministic inverse parameter identification via `scipy.optimize.least_squares` over Elodin telemetry."""
    exp_dir = ensure_parquet_export(db_path, export_dir=export_dir)
    mtype = model_type.lower().strip()

    inertia_data = extract_inertia_data(db_path, entity, export_dir=exp_dir)
    if mass is not None:
        m_val: Optional[float] = float(mass)
        mass_source: Optional[str] = "explicit"
    elif inertia_data is not None and len(inertia_data["mass"]) > 0:
        m_val = float(inertia_data["mass"][0])
        mass_source = "inertia_component"
    else:
        m_val = None
        mass_source = None

    if mtype == "damped_oscillator":
        t_raw, y_raw, comp_used, col_used = _load_scalar_series(db_path, entity, axis, component, column, exp_dir)
        n = len(t_raw)
        if n < 6:
            raise ValueError(f"System ID (damped_oscillator) requires at least 6 samples; got {n}.")
        if not (np.isfinite(t_raw).all() and np.isfinite(y_raw).all()):
            raise ValueError(f"Non-finite values in {comp_used}:{col_used}.")

        t = t_raw - t_raw[0]
        y = y_raw
        duration = float(t[-1])
        if duration <= 0.0:
            raise ValueError("Non-positive time span for damped_oscillator system ID.")

        # Estimate initial offset (use tail mean if amplitude has decayed strongly)
        tail_n = max(3, n // 8)
        y_ptp = max(float(np.ptp(y)), 1e-12)
        if float(np.ptp(y[-tail_n:])) < 0.25 * y_ptp:
            offset_init = float(np.mean(y[-tail_n:]))
        else:
            offset_init = float(np.mean(y))
        y_ac = y - offset_init

        # Resample uniformly for FFT initial frequency guess
        t_u = np.linspace(0.0, duration, n)
        y_u = np.interp(t_u, t, y_ac)
        dt_u = float(t_u[1] - t_u[0])
        win = np.hanning(n)
        spec = np.abs(np.fft.rfft(y_u * win))
        freqs = np.fft.rfftfreq(n, d=dt_u)
        wd_init = 2.0 * math.pi / max(duration, 1e-6)
        if len(spec) > 2:
            ac_spec = spec[1:]
            k_pk = int(np.argmax(ac_spec))
            f_pk = float(freqs[k_pk + 1])
            df = float(freqs[1] - freqs[0])
            if 0 < k_pk < len(ac_spec) - 1 and ac_spec[k_pk - 1] > 0 and ac_spec[k_pk] > 0 and ac_spec[k_pk + 1] > 0:
                a_l = math.log(float(ac_spec[k_pk - 1]))
                b_l = math.log(float(ac_spec[k_pk]))
                c_l = math.log(float(ac_spec[k_pk + 1]))
                denom = a_l - 2.0 * b_l + c_l
                if abs(denom) > 1e-12:
                    delta = float(np.clip(0.5 * (a_l - c_l) / denom, -0.5, 0.5))
                    f_pk = max(1e-6, f_pk + delta * df)
            wd_init = max(2.0 * math.pi * f_pk, 1e-4)

        # Estimate decay envelope from |y_ac| peaks
        half_period = math.pi / max(wd_init, 1e-6)
        min_dist = max(2, int(0.35 * half_period / max(dt_u, 1e-9)))
        abs_y = np.abs(y_u)
        pk_idx, _ = signal.find_peaks(abs_y, distance=min_dist, prominence=0.01 * max(float(np.max(abs_y)), 1e-12))
        sigma_init = 0.02 * wd_init
        if len(pk_idx) >= 2:
            pk_t = t_u[pk_idx]
            pk_v = abs_y[pk_idx]
            keep = pk_v > 0.02 * float(np.max(abs_y))
            if int(np.sum(keep)) >= 2:
                slope, _ = np.polyfit(pk_t[keep] - pk_t[keep][0], np.log(pk_v[keep]), 1)
                if slope < 0.0:
                    sigma_init = float(-slope)
                else:
                    sigma_init = 0.0

        zeta_init = float(np.clip(sigma_init / max(math.hypot(wd_init, sigma_init), 1e-9), 0.0, 0.8))
        wn_init = float(max(wd_init / math.sqrt(max(1.0 - zeta_init ** 2, 0.05)), 1e-4))

        # Linear least squares for exact initial amplitude & phase
        env = np.exp(-zeta_init * wn_init * t)
        wd_eff = wn_init * math.sqrt(max(1.0 - zeta_init ** 2, 1e-6))
        basis = np.column_stack([env * np.cos(wd_eff * t), env * np.sin(wd_eff * t)])
        coeffs, _, _, _ = np.linalg.lstsq(basis, y_ac, rcond=None)
        amp_init = max(float(math.hypot(float(coeffs[0]), float(coeffs[1]))), 1e-6)
        phi_init = float(math.atan2(-float(coeffs[1]), float(coeffs[0])))

        wn_upper = max(math.pi / max(float(np.median(np.diff(t))), 1e-6), wn_init * 4.0, 10.0)
        amp_upper = max(10.0 * y_ptp, 10.0 * amp_init, 1.0)
        off_lo = float(np.min(y)) - y_ptp - 1.0
        off_hi = float(np.max(y)) + y_ptp + 1.0

        def _osc_model(params_vec: np.ndarray) -> np.ndarray:
            amp, wn, zeta, phi, off = params_vec
            wd_c = wn * math.sqrt(max(1.0 - zeta * zeta, 1e-12))
            return amp * np.exp(-zeta * wn * t) * np.cos(wd_c * t + phi) + off

        def _osc_resid(params_vec: np.ndarray) -> np.ndarray:
            return _osc_model(params_vec) - y

        x0 = np.array(
            [
                float(np.clip(amp_init, 0.0, amp_upper)),
                float(np.clip(wn_init, 1e-4, wn_upper)),
                float(np.clip(zeta_init, 0.0, 0.99)),
                phi_init,
                float(np.clip(offset_init, off_lo, off_hi)),
            ],
            dtype=np.float64,
        )
        lb = np.array([0.0, 1e-4, 0.0, -4.0 * math.pi, off_lo], dtype=np.float64)
        ub = np.array([amp_upper, wn_upper, 0.995, 4.0 * math.pi, off_hi], dtype=np.float64)

        opt = optimize.least_squares(
            _osc_resid,
            x0=x0,
            bounds=(lb, ub),
            method="trf",
            ftol=1e-12,
            xtol=1e-12,
            gtol=1e-12,
            max_nfev=2000,
        )
        amp_fit, wn_fit, zeta_fit, phi_fit, off_fit = [float(v) for v in opt.x]
        phi_fit = float(((phi_fit + math.pi) % (2.0 * math.pi)) - math.pi)
        wd_fit = float(wn_fit * math.sqrt(max(1.0 - zeta_fit ** 2, 0.0)))
        y_pred = _osc_model(opt.x)
        resid = y - y_pred
        fit_rmse = float(np.sqrt(np.mean(resid ** 2)))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = float(1.0 - float(np.sum(resid ** 2)) / ss_tot) if ss_tot > 1e-24 else 1.0

        k_est = float(m_val * (wn_fit ** 2)) if m_val is not None else None
        c_est = float(2.0 * zeta_fit * wn_fit * m_val) if m_val is not None else None

        return {
            "entity": entity,
            "model_type": "damped_oscillator",
            "axis": axis,
            "component": comp_used,
            "column": col_used,
            "samples": n,
            "mass": m_val,
            "mass_source": mass_source,
            "omega_n": wn_fit,
            "natural_freq_hz": float(wn_fit / (2.0 * math.pi)),
            "zeta": zeta_fit,
            "omega_d": wd_fit,
            "amplitude": amp_fit,
            "phase_rad": phi_fit,
            "offset": off_fit,
            "k_est": k_est,
            "c_est": c_est,
            "fit_rmse": fit_rmse,
            "r2": r2,
            "converged": bool(opt.success),
        }

    if mtype == "ballistic_drag":
        time_s, pos, _q, vel, _w = _load_entity_kinematics(db_path, entity, export_dir=exp_dir)
        disc_idx = _detect_ground_discontinuity_idx(pos, vel)
        if disc_idx is not None and disc_idx >= 4:
            t_air = time_s[:disc_idx]
            v_air = vel[:disc_idx]
        else:
            t_air = time_s
            v_air = vel

        n_air = len(t_air)
        if n_air < 4:
            raise ValueError(f"System ID (ballistic_drag) requires at least 4 airborne samples; got {n_air}.")
        if not (np.isfinite(t_air).all() and np.isfinite(v_air).all()):
            raise ValueError(f"Non-finite values in '{entity}' kinematics.")

        # Linear least-squares warm start from central-difference acceleration
        dt_mid = t_air[2:] - t_air[:-2]
        valid = dt_mid > 1e-12
        a_mid = (v_air[2:][valid] - v_air[:-2][valid]) / dt_mid[valid, None]
        v_mid = v_air[1:-1][valid]
        spd_mid = np.linalg.norm(v_mid, axis=1)
        m_pts = len(v_mid)
        if m_pts < 2:
            raise ValueError("Insufficient valid time steps for ballistic_drag system ID.")

        design = np.zeros((3 * m_pts, 2), dtype=np.float64)
        design[2::3, 0] = -1.0
        design[:, 1] = (-spd_mid[:, None] * v_mid).reshape(-1)
        target_a = a_mid.reshape(-1)
        theta0, _, _, _ = np.linalg.lstsq(design, target_a, rcond=None)
        g_init = float(np.clip(theta0[0], 0.0, 1e3))
        c_init = float(np.clip(theta0[1], 0.0, 1e2))

        # Subsample rollout knots if series is very long so RK4 optimization remains sub-second
        if n_air > 400:
            knot_idx = np.unique(np.linspace(0, n_air - 1, 400).round().astype(int))
            t_fit = t_air[knot_idx]
            v_fit = v_air[knot_idx]
        else:
            t_fit = t_air
            v_fit = v_air

        def _rollout_vel(g_val: float, c_val: float) -> np.ndarray:
            v_out = np.empty_like(v_fit)
            v_cur = v_fit[0].copy()
            v_out[0] = v_cur
            g_vec = np.array([0.0, 0.0, -g_val], dtype=np.float64)
            for idx in range(len(t_fit) - 1):
                dt = float(t_fit[idx + 1] - t_fit[idx])
                k1 = g_vec - c_val * float(np.linalg.norm(v_cur)) * v_cur
                v2 = v_cur + 0.5 * dt * k1
                k2 = g_vec - c_val * float(np.linalg.norm(v2)) * v2
                v3 = v_cur + 0.5 * dt * k2
                k3 = g_vec - c_val * float(np.linalg.norm(v3)) * v3
                v4 = v_cur + dt * k3
                k4 = g_vec - c_val * float(np.linalg.norm(v4)) * v4
                v_cur = v_cur + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                v_out[idx + 1] = v_cur
            return v_out

        def _drag_resid(params_vec: np.ndarray) -> np.ndarray:
            return (_rollout_vel(float(params_vec[0]), float(params_vec[1])) - v_fit).reshape(-1)

        opt = optimize.least_squares(
            _drag_resid,
            x0=np.array([g_init, c_init], dtype=np.float64),
            bounds=(np.array([0.0, 0.0]), np.array([1e4, 1e3])),
            method="trf",
            ftol=1e-11,
            xtol=1e-11,
            gtol=1e-11,
            max_nfev=300,
        )
        g_est, c_est = float(opt.x[0]), float(opt.x[1])
        v_pred = _rollout_vel(g_est, c_est)
        diff = v_fit - v_pred
        fit_rmse = float(np.sqrt(np.mean(diff ** 2)))
        ss_tot = float(np.sum((v_fit - np.mean(v_fit, axis=0, keepdims=True)) ** 2))
        r2 = float(1.0 - float(np.sum(diff ** 2)) / ss_tot) if ss_tot > 1e-24 else 1.0

        return {
            "entity": entity,
            "model_type": "ballistic_drag",
            "samples": n_air,
            "mass": m_val,
            "mass_source": mass_source,
            "g_est": g_est,
            "k_drag_over_m": c_est,
            "k_drag_est": float(c_est * m_val) if m_val is not None else None,
            "fit_rmse": fit_rmse,
            "r2": r2,
            "converged": bool(opt.success),
        }

    if mtype == "first_order_step":
        t_raw, y_raw, comp_used, col_used = _load_scalar_series(db_path, entity, axis, component, column, exp_dir)
        n = len(t_raw)
        if n < 4:
            raise ValueError(f"System ID (first_order_step) requires at least 4 samples; got {n}.")
        if not (np.isfinite(t_raw).all() and np.isfinite(y_raw).all()):
            raise ValueError(f"Non-finite values in {comp_used}:{col_used}.")

        t = t_raw - t_raw[0]
        y = y_raw
        duration = float(t[-1])
        if duration <= 0.0:
            raise ValueError("Non-positive time span for first_order_step system ID.")

        y0_init = float(y[0])
        tail_n = max(1, n // 10)
        y_ss_init = float(np.mean(y[-tail_n:]))
        step = y_ss_init - y0_init
        tau_init = max(duration / 5.0, 1e-3)
        if abs(step) > 1e-12:
            u = (y - y0_init) / step
            t63 = _first_threshold_crossing(t, u, 1.0 - math.exp(-1.0))
            if t63 is not None and t63 > 1e-6:
                tau_init = float(t63)

        tau_upper = max(100.0 * duration, 10.0)
        y_span = max(float(np.ptp(y)), 1.0)
        y_lo = float(np.min(y)) - 2.0 * y_span
        y_hi = float(np.max(y)) + 2.0 * y_span

        def _fo_model(params_vec: np.ndarray) -> np.ndarray:
            y0_v, yss_v, tau_v = params_vec
            return y0_v + (yss_v - y0_v) * (1.0 - np.exp(-t / tau_v))

        def _fo_resid(params_vec: np.ndarray) -> np.ndarray:
            return _fo_model(params_vec) - y

        x0 = np.array(
            [
                float(np.clip(y0_init, y_lo, y_hi)),
                float(np.clip(y_ss_init, y_lo, y_hi)),
                float(np.clip(tau_init, 1e-6, tau_upper)),
            ],
            dtype=np.float64,
        )
        opt = optimize.least_squares(
            _fo_resid,
            x0=x0,
            bounds=(np.array([y_lo, y_lo, 1e-6]), np.array([y_hi, y_hi, tau_upper])),
            method="trf",
            ftol=1e-12,
            xtol=1e-12,
            gtol=1e-12,
            max_nfev=1000,
        )
        y0_fit, yss_fit, tau_fit = [float(v) for v in opt.x]
        y_pred = _fo_model(opt.x)
        resid = y - y_pred
        fit_rmse = float(np.sqrt(np.mean(resid ** 2)))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = float(1.0 - float(np.sum(resid ** 2)) / ss_tot) if ss_tot > 1e-24 else 1.0

        return {
            "entity": entity,
            "model_type": "first_order_step",
            "axis": axis,
            "component": comp_used,
            "column": col_used,
            "samples": n,
            "initial_value": y0_fit,
            "steady_state": yss_fit,
            "tau_s": tau_fit,
            "fit_rmse": fit_rmse,
            "r2": r2,
            "converged": bool(opt.success),
        }

    supported_models = ("damped_oscillator", "ballistic_drag", "first_order_step")
    raise ValueError(f"Unsupported system_id model_type '{model_type}'. Supported: {supported_models}")


def _resolve_entity_default(db_path: Path, p: dict[str, Any]) -> str:
    ent = p.get("entity") or p.get("entity_name")
    if ent:
        return str(ent)
    comps = list_exported_components(Path(db_path))
    wp_ents = [c["component"].rsplit(".", 1)[0] for c in comps if c["component"].endswith(".world_pos")]
    if len(wp_ents) == 1:
        return wp_ents[0]
    raise ValueError(f"'entity' is required and could not be uniquely inferred from {wp_ents}.")


def dispatch_physics_analysis(
    db_path: Path,
    analysis_type: str,
    params: dict[str, Any],
) -> dict[str, Any]:
    """Unified dispatcher for deterministic Elodin physics analyses."""
    kind = analysis_type.lower().strip()
    p = dict(params or {})

    if kind == "kinematics":
        return analyze_kinematics(
            db_path=Path(db_path),
            entity=_resolve_entity_default(db_path, p),
            target_value=p.get("target_value"),
            axis=str(p.get("axis", "z")),
            export_dir=Path(p["export_dir"]) if p.get("export_dir") else None,
            settling_band_pct=float(p.get("settling_band_pct", 2.0)),
        )

    if kind == "step_response":
        raw_tv = p.get("target_value", p.get("target", p.get("expected")))
        if raw_tv is None:
            raise ValueError("step_response analysis requires 'target_value' (or 'target') in params.")
        return analyze_step_response(
            db_path=Path(db_path),
            entity=_resolve_entity_default(db_path, p),
            target_value=float(raw_tv),
            axis=str(p.get("axis", p.get("column", "z"))),
            settling_band_pct=float(p.get("settling_band_pct", 2.0)),
            export_dir=Path(p["export_dir"]) if p.get("export_dir") else None,
        )

    if kind == "estimation_error":
        truth_c = p.get("truth_component", p.get("truth", p.get("true_component")))
        est_c = p.get("estimate_component", p.get("estimate", p.get("est_component", p.get("filtered_component"))))
        meas_c = p.get("measurement_component", p.get("measurement", p.get("raw_component")))
        if not truth_c or not est_c:
            raise ValueError(
                "estimation_error analysis requires 'truth_component' and 'estimate_component' in params."
            )
        return analyze_estimation_error(
            db_path=Path(db_path),
            truth_component=str(truth_c),
            estimate_component=str(est_c),
            measurement_component=str(meas_c) if meas_c else None,
            columns=p.get("columns"),
            export_dir=Path(p["export_dir"]) if p.get("export_dir") else None,
        )

    if kind == "monte_carlo_stats":
        runs_data = p.get("runs_data", p.get("runs"))
        metric_key = p.get("metric_key")
        if not isinstance(runs_data, list) or not metric_key:
            raise ValueError("monte_carlo_stats requires 'runs_data' (list) and 'metric_key' in params.")
        return analyze_monte_carlo_dispersion(
            runs_data=runs_data,
            metric_key=str(metric_key),
            target_value=p.get("target_value"),
            pass_min=p.get("pass_min"),
            pass_max=p.get("pass_max"),
        )

    if kind == "conservation":
        n_body_g = p.get("n_body_G", p.get("n_body_g", p.get("G")))
        ent_list = p.get("entities")
        if n_body_g is not None or (isinstance(ent_list, list) and len(ent_list) >= 2):
            return analyze_n_body_conservation(
                db_path=Path(db_path),
                entities=ent_list if isinstance(ent_list, list) else None,
                G=float(n_body_g if n_body_g is not None else 1.0),
                masses=p.get("masses") if isinstance(p.get("masses"), dict) else None,
                softening=float(p.get("softening", 0.0)),
                export_dir=Path(p["export_dir"]) if p.get("export_dir") else None,
            )
        return analyze_conservation(
            db_path=Path(db_path),
            entity=_resolve_entity_default(db_path, p),
            gravity_g=p.get("gravity_g"),
            central_mu=p.get("central_mu"),
            spring_k=p.get("spring_k"),
            rest_pos=p.get("rest_pos"),
            mass=p.get("mass"),
            export_dir=Path(p["export_dir"]) if p.get("export_dir") else None,
        )

    if kind == "orbital":
        return analyze_orbital(
            db_path=Path(db_path),
            entity=_resolve_entity_default(db_path, p),
            central_mu=float(p.get("central_mu", MU_EARTH_M3_S2)),
            planet_radius_m=float(p.get("planet_radius_m", R_EARTH_M)),
            export_dir=Path(p["export_dir"]) if p.get("export_dir") else None,
        )

    if kind == "spectrum":
        return analyze_spectrum(
            db_path=Path(db_path),
            component=str(p["component"]),
            column=str(p["column"]),
            export_dir=Path(p["export_dir"]) if p.get("export_dir") else None,
            top_k=int(p.get("top_k", 5)),
        )

    if kind == "compare_runs":
        raw_dbs = p.get("db_paths")
        if isinstance(raw_dbs, dict):
            db_map = {str(k): Path(v) for k, v in raw_dbs.items()}
        elif "other_db" in p:
            db_map = {"primary": Path(db_path), "other": Path(p["other_db"])}
        else:
            raise ValueError("compare_runs requires 'db_paths' dict or 'other_db' in params.")
        return compare_runs(
            db_paths=db_map,
            entity=_resolve_entity_default(db_path, p),
            component=str(p.get("component", "world_pos")),
            columns=p.get("columns"),
        )

    if kind == "convergence":
        coarse_db = Path(p.get("coarse_db", db_path))
        if "fine_db" not in p:
            raise ValueError("convergence analysis requires 'fine_db' in params.")
        return check_convergence(
            coarse_db=coarse_db,
            fine_db=Path(p["fine_db"]),
            entity=_resolve_entity_default(db_path, p),
            component=str(p.get("component", "world_pos")),
        )

    if kind == "scipy_crosscheck":
        case_type = str(p["case_type"])
        entity = _resolve_entity_default(db_path, p)
        ode_params = dict(p.get("ode_params", p))
        return scipy_crosscheck(
            case_type=case_type,
            params=ode_params,
            db_path=Path(db_path),
            entity=entity,
            export_dir=Path(p["export_dir"]) if p.get("export_dir") else None,
        )

    if kind == "finiteness":
        return analyze_finiteness(
            db_path=Path(db_path),
            export_dir=Path(p["export_dir"]) if p.get("export_dir") else None,
            min_rows=int(p.get("min_rows", 2)),
            component=p.get("component"),
        )

    if kind == "powered_descent":
        return analyze_powered_descent(
            db_path=Path(db_path),
            entity=_resolve_entity_default(db_path, p),
            dry_mass=float(p["dry_mass"]) if p.get("dry_mass") is not None else None,
            prop_component=p.get("prop_component", p.get("propellant_component", p.get("fuel_component"))),
            gravity_g=float(p["gravity_g"]) if p.get("gravity_g") is not None else (
                float(p["gravity"]) if p.get("gravity") is not None else (
                    float(p["g"]) if p.get("g") is not None else None
                )
            ),
            ground_z=float(p.get("ground_z", p.get("surface_z", 0.0))),
            export_dir=Path(p["export_dir"]) if p.get("export_dir") else None,
        )

    if kind == "system_id":
        return analyze_system_id(
            db_path=Path(db_path),
            entity=_resolve_entity_default(db_path, p),
            model_type=str(p.get("model_type", p.get("model", "damped_oscillator"))),
            axis=str(p.get("axis", "x")),
            component=p.get("component"),
            column=p.get("column"),
            mass=float(p["mass"]) if p.get("mass") is not None else None,
            export_dir=Path(p["export_dir"]) if p.get("export_dir") else None,
        )

    supported = (
        "kinematics",
        "step_response",
        "conservation",
        "orbital",
        "spectrum",
        "estimation_error",
        "monte_carlo_stats",
        "compare_runs",
        "convergence",
        "scipy_crosscheck",
        "finiteness",
        "powered_descent",
        "system_id",
    )
    raise ValueError(f"Unsupported analysis_type '{analysis_type}'. Supported: {supported}")
