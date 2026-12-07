"""Independent deterministic verification engine for Elodin simulation telemetry."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
from pydantic import BaseModel, Field, model_validator

from elodin_workbench.analysis.physics import (
    MU_EARTH_M3_S2,
    R_EARTH_M,
    analyze_conservation,
    analyze_estimation_error,
    analyze_finiteness,
    analyze_kinematics,
    analyze_n_body_conservation,
    analyze_orbital,
    analyze_powered_descent,
    analyze_system_id,
    scipy_crosscheck,
)
from elodin_workbench.analysis.telemetry import (
    ensure_parquet_export,
    extract_spatial_pos,
    list_exported_components,
    load_component_table,
    resolve_column_name,
)

SUPPORTED_CHECK_TYPES = (
    "finiteness",
    "component_exists",
    "min_ticks",
    "range_bound",
    "final_value_tol",
    "energy_drift_max",
    "angular_momentum_drift_max",
    "quat_norm_tol",
    "orbital_eccentricity_max",
    "step_response",
    "estimation_rmse_improvement",
    "analytic_compare",
    "reproducibility",
    "powered_descent",
    "system_id_match",
)


class VerificationCheck(BaseModel):
    """Specification of a single deterministic verification check."""

    name: str
    check_type: str
    params: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _lift_flat_params(cls, data: Any) -> Any:
        """Accept nested or flat check kwargs and normalize unambiguous aliases without weakening thresholds."""
        if isinstance(data, dict):
            ctype = data.get("check_type") or data.get("type")
            reserved = {"name", "check_type", "type", "params"}
            merged = dict(data.get("params") or {})
            for k, v in data.items():
                if k not in reserved:
                    merged.setdefault(k, v)
            # Ergonomic, non-weakening parameter alias normalization for interop models
            if "entity" not in merged and "entity_name" in merged:
                merged["entity"] = merged["entity_name"]
            if "tol" not in merged:
                if "tolerance" in merged:
                    merged["tol"] = merged["tolerance"]
                elif "max_error" in merged:
                    merged["tol"] = merged["max_error"]
            if "target" not in merged and "expected" in merged:
                merged["target"] = merged["expected"]
            if "min" not in merged:
                if "lower" in merged:
                    merged["min"] = merged["lower"]
                elif "min_bound" in merged:
                    merged["min"] = merged["min_bound"]
            if "max" not in merged:
                if "upper" in merged:
                    merged["max"] = merged["upper"]
                elif "max_bound" in merged:
                    merged["max"] = merged["max_bound"]
            return {
                "name": data.get("name", ctype or "check"),
                "check_type": ctype,
                "params": merged,
            }
        return data


class CheckResult(BaseModel):
    """Deterministic pass/fail outcome for a single check."""

    name: str
    check_type: str
    passed: bool
    measured: Any
    expected: Any
    detail: str


class VerificationReport(BaseModel):
    """Complete tamper-evident verification report against real Elodin DB telemetry."""

    passed: bool
    total_checks: int
    passed_checks: int
    failed_checks: int
    checks: list[CheckResult]
    db_path: str
    evidence_hash: str
    assumptions: list[str] = Field(default_factory=list)


def _json_safe(obj: Any) -> Any:
    """Recursively convert numpy/Path/non-finite objects into canonical JSON-safe structures."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if math.isnan(obj):
            return "NaN"
        if math.isinf(obj):
            return "Inf" if obj > 0 else "-Inf"
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return _json_safe(float(obj))
    if isinstance(obj, np.ndarray):
        return [_json_safe(x) for x in obj.tolist()]
    if isinstance(obj, (list, tuple)):
        return [_json_safe(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    return str(obj)


def _compute_evidence_hash(
    db_path: Path,
    exp_dir: Path,
    results: list[CheckResult],
    assumptions: list[str],
) -> str:
    """Compute a deterministic SHA-256 digest of telemetry data digests and check outcomes."""
    telemetry_digest: list[dict[str, Any]] = []
    for info in list_exported_components(db_path, export_dir=exp_dir):
        cname = info["component"]
        tbl = load_component_table(db_path, cname, export_dir=exp_dir)
        col_hashes: dict[str, str] = {}
        for col in sorted(tbl.keys()):
            if col == "time_us":
                # Exclude wall-clock epoch timestamps so identical physics runs hash cleanly
                continue
            arr = np.ascontiguousarray(tbl[col])
            col_hashes[col] = hashlib.sha256(arr.tobytes()).hexdigest()[:16]
        telemetry_digest.append(
            {
                "component": cname,
                "rows": info["rows"],
                "col_hashes": col_hashes,
            }
        )

    payload = {
        "db_name": db_path.name,
        "telemetry": telemetry_digest,
        "checks": [
            {
                "name": r.name,
                "check_type": r.check_type,
                "passed": r.passed,
                "measured": _json_safe(r.measured),
                "expected": _json_safe(r.expected),
            }
            for r in results
        ],
        "assumptions": list(assumptions),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _infer_entity(p: dict[str, Any], db_path: Path, exp_dir: Path) -> str:
    """Resolve entity from params.entity, params.entity_name, params.component prefix, or sole .world_pos entity."""
    if p.get("entity"):
        return str(p["entity"])
    if p.get("entity_name"):
        return str(p["entity_name"])
    comp = p.get("component")
    if isinstance(comp, str) and "." in comp:
        return comp.rsplit(".", 1)[0]
    comps = list_exported_components(db_path, export_dir=exp_dir)
    wp_ents = [c["component"].rsplit(".", 1)[0] for c in comps if c["component"].endswith(".world_pos")]
    if len(wp_ents) == 1:
        return wp_ents[0]
    raise KeyError(f"'entity' not specified and could not be uniquely inferred from {wp_ents}.")


def _resolve_series(tbl: dict[str, np.ndarray], comp: str, col_req: str) -> tuple[str, np.ndarray]:
    """Resolve scalar column OR virtual vector norm ('omega_norm'/'ω_norm', 'speed'/'vel_norm', 'pos_norm')."""
    low = col_req.strip().lower()
    if low in ("omega_norm", "ω_norm", "angular_speed", "rate_norm"):
        cols = [resolve_column_name(tbl, ax, comp) for ax in ("ωx", "ωy", "ωz")]
        vec = np.column_stack([tbl[c].astype(np.float64, copy=False) for c in cols])
        return "omega_norm", np.linalg.norm(vec, axis=1)
    if low in ("speed", "vel_norm", "linear_speed", "pos_norm", "norm"):
        cols = [resolve_column_name(tbl, ax, comp) for ax in ("x", "y", "z")]
        vec = np.column_stack([tbl[c].astype(np.float64, copy=False) for c in cols])
        return low, np.linalg.norm(vec, axis=1)
    col = resolve_column_name(tbl, col_req, comp)
    return col, tbl[col].astype(np.float64, copy=False)


def _eval_check(
    check: VerificationCheck,
    db_path: Path,
    exp_dir: Path,
) -> CheckResult:
    """Execute one deterministic VerificationCheck against exported Elodin telemetry."""
    ctype = check.check_type.lower().strip()
    p = check.params

    if ctype == "finiteness":
        min_rows = int(p.get("min_rows", 2))
        comp = p.get("component")
        res = analyze_finiteness(db_path, export_dir=exp_dir, min_rows=min_rows, component=comp)
        passed = bool(res["passed"])
        measured = {
            "total_components": res["total_components"],
            "effective_rows": res.get("effective_rows", res["max_rows"]),
            "bad_components": res["bad_components"],
        }
        expected = {"nan_count": 0, "inf_count": 0, "min_rows": min_rows}
        if passed:
            detail = (
                f"All {res['total_components']} exported component(s) finite with "
                f"{res.get('effective_rows', res['max_rows'])} rows (>= {min_rows})."
            )
        else:
            parts = []
            if res["bad_components"]:
                parts.append(f"non-finite values in {res['bad_components']}")
            if res.get("effective_rows", 0) < min_rows:
                parts.append(f"effective_rows={res.get('effective_rows', 0)} < {min_rows}")
            detail = "Finiteness check failed: " + "; ".join(parts or [str(res.get("detail", "unknown"))])
        return CheckResult(
            name=check.name,
            check_type=ctype,
            passed=passed,
            measured=measured,
            expected=expected,
            detail=detail,
        )

    if ctype == "component_exists":
        req: list[str] = []
        if "components" in p and isinstance(p["components"], (list, tuple)):
            req.extend(str(c) for c in p["components"])
        if "component" in p and p["component"] is not None:
            req.append(str(p["component"]))
        if not req:
            raise ValueError("component_exists check requires 'component' or 'components' in params.")
        available = [c["component"] for c in list_exported_components(db_path, export_dir=exp_dir)]
        avail_lower = {c.lower() for c in available}
        missing = [c for c in req if c.lower() not in avail_lower]
        passed = len(missing) == 0
        return CheckResult(
            name=check.name,
            check_type=ctype,
            passed=passed,
            measured={"present": [c for c in req if c.lower() in avail_lower], "missing": missing},
            expected=req,
            detail=(
                f"All required components present: {req}."
                if passed
                else f"Missing required component(s): {missing}. Available: {available}"
            ),
        )

    if ctype == "min_ticks":
        threshold = int(p.get("min_ticks", p.get("min_rows", p.get("threshold", 2))))
        comp = p.get("component")
        if comp is not None:
            tbl = load_component_table(db_path, str(comp), export_dir=exp_dir)
            measured_ticks = int(len(tbl["time_s"]))
            metric_label = f"rows({comp})"
        else:
            try:
                tick_tbl = load_component_table(db_path, "globals.tick", export_dir=exp_dir)
                t_cols = [c for c in tick_tbl if c not in ("time_s", "time_us")]
                row_count = int(len(tick_tbl["time_s"]))
                if t_cols and len(tick_tbl[t_cols[0]]) > 0:
                    last_tick = int(tick_tbl[t_cols[0]][-1])
                    # Elodin records tick 0..N (N+1 rows); accept threshold against either last_tick or row_count
                    measured_ticks = max(last_tick, row_count)
                    metric_label = f"globals.tick (last={last_tick}, rows={row_count})"
                else:
                    measured_ticks = row_count
                    metric_label = "rows(globals.tick)"
            except FileNotFoundError:
                infos = list_exported_components(db_path, export_dir=exp_dir)
                measured_ticks = max((c["rows"] for c in infos), default=0)
                metric_label = "max_rows"
        passed = measured_ticks >= threshold
        return CheckResult(
            name=check.name,
            check_type=ctype,
            passed=passed,
            measured=measured_ticks,
            expected=f">= {threshold}",
            detail=f"{metric_label} = {measured_ticks} (required >= {threshold}).",
        )

    if ctype == "range_bound":
        comp = str(p["component"])
        col_req = str(p["column"])
        min_bound = p.get("min", p.get("min_val", p.get("min_value")))
        max_bound = p.get("max", p.get("max_val", p.get("max_value")))
        stat_mode = str(p.get("stat", "all")).lower().strip()
        if min_bound is None and max_bound is None:
            raise ValueError("range_bound requires at least one of 'min' or 'max' in params.")
        tbl = load_component_table(db_path, comp, export_dir=exp_dir)
        col, arr = _resolve_series(tbl, comp, col_req)
        if len(arr) == 0 or not np.isfinite(arr).all():
            return CheckResult(
                name=check.name,
                check_type=ctype,
                passed=False,
                measured={"finite": False, "rows": len(arr)},
                expected={"min": min_bound, "max": max_bound, "stat": stat_mode},
                detail=f"{comp}:{col} has empty or non-finite values.",
            )
        if stat_mode in ("max", "min", "final", "initial", "mean"):
            val_map = {
                "max": float(np.max(arr)),
                "min": float(np.min(arr)),
                "final": float(arr[-1]),
                "initial": float(arr[0]),
                "mean": float(np.mean(arr)),
            }
            val = val_map[stat_mode]
            ok_min = True if min_bound is None else (val >= float(min_bound))
            ok_max = True if max_bound is None else (val <= float(max_bound))
            passed = ok_min and ok_max
            return CheckResult(
                name=check.name,
                check_type=ctype,
                passed=passed,
                measured={stat_mode: val},
                expected={"stat": stat_mode, "min": min_bound, "max": max_bound},
                detail=f"{comp}:{col} {stat_mode}={val:.6g} {'within' if passed else 'violates'} [{min_bound}, {max_bound}].",
            )
        obs_min = float(np.min(arr))
        obs_max = float(np.max(arr))
        ok_min = True if min_bound is None else (obs_min >= float(min_bound))
        ok_max = True if max_bound is None else (obs_max <= float(max_bound))
        passed = ok_min and ok_max
        return CheckResult(
            name=check.name,
            check_type=ctype,
            passed=passed,
            measured={"min": obs_min, "max": obs_max},
            expected={"min": min_bound, "max": max_bound},
            detail=(
                f"{comp}:{col} range [{obs_min:.6g}, {obs_max:.6g}] "
                f"{'within' if passed else 'violates'} bounds [{min_bound}, {max_bound}]."
            ),
        )

    if ctype == "final_value_tol":
        comp = str(p["component"])
        col_req = str(p["column"])
        raw_target = p.get("expected", p.get("target", p.get("target_value", p.get("value"))))
        if raw_target is None:
            raise ValueError("final_value_tol requires 'target' (or 'expected'/'target_value') in params.")
        target = float(raw_target)
        abs_tol = p.get("tol", p.get("abs_tol", p.get("tolerance", p.get("max_error"))))
        rel_tol = p.get("rel_tol")
        if abs_tol is None and rel_tol is None:
            abs_tol = 1e-3
        tbl = load_component_table(db_path, comp, export_dir=exp_dir)
        col, arr = _resolve_series(tbl, comp, col_req)
        final_val = float(arr[-1])
        err = abs(final_val - target)
        eff_tol = max(
            float(abs_tol) if abs_tol is not None else 0.0,
            (float(rel_tol) * abs(target)) if rel_tol is not None else 0.0,
        )
        passed = bool(math.isfinite(final_val) and err <= eff_tol)
        return CheckResult(
            name=check.name,
            check_type=ctype,
            passed=passed,
            measured={"final": final_val, "abs_error": err},
            expected={"target": target, "tol": eff_tol},
            detail=f"{comp}:{col} final={final_val:.6g}, target={target:.6g}, |err|={err:.6g} (tol={eff_tol:.6g}).",
        )

    if ctype == "energy_drift_max":
        max_rel = p.get("max_rel_drift_pct", p.get("max_drift_pct", p.get("max_pct", p.get("tol_pct", p.get("threshold")))))
        max_abs = p.get("max_abs_drift")
        if max_rel is None and max_abs is None:
            max_rel = 1.0
        n_body_g = p.get("n_body_G", p.get("n_body_g", p.get("G")))
        ent_list = p.get("entities")
        if n_body_g is not None or (isinstance(ent_list, list) and len(ent_list) >= 2):
            res = analyze_n_body_conservation(
                db_path=db_path,
                entities=ent_list if isinstance(ent_list, list) else None,
                G=float(n_body_g if n_body_g is not None else 1.0),
                masses=p.get("masses") if isinstance(p.get("masses"), dict) else None,
                softening=float(p.get("softening", 0.0)),
                export_dir=exp_dir,
            )
            entity = res["entity"]
        else:
            entity = _infer_entity(p, db_path, exp_dir)
            res = analyze_conservation(
                db_path=db_path,
                entity=entity,
                gravity_g=p.get("gravity_g"),
                central_mu=p.get("central_mu"),
                spring_k=p.get("spring_k"),
                rest_pos=p.get("rest_pos"),
                mass=p.get("mass"),
                export_dir=exp_dir,
            )
        ok_rel = True if max_rel is None else (res["rel_drift_pct"] <= float(max_rel))
        ok_abs = True if max_abs is None else (res["max_abs_drift"] <= float(max_abs))
        passed = ok_rel and ok_abs
        return CheckResult(
            name=check.name,
            check_type=ctype,
            passed=passed,
            measured={
                "rel_drift_pct": res["rel_drift_pct"],
                "max_abs_drift": res["max_abs_drift"],
                "initial_energy": res["initial_energy"],
                "final_energy": res["final_energy"],
            },
            expected={"max_rel_drift_pct": max_rel, "max_abs_drift": max_abs},
            detail=(
                f"{entity} energy drift: rel={res['rel_drift_pct']:.6g}% "
                f"(max_abs={res['max_abs_drift']:.6g} J), limits rel<={max_rel}%, abs<={max_abs}."
            ),
        )

    if ctype == "angular_momentum_drift_max":
        max_rel = float(
            p.get(
                "max_rel_drift_pct",
                p.get("max_drift_pct", p.get("max_pct", p.get("tol_pct", p.get("threshold", p.get("tol", 1.0))))),
            )
        )
        n_body_g = p.get("n_body_G", p.get("n_body_g", p.get("G")))
        ent_list = p.get("entities")
        if n_body_g is not None or (isinstance(ent_list, list) and len(ent_list) >= 2):
            res = analyze_n_body_conservation(
                db_path=db_path,
                entities=ent_list if isinstance(ent_list, list) else None,
                G=float(n_body_g if n_body_g is not None else 1.0),
                masses=p.get("masses") if isinstance(p.get("masses"), dict) else None,
                softening=float(p.get("softening", 0.0)),
                export_dir=exp_dir,
            )
            entity = res["entity"]
        else:
            entity = _infer_entity(p, db_path, exp_dir)
            res = analyze_conservation(
                db_path=db_path,
                entity=entity,
                central_mu=p.get("central_mu"),
                mass=p.get("mass"),
                export_dir=exp_dir,
            )
        mode = str(p.get("mode", "auto")).lower().strip()
        if mode == "spin" and "spin_angular_momentum" in res:
            am = res["spin_angular_momentum"]
        else:
            am = res.get("angular_momentum")
        if not am:
            return CheckResult(
                name=check.name,
                check_type=ctype,
                passed=False,
                measured={"angular_momentum": None},
                expected={"max_rel_drift_pct": max_rel},
                detail=f"{entity} has zero/unavailable angular momentum (provide central_mu for orbital L or nonzero spin + inertia).",
            )
        use_mag_only = bool(p.get("magnitude_only", mode == "mag_only"))
        obs_drift = float(am["mag_rel_drift_pct"] if use_mag_only else am["rel_drift_pct"])
        passed = bool(math.isfinite(obs_drift) and obs_drift <= max_rel)
        return CheckResult(
            name=check.name,
            check_type=ctype,
            passed=passed,
            measured={
                "frame": am.get("frame"),
                "rel_drift_pct": am["rel_drift_pct"],
                "mag_rel_drift_pct": am.get("mag_rel_drift_pct"),
                "initial_L_mag": am["initial_L_mag"],
                "final_L_mag": am["final_L_mag"],
            },
            expected={"max_rel_drift_pct": max_rel, "magnitude_only": use_mag_only},
            detail=(
                f"{entity} angular momentum ({am.get('frame', 'world')}) "
                f"{'|L|' if use_mag_only else 'L'} drift={obs_drift:.6g}% (limit <= {max_rel}%)."
            ),
        )

    if ctype == "quat_norm_tol":
        entity = _infer_entity(p, db_path, exp_dir)
        tol = float(p.get("tol", p.get("tolerance", p.get("max_error", 1e-6))))
        pos_comp = f"{entity}.world_pos"
        tbl = load_component_table(db_path, pos_comp, export_dir=exp_dir)
        _pos, quat = extract_spatial_pos(tbl, pos_comp)
        max_err = float(np.max(np.abs(np.linalg.norm(quat, axis=1) - 1.0)))
        passed = bool(math.isfinite(max_err) and max_err <= tol)
        return CheckResult(
            name=check.name,
            check_type=ctype,
            passed=passed,
            measured=max_err,
            expected=f"<= {tol}",
            detail=f"{entity} max |norm(q) - 1| = {max_err:.3e} (tol={tol:.3e}).",
        )

    if ctype == "orbital_eccentricity_max":
        entity = _infer_entity(p, db_path, exp_dir)
        max_ecc = float(p.get("max_eccentricity", p.get("max_ecc", p.get("max_e", p.get("max", p.get("threshold", 0.01))))))
        res = analyze_orbital(
            db_path=db_path,
            entity=entity,
            central_mu=float(p.get("central_mu", MU_EARTH_M3_S2)),
            planet_radius_m=float(p.get("planet_radius_m", R_EARTH_M)),
            export_dir=exp_dir,
        )
        use_mean = bool(p.get("use_mean", False))
        obs_e = res["eccentricity_mean"] if use_mean else res["eccentricity_max"]
        passed = bool(math.isfinite(obs_e) and obs_e <= max_ecc)
        return CheckResult(
            name=check.name,
            check_type=ctype,
            passed=passed,
            measured={
                "eccentricity": res["eccentricity"],
                "eccentricity_mean": res["eccentricity_mean"],
                "eccentricity_max": res["eccentricity_max"],
                "orbit_regime": res["orbit_regime"],
            },
            expected=f"<= {max_ecc}",
            detail=f"{entity} orbital eccentricity ({'mean' if use_mean else 'max'}) = {obs_e:.6g} (limit <= {max_ecc}).",
        )

    if ctype == "step_response":
        entity = _infer_entity(p, db_path, exp_dir)
        raw_tv = p.get("target_value", p.get("target", p.get("expected")))
        if raw_tv is None:
            raise ValueError("step_response requires 'target_value' (or 'target') in params.")
        target_value = float(raw_tv)
        axis = str(p.get("axis", p.get("column", "z")))
        band_pct = float(p.get("settling_band_pct", 2.0))
        kin = analyze_kinematics(
            db_path=db_path,
            entity=entity,
            target_value=target_value,
            axis=axis,
            export_dir=exp_dir,
            settling_band_pct=band_pct,
        )
        sr = kin["step_response"]
        failures: list[str] = []
        expected: dict[str, Any] = {"target_value": target_value, "axis": axis}

        overshoot_lim = p.get("max_overshoot_pct", p.get("max_overshoot"))
        if overshoot_lim is not None:
            lim = float(overshoot_lim)
            expected["max_overshoot_pct"] = lim
            if sr["overshoot_pct"] > lim:
                failures.append(f"overshoot={sr['overshoot_pct']:.3g}% > {lim}%")

        settle_lim = p.get("max_settling_time_s", p.get("max_settling_time"))
        if settle_lim is not None:
            lim = float(settle_lim)
            expected["max_settling_time_s"] = lim
            if sr["settling_time_s"] is None or sr["settling_time_s"] > lim:
                failures.append(f"settling_time={sr['settling_time_s']} > {lim}s")

        if p.get("max_rise_time_s") is not None:
            lim = float(p["max_rise_time_s"])
            expected["max_rise_time_s"] = lim
            if sr["rise_time_10_90_s"] is None or sr["rise_time_10_90_s"] > lim:
                failures.append(f"rise_time={sr['rise_time_10_90_s']} > {lim}s")

        ss_lim = p.get("max_steady_state_error", p.get("max_steady_state_err", p.get("tol")))
        if ss_lim is not None:
            lim = float(ss_lim)
            expected["max_steady_state_error"] = lim
            if sr["abs_steady_state_error"] > lim:
                failures.append(f"|ss_err|={sr['abs_steady_state_error']:.4g} > {lim}")

        if p.get("max_rmse") is not None:
            lim = float(p["max_rmse"])
            expected["max_rmse"] = lim
            if sr["rmse"] > lim:
                failures.append(f"rmse={sr['rmse']:.4g} > {lim}")

        passed = len(failures) == 0
        detail = (
            f"{entity}.{axis} step response to {target_value}: overshoot={sr['overshoot_pct']:.3g}%, "
            f"settling={sr['settling_time_s']}, |ss_err|={sr['abs_steady_state_error']:.4g}."
            if passed
            else f"Step response failed: {'; '.join(failures)}."
        )
        return CheckResult(
            name=check.name,
            check_type=ctype,
            passed=passed,
            measured=sr,
            expected=expected,
            detail=detail,
        )

    if ctype == "estimation_rmse_improvement":
        truth_c = p.get("truth_component", p.get("truth", p.get("true_component")))
        est_c = p.get("estimate_component", p.get("estimate", p.get("est_component", p.get("filtered_component"))))
        meas_c = p.get("measurement_component", p.get("measurement", p.get("raw_component")))
        if not truth_c or not est_c:
            raise ValueError(
                "estimation_rmse_improvement requires 'truth_component' and 'estimate_component' in params."
            )
        min_factor = p.get(
            "min_factor",
            p.get("min_reduction_factor", p.get("min_rmse_reduction", p.get("min_improvement_factor"))),
        )
        max_est_rmse = p.get("max_est_rmse", p.get("max_rmse", p.get("tol")))
        if min_factor is None and max_est_rmse is None:
            if meas_c:
                min_factor = 1.0
            else:
                raise ValueError(
                    "estimation_rmse_improvement requires 'min_factor' (with measurement_component) and/or 'max_est_rmse'."
                )
        res = analyze_estimation_error(
            db_path=db_path,
            truth_component=str(truth_c),
            estimate_component=str(est_c),
            measurement_component=str(meas_c) if meas_c else None,
            columns=p.get("columns"),
            export_dir=exp_dir,
        )
        failures: list[str] = []
        expected: dict[str, Any] = {}
        if min_factor is not None:
            mf = float(min_factor)
            expected["min_factor"] = mf
            obs_fac = res.get("rmse_reduction_factor")
            if obs_fac is None or not math.isfinite(obs_fac) or obs_fac < mf:
                failures.append(f"rmse_reduction_factor={obs_fac} < {mf}")
        if max_est_rmse is not None:
            mr = float(max_est_rmse)
            expected["max_est_rmse"] = mr
            obs_rmse = res["est_rmse"]
            if not math.isfinite(obs_rmse) or obs_rmse > mr:
                failures.append(f"est_rmse={obs_rmse:.6g} > {mr}")
        passed = len(failures) == 0
        detail = (
            f"Estimation error ({est_c} vs {truth_c}): est_rmse={res['est_rmse']:.6g}, "
            f"raw_rmse={res['raw_rmse']}, reduction_factor={res['rmse_reduction_factor']}."
            if passed
            else f"Estimation error check failed: {'; '.join(failures)} "
            f"(est_rmse={res['est_rmse']:.6g}, raw_rmse={res['raw_rmse']})."
        )
        return CheckResult(
            name=check.name,
            check_type=ctype,
            passed=passed,
            measured={
                "est_rmse": res["est_rmse"],
                "est_mae": res["est_mae"],
                "raw_rmse": res["raw_rmse"],
                "raw_mae": res["raw_mae"],
                "rmse_reduction_factor": res["rmse_reduction_factor"],
                "rmse_improvement_pct": res["rmse_improvement_pct"],
            },
            expected=expected,
            detail=detail,
        )

    if ctype == "analytic_compare":
        if "case_type" in p:
            case_type = str(p["case_type"])
            entity = _infer_entity(p, db_path, exp_dir)
            ode_params = dict(p.get("ode_params", p))
            tol_raw = p.get("tol", p.get("tolerance", p.get("max_pos_error")))
            if tol_raw is not None and "tolerance" not in ode_params:
                ode_params["tolerance"] = float(tol_raw)
            res = scipy_crosscheck(
                case_type=case_type,
                params=ode_params,
                db_path=db_path,
                entity=entity,
                export_dir=exp_dir,
            )
            passed = bool(res["passed_tolerance"])
            return CheckResult(
                name=check.name,
                check_type=ctype,
                passed=passed,
                measured={
                    "max_pos_error": res["max_pos_error"],
                    "rmse_pos_error": res["rmse_pos_error"],
                    "rel_pos_error": res["rel_pos_error"],
                },
                expected={"tolerance": res["tolerance_used"], "case_type": case_type},
                detail=(
                    f"SciPy DOP853 crosscheck ({case_type}) on {entity}: "
                    f"max_pos_error={res['max_pos_error']:.6g}, rmse={res['rmse_pos_error']:.6g} "
                    f"(tol={res['tolerance_used']:.6g})."
                ),
            )

        # Closed-form analytic comparison on a specific component/column
        comp = str(p["component"])
        col_req = str(p["column"])
        tol = float(p.get("tol", p.get("tolerance", 1e-3)))
        tbl = load_component_table(db_path, comp, export_dir=exp_dir)
        col = resolve_column_name(tbl, col_req, comp)
        t = tbl["time_s"].astype(np.float64, copy=False)
        y = tbl[col].astype(np.float64, copy=False)

        if "expected_series" in p:
            ref = np.asarray(p["expected_series"], dtype=np.float64)
            if len(ref) != len(y):
                raise ValueError(f"expected_series length {len(ref)} != telemetry length {len(y)}.")
        elif "formula" in p:
            formula = str(p["formula"]).lower().strip()
            if formula == "free_fall_z":
                z0 = float(p.get("z0", y[0]))
                vz0 = float(p.get("vz0", 0.0))
                g = float(p.get("gravity", p.get("g", 9.81)))
                ref = z0 + vz0 * t - 0.5 * g * (t ** 2)
            elif formula == "harmonic_x":
                x0 = float(p.get("x0", y[0]))
                v0 = float(p.get("v0", 0.0))
                k = float(p["k"])
                m = float(p.get("mass", 1.0))
                c = float(p.get("c", 0.0))
                wn = math.sqrt(k / m)
                zeta = c / (2.0 * math.sqrt(k * m))
                if zeta < 1.0:
                    wd = wn * math.sqrt(1.0 - zeta ** 2)
                    ref = np.exp(-zeta * wn * t) * (
                        x0 * np.cos(wd * t) + ((v0 + zeta * wn * x0) / wd) * np.sin(wd * t)
                    )
                else:
                    raise ValueError("harmonic_x formula only supports underdamped/undamped (zeta < 1).")
            elif formula == "linear":
                y0 = float(p.get("y0", y[0]))
                rate = float(p["rate"])
                ref = y0 + rate * t
            else:
                raise ValueError(f"Unsupported analytic_compare formula '{formula}'.")
        else:
            raise ValueError(
                "analytic_compare requires 'case_type', 'formula', or 'expected_series' in params."
            )

        abs_err = np.abs(y - ref)
        max_err = float(np.max(abs_err))
        rmse = float(np.sqrt(np.mean(abs_err ** 2)))
        passed = bool(math.isfinite(max_err) and max_err <= tol)
        return CheckResult(
            name=check.name,
            check_type=ctype,
            passed=passed,
            measured={"max_abs_err": max_err, "rmse": rmse},
            expected={"tol": tol},
            detail=f"Analytic compare on {comp}:{col}: max_err={max_err:.6g}, rmse={rmse:.6g} (tol={tol:.6g}).",
        )

    if ctype == "reproducibility":
        other_raw = p.get("other_db_path", p.get("reference_db_path", p.get("other_db", p.get("reference_db"))))
        if other_raw is None:
            raise ValueError("reproducibility check requires 'other_db_path' in params.")
        other_db = Path(other_raw).resolve()
        other_exp = ensure_parquet_export(other_db)
        tol = float(p.get("tol", 1e-12))

        if p.get("component") or p.get("entity"):
            comp_raw = str(p.get("component", "world_pos"))
            ent = p.get("entity")
            target_comps = [comp_raw if ("." in comp_raw or not ent) else f"{ent}.{comp_raw}"]
        else:
            c1 = {c["component"] for c in list_exported_components(db_path, export_dir=exp_dir)}
            c2 = {c["component"] for c in list_exported_components(other_db, export_dir=other_exp)}
            only_primary = sorted(c1 - c2)
            only_other = sorted(c2 - c1)
            if only_primary or only_other:
                return CheckResult(
                    name=check.name,
                    check_type=ctype,
                    passed=False,
                    measured={
                        "only_in_primary": only_primary,
                        "only_in_other": only_other,
                        "common_components": len(c1 & c2),
                    },
                    expected={"identical_component_sets": True, "max_abs_diff": f"<= {tol}"},
                    detail=(
                        f"Reproducibility failed: component sets differ "
                        f"(only_in_primary={only_primary}, only_in_other={only_other})."
                    ),
                )
            target_comps = sorted(c1)
            if not target_comps:
                return CheckResult(
                    name=check.name,
                    check_type=ctype,
                    passed=False,
                    measured={"common_components": 0},
                    expected={"tol": tol},
                    detail="No exported components found in primary and reference databases.",
                )

        max_diff = 0.0
        mismatches: list[str] = []
        for comp in target_comps:
            t1 = load_component_table(db_path, comp, export_dir=exp_dir)
            t2 = load_component_table(other_db, comp, export_dir=other_exp)
            if len(t1["time_s"]) != len(t2["time_s"]):
                mismatches.append(f"{comp}: row count {len(t1['time_s'])} != {len(t2['time_s'])}")
                continue
            for col in t1:
                if col == "time_us":
                    continue
                if col not in t2:
                    mismatches.append(f"{comp}: missing column {col} in reference DB")
                    continue
                a1 = t1[col].astype(np.float64, copy=False)
                a2 = t2[col].astype(np.float64, copy=False)
                d = float(np.max(np.abs(a1 - a2))) if len(a1) > 0 else 0.0
                if not math.isfinite(d):
                    mismatches.append(f"{comp}:{col} non-finite diff")
                else:
                    max_diff = max(max_diff, d)
                    if d > tol:
                        mismatches.append(f"{comp}:{col} max_diff={d:.3e} > {tol:.3e}")

        passed = len(mismatches) == 0 and max_diff <= tol
        return CheckResult(
            name=check.name,
            check_type=ctype,
            passed=passed,
            measured={"max_abs_diff": max_diff, "components_checked": len(target_comps), "mismatches": mismatches},
            expected={"max_abs_diff": f"<= {tol}"},
            detail=(
                f"Reproducibility verified across {len(target_comps)} component(s): max_diff={max_diff:.3e} <= {tol:.3e}."
                if passed
                else f"Reproducibility failed: {'; '.join(mismatches[:5])}"
            ),
        )

    if ctype == "powered_descent":
        entity = _infer_entity(p, db_path, exp_dir)
        raw_g = p.get("gravity_g", p.get("gravity", p.get("g")))
        res = analyze_powered_descent(
            db_path=db_path,
            entity=entity,
            dry_mass=float(p["dry_mass"]) if p.get("dry_mass") is not None else None,
            prop_component=p.get("prop_component", p.get("propellant_component", p.get("fuel_component"))),
            gravity_g=float(raw_g) if raw_g is not None else None,
            ground_z=float(p.get("ground_z", p.get("surface_z", 0.0))),
            export_dir=exp_dir,
        )

        failures: list[str] = []
        expected: dict[str, Any] = {}

        if res.get("has_nan"):
            failures.append("non-finite values in descent telemetry")

        max_td_speed = p.get(
            "max_touchdown_speed_m_s",
            p.get(
                "max_touchdown_speed",
                p.get("max_impact_speed_m_s", p.get("max_impact_speed", p.get("max_landing_speed"))),
            ),
        )
        max_td_vz = p.get("max_touchdown_vz_m_s", p.get("max_abs_touchdown_vz", p.get("max_touchdown_vz")))
        max_g_lim = p.get("max_decel_g", p.get("max_g_load", p.get("max_g", p.get("max_accel_g"))))
        min_prop = p.get(
            "min_remaining_propellant_kg",
            p.get("min_remaining_prop_kg", p.get("min_propellant_kg", p.get("min_fuel_kg", p.get("min_prop_kg")))),
        )
        max_final_z = p.get("max_final_z", p.get("max_touchdown_z"))
        min_final_z = p.get("min_final_z")

        has_any_td_bound = max_td_speed is not None or max_td_vz is not None
        has_any_bound = any(x is not None for x in (max_td_speed, max_td_vz, max_g_lim, min_prop, max_final_z, min_final_z))
        require_td = bool(p.get("require_touchdown", has_any_td_bound or not has_any_bound))
        if require_td:
            expected["touchdown_detected"] = True
            if not res["touchdown_detected"]:
                failures.append(f"touchdown not detected (min_z={res['min_z']:.4g}, final_z={res['final_z']:.4g})")

        if max_td_speed is not None:
            lim = float(max_td_speed)
            expected["max_touchdown_speed_m_s"] = lim
            obs_spd = res["touchdown_speed_m_s"]
            if obs_spd is None or not math.isfinite(obs_spd) or obs_spd > lim:
                failures.append(f"touchdown_speed={obs_spd} > {lim} m/s")

        if max_td_vz is not None:
            lim = float(max_td_vz)
            expected["max_abs_touchdown_vz_m_s"] = lim
            obs_vz = res["touchdown_vz_m_s"]
            if obs_vz is None or not math.isfinite(obs_vz) or abs(obs_vz) > lim:
                failures.append(f"|touchdown_vz|={abs(obs_vz) if obs_vz is not None else None} > {lim} m/s")

        if max_g_lim is not None:
            lim = float(max_g_lim)
            expected["max_decel_g"] = lim
            if not math.isfinite(res["max_decel_g"]) or res["max_decel_g"] > lim:
                failures.append(f"max_decel_g={res['max_decel_g']:.4g}g > {lim}g")

        if min_prop is not None:
            lim = float(min_prop)
            expected["min_remaining_propellant_kg"] = lim
            obs_prop = res["remaining_propellant_kg"]
            if obs_prop is None or not math.isfinite(obs_prop) or obs_prop < lim:
                failures.append(f"remaining_propellant_kg={obs_prop} < {lim} kg")

        if max_final_z is not None:
            lim = float(max_final_z)
            expected["max_final_z"] = lim
            if res["final_z"] > lim:
                failures.append(f"final_z={res['final_z']:.4g} > {lim}")

        if min_final_z is not None:
            lim = float(min_final_z)
            expected["min_final_z"] = lim
            if res["final_z"] < lim:
                failures.append(f"final_z={res['final_z']:.4g} < {lim}")

        passed = len(failures) == 0
        detail = (
            f"{entity} powered descent: touchdown={res['touchdown_detected']} "
            f"(speed={res['touchdown_speed_m_s']}, vz={res['touchdown_vz_m_s']}), "
            f"max_decel={res['max_decel_g']:.3g}g, rem_prop={res['remaining_propellant_kg']} kg."
            if passed
            else f"Powered descent check failed: {'; '.join(failures)}."
        )
        return CheckResult(
            name=check.name,
            check_type=ctype,
            passed=passed,
            measured={
                "touchdown_detected": res["touchdown_detected"],
                "touchdown_time_s": res["touchdown_time_s"],
                "touchdown_speed_m_s": res["touchdown_speed_m_s"],
                "touchdown_vz_m_s": res["touchdown_vz_m_s"],
                "max_decel_g": res["max_decel_g"],
                "initial_mass": res["initial_mass"],
                "final_mass": res["final_mass"],
                "remaining_propellant_kg": res["remaining_propellant_kg"],
                "propellant_used_kg": res["propellant_used_kg"],
                "min_z": res["min_z"],
                "final_z": res["final_z"],
            },
            expected=expected,
            detail=detail,
        )

    if ctype == "system_id_match":
        entity = _infer_entity(p, db_path, exp_dir)
        model_type = str(p.get("model_type", p.get("model", "damped_oscillator")))
        res = analyze_system_id(
            db_path=db_path,
            entity=entity,
            model_type=model_type,
            axis=str(p.get("axis", "x")),
            component=p.get("component"),
            column=p.get("column"),
            mass=float(p["mass"]) if p.get("mass") is not None else None,
            export_dir=exp_dir,
        )

        # Normalize expected parameter targets from dict or flat aliases
        key_alias_map = {
            "k": "k_est",
            "k_est": "k_est",
            "expected_k": "k_est",
            "k_expected": "k_est",
            "k_true": "k_est",
            "c": "c_est",
            "c_est": "c_est",
            "expected_c": "c_est",
            "c_expected": "c_est",
            "c_true": "c_est",
            "omega_n": "omega_n",
            "expected_omega_n": "omega_n",
            "omega_n_expected": "omega_n",
            "zeta": "zeta",
            "expected_zeta": "zeta",
            "zeta_expected": "zeta",
            "omega_d": "omega_d",
            "expected_omega_d": "omega_d",
            "g": "g_est",
            "g_est": "g_est",
            "expected_g": "g_est",
            "g_expected": "g_est",
            "g_true": "g_est",
            "k_drag_over_m": "k_drag_over_m",
            "expected_k_drag_over_m": "k_drag_over_m",
            "k_drag_over_m_expected": "k_drag_over_m",
            "tau": "tau_s",
            "tau_s": "tau_s",
            "expected_tau": "tau_s",
            "expected_tau_s": "tau_s",
            "tau_expected": "tau_s",
            "steady_state": "steady_state",
            "expected_steady_state": "steady_state",
            "steady_state_expected": "steady_state",
        }

        targets: dict[str, float] = {}
        raw_dict = p.get("expected_params") or p.get("targets") or (
            p.get("expected") if isinstance(p.get("expected"), dict) else None
        )
        if isinstance(raw_dict, dict):
            for rk, rv in raw_dict.items():
                mapped = key_alias_map.get(str(rk).lower(), str(rk))
                targets[mapped] = float(rv)
        for fk, fv in p.items():
            low_k = str(fk).lower()
            if low_k in key_alias_map and fv is not None and not isinstance(fv, (dict, list, bool)):
                targets.setdefault(key_alias_map[low_k], float(fv))

        if p.get("rel_tol") is not None:
            rel_tol: Optional[float] = float(p["rel_tol"])
        elif p.get("rel_tolerance") is not None:
            rel_tol = float(p["rel_tolerance"])
        elif p.get("tol_pct") is not None:
            rel_tol = float(p["tol_pct"]) / 100.0
        elif p.get("tol") is not None:
            rel_tol = float(p["tol"])
        else:
            rel_tol = 0.05

        abs_tol = float(p["abs_tol"]) if p.get("abs_tol") is not None else None
        min_r2 = p.get("min_r2", p.get("min_r_squared", p.get("r2_min")))
        max_rmse = p.get("max_rmse", p.get("max_fit_rmse"))
        if not targets and min_r2 is None and max_rmse is None:
            min_r2 = 0.95

        failures: list[str] = []
        expected: dict[str, Any] = {"model_type": model_type}
        if min_r2 is not None:
            lim = float(min_r2)
            expected["min_r2"] = lim
            if not math.isfinite(res["r2"]) or res["r2"] < lim:
                failures.append(f"r2={res['r2']:.6g} < {lim}")
        if max_rmse is not None:
            lim = float(max_rmse)
            expected["max_rmse"] = lim
            if not math.isfinite(res["fit_rmse"]) or res["fit_rmse"] > lim:
                failures.append(f"fit_rmse={res['fit_rmse']:.6g} > {lim}")

        param_errors: dict[str, dict[str, Any]] = {}
        for pname, ptarget in targets.items():
            est_val = res.get(pname)
            if est_val is None or not math.isfinite(float(est_val)):
                failures.append(f"{pname} unavailable/non-finite (expected {ptarget})")
                param_errors[pname] = {"estimated": est_val, "expected": ptarget, "rel_err": None}
                continue
            est_f = float(est_val)
            abs_e = abs(est_f - ptarget)
            rel_e = abs_e / max(abs(ptarget), 1e-12)
            param_errors[pname] = {"estimated": est_f, "expected": ptarget, "abs_err": abs_e, "rel_err": rel_e}
            ok_rel = True if rel_tol is None else (rel_e <= rel_tol)
            ok_abs = False if abs_tol is None else (abs_e <= abs_tol)
            if not (ok_rel or ok_abs):
                failures.append(f"{pname}={est_f:.6g} vs expected {ptarget:.6g} (rel_err={rel_e * 100:.2f}% > {(rel_tol or 0.0) * 100:.2f}%)")

        if targets:
            expected["targets"] = targets
            expected["rel_tol"] = rel_tol
            if abs_tol is not None:
                expected["abs_tol"] = abs_tol

        passed = len(failures) == 0
        detail = (
            f"System ID ({model_type}) on {entity}: r2={res['r2']:.6g}, fit_rmse={res['fit_rmse']:.4g}"
            + (f", matched {list(targets.keys())}." if targets else ".")
            if passed
            else f"System ID ({model_type}) failed: {'; '.join(failures)}."
        )
        return CheckResult(
            name=check.name,
            check_type=ctype,
            passed=passed,
            measured={
                "model_type": res["model_type"],
                "r2": res["r2"],
                "fit_rmse": res["fit_rmse"],
                "param_errors": param_errors,
                "estimated": {
                    k: res[k]
                    for k in (
                        "omega_n",
                        "zeta",
                        "omega_d",
                        "k_est",
                        "c_est",
                        "g_est",
                        "k_drag_over_m",
                        "tau_s",
                        "steady_state",
                    )
                    if k in res
                },
            },
            expected=expected,
            detail=detail,
        )

    raise ValueError(
        f"Unsupported check_type '{check.check_type}'. Supported: {SUPPORTED_CHECK_TYPES}"
    )


def verify_run(
    db_path: Path,
    checks: list[Union[VerificationCheck, dict[str, Any]]],
    assumptions: Optional[list[str]] = None,
    include_auto_finiteness: bool = True,
    export_dir: Optional[Path] = None,
) -> VerificationReport:
    """Run independent deterministic verification checks against real Elodin DB telemetry.

    Automatically prepends a finiteness check (zero NaN/Inf across all exported components,
    at least 2 simulation rows) unless `include_auto_finiteness=False`.
    """
    db = Path(db_path).resolve()
    exp_dir = ensure_parquet_export(db, export_dir=export_dir)
    assump_list = list(assumptions) if assumptions is not None else []

    normalized: list[VerificationCheck] = []
    for raw in checks:
        if isinstance(raw, VerificationCheck):
            normalized.append(raw)
        elif isinstance(raw, dict):
            normalized.append(VerificationCheck(**raw))
        else:
            raise TypeError(f"Expected VerificationCheck or dict, got {type(raw).__name__}")

    if include_auto_finiteness:
        has_auto = any(
            c.check_type.lower().strip() == "finiteness" and c.params.get("component") is None
            for c in normalized
        )
        if not has_auto:
            normalized.insert(
                0,
                VerificationCheck(
                    name="auto_finiteness",
                    check_type="finiteness",
                    params={"min_rows": 2},
                ),
            )

    results: list[CheckResult] = []
    for chk in normalized:
        try:
            res = _eval_check(chk, db, exp_dir)
        except Exception as exc:
            res = CheckResult(
                name=chk.name,
                check_type=chk.check_type,
                passed=False,
                measured=None,
                expected=chk.params,
                detail=f"Check raised {type(exc).__name__}: {exc}",
            )
        results.append(res)

    passed_count = sum(1 for r in results if r.passed)
    failed_count = len(results) - passed_count
    overall_passed = failed_count == 0 and len(results) > 0
    evidence_hash = _compute_evidence_hash(db, exp_dir, results, assump_list)

    return VerificationReport(
        passed=overall_passed,
        total_checks=len(results),
        passed_checks=passed_count,
        failed_checks=failed_count,
        checks=results,
        db_path=str(db),
        evidence_hash=evidence_hash,
        assumptions=assump_list,
    )
