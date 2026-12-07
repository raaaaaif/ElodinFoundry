"""AlphaEvolve / Karpathy Autonomous Closed-Loop Simulation Design Optimizer.

Runs 100% deterministic (seeded), zero-LLM-token multi-generation optimization over
parallel 4-port-safe real Elodin v0.21.1 simulations:
  - Generation 0: Stratified Latin Hypercube Sampling (LHS) across parameter bounds
  - Generations 1..G: Adaptive Elitist Evolutionary + Shrink-Box Local Refinement
    around top-2 feasible (or lowest-violation) elites, combining shrink-radius
    Gaussian perturbation (0.35 -> 0.18 -> 0.08 of span), arithmetic crossover
    between top-2 elites, and one exploratory sample per generation.
  - Exact lexicographic feasibility ranking over optional hard metric constraints.
  - Spearman rank sensitivity analysis across all succeeded evaluations.
"""

from __future__ import annotations

import concurrent.futures
import math
import threading
from pathlib import Path
from typing import Any, Optional

import numpy as np
from scipy import stats

from elodin_workbench.analysis.physics import dispatch_physics_analysis
from elodin_workbench.analysis.telemetry import ensure_parquet_export

_SHRINK_SCHEDULE: tuple[float, ...] = (0.35, 0.18, 0.08)


def _finite_float(val: Any) -> Optional[float]:
    if isinstance(val, bool) or val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return f


def extract_metric_value(metrics: dict[str, Any], key: str) -> Optional[float]:
    """Extract a numeric metric via direct, dot-path, or recursive flat lookup."""
    if not isinstance(metrics, dict) or not key:
        return None

    # 1. Exact top-level key
    if key in metrics:
        v = _finite_float(metrics[key])
        if v is not None:
            return v

    # 2. Explicit dot-path lookup (e.g. "step_response.overshoot_pct")
    if "." in key:
        cur: Any = metrics
        for part in key.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                cur = None
                break
        v = _finite_float(cur)
        if v is not None:
            return v

    # 3. Recursive breadth-first lookup for flat key (or leaf segment of dotted key)
    leaf = key.split(".")[-1]
    queue: list[dict[str, Any]] = [metrics]
    visited: set[int] = {id(metrics)}
    while queue:
        node = queue.pop(0)
        for target_k in (key, leaf):
            if target_k in node:
                v = _finite_float(node[target_k])
                if v is not None:
                    return v
        for val in node.values():
            if isinstance(val, dict) and id(val) not in visited:
                visited.add(id(val))
                queue.append(val)
    return None


def evaluate_constraints(
    metrics: dict[str, Any],
    constraints: Optional[list[dict[str, Any]]],
) -> tuple[bool, float]:
    """Evaluate hard constraints `[{metric, min?, max?}]` -> `(feasible, normalized_violation)`."""
    if not constraints:
        return True, 0.0

    feasible = True
    total_violation = 0.0
    for item in constraints:
        if not isinstance(item, dict) or "metric" not in item:
            continue
        c_metric = str(item["metric"])
        c_min = _finite_float(item.get("min"))
        c_max = _finite_float(item.get("max"))
        val = extract_metric_value(metrics, c_metric)
        if val is None:
            feasible = False
            total_violation += 1.0
            continue
        if c_min is not None and val < c_min:
            feasible = False
            scale = max(abs(c_min), 1.0)
            total_violation += (c_min - val) / scale
        if c_max is not None and val > c_max:
            feasible = False
            scale = max(abs(c_max), 1.0)
            total_violation += (val - c_max) / scale

    return feasible, float(total_violation)


def compute_objective_score(
    metric_val: Optional[float],
    *,
    objective: str,
    target_value: Optional[float] = None,
) -> Optional[float]:
    """Convert raw metric to a minimization score (lower is strictly better)."""
    if metric_val is None:
        return None
    if target_value is not None:
        return abs(metric_val - float(target_value))
    if objective == "maximize":
        return -metric_val
    return metric_val


def _trial_rank_key(trial: dict[str, Any]) -> tuple[int, int, float, float, int]:
    """Exact lexicographic ranking key (lower tuple is strictly better).

    1. Succeeded run with finite objective metric outranks missing-metric or failed runs.
    2. Feasible solutions ALWAYS outrank infeasible solutions.
    3. Infeasible solutions are ranked by sum of normalized constraint violations.
    4. Ties broken by objective score (lower is better), then deterministic eval index.
    """
    has_metric = bool(trial["success"]) and trial["metric"] is not None and trial["score"] is not None
    status_rank = 0 if has_metric else (1 if trial["success"] else 2)
    feas_rank = 0 if (has_metric and trial["feasible"]) else 1
    viol = 0.0 if feas_rank == 0 else float(trial["violation"])
    score = float(trial["score"]) if trial["score"] is not None else float("inf")
    return (status_rank, feas_rank, viol, score, int(trial["eval_index"]))


def _latin_hypercube_sample(
    rng: np.random.Generator,
    lows: np.ndarray,
    highs: np.ndarray,
    n_samples: int,
) -> list[np.ndarray]:
    """Generate `n_samples` stratified Latin Hypercube points clamped to `[lows, highs]`."""
    dim = len(lows)
    if n_samples <= 0 or dim == 0:
        return []
    mat = np.zeros((n_samples, dim), dtype=np.float64)
    for d in range(dim):
        strata = (np.arange(n_samples, dtype=np.float64) + rng.random(n_samples)) / float(n_samples)
        perm = rng.permutation(n_samples)
        u = strata[perm]
        vals = lows[d] + u * (highs[d] - lows[d])
        mat[:, d] = np.clip(vals, lows[d], highs[d])
    return [mat[i].copy() for i in range(n_samples)]


def _shrink_radius(generation: int) -> float:
    """Adaptive shrink radius schedule: 0.35 -> 0.18 -> 0.08 -> smooth decay."""
    if generation <= 0:
        return _SHRINK_SCHEDULE[0]
    idx = generation - 1
    if idx < len(_SHRINK_SCHEDULE):
        return _SHRINK_SCHEDULE[idx]
    return max(0.02, _SHRINK_SCHEDULE[-1] * (0.6 ** (idx - len(_SHRINK_SCHEDULE) + 1)))


def _propose_generation_candidates(
    rng: np.random.Generator,
    ranked_trials: list[dict[str, Any]],
    param_names: list[str],
    lows: np.ndarray,
    highs: np.ndarray,
    generation: int,
    batch_size: int,
    seen_vectors: list[np.ndarray],
) -> list[np.ndarray]:
    """Propose next-generation candidates via crossover, shrink-box refinement, and exploration."""
    dim = len(param_names)
    spans = highs - lows
    radius = _shrink_radius(generation)

    def _to_vec(trial: dict[str, Any]) -> np.ndarray:
        return np.array([float(trial["opt_params"][k]) for k in param_names], dtype=np.float64)

    elite1 = _to_vec(ranked_trials[0])
    elite2 = _to_vec(ranked_trials[1]) if len(ranked_trials) >= 2 else elite1.copy()

    def _is_duplicate(vec: np.ndarray) -> bool:
        scale = np.maximum(spans, 1e-9)
        for prev in seen_vectors:
            if float(np.max(np.abs(vec - prev) / scale)) < 1e-6:
                return True
        return False

    def _dedupe(vec: np.ndarray) -> np.ndarray:
        cand = np.clip(vec, lows, highs)
        for attempt in range(6):
            if not _is_duplicate(cand):
                return cand
            nudge_scale = max(0.02, radius * (0.5 ** attempt))
            cand = np.clip(cand + rng.normal(0.0, nudge_scale, size=dim) * spans, lows, highs)
        return cand

    candidates: list[np.ndarray] = []

    for slot in range(batch_size):
        if batch_size >= 3 and slot == batch_size - 1:
            # One exploratory sample per generation to avoid local optima
            raw = lows + rng.random(dim) * spans
        elif slot == 0 and len(ranked_trials) >= 2:
            # Arithmetic crossover between top-2 elites + mild shrink jitter
            alpha = float(rng.uniform(0.25, 0.75))
            base = alpha * elite1 + (1.0 - alpha) * elite2
            raw = base + rng.normal(0.0, 0.25 * radius, size=dim) * spans
        elif slot % 2 == 1 or len(ranked_trials) < 2:
            # Shrink-box Gaussian local refinement around top elite
            raw = elite1 + rng.normal(0.0, radius, size=dim) * spans
        else:
            # Alternate between coordinate-focused elite1 refinement and elite2 local perturbation
            if dim >= 2 and (slot // 2) % 2 == 1:
                coord = int((generation + slot) % dim)
                raw = elite1.copy()
                raw[coord] = raw[coord] + float(rng.normal(0.0, radius)) * spans[coord]
            else:
                raw = elite2 + rng.normal(0.0, radius, size=dim) * spans

        cand = _dedupe(raw)
        candidates.append(cand)
        seen_vectors.append(cand.copy())

    return candidates


def _compute_spearman_sensitivity(
    trials: list[dict[str, Any]],
    param_names: list[str],
) -> dict[str, dict[str, Any]]:
    """Compute Spearman (and Pearson) correlations between each optimized parameter and metric."""
    valid = [t for t in trials if t["success"] and t["metric"] is not None]
    sensitivity: dict[str, dict[str, Any]] = {}
    for pkey in param_names:
        xs: list[float] = []
        ys: list[float] = []
        for t in valid:
            fx = _finite_float(t["opt_params"].get(pkey))
            fy = _finite_float(t["metric"])
            if fx is not None and fy is not None:
                xs.append(fx)
                ys.append(fy)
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

    return dict(
        sorted(
            sensitivity.items(),
            key=lambda kv: abs(kv[1].get("spearman_rho") or 0.0),
            reverse=True,
        )
    )


def _select_run_prefix(workspace_dir: Path, seed: int) -> str:
    """Deterministic run prefix that avoids clobbering earlier optimizations in the same workspace."""
    runs_dir = workspace_dir / "runs"
    base = f"opt_s{seed}"
    if not (runs_dir / f"{base}_g00_e00").exists():
        return base
    seq = 2
    while (runs_dir / f"{base}_{seq}_g00_e00").exists():
        seq += 1
    return f"{base}_{seq}"


def run_design_optimization(
    runner: Any,
    sim_path: Path,
    workspace_dir: Path,
    *,
    entity: str,
    parameter_bounds: dict[str, list[float]],
    analysis_type: str = "kinematics",
    metric_key: str = "max_z",
    objective: str = "minimize",
    target_value: Optional[float] = None,
    constraints: Optional[list[dict[str, Any]]] = None,
    fixed_params: Optional[dict[str, Any]] = None,
    analysis_params: Optional[dict[str, Any]] = None,
    max_evaluations: int = 18,
    population_size: int = 6,
    seed: int = 42,
    max_ticks: Optional[int] = None,
    workers: int = 4,
    store: Any = None,
    workspace_id: str = "default",
    task_id: Optional[str] = None,
) -> dict[str, Any]:
    """Run deterministic closed-loop parallel design optimization over real Elodin simulations."""
    if not parameter_bounds:
        raise ValueError("parameter_bounds must be a non-empty mapping of {param: [low, high]}.")

    obj_norm = objective.lower().strip()
    if obj_norm not in ("minimize", "maximize"):
        raise ValueError(f"objective must be 'minimize' or 'maximize'; got '{objective}'.")

    param_names = sorted(parameter_bounds.keys())
    clean_bounds: dict[str, list[float]] = {}
    lows_list: list[float] = []
    highs_list: list[float] = []
    for pname in param_names:
        b = parameter_bounds[pname]
        if not isinstance(b, (list, tuple)) or len(b) != 2:
            raise ValueError(f"parameter_bounds['{pname}'] must be a [low, high] pair.")
        lo = _finite_float(b[0])
        hi = _finite_float(b[1])
        if lo is None or hi is None or lo > hi:
            raise ValueError(f"Invalid bounds for '{pname}': {b!r} (require finite low <= high).")
        clean_bounds[pname] = [lo, hi]
        lows_list.append(lo)
        highs_list.append(hi)

    lows = np.asarray(lows_list, dtype=np.float64)
    highs = np.asarray(highs_list, dtype=np.float64)

    max_evals = max(1, int(max_evaluations))
    pop_size = max(1, min(int(population_size), max_evals))
    max_workers = max(1, int(workers))
    sim_file = Path(sim_path).resolve()
    ws_dir = Path(workspace_dir).resolve()
    ws_dir.mkdir(parents=True, exist_ok=True)

    target_f = _finite_float(target_value) if target_value is not None else None
    constraint_list = list(constraints or [])
    base_fixed = dict(fixed_params or {})
    elodin_db_bin = getattr(getattr(runner, "config", None), "elodin_db_bin", None)
    run_prefix = _select_run_prefix(ws_dir, int(seed))
    rng = np.random.default_rng(int(seed))
    store_lock = threading.Lock()

    def _vec_to_opt_params(vec: np.ndarray) -> dict[str, float]:
        return {
            pname: round(float(np.clip(vec[i], lows[i], highs[i])), 8)
            for i, pname in enumerate(param_names)
        }

    def _eval_one(eval_idx: int, generation: int, opt_params: dict[str, float]) -> dict[str, Any]:
        full_params: dict[str, Any] = dict(base_fixed)
        full_params.update(opt_params)
        rid = f"{run_prefix}_g{generation:02d}_e{eval_idx:02d}"
        dbp = ws_dir / "runs" / rid / "db"

        run_res = runner.run_simulation(
            sim_file,
            db_path=dbp,
            run_id=rid,
            max_ticks=max_ticks,
            params_env=full_params,
            timeout=90,
        )

        metrics: dict[str, Any] = {}
        eval_error = run_res.error
        if run_res.success:
            try:
                ensure_parquet_export(dbp, elodin_db_bin=elodin_db_bin)
                ap = dict(analysis_params or {})
                ap["entity"] = entity
                atype = analysis_type.lower().strip()
                if atype == "step_response" and "target_value" not in ap and "target" not in ap:
                    if target_f is not None:
                        ap["target_value"] = target_f
                    else:
                        atype = "kinematics"
                metrics = dispatch_physics_analysis(dbp, atype, ap)
            except Exception as exc:
                eval_error = f"Analysis error: {exc}"

        if store is not None:
            with store_lock:
                store.record_sim_run(
                    run_id=rid,
                    task_id=task_id,
                    workspace_id=workspace_id,
                    sim_path=str(sim_file),
                    db_path=str(dbp),
                    sim_sha256=run_res.sim_sha256,
                    success=run_res.success,
                    wall_time_s=run_res.wall_time_s,
                    cranelift_ms=run_res.cranelift_ms,
                    params=full_params,
                    components=run_res.components,
                    metrics=metrics,
                )

        metric_val = extract_metric_value(metrics, metric_key) if run_res.success else None
        score_val = compute_objective_score(metric_val, objective=obj_norm, target_value=target_f)
        if run_res.success and metric_val is not None:
            feasible, violation = evaluate_constraints(metrics, constraint_list)
        elif run_res.success:
            _, c_viol = evaluate_constraints(metrics, constraint_list)
            feasible = False
            violation = float(c_viol) + 10.0
        else:
            feasible = False
            violation = 100.0

        return {
            "eval_index": eval_idx,
            "run_id": rid,
            "generation": generation,
            "opt_params": opt_params,
            "params": full_params,
            "metric": metric_val,
            "score": score_val,
            "feasible": feasible,
            "violation": round(float(violation), 8),
            "success": bool(run_res.success),
            "error": eval_error,
        }

    all_trials: list[dict[str, Any]] = []
    seen_vectors: list[np.ndarray] = []
    generation_history: list[dict[str, Any]] = []
    generation = 0

    while len(all_trials) < max_evals:
        remaining = max_evals - len(all_trials)
        batch_size = min(pop_size, remaining)

        if generation == 0:
            vectors = _latin_hypercube_sample(rng, lows, highs, batch_size)
            for vec in vectors:
                seen_vectors.append(vec.copy())
        else:
            ranked = sorted(all_trials, key=_trial_rank_key)
            vectors = _propose_generation_candidates(
                rng=rng,
                ranked_trials=ranked,
                param_names=param_names,
                lows=lows,
                highs=highs,
                generation=generation,
                batch_size=batch_size,
                seen_vectors=seen_vectors,
            )

        start_idx = len(all_trials)
        batch_jobs = [
            (start_idx + offset, generation, _vec_to_opt_params(vec))
            for offset, vec in enumerate(vectors)
        ]

        batch_results: list[dict[str, Any]] = []
        n_workers = min(max_workers, len(batch_jobs))
        if n_workers <= 1:
            for e_idx, gen_idx, p_opt in batch_jobs:
                batch_results.append(_eval_one(e_idx, gen_idx, p_opt))
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
                futs = [
                    pool.submit(_eval_one, e_idx, gen_idx, p_opt)
                    for e_idx, gen_idx, p_opt in batch_jobs
                ]
                for fut in concurrent.futures.as_completed(futs):
                    batch_results.append(fut.result())

        # Restore deterministic evaluation order before updating history
        batch_results.sort(key=lambda item: item["eval_index"])
        all_trials.extend(batch_results)

        best_so_far = min(all_trials, key=_trial_rank_key)
        generation_history.append(
            {
                "generation": generation,
                "eval_count": len(all_trials),
                "best_metric": best_so_far["metric"],
                "best_feasible": best_so_far["feasible"],
                "best_violation": best_so_far["violation"],
                "best_run_id": best_so_far["run_id"],
            }
        )
        generation += 1

    best_trial = min(all_trials, key=_trial_rank_key) if all_trials else None
    succeeded_count = sum(1 for t in all_trials if t["success"])
    feasible_count = sum(1 for t in all_trials if t["success"] and t["metric"] is not None and t["feasible"])
    sensitivity = _compute_spearman_sensitivity(all_trials, param_names)

    compact_runs: list[dict[str, Any]] = []
    for t in all_trials:
        entry: dict[str, Any] = {
            "run_id": t["run_id"],
            "generation": t["generation"],
            "params": t["params"],
            "metric": t["metric"],
            "feasible": t["feasible"],
            "violation": t["violation"],
            "success": t["success"],
        }
        if not t["success"] and t.get("error"):
            entry["error"] = t["error"]
        compact_runs.append(entry)

    has_valid_best = best_trial is not None and best_trial["success"] and best_trial["metric"] is not None
    return {
        "ok": has_valid_best,
        "entity": entity,
        "analysis_type": analysis_type,
        "metric_key": metric_key,
        "objective": obj_norm,
        "target_value": target_f,
        "parameter_bounds": clean_bounds,
        "total_evaluations": len(all_trials),
        "succeeded_count": succeeded_count,
        "feasible_count": feasible_count,
        "best_run_id": best_trial["run_id"] if has_valid_best else None,
        "best_params": dict(best_trial["params"]) if has_valid_best else {},
        "best_metric": best_trial["metric"] if has_valid_best else None,
        "best_score": best_trial["score"] if has_valid_best else None,
        "best_feasible": bool(best_trial["feasible"]) if has_valid_best else False,
        "best_violation": float(best_trial["violation"]) if best_trial is not None else 0.0,
        "generation_history": generation_history,
        "parameter_sensitivity": sensitivity,
        "runs": compact_runs,
    }
