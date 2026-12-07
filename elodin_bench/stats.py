"""Publication-grade statistical analysis engine for ElodinBench v2.

Provides exact Wilson score confidence intervals, paired exact McNemar's test,
paired bootstrap confidence intervals, matched-pair condition comparisons,
and cost-reliability Pareto frontier extraction.
"""

from __future__ import annotations

import math
from dataclasses import asdict, is_dataclass
from typing import Any, Optional, Sequence

import numpy as np
from scipy import stats


def wilson_ci(
    passed: int,
    total: int,
    z: float = 1.959963984540054,
) -> tuple[float, float]:
    """Compute exact two-sided Wilson score confidence interval for a binomial proportion."""
    if total < 0:
        raise ValueError(f"total must be >= 0, got {total}")
    if total == 0:
        return (0.0, 0.0)
    if passed < 0 or passed > total:
        raise ValueError(f"passed must be in [0, {total}], got {passed}")
    if z <= 0.0:
        raise ValueError(f"z must be > 0, got {z}")

    n = float(total)
    p = float(passed) / n
    z2 = float(z) * float(z)
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (float(z) * math.sqrt((p * (1.0 - p)) / n + z2 / (4.0 * n * n))) / denom
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    return (lo, hi)


def mcnemar_exact(b: int, c: int) -> dict[str, Any]:
    """Exact two-sided binomial McNemar test for paired discordant outcomes.

    Args:
        b: Count where Condition A passed and Condition B failed.
        c: Count where Condition A failed and Condition B passed.
    """
    if b < 0 or c < 0:
        raise ValueError(f"Discordant counts must be non-negative, got b={b}, c={c}")

    n_discordant = int(b + c)
    if n_discordant == 0:
        p_value = 1.0
    else:
        p_value = float(stats.binomtest(int(min(b, c)), n=n_discordant, p=0.5, alternative="two-sided").pvalue)

    if b > 0:
        odds_ratio: Optional[float] = float(c) / float(b)
    elif c == 0:
        odds_ratio = 1.0
    else:
        odds_ratio = None

    return {
        "b_a_pass_b_fail": int(b),
        "c_a_fail_b_pass": int(c),
        "n_discordant": n_discordant,
        "net_gain_b_minus_a": int(c - b),
        "p_value": p_value,
        "significant_05": bool(p_value < 0.05),
        "odds_ratio": round(odds_ratio, 6) if odds_ratio is not None else None,
    }


def paired_bootstrap_ci(
    a_outcomes: Sequence[int | float | bool],
    b_outcomes: Sequence[int | float | bool],
    *,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired bootstrap 95% confidence interval for mean(b) - mean(a)."""
    if len(a_outcomes) != len(b_outcomes):
        raise ValueError(
            f"Paired outcome lists must have identical length ({len(a_outcomes)} != {len(b_outcomes)})."
        )
    n = len(a_outcomes)
    if n == 0:
        raise ValueError("Cannot compute paired bootstrap CI on empty outcome lists.")
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")

    a = np.asarray(a_outcomes, dtype=np.float64)
    b = np.asarray(b_outcomes, dtype=np.float64)
    diffs = b - a

    mean_a = float(np.mean(a))
    mean_b = float(np.mean(b))
    delta = float(np.mean(diffs))

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_means = diffs[idx].mean(axis=1)

    ci_low = float(np.percentile(boot_means, 2.5))
    ci_high = float(np.percentile(boot_means, 97.5))
    boot_se = float(np.std(boot_means, ddof=1)) if n_boot >= 2 else 0.0

    return {
        "n_pairs": n,
        "n_boot": int(n_boot),
        "seed": int(seed),
        "mean_a": mean_a,
        "mean_b": mean_b,
        "delta_mean": delta,
        "delta_pp": delta * 100.0,
        "ci_95_low": ci_low,
        "ci_95_high": ci_high,
        "ci_95_pp": [ci_low * 100.0, ci_high * 100.0],
        "bootstrap_se": boot_se,
        "excludes_zero": bool(ci_low > 0.0 or ci_high < 0.0),
    }


def _to_record_dict(rec: Any) -> dict[str, Any]:
    if isinstance(rec, dict):
        return rec
    if is_dataclass(rec):
        return asdict(rec)
    raise TypeError(f"Unsupported trial record type: {type(rec).__name__}")


def compare_conditions_paired(
    records_a: Sequence[Any],
    records_b: Sequence[Any],
    *,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Pair trial records by `(task_id, trial_index)` and compute exact statistical deltas.

    Computes exact pass-rate delta, Wilson 95% CIs, exact two-sided McNemar p-value,
    paired bootstrap 95% CI, and matched cost ratios (`B / A`).
    """
    map_a: dict[tuple[str, int], dict[str, Any]] = {}
    for raw in records_a:
        d = _to_record_dict(raw)
        key = (str(d["task_id"]), int(d.get("trial_index", 0)))
        map_a[key] = d

    map_b: dict[tuple[str, int], dict[str, Any]] = {}
    for raw in records_b:
        d = _to_record_dict(raw)
        key = (str(d["task_id"]), int(d.get("trial_index", 0)))
        map_b[key] = d

    common_keys = sorted(set(map_a.keys()) & set(map_b.keys()))
    n_pairs = len(common_keys)
    if n_pairs == 0:
        return {
            "n_pairs": 0,
            "a_passed": 0,
            "b_passed": 0,
            "a_pass_rate": 0.0,
            "b_pass_rate": 0.0,
            "a_wilson_ci_95": [0.0, 0.0],
            "b_wilson_ci_95": [0.0, 0.0],
            "delta_pass_rate": 0.0,
            "delta_pass_rate_pp": 0.0,
            "contingency": {
                "both_pass": 0,
                "b_a_pass_b_fail": 0,
                "c_a_fail_b_pass": 0,
                "both_fail": 0,
            },
            "mcnemar": mcnemar_exact(0, 0),
            "bootstrap": None,
            "a_total_cost_usd": 0.0,
            "b_total_cost_usd": 0.0,
            "a_mean_cost_usd": 0.0,
            "b_mean_cost_usd": 0.0,
            "a_cost_per_success_usd": None,
            "b_cost_per_success_usd": None,
            "cost_ratio_b_over_a": None,
            "cost_per_success_ratio_b_over_a": None,
        }

    a_vec: list[int] = []
    b_vec: list[int] = []
    both_pass = 0
    b_disc = 0  # A pass, B fail
    c_disc = 0  # A fail, B pass
    both_fail = 0
    a_cost = 0.0
    b_cost = 0.0

    for k in common_keys:
        ra = map_a[k]
        rb = map_b[k]
        pa = 1 if bool(ra.get("passed")) else 0
        pb = 1 if bool(rb.get("passed")) else 0
        a_vec.append(pa)
        b_vec.append(pb)
        if pa == 1 and pb == 1:
            both_pass += 1
        elif pa == 1 and pb == 0:
            b_disc += 1
        elif pa == 0 and pb == 1:
            c_disc += 1
        else:
            both_fail += 1
        a_cost += float(ra.get("spent_usd") or 0.0)
        b_cost += float(rb.get("spent_usd") or 0.0)

    a_passed = sum(a_vec)
    b_passed = sum(b_vec)
    a_rate = a_passed / n_pairs
    b_rate = b_passed / n_pairs
    delta = b_rate - a_rate

    a_ci = wilson_ci(a_passed, n_pairs)
    b_ci = wilson_ci(b_passed, n_pairs)
    mcn = mcnemar_exact(b_disc, c_disc)
    boot = paired_bootstrap_ci(a_vec, b_vec, n_boot=n_boot, seed=seed)

    a_mean_cost = a_cost / n_pairs
    b_mean_cost = b_cost / n_pairs
    a_cps = (a_cost / a_passed) if a_passed > 0 else None
    b_cps = (b_cost / b_passed) if b_passed > 0 else None
    cost_ratio = (b_cost / a_cost) if a_cost > 1e-12 else None
    cps_ratio = (b_cps / a_cps) if (a_cps is not None and b_cps is not None and a_cps > 1e-12) else None

    return {
        "n_pairs": n_pairs,
        "a_passed": a_passed,
        "b_passed": b_passed,
        "a_pass_rate": round(a_rate, 6),
        "b_pass_rate": round(b_rate, 6),
        "a_wilson_ci_95": [round(a_ci[0], 6), round(a_ci[1], 6)],
        "b_wilson_ci_95": [round(b_ci[0], 6), round(b_ci[1], 6)],
        "delta_pass_rate": round(delta, 6),
        "delta_pass_rate_pp": round(delta * 100.0, 2),
        "contingency": {
            "both_pass": both_pass,
            "b_a_pass_b_fail": b_disc,
            "c_a_fail_b_pass": c_disc,
            "both_fail": both_fail,
        },
        "mcnemar": mcn,
        "bootstrap": boot,
        "a_total_cost_usd": round(a_cost, 6),
        "b_total_cost_usd": round(b_cost, 6),
        "a_mean_cost_usd": round(a_mean_cost, 6),
        "b_mean_cost_usd": round(b_mean_cost, 6),
        "a_cost_per_success_usd": round(a_cps, 6) if a_cps is not None else None,
        "b_cost_per_success_usd": round(b_cps, 6) if b_cps is not None else None,
        "cost_ratio_b_over_a": round(cost_ratio, 4) if cost_ratio is not None else None,
        "cost_per_success_ratio_b_over_a": round(cps_ratio, 4) if cps_ratio is not None else None,
    }


def compute_pareto_frontier(
    condition_summaries: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return non-dominated `(cost_per_success_usd, pass_rate)` frontier points (lower cost, higher pass rate).

    Ignores conditions with missing or negative `cost_per_success_usd` / `pass_rate`.
    Returns frontier points sorted by ascending `cost_per_success_usd`, then descending `pass_rate`.
    """
    candidates: list[dict[str, Any]] = []
    for item in condition_summaries:
        cps = item.get("cost_per_success_usd")
        pr = item.get("pass_rate")
        if cps is None or pr is None:
            continue
        try:
            cps_f = float(cps)
            pr_f = float(pr)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(cps_f) and math.isfinite(pr_f)) or cps_f < 0.0:
            continue
        candidates.append(
            {
                "condition": item.get("condition"),
                "model": item.get("model"),
                "pass_rate": pr_f,
                "cost_per_success_usd": cps_f,
                "pass_pow_k": item.get("pass_pow_k"),
                "false_ready_rate": item.get("false_ready_rate"),
                "wilson_ci_95": item.get("wilson_ci_95"),
            }
        )

    frontier: list[dict[str, Any]] = []
    for i, pt in enumerate(candidates):
        dominated = False
        for j, other in enumerate(candidates):
            if i == j:
                continue
            if (
                other["cost_per_success_usd"] <= pt["cost_per_success_usd"]
                and other["pass_rate"] >= pt["pass_rate"]
                and (
                    other["cost_per_success_usd"] < pt["cost_per_success_usd"]
                    or other["pass_rate"] > pt["pass_rate"]
                )
            ):
                dominated = True
                break
        if not dominated:
            frontier.append(pt)

    frontier.sort(key=lambda d: (d["cost_per_success_usd"], -d["pass_rate"]))
    return frontier
