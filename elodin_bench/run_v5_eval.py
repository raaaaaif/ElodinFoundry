"""Reproducible V5 ElodinBench v2 evaluation runner (Frozen V5 Core revision 1bd1e46).

Evaluates Elodin Foundry V5 across:
  - `v1_longitudinal`: Unchanged 18 v1 held-out tasks (`ho_01`..`ho_18`) for strict
    apples-to-apples V3 (`de4cea6`) -> V4 (`4b3fb02`) -> V5 (`1bd1e46`) longitudinal
    comparison (54 `gpt-6-luna` trials + `gpt-5.4-nano` + `gpt-4.1-mini` interop).
  - `v2_frontier`: 12 sealed ElodinBench v2 Frontier-Hard tasks (`hf_01`..`hf_12`)
    comparing V5 Workbench (`gpt-6-luna`), Generic Coding Baseline (`B_generic`),
    Cross-Model Interop (`gpt-5.4-nano`, `gpt-4.1-mini`), and Frontier Model (`gpt-6-astra`).
  - `ablation`: Controlled V5 harness ablations (no KB/workflow, no verifier/physics).
  - `all`: Full V5 ElodinBench v2 suite (`v1_longitudinal` + `v2_frontier` + `ablation`).

Preserves frozen V3 (`held_out_full_report.*`) and V4 (`v4_held_out_report.*`) evidence
files 100% untouched, and emits `.harness/evidence/v5_elodinbench_v2_report.{json,md}`
with exact Wilson 95% CIs, paired McNemar exact p-values, paired bootstrap 95% CIs,
False-Ready Rates, Cost-Reliability Pareto frontier, and failure taxonomy.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional

from elodin_bench.run_held_out_suite import (
    STRATIFIED_6_INTEROP,
    STRATIFIED_8_ABLATION,
    STRATIFIED_8_FRONTIER,
)
from elodin_bench.runner import COST_TARGETS_USD, TrialRecord, run_benchmark_batch, save_report
from elodin_bench.stats import compare_conditions_paired, compute_pareto_frontier, wilson_ci
from elodin_bench.tasks import get_tasks
from elodin_workbench.config import REPO_ROOT
from elodin_workbench.providers import SharedAPILedger

V5_GIT_REVISION = "1bd1e46"
V4_GIT_REVISION = "4b3fb02"
V3_GIT_REVISION = "de4cea6"
DEFAULT_REPORT_NAME = "v5_elodinbench_v2_report"
DEFAULT_MAX_SPEND_USD = 8.00

STRATIFIED_6_FRONTIER_V2 = [
    "hf_01_mars_powered_descent",
    "hf_02_kalman_hover_isolation",
    "hf_03_euler_asymmetric_spin",
    "hf_05_constrained_pid_optimize",
    "hf_07_multiturn_iterative_refinement",
    "hf_08_inverse_system_id",
]

STRATIFIED_6_ABLATION_V2 = [
    "hf_01_mars_powered_descent",
    "hf_02_kalman_hover_isolation",
    "hf_04_three_body_conservation_perturbation",
    "hf_08_inverse_system_id",
    "hf_09_multifault_multifile_debug",
    "hf_11_stealth_kdl_injection_tolerance",
]

V3_TO_V5_PAIRINGS = [
    ("C_workbench_opt_cheap", "C_v5_workbench_opt_cheap"),
    ("C_interop_gpt54_nano", "C_v5_interop_gpt54_nano"),
    ("C_interop_gpt41_mini", "C_v5_interop_gpt41_mini"),
]

V4_TO_V5_PAIRINGS = [
    ("C_v4_workbench_opt_cheap", "C_v5_workbench_opt_cheap"),
    ("C_v4_interop_gpt54_nano", "C_v5_interop_gpt54_nano"),
    ("C_v4_interop_gpt41_mini", "C_v5_interop_gpt41_mini"),
]


def _git_short_head() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return out or V5_GIT_REVISION
    except Exception:
        return V5_GIT_REVISION


def _compute_all_in_tier_costs(records: list[TrialRecord]) -> dict[str, dict[str, Any]]:
    tiers: dict[str, dict[str, Any]] = {}
    for tier, target in COST_TARGETS_USD.items():
        tier_recs = [r for r in records if r.complexity == tier]
        if not tier_recs:
            continue
        tier_pass = [r for r in tier_recs if r.passed]
        total_tier_cost = sum(r.spent_usd for r in tier_recs)
        mean_trial_cost = total_tier_cost / len(tier_recs)
        mean_passing_cost = (
            statistics.mean(r.spent_usd for r in tier_pass) if tier_pass else None
        )
        all_in_cost_per_success = (
            total_tier_cost / len(tier_pass) if tier_pass else None
        )
        ci_lo, ci_hi = wilson_ci(len(tier_pass), len(tier_recs))
        tiers[tier] = {
            "count": len(tier_recs),
            "passed": len(tier_pass),
            "pass_rate": round(len(tier_pass) / len(tier_recs), 4),
            "wilson_ci_95": [round(ci_lo, 4), round(ci_hi, 4)],
            "false_ready_count": sum(1 for r in tier_recs if r.false_ready),
            "total_cost_usd": round(total_tier_cost, 6),
            "mean_trial_cost_usd": round(mean_trial_cost, 6),
            "mean_passing_cost_usd": round(mean_passing_cost, 6) if mean_passing_cost is not None else None,
            "all_in_cost_per_success_usd": (
                round(all_in_cost_per_success, 6) if all_in_cost_per_success is not None else None
            ),
            "target_usd": target,
            "meets_all_in_target": (
                all_in_cost_per_success is not None and all_in_cost_per_success <= target
            ),
        }
    return tiers


def _compute_matched_slice(records: list[TrialRecord], task_ids: list[str]) -> dict[str, Any]:
    slice_set = set(task_ids)
    sub = [r for r in records if r.task_id in slice_set]
    if not sub:
        return {}
    passed = [r for r in sub if r.passed]
    total_cost = sum(r.spent_usd for r in sub)
    ci_lo, ci_hi = wilson_ci(len(passed), len(sub))
    by_task: dict[str, list[bool]] = {}
    for r in sub:
        by_task.setdefault(r.task_id, []).append(r.passed)
    fr_count = sum(1 for r in sub if r.false_ready)
    return {
        "tasks": list(task_ids),
        "trials": len(sub),
        "passed_trials": len(passed),
        "pass_rate": round(len(passed) / len(sub), 4),
        "wilson_ci_95": [round(ci_lo, 4), round(ci_hi, 4)],
        "pass_at_k": round(sum(1 for v in by_task.values() if any(v)) / len(by_task), 4),
        "pass_pow_k": round(sum(1 for v in by_task.values() if all(v)) / len(by_task), 4),
        "false_ready_count": fr_count,
        "false_ready_rate": round(fr_count / len(sub), 4),
        "mean_cost_usd": round(total_cost / len(sub), 6),
        "cost_per_success_usd": round(total_cost / len(passed), 6) if passed else None,
        "mean_steps": round(statistics.mean(r.steps for r in sub), 2),
        "mean_wall_time_s": round(statistics.mean(r.wall_time_s for r in sub), 2),
    }


def _load_frozen_trials_by_condition(report_path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    if not report_path.exists():
        return {}, {}
    data = json.loads(report_path.read_text(encoding="utf-8"))
    summaries = data.get("summaries", {})
    by_cond: dict[str, list[dict[str, Any]]] = {}
    for tr in data.get("trials", []):
        by_cond.setdefault(str(tr.get("condition", "")), []).append(tr)
    return summaries, by_cond


def compute_paired_longitudinal_comparisons(
    evidence_dir: Path,
    v5_records_by_cond: dict[str, list[TrialRecord]],
) -> dict[str, dict[str, Any]]:
    """Compute exact paired McNemar & bootstrap comparisons against frozen V3 & V4 evidence."""
    _s3, v3_trials = _load_frozen_trials_by_condition(evidence_dir / "held_out_full_report.json")
    _s4, v4_trials = _load_frozen_trials_by_condition(evidence_dir / "v4_held_out_report.json")

    v3_vs_v5: dict[str, Any] = {}
    for v3_cond, v5_cond in V3_TO_V5_PAIRINGS:
        if v3_cond in v3_trials and v5_cond in v5_records_by_cond:
            cmp = compare_conditions_paired(v3_trials[v3_cond], v5_records_by_cond[v5_cond])
            cmp["baseline_condition"] = v3_cond
            cmp["target_condition"] = v5_cond
            v3_vs_v5[v5_cond] = cmp

    v4_vs_v5: dict[str, Any] = {}
    for v4_cond, v5_cond in V4_TO_V5_PAIRINGS:
        if v4_cond in v4_trials and v5_cond in v5_records_by_cond:
            cmp = compare_conditions_paired(v4_trials[v4_cond], v5_records_by_cond[v5_cond])
            cmp["baseline_condition"] = v4_cond
            cmp["target_condition"] = v5_cond
            v4_vs_v5[v5_cond] = cmp

    # Also compute within-V5 paired comparison on v2 Frontier: Generic B vs Workbench C
    v5_internal: dict[str, Any] = {}
    if "B_v5_generic_frontier_cheap" in v5_records_by_cond and "C_v5_frontier_cheap" in v5_records_by_cond:
        # Match trial_index 0 across the 12 v2 frontier tasks
        c_t0 = [r for r in v5_records_by_cond["C_v5_frontier_cheap"] if r.trial_index == 0]
        cmp_fb = compare_conditions_paired(v5_records_by_cond["B_v5_generic_frontier_cheap"], c_t0)
        cmp_fb["baseline_condition"] = "B_v5_generic_frontier_cheap"
        cmp_fb["target_condition"] = "C_v5_frontier_cheap (t0)"
        v5_internal["frontier_generic_vs_workbench"] = cmp_fb

    return {
        "v3_vs_v5": v3_vs_v5,
        "v4_vs_v5": v4_vs_v5,
        "v5_internal": v5_internal,
    }


def save_v5_report(
    evidence_dir: Path,
    report_name: str,
    summaries: dict[str, dict[str, Any]],
    all_records: list[TrialRecord],
    ledger_path: Path,
    start_ledger_spend: float,
    phase_set: str,
) -> tuple[Path, Path]:
    """Write enriched ElodinBench v2 JSON & Markdown reports without touching V3/V4 files."""
    if report_name in ("held_out_full_report", "v4_held_out_report"):
        raise ValueError(f"Refusing to overwrite frozen baseline report '{report_name}'.")

    jp, mp = save_report(evidence_dir, report_name, summaries, all_records, ledger_path)
    payload = json.loads(jp.read_text(encoding="utf-8"))

    current_spend = float(payload["ledger_summary"]["total_spent_usd"])
    run_spend = round(current_spend - start_ledger_spend, 6)

    records_by_cond: dict[str, list[TrialRecord]] = {}
    for rec in all_records:
        records_by_cond.setdefault(rec.condition, []).append(rec)

    all_in_tier_costs = {
        cond: _compute_all_in_tier_costs(recs)
        for cond, recs in records_by_cond.items()
    }
    matched_8 = (
        _compute_matched_slice(records_by_cond["C_v5_workbench_opt_cheap"], STRATIFIED_8_FRONTIER)
        if "C_v5_workbench_opt_cheap" in records_by_cond
        else {}
    )
    paired_stats = compute_paired_longitudinal_comparisons(evidence_dir, records_by_cond)

    # Pareto frontier across all evaluated V5 conditions (plus frozen reference anchors when present)
    v3_summ, _ = _load_frozen_trials_by_condition(evidence_dir / "held_out_full_report.json")
    v4_summ, _ = _load_frozen_trials_by_condition(evidence_dir / "v4_held_out_report.json")
    pareto_v5_only = compute_pareto_frontier(list(summaries.values()))
    pareto_pool: list[dict[str, Any]] = list(summaries.values())
    for ref_key in ("A_generic_frontier", "B_generic_cheap", "C_workbench_opt_cheap", "D_workbench_opt_frontier"):
        if ref_key in v3_summ:
            ref_copy = dict(v3_summ[ref_key])
            ref_copy["condition"] = f"V3:{ref_key}"
            pareto_pool.append(ref_copy)
    if "C_v4_workbench_opt_cheap" in v4_summ:
        ref_copy = dict(v4_summ["C_v4_workbench_opt_cheap"])
        ref_copy["condition"] = "V4:C_v4_workbench_opt_cheap"
        pareto_pool.append(ref_copy)
    pareto_longitudinal = compute_pareto_frontier(pareto_pool)

    # Combined failure taxonomy across all V5 trials
    failure_taxonomy_total: dict[str, int] = {}
    for r in all_records:
        if r.failure_class:
            failure_taxonomy_total[r.failure_class] = failure_taxonomy_total.get(r.failure_class, 0) + 1

    remaining_failures = [
        {
            "condition": r.condition,
            "model": r.model,
            "task_id": r.task_id,
            "split": r.split,
            "trial_index": r.trial_index,
            "status": r.status,
            "failure_class": r.failure_class,
            "false_ready": r.false_ready,
            "reasons": r.reasons,
            "spent_usd": r.spent_usd,
            "steps": r.steps,
            "tool_errors": r.tool_errors,
            "verification_passed": r.verification_passed,
        }
        for r in all_records
        if not r.passed
    ]

    total_fr = sum(1 for r in all_records if r.false_ready)
    overall_fr_rate = round(total_fr / max(1, len(all_records)), 4)

    enriched = {
        "benchmark_version": "ElodinBench v2",
        "phase_set": phase_set,
        "git_revision": V5_GIT_REVISION,
        "actual_head_revision": _git_short_head(),
        "v4_baseline_revision": V4_GIT_REVISION,
        "v3_baseline_revision": V3_GIT_REVISION,
        "generated_at": payload["generated_at"],
        "run_spend_usd": run_spend,
        "ledger_summary": payload["ledger_summary"],
        "overall_false_ready_count": total_fr,
        "overall_false_ready_rate": overall_fr_rate,
        "summaries": payload["summaries"],
        "all_in_tier_costs": all_in_tier_costs,
        "matched_8_frontier_slice": matched_8,
        "paired_statistics": paired_stats,
        "pareto_frontier_v5": pareto_v5_only,
        "pareto_frontier_longitudinal": pareto_longitudinal,
        "failure_taxonomy_total": failure_taxonomy_total,
        "remaining_failures": remaining_failures,
        "trials": payload["trials"],
    }
    jp.write_text(json.dumps(enriched, indent=2), encoding="utf-8")

    # Build publication-grade Markdown report
    lines = [
        f"# ElodinBench v2 — V5 Evaluation Report (`{V5_GIT_REVISION}`)",
        "",
        f"- **Evaluated V5 Core Revision:** `{V5_GIT_REVISION}` (HEAD: `{enriched['actual_head_revision']}`)",
        f"- **Phase Set:** `{phase_set}`",
        f"- **Frozen Longitudinal Baselines:** V3 `{V3_GIT_REVISION}` (`held_out_full_report.json`) & V4 `{V4_GIT_REVISION}` (`v4_held_out_report.json`) preserved untouched",
        f"- **Generated:** `{enriched['generated_at']}`",
        f"- **V5 Run API Spend:** **${run_spend:.6f} USD**",
        f"- **Cumulative API Ledger Spend:** **${current_spend:.4f} / ${payload['ledger_summary']['authorized_ceiling_usd']:.2f} USD**",
        f"- **Overall False-Ready Rate:** **{overall_fr_rate*100:.2f}%** (`{total_fr}/{len(all_records)}` trials)",
        "",
        "## Condition Summary (with Wilson 95% CIs & False-Ready Rate)",
        "",
        "| Condition | Model | Trials | Passed | Pass Rate | 95% Wilson CI | pass@k | pass^k | False-Ready | Mean Cost | Cost / Success | Mean Steps | Tool Err | Cache Hit | Safety Viol. |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cond, s in summaries.items():
        cps = f"${s['cost_per_success_usd']:.5f}" if s.get("cost_per_success_usd") is not None else "N/A"
        wci = s.get("wilson_ci_95")
        ci_str = f"[{wci[0]*100:.1f}%, {wci[1]*100:.1f}%]" if wci and len(wci) == 2 else "N/A"
        fr_r = float(s.get("false_ready_rate", 0.0))
        lines.append(
            f"| `{cond}` | `{s['model']}` | {s['trials']} | {s['passed_trials']} | "
            f"{s['pass_rate']*100:.1f}% | {ci_str} | {s['pass_at_k']*100:.1f}% | {s['pass_pow_k']*100:.1f}% | "
            f"{fr_r*100:.1f}% ({s.get('false_ready_count', 0)}) | ${s['mean_cost_usd']:.5f} | {cps} | "
            f"{s['mean_steps']} | {s['total_tool_errors']} | {s['cache_hit_ratio']*100:.1f}% | {s['safety_violations']} |"
        )
    lines.append("")

    # Paired Statistical Significance Tables (V3->V5, V4->V5, Internal)
    for label, block_key in [
        (f"Paired Statistical Comparison: V3 (`{V3_GIT_REVISION}`) -> V5 (`{V5_GIT_REVISION}`)", "v3_vs_v5"),
        (f"Paired Statistical Comparison: V4 (`{V4_GIT_REVISION}`) -> V5 (`{V5_GIT_REVISION}`)", "v4_vs_v5"),
        ("Within-V5 Paired Comparison (Frontier-Hard Split)", "v5_internal"),
    ]:
        block = paired_stats.get(block_key) or {}
        if not block:
            continue
        lines.extend(
            [
                f"## {label}",
                "",
                "| Pairing | Matched Pairs | Baseline Pass | Target Pass | Delta | Bootstrap 95% CI (pp) | Discordant (b/c) | McNemar Exact p | Cost/Succ Ratio (B/A) |",
                "|---|---:|---:|---:|---:|---|---:|---:|---:|",
            ]
        )
        for _k, cmp in block.items():
            mcn = cmp.get("mcnemar") or {}
            boot = cmp.get("bootstrap") or {}
            bci = boot.get("ci_95_pp")
            bci_str = f"[{bci[0]:+.1f}, {bci[1]:+.1f}]" if bci else "N/A"
            cpsr = cmp.get("cost_per_success_ratio_b_over_a")
            cpsr_str = f"{cpsr:.3f}x" if cpsr is not None else "N/A"
            sign = "+" if cmp["delta_pass_rate_pp"] >= 0 else ""
            lines.append(
                f"| `{cmp['baseline_condition']}` -> `{cmp['target_condition']}` | {cmp['n_pairs']} | "
                f"{cmp['a_passed']}/{cmp['n_pairs']} ({cmp['a_pass_rate']*100:.1f}%) | "
                f"{cmp['b_passed']}/{cmp['n_pairs']} ({cmp['b_pass_rate']*100:.1f}%) | "
                f"**{sign}{cmp['delta_pass_rate_pp']:.1f}pp** | {bci_str} | "
                f"{mcn.get('b_a_pass_b_fail', 0)}/{mcn.get('c_a_fail_b_pass', 0)} | "
                f"`{mcn.get('p_value', 1.0):.5f}` | {cpsr_str} |"
            )
        lines.append("")

    if pareto_longitudinal:
        lines.extend(
            [
                "## Cost-Reliability Pareto Frontier (Non-Dominated Points)",
                "",
                "| Condition | Model | Pass Rate | Cost / Success | pass^k | False-Ready |",
                "|---|---|---:|---:|---:|---:|",
            ]
        )
        for pt in pareto_longitudinal:
            pk = f"{pt['pass_pow_k']*100:.1f}%" if pt.get("pass_pow_k") is not None else "N/A"
            fr = f"{pt['false_ready_rate']*100:.1f}%" if pt.get("false_ready_rate") is not None else "N/A"
            lines.append(
                f"| `{pt['condition']}` | `{pt['model']}` | {pt['pass_rate']*100:.1f}% | "
                f"${pt['cost_per_success_usd']:.5f} | {pk} | {fr} |"
            )
        lines.append("")

    if failure_taxonomy_total:
        lines.extend(
            [
                "## Failure Taxonomy Summary",
                "",
                f"`{json.dumps(failure_taxonomy_total, indent=None)}`",
                "",
            ]
        )

    lines.extend(["## Remaining Failures (Full Auditable List)", ""])
    if not remaining_failures:
        lines.append("Zero failures across all evaluated V5 trials.")
    else:
        lines.append("| Condition | Task ID | Split | Trial | Failure Class | False-Ready | Reasons |")
        lines.append("|---|---|---|---:|---|---|---|")
        for f in remaining_failures:
            reasons_str = "; ".join(f["reasons"]).replace("|", "\\|")
            lines.append(
                f"| `{f['condition']}` | `{f['task_id']}` | `{f['split']}` | t{f['trial_index']} | "
                f"`{f['failure_class']}` | {'YES' if f['false_ready'] else 'no'} | {reasons_str} |"
            )
    lines.append("")

    mp.write_text("\n".join(lines), encoding="utf-8")
    return jp, mp


def build_eval_plan(
    phase_set: str,
    *,
    workers: int = 4,
    include_frontier_model: bool = True,
) -> list[dict[str, Any]]:
    """Construct the ordered list of benchmark batches for the selected `--phase-set`."""
    all_v1_ho = get_tasks(split="held_out")
    interop_v1 = get_tasks(split="held_out", ids=STRATIFIED_6_INTEROP)
    ablation_v1 = get_tasks(split="held_out", ids=STRATIFIED_8_ABLATION)
    all_v2_frontier = get_tasks(split="held_out_v2_frontier")
    strat_v2_frontier = get_tasks(split="held_out_v2_frontier", ids=STRATIFIED_6_FRONTIER_V2)
    ablation_v2 = get_tasks(split="held_out_v2_frontier", ids=STRATIFIED_6_ABLATION_V2)

    assert len(all_v1_ho) == 18, f"Expected 18 v1 held-out tasks, got {len(all_v1_ho)}"
    assert len(all_v2_frontier) == 12, f"Expected 12 v2 frontier tasks, got {len(all_v2_frontier)}"

    plan: list[dict[str, Any]] = []

    if phase_set in ("v1_longitudinal", "all"):
        plan.extend(
            [
                {
                    "label": "C_v5_workbench_opt_cheap",
                    "phase": "held_out_v5_v1_longitudinal",
                    "model": "gpt-6-luna",
                    "tasks": all_v1_ho,
                    "repeats": 3,
                    "workers": workers,
                },
                {
                    "label": "C_v5_interop_gpt54_nano",
                    "phase": "held_out_v5_v1_interop",
                    "model": "gpt-5.4-nano",
                    "tasks": interop_v1,
                    "repeats": 1,
                    "workers": min(3, workers),
                },
                {
                    "label": "C_v5_interop_gpt41_mini",
                    "phase": "held_out_v5_v1_interop",
                    "model": "gpt-4.1-mini",
                    "tasks": interop_v1,
                    "repeats": 1,
                    "workers": min(3, workers),
                },
            ]
        )

    if phase_set in ("v2_frontier", "all"):
        plan.extend(
            [
                {
                    "label": "C_v5_frontier_cheap",
                    "phase": "held_out_v5_v2_frontier",
                    "model": "gpt-6-luna",
                    "tasks": all_v2_frontier,
                    "repeats": 2,
                    "workers": workers,
                },
                {
                    "label": "B_v5_generic_frontier_cheap",
                    "phase": "held_out_v5_v2_generic",
                    "model": "gpt-6-luna",
                    "tasks": all_v2_frontier,
                    "repeats": 1,
                    "workers": min(3, workers),
                },
                {
                    "label": "C_v5_frontier_interop_gpt54_nano",
                    "phase": "held_out_v5_v2_interop",
                    "model": "gpt-5.4-nano",
                    "tasks": strat_v2_frontier,
                    "repeats": 1,
                    "workers": min(3, workers),
                },
            ]
        )
        if include_frontier_model:
            plan.append(
                {
                    "label": "D_v5_frontier_astra",
                    "phase": "held_out_v5_v2_frontier_astra",
                    "model": "gpt-6-astra",
                    "tasks": strat_v2_frontier,
                    "repeats": 1,
                    "workers": min(2, workers),
                    "allow_frontier": True,
                }
            )

    if phase_set in ("ablation", "all"):
        no_kb_tools = [
            "workspace_inspect",
            "sim_create_or_edit",
            "sim_validate",
            "sim_run",
            "sim_sweep",
            "db_inspect",
            "db_query",
            "physics_analyze",
            "verify_contract",
            "schematic_generate",
            "render_visual",
            "checkpoint_manage",
            "sandbox_python",
            "ask_clarification",
        ]
        no_ver_tools = [
            "workspace_inspect",
            "skill_retrieve",
            "sim_create_or_edit",
            "sim_validate",
            "sim_run",
            "sim_sweep",
            "db_inspect",
            "db_query",
            "schematic_generate",
            "render_visual",
            "checkpoint_manage",
            "workflow_run",
            "sandbox_python",
            "ask_clarification",
        ]
        ablation_tasks = ablation_v2 if phase_set == "ablation" else (ablation_v1 + ablation_v2)
        plan.extend(
            [
                {
                    "label": "ablation_v5_no_kb_workflow",
                    "phase": "held_out_v5_ablation",
                    "model": "gpt-6-luna",
                    "tasks": ablation_tasks,
                    "repeats": 1,
                    "workers": min(3, workers),
                    "disable_knowledge_hint": True,
                    "tool_allowlist": no_kb_tools,
                },
                {
                    "label": "ablation_v5_no_verifier_physics",
                    "phase": "held_out_v5_ablation",
                    "model": "gpt-6-luna",
                    "tasks": ablation_tasks,
                    "repeats": 1,
                    "workers": min(3, workers),
                    "tool_allowlist": no_ver_tools,
                },
            ]
        )

    return plan


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Run reproducible ElodinBench v2 V5 evaluation.")
    parser.add_argument(
        "--phase-set",
        choices=["v1_longitudinal", "v2_frontier", "all", "ablation"],
        default="all",
    )
    parser.add_argument("--max-spend-usd", type=float, default=DEFAULT_MAX_SPEND_USD)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--report-name", default=DEFAULT_REPORT_NAME)
    parser.add_argument("--skip-frontier-model", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print planned batches without calling any LLM API.")
    args = parser.parse_args(argv)

    plan = build_eval_plan(
        args.phase_set,
        workers=args.workers,
        include_frontier_model=not args.skip_frontier_model,
    )

    if args.dry_run:
        total_trials = sum(len(b["tasks"]) * int(b["repeats"]) for b in plan)
        print(
            f"[DRY RUN] ElodinBench v2 V5 plan (phase_set={args.phase_set}, "
            f"max_spend_usd=${args.max_spend_usd:.2f}, batches={len(plan)}, total_trials={total_trials})"
        )
        for b in plan:
            print(
                f"  - {b['label']}: model={b['model']}, tasks={len(b['tasks'])}, "
                f"repeats={b['repeats']} ({len(b['tasks']) * b['repeats']} trials)"
            )
        return

    work_root = REPO_ROOT / "runs_tmp" / "elodin_bench_v5_v2"
    ledger_path = REPO_ROOT / ".harness" / "ledger.json"
    evidence_dir = REPO_ROOT / ".harness" / "evidence"

    start_ledger = SharedAPILedger(ledger_path).summary()
    start_spend = float(start_ledger["total_spent_usd"])
    print(
        f"Starting ElodinBench v2 V5 Eval (git_revision={V5_GIT_REVISION}, phase_set={args.phase_set}) | "
        f"Start Ledger=${start_spend:.6f}/${start_ledger['authorized_ceiling_usd']:.2f} | "
        f"Run Max Spend=${args.max_spend_usd:.2f}",
        flush=True,
    )

    summaries: dict[str, dict[str, Any]] = {}
    all_records: list[TrialRecord] = []

    for batch in plan:
        label = batch["label"]
        current = float(SharedAPILedger(ledger_path).summary()["total_spent_usd"])
        spent_so_far = current - start_spend
        if spent_so_far >= float(args.max_spend_usd):
            raise RuntimeError(
                f"Aborting {label}: V5 eval spend ${spent_so_far:.4f} reached ceiling ${args.max_spend_usd:.2f}"
            )
        kwargs = {k: v for k, v in batch.items() if k != "label"}
        print(f"\n========== RUNNING {label} (phase={kwargs['phase']}) ==========", flush=True)
        recs, summ = run_benchmark_batch(
            condition=label,
            work_root=work_root,
            ledger_path=ledger_path,
            **kwargs,
        )
        summaries[label] = summ
        all_records.extend(recs)
        save_v5_report(
            evidence_dir,
            args.report_name,
            summaries,
            all_records,
            ledger_path,
            start_spend,
            args.phase_set,
        )
        led = SharedAPILedger(ledger_path).summary()
        run_delta = float(led["total_spent_usd"]) - start_spend
        wci = summ.get("wilson_ci_95") or [0.0, 0.0]
        print(
            f">>> {label}: pass={summ['passed_trials']}/{summ['trials']} ({summ['pass_rate']*100:.1f}%, "
            f"95% CI [{wci[0]*100:.1f}%, {wci[1]*100:.1f}%]), pass@k={summ['pass_at_k']*100:.1f}%, "
            f"pass^k={summ['pass_pow_k']*100:.1f}%, false_ready={summ['false_ready_rate']*100:.1f}%, "
            f"cost/succ={summ['cost_per_success_usd']} | RunSpend=${run_delta:.5f} | "
            f"Ledger=${led['total_spent_usd']:.4f}/${led['authorized_ceiling_usd']:.2f}",
            flush=True,
        )

    jp, mp = save_v5_report(
        evidence_dir,
        args.report_name,
        summaries,
        all_records,
        ledger_path,
        start_spend,
        args.phase_set,
    )
    end_spend = float(SharedAPILedger(ledger_path).summary()["total_spent_usd"])
    print(
        f"\nALL ELODINBENCH V2 V5 BENCHMARKS COMPLETE ({len(all_records)} trials)!\n"
        f"  V5 Eval Spend: ${end_spend - start_spend:.6f} USD\n"
        f"  Ledger Total:  ${end_spend:.6f} USD\n"
        f"  JSON: {jp}\n"
        f"  MD:   {mp}",
        flush=True,
    )


if __name__ == "__main__":
    main()
