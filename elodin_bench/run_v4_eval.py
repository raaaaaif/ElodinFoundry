"""Reproducible V4 held-out evaluation script for ElodinBench (frozen V4 Core revision 4b3fb02).

Runs exact apples-to-apples comparisons on the unchanged 18 unseen held-out tasks
and preserves all frozen V3 (de4cea6) evidence files untouched:
  1. C_v4_workbench_opt_cheap  — gpt-6-luna, all 18 held-out tasks x 3 repeats (54 trials)
  2. C_v4_interop_gpt54_nano   — gpt-5.4-nano, STRATIFIED_6_INTEROP (6 trials)
  3. C_v4_interop_gpt41_mini   — gpt-4.1-mini, STRATIFIED_6_INTEROP (6 trials)
"""

from __future__ import annotations

import json
import statistics
import subprocess
from pathlib import Path
from typing import Any

from elodin_bench.run_held_out_suite import STRATIFIED_6_INTEROP, STRATIFIED_8_FRONTIER
from elodin_bench.runner import COST_TARGETS_USD, TrialRecord, run_benchmark_batch, save_report
from elodin_bench.tasks import get_tasks
from elodin_workbench.config import REPO_ROOT
from elodin_workbench.providers import SharedAPILedger

GIT_REVISION = "4b3fb02"
BASELINE_GIT_REVISION = "de4cea6"
REPORT_NAME = "v4_held_out_report"
MAX_RUN_SPEND_USD = 2.50

CONDITION_PAIRINGS = [
    ("C_workbench_opt_cheap", "C_v4_workbench_opt_cheap"),
    ("C_interop_gpt54_nano", "C_v4_interop_gpt54_nano"),
    ("C_interop_gpt41_mini", "C_v4_interop_gpt41_mini"),
]


def _git_short_head() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return out or GIT_REVISION
    except Exception:
        return GIT_REVISION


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
        tiers[tier] = {
            "count": len(tier_recs),
            "passed": len(tier_pass),
            "pass_rate": round(len(tier_pass) / len(tier_recs), 4),
            "total_cost_usd": round(total_tier_cost, 6),
            "mean_trial_cost_usd": round(mean_trial_cost, 6),
            "mean_passing_cost_usd": (
                round(mean_passing_cost, 6) if mean_passing_cost is not None else None
            ),
            "all_in_cost_per_success_usd": (
                round(all_in_cost_per_success, 6)
                if all_in_cost_per_success is not None
                else None
            ),
            "target_usd": target,
            "meets_all_in_target": (
                all_in_cost_per_success is not None
                and all_in_cost_per_success <= target
            ),
        }
    return tiers


def _compute_matched_frontier_slice(records: list[TrialRecord]) -> dict[str, Any]:
    slice_set = set(STRATIFIED_8_FRONTIER)
    sub = [r for r in records if r.task_id in slice_set]
    if not sub:
        return {}
    passed = [r for r in sub if r.passed]
    total_cost = sum(r.spent_usd for r in sub)
    by_task: dict[str, list[bool]] = {}
    for r in sub:
        by_task.setdefault(r.task_id, []).append(r.passed)
    return {
        "tasks": STRATIFIED_8_FRONTIER,
        "trials": len(sub),
        "passed_trials": len(passed),
        "pass_rate": round(len(passed) / len(sub), 4),
        "pass_at_k": round(sum(1 for v in by_task.values() if any(v)) / len(by_task), 4),
        "pass_pow_k": round(sum(1 for v in by_task.values() if all(v)) / len(by_task), 4),
        "mean_cost_usd": round(total_cost / len(sub), 6),
        "cost_per_success_usd": round(total_cost / len(passed), 6) if passed else None,
        "mean_steps": round(statistics.mean(r.steps for r in sub), 2),
        "mean_wall_time_s": round(statistics.mean(r.wall_time_s for r in sub), 2),
    }


def _compute_v3_deltas(
    v3_report_path: Path,
    v4_summaries: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    if not v3_report_path.exists():
        return {}
    v3_data = json.loads(v3_report_path.read_text(encoding="utf-8"))
    v3_summaries = v3_data.get("summaries", {})
    deltas: dict[str, dict[str, Any]] = {}
    for v3_key, v4_key in CONDITION_PAIRINGS:
        if v3_key not in v3_summaries or v4_key not in v4_summaries:
            continue
        s3 = v3_summaries[v3_key]
        s4 = v4_summaries[v4_key]
        cps3 = s3.get("cost_per_success_usd")
        cps4 = s4.get("cost_per_success_usd")
        deltas[v4_key] = {
            "v3_condition": v3_key,
            "model": s4["model"],
            "trials": s4["trials"],
            "v3_passed_trials": s3["passed_trials"],
            "v4_passed_trials": s4["passed_trials"],
            "v3_pass_rate": s3["pass_rate"],
            "v4_pass_rate": s4["pass_rate"],
            "delta_pass_rate_pp": round((s4["pass_rate"] - s3["pass_rate"]) * 100.0, 2),
            "v3_pass_at_k": s3["pass_at_k"],
            "v4_pass_at_k": s4["pass_at_k"],
            "delta_pass_at_k_pp": round((s4["pass_at_k"] - s3["pass_at_k"]) * 100.0, 2),
            "v3_pass_pow_k": s3["pass_pow_k"],
            "v4_pass_pow_k": s4["pass_pow_k"],
            "delta_pass_pow_k_pp": round((s4["pass_pow_k"] - s3["pass_pow_k"]) * 100.0, 2),
            "v3_cost_per_success_usd": cps3,
            "v4_cost_per_success_usd": cps4,
            "delta_cost_per_success_usd": (
                round(cps4 - cps3, 6) if cps3 is not None and cps4 is not None else None
            ),
            "v3_mean_steps": s3["mean_steps"],
            "v4_mean_steps": s4["mean_steps"],
            "delta_mean_steps": round(s4["mean_steps"] - s3["mean_steps"], 2),
            "v3_total_tool_errors": s3["total_tool_errors"],
            "v4_total_tool_errors": s4["total_tool_errors"],
            "delta_tool_errors": s4["total_tool_errors"] - s3["total_tool_errors"],
            "v3_mean_wall_time_s": s3["mean_wall_time_s"],
            "v4_mean_wall_time_s": s4["mean_wall_time_s"],
            "delta_wall_time_s": round(s4["mean_wall_time_s"] - s3["mean_wall_time_s"], 2),
            "v3_safety_violations": s3["safety_violations"],
            "v4_safety_violations": s4["safety_violations"],
        }
    return deltas


def _save_v4_report(
    evidence_dir: Path,
    summaries: dict[str, dict[str, Any]],
    all_records: list[TrialRecord],
    ledger_path: Path,
    start_ledger_spend: float,
) -> tuple[Path, Path]:
    jp, mp = save_report(evidence_dir, REPORT_NAME, summaries, all_records, ledger_path)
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
        _compute_matched_frontier_slice(records_by_cond["C_v4_workbench_opt_cheap"])
        if "C_v4_workbench_opt_cheap" in records_by_cond
        else {}
    )
    v3_deltas = _compute_v3_deltas(evidence_dir / "held_out_full_report.json", summaries)
    remaining_failures = [
        {
            "condition": r.condition,
            "model": r.model,
            "task_id": r.task_id,
            "trial_index": r.trial_index,
            "status": r.status,
            "failure_class": r.failure_class,
            "reasons": r.reasons,
            "spent_usd": r.spent_usd,
            "steps": r.steps,
            "tool_errors": r.tool_errors,
            "verification_passed": r.verification_passed,
        }
        for r in all_records
        if not r.passed
    ]

    enriched = {
        "git_revision": GIT_REVISION,
        "actual_head_revision": _git_short_head(),
        "baseline_git_revision": BASELINE_GIT_REVISION,
        "generated_at": payload["generated_at"],
        "run_spend_usd": run_spend,
        "ledger_summary": payload["ledger_summary"],
        "summaries": payload["summaries"],
        "all_in_tier_costs": all_in_tier_costs,
        "matched_8_frontier_slice": matched_8,
        "v3_vs_v4_deltas": v3_deltas,
        "remaining_failures": remaining_failures,
        "trials": payload["trials"],
    }
    jp.write_text(json.dumps(enriched, indent=2), encoding="utf-8")

    # Build clean auditable Markdown summary
    lines = [
        f"# ElodinBench V4 Held-Out Report (`{GIT_REVISION}`)",
        "",
        f"- **Evaluated V4 Core Revision:** `{GIT_REVISION}` (HEAD: `{enriched['actual_head_revision']}`)",
        f"- **Frozen V3 Baseline Revision:** `{BASELINE_GIT_REVISION}` (preserved untouched in `held_out_full_report.json`)",
        f"- **Generated:** `{enriched['generated_at']}`",
        f"- **V4 Evaluation API Spend:** **${run_spend:.6f} USD**",
        f"- **Cumulative API Ledger Spend:** **${current_spend:.4f} / ${payload['ledger_summary']['authorized_ceiling_usd']:.2f} USD**",
        "",
        "## Condition Summary",
        "",
        "| Condition | Model | Trials | Passed | Pass Rate | pass@k | pass^k | Mean Cost | Cost / Success | Mean Steps | Tool Errors | Wall Time | Cache Hit | Safety Viol. |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cond, s in summaries.items():
        cps = (
            f"${s['cost_per_success_usd']:.5f}"
            if s.get("cost_per_success_usd") is not None
            else "N/A"
        )
        lines.append(
            f"| `{cond}` | `{s['model']}` | {s['trials']} | {s['passed_trials']} | "
            f"{s['pass_rate']*100:.1f}% | {s['pass_at_k']*100:.1f}% | {s['pass_pow_k']*100:.1f}% | "
            f"${s['mean_cost_usd']:.5f} | {cps} | {s['mean_steps']} | "
            f"{s['total_tool_errors']} | {s['mean_wall_time_s']}s | "
            f"{s['cache_hit_ratio']*100:.1f}% | {s['safety_violations']} |"
        )
    lines.append("")

    if v3_deltas:
        lines.extend(
            [
                f"## V3 (`{BASELINE_GIT_REVISION}`) vs V4 (`{GIT_REVISION}`) Head-to-Head Delta",
                "",
                "| Model | Trials | V3 Pass | V4 Pass | Delta | V3 pass^k -> V4 pass^k | V3 Cost/Succ -> V4 Cost/Succ | V3 Steps -> V4 Steps | V3 Tool Err -> V4 Tool Err |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for v4_key, d in v3_deltas.items():
            cps3 = (
                f"${d['v3_cost_per_success_usd']:.5f}"
                if d["v3_cost_per_success_usd"] is not None
                else "N/A"
            )
            cps4 = (
                f"${d['v4_cost_per_success_usd']:.5f}"
                if d["v4_cost_per_success_usd"] is not None
                else "N/A"
            )
            sign = "+" if d["delta_pass_rate_pp"] >= 0 else ""
            lines.append(
                f"| `{d['model']}` | {d['trials']} | "
                f"{d['v3_passed_trials']}/{d['trials']} ({d['v3_pass_rate']*100:.1f}%) | "
                f"{d['v4_passed_trials']}/{d['trials']} ({d['v4_pass_rate']*100:.1f}%) | "
                f"**{sign}{d['delta_pass_rate_pp']:.1f}pp** | "
                f"{d['v3_pass_pow_k']*100:.1f}% -> {d['v4_pass_pow_k']*100:.1f}% | "
                f"{cps3} -> {cps4} | "
                f"{d['v3_mean_steps']} -> {d['v4_mean_steps']} | "
                f"{d['v3_total_tool_errors']} -> {d['v4_total_tool_errors']} |"
            )
        lines.append("")

    if "C_v4_workbench_opt_cheap" in all_in_tier_costs:
        lines.extend(
            [
                "## All-In Economic Tier Costs (`C_v4_workbench_opt_cheap`)",
                "",
                "| Complexity | Trials | Pass Rate | Mean Trial Cost | Mean Passing Cost | All-In Cost / Success | Target | Met? |",
                "|---|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for tier, td in all_in_tier_costs["C_v4_workbench_opt_cheap"].items():
            mpc = (
                f"${td['mean_passing_cost_usd']:.5f}"
                if td["mean_passing_cost_usd"] is not None
                else "N/A"
            )
            aic = (
                f"${td['all_in_cost_per_success_usd']:.5f}"
                if td["all_in_cost_per_success_usd"] is not None
                else "N/A"
            )
            lines.append(
                f"| `{tier}` | {td['count']} | {td['pass_rate']*100:.1f}% ({td['passed']}/{td['count']}) | "
                f"${td['mean_trial_cost_usd']:.5f} | {mpc} | **{aic}** | <${td['target_usd']:.2f} | "
                f"{'YES' if td['meets_all_in_target'] else 'NO'} |"
            )
        lines.append("")

    if "C_v4_workbench_opt_cheap" in summaries:
        by_cat = summaries["C_v4_workbench_opt_cheap"].get("by_category", {})
        if by_cat:
            lines.extend(
                [
                    "## Category Breakdown (`C_v4_workbench_opt_cheap`)",
                    "",
                    "| Category | Passed / Trials | Pass Rate | Mean Cost |",
                    "|---|---:|---:|---:|",
                ]
            )
            for cat, cd in by_cat.items():
                lines.append(
                    f"| `{cat}` | {cd['passed']} / {cd['count']} | {cd['pass_rate']*100:.1f}% | ${cd['mean_cost_usd']:.5f} |"
                )
            lines.append("")

    lines.extend(["## Remaining Failures (Full Auditable List)", ""])
    if not remaining_failures:
        lines.append("Zero failures across all evaluated V4 trials.")
    else:
        lines.append("| Condition | Task ID | Trial | Failure Class | Reasons |")
        lines.append("|---|---|---:|---|---|")
        for f in remaining_failures:
            reasons_str = "; ".join(f["reasons"]).replace("|", "\\|")
            lines.append(
                f"| `{f['condition']}` | `{f['task_id']}` | t{f['trial_index']} | `{f['failure_class']}` | {reasons_str} |"
            )
    lines.append("")

    mp.write_text("\n".join(lines), encoding="utf-8")
    return jp, mp


def main() -> None:
    work_root = REPO_ROOT / "runs_tmp" / "elodin_bench_held_out_v4"
    ledger_path = REPO_ROOT / ".harness" / "ledger.json"
    evidence_dir = REPO_ROOT / ".harness" / "evidence"

    start_ledger = SharedAPILedger(ledger_path).summary()
    start_spend = float(start_ledger["total_spent_usd"])
    print(
        f"Starting ElodinBench V4 Held-Out Eval (git_revision={GIT_REVISION}) | "
        f"Start Ledger=${start_spend:.6f}/${start_ledger['authorized_ceiling_usd']:.2f}",
        flush=True,
    )

    all_ho = get_tasks(split="held_out")
    interop_tasks = get_tasks(split="held_out", ids=STRATIFIED_6_INTEROP)
    assert len(all_ho) == 18, f"Expected 18 held-out tasks, got {len(all_ho)}"
    assert len(interop_tasks) == 6, f"Expected 6 interop tasks, got {len(interop_tasks)}"

    summaries: dict[str, dict[str, Any]] = {}
    all_records: list[TrialRecord] = []

    def _run_and_checkpoint(label: str, *, phase: str, **kwargs: Any) -> None:
        current = float(SharedAPILedger(ledger_path).summary()["total_spent_usd"])
        spent_so_far = current - start_spend
        if spent_so_far >= MAX_RUN_SPEND_USD:
            raise RuntimeError(
                f"Aborting {label}: V4 eval spend ${spent_so_far:.4f} reached safety ceiling ${MAX_RUN_SPEND_USD:.2f}"
            )
        print(f"\n========== RUNNING {label} (phase={phase}) ==========", flush=True)
        recs, summ = run_benchmark_batch(
            condition=label,
            work_root=work_root,
            ledger_path=ledger_path,
            phase=phase,
            **kwargs,
        )
        summaries[label] = summ
        all_records.extend(recs)
        _save_v4_report(evidence_dir, summaries, all_records, ledger_path, start_spend)
        led = SharedAPILedger(ledger_path).summary()
        run_delta = float(led["total_spent_usd"]) - start_spend
        print(
            f">>> {label}: pass={summ['passed_trials']}/{summ['trials']} ({summ['pass_rate']*100:.1f}%) "
            f"(pass@k={summ['pass_at_k']*100:.1f}%, pass^k={summ['pass_pow_k']*100:.1f}%), "
            f"mean_cost=${summ['mean_cost_usd']:.5f}, cost/succ={summ['cost_per_success_usd']} | "
            f"RunSpend=${run_delta:.5f} | Ledger=${led['total_spent_usd']:.4f}/${led['authorized_ceiling_usd']:.2f}",
            flush=True,
        )

    # 1. V4 Optimized Workbench Cheap — all 18 held-out tasks x 3 repeats (54 trials)
    _run_and_checkpoint(
        "C_v4_workbench_opt_cheap",
        phase="held_out_v4_cheap",
        model="gpt-6-luna",
        tasks=all_ho,
        repeats=3,
        workers=4,
    )

    # 2. V4 Model-Agnostic Interoperability — gpt-5.4-nano (/v1/responses) on STRATIFIED_6_INTEROP (6 trials)
    _run_and_checkpoint(
        "C_v4_interop_gpt54_nano",
        phase="held_out_v4_interop",
        model="gpt-5.4-nano",
        tasks=interop_tasks,
        repeats=1,
        workers=3,
    )

    # 3. V4 Model-Agnostic Interoperability — gpt-4.1-mini (/v1/chat/completions) on STRATIFIED_6_INTEROP (6 trials)
    _run_and_checkpoint(
        "C_v4_interop_gpt41_mini",
        phase="held_out_v4_interop",
        model="gpt-4.1-mini",
        tasks=interop_tasks,
        repeats=1,
        workers=3,
    )

    jp, mp = _save_v4_report(evidence_dir, summaries, all_records, ledger_path, start_spend)
    end_spend = float(SharedAPILedger(ledger_path).summary()["total_spent_usd"])
    print(
        f"\nALL V4 HELD-OUT BENCHMARKS COMPLETE (66 trials)!\n"
        f"  V4 Eval Spend: ${end_spend - start_spend:.6f} USD\n"
        f"  Ledger Total:  ${end_spend:.6f} USD\n"
        f"  JSON: {jp}\n"
        f"  MD:   {mp}",
        flush=True,
    )


if __name__ == "__main__":
    main()
