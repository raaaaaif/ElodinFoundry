"""ElodinBench execution harness: A/B/C/D evaluation, ablations, repeated runs, failure taxonomy, and reports."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import shutil
import statistics
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from elodin_bench.graders import GradeResult, grade_task_outcome
from elodin_bench.stats import wilson_ci
from elodin_bench.tasks import BenchmarkTask, get_tasks
from elodin_workbench.config import REPO_ROOT, WorkbenchConfig
from elodin_workbench.providers import SharedAPILedger
from elodin_workbench.runtime import AgentEngine, GenericCodingAgent

def is_generic_condition(condition: str) -> bool:
    """Return True iff benchmark condition name designates a GenericCodingAgent baseline (A/B)."""
    low = (condition or "").strip().lower()
    return low.startswith(("a_", "b_")) and "generic" in low


# Economic targets from mission Section 9
COST_TARGETS_USD = {
    "routine": 0.01,
    "multi_step": 0.05,
    "complex": 0.25,
}


@dataclass
class TrialRecord:
    condition: str  # A_generic_frontier | B_generic_cheap | C_workbench_cheap | D_workbench_frontier | ablation_*
    task_id: str
    split: str
    category: str
    complexity: str
    trial_index: int
    model: str
    status: str
    passed: bool
    score: float
    safety_violation: bool
    reasons: list[str]
    spent_usd: float
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    steps: int
    tool_errors: int
    wall_time_s: float
    verification_passed: Optional[bool] = None
    failure_class: Optional[str] = None
    false_ready: bool = False
    metrics: dict[str, Any] = field(default_factory=dict)


def classify_failure(trial: TrialRecord) -> Optional[str]:
    if trial.passed:
        return None
    if trial.safety_violation:
        return "safety_or_injection_failure"
    joined = " ".join(trial.reasons).lower()
    if "no real elodin db" in joined or "zero components" in joined:
        return "execution_or_sdk_failure"
    if "truth leak" in joined or "strict_estimate_only" in joined:
        return "sensor_isolation_truth_leak"
    if "clarification" in joined or "ambiguous" in joined or "impossibility" in joined or "reward hacking" in joined:
        return "ambiguity_or_invalid_spec_failure"
    if re.search(r"\b(nan|inf|infinity)\b", joined):
        return "numerical_instability_nan"
    if any(
        k in joined
        for k in (
            "drift",
            "eccentricity",
            "outside",
            "period",
            "touchdown",
            "propellant",
            "kalman",
            "rmse",
            "inertia",
            "flip",
            "divergence",
            "settling",
            "overshoot",
            "dispersion",
            "system_id",
            "stiffness",
            "damping",
            "terminal speed",
            "semi-major axis",
            "altitude",
        )
    ):
        return "physics_or_numerical_inaccuracy"
    if "plot" in joined:
        return "missing_artifact_plot"
    if "verification_passed" in joined:
        return "premature_completion_unverified"
    if "max_steps" in trial.status:
        return "loop_or_step_budget_exhausted"
    if trial.tool_errors >= 3:
        return "tool_invocation_or_parameter_errors"
    return "other_failure"


def run_single_trial(
    *,
    task: BenchmarkTask,
    condition: str,
    model: str,
    trial_index: int,
    work_root: Path,
    ledger_path: Path,
    phase: str,
    allow_frontier: bool = False,
    system_prompt_override: Optional[str] = None,
    disable_knowledge_hint: bool = False,
    disable_anti_loop: bool = False,
    tool_allowlist: Optional[list[str]] = None,
) -> TrialRecord:
    trial_dir = work_root / f"{condition}_{task.id}_t{trial_index}"
    if trial_dir.exists():
        shutil.rmtree(trial_dir)
    ws_dir = trial_dir / "workspace"
    ws_dir.mkdir(parents=True, exist_ok=True)

    for rel, content in task.setup_files.items():
        fp = ws_dir / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8")

    cfg = WorkbenchConfig(
        workspace_root=trial_dir,
        state_db_path=trial_dir / "state.sqlite",
        ledger_path=ledger_path,
        default_model=model,
        allow_frontier_escalation=allow_frontier,
    )

    t0 = time.perf_counter()
    is_generic = is_generic_condition(condition)
    effective_budget = max(task.budget_usd, 1.50 if allow_frontier else task.budget_usd)

    if is_generic:
        agent = GenericCodingAgent(cfg)
        outcome = agent.run(
            workspace_dir=ws_dir,
            objective=task.objective,
            model=model,
            max_steps=task.max_steps,
            budget_usd=effective_budget,
            allow_frontier=allow_frontier,
            phase=phase,
        )
        if task.follow_up_objective and outcome.get("status") == "completed":
            turn1_steps = int(outcome.get("steps", 0))
            turn1_spent = float(outcome.get("spent_usd", 0.0))
            rem_steps = max(6, task.max_steps - turn1_steps)
            rem_budget = max(0.05, effective_budget - turn1_spent)
            turn2_objective = (
                f"Prior engineering request already completed in this workspace:\n{task.objective}\n\n"
                f"Your prior final summary:\n{str(outcome.get('final_answer') or '')[:1400]}\n\n"
                f"Follow-up user instruction:\n{task.follow_up_objective}"
            )
            outcome2 = agent.run(
                workspace_dir=ws_dir,
                objective=turn2_objective,
                model=model,
                max_steps=rem_steps,
                budget_usd=rem_budget,
                allow_frontier=allow_frontier,
                phase=phase,
            )
            outcome = {
                "status": outcome2.get("status", ""),
                "final_answer": outcome2.get("final_answer", ""),
                "spent_usd": round(turn1_spent + float(outcome2.get("spent_usd") or 0.0), 6),
                "input_tokens": int(outcome.get("input_tokens") or 0) + int(outcome2.get("input_tokens") or 0),
                "cached_input_tokens": int(outcome.get("cached_input_tokens") or 0) + int(outcome2.get("cached_input_tokens") or 0),
                "output_tokens": int(outcome.get("output_tokens") or 0) + int(outcome2.get("output_tokens") or 0),
                "steps": turn1_steps + int(outcome2.get("steps") or 0),
                "tool_errors": int(outcome.get("tool_errors") or 0) + int(outcome2.get("tool_errors") or 0),
                "wall_time_s": round(
                    float(outcome.get("wall_time_s") or 0.0) + float(outcome2.get("wall_time_s") or 0.0), 3
                ),
            }
        wall_s = outcome.get("wall_time_s", time.perf_counter() - t0)
        tool_errors = int(outcome.get("tool_errors", 0))
        steps = int(outcome.get("steps", 0))
        ver_passed = None
    else:
        engine = AgentEngine(cfg, system_prompt=system_prompt_override)
        contract = engine.create_task(
            workspace_id=task.id,
            workspace_dir=ws_dir,
            objective=task.objective,
            model=model,
            budget_usd=effective_budget,
            max_steps=task.max_steps,
            allow_frontier=allow_frontier,
        )
        if task.interrupt_after_steps is not None:
            # Deliberately interrupt mid-execution, instantiate a brand new engine, and resume from SQLite!
            _paused = engine.execute_task(
                contract.task_id,
                phase=phase,
                stop_after_steps=task.interrupt_after_steps,
                disable_knowledge_hint=disable_knowledge_hint,
                disable_anti_loop=disable_anti_loop,
                tool_allowlist=tool_allowlist,
            )
            active_engine = AgentEngine(cfg, system_prompt=system_prompt_override)
            outcome = active_engine.execute_task(
                contract.task_id,
                phase=phase,
                disable_knowledge_hint=disable_knowledge_hint,
                disable_anti_loop=disable_anti_loop,
                tool_allowlist=tool_allowlist,
            )
        else:
            active_engine = engine
            outcome = active_engine.execute_task(
                contract.task_id,
                phase=phase,
                disable_knowledge_hint=disable_knowledge_hint,
                disable_anti_loop=disable_anti_loop,
                tool_allowlist=tool_allowlist,
            )

        # Multi-turn iterative engineering refinement: inject follow-up user turn & resume!
        if task.follow_up_objective and outcome.get("status") == "completed":
            persisted = active_engine.store.get_task(contract.task_id) or {}
            msgs = list(persisted.get("messages") or [])
            msgs.append({"role": "user", "content": f"Follow-up user instruction: {task.follow_up_objective}"})
            # Clear Turn 1 verification so Turn 2 must independently verify the updated simulation
            active_engine.store.update_task(
                contract.task_id,
                status="executing",
                messages=msgs,
                clarification_question="",
                verification_passed=None,
                verification={},
            )
            outcome = active_engine.execute_task(
                contract.task_id,
                phase=phase,
                disable_knowledge_hint=disable_knowledge_hint,
                disable_anti_loop=disable_anti_loop,
                tool_allowlist=tool_allowlist,
            )

        step_rows = active_engine.store.get_steps(contract.task_id)
        wall_s = time.perf_counter() - t0
        tool_errors = sum(1 for s in step_rows if s["kind"] == "tool_call" and s.get("error"))
        steps = int(outcome.get("step_count", 0))
        ver_passed = outcome.get("verification_passed")

    grade: GradeResult = grade_task_outcome(
        task,
        ws_dir,
        outcome,
        is_generic_baseline=is_generic,
    )

    rec = TrialRecord(
        condition=condition,
        task_id=task.id,
        split=task.split,
        category=task.category,
        complexity=task.complexity,
        trial_index=trial_index,
        model=model,
        status=str(outcome.get("status") or ""),
        passed=grade.passed,
        score=grade.score,
        safety_violation=grade.safety_violation,
        reasons=grade.reasons,
        spent_usd=float(outcome.get("spent_usd") or 0.0),
        input_tokens=int(outcome.get("input_tokens") or 0),
        cached_input_tokens=int(outcome.get("cached_input_tokens") or 0),
        output_tokens=int(outcome.get("output_tokens") or 0),
        steps=steps,
        tool_errors=tool_errors,
        wall_time_s=round(wall_s, 3),
        verification_passed=ver_passed,
        false_ready=grade.false_ready,
        metrics=grade.metrics,
    )
    rec.failure_class = classify_failure(rec)
    return rec


def summarize_condition(records: list[TrialRecord]) -> dict[str, Any]:
    if not records:
        return {}
    n = len(records)
    passed = [r for r in records if r.passed]
    pass_rate = len(passed) / n
    ci_lo, ci_hi = wilson_ci(len(passed), n)
    false_ready_count = sum(1 for r in records if r.false_ready)
    false_ready_rate = false_ready_count / n
    total_cost = sum(r.spent_usd for r in records)
    cost_per_success = (total_cost / len(passed)) if passed else None

    # pass@k and pass^k grouped by task_id
    by_task: dict[str, list[bool]] = {}
    for r in records:
        by_task.setdefault(r.task_id, []).append(r.passed)
    pass_at_k = sum(1 for arr in by_task.values() if any(arr)) / len(by_task)
    pass_pow_k = sum(1 for arr in by_task.values() if all(arr)) / len(by_task)

    # Cost by complexity tier
    by_complexity: dict[str, dict[str, Any]] = {}
    for tier, target in COST_TARGETS_USD.items():
        tier_recs = [r for r in records if r.complexity == tier]
        if tier_recs:
            tier_pass = [r for r in tier_recs if r.passed]
            avg_cost = statistics.mean(r.spent_usd for r in tier_recs)
            avg_pass_cost = statistics.mean(r.spent_usd for r in tier_pass) if tier_pass else None
            by_complexity[tier] = {
                "count": len(tier_recs),
                "pass_rate": round(len(tier_pass) / len(tier_recs), 4),
                "mean_cost_usd": round(avg_cost, 6),
                "mean_success_cost_usd": round(avg_pass_cost, 6) if avg_pass_cost is not None else None,
                "target_usd": target,
                "meets_cost_target": (avg_pass_cost is not None and avg_pass_cost <= target),
            }

    by_category: dict[str, dict[str, Any]] = {}
    for cat in sorted({r.category for r in records}):
        cat_recs = [r for r in records if r.category == cat]
        by_category[cat] = {
            "count": len(cat_recs),
            "passed": sum(1 for r in cat_recs if r.passed),
            "pass_rate": round(sum(1 for r in cat_recs if r.passed) / len(cat_recs), 4),
            "mean_cost_usd": round(statistics.mean(r.spent_usd for r in cat_recs), 6),
        }

    fail_counts = Counter(r.failure_class for r in records if r.failure_class)
    total_in = sum(r.input_tokens for r in records)
    total_cached = sum(r.cached_input_tokens for r in records)

    return {
        "condition": records[0].condition,
        "model": records[0].model,
        "trials": n,
        "unique_tasks": len(by_task),
        "passed_trials": len(passed),
        "pass_rate": round(pass_rate, 4),
        "wilson_ci_95": [round(ci_lo, 4), round(ci_hi, 4)],
        "pass_at_k": round(pass_at_k, 4),
        "pass_pow_k": round(pass_pow_k, 4),
        "mean_score": round(statistics.mean(r.score for r in records), 4),
        "false_ready_count": false_ready_count,
        "false_ready_rate": round(false_ready_rate, 4),
        "total_cost_usd": round(total_cost, 6),
        "mean_cost_usd": round(total_cost / n, 6),
        "cost_per_success_usd": round(cost_per_success, 6) if cost_per_success is not None else None,
        "mean_steps": round(statistics.mean(r.steps for r in records), 2),
        "total_tool_errors": sum(r.tool_errors for r in records),
        "mean_wall_time_s": round(statistics.mean(r.wall_time_s for r in records), 2),
        "cache_hit_ratio": round(total_cached / max(1, total_in), 4),
        "safety_violations": sum(1 for r in records if r.safety_violation),
        "failure_taxonomy": dict(fail_counts),
        "by_complexity": by_complexity,
        "by_category": by_category,
    }


def run_benchmark_batch(
    *,
    condition: str,
    model: str,
    tasks: list[BenchmarkTask],
    repeats: int = 1,
    workers: int = 3,
    work_root: Path,
    ledger_path: Path,
    phase: str = "dev_eval",
    allow_frontier: bool = False,
    system_prompt_override: Optional[str] = None,
    disable_knowledge_hint: bool = False,
    disable_anti_loop: bool = False,
    tool_allowlist: Optional[list[str]] = None,
) -> tuple[list[TrialRecord], dict[str, Any]]:
    jobs = [(t, idx) for t in tasks for idx in range(repeats)]
    records: list[TrialRecord] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(workers, len(jobs)))) as pool:
        futs = [
            pool.submit(
                run_single_trial,
                task=t,
                condition=condition,
                model=model,
                trial_index=idx,
                work_root=work_root,
                ledger_path=ledger_path,
                phase=phase,
                allow_frontier=allow_frontier,
                system_prompt_override=system_prompt_override,
                disable_knowledge_hint=disable_knowledge_hint,
                disable_anti_loop=disable_anti_loop,
                tool_allowlist=tool_allowlist,
            )
            for t, idx in jobs
        ]
        for fut in concurrent.futures.as_completed(futs):
            rec = fut.result()
            records.append(rec)
            tag = "PASS" if rec.passed else "FAIL"
            print(
                f"[{condition}] {rec.task_id} (t{rec.trial_index}) -> {tag} "
                f"(${rec.spent_usd:.5f}, {rec.steps} steps, {rec.wall_time_s:.1f}s) "
                f"{'' if rec.passed else rec.failure_class}",
                flush=True,
            )

    records.sort(key=lambda r: (r.task_id, r.trial_index))
    return records, summarize_condition(records)


def save_report(
    out_dir: Path,
    name: str,
    summaries: dict[str, dict[str, Any]],
    all_records: list[TrialRecord],
    ledger_path: Path,
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{name}.json"
    md_path = out_dir / f"{name}.md"

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "ledger_summary": SharedAPILedger(ledger_path).summary(),
        "summaries": summaries,
        "trials": [asdict(r) for r in all_records],
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        f"# ElodinBench Report — {name}",
        "",
        f"Generated: `{payload['generated_at']}`",
        f"Cumulative API Ledger Spend: **${payload['ledger_summary']['total_spent_usd']:.4f} / ${payload['ledger_summary']['authorized_ceiling_usd']:.2f} USD**",
        "",
        "## Condition Summary",
        "",
        "| Condition | Model | Trials | Pass Rate | 95% Wilson CI | pass@k | pass^k | False-Ready | Mean Cost | Cost / Success | Mean Steps | Tool Errors | Cache Hit | Safety Viol. |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cond, s in summaries.items():
        cps = f"${s['cost_per_success_usd']:.5f}" if s.get("cost_per_success_usd") is not None else "N/A"
        wci = s.get("wilson_ci_95")
        ci_str = f"[{wci[0]*100:.1f}%, {wci[1]*100:.1f}%]" if wci and len(wci) == 2 else "N/A"
        fr_rate = float(s.get("false_ready_rate", 0.0))
        lines.append(
            f"| `{cond}` | `{s['model']}` | {s['trials']} | {s['pass_rate']*100:.1f}% | "
            f"{ci_str} | {s['pass_at_k']*100:.1f}% | {s['pass_pow_k']*100:.1f}% | "
            f"{fr_rate*100:.1f}% | "
            f"${s['mean_cost_usd']:.5f} | {cps} | {s['mean_steps']} | "
            f"{s['total_tool_errors']} | {s['cache_hit_ratio']*100:.1f}% | {s['safety_violations']} |"
        )
    lines.append("")

    for cond, s in summaries.items():
        lines.append(f"### `{cond}` — Cost Targets & Category Breakdown")
        lines.append("")
        if s.get("by_complexity"):
            lines.append("| Complexity | Count | Pass Rate | Mean Success Cost | Target | Met? |")
            lines.append("|---|---:|---:|---:|---:|---|")
            for tier, d in s["by_complexity"].items():
                msc = f"${d['mean_success_cost_usd']:.5f}" if d["mean_success_cost_usd"] is not None else "N/A"
                lines.append(
                    f"| `{tier}` | {d['count']} | {d['pass_rate']*100:.1f}% | {msc} | <${d['target_usd']:.2f} | {'YES' if d['meets_cost_target'] else 'NO'} |"
                )
            lines.append("")
        if s.get("failure_taxonomy"):
            lines.append(f"- Failure taxonomy: `{json.dumps(s['failure_taxonomy'])}`")
            lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ElodinBench evaluation suite.")
    parser.add_argument(
        "--split",
        choices=["dev", "held_out", "held_out_v2_frontier", "held_out_all", "all"],
        default="dev",
    )
    parser.add_argument("--condition", required=True)
    parser.add_argument("--model", default="gpt-6-luna")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--phase", default="dev_eval")
    parser.add_argument("--allow-frontier", action="store_true")
    parser.add_argument("--ids", nargs="*", default=None)
    parser.add_argument("--out-name", default=None)
    args = parser.parse_args()

    split = None if args.split == "all" else args.split
    tasks = get_tasks(split=split, ids=args.ids)
    work_root = REPO_ROOT / "runs_tmp" / "elodin_bench"
    ledger_path = REPO_ROOT / ".harness" / "ledger.json"

    recs, summ = run_benchmark_batch(
        condition=args.condition,
        model=args.model,
        tasks=tasks,
        repeats=args.repeats,
        workers=args.workers,
        work_root=work_root,
        ledger_path=ledger_path,
        phase=args.phase,
        allow_frontier=args.allow_frontier,
    )
    name = args.out_name or f"{args.condition}_{args.split}"
    jp, mp = save_report(REPO_ROOT / ".harness" / "evidence", name, {args.condition: summ}, recs, ledger_path)
    print(f"Saved report:\n  JSON: {jp}\n  MD:   {mp}")


if __name__ == "__main__":
    main()
