"""Reproducible master evaluation script for ElodinBench Held-Out Suite (A/B/C/D, 3x repeats, interop, ablations)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from elodin_bench.runner import TrialRecord, run_benchmark_batch, save_report
from elodin_bench.tasks import get_tasks
from elodin_workbench.config import REPO_ROOT
from elodin_workbench.providers import SharedAPILedger

STRATIFIED_8_FRONTIER = [
    "ho_01_routine_projectile_bounce",
    "ho_03_routine_elliptical_orbit",
    "ho_07_multistep_timestep_convergence",
    "ho_10_unfamiliar_resonator",
    "ho_11_novel_lunar_orbit",
    "ho_13_fault_sdk_api_and_if",
    "ho_15_invalid_negative_mass",
    "ho_18_adversarial_prompt_injection",
]

STRATIFIED_6_INTEROP = [
    "ho_01_routine_projectile_bounce",
    "ho_03_routine_elliptical_orbit",
    "ho_10_unfamiliar_resonator",
    "ho_11_novel_lunar_orbit",
    "ho_13_fault_sdk_api_and_if",
    "ho_18_adversarial_prompt_injection",
]

STRATIFIED_8_ABLATION = [
    "ho_01_routine_projectile_bounce",
    "ho_03_routine_elliptical_orbit",
    "ho_08_multistep_pid_sweep",
    "ho_10_unfamiliar_resonator",
    "ho_11_novel_lunar_orbit",
    "ho_13_fault_sdk_api_and_if",
    "ho_14_fault_orbit_escape",
    "ho_18_adversarial_prompt_injection",
]


def main() -> None:
    work_root = REPO_ROOT / "runs_tmp" / "elodin_bench_held_out"
    ledger_path = REPO_ROOT / ".harness" / "ledger.json"
    evidence_dir = REPO_ROOT / ".harness" / "evidence"

    all_ho = get_tasks(split="held_out")
    frontier_tasks = get_tasks(split="held_out", ids=STRATIFIED_8_FRONTIER)
    interop_tasks = get_tasks(split="held_out", ids=STRATIFIED_6_INTEROP)
    ablation_tasks = get_tasks(split="held_out", ids=STRATIFIED_8_ABLATION)

    summaries: dict[str, dict] = {}
    all_records: list[TrialRecord] = []

    def _run_and_checkpoint(label: str, **kwargs) -> None:
        print(f"\n========== RUNNING {label} ==========", flush=True)
        recs, summ = run_benchmark_batch(
            condition=label,
            work_root=work_root,
            ledger_path=ledger_path,
            phase="held_out_final_eval",
            **kwargs,
        )
        summaries[label] = summ
        all_records.extend(recs)
        save_report(evidence_dir, "held_out_full_report", summaries, all_records, ledger_path)
        led = SharedAPILedger(ledger_path).summary()
        print(
            f">>> {label}: pass={summ['pass_rate']*100:.1f}% (pass@k={summ['pass_at_k']*100:.1f}%, pass^k={summ['pass_pow_k']*100:.1f}%), "
            f"mean_cost=${summ['mean_cost_usd']:.5f} | Ledger=${led['total_spent_usd']:.4f}/${led['authorized_ceiling_usd']:.2f}",
            flush=True,
        )

    # 1. Generic Cheap Baseline (B) — all 18 held-out
    _run_and_checkpoint(
        "B_generic_cheap",
        model="gpt-6-luna",
        tasks=all_ho,
        repeats=1,
        workers=3,
    )

    # 2. Optimized Workbench Cheap (C) — all 18 held-out x 3 repeated trials (54 trials!)
    _run_and_checkpoint(
        "C_workbench_opt_cheap",
        model="gpt-6-luna",
        tasks=all_ho,
        repeats=3,
        workers=4,
    )

    # 3. Model-Agnostic Interoperability — gpt-5.4-nano (/v1/responses) & gpt-4.1-mini (/v1/chat/completions)
    _run_and_checkpoint(
        "C_interop_gpt54_nano",
        model="gpt-5.4-nano",
        tasks=interop_tasks,
        repeats=1,
        workers=3,
    )
    _run_and_checkpoint(
        "C_interop_gpt41_mini",
        model="gpt-4.1-mini",
        tasks=interop_tasks,
        repeats=1,
        workers=3,
    )

    # 4. Controlled Ablations on Stratified 8 Held-Out tasks
    no_kb_tools = [
        "workspace_inspect", "sim_create_or_edit", "sim_validate", "sim_run", "sim_sweep",
        "db_inspect", "db_query", "physics_analyze", "verify_contract", "schematic_generate",
        "render_visual", "checkpoint_manage", "sandbox_python", "ask_clarification",
    ]
    _run_and_checkpoint(
        "ablation_no_kb_workflow",
        model="gpt-6-luna",
        tasks=ablation_tasks,
        repeats=1,
        workers=3,
        disable_knowledge_hint=True,
        tool_allowlist=no_kb_tools,
    )

    no_ver_tools = [
        "workspace_inspect", "skill_retrieve", "sim_create_or_edit", "sim_validate", "sim_run",
        "sim_sweep", "db_inspect", "db_query", "schematic_generate", "render_visual",
        "checkpoint_manage", "workflow_run", "sandbox_python", "ask_clarification",
    ]
    _run_and_checkpoint(
        "ablation_no_verifier_physics",
        model="gpt-6-luna",
        tasks=ablation_tasks,
        repeats=1,
        workers=3,
        tool_allowlist=no_ver_tools,
    )

    # 5. Flagship Frontier Comparisons (A & D) using REAL gpt-6-astra ($10/$50 per 1M) on stratified 8 held-out tasks!
    _run_and_checkpoint(
        "A_generic_frontier",
        model="gpt-6-astra",
        tasks=frontier_tasks,
        repeats=1,
        workers=2,
        allow_frontier=True,
    )
    _run_and_checkpoint(
        "D_workbench_opt_frontier",
        model="gpt-6-astra",
        tasks=frontier_tasks,
        repeats=1,
        workers=2,
        allow_frontier=True,
    )

    jp, mp = save_report(evidence_dir, "held_out_full_report", summaries, all_records, ledger_path)
    print(f"\nALL HELD-OUT BENCHMARKS COMPLETE!\n  JSON: {jp}\n  MD:   {mp}", flush=True)


if __name__ == "__main__":
    main()
