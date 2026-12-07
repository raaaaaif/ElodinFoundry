"""Re-run ONLY B_v5_generic_frontier_cheap with fixed is_generic_condition() and refresh v5_elodinbench_v2_report.{json,md}."""

from __future__ import annotations

import json
from pathlib import Path

from elodin_bench.run_v5_eval import DEFAULT_REPORT_NAME, save_v5_report
from elodin_bench.runner import TrialRecord, is_generic_condition, run_benchmark_batch
from elodin_bench.tasks import get_tasks
from elodin_workbench.config import REPO_ROOT


def main() -> None:
    assert is_generic_condition("B_v5_generic_frontier_cheap"), "Expected generic condition!"
    evidence_dir = REPO_ROOT / ".harness" / "evidence"
    ledger_path = REPO_ROOT / ".harness" / "ledger.json"
    work_root = REPO_ROOT / "runs_tmp" / "elodin_bench_v5_v2_generic_fix"

    jp = evidence_dir / f"{DEFAULT_REPORT_NAME}.json"
    data = json.loads(jp.read_text(encoding="utf-8"))

    # Preserve all non-B_v5_generic_frontier_cheap conditions verbatim
    summaries = {
        k: v
        for k, v in (data.get("summaries") or {}).items()
        if k != "B_v5_generic_frontier_cheap"
    }
    kept_records = [
        TrialRecord(**tr)
        for tr in (data.get("trials") or [])
        if tr.get("condition") != "B_v5_generic_frontier_cheap"
    ]

    v2_tasks = get_tasks(split="held_out_v2_frontier")
    print(f"Re-running true GenericCodingAgent baseline B_v5_generic_frontier_cheap ({len(v2_tasks)} tasks)...", flush=True)
    new_recs, new_summ = run_benchmark_batch(
        condition="B_v5_generic_frontier_cheap",
        phase="held_out_v5_v2_generic_true",
        model="gpt-6-luna",
        tasks=v2_tasks,
        repeats=1,
        workers=4,
        work_root=work_root,
        ledger_path=ledger_path,
    )

    summaries["B_v5_generic_frontier_cheap"] = new_summ
    all_records = kept_records + new_recs

    # Reconstruct original start_ledger_spend
    start_spend = float(data.get("ledger_summary", {}).get("total_spent_usd", 0.0)) - float(
        data.get("v5_eval_run_spend_usd", 0.0)
    )
    save_v5_report(
        evidence_dir,
        DEFAULT_REPORT_NAME,
        summaries,
        all_records,
        ledger_path,
        start_spend,
        str(data.get("phase_set") or "all"),
    )
    print(
        f"Updated {jp.name}: B_v5_generic_frontier_cheap -> "
        f"{new_summ['passed_trials']}/{new_summ['trials']} ({new_summ['pass_rate']*100:.1f}%), "
        f"false_ready={new_summ['false_ready_rate']*100:.1f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
