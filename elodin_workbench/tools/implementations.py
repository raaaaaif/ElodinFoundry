"""Concrete implementations of the 16 typed Elodin semantic tools."""

from __future__ import annotations

import concurrent.futures
import difflib
import itertools
import json
import os
import re
import shutil
import subprocess
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import numpy as np

from elodin_workbench.analysis import (
    analyze_sweep,
    dispatch_physics_analysis,
    ensure_parquet_export,
    list_exported_components,
    plot_comparison,
    plot_sweep,
    plot_timeseries,
    plot_trajectory,
    query_telemetry_duckdb,
    summarize_component,
    verify_run,
)
from elodin_workbench.analysis.optimizer import run_design_optimization
from elodin_workbench.analysis.physics import analyze_monte_carlo_dispersion
from elodin_workbench.analysis.plotting import plot_monte_carlo, plot_optimization_convergence
from elodin_workbench.ontology import compact_ontology_summary, compile_simulation_ontology
from elodin_workbench.config import WorkbenchConfig
from elodin_workbench.elodin_bridge import (
    ElodinRunner,
    TEMPLATE_CATALOG,
    render_simulation_template,
    validate_simulation_file,
    write_schematic_for_db,
)
from elodin_workbench.elodin_bridge.validator import (
    diagnose_elodin_error,
    extract_module_constants,
)
from elodin_workbench.knowledge import KnowledgeBase, WorkflowLibrary
from elodin_workbench.safety import (
    SafetyViolation,
    check_python_code_safety,
    detect_prompt_injection,
    redact_secrets,
    resolve_jailed_path,
)
from elodin_workbench.tools.registry import ToolDef, ToolRegistry
from elodin_workbench.tools.schemas import (
    AskClarificationInput,
    CheckpointManageInput,
    DbInspectInput,
    DbQueryInput,
    PhysicsAnalyzeInput,
    RenderVisualInput,
    SandboxPythonInput,
    SchematicGenerateInput,
    SimCreateOrEditInput,
    SimRunInput,
    SimSweepInput,
    SimValidateInput,
    SkillRetrieveInput,
    VerifyContractInput,
    WorkflowRunInput,
    WorkspaceInspectInput,
)

if TYPE_CHECKING:
    from elodin_workbench.runtime.store import DurableStore


@dataclass
class ToolContext:
    config: WorkbenchConfig
    store: DurableStore
    runner: ElodinRunner
    kb: KnowledgeBase
    workflows: WorkflowLibrary
    workspace_id: str
    workspace_dir: Path
    task_id: Optional[str] = None
    last_verification: Optional[dict[str, Any]] = None
    clarification_request: Optional[dict[str, Any]] = None
    run_db_map: dict[str, Path] = field(default_factory=dict)

    def resolve_run_db(self, run_id: str) -> Path:
        if run_id in self.run_db_map:
            return self.run_db_map[run_id]
        rec = self.store.get_sim_run(run_id)
        if rec and Path(rec["db_path"]).exists():
            p = Path(rec["db_path"])
            self.run_db_map[run_id] = p
            return p
        candidate = self.workspace_dir / "runs" / run_id / "db"
        if candidate.exists():
            self.run_db_map[run_id] = candidate
            return candidate
        raise FileNotFoundError(
            f"Run ID '{run_id}' not found. Run `sim_run` or check `workspace_inspect` for available run IDs."
        )

    def create_workspace_checkpoint(self, label: str) -> dict[str, Any]:
        cp_id = f"cp_{uuid.uuid4().hex[:8]}"
        snap_dir = self.workspace_dir / ".checkpoints" / cp_id
        snap_dir.mkdir(parents=True, exist_ok=True)
        saved: list[str] = []
        for p in sorted(self.workspace_dir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(self.workspace_dir)
            top = rel.parts[0] if rel.parts else ""
            if top in (".checkpoints", "runs", "artifacts", "__pycache__") or p.name.startswith(".env"):
                continue
            if p.suffix in (".py", ".kdl", ".toml", ".json", ".md", ".yaml", ".yml", ".csv"):
                dest = snap_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dest)
                saved.append(str(rel))
        self.store.record_checkpoint(
            checkpoint_id=cp_id,
            workspace_id=self.workspace_id,
            task_id=self.task_id,
            label=label,
            snapshot_dir=str(snap_dir),
            files=saved,
        )
        return {"checkpoint_id": cp_id, "label": label, "files_saved": saved}


def build_default_registry(ctx: ToolContext) -> ToolRegistry:
    reg = ToolRegistry(max_output_chars=ctx.config.tool_output_max_chars)

    # 1. workspace_inspect
    def _workspace_inspect(inp: WorkspaceInspectInput) -> dict[str, Any]:
        ctx.workspace_dir.mkdir(parents=True, exist_ok=True)
        py_files: list[str] = []
        other_files: list[str] = []
        for p in sorted(ctx.workspace_dir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(ctx.workspace_dir)
            if rel.parts[0] in (".checkpoints", "runs", "artifacts", "__pycache__") or p.name.startswith(".env"):
                continue
            if p.suffix == ".py":
                py_files.append(str(rel))
            elif len(other_files) < 25:
                other_files.append(str(rel))

        runs = ctx.store.list_sim_runs(workspace_id=ctx.workspace_id, limit=15)
        run_summaries = [
            {
                "run_id": r["run_id"],
                "sim_path": Path(r["sim_path"]).name,
                "success": r["success"],
                "wall_time_s": round(r["wall_time_s"], 3),
                "components": r["components"][:12],
                "params": r["params"],
            }
            for r in runs
        ]

        res: dict[str, Any] = {
            "workspace_id": ctx.workspace_id,
            "python_files": py_files,
            "other_files": other_files,
            "recent_runs": run_summaries,
            "available_templates": sorted(TEMPLATE_CATALOG.keys()),
            "knowledge_index": ctx.kb.list_index(),
        }

        target_rel = inp.sim_file or ("main.py" if "main.py" in py_files else (py_files[0] if py_files else None))
        if target_rel and (inp.include_file_preview or inp.sim_file):
            fp = resolve_jailed_path(ctx.workspace_dir, target_rel)
            if fp.exists():
                text = fp.read_text(encoding="utf-8", errors="replace")
                lines = text.splitlines()
                res["inspected_file"] = target_rel
                res["line_count"] = len(lines)
                res["preview"] = "\n".join(f"{i+1}: {ln}" for i, ln in enumerate(lines[:100]))
                schema = ctx.runner.inspect_components_schema(fp, timeout=20)
                if schema.get("ok"):
                    res["ecs_schema"] = {
                        "entities": schema.get("entities", []),
                        "total_components": schema.get("total_components", 0),
                    }
                try:
                    ont = compile_simulation_ontology(fp)
                    res["ontology"] = compact_ontology_summary(ont)
                except Exception:
                    pass
        return res

    reg.register(
        ToolDef(
            name="workspace_inspect",
            description="Inspect files, recent simulation runs, available templates, KB index, and optional file preview + ECS schema + Auto-Ontology causal DAG & structural audits.",
            input_model=WorkspaceInspectInput,
            handler=_workspace_inspect,
            untrusted_output=True,
            read_only=True,
            destructive=False,
        )
    )

    # 2. skill_retrieve
    def _skill_retrieve(inp: SkillRetrieveInput) -> dict[str, Any]:
        bundle = ctx.kb.retrieve_with_playbook(inp.query, top_k=inp.top_k, playbook_top_k=3, max_chars=4200)
        return {
            "query": inp.query,
            "elodin_version": "0.21.1",
            "results": bundle["results"],
            "playbook_rules": bundle["playbook_bullets"],
        }

    reg.register(
        ToolDef(
            name="skill_retrieve",
            description="Retrieve authoritative Elodin v0.21.1 SDK docs, spatial math, schematics, numerical verification playbooks, or pitfall fixes.",
            input_model=SkillRetrieveInput,
            handler=_skill_retrieve,
            read_only=True,
            destructive=False,
        )
    )

    # 3. sim_create_or_edit
    def _sim_create_or_edit(inp: SimCreateOrEditInput) -> dict[str, Any]:
        target_path = resolve_jailed_path(ctx.workspace_dir, inp.file_path)
        old_text = target_path.read_text(encoding="utf-8") if target_path.exists() else ""

        if inp.mode == "from_template":
            if not inp.template_name:
                return {
                    "ok": False,
                    "error": f"template_name is required for mode='from_template'. Choices: {sorted(TEMPLATE_CATALOG)}",
                }
            new_text = render_simulation_template(inp.template_name, inp.template_overrides)
        elif inp.mode == "write_file":
            if inp.content is None:
                return {"ok": False, "error": "content is required for mode='write_file'."}
            new_text = inp.content
        elif inp.mode == "patch_replace":
            if not inp.target or inp.replacement is None:
                return {"ok": False, "error": "target and replacement are required for mode='patch_replace'."}
            if not target_path.exists():
                return {"ok": False, "error": f"File '{inp.file_path}' does not exist."}
            if inp.target not in old_text:
                return {
                    "ok": False,
                    "error": f"Target string not found verbatim in '{inp.file_path}'. Inspect file first.",
                }
            new_text = old_text.replace(inp.target, inp.replacement, 1)
        else:
            return {"ok": False, "error": f"Unsupported mode '{inp.mode}'."}

        safety_issues = check_python_code_safety(new_text)
        if safety_issues:
            return {"ok": False, "error": "Code blocked by safety policy", "issues": safety_issues}

        diff_lines = list(
            difflib.unified_diff(
                old_text.splitlines(),
                new_text.splitlines(),
                fromfile=f"a/{inp.file_path}",
                tofile=f"b/{inp.file_path}",
                lineterm="",
                n=2,
            )
        )
        diff_preview = "\n".join(diff_lines[:80])
        if inp.dry_run_preview:
            return {"ok": True, "dry_run": True, "file_path": inp.file_path, "diff": diff_preview}

        cp = ctx.create_workspace_checkpoint(inp.checkpoint_label)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(new_text, encoding="utf-8")

        do_dry_trace = inp.mode in ("write_file", "patch_replace")
        val = validate_simulation_file(
            target_path,
            runner=ctx.runner,
            run_dry_components=True,
            run_dry_trace=do_dry_trace,
        )
        constants_echo = val.constants_echo or extract_module_constants(target_path)
        res: dict[str, Any] = {
            "ok": val.valid,
            "file_path": inp.file_path,
            "checkpoint_id": cp["checkpoint_id"],
            "line_count": len(new_text.splitlines()),
            "diff_preview": diff_preview[:1500],
            "constants_echo": constants_echo,
            "validation": val.to_dict(),
        }
        if not val.valid and val.diagnosis:
            res["error_class"] = val.diagnosis["error_class"]
            res["diagnosis"] = val.diagnosis["diagnosis"]
            res["suggested_fix"] = val.diagnosis["suggested_fix"]
        return res

    reg.register(
        ToolDef(
            name="sim_create_or_edit",
            description="Create a simulation from a composable template, write a full Python simulation, or patch an existing file. Auto-checkpoints, checks safety/AST, dry-validates ECS schema + 2-tick JAX trace on custom edits, and echoes module constants.",
            input_model=SimCreateOrEditInput,
            handler=_sim_create_or_edit,
            read_only=False,
            destructive=True,
        )
    )

    # 4. sim_validate
    def _sim_validate(inp: SimValidateInput) -> dict[str, Any]:
        target_path = resolve_jailed_path(ctx.workspace_dir, inp.sim_file)
        rep = validate_simulation_file(
            target_path,
            runner=ctx.runner,
            run_dry_components=inp.run_dry_components,
            run_dry_trace=inp.run_dry_trace,
        )
        d = rep.to_dict()
        d["ok"] = rep.valid
        return d

    reg.register(
        ToolDef(
            name="sim_validate",
            description="Pre-flight static AST, safety, Elodin SDK invariant check, dry ECS component build, and optional 2-tick JAX/Cranelift trace.",
            input_model=SimValidateInput,
            handler=_sim_validate,
            read_only=False,
            destructive=False,
        )
    )

    # 5. sim_run
    def _sim_run(inp: SimRunInput) -> dict[str, Any]:
        sim_path = resolve_jailed_path(ctx.workspace_dir, inp.sim_file)
        constants_echo = extract_module_constants(sim_path)
        # Pre-flight safety & syntax check before spawning subprocess
        val = validate_simulation_file(sim_path, runner=None, run_dry_components=False)
        if not val.valid:
            return {
                "ok": False,
                "error": "Pre-flight validation failed before execution. Fix errors first.",
                "constants_echo": constants_echo,
                "validation": val.to_dict(),
            }

        slug = re.sub(r"[^a-zA-Z0-9_-]", "_", inp.run_name or "run")[:24]
        run_id = f"{slug}_{uuid.uuid4().hex[:6]}"
        db_path = ctx.workspace_dir / "runs" / run_id / "db"
        res = ctx.runner.run_simulation(
            sim_path,
            db_path=db_path,
            run_id=run_id,
            max_ticks=inp.max_ticks,
            params_env=inp.params,
            backend=inp.backend,
            timeout=inp.timeout_s,
        )

        schematic_path_str = ""
        comp_summary: list[dict[str, Any]] = []
        if res.success:
            ctx.run_db_map[run_id] = db_path
            try:
                ensure_parquet_export(db_path, elodin_db_bin=ctx.config.elodin_db_bin)
                comp_summary = list_exported_components(db_path)[:15]
            except Exception:
                pass
            try:
                sch = write_schematic_for_db(db_path, res.components)
                schematic_path_str = str(sch)
            except Exception:
                pass

        ctx.store.record_sim_run(
            run_id=run_id,
            task_id=ctx.task_id,
            workspace_id=ctx.workspace_id,
            sim_path=str(sim_path),
            db_path=str(db_path),
            sim_sha256=res.sim_sha256,
            success=res.success,
            wall_time_s=res.wall_time_s,
            cranelift_ms=res.cranelift_ms,
            params=inp.params,
            components=res.components,
            schematic_path=schematic_path_str,
        )
        out = res.to_dict()
        out["ok"] = res.success
        out["schematic_path"] = schematic_path_str
        out["exported_summary"] = comp_summary
        effective_constants = dict(constants_echo)
        if inp.params:
            lower_map = {k.lower(): k for k in effective_constants}
            for pk, pv in inp.params.items():
                if pk.lower() in lower_map:
                    effective_constants[lower_map[pk.lower()]] = pv
                else:
                    effective_constants[pk] = pv
        out["constants_echo"] = effective_constants
        if not res.success:
            raw_err = "\n".join(part for part in (res.stderr_tail, res.error) if part)
            diag = diagnose_elodin_error(raw_err)
            out["error_class"] = diag["error_class"]
            out["diagnosis"] = diag["diagnosis"]
            out["suggested_fix"] = diag["suggested_fix"]
        return out

    reg.register(
        ToolDef(
            name="sim_run",
            description="Execute an Elodin simulation headlessly in isolation on an ephemeral port pair, record telemetry DB, auto-export Parquet, echo module constants, and diagnose failures.",
            input_model=SimRunInput,
            handler=_sim_run,
            read_only=False,
            destructive=False,
        )
    )

    # 6. sim_sweep
    def _sample_monte_carlo_params(
        dists: dict[str, dict[str, Any]],
        num_samples: int,
        seed: int,
    ) -> list[dict[str, Any]]:
        rng = np.random.default_rng(int(seed))
        samples: list[dict[str, Any]] = [{} for _ in range(num_samples)]
        for pname, spec in sorted(dists.items()):
            if not isinstance(spec, dict):
                raise ValueError(f"Distribution spec for '{pname}' must be a dict.")
            dist_type = str(spec.get("dist", spec.get("type", "normal"))).lower().strip()
            clip_min = spec.get("clip_min", spec.get("min"))
            clip_max = spec.get("clip_max", spec.get("max"))
            if dist_type in ("normal", "gaussian"):
                mean_v = float(spec["mean"])
                std_v = float(spec["std"])
                if std_v < 0.0:
                    raise ValueError(f"std must be >= 0 for parameter '{pname}'.")
                draws = rng.normal(mean_v, std_v, size=num_samples)
            elif dist_type == "uniform":
                low_v = float(spec["low"])
                high_v = float(spec["high"])
                if high_v < low_v:
                    raise ValueError(f"high must be >= low for parameter '{pname}'.")
                draws = rng.uniform(low_v, high_v, size=num_samples)
            elif dist_type in ("lognormal", "log_normal"):
                mean_v = float(spec["mean"])
                sigma_v = float(spec.get("sigma", spec.get("std", 0.1)))
                if sigma_v < 0.0:
                    raise ValueError(f"sigma must be >= 0 for parameter '{pname}'.")
                draws = rng.lognormal(mean_v, sigma_v, size=num_samples)
            elif dist_type in ("choice", "categorical"):
                vals = spec.get("values") or spec.get("choices")
                if not isinstance(vals, list) or not vals:
                    raise ValueError(f"choice distribution for '{pname}' requires non-empty 'values' list.")
                idxs = rng.integers(0, len(vals), size=num_samples)
                for i, idx_v in enumerate(idxs):
                    samples[i][pname] = vals[int(idx_v)]
                continue
            else:
                raise ValueError(
                    f"Unsupported Monte Carlo distribution '{dist_type}' for '{pname}'. "
                    "Use 'normal', 'uniform', 'lognormal', or 'choice'."
                )
            if clip_min is not None:
                draws = np.maximum(draws, float(clip_min))
            if clip_max is not None:
                draws = np.minimum(draws, float(clip_max))
            for i, val in enumerate(draws):
                samples[i][pname] = round(float(val), 8)
        return samples

    def _sim_sweep(inp: SimSweepInput) -> dict[str, Any]:
        sim_path = resolve_jailed_path(ctx.workspace_dir, inp.sim_file)
        val = validate_simulation_file(sim_path, runner=None, run_dry_components=False)
        if not val.valid:
            return {"ok": False, "error": "Pre-flight validation failed.", "validation": val.to_dict()}

        if inp.sampling_mode == "optimize":
            if not inp.parameter_bounds:
                return {
                    "ok": False,
                    "error": "parameter_bounds is required when sampling_mode='optimize' (e.g. {'kp': [2.0, 30.0], 'kd': [1.0, 15.0]}).",
                }
            opt_res = run_design_optimization(
                ctx.runner,
                sim_path,
                ctx.workspace_dir,
                entity=inp.entity,
                parameter_bounds=inp.parameter_bounds,
                analysis_type=inp.analysis_type,
                metric_key=inp.metric_key,
                objective=inp.objective,
                target_value=inp.target_value,
                constraints=inp.constraints,
                fixed_params=inp.fixed_params,
                analysis_params=inp.analysis_params,
                max_evaluations=inp.max_evaluations,
                population_size=inp.population_size,
                seed=inp.seed,
                max_ticks=inp.max_ticks,
                workers=inp.workers,
                store=ctx.store,
                workspace_id=ctx.workspace_id,
                task_id=ctx.task_id,
            )
            for r in opt_res.get("runs") or []:
                rid = r.get("run_id")
                if rid:
                    ctx.run_db_map[str(rid)] = ctx.workspace_dir / "runs" / str(rid) / "db"
            plot_path = None
            if opt_res.get("succeeded_count", 0) >= 2:
                opt_tag = f"opt_{uuid.uuid4().hex[:6]}"
                art_path = ctx.workspace_dir / "artifacts" / f"{opt_tag}_convergence_{inp.metric_key}.png"
                try:
                    plot_optimization_convergence(
                        opt_res,
                        out_path=art_path,
                        title=f"Closed-Loop Optimization: {inp.objective} {inp.metric_key} ({opt_res.get('total_evaluations')} evals)",
                    )
                    plot_path = str(art_path)
                    ctx.store.record_artifact(
                        artifact_id=f"art_{uuid.uuid4().hex[:8]}",
                        workspace_id=ctx.workspace_id,
                        task_id=ctx.task_id,
                        run_id=opt_res.get("best_run_id"),
                        kind="plot_optimization",
                        title=f"Optimization {inp.metric_key}",
                        path=plot_path,
                        metadata={"metric_key": inp.metric_key, "seed": inp.seed, "best_run_id": opt_res.get("best_run_id")},
                    )
                except Exception:
                    pass
            opt_res["sampling_mode"] = "optimize"
            opt_res["plot_path"] = plot_path
            return opt_res

        param_sets: list[dict[str, Any]] = []
        keys: list[str] = []
        if inp.sampling_mode == "monte_carlo":
            if not inp.monte_carlo_distributions:
                return {
                    "ok": False,
                    "error": "monte_carlo_distributions is required when sampling_mode='monte_carlo'.",
                }
            keys = sorted(inp.monte_carlo_distributions.keys())
            try:
                param_sets = _sample_monte_carlo_params(
                    inp.monte_carlo_distributions,
                    num_samples=inp.num_samples,
                    seed=inp.seed,
                )
            except (KeyError, TypeError, ValueError) as exc:
                return {"ok": False, "error": f"Invalid monte_carlo_distributions: {exc}"}
        else:
            if not inp.parameter_grid:
                return {"ok": False, "error": "parameter_grid is required when sampling_mode='grid'."}
            keys = list(inp.parameter_grid.keys())
            combos = list(itertools.product(*(inp.parameter_grid[k] for k in keys)))
            if len(combos) == 0:
                return {"ok": False, "error": "parameter_grid is empty."}
            if len(combos) > 24:
                return {"ok": False, "error": f"Grid size {len(combos)} exceeds safety cap of 24 runs; narrow the grid."}
            param_sets = [dict(zip(keys, vals)) for vals in combos]

        prefix = "mc" if inp.sampling_mode == "monte_carlo" else "sweep"
        sweep_id = f"{prefix}_{uuid.uuid4().hex[:6]}"
        sweep_runs: list[dict[str, Any]] = []

        def _exec_one(idx: int, pdict: dict[str, Any]) -> dict[str, Any]:
            rid = f"{sweep_id}_r{idx:02d}"
            dbp = ctx.workspace_dir / "runs" / rid / "db"
            r = ctx.runner.run_simulation(
                sim_path,
                db_path=dbp,
                run_id=rid,
                max_ticks=inp.max_ticks,
                params_env=pdict,
                timeout=90,
            )
            metrics: dict[str, Any] = {}
            if r.success:
                ensure_parquet_export(dbp, elodin_db_bin=ctx.config.elodin_db_bin)
                ap = dict(inp.analysis_params or {})
                ap["entity"] = inp.entity
                if inp.target_value is not None and "target_value" not in ap:
                    ap["target_value"] = inp.target_value
                if inp.analysis_type == "step_response" and "target_value" not in ap and "target" not in ap:
                    atype = "kinematics"
                else:
                    atype = inp.analysis_type
                metrics = dispatch_physics_analysis(dbp, atype, ap)
            ctx.store.record_sim_run(
                run_id=rid,
                task_id=ctx.task_id,
                workspace_id=ctx.workspace_id,
                sim_path=str(sim_path),
                db_path=str(dbp),
                sim_sha256=r.sim_sha256,
                success=r.success,
                wall_time_s=r.wall_time_s,
                cranelift_ms=r.cranelift_ms,
                params=pdict,
                components=r.components,
                metrics=metrics,
            )
            ctx.run_db_map[rid] = dbp
            return {
                "run_id": rid,
                "success": r.success,
                "params": pdict,
                "metrics": metrics,
                "wall_time_s": round(r.wall_time_s, 3),
                "error": r.error,
            }

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(inp.workers, len(param_sets))) as pool:
            futs = [pool.submit(_exec_one, i, pdict) for i, pdict in enumerate(param_sets)]
            for f in concurrent.futures.as_completed(futs):
                sweep_runs.append(f.result())

        sweep_runs.sort(key=lambda x: x["run_id"])
        summary = analyze_sweep(sweep_runs, metric_key=inp.metric_key, objective=inp.objective)

        if inp.sampling_mode == "monte_carlo":
            mc_stats = analyze_monte_carlo_dispersion(
                sweep_runs,
                metric_key=inp.metric_key,
                target_value=inp.target_value,
                pass_min=inp.pass_min,
                pass_max=inp.pass_max,
            )
            plot_path = None
            if mc_stats.get("n_succeeded", 0) >= 2:
                art_path = ctx.workspace_dir / "artifacts" / f"{sweep_id}_dispersion_{inp.metric_key}.png"
                try:
                    plot_monte_carlo(
                        sweep_runs,
                        metric_key=inp.metric_key,
                        out_path=art_path,
                        dispersion=mc_stats,
                        pass_min=inp.pass_min,
                        pass_max=inp.pass_max,
                        target_value=inp.target_value,
                        title=f"Monte Carlo Dispersion: {inp.metric_key} (n={mc_stats['n_succeeded']}, seed={inp.seed})",
                    )
                    plot_path = str(art_path)
                    ctx.store.record_artifact(
                        artifact_id=f"art_{uuid.uuid4().hex[:8]}",
                        workspace_id=ctx.workspace_id,
                        task_id=ctx.task_id,
                        kind="plot_monte_carlo",
                        title=f"Monte Carlo {inp.metric_key}",
                        path=plot_path,
                        metadata={"sweep_id": sweep_id, "metric_key": inp.metric_key, "seed": inp.seed},
                    )
                except Exception:
                    pass
            return {
                "ok": mc_stats.get("n_succeeded", 0) > 0,
                "sweep_id": sweep_id,
                "sampling_mode": "monte_carlo",
                "seed": inp.seed,
                "total_runs": len(sweep_runs),
                "monte_carlo": mc_stats,
                "summary": summary,
                "plot_path": plot_path,
                "runs": [
                    {
                        "run_id": r["run_id"],
                        "success": r["success"],
                        "params": r["params"],
                        "metric_value": _extract_nested(r["metrics"], inp.metric_key),
                    }
                    for r in sweep_runs
                ],
            }

        # Auto-plot if 1D grid sweep
        plot_path = None
        if len(keys) == 1 and summary.get("valid_count", 0) >= 2:
            art_path = ctx.workspace_dir / "artifacts" / f"{sweep_id}_{keys[0]}_vs_{inp.metric_key}.png"
            try:
                plot_sweep(sweep_runs, x_param=keys[0], y_metric=inp.metric_key, out_path=art_path, title=f"Sweep: {keys[0]} vs {inp.metric_key}")
                plot_path = str(art_path)
                ctx.store.record_artifact(
                    artifact_id=f"art_{uuid.uuid4().hex[:8]}",
                    workspace_id=ctx.workspace_id,
                    task_id=ctx.task_id,
                    kind="plot_sweep",
                    title=f"Sweep {keys[0]} vs {inp.metric_key}",
                    path=plot_path,
                    metadata={"sweep_id": sweep_id, "x_param": keys[0], "y_metric": inp.metric_key},
                )
            except Exception:
                pass

        return {
            "ok": summary.get("valid_count", 0) > 0,
            "sweep_id": sweep_id,
            "sampling_mode": "grid",
            "total_runs": len(sweep_runs),
            "summary": summary,
            "plot_path": plot_path,
            "runs": [
                {
                    "run_id": r["run_id"],
                    "success": r["success"],
                    "params": r["params"],
                    "metric_value": _extract_nested(r["metrics"], inp.metric_key),
                }
                for r in sweep_runs
            ],
        }

    reg.register(
        ToolDef(
            name="sim_sweep",
            description="Execute an isolated parallel parameter sweep (sampling_mode='grid', up to 24 runs), seeded Monte Carlo dispersion (sampling_mode='monte_carlo', up to 32 trials), OR closed-loop multi-generation evolutionary design optimization (sampling_mode='optimize', with parameter_bounds & hard constraints) with Spearman sensitivity and auto-plotting.",
            input_model=SimSweepInput,
            handler=_sim_sweep,
            read_only=False,
            destructive=False,
        )
    )

    # 7. db_inspect
    def _db_inspect(inp: DbInspectInput) -> dict[str, Any]:
        db_path = ctx.resolve_run_db(inp.run_id)
        info = ctx.runner.db_info(db_path)
        ensure_parquet_export(db_path, elodin_db_bin=ctx.config.elodin_db_bin)
        exported = list_exported_components(db_path)
        info["exported_components"] = exported
        info["run_id"] = inp.run_id
        rec = ctx.store.get_sim_run(inp.run_id)
        sim_candidate = Path(rec["sim_path"]) if rec and rec.get("sim_path") else (ctx.workspace_dir / "main.py")
        if sim_candidate.exists():
            try:
                ont = compile_simulation_ontology(
                    sim_candidate,
                    db_path=db_path,
                    db_components=[c["component"] for c in exported],
                )
                info["ontology"] = compact_ontology_summary(ont)
            except Exception:
                pass
        return info

    reg.register(
        ToolDef(
            name="db_inspect",
            description="Inspect recorded Elodin DB metadata, components, row counts, columns, duration, and schematic assets.",
            input_model=DbInspectInput,
            handler=_db_inspect,
            read_only=True,
            destructive=False,
        )
    )

    # 8. db_query
    def _db_query(inp: DbQueryInput) -> dict[str, Any]:
        db_path = ctx.resolve_run_db(inp.run_id)
        if inp.mode == "component_summary":
            if not inp.component:
                comps = list_exported_components(db_path)
                return {
                    "ok": False,
                    "error": "component is required for mode='component_summary'.",
                    "available_components": [c["component"] for c in comps],
                }
            res = summarize_component(db_path, inp.component, downsample_points=min(inp.limit, 60))
            res["ok"] = True
            return res
        if inp.mode == "eql":
            if not inp.eql:
                return {"ok": False, "error": "eql is required for mode='eql'."}
            return ctx.runner.db_query_eql(db_path, inp.eql, limit=str(inp.limit), offset=inp.offset)
        if inp.mode == "sql":
            if not inp.sql:
                return {"ok": False, "error": "sql is required for mode='sql'."}
            res = query_telemetry_duckdb(db_path, inp.sql, max_rows=inp.limit)
            res["ok"] = True
            return res
        return {"ok": False, "error": f"Unknown mode '{inp.mode}'."}

    reg.register(
        ToolDef(
            name="db_query",
            description="Run bounded telemetry queries (component_summary stats, native Elodin EQL, or read-only DuckDB SQL over exported Parquet).",
            input_model=DbQueryInput,
            handler=_db_query,
            untrusted_output=True,
            read_only=True,
            destructive=False,
        )
    )

    # 9. physics_analyze
    def _physics_analyze(inp: PhysicsAnalyzeInput) -> dict[str, Any]:
        params = dict(inp.params)
        if inp.entity:
            params["entity"] = inp.entity
        if inp.analysis_type == "monte_carlo_stats" and ("runs_data" in params or "runs" in params):
            db_path = ctx.workspace_dir
            res = dispatch_physics_analysis(db_path, inp.analysis_type, params)
            res["ok"] = not bool(res.get("error"))
            res["run_id"] = inp.run_id
            return res

        db_path = ctx.resolve_run_db(inp.run_id)
        ensure_parquet_export(db_path, elodin_db_bin=ctx.config.elodin_db_bin)
        if inp.analysis_type == "compare_runs":
            other_ids = params.get("compare_run_ids") or []
            db_map: dict[str, Path] = {inp.run_id: db_path}
            for oid in other_ids:
                db_map[str(oid)] = ctx.resolve_run_db(str(oid))
            params["db_paths"] = db_map
        elif inp.analysis_type == "convergence":
            fine_id = params.get("fine_run_id")
            if not fine_id:
                return {"ok": False, "error": "params.fine_run_id is required for convergence analysis."}
            params["fine_db"] = ctx.resolve_run_db(str(fine_id))

        if inp.analysis_type == "scipy_crosscheck" and "case_type" not in params:
            return {
                "ok": False,
                "error": (
                    "params.case_type is required for scipy_crosscheck. "
                    "Choices: projectile_drag, two_body_orbit, damped_oscillator, free_fall, pd_altitude_hold, rocket_vertical."
                ),
            }
        res = dispatch_physics_analysis(db_path, inp.analysis_type, params)
        res["ok"] = not bool(res.get("error"))
        res["run_id"] = inp.run_id
        return res

    reg.register(
        ToolDef(
            name="physics_analyze",
            description="Run deterministic scientific analysis over recorded Elodin telemetry: kinematics, step_response, conservation (energy/momentum/spin/quaternion), orbital elements, FFT spectrum, estimation_error, powered_descent, system_id, monte_carlo_stats, compare_runs, timestep convergence, SciPy DOP853 cross-check, or finiteness.",
            input_model=PhysicsAnalyzeInput,
            handler=_physics_analyze,
            read_only=True,
            destructive=False,
        )
    )

    # 10. verify_contract
    def _verify_contract(inp: VerifyContractInput) -> dict[str, Any]:
        db_path = ctx.resolve_run_db(inp.run_id)
        ensure_parquet_export(db_path, elodin_db_bin=ctx.config.elodin_db_bin)
        # Resolve any reference_run_id inside reproducibility checks
        resolved_checks = []
        for chk in inp.checks:
            c = dict(chk)
            p = dict(c.get("params") or {})
            if "reference_run_id" in p:
                p["reference_db_path"] = str(ctx.resolve_run_db(str(p["reference_run_id"])))
            c["params"] = p
            resolved_checks.append(c)

        report = verify_run(db_path, resolved_checks, assumptions=inp.assumptions)
        rep_dict = report.model_dump()
        ctx.last_verification = rep_dict

        art_path = ctx.workspace_dir / "artifacts" / f"verification_{inp.run_id}.json"
        art_path.parent.mkdir(parents=True, exist_ok=True)
        art_path.write_text(json.dumps(rep_dict, indent=2), encoding="utf-8")
        ctx.store.record_artifact(
            artifact_id=f"ver_{uuid.uuid4().hex[:8]}",
            workspace_id=ctx.workspace_id,
            task_id=ctx.task_id,
            run_id=inp.run_id,
            kind="verification_report",
            title=f"Verification ({'PASS' if report.passed else 'FAIL'}) — {inp.run_id}",
            path=str(art_path),
            metadata={"passed": report.passed, "evidence_hash": report.evidence_hash},
        )
        rep_dict["ok"] = True
        rep_dict["artifact_path"] = str(art_path)
        return rep_dict

    reg.register(
        ToolDef(
            name="verify_contract",
            description="Independently verify recorded Elodin telemetry against explicit deterministic acceptance checks (finiteness, bounds, conservation, angular_momentum_drift_max, orbital, step_response, estimation_rmse_improvement, analytic_compare, reproducibility). Required before completing any simulation task.",
            input_model=VerifyContractInput,
            handler=_verify_contract,
            read_only=True,
            destructive=False,
        )
    )

    # 11. schematic_generate
    def _schematic_generate(inp: SchematicGenerateInput) -> dict[str, Any]:
        db_path = ctx.resolve_run_db(inp.run_id)
        comps = ctx.runner.list_db_components(db_path)
        out = write_schematic_for_db(
            db_path,
            comps,
            frame=inp.frame,
            camera_pos=(inp.camera_pos[0], inp.camera_pos[1], inp.camera_pos[2]),
            sphere_radius=inp.sphere_radius,
        )
        ctx.store.record_artifact(
            artifact_id=f"sch_{uuid.uuid4().hex[:8]}",
            workspace_id=ctx.workspace_id,
            task_id=ctx.task_id,
            run_id=inp.run_id,
            kind="schematic",
            title=f"Elodin UI Schematic ({inp.frame}) — {inp.run_id}",
            path=str(out),
            metadata={"frame": inp.frame},
        )
        return {"ok": True, "schematic_path": str(out), "frame": inp.frame, "components_mapped": len(comps)}

    reg.register(
        ToolDef(
            name="schematic_generate",
            description="Generate a native `elodin.ui` Python schematic file for 3D viewport + telemetry graphs from a recorded DB.",
            input_model=SchematicGenerateInput,
            handler=_schematic_generate,
            read_only=False,
            destructive=False,
        )
    )

    # 12. render_visual
    def _render_visual(inp: RenderVisualInput) -> dict[str, Any]:
        db_path = ctx.resolve_run_db(inp.run_id)
        ensure_parquet_export(db_path, elodin_db_bin=ctx.config.elodin_db_bin)
        art_dir = ctx.workspace_dir / "artifacts"
        art_dir.mkdir(parents=True, exist_ok=True)
        out_png = art_dir / f"{inp.kind}_{inp.run_id}_{uuid.uuid4().hex[:5]}.png"

        if inp.kind == "native_editor":
            rec = ctx.store.get_sim_run(inp.run_id)
            sch_path = Path(rec["schematic_path"]) if rec and rec.get("schematic_path") else None
            if not sch_path or not sch_path.exists():
                comps = ctx.runner.list_db_components(db_path)
                sch_path = write_schematic_for_db(db_path, comps)
            cap = ctx.runner.capture_native_editor_screenshot(db_path, out_png, schematic_path=sch_path, delay_s=6)
            if cap.get("ok"):
                ctx.store.record_artifact(
                    artifact_id=f"art_{uuid.uuid4().hex[:8]}",
                    workspace_id=ctx.workspace_id,
                    task_id=ctx.task_id,
                    run_id=inp.run_id,
                    kind="native_editor_screenshot",
                    title=inp.title or f"Native Elodin 3D Editor — {inp.run_id}",
                    path=str(out_png),
                    metadata={"schematic_path": str(sch_path)},
                )
            return cap

        if inp.kind == "timeseries":
            comps = inp.components
            if not comps:
                avail = [c["component"] for c in list_exported_components(db_path) if not c["component"].startswith("globals.")]
                comps = [c for c in avail if c.endswith((".world_pos", ".world_vel"))][:2] or avail[:2]
            res = plot_timeseries(db_path, comps, out_png, title=inp.title or f"Telemetry — {inp.run_id}")
        elif inp.kind in ("trajectory_3d", "trajectory_2d"):
            ents = inp.entities
            if not ents:
                avail = [c["component"] for c in list_exported_components(db_path)]
                ents = [c.rsplit(".", 1)[0] for c in avail if c.endswith(".world_pos")][:4]
            res = plot_trajectory(
                db_path,
                ents,
                out_png,
                mode="3d" if inp.kind == "trajectory_3d" else "2d",
                title=inp.title or f"Trajectory — {inp.run_id}",
            )
        elif inp.kind == "comparison":
            db_map = {inp.run_id: db_path}
            for oid in inp.compare_run_ids:
                db_map[oid] = ctx.resolve_run_db(oid)
            comp = inp.components[0] if inp.components else next(
                (c["component"] for c in list_exported_components(db_path) if c["component"].endswith(".world_pos")),
                "world_pos",
            )
            col = inp.column or "z"
            res = plot_comparison(db_map, comp, col, out_png, title=inp.title or f"Comparison ({comp}.{col})")
        else:
            return {"ok": False, "error": f"Unsupported visual kind '{inp.kind}'."}

        ctx.store.record_artifact(
            artifact_id=f"art_{uuid.uuid4().hex[:8]}",
            workspace_id=ctx.workspace_id,
            task_id=ctx.task_id,
            run_id=inp.run_id,
            kind=f"plot_{inp.kind}",
            title=inp.title or f"{inp.kind} — {inp.run_id}",
            path=str(out_png),
            metadata={"kind": inp.kind},
        )
        res["ok"] = True
        return res

    reg.register(
        ToolDef(
            name="render_visual",
            description="Render publication-grade dark technical plots (timeseries, trajectory_3d, trajectory_2d, comparison) OR capture a native Metal 3D screenshot from Elodin Editor (kind='native_editor').",
            input_model=RenderVisualInput,
            handler=_render_visual,
            read_only=True,
            destructive=False,
        )
    )

    # 13. checkpoint_manage
    def _checkpoint_manage(inp: CheckpointManageInput) -> dict[str, Any]:
        if inp.action == "create":
            return {"ok": True, **ctx.create_workspace_checkpoint(inp.label)}
        if inp.action == "list":
            return {"ok": True, "checkpoints": ctx.store.list_checkpoints(ctx.workspace_id)}
        if inp.action == "restore":
            if not inp.checkpoint_id:
                return {"ok": False, "error": "checkpoint_id is required for restore."}
            cps = ctx.store.list_checkpoints(ctx.workspace_id)
            target = next((c for c in cps if c["checkpoint_id"] == inp.checkpoint_id), None)
            if not target:
                return {"ok": False, "error": f"Checkpoint '{inp.checkpoint_id}' not found."}
            snap = Path(target["snapshot_dir"])
            would_overwrite = [
                rel_str
                for rel_str in target["files"]
                if (snap / rel_str).exists() and resolve_jailed_path(ctx.workspace_dir, rel_str).exists()
            ]
            if would_overwrite and not inp.approved:
                return {
                    "ok": False,
                    "requires_approval": True,
                    "error": (
                        f"Restoring checkpoint '{inp.checkpoint_id}' will overwrite {len(would_overwrite)} "
                        f"existing file(s): {would_overwrite[:5]}. Re-invoke with approved=True to confirm."
                    ),
                }
            restored = []
            for rel_str in target["files"]:
                src = snap / rel_str
                if src.exists():
                    dest = resolve_jailed_path(ctx.workspace_dir, rel_str)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dest)
                    restored.append(rel_str)
            return {"ok": True, "restored_checkpoint": inp.checkpoint_id, "restored_files": restored}
        return {"ok": False, "error": f"Unknown action '{inp.action}'."}

    reg.register(
        ToolDef(
            name="checkpoint_manage",
            description="Create, list, or restore reversible workspace snapshots.",
            input_model=CheckpointManageInput,
            handler=_checkpoint_manage,
            read_only=False,
            destructive=True,
        )
    )

    # 14. workflow_run
    def _workflow_run(inp: WorkflowRunInput) -> dict[str, Any]:
        if inp.action == "list":
            return {"ok": True, "workflows": ctx.workflows.list_workflows()}
        wf = ctx.workflows.get_workflow(inp.workflow_id) if inp.workflow_id else None
        if wf is None and inp.query:
            wf = ctx.workflows.match_workflow(inp.query)
        if wf is None:
            return {"ok": False, "error": "No matching workflow found.", "available": ctx.workflows.list_workflows()}
        return {"ok": True, "workflow": wf.model_dump()}

    reg.register(
        ToolDef(
            name="workflow_run",
            description="Discover and retrieve validated, regression-tested AWM reusable engineering workflows.",
            input_model=WorkflowRunInput,
            handler=_workflow_run,
            read_only=True,
            destructive=False,
        )
    )

    # 15. sandbox_python
    def _sandbox_python(inp: SandboxPythonInput) -> dict[str, Any]:
        issues = check_python_code_safety(inp.code, allow_elodin=False)
        if issues:
            return {"ok": False, "error": "Sandbox safety policy blocked script", "issues": issues}
        # Also block file writes inside sandbox_python
        if re.search(r"open\([^)]*['\"][wa+x]|write_text\(|write_bytes\(|\.unlink\(|\.rmdir\(", inp.code):
            return {"ok": False, "error": "sandbox_python is strictly read-only; use sim_create_or_edit for workspace writes."}

        parquet_dir = ""
        if inp.run_id:
            db_path = ctx.resolve_run_db(inp.run_id)
            parquet_dir = str(ensure_parquet_export(db_path, elodin_db_bin=ctx.config.elodin_db_bin))

        harness_code = (
            "import json, math, os\n"
            "import numpy as np\n"
            "import scipy\n"
            "import pyarrow.parquet as pq\n"
            "import duckdb\n"
            f"WORKSPACE_DIR = {str(ctx.workspace_dir)!r}\n"
            f"PARQUET_DIR = {parquet_dir!r}\n"
            + inp.code
        )
        env = ctx.config.build_subprocess_env()
        proc = subprocess.run(
            [str(ctx.config.python_bin), "-c", harness_code],
            cwd=str(ctx.workspace_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=25,
        )
        return {
            "ok": proc.returncode == 0,
            "exit_code": proc.returncode,
            "stdout": redact_secrets(proc.stdout)[-4000:],
            "stderr": redact_secrets(proc.stderr)[-1500:],
        }

    reg.register(
        ToolDef(
            name="sandbox_python",
            description="Run a bounded, read-only scientific Python calculation (NumPy, SciPy, PyArrow, DuckDB) over exported Parquet telemetry for novel analyses not covered by built-in analyzers.",
            input_model=SandboxPythonInput,
            handler=_sandbox_python,
            untrusted_output=True,
            read_only=False,
            destructive=False,
        )
    )

    # 16. ask_clarification
    def _ask_clarification(inp: AskClarificationInput) -> dict[str, Any]:
        payload = {
            "ok": True,
            "status": "needs_clarification",
            "question": inp.question,
            "missing_parameters": inp.missing_parameters,
            "proposed_defaults": inp.proposed_defaults,
        }
        ctx.clarification_request = payload
        return payload

    reg.register(
        ToolDef(
            name="ask_clarification",
            description="Use ONLY when the user's objective is genuinely ambiguous, underspecified, or contradictory so you cannot responsibly assume critical parameters without guessing.",
            input_model=AskClarificationInput,
            handler=_ask_clarification,
            read_only=True,
            destructive=False,
        )
    )

    return reg


def _extract_nested(data: dict[str, Any], key: str) -> Any:
    if key in data:
        return data[key]
    for v in data.values():
        if isinstance(v, dict):
            found = _extract_nested(v, key)
            if found is not None:
                return found
    return None
