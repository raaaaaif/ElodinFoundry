"""Typed tool registry with strict Pydantic validation, bounded outputs, and OpenAI/MCP schema export."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional, Type

from pydantic import BaseModel, ValidationError

from elodin_workbench.safety import SafetyViolation, frame_untrusted_data, scrub_dict


def _compact_json_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Produce a compact JSON schema profile for smaller /v1/chat/completions models (CMU 2607.08938)."""
    out = dict(schema)
    out.pop("title", None)
    props = out.get("properties")
    if isinstance(props, dict):
        new_props: dict[str, Any] = {}
        for k, v in props.items():
            if not isinstance(v, dict):
                new_props[k] = v
                continue
            pv = {pk: val for pk, val in v.items() if pk != "title"}
            if isinstance(pv.get("description"), str) and len(pv["description"]) > 110:
                pv["description"] = pv["description"][:107].rstrip() + "..."
            new_props[k] = pv
        out["properties"] = new_props
    return out


@dataclass
class ToolDef:
    name: str
    description: str
    input_model: Type[BaseModel]
    handler: Callable[[BaseModel], dict[str, Any]]
    untrusted_output: bool = False
    read_only: bool = False
    destructive: bool = False

    def to_openai_tool(self, *, compact: bool = False) -> dict[str, Any]:
        schema = self.input_model.model_json_schema()
        schema.pop("title", None)
        desc = self.description
        if compact:
            schema = _compact_json_schema(schema)
            if len(desc) > 150:
                desc = desc[:147].rstrip() + "..."
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": desc,
                "parameters": schema,
            },
        }

    def to_mcp_tool(self) -> dict[str, Any]:
        schema = self.input_model.model_json_schema()
        schema.pop("title", None)
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": schema,
            "annotations": {
                "readOnlyHint": bool(self.read_only),
                "destructiveHint": bool(self.destructive),
            },
        }


ToolSpec = ToolDef


def _coerce_tool_args(name: str, raw_args: dict[str, Any], input_model: Type[BaseModel]) -> dict[str, Any]:
    """Gracefully normalize harmless small-model parameter aliases before Pydantic validation."""
    if not isinstance(raw_args, dict):
        return raw_args
    args = dict(raw_args)
    valid_fields = set(input_model.model_fields.keys())

    def _alias(src: str, dst: str) -> None:
        if src in args and dst not in args and dst in valid_fields:
            args[dst] = args.pop(src)

    if name == "sim_create_or_edit":
        _alias("code", "content")
        _alias("source", "content")
        _alias("path", "file_path")
        _alias("sim_file", "file_path")
        _alias("template", "template_name")
        _alias("overrides", "template_overrides")
        _alias("old_text", "target")
        _alias("old_str", "target")
        _alias("new_text", "replacement")
        _alias("new_str", "replacement")
        mode_raw = str(args.get("mode") or "").lower().strip()
        if mode_raw in ("edit", "patch", "replace"):
            args["mode"] = "patch_replace"
        elif mode_raw in ("write", "create", "new"):
            args["mode"] = "write_file"
        elif mode_raw in ("template",):
            args["mode"] = "from_template"
        elif not mode_raw:
            if args.get("template_name"):
                args["mode"] = "from_template"
            elif args.get("target") is not None and args.get("replacement") is not None:
                args["mode"] = "patch_replace"
            elif args.get("content") is not None:
                args["mode"] = "write_file"
    elif name in ("sim_run", "sim_validate", "sim_sweep"):
        _alias("file_path", "sim_file")
        _alias("path", "sim_file")
        if name == "sim_sweep":
            _alias("mode", "sampling_mode")
            _alias("grid", "parameter_grid")
            _alias("bounds", "parameter_bounds")
            _alias("optimize_bounds", "parameter_bounds")
            _alias("max_evals", "max_evaluations")
            _alias("pop_size", "population_size")
            _alias("distributions", "monte_carlo_distributions")
            _alias("entity_name", "entity")
            if "sampling_mode" not in args:
                if args.get("parameter_bounds"):
                    args["sampling_mode"] = "optimize"
                elif args.get("monte_carlo_distributions"):
                    args["sampling_mode"] = "monte_carlo"
    elif name == "physics_analyze":
        _alias("kind", "analysis_type")
        _alias("type", "analysis_type")
        _alias("entity_name", "entity")
        at = str(args.get("analysis_type") or "").lower().strip()
        if at in ("descent", "landing", "lunar_descent", "mars_descent"):
            args["analysis_type"] = "powered_descent"
        elif at in ("sysid", "param_id", "parameter_id", "fit"):
            args["analysis_type"] = "system_id"
        # Lift any flat extra analysis parameters (e.g. gravity_g, target_value, central_mu) into params
        extra = {k: args.pop(k) for k in list(args.keys()) if k not in valid_fields}
        if extra:
            merged_p = dict(args.get("params") or {}) if isinstance(args.get("params"), dict) else {}
            for k, v in extra.items():
                merged_p.setdefault(k, v)
            args["params"] = merged_p
    elif name == "verify_contract":
        if isinstance(args.get("checks"), dict):
            args["checks"] = [args["checks"]]
        if isinstance(args.get("checks"), list):
            norm_checks = []
            for idx_c, item in enumerate(args["checks"]):
                if isinstance(item, dict):
                    c = dict(item)
                    if "check_type" not in c and "type" in c:
                        c["check_type"] = c.pop("type")
                    if "name" not in c:
                        c["name"] = str(c.get("check_type") or f"check_{idx_c + 1}")
                    # Lift flat check params into params dict for smaller tool-callers
                    top_keys = {"name", "check_type", "params"}
                    extra_chk = {k: c.pop(k) for k in list(c.keys()) if k not in top_keys}
                    if extra_chk:
                        cp = dict(c.get("params") or {}) if isinstance(c.get("params"), dict) else {}
                        for k, v in extra_chk.items():
                            cp.setdefault(k, v)
                        c["params"] = cp
                    else:
                        c.setdefault("params", {})
                    norm_checks.append(c)
                else:
                    norm_checks.append(item)
            args["checks"] = norm_checks
    elif name == "render_visual":
        _alias("type", "kind")
        _alias("plot_type", "kind")
        for list_field in ("components", "entities", "compare_run_ids"):
            if isinstance(args.get(list_field), str):
                args[list_field] = [args[list_field]]
    elif name == "db_query":
        if args.get("mode") == "sql":
            _alias("query", "sql")
        elif args.get("mode") == "eql":
            _alias("query", "eql")

    return args


class ToolRegistry:
    """Manages typed Elodin tools, validation, output bounding, and audit formatting."""

    def __init__(self, max_output_chars: int = 7500):
        self._tools: dict[str, ToolDef] = {}
        self.max_output_chars = max_output_chars

    def register(self, tool: ToolDef) -> None:
        self._tools[tool.name] = tool

    def names(self) -> list[str]:
        return sorted(self._tools.keys())

    def get(self, name: str) -> Optional[ToolDef]:
        return self._tools.get(name)

    def openai_schemas(
        self,
        allowlist: Optional[list[str]] = None,
        *,
        compact: bool = False,
    ) -> list[dict[str, Any]]:
        """Return deterministically sorted tool schemas (stable ordering preserves prompt cache!)."""
        selected = sorted(allowlist) if allowlist is not None else sorted(self._tools.keys())
        return [self._tools[n].to_openai_tool(compact=compact) for n in selected if n in self._tools]

    def mcp_schemas(self) -> list[dict[str, Any]]:
        return [self._tools[n].to_mcp_tool() for n in sorted(self._tools.keys())]

    def execute(self, name: str, raw_args: dict[str, Any]) -> tuple[dict[str, Any], str, float]:
        """Validate args, execute handler, scrub secrets, bound output, return (dict, llm_text, latency_ms)."""
        t0 = time.perf_counter()
        tool = self._tools.get(name)
        if tool is None:
            err = {
                "ok": False,
                "error": f"Unknown tool '{name}'. Available tools: {', '.join(self.names())}",
            }
            return err, json.dumps(err), (time.perf_counter() - t0) * 1000.0

        if "_raw_parse_error" in raw_args:
            err = {
                "ok": False,
                "error": f"Malformed JSON arguments for '{name}'. Retry with valid JSON object.",
            }
            return err, json.dumps(err), (time.perf_counter() - t0) * 1000.0

        coerced_args = _coerce_tool_args(name, raw_args, tool.input_model)
        try:
            validated = tool.input_model.model_validate(coerced_args)
        except ValidationError as exc:
            compact_errs = [
                {"loc": ".".join(str(x) for x in e["loc"]), "msg": e["msg"]}
                for e in exc.errors()[:6]
            ]
            valid_keys = sorted(tool.input_model.model_fields.keys())
            err_summary = "; ".join(f"{e['loc'] or 'args'}: {e['msg']}" for e in compact_errs[:3])
            err = {
                "ok": False,
                "error": f"Invalid arguments for '{name}' ({err_summary}). Valid keys: {valid_keys}",
                "validation_errors": compact_errs,
                "valid_keys": valid_keys,
                "hint": f"Use valid keys for `{name}`: {', '.join(valid_keys)}.",
            }
            return err, json.dumps(err), (time.perf_counter() - t0) * 1000.0

        try:
            res = tool.handler(validated)
            res = scrub_dict(res)  # type: ignore[assignment]
            if not isinstance(res, dict):
                res = {"ok": True, "result": res}
            res.setdefault("ok", True)
        except SafetyViolation as exc:
            res = {"ok": False, "error": exc.message, "safety_code": exc.code}
        except Exception as exc:
            res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

        latency_ms = (time.perf_counter() - t0) * 1000.0
        serialized = json.dumps(res, default=str)
        if len(serialized) > self.max_output_chars:
            serialized = (
                serialized[: self.max_output_chars]
                + f"\n... [BOUNDED: truncated {len(serialized) - self.max_output_chars} chars; query specific fields]"
            )
        if tool.untrusted_output:
            serialized = frame_untrusted_data(f"tool:{name}", serialized, max_chars=self.max_output_chars + 400)
        return res, serialized, latency_ms
