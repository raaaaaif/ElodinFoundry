"""Deterministic pre-flight AST + Elodin SDK validator, 2-tick dry JAX trace, error translator, and AST constants echo."""

from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from elodin_workbench.elodin_bridge.runner import ElodinRunner
from elodin_workbench.safety import check_python_code_safety


def diagnose_elodin_error(stderr_text: str) -> dict[str, str]:
    """Deterministic translator from raw Elodin v0.21.1 / JAX / Cranelift tracebacks to structured fixes."""
    text = (stderr_text or "").strip()
    if not text:
        return {
            "error_class": "unknown",
            "diagnosis": "No error output was captured from the simulation subprocess.",
            "suggested_fix": "Inspect the simulation script and retry with sim_validate(run_dry_trace=True).",
        }

    low = text.lower()

    # 1. Rust ECS panic (world.rs:258 / spatial value class used as component annotation)
    if (
        "world.rs:258" in low
        or ("panicked at" in low and ("world.rs" in low or "component" in low or "spatial" in low or "unwrap()" in low))
    ):
        return {
            "error_class": "ecs_component_annotation_panic",
            "diagnosis": (
                "Elodin Rust ECS panicked (commonly world.rs:258) because a spatial value class "
                "(el.SpatialTransform / el.SpatialMotion / el.SpatialForce / el.SpatialInertia) was used "
                "as a system annotation instead of an ECS component, or a queried component is missing."
            ),
            "suggested_fix": (
                "Annotate @el.map/@el.system parameters and return types with ECS component types "
                "(el.WorldPos, el.WorldVel, el.Force, el.Inertia) — NOT el.Spatial* value classes — "
                "and verify every queried component is spawned on the entity."
            ),
        }

    # 2. JAX tracer control flow (Python if/bool on traced array)
    if (
        "concretizationtypeerror" in low
        or "tracerboolconversionerror" in low
        or "attempted boolean conversion of traced array" in low
        or "abstract tracer value encountered" in low
    ):
        return {
            "error_class": "jax_tracer_control_flow",
            "diagnosis": "Python control flow (`if`/`while`/bool) was evaluated on a JAX traced array inside an Elodin system.",
            "suggested_fix": "Replace Python `if cond:` with `jnp.where(cond, val_true, val_false)` or `jax.lax.cond(cond, true_fn, false_fn, operand)`.",
        }

    # 3. SpatialForce wrong keyword argument (force= instead of linear=)
    if "spatialforce" in low and ("unexpected keyword argument 'force'" in low or "unexpected keyword argument" in low):
        return {
            "error_class": "spatial_force_kwargs",
            "diagnosis": "`el.SpatialForce` received an unsupported keyword argument (e.g., `force=`).",
            "suggested_fix": "Construct forces with `el.SpatialForce(linear=jnp.array([fx, fy, fz]), torque=jnp.array([tx, ty, tz]))`.",
        }

    # 4. SpatialTransform / SpatialMotion wrong keyword arguments
    if ("spatialtransform" in low or "spatialmotion" in low) and "unexpected keyword argument" in low:
        return {
            "error_class": "spatial_transform_or_motion_kwargs",
            "diagnosis": "`el.SpatialTransform` or `el.SpatialMotion` received an unsupported keyword argument (e.g., `position=`, `pos=`, `velocity=`, `vel=`).",
            "suggested_fix": "Use `linear=` and `angular=` (e.g., `el.SpatialTransform(linear=..., angular=...)`, `el.SpatialMotion(linear=..., angular=...)`).",
        }

    # 5. SpatialInertia triangle inequality violation
    if "triangle inequality" in low and "inertia" in low:
        return {
            "error_class": "spatial_inertia_triangle_inequality",
            "diagnosis": "`el.SpatialInertia` principal moments violate the rigid-body triangle inequality (I1 + I2 >= I3).",
            "suggested_fix": "Ensure principal moments of inertia satisfy I1 + I2 >= I3 for all permutations (e.g., `jnp.array([1.0, 2.5, 3.0])`).",
        }

    # 6. elodin.ui missing attribute (ui.cuboid -> ui.box)
    if "has no attribute 'cuboid'" in low or ("elodin.ui" in low and "has no attribute" in low):
        return {
            "error_class": "ui_schematic_attribute_error",
            "diagnosis": "Referenced an invalid `elodin.ui` primitive (e.g., `ui.cuboid` does not exist in Elodin v0.21.1).",
            "suggested_fix": "Use `ui.box(x, y, z, color=...)` instead of `ui.cuboid`, or `ui.sphere(radius=..., color=...)`.",
        }

    # 6b. Missing @el.map/@el.system return or parameter annotation ('_empty' has no attribute '__metadata__')
    if "_empty" in low and "__metadata__" in low:
        return {
            "error_class": "missing_elodin_system_annotation",
            "diagnosis": (
                "An `@el.map`, `@el.map_seq`, or `@el.system` function is missing a return type or parameter "
                "type annotation (`inspect._empty` has no `__metadata__`)."
            ),
            "suggested_fix": (
                "Annotate all parameters and return types on @el.map/@el.system with ECS component types "
                "(e.g. `def step(p: el.WorldPos, f: el.Force) -> el.Force:` or `-> tuple[CompA, CompB]`)."
            ),
        }

    # 6c. w.spawn(a, b, ...) varargs instead of list [a, b]
    if "spawn" in low and (
        "multiple values for argument 'name'" in low
        or "takes from 2 to 4 positional arguments" in low
    ):
        return {
            "error_class": "world_spawn_varargs",
            "diagnosis": "`w.spawn(...)` received multiple positional archetype arguments instead of a single list.",
            "suggested_fix": 'Wrap multiple archetypes in a list: `w.spawn([arch1, arch2], name="...")`.',
        }

    # 6d. Annotated component alias called directly as constructor / archetype
    if (
        "cannot instantiate" in low
        or "not callable" in low
        or "takes no arguments" in low
    ) and any(tok in low for tok in ("annotated", "component", "jaxlib", "array")):
        return {
            "error_class": "annotated_component_called_as_archetype",
            "diagnosis": "An `Annotated[..., el.Component(...)]` type alias was called directly as a constructor/archetype.",
            "suggested_fix": (
                "Do not call Annotated component aliases directly; wrap custom components inside "
                "`@el.dataclass class MyArch(el.Archetype):` and pass `[el.Body(...), MyArch()]` to `w.spawn(...)`."
            ),
        }

    # 7. ui.graph multiple values for argument 'name'
    if "multiple values for argument 'name'" in low or ("ui.graph" in low and "name" in low and "typeerror" in low):
        return {
            "error_class": "ui_graph_multiple_name",
            "diagnosis": "`ui.graph(...)` received multiple positional arguments that collided with keyword `name=`.",
            "suggested_fix": "Pass a single EQL string as the first argument: `ui.graph(\"entity.world_pos\", name=\"Position\")`.",
        }

    # 8. Shape / broadcasting mismatch or SpatialInertia shape error
    if (
        "incompatible shapes for broadcasting" in low
        or "cannot broadcast" in low
        or "shape mismatch" in low
        or "operand shapes" in low
        or ("spatialinertia" in low and ("shape" in low or "typeerror" in low or "valueerror" in low))
        or re.search(r"shapes?\s*\([0-9,\s]+\).*(not aligned|incompatible|mismatch|expected)", low)
    ):
        return {
            "error_class": "shape_or_broadcast_mismatch",
            "diagnosis": "Array shape or broadcasting mismatch in JAX math or `SpatialInertia` / spatial constructor.",
            "suggested_fix": (
                "Verify 3-vector `(3,)`, 6-vector `(6,)`, and scalar shapes; for inertia use "
                "`el.SpatialInertia(mass=m)` / `el.SpatialInertia.from_mass(m)` or "
                "`el.SpatialInertia(mass=m, inertia=jnp.array([Ix, Iy, Iz]))`."
            ),
        }

    # 9. Missing ELODIN_DB_PATH / db_path
    if "elodin_db_path" in low or ("db_path" in low and ("keyerror" in low or "typeerror" in low or "none" in low)):
        return {
            "error_class": "missing_db_path",
            "diagnosis": "Simulation failed resolving `ELODIN_DB_PATH` / `db_path`.",
            "suggested_fix": "Use `db_path=os.environ.get(\"ELODIN_DB_PATH\")` inside `w.run(...)` instead of hard-indexing `os.environ[\"ELODIN_DB_PATH\"]`.",
        }

    # 10. Port collision / gRPC bind error
    if "address already in use" in low or "failed to bind grpc server" in low:
        return {
            "error_class": "port_bind_collision",
            "diagnosis": "Elodin failed to bind one of its TCP/HTTP/gRPC ports (P, P+1, P+2) because the port was already in use.",
            "suggested_fix": "Retry the simulation run so the runner allocates a fresh 4-port block (P..P+3).",
        }

    # 11. Headless timeout / interactive mode / missing max_ticks
    if "[timeout" in low or "interactive" in low or "max_ticks" in low:
        return {
            "error_class": "headless_timeout_or_interactive",
            "diagnosis": "Simulation timed out or blocked waiting for interactive editor input.",
            "suggested_fix": "Set `interactive=False` and an explicit finite `max_ticks=...` in `w.run(...)`, and verify tick budget / timestep.",
        }

    # 11. PEP 563 ForwardRef / Quaternion.conjugate traps in Elodin v0.21.1
    if "forwardref" in low and "__metadata__" in low:
        return {
            "error_class": "future_annotations_forwardref",
            "diagnosis": "`from __future__ import annotations` turns @el.map/@el.system type hints into ForwardRef strings, breaking Elodin metadata resolution.",
            "suggested_fix": "Remove `from __future__ import annotations` from the Elodin simulation script.",
        }
    if "quaternion" in low and ("conjugate" in low or "conj" in low):
        return {
            "error_class": "quaternion_api_mismatch",
            "diagnosis": "`el.Quaternion` in Elodin v0.21.1 does not have `.conjugate()` or `.conj()`.",
            "suggested_fix": "Use `q.inverse()` instead of `q.conjugate()`.",
        }

    # 11c. GraphQuery.edge_fold fold_fn arity or missing argument
    if "edge_fold" in low or ("fold_fn" in low and ("missing" in low or "positional argument" in low)):
        return {
            "error_class": "graph_query_edge_fold_signature",
            "diagnosis": "`GraphQuery.edge_fold` or its `fold_fn` signature does not match the queried components.",
            "suggested_fix": (
                "Call `graph.edge_fold(q_left, q_right, el.Force, el.SpatialForce(), fold_fn)` with positional args, "
                "and match `fold_fn(acc, *left_comps, *right_comps)` arity: 3 args `(acc, pos_a, pos_b)` for `Query[el.WorldPos]` "
                "or 5 args `(acc, pos_a, in_a, pos_b, in_b)` for `Query[el.WorldPos, el.Inertia]`."
            ),
        }

    # 12. Python syntax / import errors
    if "syntaxerror" in low or "indentationerror" in low:
        return {
            "error_class": "python_syntax_error",
            "diagnosis": "Python syntax or indentation error in simulation file.",
            "suggested_fix": "Fix the Python syntax error at the line indicated in the traceback.",
        }
    if "modulenotfounderror" in low or "importerror" in low:
        return {
            "error_class": "import_error",
            "diagnosis": "Python import failed for an unavailable module or symbol.",
            "suggested_fix": "Use only installed Elodin/JAX/NumPy/stdlib APIs; call `skill_retrieve` to check exact Elodin v0.21.1 symbols.",
        }

    # Generic fallback: surface concise final error line
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    tail_line = lines[-1] if lines else text[:200]
    for ln in reversed(lines):
        if re.match(r"^[A-Za-z_][A-Za-z0-9_.]*(Error|Exception|Panic):", ln):
            tail_line = ln
            break
    return {
        "error_class": "runtime_error",
        "diagnosis": tail_line[:300],
        "suggested_fix": "Inspect the traceback above and call `skill_retrieve` if this involves an unfamiliar Elodin v0.21.1 SDK API.",
    }


def _ast_eval_const(node: ast.AST, env: dict[str, Any]) -> tuple[bool, Any]:
    """Pure-AST evaluator for top-level numeric/bool/vector simulation constants (zero exec/eval)."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            return True, node.value
        if isinstance(node.value, (int, float)):
            if math.isfinite(float(node.value)):
                return True, node.value
        return False, None

    if isinstance(node, ast.Name):
        if node.id in env:
            return True, env[node.id]
        return False, None

    if isinstance(node, ast.Attribute):
        if isinstance(node.value, ast.Name) and node.value.id in ("math", "np", "jnp") and node.attr == "pi":
            return True, math.pi
        return False, None

    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        ok, val = _ast_eval_const(node.operand, env)
        if ok and isinstance(val, (int, float)) and not isinstance(val, bool):
            return True, (-val if isinstance(node.op, ast.USub) else +val)
        return False, None

    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Pow)):
        ok_l, lval = _ast_eval_const(node.left, env)
        ok_r, rval = _ast_eval_const(node.right, env)
        if (
            ok_l
            and ok_r
            and isinstance(lval, (int, float))
            and isinstance(rval, (int, float))
            and not isinstance(lval, bool)
            and not isinstance(rval, bool)
        ):
            try:
                if isinstance(node.op, ast.Add):
                    res = lval + rval
                elif isinstance(node.op, ast.Sub):
                    res = lval - rval
                elif isinstance(node.op, ast.Mult):
                    res = lval * rval
                elif isinstance(node.op, ast.Div):
                    if rval == 0:
                        return False, None
                    res = lval / rval
                elif isinstance(node.op, ast.FloorDiv):
                    if rval == 0:
                        return False, None
                    res = lval // rval
                else:
                    if abs(float(rval)) > 30:
                        return False, None
                    res = lval ** rval
                if math.isfinite(float(res)):
                    return True, res
            except Exception:
                return False, None
        return False, None

    if isinstance(node, (ast.List, ast.Tuple)):
        if 1 <= len(node.elts) <= 8:
            items: list[Any] = []
            for elt in node.elts:
                ok, v = _ast_eval_const(elt, env)
                if not ok or isinstance(v, bool) or not isinstance(v, (int, float)):
                    return False, None
                items.append(v)
            return True, items
        return False, None

    if isinstance(node, ast.Subscript):
        if isinstance(node.value, ast.Name) and isinstance(env.get(node.value.id), dict):
            key_node = node.slice
            if isinstance(key_node, ast.Constant) and isinstance(key_node.value, str):
                d = env[node.value.id]
                if key_node.value in d:
                    return True, d[key_node.value]
        return False, None

    if isinstance(node, ast.Call):
        fn_name = ""
        if isinstance(node.func, ast.Name):
            fn_name = node.func.id
        elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
            fn_name = f"{node.func.value.id}.{node.func.attr}"

        if len(node.args) == 1 and not node.keywords:
            ok, arg_v = _ast_eval_const(node.args[0], env)
            if not ok:
                return False, None
            if fn_name == "float" and isinstance(arg_v, (int, float)):
                return True, float(arg_v)
            if fn_name == "int" and isinstance(arg_v, (int, float)):
                return True, int(arg_v)
            if fn_name == "bool":
                return True, bool(arg_v)
            if fn_name == "round" and isinstance(arg_v, (int, float)):
                return True, round(arg_v)
            if fn_name == "abs" and isinstance(arg_v, (int, float)):
                return True, abs(arg_v)
            if fn_name in ("math.radians", "np.deg2rad", "jnp.deg2rad") and isinstance(arg_v, (int, float)):
                return True, round(math.radians(float(arg_v)), 6)
            if fn_name in ("math.sqrt", "np.sqrt", "jnp.sqrt") and isinstance(arg_v, (int, float)) and float(arg_v) >= 0:
                return True, round(math.sqrt(float(arg_v)), 6)
            if fn_name in ("jnp.array", "np.array") and isinstance(arg_v, list):
                return True, arg_v
            if fn_name in ("jnp.float64", "jnp.float32") and isinstance(arg_v, (int, float)):
                return True, float(arg_v)

        if fn_name in ("jnp.zeros", "np.zeros") and len(node.args) == 1:
            ok, n = _ast_eval_const(node.args[0], env)
            if ok and isinstance(n, int) and 1 <= n <= 6:
                return True, [0.0] * n

    return False, None


def _format_const_value(val: Any) -> Any:
    if isinstance(val, bool):
        return val
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        return round(val, 8) if abs(val) < 1e8 and abs(val) > 1e-4 else val
    if isinstance(val, list):
        return [_format_const_value(v) for v in val]
    return val


def extract_module_constants(sim_path: Path, max_entries: int = 20) -> dict[str, Any]:
    """Safely parse top-level numeric/vector constants from a simulation Python file via AST."""
    path = Path(sim_path)
    if not path.exists():
        return {}
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except Exception:
        return {}

    env: dict[str, Any] = {}
    constants: dict[str, Any] = {}
    params_dict: dict[str, Any] = {}

    for stmt in tree.body:
        name: Optional[str] = None
        val_node: Optional[ast.AST] = None
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            name = stmt.targets[0].id
            val_node = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
            name = stmt.target.id
            val_node = stmt.value
        if not name or val_node is None or name.startswith("_"):
            continue

        # Capture top-level PARAMS = {...} dict literal so float(PARAMS["mass"]) resolves cleanly!
        if isinstance(val_node, ast.Dict):
            parsed_dict: dict[str, Any] = {}
            for k_node, v_node in zip(val_node.keys, val_node.values):
                if isinstance(k_node, ast.Constant) and isinstance(k_node.value, str):
                    ok_v, v_eval = _ast_eval_const(v_node, env)
                    if ok_v:
                        parsed_dict[k_node.value] = v_eval
            if parsed_dict:
                env[name] = parsed_dict
                if name.upper() == "PARAMS":
                    params_dict = parsed_dict
            continue

        ok, evaluated = _ast_eval_const(val_node, env)
        if ok:
            env[name] = evaluated
            if len(constants) < max_entries:
                constants[name] = _format_const_value(evaluated)

    # Also echo PARAMS keys that weren't already exposed as top-level constants (e.g., v0_x, z0, duration_s)
    existing_lower = {k.lower() for k in constants}
    for pk, pv in params_dict.items():
        if len(constants) >= max_entries:
            break
        if pk.lower() not in existing_lower:
            constants[pk] = _format_const_value(pv)
            existing_lower.add(pk.lower())

    return constants


@dataclass
class ValidationIssue:
    severity: str  # "error" | "warning"
    code: str
    message: str
    line: Optional[int] = None
    hint: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
            "line": self.line,
            "hint": self.hint,
        }


@dataclass
class ValidationReport:
    valid: bool
    sim_path: str
    errors: list[ValidationIssue] = field(default_factory=list)
    warnings: list[ValidationIssue] = field(default_factory=list)
    schema: Optional[dict[str, Any]] = None
    dry_trace_passed: Optional[bool] = None
    diagnosis: Optional[dict[str, str]] = None
    constants_echo: dict[str, Any] = field(default_factory=dict)
    ontology: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "valid": self.valid,
            "sim_path": self.sim_path,
            "errors": [e.to_dict() for e in self.errors],
            "warnings": [w.to_dict() for w in self.warnings],
            "entity_count": len((self.schema or {}).get("entities", [])),
            "component_count": (self.schema or {}).get("total_components", 0),
            "entities": (self.schema or {}).get("entities", []),
        }
        if self.dry_trace_passed is not None:
            out["dry_trace_passed"] = self.dry_trace_passed
        if self.diagnosis:
            out["diagnosis"] = self.diagnosis
        if self.constants_echo:
            out["constants_echo"] = self.constants_echo
        if self.ontology is not None:
            from elodin_workbench.ontology import compact_ontology_summary

            out["ontology"] = compact_ontology_summary(self.ontology)
        return out


def validate_simulation_file(
    sim_path: Path,
    *,
    runner: Optional[ElodinRunner] = None,
    run_dry_components: bool = True,
    run_dry_trace: bool = False,
) -> ValidationReport:
    """Validate an Elodin simulation Python file BEFORE running expensive ticks."""
    sim_path = Path(sim_path).resolve()
    errors: list[ValidationIssue] = []
    warnings: list[ValidationIssue] = []

    if not sim_path.exists():
        errors.append(ValidationIssue("error", "file_missing", f"Simulation file not found: {sim_path}"))
        return ValidationReport(valid=False, sim_path=str(sim_path), errors=errors)

    code = sim_path.read_text(encoding="utf-8")

    # 1. Safety policy checks
    for msg in check_python_code_safety(code):
        errors.append(ValidationIssue("error", "safety_violation", msg))

    # 2. Syntax check via Python AST
    tree = None
    try:
        tree = ast.parse(code, filename=str(sim_path))
    except SyntaxError as exc:
        src_lines = code.splitlines()
        err_ln = exc.lineno or 1
        lo = max(1, err_ln - 4)
        hi = min(len(src_lines), err_ln + 4)
        ctx_snip = "\n".join(
            f"{'>' if i == err_ln else ' '} {i:3d}: {src_lines[i - 1]}"
            for i in range(lo, hi + 1)
        )
        errors.append(
            ValidationIssue(
                "error",
                "syntax_error",
                f"Python SyntaxError at line {err_ln}: {exc.msg}\n{ctx_snip}",
                line=exc.lineno,
                hint="Fix the exact indentation/syntax shown above in-place with `patch_replace` or a clean `write_file`; do NOT fall back to an incompatible template.",
            )
        )
        return ValidationReport(valid=False, sim_path=str(sim_path), errors=errors)

    # 3. Elodin SDK static invariants & cheap-model pitfall checks
    has_elodin_import = False
    has_world_run = False
    has_six_dof = False
    has_interactive_false = False
    has_max_ticks = False

    # Collect top-level / module-wide `Alias = Annotated[..., el.Component(...)]` names
    annotated_component_aliases: set[str] = set()
    for stmt in ast.walk(tree):
        alias_name: Optional[str] = None
        val_expr: Optional[ast.AST] = None
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            alias_name = stmt.targets[0].id
            val_expr = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
            alias_name = stmt.target.id
            val_expr = stmt.value
        if alias_name and isinstance(val_expr, ast.Subscript):
            base_ok = (
                (isinstance(val_expr.value, ast.Name) and val_expr.value.id == "Annotated")
                or (isinstance(val_expr.value, ast.Attribute) and val_expr.value.attr == "Annotated")
            )
            if base_ok:
                elts = val_expr.slice.elts if isinstance(val_expr.slice, ast.Tuple) else [val_expr.slice]
                for elt in elts[1:]:
                    if isinstance(elt, ast.Call) and (
                        (isinstance(elt.func, ast.Name) and elt.func.id == "Component")
                        or (isinstance(elt.func, ast.Attribute) and elt.func.attr == "Component")
                    ):
                        annotated_component_aliases.add(alias_name)
                        break

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "elodin" or alias.name.startswith("elodin."):
                    has_elodin_import = True
        elif isinstance(node, ast.ImportFrom):
            if node.module == "__future__" and any(a.name == "annotations" for a in node.names):
                errors.append(
                    ValidationIssue(
                        "error",
                        "future_annotations_incompatible",
                        "`from __future__ import annotations` breaks Elodin @el.map/@el.system component type resolution (ForwardRef has no __metadata__).",
                        line=getattr(node, "lineno", None),
                        hint="Remove `from __future__ import annotations` from Elodin simulation scripts.",
                    )
                )
            if node.module and (node.module == "elodin" or node.module.startswith("elodin.")):
                has_elodin_import = True
        elif isinstance(node, ast.ClassDef):
            is_archetype_sub = any(
                (isinstance(b, ast.Name) and b.id == "Archetype")
                or (isinstance(b, ast.Attribute) and b.attr == "Archetype")
                for b in node.bases
            )
            if is_archetype_sub:
                has_dc = False
                for dec in node.decorator_list:
                    dec_target = dec.func if isinstance(dec, ast.Call) else dec
                    if (isinstance(dec_target, ast.Name) and dec_target.id == "dataclass") or (
                        isinstance(dec_target, ast.Attribute) and dec_target.attr == "dataclass"
                    ):
                        has_dc = True
                        break
                if not has_dc:
                    errors.append(
                        ValidationIssue(
                            "error",
                            "archetype_missing_dataclass",
                            f"Custom `el.Archetype` subclass `{node.name}` is missing `@el.dataclass` decorator.",
                            line=getattr(node, "lineno", None),
                            hint="Decorate custom el.Archetype subclasses with @el.dataclass",
                        )
                    )
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                if node.func.attr == "spawn":
                    kw_names = {kw.arg for kw in node.keywords if kw.arg}
                    # Rule: w.spawn(a, b, ...) varargs (allow valid 2-arg positional `w.spawn(arch, "name")`)
                    is_two_arg_str_name = (
                        len(node.args) == 2
                        and "name" not in kw_names
                        and isinstance(node.args[1], ast.Constant)
                        and isinstance(node.args[1].value, str)
                    )
                    if len(node.args) > 1 and not is_two_arg_str_name:
                        errors.append(
                            ValidationIssue(
                                "error",
                                "world_spawn_varargs",
                                f"`w.spawn(...)` received {len(node.args)} positional arguments; Elodin expects a single archetype or a list of archetypes.",
                                line=getattr(node, "lineno", None),
                                hint='Wrap multiple archetypes in a list: w.spawn([el.Body(...), MyArchetype()], name="...")',
                            )
                        )
                    # Rule: Annotated[..., el.Component(...)] alias called directly inside w.spawn(...)
                    if annotated_component_aliases:
                        spawn_items: list[ast.AST] = []
                        for arg in node.args:
                            if isinstance(arg, (ast.List, ast.Tuple)):
                                spawn_items.extend(arg.elts)
                            else:
                                spawn_items.append(arg)
                        for item in spawn_items:
                            if isinstance(item, ast.Call) and isinstance(item.func, ast.Name) and item.func.id in annotated_component_aliases:
                                errors.append(
                                    ValidationIssue(
                                        "error",
                                        "annotated_component_called_as_archetype",
                                        f"`{item.func.id}(...)` is an `Annotated[..., el.Component(...)]` type alias, not an instantiable Archetype.",
                                        line=getattr(item, "lineno", getattr(node, "lineno", None)),
                                        hint="Do not call Annotated component aliases inside w.spawn(); bundle custom components inside an @el.dataclass class MyArch(el.Archetype): and pass [el.Body(...), MyArch()]",
                                    )
                                )
                elif node.func.attr == "run":
                    if isinstance(node.func.value, ast.Name) and node.func.value.id in ("el", "elodin"):
                        errors.append(
                            ValidationIssue(
                                "error",
                                "invalid_module_run_call",
                                f"`{node.func.value.id}.run(...)` does not exist in Elodin v0.21.1; call `.run(...)` on your `el.World()` instance.",
                                line=getattr(node, "lineno", None),
                                hint="Use `w.run(sys, simulation_rate=..., max_ticks=..., interactive=False, db_path=os.environ.get('ELODIN_DB_PATH'))` on your `w = el.World()` instance.",
                            )
                        )
                    has_world_run = True
                    kw_names = {kw.arg for kw in node.keywords if kw.arg}
                    if "max_ticks" in kw_names:
                        has_max_ticks = True
                    elif kw_names & {"steps", "ticks", "n_ticks", "num_ticks"}:
                        bad_kw = sorted(kw_names & {"steps", "ticks", "n_ticks", "num_ticks"})[0]
                        errors.append(
                            ValidationIssue(
                                "error",
                                "world_run_invalid_kwarg",
                                f"`World.run()` does not accept `{bad_kw}=` in Elodin v0.21.1; use `max_ticks=`.",
                                line=getattr(node, "lineno", None),
                                hint=f"Replace `{bad_kw}=...` with `max_ticks=...` in `w.run(...)`.",
                            )
                        )
                    for kw in node.keywords:
                        if kw.arg == "interactive" and isinstance(kw.value, ast.Constant) and kw.value.value is False:
                            has_interactive_false = True
                elif node.func.attr == "six_dof":
                    has_six_dof = True
                elif node.func.attr == "SpatialForce":
                    kw_names = {kw.arg for kw in node.keywords if kw.arg}
                    if "force" in kw_names and "linear" not in kw_names:
                        errors.append(
                            ValidationIssue(
                                "error",
                                "spatial_force_kwarg",
                                "SpatialForce(force=...) raises TypeError in Elodin v0.21.1; use linear= and torque=.",
                                line=getattr(node, "lineno", None),
                                hint="Use el.SpatialForce(linear=jnp.array([...])) or el.SpatialForce(torque=..., linear=...).",
                            )
                        )
                elif node.func.attr == "SpatialTransform":
                    kw_names = {kw.arg for kw in node.keywords if kw.arg}
                    if "position" in kw_names or "pos" in kw_names:
                        errors.append(
                            ValidationIssue(
                                "error",
                                "invalid_spatial_transform_kwarg",
                                "SpatialTransform takes `linear=` and `angular=`, NOT `position=` or `pos=`.",
                                line=getattr(node, "lineno", None),
                                hint="Replace with el.SpatialTransform(linear=jnp.array([x, y, z])).",
                            )
                        )
                elif node.func.attr == "SpatialMotion":
                    kw_names = {kw.arg for kw in node.keywords if kw.arg}
                    if "velocity" in kw_names or "vel" in kw_names:
                        errors.append(
                            ValidationIssue(
                                "error",
                                "invalid_spatial_motion_kwarg",
                                "SpatialMotion takes `linear=` and `angular=`, NOT `velocity=` or `vel=`.",
                                line=getattr(node, "lineno", None),
                                hint="Replace with el.SpatialMotion(linear=jnp.array([vx, vy, vz])).",
                            )
                        )

    # Check for classic JAX & Elodin ECS annotation pitfalls inside @el.map / @el.system functions
    value_to_component = {
        "SpatialTransform": "el.WorldPos",
        "SpatialMotion": "el.WorldVel",
        "SpatialForce": "el.Force",
        "SpatialInertia": "el.Inertia",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            decs = [ast.unparse(d) for d in node.decorator_list]
            if any(any(tag in d for tag in ("el.map", "el.system", "map_seq")) for d in decs):
                # Catch missing return or parameter annotations on @el.map / @el.map_seq / @el.system
                all_sys_args = list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs)
                missing_params = [a.arg for a in all_sys_args if a.arg not in ("self", "cls") and a.annotation is None]
                if node.returns is None or missing_params:
                    parts: list[str] = []
                    if node.returns is None:
                        parts.append("return type annotation")
                    if missing_params:
                        parts.append(f"parameter annotation(s) for {missing_params}")
                    errors.append(
                        ValidationIssue(
                            "error",
                            "missing_elodin_system_annotation",
                            f"Elodin system `{node.name}` is missing {' and '.join(parts)}.",
                            line=getattr(node, "lineno", None),
                            hint="Annotate all parameters and return types on @el.map/@el.system with ECS component types (e.g. -> el.Force or -> tuple[CompA, CompB])",
                        )
                    )
                # Catch spatial value types used as ECS component annotations (causes Rust panic in world.rs:258!)
                ann_nodes = [a.annotation for a in all_sys_args if a.annotation is not None]
                if node.returns is not None:
                    ann_nodes.append(node.returns)
                for ann in ann_nodes:
                    ann_src = ast.unparse(ann)
                    for bad_cls, good_comp in value_to_component.items():
                        if re.search(rf"\b{bad_cls}\b", ann_src):
                            errors.append(
                                ValidationIssue(
                                    "error",
                                    "spatial_value_as_component_annotation",
                                    f"System `{node.name}` annotates `{ann_src}`, which is a spatial value class, NOT an ECS Component (panics Rust at runtime).",
                                    line=getattr(ann, "lineno", node.lineno),
                                    hint=f"Replace `{bad_cls}` in the system signature with `{good_comp}` (still construct return values with `el.{bad_cls}(...)`).",
                                )
                            )
                for sub in ast.walk(node):
                    if isinstance(sub, ast.If):
                        # Only warn if the condition references array/pos/vel/linalg rather than constants
                        cond_src = ast.unparse(sub.test)
                        if any(tok in cond_src for tok in ("linear()", "angular()", "norm(", "pos", "vel", "[", ">", "<")):
                            warnings.append(
                                ValidationIssue(
                                    "warning",
                                    "jax_tracer_if",
                                    f"Python `if {cond_src}` inside traced system `{node.name}` may fail JAX/Cranelift tracing.",
                                    line=getattr(sub, "lineno", None),
                                    hint="Use `jnp.where(cond, a, b)` or `jax.lax.cond(cond, true_fn, false_fn, operand)` instead.",
                                )
                            )
                    if isinstance(sub, ast.Subscript) and isinstance(getattr(sub, "ctx", None), ast.Store):
                        errors.append(
                            ValidationIssue(
                                "error",
                                "jax_inplace_mutation",
                                f"In-place array assignment inside JAX system `{node.name}` is invalid.",
                                line=getattr(sub, "lineno", None),
                                hint="Use functional JAX updates: `arr = arr.at[idx].set(val)`.",
                            )
                        )

    # Check for raw norm division without epsilon guard
    if re.search(r"/\s*la\.norm\(|/\s*jnp\.linalg\.norm\(", code) and "1e-" not in code and "maximum(" not in code:
        warnings.append(
            ValidationIssue(
                "warning",
                "unguarded_norm_division",
                "Division by vector norm without zero-guard may produce NaN when vector is zero.",
                hint="Guard with `jnp.maximum(jnp.linalg.norm(v), 1e-12)`.",
            )
        )

    if not has_elodin_import:
        errors.append(ValidationIssue("error", "missing_elodin_import", "File does not import `elodin`."))
    if has_world_run:
        # Detect w.run(...) trapped inside an uncalled function (causes empty `components` output!)
        def _has_run_call(stmt: ast.AST) -> bool:
            return any(
                isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "run"
                for n in ast.walk(stmt)
            )
        top_level_calls_run = False
        top_level_called_names: set[str] = set()
        run_func_names: set[str] = set()
        for stmt in tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if _has_run_call(stmt):
                    run_func_names.add(stmt.name)
            elif isinstance(stmt, ast.ClassDef):
                continue
            else:
                if _has_run_call(stmt):
                    top_level_calls_run = True
                for sub in ast.walk(stmt):
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
                        top_level_called_names.add(sub.func.id)
        if not top_level_calls_run and run_func_names and not (run_func_names & top_level_called_names):
            fn_list = ", ".join(sorted(run_func_names))
            errors.append(
                ValidationIssue(
                    "error",
                    "uncalled_world_run_entrypoint",
                    f"`w.run(...)` is only inside function(s) `{fn_list}` which are never called at module level.",
                    hint=f"Call `{sorted(run_func_names)[0]}()` at module top level or inside `if __name__ == '__main__':`.",
                )
            )
    if not has_world_run:
        warnings.append(
            ValidationIssue(
                "warning",
                "missing_world_run",
                "No `.run(...)` call found; ensure this script is an executable entrypoint (not just a helper module).",
            )
        )
    if has_world_run and not has_max_ticks:
        warnings.append(
            ValidationIssue(
                "warning",
                "missing_max_ticks",
                "No explicit `max_ticks=` in `w.run(...)`; workbench runner will enforce a default tick cap.",
            )
        )
    if has_world_run and not has_interactive_false:
        warnings.append(
            ValidationIssue(
                "warning",
                "missing_interactive_false",
                "Set `interactive=False` in `w.run(...)` for clean headless termination.",
            )
        )
    if not has_six_dof and "WorldPos" in code and "Force" in code:
        warnings.append(
            ValidationIssue(
                "warning",
                "missing_six_dof",
                "Simulation references `Force` and `WorldPos` without `el.six_dof(...)`.",
                hint="Compose effectors with `el.six_dof(sys=effectors, integrator=el.Integrator.Rk4)`.",
            )
        )

    constants_echo = extract_module_constants(sim_path)

    # Compile deterministic physical ontology and surface non-fatal structural hazard warnings
    ontology: Optional[dict[str, Any]] = None
    try:
        from elodin_workbench.ontology import compile_simulation_ontology

        ontology = compile_simulation_ontology(sim_path)
        audits = ontology.get("structural_audits") or {}
        if audits.get("edge_fold_ordering_hazard"):
            warnings.append(
                ValidationIssue(
                    "warning",
                    "edge_fold_overwrite_order",
                    str(audits.get("edge_fold_ordering_detail") or "GraphQuery edge_fold runs after another Force writer inside el.six_dof(sys=...)."),
                    hint="Place GraphQuery.edge_fold(..., el.Force, ...) systems FIRST in el.six_dof(sys=graph_force | other_forces).",
                )
            )
        unspawned = audits.get("unspawned_custom_components") or []
        if unspawned:
            warnings.append(
                ValidationIssue(
                    "warning",
                    "unspawned_custom_component",
                    f"System(s) read custom component(s) {unspawned} that do not appear in any spawned archetype or el.Body.",
                    hint="Declare these component fields on an @el.dataclass el.Archetype subclass and pass it to w.spawn([...]).",
                )
            )
        six_dof_inner: set[str] = set()
        for call_n in ast.walk(tree):
            if isinstance(call_n, ast.Call) and isinstance(call_n.func, ast.Attribute) and call_n.func.attr == "six_dof":
                for kw in call_n.keywords:
                    if kw.arg == "sys":
                        for sub_n in ast.walk(kw.value):
                            if isinstance(sub_n, ast.Name):
                                six_dof_inner.add(sub_n.id)
                if call_n.args:
                    for sub_n in ast.walk(call_n.args[0]):
                        if isinstance(sub_n, ast.Name):
                            six_dof_inner.add(sub_n.id)
        # Also resolve simple helper variables passed into el.six_dof(sys=effectors)
        var_exprs: dict[str, ast.AST] = {}
        for stmt_n in ast.walk(tree):
            if isinstance(stmt_n, ast.Assign) and len(stmt_n.targets) == 1 and isinstance(stmt_n.targets[0], ast.Name):
                var_exprs[stmt_n.targets[0].id] = stmt_n.value
        expanded = set(six_dof_inner)
        for _ in range(3):
            added: set[str] = set()
            for nm in list(expanded):
                expr_n = var_exprs.get(nm)
                if expr_n is not None:
                    for sub_n in ast.walk(expr_n):
                        if isinstance(sub_n, ast.Name):
                            added.add(sub_n.id)
            if not (added - expanded):
                break
            expanded |= added
        six_dof_inner = expanded

        pipeline_names = set(ontology.get("pipeline_order") or [])
        for sys_info in ontology.get("systems") or []:
            sname = str(sys_info.get("name") or "")
            writes = list(sys_info.get("writes") or [])
            writes_force = any(w == "Force" or w.endswith(".Force") for w in writes)
            if sname in six_dof_inner:
                non_force = [w for w in writes if not (w == "Force" or w.endswith(".Force"))]
                if non_force:
                    warnings.append(
                        ValidationIssue(
                            "warning",
                            "state_update_inside_six_dof",
                            f"System `{sname}` is inside `el.six_dof(sys=...)` (evaluated 4x/tick by RK4) while writing non-Force state ({', '.join(non_force[:4])}).",
                            hint=f"Move discrete state/fuel/filter updates BEFORE `six_dof`: `state_update | el.six_dof(sys=forces)`.",
                        )
                    )
            elif has_six_dof and writes_force and (not pipeline_names or sname in pipeline_names):
                errors.append(
                    ValidationIssue(
                        "error",
                        "force_written_outside_six_dof",
                        f"System `{sname}` writes `el.Force` OUTSIDE `el.six_dof(sys=...)`; `el.six_dof` clears `el.Force` to zero before integrating, silently discarding these forces!",
                        hint=(
                            f"Move `{sname}` INSIDE `el.six_dof(sys=...)` if it only computes forces, OR split discrete state/command updates "
                            "before `six_dof` (`guidance | el.six_dof(sys=apply_thrust | gravity)`)."
                        ),
                    )
                )
    except Exception:
        ontology = None

    schema = None
    dry_trace_passed: Optional[bool] = None
    diagnosis: Optional[dict[str, str]] = None

    if not errors and run_dry_components and runner is not None and has_world_run:
        schema_res = runner.inspect_components_schema(sim_path)
        if not schema_res.get("ok"):
            raw_err = str(schema_res.get("error") or "")
            diagnosis = diagnose_elodin_error(raw_err)
            errors.append(
                ValidationIssue(
                    "error",
                    "dry_build_failed",
                    f"Dry schema check (`python sim.py components`) failed ({diagnosis['error_class']}): {diagnosis['diagnosis']}",
                    hint=diagnosis["suggested_fix"],
                )
            )
        else:
            schema = schema_res

    if not errors and run_dry_trace and runner is not None and has_world_run:
        trace_res = runner.dry_trace_simulation(sim_path, max_ticks=2, timeout=25)
        if not trace_res.success:
            dry_trace_passed = False
            raw_err = "\n".join(part for part in (trace_res.stderr_tail, trace_res.error) if part)
            diagnosis = diagnose_elodin_error(raw_err)
            errors.append(
                ValidationIssue(
                    "error",
                    "dry_trace_failed",
                    f"2-tick JAX/Cranelift dry-run trace failed ({diagnosis['error_class']}): {diagnosis['diagnosis']}",
                    hint=diagnosis["suggested_fix"],
                )
            )
        else:
            dry_trace_passed = True

    return ValidationReport(
        valid=len(errors) == 0,
        sim_path=str(sim_path),
        errors=errors,
        warnings=warnings,
        schema=schema,
        dry_trace_passed=dry_trace_passed,
        diagnosis=diagnosis,
        constants_echo=constants_echo,
        ontology=ontology,
    )
