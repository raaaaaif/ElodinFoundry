"""Deterministic Physical Simulation Auto-Ontology Compiler for Elodin v0.21.1.

Pure AST + optional DB schema static analysis (ZERO code execution, ZERO network/LLM).
Compiles any Elodin Python simulation script into a machine-readable physical ontology:
- Spawned entities, archetypes, initial state vectors, mass & inertia
- Declared ECS components & archetypes
- Causal ECS dataflow graph (systems: reads -> writes, GraphQuery/edge_fold detection)
- Left-to-right system pipeline order & six_dof effector ordering
- Physical scale & inferred physical regimes
- Structural audits (sensor/controller isolation proof, unspawned custom components,
  GraphQuery edge_fold force-ordering hazard, dynamic inertia / variable-mass detection)
- Tunable module parameters & recommended verification checks
"""

from __future__ import annotations

import ast
import json
import math
import re
from pathlib import Path
from typing import Any, Optional


_BUILTIN_BODY_COMPONENTS = {
    "el.WorldPos",
    "WorldPos",
    "el.WorldVel",
    "WorldVel",
    "el.Force",
    "Force",
    "el.Inertia",
    "Inertia",
    "el.Accel",
    "Accel",
    "el.Seed",
    "Seed",
    "el.SimulationTick",
    "SimulationTick",
}

_ESTIMATE_PATTERNS = (
    "est_",
    "_est",
    "estimat",
    "kalman",
    "ekf",
    "ukf",
    "filter",
    "x_hat",
    "p_hat",
    "v_hat",
    "pos_hat",
    "vel_hat",
    "state_hat",
    "belief",
    "cov",
)

_MEASUREMENT_PATTERNS = (
    "noisy",
    "meas",
    "sensor",
    "obs",
    "gps",
    "imu",
    "radar",
    "lidar",
    "altimeter",
    "sonar",
    "baro",
    "raw_pos",
    "raw_vel",
)

_COMMAND_PATTERNS = (
    "cmd",
    "ctrl",
    "control",
    "thrust",
    "torque",
    "throttle",
    "actuator",
    "motor",
    "rotor",
    "steer",
    "u_cmd",
)

_ENV_FORCE_NAME_PATTERNS = (
    "grav",
    "drag",
    "aero",
    "wind",
    "disturb",
    "env",
    "friction",
    "contact",
    "ground",
    "buoy",
    "coriolis",
    "j2",
    "srp",
    "magnetic",
    "zero_force",
    "torque_free",
    "spring",
    "damper",
)

_CONTROL_SYSTEM_NAME_PATTERNS = (
    "ctrl",
    "control",
    "gnc",
    "pid",
    "pd_",
    "_pd",
    "lqr",
    "guidance",
    "thrust",
    "actuator",
    "motor",
    "rotor",
    "torque",
    "steer",
    "hover",
    "pilot",
    "autopilot",
    "feedback",
    "detumble",
    "attitude",
    "lander_cmd",
)


def _eval_numeric_ast(node: ast.AST, env: dict[str, Any]) -> tuple[bool, Any]:
    """Pure-AST evaluator for numeric/bool/vector/string expressions (zero exec/eval)."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (bool, str)):
            return True, node.value
        if isinstance(node.value, (int, float)) and math.isfinite(float(node.value)):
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
        ok, val = _eval_numeric_ast(node.operand, env)
        if ok and isinstance(val, (int, float)) and not isinstance(val, bool):
            return True, (-val if isinstance(node.op, ast.USub) else +val)
        return False, None

    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Pow)):
        ok_l, lval = _eval_numeric_ast(node.left, env)
        ok_r, rval = _eval_numeric_ast(node.right, env)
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
                ok, v = _eval_numeric_ast(elt, env)
                if not ok or isinstance(v, (bool, str)) or not isinstance(v, (int, float)):
                    return False, None
                items.append(float(v))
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

        if len(node.args) == 1:
            ok, arg_v = _eval_numeric_ast(node.args[0], env)
            if ok:
                if fn_name in ("float", "jnp.float64", "jnp.float32", "np.float64") and isinstance(arg_v, (int, float)):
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
                    return True, math.radians(float(arg_v))
                if fn_name in ("math.degrees", "np.rad2deg", "jnp.rad2deg") and isinstance(arg_v, (int, float)):
                    return True, math.degrees(float(arg_v))
                if fn_name in ("math.sqrt", "np.sqrt", "jnp.sqrt") and isinstance(arg_v, (int, float)) and float(arg_v) >= 0:
                    return True, math.sqrt(float(arg_v))
                if fn_name in ("math.cos", "np.cos", "jnp.cos") and isinstance(arg_v, (int, float)):
                    return True, math.cos(float(arg_v))
                if fn_name in ("math.sin", "np.sin", "jnp.sin") and isinstance(arg_v, (int, float)):
                    return True, math.sin(float(arg_v))
                if fn_name in ("jnp.array", "np.array") and isinstance(arg_v, list):
                    return True, arg_v
                if fn_name in ("jnp.zeros", "np.zeros"):
                    if isinstance(arg_v, int) and 1 <= arg_v <= 6:
                        return True, [0.0] * arg_v
                    if isinstance(arg_v, list) and len(arg_v) == 1 and 1 <= int(arg_v[0]) <= 6:
                        return True, [0.0] * int(arg_v[0])
                if fn_name in ("jnp.ones", "np.ones"):
                    if isinstance(arg_v, int) and 1 <= arg_v <= 6:
                        return True, [1.0] * arg_v

    return False, None


def _build_const_env(tree: ast.Module) -> dict[str, Any]:
    """Build a pure-AST evaluation environment from module-level constants and PARAMS dicts."""
    env: dict[str, Any] = {}
    for stmt in tree.body:
        name: Optional[str] = None
        val_node: Optional[ast.AST] = None
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            name = stmt.targets[0].id
            val_node = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
            name = stmt.target.id
            val_node = stmt.value
        if not name or val_node is None:
            continue
        if isinstance(val_node, ast.Dict):
            parsed: dict[str, Any] = {}
            for k_n, v_n in zip(val_node.keys, val_node.values):
                if isinstance(k_n, ast.Constant) and isinstance(k_n.value, str):
                    ok_v, ev = _eval_numeric_ast(v_n, env)
                    if ok_v:
                        parsed[k_n.value] = ev
            if parsed:
                env[name] = parsed
            continue
        ok, ev = _eval_numeric_ast(val_node, env)
        if ok:
            env[name] = ev
    return env


def _clean_vec(val: Any) -> Optional[list[float]]:
    if isinstance(val, list) and len(val) == 3 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in val):
        return [round(float(x), 8) if 1e-4 < abs(float(x)) < 1e8 else float(x) for x in val]
    return None


def _clean_float(val: Any) -> Optional[float]:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        f = float(val)
        return round(f, 8) if 1e-4 < abs(f) < 1e8 else f
    return None


def _is_annotated_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Name):
        return node.id == "Annotated"
    if isinstance(node, ast.Attribute):
        return node.attr == "Annotated"
    return False


def _is_component_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    if isinstance(node.func, ast.Name):
        return node.func.id == "Component"
    if isinstance(node.func, ast.Attribute):
        return node.func.attr == "Component"
    return False


def _extract_declared_components(tree: ast.Module) -> list[dict[str, str]]:
    """Extract `Alias = Annotated[..., el.Component(...)]` component declarations."""
    components: list[dict[str, str]] = []
    seen_aliases: set[str] = set()

    for node in ast.walk(tree):
        alias: Optional[str] = None
        val_node: Optional[ast.AST] = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            alias = node.targets[0].id
            val_node = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            alias = node.target.id
            val_node = node.value
        elif hasattr(ast, "TypeAlias") and isinstance(node, ast.TypeAlias):
            alias = node.name.id
            val_node = node.value

        if not alias or not isinstance(val_node, ast.Subscript) or not _is_annotated_expr(val_node.value):
            continue
        if alias in seen_aliases:
            continue

        slice_node = val_node.slice
        elts = slice_node.elts if isinstance(slice_node, ast.Tuple) else [slice_node]
        comp_call: Optional[ast.Call] = None
        for elt in elts[1:]:
            if _is_component_call(elt):
                comp_call = elt  # type: ignore[assignment]
                break
        if comp_call is None:
            continue

        # Extract component name
        comp_name = alias.lower()
        if comp_call.args:
            arg0 = comp_call.args[0]
            if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                comp_name = arg0.value
            else:
                comp_name = ast.unparse(arg0)
        else:
            for kw in comp_call.keywords:
                if kw.arg == "name":
                    if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                        comp_name = kw.value.value
                    else:
                        comp_name = ast.unparse(kw.value)

        # Extract dtype expression
        dtype_expr = ast.unparse(elts[0]) if elts else "unknown"
        if len(comp_call.args) >= 2:
            dtype_expr = ast.unparse(comp_call.args[1])
        else:
            for kw in comp_call.keywords:
                if kw.arg in ("type", "component_type", "ty"):
                    dtype_expr = ast.unparse(kw.value)
                    break

        seen_aliases.add(alias)
        components.append(
            {
                "alias": alias,
                "component_name": comp_name,
                "dtype_expr": dtype_expr,
            }
        )
    return components


def _has_dataclass_decorator(class_node: ast.ClassDef) -> bool:
    for dec in class_node.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        if isinstance(target, ast.Name) and target.id == "dataclass":
            return True
        if isinstance(target, ast.Attribute) and target.attr == "dataclass":
            return True
    return False


def _is_archetype_base(base: ast.AST, known_archetypes: set[str]) -> bool:
    if isinstance(base, ast.Name):
        return base.id == "Archetype" or base.id in known_archetypes
    if isinstance(base, ast.Attribute):
        return base.attr == "Archetype"
    return False


def _extract_declared_archetypes(tree: ast.Module) -> list[dict[str, Any]]:
    """Extract custom `class X(el.Archetype):` declarations and their typed fields."""
    archetypes: list[dict[str, Any]] = []
    known_names: set[str] = set()

    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        if not any(_is_archetype_base(b, known_names) for b in node.bases):
            continue
        known_names.add(node.name)
        fields: list[dict[str, str]] = []
        for stmt in node.body:
            if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                fields.append(
                    {
                        "name": stmt.target.id,
                        "type_alias": ast.unparse(stmt.annotation),
                    }
                )
        archetypes.append(
            {
                "name": node.name,
                "has_el_dataclass": _has_dataclass_decorator(node),
                "fields": fields,
            }
        )
    return archetypes


def _get_kwarg(call: ast.Call, names: tuple[str, ...]) -> Optional[ast.AST]:
    for kw in call.keywords:
        if kw.arg in names:
            return kw.value
    return None


def _extract_body_fields(body_call: ast.Call, env: dict[str, Any]) -> dict[str, Any]:
    """Extract initial_position, initial_velocity, mass, inertia_diag from an `el.Body(...)` AST call."""
    init_pos: Optional[list[float]] = None
    init_vel: Optional[list[float]] = None
    mass: Optional[float] = None
    inertia_diag: Optional[list[float]] = None

    pos_node = _get_kwarg(body_call, ("world_pos",))
    if pos_node is None and len(body_call.args) >= 1:
        pos_node = body_call.args[0]
    if isinstance(pos_node, ast.Call):
        lin = _get_kwarg(pos_node, ("linear",))
        if lin is not None:
            ok, val = _eval_numeric_ast(lin, env)
            if ok:
                init_pos = _clean_vec(val)

    vel_node = _get_kwarg(body_call, ("world_vel",))
    if vel_node is None and len(body_call.args) >= 2:
        vel_node = body_call.args[1]
    if isinstance(vel_node, ast.Call):
        lin = _get_kwarg(vel_node, ("linear",))
        if lin is not None:
            ok, val = _eval_numeric_ast(lin, env)
            if ok:
                init_vel = _clean_vec(val)

    inertia_node = _get_kwarg(body_call, ("inertia",))
    if inertia_node is None and len(body_call.args) >= 3:
        inertia_node = body_call.args[2]
    if isinstance(inertia_node, ast.Call):
        m_node = _get_kwarg(inertia_node, ("mass",))
        if m_node is None and inertia_node.args:
            # Handle SpatialInertia.from_mass(m) or positional mass
            fn_str = ast.unparse(inertia_node.func)
            if "from_mass" in fn_str or len(inertia_node.args) == 1:
                m_node = inertia_node.args[0]
        if m_node is not None:
            ok, val = _eval_numeric_ast(m_node, env)
            if ok:
                mass = _clean_float(val)

        i_node = _get_kwarg(inertia_node, ("inertia",))
        if i_node is not None:
            ok, val = _eval_numeric_ast(i_node, env)
            if ok:
                inertia_diag = _clean_vec(val)

    return {
        "initial_position": init_pos,
        "initial_velocity": init_vel,
        "mass": mass,
        "inertia_diag": inertia_diag,
    }


def _collect_local_bindings(node: ast.AST) -> dict[str, ast.AST]:
    """Collect simple variable -> AST expression bindings in a scope."""
    bindings: dict[str, ast.AST] = {}
    for sub in ast.walk(node):
        if isinstance(sub, ast.Assign) and len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Name):
            bindings[sub.targets[0].id] = sub.value
        elif isinstance(sub, ast.AnnAssign) and isinstance(sub.target, ast.Name) and sub.value is not None:
            bindings[sub.target.id] = sub.value
    return bindings


def _extract_entities(
    tree: ast.Module,
    env: dict[str, Any],
) -> tuple[list[dict[str, Any]], set[str]]:
    """Extract entities and inline `el.C(...)` component aliases from `w.spawn(...)` calls."""
    bindings = _collect_local_bindings(tree)
    entities: list[dict[str, Any]] = []
    inline_c_aliases: set[str] = set()
    spawn_idx = 0

    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "spawn"):
            continue
        spawn_idx += 1

        # Determine entity name
        name_val: Optional[str] = None
        name_kw = _get_kwarg(node, ("name", "id"))
        if name_kw is not None:
            if isinstance(name_kw, ast.Constant) and isinstance(name_kw.value, str):
                name_val = name_kw.value
            else:
                ok_n, ev_n = _eval_numeric_ast(name_kw, env)
                if ok_n and isinstance(ev_n, str):
                    name_val = ev_n
                else:
                    name_val = ast.unparse(name_kw)
        elif len(node.args) == 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
            name_val = node.args[1].value

        if not name_val:
            name_val = f"entity_{spawn_idx}"

        # Unpack spawned archetype expressions
        raw_items: list[ast.AST] = []
        if len(node.args) == 1 or (
            len(node.args) == 2
            and name_kw is None
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
        ):
            first = node.args[0]
            if isinstance(first, ast.Name) and first.id in bindings:
                first = bindings[first.id]
            if isinstance(first, (ast.List, ast.Tuple)):
                raw_items.extend(first.elts)
            else:
                raw_items.append(first)
        else:
            for arg in node.args:
                target = bindings.get(arg.id, arg) if isinstance(arg, ast.Name) else arg
                if isinstance(target, (ast.List, ast.Tuple)):
                    raw_items.extend(target.elts)
                else:
                    raw_items.append(target)

        archetypes: list[str] = []
        has_body = False
        body_info: dict[str, Any] = {
            "initial_position": None,
            "initial_velocity": None,
            "mass": None,
            "inertia_diag": None,
        }

        for item in raw_items:
            resolved = bindings.get(item.id, item) if isinstance(item, ast.Name) else item
            if isinstance(resolved, ast.Call):
                arch_name = ast.unparse(resolved.func)
                archetypes.append(arch_name)
                leaf = resolved.func.attr if isinstance(resolved.func, ast.Attribute) else (
                    resolved.func.id if isinstance(resolved.func, ast.Name) else ""
                )
                if leaf == "Body":
                    has_body = True
                    body_info = _extract_body_fields(resolved, env)
                elif leaf == "C" and resolved.args:
                    inline_c_aliases.add(ast.unparse(resolved.args[0]))
            else:
                archetypes.append(ast.unparse(resolved))

        entities.append(
            {
                "name": name_val,
                "archetypes": archetypes,
                "has_body": has_body,
                "initial_position": body_info["initial_position"],
                "initial_velocity": body_info["initial_velocity"],
                "mass": body_info["mass"],
                "inertia_diag": body_info["inertia_diag"],
            }
        )

    return entities, inline_c_aliases


def _extract_system_decorator(func_node: ast.FunctionDef) -> Optional[str]:
    """Return normalized Elodin system decorator name ('el.map', 'el.map_seq', 'el.system') or None."""
    for dec in func_node.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        src = ast.unparse(target)
        leaf = target.attr if isinstance(target, ast.Attribute) else (
            target.id if isinstance(target, ast.Name) else ""
        )
        if leaf in ("map", "map_seq", "system"):
            # Require either `el.`/`elodin.` qualifier or exact `map_seq` to avoid unrelated `@map`
            if isinstance(target, ast.Attribute) or leaf == "map_seq":
                return src
    return None


def _unpack_component_annotation(
    ann: Optional[ast.AST],
    *,
    is_graph_flag: list[bool],
) -> list[str]:
    """Recursively unpack ECS component names from Elodin type annotations."""
    if ann is None:
        return []
    if isinstance(ann, ast.Subscript):
        base_src = ast.unparse(ann.value)
        base_leaf = ann.value.attr if isinstance(ann.value, ast.Attribute) else (
            ann.value.id if isinstance(ann.value, ast.Name) else base_src
        )
        slice_elts = ann.slice.elts if isinstance(ann.slice, ast.Tuple) else [ann.slice]
        if base_leaf in ("tuple", "Tuple", "Query", "Optional"):
            out: list[str] = []
            for elt in slice_elts:
                out.extend(_unpack_component_annotation(elt, is_graph_flag=is_graph_flag))
            return out
        if base_leaf == "GraphQuery":
            is_graph_flag[0] = True
            out = []
            for elt in slice_elts:
                out.extend(_unpack_component_annotation(elt, is_graph_flag=is_graph_flag))
            return out
        if base_leaf == "Annotated":
            return [ast.unparse(ann)]
    return [ast.unparse(ann)]


def _dedup_preserve(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _extract_systems(tree: ast.Module) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    """Extract all `@el.map`, `@el.map_seq`, `@el.system` functions and edge_fold return types."""
    systems: list[dict[str, Any]] = []
    edge_fold_targets: dict[str, list[str]] = {}

    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        dec_name = _extract_system_decorator(node)
        if dec_name is None:
            continue

        is_graph = [False]
        reads: list[str] = []
        missing_params: list[str] = []

        all_args = list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs)
        for arg in all_args:
            if arg.arg in ("self", "cls"):
                continue
            if arg.annotation is None:
                missing_params.append(arg.arg)
            else:
                reads.extend(_unpack_component_annotation(arg.annotation, is_graph_flag=is_graph))

        missing_return = node.returns is None
        writes = _unpack_component_annotation(node.returns, is_graph_flag=is_graph) if node.returns is not None else []

        # Detect edge_fold usage and target component inside function body
        uses_edge_fold = False
        ef_targets: list[str] = []
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr == "edge_fold":
                uses_edge_fold = True
                is_graph[0] = True
                rt_node = _get_kwarg(sub, ("return_type",))
                if rt_node is None and len(sub.args) >= 3:
                    rt_node = sub.args[2]
                if rt_node is not None:
                    rt_str = ast.unparse(rt_node)
                    ef_targets.append(rt_str)
                    if rt_str not in writes:
                        writes.append(rt_str)

        if ef_targets:
            edge_fold_targets[node.name] = _dedup_preserve(ef_targets)

        systems.append(
            {
                "name": node.name,
                "decorator": dec_name,
                "reads": _dedup_preserve(reads),
                "writes": _dedup_preserve(writes),
                "is_graph_system": bool(is_graph[0]),
                "uses_edge_fold": uses_edge_fold,
                "missing_return_annotation": missing_return,
                "missing_param_annotations": missing_params,
            }
        )

    return systems, edge_fold_targets


def _extract_pipeline_and_six_dof(
    tree: ast.Module,
    known_system_names: set[str],
) -> tuple[list[str], list[list[str]]]:
    """Extract left-to-right system pipeline order and ordered system lists inside `el.six_dof(sys=...)`."""
    var_bindings: dict[str, ast.AST] = {}
    fn_returns: dict[str, ast.AST] = {}

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            var_bindings[node.targets[0].id] = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            var_bindings[node.target.id] = node.value
        elif isinstance(node, ast.FunctionDef) and _extract_system_decorator(node) is None:
            for stmt in reversed(node.body):
                if isinstance(stmt, ast.Return) and stmt.value is not None:
                    fn_returns[node.name] = stmt.value
                    break

    six_dof_groups: list[list[str]] = []

    def _flatten(expr: Optional[ast.AST], seen: set[str], *, record_six_dof: bool = True) -> list[str]:
        if expr is None:
            return []
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitOr):
            return _flatten(expr.left, seen, record_six_dof=record_six_dof) + _flatten(
                expr.right, seen, record_six_dof=record_six_dof
            )
        if isinstance(expr, ast.Name):
            nm = expr.id
            if nm in known_system_names:
                return [nm]
            if nm in var_bindings and nm not in seen:
                return _flatten(var_bindings[nm], seen | {nm}, record_six_dof=record_six_dof)
            return []
        if isinstance(expr, ast.Call):
            leaf = expr.func.attr if isinstance(expr.func, ast.Attribute) else (
                expr.func.id if isinstance(expr.func, ast.Name) else ""
            )
            if leaf == "six_dof":
                sys_arg = _get_kwarg(expr, ("sys",))
                if sys_arg is None and len(expr.args) >= 2:
                    sys_arg = expr.args[1]
                elif sys_arg is None and len(expr.args) == 1:
                    # Handle positional only if it looks like a system, not float time_step
                    if not isinstance(expr.args[0], ast.Constant):
                        sys_arg = expr.args[0]
                inner = _flatten(sys_arg, seen, record_six_dof=False)
                if record_six_dof and inner:
                    six_dof_groups.append(inner)
                return inner
            if isinstance(expr.func, ast.Name):
                fn_nm = expr.func.id
                if fn_nm in known_system_names:
                    return [fn_nm]
                if fn_nm in fn_returns and fn_nm not in seen:
                    return _flatten(fn_returns[fn_nm], seen | {fn_nm}, record_six_dof=record_six_dof)
        return []

    # 1. Prefer the pipeline expression actually passed to `w.run(sys, ...)`
    pipeline: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "run":
            if node.args:
                found = _flatten(node.args[0], set(), record_six_dof=True)
                if found:
                    pipeline = found
                    break

    # 2. Fallback: look for `el.six_dof(...)` or top-level `|` compositions if no `w.run`
    if not pipeline:
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "six_dof":
                found = _flatten(node, set(), record_six_dof=True)
                if found:
                    pipeline = found
                    break

    if not pipeline:
        # Look for largest BitOr chain containing known systems
        best: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
                cand = _flatten(node, set(), record_six_dof=True)
                if len(cand) > len(best):
                    best = cand
        pipeline = best

    # Also capture any standalone six_dof calls not already captured
    if not six_dof_groups:
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "six_dof":
                _flatten(node, set(), record_six_dof=True)

    return pipeline, six_dof_groups


def _infer_physical_scale(
    entities: list[dict[str, Any]],
    constants: dict[str, Any],
    code_lower: str,
) -> str:
    """Classify physical scale: 'micro' | 'lab' | 'atmospheric' | 'orbital' | 'celestial' | 'unknown'."""
    radii: list[float] = []
    for ent in entities:
        pos = ent.get("initial_position")
        if isinstance(pos, list) and len(pos) == 3:
            r = math.sqrt(sum(float(c) ** 2 for c in pos))
            if r > 0.0:
                radii.append(r)

    # Check orbital/celestial markers in constants
    has_earth_mu = False
    has_celestial_mu = False
    const_lengths: list[float] = []
    for k, v in constants.items():
        ku = k.upper()
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            fv = abs(float(v))
            if any(tok in ku for tok in ("MU_SUN", "AU_", "R_SUN", "SOLAR_MU")) or (ku in ("MU", "GM") and fv >= 1e17):
                has_celestial_mu = True
            elif any(tok in ku for tok in ("MU_EARTH", "R_EARTH", "J2_COEFF", "MU_MARS", "MU_MOON")) or (
                ku in ("MU", "GM", "CENTRAL_MU") and fv >= 1e10
            ):
                has_earth_mu = True

            if any(
                tok in ku
                for tok in (
                    "R_EARTH",
                    "R_MOON",
                    "R_MARS",
                    "R_PLANET",
                    "R_PERI",
                    "R_APO",
                    "R_ORBIT",
                    "SEMI_MAJOR",
                    "SMA",
                    "R0",
                    "ALT_M",
                    "ALTITUDE_M",
                    "INITIAL_ALT",
                    "Z0",
                    "X0",
                    "Y0",
                    "H0",
                    "TARGET_Z",
                    "LENGTH",
                )
            ) and fv > 0.0:
                const_lengths.append(fv)
            elif "ALTITUDE_KM" in ku or "ALT_KM" in ku:
                if fv > 0.0:
                    const_lengths.append(fv * 1000.0)

    if radii:
        max_r = max(radii)
        if max_r > 1e8 or has_celestial_mu:
            return "celestial"
        if max_r > 1e5 or has_earth_mu:
            return "orbital"
        if max_r >= 100.0:
            return "atmospheric"
        if max_r >= 0.01:
            return "lab"
        return "micro"

    if has_celestial_mu:
        return "celestial"
    if has_earth_mu or "r_earth" in code_lower or "mu_earth" in code_lower:
        return "orbital"

    if const_lengths:
        max_l = max(const_lengths)
        if max_l > 1e8:
            return "celestial"
        if max_l > 1e5:
            return "orbital"
        if max_l >= 100.0:
            return "atmospheric"
        if max_l >= 0.01:
            return "lab"
        return "micro"

    # Estimate vertical rocket / powered vehicle scale from thrust & burn time if starting at origin
    c_upper = {k.upper(): v for k, v in constants.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    if "THRUST_N" in c_upper and "BURN_TIME_S" in c_upper and ("DRY_MASS" in c_upper or "MASS" in c_upper):
        m_est = float(c_upper.get("DRY_MASS", c_upper.get("MASS", 1.0))) + float(c_upper.get("PROP_MASS", 0.0))
        a_est = max(float(c_upper["THRUST_N"]) / max(m_est, 1e-6) - 9.81, 1.0)
        h_est = 0.5 * a_est * (float(c_upper["BURN_TIME_S"]) ** 2)
        if h_est >= 100.0:
            return "atmospheric"
        return "lab"

    # Fallback: body inertia or mass implies lab scale if present
    for ent in entities:
        if ent.get("inertia_diag") is not None or ent.get("mass") is not None:
            return "lab"

    return "unknown"


def _matches_any(text: str, patterns: tuple[str, ...]) -> bool:
    low = text.lower()
    return any(p in low for p in patterns)


def _is_truth_component(comp_type: str) -> bool:
    leaf = comp_type.rsplit(".", 1)[-1].strip()
    return leaf in ("WorldPos", "WorldVel")


def _is_force_component(comp_type: str) -> bool:
    leaf = comp_type.rsplit(".", 1)[-1].strip()
    return leaf == "Force"


def _is_inertia_component(comp_type: str) -> bool:
    leaf = comp_type.rsplit(".", 1)[-1].strip()
    return leaf == "Inertia"


def _audit_sensor_isolation(
    components_declared: list[dict[str, str]],
    systems: list[dict[str, Any]],
) -> dict[str, Any]:
    """Statically prove whether control/actuator systems read ONLY estimated state vs leaking truth."""
    est_aliases: set[str] = set()
    meas_aliases: set[str] = set()
    cmd_aliases: set[str] = set()

    for comp in components_declared:
        alias = comp["alias"]
        combined = f"{alias} {comp['component_name']}".lower()
        if _matches_any(combined, _ESTIMATE_PATTERNS):
            est_aliases.add(alias)
        if _matches_any(combined, _MEASUREMENT_PATTERNS):
            meas_aliases.add(alias)
        if _matches_any(combined, _COMMAND_PATTERNS):
            cmd_aliases.add(alias)

    sensor_or_est_aliases = est_aliases | meas_aliases
    if not sensor_or_est_aliases:
        return {
            "detected": False,
            "estimator_systems": [],
            "control_systems": [],
            "truth_leak_systems": [],
            "strict_estimate_only": False,
            "detail": "No sensor/estimator custom components declared; open-loop or direct-state feedback.",
        }

    estimator_systems: list[str] = []
    control_systems: list[str] = []
    truth_leak_systems: list[str] = []

    for sys in systems:
        sname = sys["name"]
        reads = sys["reads"]
        writes = sys["writes"]
        reads_set = set(reads)
        writes_set = set(writes)

        writes_est_or_meas = bool(writes_set & sensor_or_est_aliases)
        writes_cmd = bool(writes_set & cmd_aliases)
        writes_force = any(_is_force_component(w) for w in writes)
        reads_truth = any(_is_truth_component(r) for r in reads)
        reads_est_or_meas = bool(reads_set & sensor_or_est_aliases)
        reads_cmd = bool(reads_set & cmd_aliases)

        if writes_est_or_meas:
            estimator_systems.append(sname)

        is_control = False
        if writes_cmd:
            is_control = True
        elif writes_force:
            # Exclude passive environmental force systems (gravity, aero drag, wind) that don't touch est/meas/cmd
            name_is_ctrl = _matches_any(sname, _CONTROL_SYSTEM_NAME_PATTERNS)
            name_is_env = _matches_any(sname, _ENV_FORCE_NAME_PATTERNS)
            if name_is_ctrl or reads_est_or_meas or reads_cmd:
                is_control = True
            elif not name_is_env and reads_truth:
                is_control = True

        if is_control:
            control_systems.append(sname)
            if reads_truth:
                truth_leak_systems.append(sname)

    strict = len(control_systems) > 0 and len(truth_leak_systems) == 0
    if truth_leak_systems:
        detail = (
            f"TRUTH LEAK detected: control/actuator system(s) {truth_leak_systems} read "
            f"el.WorldPos/el.WorldVel directly while estimator/sensor components exist."
        )
    elif strict:
        detail = (
            f"Verified strict estimate-only control: {control_systems} write Force/command "
            f"without reading ground-truth el.WorldPos/el.WorldVel (estimators: {estimator_systems})."
        )
    else:
        detail = (
            f"Sensor/estimator system(s) {estimator_systems} detected with no closed-loop "
            f"control/actuator system writing Force or command components."
        )

    return {
        "detected": True,
        "estimator_systems": estimator_systems,
        "control_systems": control_systems,
        "truth_leak_systems": truth_leak_systems,
        "strict_estimate_only": strict,
        "detail": detail,
    }


def _audit_unspawned_custom_components(
    components_declared: list[dict[str, str]],
    archetypes_declared: list[dict[str, Any]],
    entities: list[dict[str, Any]],
    inline_c_aliases: set[str],
    systems: list[dict[str, Any]],
    db_components: Optional[list[str]],
) -> list[str]:
    """Identify custom declared component aliases read by systems but never spawned on any entity."""
    if not components_declared:
        return []

    alias_to_comp_name = {c["alias"]: c["component_name"] for c in components_declared}
    declared_aliases = set(alias_to_comp_name.keys())

    arch_fields_map: dict[str, set[str]] = {}
    for arch in archetypes_declared:
        arch_fields_map[arch["name"]] = {f["type_alias"] for f in arch.get("fields", [])}

    spawned_aliases: set[str] = set(inline_c_aliases)
    for ent in entities:
        for arch_expr in ent.get("archetypes", []):
            leaf = arch_expr.rsplit(".", 1)[-1]
            if leaf in arch_fields_map:
                spawned_aliases.update(arch_fields_map[leaf])
            if arch_expr in arch_fields_map:
                spawned_aliases.update(arch_fields_map[arch_expr])

    # Also cross-check against live DB component names if provided
    if db_components:
        db_suffixes = {c.rsplit(".", 1)[-1].lower() for c in db_components}
        for alias, cname in alias_to_comp_name.items():
            if cname.lower() in db_suffixes:
                spawned_aliases.add(alias)

    read_custom: set[str] = set()
    for sys in systems:
        for r in sys.get("reads", []):
            if r in declared_aliases and r not in _BUILTIN_BODY_COMPONENTS:
                read_custom.add(r)

    return sorted(read_custom - spawned_aliases)


def _audit_edge_fold_ordering(
    systems: list[dict[str, Any]],
    edge_fold_targets: dict[str, list[str]],
    six_dof_groups: list[list[str]],
) -> tuple[bool, str]:
    """Check whether any `edge_fold(..., el.Force, ...)` system runs AFTER another `el.Force` writer inside `six_dof`."""
    sys_by_name = {s["name"]: s for s in systems}

    for group in six_dof_groups:
        prior_force_writers: list[str] = []
        for sname in group:
            sinfo = sys_by_name.get(sname)
            if sinfo is None:
                continue
            writes_force = any(_is_force_component(w) for w in sinfo.get("writes", []))
            ef_targets = edge_fold_targets.get(sname, [])
            ef_writes_force = sinfo.get("uses_edge_fold", False) and (
                any(_is_force_component(t) for t in ef_targets) or writes_force
            )
            if ef_writes_force and prior_force_writers:
                detail = (
                    f"Graph system '{sname}' using edge_fold(..., el.Force, ...) runs AFTER "
                    f"Force-writing system(s) {prior_force_writers} inside el.six_dof(sys=...), "
                    f"which overwrites earlier accumulated forces. Place '{sname}' FIRST in el.six_dof(sys=...)."
                )
                return True, detail
            if writes_force:
                prior_force_writers.append(sname)

    return False, "No GraphQuery edge_fold Force-overwrite ordering hazard detected."


def _infer_regimes(
    entities: list[dict[str, Any]],
    components_declared: list[dict[str, str]],
    systems: list[dict[str, Any]],
    physical_scale: str,
    constants: dict[str, Any],
    structural_audits: dict[str, Any],
    code: str,
) -> list[str]:
    """Infer physical regimes deterministically from AST structure, constants, and audits."""
    regimes: list[str] = []
    code_low = code.lower()
    const_keys_low = {k.lower() for k in constants}
    sys_names_low = " ".join(s["name"].lower() for s in systems)
    comp_names_low = " ".join(f"{c['alias']} {c['component_name']}".lower() for c in components_declared)
    ent_names_low = " ".join(e["name"].lower() for e in entities)
    body_count = sum(1 for e in entities if e.get("has_body"))

    # 1. n_body_gravity
    has_graph = any(s.get("is_graph_system") or s.get("uses_edge_fold") for s in systems)
    if has_graph and (
        body_count >= 2
        or "grav" in sys_names_low
        or "gravity" in comp_names_low
        or "n_body" in code_low
    ):
        regimes.append("n_body_gravity")

    # 2. orbital
    has_central_mu = any(k in const_keys_low for k in ("mu", "mu_earth", "mu_moon", "mu_mars", "central_mu"))
    if (
        physical_scale in ("orbital", "celestial")
        or has_central_mu
        or "orbital" in sys_names_low
        or "satellite" in ent_names_low
        or "j2_coeff" in const_keys_low
    ) and not (has_graph and body_count >= 2 and not has_central_mu):
        regimes.append("orbital")

    # 3. variable_mass_propulsion
    prop_tokens = ("prop_mass", "propellant", "fuel", "dry_mass", "burn_time", "isp", "mdot", "mass_flow", "rocket", "lander")
    if structural_audits.get("dynamic_inertia_writer") or any(
        tok in comp_names_low or tok in ent_names_low or any(tok in ck for ck in const_keys_low)
        for tok in prop_tokens
    ):
        regimes.append("variable_mass_propulsion")

    # 4. stochastic_sensor
    if (
        structural_audits.get("sensor_isolation", {}).get("detected")
        or "jax.random" in code_low
        or "random.normal" in code_low
        or "fold_in(" in code_low
        or _matches_any(comp_names_low, _MEASUREMENT_PATTERNS)
        or _matches_any(comp_names_low, _ESTIMATE_PATTERNS)
    ):
        regimes.append("stochastic_sensor")

    # 5. closed_loop_gnc
    has_ctrl_gains = ("kp" in const_keys_low and ("kd" in const_keys_low or "ki" in const_keys_low))
    has_ctrl_sys = any(_matches_any(s["name"], _CONTROL_SYSTEM_NAME_PATTERNS) for s in systems)
    has_cmd_comp = any(_matches_any(f"{c['alias']} {c['component_name']}", _COMMAND_PATTERNS) for c in components_declared)
    if (
        has_ctrl_gains
        or has_ctrl_sys
        or (has_cmd_comp and ("target" in code_low or "err" in code_low or "pid" in code_low or "guidance" in code_low or "gnc" in code_low or "kalman" in code_low))
        or bool(structural_audits.get("sensor_isolation", {}).get("control_systems"))
    ):
        regimes.append("closed_loop_gnc")

    # 6. harmonic
    if (
        "spring" in sys_names_low
        or "spring" in ent_names_low
        or "oscillator" in ent_names_low
        or "harmonic" in code_low
        or "pendulum" in code_low
        or ("k" in const_keys_low and "c" in const_keys_low and "closed_loop_gnc" not in regimes)
    ):
        regimes.append("harmonic")

    # 7. rigid_body_spin
    has_inertia_diag = any(e.get("inertia_diag") is not None for e in entities)
    if (
        has_inertia_diag
        or "torque=" in code_low
        or "quaternion" in code_low
        or "angular()" in code_low
        or "detumble" in code_low
        or "attitude" in code_low
        or "dzhanibekov" in code_low
        or "cubesat" in ent_names_low
    ):
        # Avoid false-positive when angular() only appears in `v.angular()` passthrough inside ground_contact
        non_passthrough_rot = (
            has_inertia_diag
            or "torque=" in code_low
            or "quaternion" in code_low
            or "detumble" in code_low
            or "attitude" in code_low
            or "dzhanibekov" in code_low
            or "cubesat" in ent_names_low
        )
        if non_passthrough_rot:
            regimes.append("rigid_body_spin")

    # 8. ballistic
    has_uniform_g = (
        "9.81" in code_low
        or "gravity" in sys_names_low
        or "g" in const_keys_low
        or "gravity" in const_keys_low
    )
    has_ballistic_cue = (
        "projectile" in ent_names_low
        or "ball" in ent_names_low
        or "bounce" in sys_names_low
        or "aero_drag" in sys_names_low
        or "free_fall" in code_low
        or ("cd" in const_keys_low and "rho" in const_keys_low)
    )
    if has_uniform_g and has_ballistic_cue and "orbital" not in regimes:
        regimes.append("ballistic")
    elif has_uniform_g and not regimes:
        regimes.append("ballistic")

    return regimes


def _build_recommended_checks(
    entities: list[dict[str, Any]],
    components_declared: list[dict[str, str]],
    regimes: list[str],
    constants: dict[str, Any],
    code: str,
) -> list[dict[str, Any]]:
    """Build concrete suggested `verify_contract` check dicts grounded in inferred regimes."""
    checks: list[dict[str, Any]] = [
        {"name": "finiteness", "check_type": "finiteness", "params": {"min_rows": 2}}
    ]
    body_entities = [e["name"] for e in entities if e.get("has_body")]
    primary = body_entities[0] if body_entities else (entities[0]["name"] if entities else "body")
    c_low = {k.lower(): v for k, v in constants.items()}

    if "orbital" in regimes:
        mu = float(c_low.get("mu_earth", c_low.get("mu", c_low.get("central_mu", 3.986004418e14))))
        checks.append(
            {
                "name": "orbital_energy",
                "check_type": "energy_drift_max",
                "params": {"entity": primary, "central_mu": mu, "max_rel_drift_pct": 0.1},
            }
        )
        checks.append(
            {
                "name": "orbital_ang_mom",
                "check_type": "angular_momentum_drift_max",
                "params": {"entity": primary, "central_mu": mu, "max_rel_drift_pct": 0.1},
            }
        )
        if float(c_low.get("ecc", c_low.get("eccentricity", 1.0))) < 0.05:
            checks.append(
                {
                    "name": "circular_ecc",
                    "check_type": "orbital_eccentricity_max",
                    "params": {"entity": primary, "central_mu": mu, "max_eccentricity": 0.01},
                }
            )

    if "n_body_gravity" in regimes:
        g_val = float(c_low.get("g", 1.0))
        checks.append(
            {
                "name": "nbody_energy",
                "check_type": "energy_drift_max",
                "params": {"n_body_G": g_val, "entities": body_entities, "max_rel_drift_pct": 0.1},
            }
        )
        checks.append(
            {
                "name": "nbody_ang_mom",
                "check_type": "angular_momentum_drift_max",
                "params": {"n_body_G": g_val, "entities": body_entities, "max_rel_drift_pct": 0.1},
            }
        )

    if "variable_mass_propulsion" in regimes:
        code_low = code.lower()
        init_z = None
        for e in entities:
            if e["name"] == primary and isinstance(e.get("initial_position"), list):
                init_z = float(e["initial_position"][2])
                break
        is_descent = (
            "descent" in code_low
            or "lander" in code_low
            or "touchdown" in code_low
            or (init_z is not None and init_z > 5.0)
        )
        if is_descent:
            pd_params: dict[str, Any] = {
                "entity": primary,
                "max_touchdown_speed_m_s": 2.0,
                "min_remaining_propellant_kg": 0.0,
            }
            if "dry_mass" in c_low and isinstance(c_low["dry_mass"], (int, float)):
                pd_params["dry_mass"] = float(c_low["dry_mass"])
            checks.append({"name": "powered_descent", "check_type": "powered_descent", "params": pd_params})
        else:
            checks.append(
                {
                    "name": "altitude_non_negative",
                    "check_type": "range_bound",
                    "params": {"component": f"{primary}.world_pos", "column": "z", "min": -0.5},
                }
            )

    if "stochastic_sensor" in regimes:
        est_comp = next(
            (c["component_name"] for c in components_declared if _matches_any(f"{c['alias']} {c['component_name']}", _ESTIMATE_PATTERNS) and "vel" not in c["component_name"].lower() and "cov" not in c["component_name"].lower()),
            None,
        )
        meas_comp = next(
            (c["component_name"] for c in components_declared if _matches_any(f"{c['alias']} {c['component_name']}", _MEASUREMENT_PATTERNS) and "vel" not in c["component_name"].lower()),
            None,
        )
        if est_comp and meas_comp:
            checks.append(
                {
                    "name": "estimator_rmse_reduction",
                    "check_type": "estimation_rmse_improvement",
                    "params": {
                        "truth_component": f"{primary}.world_pos",
                        "estimate_component": f"{primary}.{est_comp}",
                        "measurement_component": f"{primary}.{meas_comp}",
                        "min_factor": 1.5,
                    },
                }
            )

    if "closed_loop_gnc" in regimes and "target_z" in c_low and isinstance(c_low["target_z"], (int, float)):
        checks.append(
            {
                "name": "altitude_step_response",
                "check_type": "step_response",
                "params": {
                    "entity": primary,
                    "axis": "z",
                    "target_value": float(c_low["target_z"]),
                    "max_steady_state_error": 0.25,
                },
            }
        )

    if "harmonic" in regimes:
        c_damp = float(c_low.get("c", 0.0)) if isinstance(c_low.get("c"), (int, float)) else 0.0
        if c_damp == 0.0 and "k" in c_low and isinstance(c_low["k"], (int, float)):
            checks.append(
                {
                    "name": "harmonic_energy",
                    "check_type": "energy_drift_max",
                    "params": {"entity": primary, "spring_k": float(c_low["k"]), "max_rel_drift_pct": 0.1},
                }
            )
        else:
            sid_params: dict[str, Any] = {"entity": primary, "model_type": "damped_oscillator", "axis": "x", "min_r2": 0.98}
            if "k" in c_low and isinstance(c_low["k"], (int, float)):
                sid_params["expected_k"] = float(c_low["k"])
            checks.append({"name": "oscillator_system_id", "check_type": "system_id_match", "params": sid_params})

    if "rigid_body_spin" in regimes:
        checks.append({"name": "quat_unit_norm", "check_type": "quat_norm_tol", "params": {"entity": primary, "tol": 1e-6}})
        if "closed_loop_gnc" not in regimes:
            checks.append(
                {
                    "name": "spin_ang_mom",
                    "check_type": "angular_momentum_drift_max",
                    "params": {"entity": primary, "max_rel_drift_pct": 0.1},
                }
            )

    if "ballistic" in regimes and "variable_mass_propulsion" not in regimes:
        g_val = float(c_low.get("g", c_low.get("gravity", 9.81)))
        if "cd" in c_low:
            checks.append(
                {
                    "name": "ballistic_drag_id",
                    "check_type": "system_id_match",
                    "params": {"entity": primary, "model_type": "ballistic_drag", "expected_g": g_val, "rel_tol": 0.05},
                }
            )
        else:
            checks.append(
                {
                    "name": "ballistic_energy",
                    "check_type": "energy_drift_max",
                    "params": {"entity": primary, "gravity_g": g_val, "max_rel_drift_pct": 0.1},
                }
            )

    return checks[:5]


def _resolve_db_components(
    db_path: Optional[Path],
    db_components: Optional[list[str]],
) -> Optional[list[str]]:
    if db_components is not None:
        return list(db_components)
    if db_path is not None:
        p = Path(db_path)
        if p.exists():
            try:
                from elodin_workbench.analysis.telemetry import list_exported_components

                infos = list_exported_components(p)
                return [c["component"] for c in infos]
            except Exception:
                return None
    return None


def compile_simulation_ontology(
    sim_path: Path,
    *,
    db_path: Optional[Path] = None,
    db_components: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Compile an Elodin Python simulation script (+ optional DB schema) into a deterministic ontology."""
    path = Path(sim_path)
    if not path.exists():
        return {
            "file": str(path),
            "entities": [],
            "components_declared": [],
            "archetypes_declared": [],
            "systems": [],
            "pipeline_order": [],
            "physical_scale": "unknown",
            "inferred_regimes": [],
            "structural_audits": {
                "sensor_isolation": {
                    "detected": False,
                    "estimator_systems": [],
                    "control_systems": [],
                    "truth_leak_systems": [],
                    "strict_estimate_only": False,
                    "detail": "Simulation file not found.",
                },
                "unspawned_custom_components": [],
                "edge_fold_ordering_hazard": False,
                "edge_fold_ordering_detail": "Simulation file not found.",
                "dynamic_inertia_writer": False,
            },
            "tunable_parameters": {},
            "recommended_checks": [],
            "summary": f"Simulation file '{path.name}' not found.",
        }

    code = path.read_text(encoding="utf-8")
    try:
        tree = ast.parse(code, filename=str(path))
    except SyntaxError as exc:
        return {
            "file": str(path),
            "entities": [],
            "components_declared": [],
            "archetypes_declared": [],
            "systems": [],
            "pipeline_order": [],
            "physical_scale": "unknown",
            "inferred_regimes": [],
            "structural_audits": {
                "sensor_isolation": {
                    "detected": False,
                    "estimator_systems": [],
                    "control_systems": [],
                    "truth_leak_systems": [],
                    "strict_estimate_only": False,
                    "detail": f"SyntaxError on line {exc.lineno}: {exc.msg}",
                },
                "unspawned_custom_components": [],
                "edge_fold_ordering_hazard": False,
                "edge_fold_ordering_detail": "Skipped due to SyntaxError.",
                "dynamic_inertia_writer": False,
            },
            "tunable_parameters": {},
            "recommended_checks": [],
            "summary": f"SyntaxError in '{path.name}' (line {exc.lineno}): {exc.msg}.",
        }

    # Lazy import to avoid circular dependency with validator.py
    from elodin_workbench.elodin_bridge.validator import extract_module_constants

    const_env = _build_const_env(tree)
    tunable_params = extract_module_constants(path)
    resolved_db_comps = _resolve_db_components(db_path, db_components)

    components_declared = _extract_declared_components(tree)
    archetypes_declared = _extract_declared_archetypes(tree)
    entities, inline_c_aliases = _extract_entities(tree, const_env)
    systems, edge_fold_targets = _extract_systems(tree)
    known_sys_names = {s["name"] for s in systems}
    pipeline_order, six_dof_groups = _extract_pipeline_and_six_dof(tree, known_sys_names)

    physical_scale = _infer_physical_scale(entities, tunable_params, code.lower())

    sensor_isolation = _audit_sensor_isolation(components_declared, systems)
    unspawned_custom = _audit_unspawned_custom_components(
        components_declared,
        archetypes_declared,
        entities,
        inline_c_aliases,
        systems,
        resolved_db_comps,
    )
    ef_hazard, ef_detail = _audit_edge_fold_ordering(systems, edge_fold_targets, six_dof_groups)
    dynamic_inertia_writer = any(
        any(_is_inertia_component(w) for w in s.get("writes", []))
        for s in systems
    )

    structural_audits: dict[str, Any] = {
        "sensor_isolation": sensor_isolation,
        "unspawned_custom_components": unspawned_custom,
        "edge_fold_ordering_hazard": ef_hazard,
        "edge_fold_ordering_detail": ef_detail,
        "dynamic_inertia_writer": dynamic_inertia_writer,
    }

    inferred_regimes = _infer_regimes(
        entities,
        components_declared,
        systems,
        physical_scale,
        tunable_params,
        structural_audits,
        code,
    )
    recommended_checks = _build_recommended_checks(
        entities,
        components_declared,
        inferred_regimes,
        tunable_params,
        code,
    )

    ent_names = [e["name"] for e in entities[:4]]
    ent_desc = ", ".join(ent_names) + (f" (+{len(entities) - 4})" if len(entities) > 4 else "")
    regime_desc = ", ".join(inferred_regimes) if inferred_regimes else "custom"
    notes: list[str] = []
    if sensor_isolation["detected"]:
        if sensor_isolation["strict_estimate_only"]:
            notes.append("strict estimate-only control verified")
        elif sensor_isolation["truth_leak_systems"]:
            notes.append(f"truth leak in {sensor_isolation['truth_leak_systems']}")
    if ef_hazard:
        notes.append("edge_fold Force-overwrite hazard")
    if unspawned_custom:
        notes.append(f"unspawned components {unspawned_custom}")
    if dynamic_inertia_writer:
        notes.append("dynamic inertia writer")

    note_suffix = f" Audits: {'; '.join(notes)}." if notes else ""
    summary = (
        f"{path.name}: {len(entities)} entity(s) [{ent_desc or 'none'}] at {physical_scale} scale, "
        f"{len(systems)} ECS system(s), regimes=[{regime_desc}].{note_suffix}"
    )

    return {
        "file": str(path),
        "entities": entities,
        "components_declared": components_declared,
        "archetypes_declared": archetypes_declared,
        "systems": systems,
        "pipeline_order": pipeline_order,
        "physical_scale": physical_scale,
        "inferred_regimes": inferred_regimes,
        "structural_audits": structural_audits,
        "tunable_parameters": tunable_params,
        "recommended_checks": recommended_checks,
        "summary": summary,
    }


def compact_ontology_summary(ontology: dict[str, Any]) -> dict[str, Any]:
    """Return a compact JSON projection of an ontology (<~1200 chars) for lean tool responses."""
    raw_entities = ontology.get("entities") or []
    compact_entities = [
        {
            "name": e.get("name"),
            "has_body": bool(e.get("has_body")),
            "archetypes": list(e.get("archetypes") or [])[:4],
        }
        for e in raw_entities[:6]
    ]

    audits = ontology.get("structural_audits") or {}
    si = audits.get("sensor_isolation") or {}
    compact_audits: dict[str, Any] = {
        "sensor_isolation": {
            "detected": bool(si.get("detected", False)),
            "strict_estimate_only": bool(si.get("strict_estimate_only", False)),
            "truth_leak_systems": list(si.get("truth_leak_systems") or []),
        },
        "unspawned_custom_components": list(audits.get("unspawned_custom_components") or []),
        "edge_fold_ordering_hazard": bool(audits.get("edge_fold_ordering_hazard", False)),
        "dynamic_inertia_writer": bool(audits.get("dynamic_inertia_writer", False)),
    }

    rec_checks = [
        {"check_type": c.get("check_type"), "params": c.get("params", {})}
        for c in (ontology.get("recommended_checks") or [])[:4]
    ]

    out: dict[str, Any] = {
        "entities": compact_entities,
        "systems_count": len(ontology.get("systems") or []),
        "physical_scale": ontology.get("physical_scale", "unknown"),
        "inferred_regimes": list(ontology.get("inferred_regimes") or []),
        "structural_audits": compact_audits,
        "recommended_checks": rec_checks,
        "summary": str(ontology.get("summary") or "")[:240],
    }

    # Enforce <= 1180 char compact serialization budget cleanly
    def _size(obj: dict[str, Any]) -> int:
        return len(json.dumps(obj, separators=(",", ":"), ensure_ascii=True))

    if _size(out) > 1180:
        out["recommended_checks"] = [c["check_type"] for c in rec_checks]
    if _size(out) > 1180:
        out["entities"] = [e["name"] for e in compact_entities]
    if _size(out) > 1180:
        out["summary"] = out["summary"][:140]
    return out
