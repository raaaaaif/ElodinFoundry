"""Telemetry export, PyArrow loading, DuckDB querying, and bounded summaries for Elodin DBs."""

from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path
from typing import Any, Optional

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from elodin_workbench.config import find_binary

_FORBIDDEN_SQL_KEYWORDS = re.compile(
    r"\b("
    r"INSERT|UPDATE|DELETE|DROP|CREATE|ALTER|TRUNCATE|REPLACE|MERGE|"
    r"COPY|ATTACH|DETACH|PRAGMA|SET|CALL|LOAD|INSTALL|EXPORT|IMPORT|"
    r"VACUUM|CHECKPOINT|USE|EXEC|EXECUTE|PREPARE|DEALLOCATE|GRANT|REVOKE|"
    r"BEGIN|COMMIT|ROLLBACK"
    r")\b",
    re.IGNORECASE,
)

_FORBIDDEN_SQL_FUNCTIONS = re.compile(
    r"\b("
    r"read_csv|read_csv_auto|read_json|read_json_auto|read_ndjson|read_ndjson_auto|"
    r"read_text|read_blob|read_xlsx|read_objects|sniff_csv|glob|"
    r"parquet_scan|parquet_metadata|parquet_schema|parquet_file_metadata|parquet_kv_metadata|"
    r"sqlite_scan|sqlite_attach|postgres_scan|postgres_attach|mysql_scan|"
    r"iceberg_scan|delta_scan|duckdb_settings|duckdb_secrets|current_setting|"
    r"getenv|http_get|http_post"
    r")\s*\(",
    re.IGNORECASE,
)

_READ_PARQUET_CALL = re.compile(r"\bread_parquet\s*\(([^)]*)\)", re.IGNORECASE)
_URL_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://")


def _newest_mtime(path: Path) -> float:
    """Return the newest modification timestamp for a file or directory tree."""
    if path.is_file():
        return path.stat().st_mtime
    newest = path.stat().st_mtime
    for child in path.rglob("*"):
        try:
            mt = child.stat().st_mtime
            if mt > newest:
                newest = mt
        except OSError:
            continue
    return newest


def _strip_sql_comments(sql: str) -> str:
    """Remove -- line comments and /* ... */ block comments outside single-quoted literals."""
    out: list[str] = []
    i = 0
    n = len(sql)
    in_single = False
    in_double = False
    while i < n:
        ch = sql[i]
        if in_single:
            out.append(ch)
            if ch == "'" and i + 1 < n and sql[i + 1] == "'":
                out.append(sql[i + 1])
                i += 2
                continue
            if ch == "'":
                in_single = False
            i += 1
        elif in_double:
            out.append(ch)
            if ch == '"' and i + 1 < n and sql[i + 1] == '"':
                out.append(sql[i + 1])
                i += 2
                continue
            if ch == '"':
                in_double = False
            i += 1
        else:
            if ch == "'":
                in_single = True
                out.append(ch)
                i += 1
            elif ch == '"':
                in_double = True
                out.append(ch)
                i += 1
            elif ch == "-" and i + 1 < n and sql[i + 1] == "-":
                i += 2
                while i < n and sql[i] != "\n":
                    i += 1
            elif ch == "/" and i + 1 < n and sql[i + 1] == "*":
                i += 2
                while i + 1 < n and not (sql[i] == "*" and sql[i + 1] == "/"):
                    i += 1
                i = min(n, i + 2)
                out.append(" ")
            else:
                out.append(ch)
                i += 1
    return "".join(out)


def _strip_string_literals(sql: str) -> str:
    """Replace single-quoted string literals with empty quotes for keyword scanning."""
    out: list[str] = []
    i = 0
    n = len(sql)
    in_single = False
    while i < n:
        ch = sql[i]
        if in_single:
            if ch == "'" and i + 1 < n and sql[i + 1] == "'":
                i += 2
                continue
            if ch == "'":
                in_single = False
                out.append("'")
            i += 1
        else:
            if ch == "'":
                in_single = True
                out.append("'")
            else:
                out.append(ch)
            i += 1
    return "".join(out)


def _validate_readonly_sql(sql: str, export_dir: Path) -> str:
    """Validate that SQL is a single read-only SELECT/WITH query safe to run on export_dir."""
    if not sql or not sql.strip():
        raise ValueError("SQL query must not be empty.")

    cleaned = _strip_sql_comments(sql).strip()
    while cleaned.endswith(";"):
        cleaned = cleaned[:-1].rstrip()

    if not cleaned:
        raise ValueError("SQL query must not be empty.")

    unquoted = _strip_string_literals(cleaned)
    if ";" in unquoted:
        raise ValueError("Multiple SQL statements are not allowed.")

    first_token_match = re.match(r"^\s*([A-Za-z_]+)", unquoted)
    first_token = first_token_match.group(1).upper() if first_token_match else ""
    if first_token not in {"SELECT", "WITH"}:
        raise ValueError(
            f"Only read-only SELECT (or WITH ... SELECT) queries are allowed; got '{first_token or 'unknown'}'."
        )

    kw_match = _FORBIDDEN_SQL_KEYWORDS.search(unquoted)
    if kw_match:
        raise ValueError(
            f"Forbidden SQL keyword '{kw_match.group(1).upper()}' in read-only telemetry query."
        )

    fn_match = _FORBIDDEN_SQL_FUNCTIONS.search(unquoted)
    if fn_match:
        raise ValueError(
            f"Forbidden external/file-read SQL function '{fn_match.group(1)}' in telemetry query."
        )

    exp_root = export_dir.resolve()
    for m in _READ_PARQUET_CALL.finditer(cleaned):
        args_raw = m.group(1).strip()
        # Require explicit string literal path(s) inside read_parquet(...)
        literals = re.findall(r"'((?:''|[^'])*)'", args_raw)
        if not literals:
            raise ValueError("read_parquet() requires explicit string literal paths inside export_dir.")
        # Reject concatenation / dynamic expressions outside literals, commas, brackets, spaces
        remainder = re.sub(r"'((?:''|[^'])*)'", "", args_raw)
        # Allow optional named kwargs like union_by_name=true after comma, disallow function calls or ||
        if "||" in remainder or "(" in remainder:
            raise ValueError("Dynamic path expressions in read_parquet() are not allowed.")
        for raw_path in literals:
            path_str = raw_path.replace("''", "'").strip()
            if _URL_SCHEME_RE.match(path_str):
                raise ValueError(f"Remote URI '{path_str}' is forbidden in read_parquet().")
            if any(ch in path_str for ch in ("*", "?", "[")):
                # Check glob prefix stays inside export_dir
                base_str = re.split(r"[*?\[\]]", path_str, maxsplit=1)[0]
                candidate = (exp_root / base_str).resolve() if not Path(base_str).is_absolute() else Path(base_str).resolve()
            else:
                p = Path(path_str)
                candidate = (exp_root / p).resolve() if not p.is_absolute() else p.resolve()
            try:
                candidate.relative_to(exp_root)
            except ValueError as exc:
                raise ValueError(
                    f"read_parquet path '{path_str}' resolves outside export directory '{exp_root}'."
                ) from exc

    return cleaned


def _sanitize_view_name(component: str) -> str:
    """Convert an Elodin component name (e.g. 'ball.world_pos') to a valid SQL identifier."""
    sanitized = re.sub(r"[^A-Za-z0-9_]", "_", component)
    if sanitized and sanitized[0].isdigit():
        sanitized = f"t_{sanitized}"
    return sanitized


def _safe_float(val: Any) -> Optional[float]:
    """Convert numeric scalar to finite JSON-safe Python float, or None if NaN/Inf."""
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return f


def _to_json_primitive(val: Any) -> Any:
    """Convert DuckDB / numpy / Arrow scalars to plain JSON-serializable Python values."""
    if val is None or isinstance(val, (bool, int, str)):
        return val
    if isinstance(val, float):
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(val, (np.bool_,)):
        return bool(val)
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating,)):
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(val, (bytes, bytearray)):
        return val.hex()
    if isinstance(val, (list, tuple)):
        return [_to_json_primitive(x) for x in val]
    if isinstance(val, dict):
        return {str(k): _to_json_primitive(v) for k, v in val.items()}
    return str(val)


def ensure_parquet_export(
    db_path: Path,
    export_dir: Optional[Path] = None,
    elodin_db_bin: Optional[Path] = None,
) -> Path:
    """Export an Elodin DB to flattened Parquet files with monotonic microsecond timestamps.

    Reuses a cached export when `export_dir` already contains Parquet files newer than all
    files inside `db_path`.
    """
    db = Path(db_path).resolve()
    if not db.exists():
        raise FileNotFoundError(f"Elodin database path not found: {db}")

    out_dir = Path(export_dir).resolve() if export_dir is not None else (db.parent / f"{db.name}_parquet").resolve()
    meta_file = out_dir / ".elodin_export_meta.json"

    db_mtime = _newest_mtime(db)
    if out_dir.exists() and out_dir.is_dir():
        existing_parquets = list(out_dir.glob("*.parquet"))
        if existing_parquets:
            oldest_pq_mtime = min(p.stat().st_mtime for p in existing_parquets)
            source_matches = True
            if meta_file.exists():
                try:
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                    if meta.get("db_path") != str(db):
                        source_matches = False
                except Exception:
                    source_matches = False
            if source_matches and oldest_pq_mtime >= db_mtime:
                return out_dir

    bin_path = Path(elodin_db_bin).resolve() if elodin_db_bin is not None else find_binary("elodin-db")
    if bin_path is None or not bin_path.exists():
        raise FileNotFoundError(
            "elodin-db binary not found. Pass elodin_db_bin or install .tools/bin/elodin-db."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    # Remove any stale parquet files from a previous export before re-exporting
    for stale in out_dir.glob("*.parquet"):
        try:
            stale.unlink()
        except OSError:
            pass

    cmd = [
        str(bin_path),
        "export",
        "--format",
        "parquet",
        "--flatten",
        "--mono-us",
        "-o",
        str(out_dir),
        str(db),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=120)
    if proc.returncode != 0:
        err_msg = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"elodin-db export failed (exit={proc.returncode}): {err_msg}")

    if not list(out_dir.glob("*.parquet")):
        raise RuntimeError(f"elodin-db export succeeded but produced no .parquet files in {out_dir}")

    try:
        meta_file.write_text(
            json.dumps({"db_path": str(db), "db_mtime": db_mtime}),
            encoding="utf-8",
        )
    except OSError:
        pass

    return out_dir


def _resolve_parquet_path(exp_dir: Path, component: str) -> Path:
    """Resolve `<component>.parquet` inside `exp_dir` with case-insensitive fallback."""
    comp_clean = component[:-8] if component.lower().endswith(".parquet") else component
    exact = exp_dir / f"{comp_clean}.parquet"
    if exact.exists():
        return exact

    target_lower = comp_clean.lower()
    available = sorted(exp_dir.glob("*.parquet"))
    for path in available:
        if path.stem.lower() == target_lower:
            return path

    # Fallback: match sanitized underscore name (e.g. ball_world_pos -> ball.world_pos)
    for path in available:
        if _sanitize_view_name(path.stem).lower() == target_lower:
            return path

    names = [p.stem for p in available]
    raise FileNotFoundError(
        f"Component '{component}' not found in {exp_dir}. Available components: {names}"
    )


def _extract_time_us_array(tbl: pa.Table) -> np.ndarray:
    """Extract monotonic microsecond int64 timestamps from a PyArrow table."""
    if "time_us" in tbl.column_names:
        return tbl["time_us"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    if "time" in tbl.column_names:
        arr = tbl["time"].to_numpy(zero_copy_only=False)
        if np.issubdtype(arr.dtype, np.datetime64):
            return arr.astype("datetime64[us]").astype(np.int64)
        return arr.astype(np.int64)
    return np.arange(tbl.num_rows, dtype=np.int64)


def _load_tick_timing_context(exp_dir: Path) -> Optional[tuple[np.ndarray, np.ndarray, float]]:
    """Read Elodin globals.tick + globals.simulation_time_step if present and consistent.

    In Elodin v0.21.1, tick 0 (initial world state) and tick 1 (after 1st step) share the
    same `time_us = t0`, and each tick `k >= 1` is stamped at `t0 + (k - 1) * dt` (with
    microsecond truncation). Using `tick * dt` recovers exact physical simulation time.
    """
    tick_pq = exp_dir / "globals.tick.parquet"
    dt_pq = exp_dir / "globals.simulation_time_step.parquet"
    if not (tick_pq.exists() and dt_pq.exists()):
        return None
    try:
        dt_tbl = pq.read_table(dt_pq)
        dt_cols = [c for c in dt_tbl.column_names if c not in ("time_us", "time")]
        if not dt_cols or dt_tbl.num_rows == 0:
            return None
        dt = float(dt_tbl[dt_cols[0]][0].as_py())
        if not (math.isfinite(dt) and dt > 0.0):
            return None

        tick_tbl = pq.read_table(tick_pq)
        tick_cols = [c for c in tick_tbl.column_names if c not in ("time_us", "time")]
        if not tick_cols or tick_tbl.num_rows < 2:
            return None
        tick_tus = _extract_time_us_array(tick_tbl)
        ticks = tick_tbl[tick_cols[0]].to_numpy(zero_copy_only=False).astype(np.float64)

        # Verify Elodin v0.21.1 1-tick timestamp shift:
        # tick[0] == 0 and (time_us[1] - time_us[0]) * 1e-6 ≈ (tick[1] - 1) * dt
        expected_delta_s = (ticks[1] - 1.0) * dt
        observed_delta_s = float(tick_tus[1] - tick_tus[0]) * 1e-6
        tol = max(1e-4, 0.1 * dt)
        if ticks[0] == 0.0 and ticks[1] >= 1.0 and abs(observed_delta_s - expected_delta_s) <= tol:
            return tick_tus, ticks, dt
        return None
    except Exception:
        return None


def _compute_relative_time_s(
    exp_dir: Path,
    time_us: np.ndarray,
    tick_ctx: Optional[tuple[np.ndarray, np.ndarray, float]] = None,
) -> np.ndarray:
    """Compute relative simulation time in seconds starting at 0.0."""
    n = len(time_us)
    if n == 0:
        return np.array([], dtype=np.float64)

    ctx = tick_ctx if tick_ctx is not None else _load_tick_timing_context(exp_dir)
    if ctx is not None:
        tick_tus, ticks, dt = ctx
        if n == len(tick_tus) and np.array_equal(time_us, tick_tus):
            return (ticks * dt).astype(np.float64)
        t0_us = tick_tus[0]
        if n == 1:
            return np.array([0.0], dtype=np.float64)
        if time_us[0] == t0_us:
            rel = (time_us - t0_us).astype(np.float64) * 1e-6
            out = np.empty(n, dtype=np.float64)
            out[0] = 0.0
            out[1:] = rel[1:] + dt
            return out

    return (time_us - time_us[0]).astype(np.float64) * 1e-6


def load_component_table(
    db_path: Path,
    component: str,
    export_dir: Optional[Path] = None,
) -> dict[str, np.ndarray]:
    """Load an exported component Parquet file via PyArrow into numpy arrays.

    Returns:
        `{"time_s": np.ndarray, "time_us": np.ndarray, <col_name>: np.ndarray, ...}`
    """
    exp_dir = ensure_parquet_export(db_path, export_dir=export_dir)
    pq_path = _resolve_parquet_path(exp_dir, component)
    tbl = pq.read_table(pq_path)

    time_us = _extract_time_us_array(tbl)
    time_s = _compute_relative_time_s(exp_dir, time_us)

    result: dict[str, np.ndarray] = {
        "time_s": time_s,
        "time_us": time_us,
    }
    for col in tbl.column_names:
        if col == "time_us":
            continue
        arr = tbl[col].to_numpy(zero_copy_only=False)
        result[col] = np.asarray(arr)
    return result


def list_exported_components(
    db_path: Path,
    export_dir: Optional[Path] = None,
) -> list[dict[str, Any]]:
    """List all exported Parquet components with row counts, column names, and duration."""
    exp_dir = ensure_parquet_export(db_path, export_dir=export_dir)
    tick_ctx = _load_tick_timing_context(exp_dir)
    components: list[dict[str, Any]] = []

    for pq_path in sorted(exp_dir.glob("*.parquet")):
        tbl = pq.read_table(pq_path)
        time_us = _extract_time_us_array(tbl)
        time_s = _compute_relative_time_s(exp_dir, time_us, tick_ctx=tick_ctx)
        duration_s = float(time_s[-1] - time_s[0]) if len(time_s) >= 2 else 0.0
        components.append(
            {
                "component": pq_path.stem,
                "rows": int(tbl.num_rows),
                "columns": list(tbl.column_names),
                "duration_s": duration_s,
            }
        )
    return components


def query_telemetry_duckdb(
    db_path: Path,
    sql: str,
    max_rows: int = 100,
    export_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Execute a sandboxed read-only DuckDB SELECT query across exported telemetry views.

    Every exported `<component>.parquet` is registered both under its sanitized view name
    (dots replaced by underscores, e.g. `ball_world_pos`) and under its quoted component name
    (e.g. `"ball.world_pos"`), with an extra `time_s` column appended for convenience.
    """
    if max_rows < 1:
        raise ValueError("max_rows must be >= 1.")

    exp_dir = ensure_parquet_export(db_path, export_dir=export_dir)
    cleaned_sql = _validate_readonly_sql(sql, exp_dir)
    tick_ctx = _load_tick_timing_context(exp_dir)

    con = duckdb.connect(":memory:")
    available_tables: list[str] = []
    registered_refs: list[pa.Table] = []
    try:
        for pq_path in sorted(exp_dir.glob("*.parquet")):
            comp_name = pq_path.stem
            sanitized = _sanitize_view_name(comp_name)
            tbl = pq.read_table(pq_path)
            if "time_s" not in tbl.column_names:
                time_us = _extract_time_us_array(tbl)
                time_s = _compute_relative_time_s(exp_dir, time_us, tick_ctx=tick_ctx)
                tbl = tbl.append_column("time_s", pa.array(time_s, type=pa.float64()))
            registered_refs.append(tbl)
            con.register(sanitized, tbl)
            if sanitized != comp_name:
                con.register(comp_name, tbl)
            available_tables.append(sanitized)

        # Defense-in-depth engine lockdown: confine any file access strictly to exp_dir
        # and prevent external network/filesystem access or extension loading.
        escaped_dir = str(exp_dir.resolve()).replace("'", "''")
        con.execute("SET allow_community_extensions = false;")
        con.execute("SET autoinstall_known_extensions = false;")
        con.execute(f"SET allowed_directories = ['{escaped_dir}'];")
        con.execute("SET enable_external_access = false;")
        con.execute("SET lock_configuration = true;")

        cursor = con.execute(cleaned_sql)
        columns = [desc[0] for desc in (cursor.description or [])]
        fetched = cursor.fetchmany(max_rows + 1)
        truncated = len(fetched) > max_rows
        if truncated:
            fetched = fetched[:max_rows]
        rows = [[_to_json_primitive(cell) for cell in row] for row in fetched]

        return {
            "columns": columns,
            "rows": rows,
            "row_count": len(rows),
            "truncated": truncated,
            "available_tables": available_tables,
        }
    finally:
        con.close()


def summarize_component(
    db_path: Path,
    component: str,
    downsample_points: int = 200,
    export_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Compute bounded per-column summary statistics and optional evenly downsampled series."""
    exp_dir = ensure_parquet_export(db_path, export_dir=export_dir)
    pq_path = _resolve_parquet_path(exp_dir, component)
    table = load_component_table(db_path, pq_path.stem, export_dir=exp_dir)

    time_s = table["time_s"]
    row_count = int(len(time_s))
    duration_s = float(time_s[-1] - time_s[0]) if row_count >= 2 else 0.0

    col_stats: dict[str, dict[str, Any]] = {}
    numeric_series: dict[str, np.ndarray] = {}

    for col, raw_arr in table.items():
        if col in ("time_s", "time_us"):
            continue
        if not (np.issubdtype(raw_arr.dtype, np.number) or np.issubdtype(raw_arr.dtype, np.bool_)):
            continue

        arr = raw_arr.astype(np.float64, copy=False)
        numeric_series[col] = arr
        has_nan = bool(np.isnan(arr).any()) if row_count > 0 else False
        has_inf = bool(np.isinf(arr).any()) if row_count > 0 else False
        finite_mask = np.isfinite(arr)
        finite_vals = arr[finite_mask]

        if len(finite_vals) > 0:
            finite_idx = np.flatnonzero(finite_mask)
            min_pos = int(np.argmin(finite_vals))
            max_pos = int(np.argmax(finite_vals))
            min_val = float(finite_vals[min_pos])
            max_val = float(finite_vals[max_pos])
            mean_val = float(np.mean(finite_vals))
            std_val = float(np.std(finite_vals))
            argmin_t = float(time_s[finite_idx[min_pos]])
            argmax_t = float(time_s[finite_idx[max_pos]])
        else:
            min_val = max_val = mean_val = std_val = argmin_t = argmax_t = None

        initial_val = _safe_float(arr[0]) if row_count > 0 else None
        final_val = _safe_float(arr[-1]) if row_count > 0 else None

        col_stats[col] = {
            "min": min_val,
            "max": max_val,
            "mean": mean_val,
            "std": std_val,
            "initial": initial_val,
            "final": final_val,
            "argmin_t": argmin_t,
            "argmax_t": argmax_t,
            "has_nan": has_nan,
            "has_inf": has_inf,
            "row_count": row_count,
            "duration_s": duration_s,
        }

    downsampled: Optional[dict[str, Any]] = None
    if downsample_points > 0 and row_count > 0:
        if row_count <= downsample_points:
            idx = np.arange(row_count, dtype=int)
        else:
            idx = np.unique(np.linspace(0, row_count - 1, downsample_points).round().astype(int))
        downsampled = {
            "t": [float(time_s[i]) for i in idx],
            "series": {
                col: [_safe_float(arr[i]) for i in idx]
                for col, arr in numeric_series.items()
            },
        }

    return {
        "component": pq_path.stem,
        "row_count": row_count,
        "duration_s": duration_s,
        "columns": col_stats,
        "downsampled": downsampled,
    }


# ---------------------------------------------------------------------------
# Shared column & spatial extraction helpers used across analysis modules
# ---------------------------------------------------------------------------

_ALIAS_MAP: dict[str, tuple[str, ...]] = {
    "wx": ("ωx", "wx", "omega_x"),
    "wy": ("ωy", "wy", "omega_y"),
    "wz": ("ωz", "wz", "omega_z"),
    "ωx": ("ωx", "wx", "omega_x"),
    "ωy": ("ωy", "wy", "omega_y"),
    "ωz": ("ωz", "wz", "omega_z"),
    "tx": ("τx", "tx", "tau_x"),
    "ty": ("τy", "ty", "tau_y"),
    "tz": ("τz", "tz", "tau_z"),
    "τx": ("τx", "tx", "tau_x"),
    "τy": ("τy", "ty", "tau_y"),
    "τz": ("τz", "tz", "tau_z"),
    "vx": ("x", "vx"),
    "vy": ("y", "vy"),
    "vz": ("z", "vz"),
}


def resolve_column_name(
    table: dict[str, np.ndarray],
    column: str,
    component: Optional[str] = None,
) -> str:
    """Resolve a full or short suffix column name inside a loaded component table."""
    if column in table:
        return column

    data_cols = [c for c in table.keys() if c not in ("time_s", "time_us")]
    col_lower = column.lower()

    # Exact case-insensitive match
    for c in data_cols:
        if c.lower() == col_lower:
            return c

    # Direct <component>_<column> match
    if component:
        prefixed = f"{component}_{column}".lower()
        for c in data_cols:
            if c.lower() == prefixed:
                return c

    # Candidate aliases (e.g. wx -> ωx, vz -> z)
    candidates = _ALIAS_MAP.get(col_lower, (column,))
    for cand in candidates:
        cand_lower = cand.lower()
        for c in data_cols:
            if c.lower().endswith(f"_{cand_lower}") or c.lower().endswith(f".{cand_lower}"):
                return c

    # Scalar component single-column convenience (e.g. column="value" or component name)
    if len(data_cols) == 1 and col_lower in ("value", "val", "0", (component or "").lower()):
        return data_cols[0]

    raise KeyError(
        f"Column '{column}' not found in component '{component or ''}'. Available columns: {data_cols}"
    )


def extract_spatial_pos(
    table: dict[str, np.ndarray],
    component: Optional[str] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract (pos_xyz [N, 3], quat_xyzw [N, 4]) from a WorldPos component table."""
    x = table[resolve_column_name(table, "x", component)].astype(np.float64, copy=False)
    y = table[resolve_column_name(table, "y", component)].astype(np.float64, copy=False)
    z = table[resolve_column_name(table, "z", component)].astype(np.float64, copy=False)
    pos = np.column_stack([x, y, z])

    q0 = table[resolve_column_name(table, "q0", component)].astype(np.float64, copy=False)
    q1 = table[resolve_column_name(table, "q1", component)].astype(np.float64, copy=False)
    q2 = table[resolve_column_name(table, "q2", component)].astype(np.float64, copy=False)
    q3 = table[resolve_column_name(table, "q3", component)].astype(np.float64, copy=False)
    quat = np.column_stack([q0, q1, q2, q3])
    return pos, quat


def extract_spatial_vel(
    table: dict[str, np.ndarray],
    component: Optional[str] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract (vel_xyz [N, 3], omega_xyz [N, 3]) from a WorldVel component table."""
    vx = table[resolve_column_name(table, "x", component)].astype(np.float64, copy=False)
    vy = table[resolve_column_name(table, "y", component)].astype(np.float64, copy=False)
    vz = table[resolve_column_name(table, "z", component)].astype(np.float64, copy=False)
    vel = np.column_stack([vx, vy, vz])

    wx = table[resolve_column_name(table, "ωx", component)].astype(np.float64, copy=False)
    wy = table[resolve_column_name(table, "ωy", component)].astype(np.float64, copy=False)
    wz = table[resolve_column_name(table, "ωz", component)].astype(np.float64, copy=False)
    omega = np.column_stack([wx, wy, wz])
    return vel, omega


def extract_inertia_data(
    db_path: Path,
    entity: str,
    export_dir: Optional[Path] = None,
) -> Optional[dict[str, np.ndarray]]:
    """Extract Elodin SpatialInertia (`[Ixx, Iyy, Izz, Ixy, Ixz, Iyz, mass]`) if present."""
    comp = f"{entity}.inertia"
    try:
        tbl = load_component_table(db_path, comp, export_dir=export_dir)
    except FileNotFoundError:
        return None

    data_cols = [c for c in tbl.keys() if c not in ("time_s", "time_us")]
    if len(data_cols) < 7:
        return None

    # Sort or resolve indices 0..6 deterministically
    vals = []
    for idx in range(7):
        col = resolve_column_name(tbl, str(idx), comp)
        vals.append(tbl[col].astype(np.float64, copy=False))
    arr = np.column_stack(vals)  # shape (N, 7)
    return {
        "time_s": tbl["time_s"],
        "inertia_diag": arr[:, 0:3],
        "inertia_off_diag": arr[:, 3:6],
        "mass": arr[:, 6],
    }
