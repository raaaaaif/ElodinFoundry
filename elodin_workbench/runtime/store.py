"""Durable SQLite execution store supporting pause, cancellation, and exact interruption resume."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from elodin_workbench.safety import scrub_dict


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;

CREATE TABLE IF NOT EXISTS tasks (
    task_id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL,
    workspace_dir TEXT NOT NULL,
    objective TEXT NOT NULL,
    status TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    budget_usd REAL NOT NULL,
    spent_usd REAL NOT NULL DEFAULT 0.0,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    cached_input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    step_count INTEGER NOT NULL DEFAULT 0,
    contract_json TEXT NOT NULL,
    messages_json TEXT NOT NULL DEFAULT '[]',
    final_answer TEXT DEFAULT '',
    clarification_question TEXT DEFAULT '',
    error TEXT DEFAULT '',
    verification_passed INTEGER DEFAULT NULL,
    verification_json TEXT DEFAULT '{}',
    cancel_requested INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS steps (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT NOT NULL,
    step_index INTEGER NOT NULL,
    kind TEXT NOT NULL,
    tool_name TEXT,
    arguments_json TEXT,
    result_json TEXT,
    error TEXT,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    cached_input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0.0,
    latency_ms REAL NOT NULL DEFAULT 0.0,
    created_at TEXT NOT NULL,
    FOREIGN KEY(task_id) REFERENCES tasks(task_id)
);

CREATE TABLE IF NOT EXISTS sim_runs (
    run_id TEXT PRIMARY KEY,
    task_id TEXT,
    workspace_id TEXT NOT NULL,
    sim_path TEXT NOT NULL,
    db_path TEXT NOT NULL,
    sim_sha256 TEXT NOT NULL,
    success INTEGER NOT NULL,
    wall_time_s REAL NOT NULL,
    cranelift_ms REAL,
    params_json TEXT NOT NULL DEFAULT '{}',
    components_json TEXT NOT NULL DEFAULT '[]',
    schematic_path TEXT DEFAULT '',
    metrics_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS artifacts (
    artifact_id TEXT PRIMARY KEY,
    task_id TEXT,
    workspace_id TEXT NOT NULL,
    run_id TEXT,
    kind TEXT NOT NULL,
    title TEXT NOT NULL,
    path TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS checkpoints (
    checkpoint_id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL,
    task_id TEXT,
    label TEXT NOT NULL,
    snapshot_dir TEXT NOT NULL,
    files_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);
"""


class DurableStore:
    """Thread-safe SQLite persistence for durable, resumable agent execution."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as conn:
            conn.executescript(SCHEMA_SQL)

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def create_task(
        self,
        *,
        task_id: str,
        workspace_id: str,
        workspace_dir: str,
        objective: str,
        provider: str,
        model: str,
        budget_usd: float,
        contract: dict[str, Any],
    ) -> dict[str, Any]:
        now = utc_now()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO tasks (
                    task_id, workspace_id, workspace_dir, objective, status,
                    provider, model, budget_usd, contract_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, 'pending', ?, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    workspace_id,
                    workspace_dir,
                    objective,
                    provider,
                    model,
                    float(budget_usd),
                    json.dumps(scrub_dict(contract)),
                    now,
                    now,
                ),
            )
        return self.get_task(task_id) or {}

    def get_task(self, task_id: str) -> Optional[dict[str, Any]]:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM tasks WHERE task_id = ?", (task_id,)).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["contract"] = json.loads(d.pop("contract_json") or "{}")
        d["messages"] = json.loads(d.pop("messages_json") or "[]")
        d["verification"] = json.loads(d.pop("verification_json") or "{}")
        d["cancel_requested"] = bool(d["cancel_requested"])
        if d["verification_passed"] is not None:
            d["verification_passed"] = bool(d["verification_passed"])
        return d

    def list_tasks(self, workspace_id: Optional[str] = None, limit: int = 50) -> list[dict[str, Any]]:
        with self._conn() as conn:
            if workspace_id:
                rows = conn.execute(
                    "SELECT * FROM tasks WHERE workspace_id = ? ORDER BY created_at DESC LIMIT ?",
                    (workspace_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM tasks ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["contract"] = json.loads(d.pop("contract_json") or "{}")
            d.pop("messages_json", None)
            d["verification"] = json.loads(d.pop("verification_json") or "{}")
            d["cancel_requested"] = bool(d["cancel_requested"])
            if d["verification_passed"] is not None:
                d["verification_passed"] = bool(d["verification_passed"])
            out.append(d)
        return out

    def update_task(self, task_id: str, **fields: Any) -> None:
        if not fields:
            return
        mapped: dict[str, Any] = {}
        for k, v in fields.items():
            if k == "contract":
                mapped["contract_json"] = json.dumps(scrub_dict(v))
            elif k == "messages":
                mapped["messages_json"] = json.dumps(scrub_dict(v))
            elif k == "verification":
                mapped["verification_json"] = json.dumps(scrub_dict(v))
            elif k == "verification_passed":
                mapped["verification_passed"] = None if v is None else (1 if v else 0)
            elif k == "cancel_requested":
                mapped["cancel_requested"] = 1 if v else 0
            else:
                mapped[k] = scrub_dict(v)
        mapped["updated_at"] = utc_now()
        cols = ", ".join(f"{k} = ?" for k in mapped)
        vals = list(mapped.values()) + [task_id]
        with self._conn() as conn:
            conn.execute(f"UPDATE tasks SET {cols} WHERE task_id = ?", vals)

    def request_cancel(self, task_id: str) -> None:
        self.update_task(task_id, cancel_requested=True)

    def is_cancel_requested(self, task_id: str) -> bool:
        with self._conn() as conn:
            row = conn.execute("SELECT cancel_requested FROM tasks WHERE task_id = ?", (task_id,)).fetchone()
        return bool(row and row["cancel_requested"])

    def add_step(
        self,
        *,
        task_id: str,
        step_index: int,
        kind: str,
        tool_name: Optional[str] = None,
        arguments: Optional[dict[str, Any]] = None,
        result: Optional[dict[str, Any]] = None,
        error: Optional[str] = None,
        input_tokens: int = 0,
        cached_input_tokens: int = 0,
        output_tokens: int = 0,
        cost_usd: float = 0.0,
        latency_ms: float = 0.0,
    ) -> int:
        now = utc_now()
        with self._conn() as conn:
            cur = conn.execute(
                """
                INSERT INTO steps (
                    task_id, step_index, kind, tool_name, arguments_json, result_json, error,
                    input_tokens, cached_input_tokens, output_tokens, cost_usd, latency_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    step_index,
                    kind,
                    tool_name,
                    json.dumps(scrub_dict(arguments)) if arguments is not None else None,
                    json.dumps(scrub_dict(result)) if result is not None else None,
                    str(scrub_dict(error)) if error is not None else None,
                    int(input_tokens),
                    int(cached_input_tokens),
                    int(output_tokens),
                    float(cost_usd),
                    float(latency_ms),
                    now,
                ),
            )
            return int(cur.lastrowid)

    def get_steps(self, task_id: str) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM steps WHERE task_id = ? ORDER BY id ASC", (task_id,)
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["arguments"] = json.loads(d.pop("arguments_json") or "null")
            d["result"] = json.loads(d.pop("result_json") or "null")
            out.append(d)
        return out

    def record_sim_run(
        self,
        *,
        run_id: str,
        task_id: Optional[str],
        workspace_id: str,
        sim_path: str,
        db_path: str,
        sim_sha256: str,
        success: bool,
        wall_time_s: float,
        cranelift_ms: Optional[float] = None,
        params: Optional[dict[str, Any]] = None,
        components: Optional[list[str]] = None,
        schematic_path: str = "",
        metrics: Optional[dict[str, Any]] = None,
    ) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO sim_runs (
                    run_id, task_id, workspace_id, sim_path, db_path, sim_sha256,
                    success, wall_time_s, cranelift_ms, params_json, components_json,
                    schematic_path, metrics_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    task_id,
                    workspace_id,
                    sim_path,
                    db_path,
                    sim_sha256,
                    1 if success else 0,
                    float(wall_time_s),
                    cranelift_ms,
                    json.dumps(scrub_dict(params or {})),
                    json.dumps(components or []),
                    schematic_path,
                    json.dumps(scrub_dict(metrics or {})),
                    utc_now(),
                ),
            )

    def list_sim_runs(self, workspace_id: Optional[str] = None, limit: int = 100) -> list[dict[str, Any]]:
        with self._conn() as conn:
            if workspace_id:
                rows = conn.execute(
                    "SELECT * FROM sim_runs WHERE workspace_id = ? ORDER BY created_at DESC LIMIT ?",
                    (workspace_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM sim_runs ORDER BY created_at DESC LIMIT ?", (limit,)
                ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["success"] = bool(d["success"])
            d["params"] = json.loads(d.pop("params_json") or "{}")
            d["components"] = json.loads(d.pop("components_json") or "[]")
            d["metrics"] = json.loads(d.pop("metrics_json") or "{}")
            out.append(d)
        return out

    def get_sim_run(self, run_id: str) -> Optional[dict[str, Any]]:
        with self._conn() as conn:
            r = conn.execute("SELECT * FROM sim_runs WHERE run_id = ?", (run_id,)).fetchone()
        if not r:
            return None
        d = dict(r)
        d["success"] = bool(d["success"])
        d["params"] = json.loads(d.pop("params_json") or "{}")
        d["components"] = json.loads(d.pop("components_json") or "[]")
        d["metrics"] = json.loads(d.pop("metrics_json") or "{}")
        return d

    def record_artifact(
        self,
        *,
        artifact_id: str,
        workspace_id: str,
        kind: str,
        title: str,
        path: str,
        task_id: Optional[str] = None,
        run_id: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO artifacts (
                    artifact_id, task_id, workspace_id, run_id, kind, title, path, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    artifact_id,
                    task_id,
                    workspace_id,
                    run_id,
                    kind,
                    title,
                    path,
                    json.dumps(scrub_dict(metadata or {})),
                    utc_now(),
                ),
            )

    def list_artifacts(
        self, workspace_id: Optional[str] = None, task_id: Optional[str] = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        with self._conn() as conn:
            if task_id:
                rows = conn.execute(
                    "SELECT * FROM artifacts WHERE task_id = ? ORDER BY created_at DESC LIMIT ?",
                    (task_id, limit),
                ).fetchall()
            elif workspace_id:
                rows = conn.execute(
                    "SELECT * FROM artifacts WHERE workspace_id = ? ORDER BY created_at DESC LIMIT ?",
                    (workspace_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM artifacts ORDER BY created_at DESC LIMIT ?", (limit,)
                ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["metadata"] = json.loads(d.pop("metadata_json") or "{}")
            out.append(d)
        return out

    def record_checkpoint(
        self,
        *,
        checkpoint_id: str,
        workspace_id: str,
        label: str,
        snapshot_dir: str,
        files: list[str],
        task_id: Optional[str] = None,
    ) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO checkpoints (
                    checkpoint_id, workspace_id, task_id, label, snapshot_dir, files_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (checkpoint_id, workspace_id, task_id, label, snapshot_dir, json.dumps(files), utc_now()),
            )

    def list_checkpoints(self, workspace_id: str) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM checkpoints WHERE workspace_id = ? ORDER BY created_at DESC",
                (workspace_id,),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["files"] = json.loads(d.pop("files_json") or "[]")
            out.append(d)
        return out
