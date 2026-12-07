"""Real Elodin v0.21.1 execution bridge: isolated sims, elodin-db, Monte Carlo, and native Editor."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from elodin_workbench.config import WorkbenchConfig
from elodin_workbench.safety import redact_secrets

_PORT_LOCK = threading.Lock()
_NEXT_PORT = 13200


def allocate_port_pair(start: int = 13200, end: int = 29000) -> tuple[int, int]:
    """Thread-safe monotonic allocator for a free 4-port block (P..P+3) for Impeller (P), HTTP (P+1), and gRPC (P+2)."""
    global _NEXT_PORT
    stride = 4
    with _PORT_LOCK:
        total_slots = max(1, (end - start) // stride)
        for _ in range(total_slots):
            port = _NEXT_PORT
            _NEXT_PORT += stride
            if _NEXT_PORT + stride > end:
                _NEXT_PORT = start
            sockets = [socket.socket(socket.AF_INET, socket.SOCK_STREAM) for _ in range(stride)]
            try:
                for offset, sock in enumerate(sockets):
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    sock.bind(("127.0.0.1", port + offset))
                return port, port + 1
            except OSError:
                continue
            finally:
                for sock in sockets:
                    sock.close()
    raise RuntimeError("Failed to allocate a free consecutive port block (P..P+3) for Elodin.")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class RunResult:
    run_id: str
    success: bool
    sim_path: str
    db_path: str
    port: int
    exit_code: int
    wall_time_s: float
    cranelift_ms: Optional[float] = None
    sim_sha256: str = ""
    components: list[str] = field(default_factory=list)
    stdout_tail: str = ""
    stderr_tail: str = ""
    error: Optional[str] = None
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "success": self.success,
            "sim_path": self.sim_path,
            "db_path": self.db_path,
            "port": self.port,
            "exit_code": self.exit_code,
            "wall_time_s": round(self.wall_time_s, 4),
            "cranelift_ms": self.cranelift_ms,
            "sim_sha256": self.sim_sha256,
            "components": self.components,
            "stdout_tail": self.stdout_tail,
            "stderr_tail": self.stderr_tail,
            "error": self.error,
            "params": self.params,
        }


class ElodinRunner:
    """Executes real upstream Elodin simulations, DB commands, and Editor captures safely."""

    def __init__(self, config: WorkbenchConfig):
        self.config = config

    def _run_proc(
        self,
        cmd: list[str],
        *,
        cwd: Path,
        env_extra: Optional[dict[str, str]] = None,
        timeout: int = 120,
    ) -> tuple[int, str, str, float]:
        env = self.config.build_subprocess_env()
        if env_extra:
            env.update(env_extra)
        t0 = time.perf_counter()
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
            return proc.returncode, redact_secrets(stdout), redact_secrets(stderr), time.perf_counter() - t0
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            time.sleep(0.5)
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout, stderr = proc.communicate()
            return (
                -15,
                redact_secrets(stdout),
                redact_secrets(stderr) + f"\n[TIMEOUT after {timeout}s]",
                time.perf_counter() - t0,
            )

    def inspect_components_schema(self, sim_path: Path, timeout: int = 30) -> dict[str, Any]:
        """Run `python sim.py components` to discover real ECS schema without running ticks."""
        sim_path = sim_path.resolve()
        rc, out, err, elapsed = self._run_proc(
            [str(self.config.python_bin), str(sim_path), "components"],
            cwd=sim_path.parent,
            timeout=timeout,
        )
        if rc != 0:
            return {"ok": False, "exit_code": rc, "error": (err or out)[-1200:], "elapsed_s": round(elapsed, 3)}
        # Find JSON object in stdout (Elodin may print `convert name ...` before JSON)
        match = re.search(r"(\{.*\})", out, re.DOTALL)
        if not match:
            return {"ok": False, "exit_code": rc, "error": f"No JSON in components output: {out[-500:]}"}
        try:
            parsed = json.loads(match.group(1))
            parsed["ok"] = True
            parsed["elapsed_s"] = round(elapsed, 3)
            return parsed
        except json.JSONDecodeError as exc:
            return {"ok": False, "exit_code": rc, "error": f"JSON parse error: {exc}"}

    def run_simulation(
        self,
        sim_path: Path,
        *,
        db_path: Path,
        run_id: str,
        max_ticks: Optional[int] = None,
        params_env: Optional[dict[str, Any]] = None,
        backend: Optional[str] = None,
        timeout: Optional[int] = None,
        clean_db: bool = True,
    ) -> RunResult:
        """Execute an Elodin simulation headlessly into an isolated DB on an ephemeral port pair."""
        sim_path = sim_path.resolve()
        db_path = db_path.resolve()
        if clean_db and db_path.exists():
            shutil.rmtree(db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)

        port, _asset_port = allocate_port_pair()
        env_extra: dict[str, str] = {
            "ELODIN_DB_PATH": str(db_path),
            "ELODIN_WORKBENCH_DB_PATH": str(db_path),
            "ELODIN_WORKBENCH_INTERACTIVE": "0",
        }
        if max_ticks is not None:
            env_extra["ELODIN_WORKBENCH_MAX_TICKS"] = str(int(max_ticks))
        if backend:
            env_extra["ELODIN_BACKEND"] = backend
        if params_env:
            env_extra["ELODIN_WORKBENCH_PARAMS_JSON"] = json.dumps(params_env)
            for k, v in params_env.items():
                safe_k = re.sub(r"[^A-Za-z0-9_]", "_", str(k)).upper()
                env_extra[f"SIM_PARAM_{safe_k}"] = str(v)

        # Wrap execution via a thin bootstrapper that guarantees db_path & interactive=False even if
        # an unfamiliar upstream/user sim.py did not wire ELODIN_DB_PATH or left interactive=True!
        wrapper_code = r"""
import os, runpy, sys
import elodin as el

_orig_run = el.World.run
def _patched_run(self, *args, **kwargs):
    db_override = os.environ.get("ELODIN_WORKBENCH_DB_PATH")
    if db_override:
        kwargs["db_path"] = db_override
    if os.environ.get("ELODIN_WORKBENCH_INTERACTIVE") == "0":
        kwargs["interactive"] = False
    mt = os.environ.get("ELODIN_WORKBENCH_MAX_TICKS")
    if mt:
        kwargs["max_ticks"] = int(mt)
    elif kwargs.get("max_ticks") is None:
        # Prevent infinite headless hang if user sim omitted max_ticks
        kwargs["max_ticks"] = 600
    backend = os.environ.get("ELODIN_BACKEND")
    if backend and "backend" not in kwargs:
        kwargs["backend"] = backend
    return _orig_run(self, *args, **kwargs)

el.World.run = _patched_run

sim_file = sys.argv[1]
sys.path.insert(0, os.path.dirname(os.path.abspath(sim_file)))
sys.argv = [sim_file] + sys.argv[2:]
runpy.run_path(sim_file, run_name="__main__")
"""
        cmd = [
            str(self.config.python_bin),
            "-c",
            wrapper_code,
            str(sim_path),
            "run",
            "--no-s10",
            f"127.0.0.1:{port}",
        ]
        rc, out, err, wall_s = self._run_proc(
            cmd,
            cwd=sim_path.parent,
            env_extra=env_extra,
            timeout=timeout or self.config.sim_timeout_seconds,
        )

        # Parse Cranelift compile time if emitted
        cranelift_ms = None
        m = re.search(r"\[elodin-cranelift\].*total=([0-9.]+)ms", out + "\n" + err)
        if m:
            cranelift_ms = float(m.group(1))

        db_ready = db_path.exists() and (db_path / "db_state").exists()
        comps: list[str] = []
        if db_ready:
            comps = self.list_db_components(db_path)

        success = rc == 0 and db_ready and len(comps) > 0
        error_msg = None
        if not success:
            error_msg = (err.strip() or out.strip() or f"Exit code {rc}, db_ready={db_ready}")[-1600:]

        return RunResult(
            run_id=run_id,
            success=success,
            sim_path=str(sim_path),
            db_path=str(db_path),
            port=port,
            exit_code=rc,
            wall_time_s=wall_s,
            cranelift_ms=cranelift_ms,
            sim_sha256=sha256_file(sim_path) if sim_path.exists() else "",
            components=comps,
            stdout_tail=out[-1000:],
            stderr_tail=err[-1500:],
            error=error_msg,
            params=params_env or {},
        )

    def dry_trace_simulation(
        self,
        sim_path: Path,
        *,
        max_ticks: int = 2,
        timeout: int = 25,
    ) -> RunResult:
        """Run a fast isolated 2-tick dry trace in a temporary directory (auto-cleaned) to catch JAX/Cranelift errors."""
        tmp_dir = Path(tempfile.mkdtemp(prefix="elodin_dry_trace_"))
        try:
            return self.run_simulation(
                sim_path,
                db_path=tmp_dir / "db",
                run_id="dry_trace",
                max_ticks=max_ticks,
                timeout=timeout,
                clean_db=True,
            )
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def list_db_components(self, db_path: Path) -> list[str]:
        if not self.config.elodin_db_bin:
            return []
        rc, out, _err, _ = self._run_proc(
            [str(self.config.elodin_db_bin), "list-components", str(db_path)],
            cwd=db_path.parent,
            timeout=30,
        )
        if rc != 0:
            return []
        lines = []
        for raw in out.splitlines():
            s = raw.strip()
            if not s or " INFO " in s or " WARN " in s or " ERROR " in s:
                continue
            if re.match(r"^\d{4}-\d{2}-\d{2}", s):
                continue
            lines.append(s)
        return lines

    def db_info(self, db_path: Path) -> dict[str, Any]:
        if not self.config.elodin_db_bin:
            return {"ok": False, "error": "elodin-db binary not found"}
        rc, out, err, _ = self._run_proc(
            [str(self.config.elodin_db_bin), "info", str(db_path)],
            cwd=db_path.parent,
            timeout=30,
        )
        comps = self.list_db_components(db_path)
        has_assets = (db_path / "assets").exists()
        schematics = []
        if (db_path / "assets" / "schematics").exists():
            schematics = [p.name for p in (db_path / "assets" / "schematics").glob("*")]
        return {
            "ok": rc == 0,
            "db_path": str(db_path),
            "info_text": out.strip()[-2000:],
            "error": err.strip()[-500:] if rc != 0 else None,
            "components": comps,
            "component_count": len(comps),
            "has_assets": has_assets,
            "schematics": schematics,
        }

    def db_query_eql(
        self,
        db_path: Path,
        eql: str,
        *,
        limit: str = "50",
        offset: Optional[str] = None,
        flatten: bool = True,
        output_format: str = "csv",
    ) -> dict[str, Any]:
        """Run offline `elodin-db query --eql` with bounded output."""
        if not self.config.elodin_db_bin:
            return {"ok": False, "error": "elodin-db binary not found"}
        cmd = [
            str(self.config.elodin_db_bin),
            "query",
            "--eql",
            eql,
            "--limit",
            str(limit),
            "-f",
            output_format,
            "--time-format",
            "seconds",
        ]
        if offset is not None:
            cmd.extend(["--offset", str(offset)])
        if flatten:
            cmd.append("--flatten")
        cmd.append(str(db_path))
        rc, out, err, elapsed = self._run_proc(cmd, cwd=db_path.parent, timeout=30)
        # Filter tracing log lines that sometimes appear on stdout/stderr
        data_lines = [
            ln
            for ln in out.splitlines()
            if ln.strip() and not re.match(r"^\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:", ln.strip())
        ]
        return {
            "ok": rc == 0,
            "eql": eql,
            "format": output_format,
            "elapsed_s": round(elapsed, 3),
            "data": "\n".join(data_lines)[:6000],
            "row_lines": max(0, len(data_lines) - 1),
            "error": err.strip()[-800:] if rc != 0 else None,
        }

    def capture_native_editor_screenshot(
        self,
        db_path: Path,
        out_png: Path,
        *,
        schematic_path: Optional[Path] = None,
        delay_s: int = 6,
        sim_time_s: Optional[float] = None,
        timeout: int = 60,
    ) -> dict[str, Any]:
        """Capture a real Metal/GPU-rendered 3D screenshot from the native Elodin Editor."""
        if not self.config.elodin_bin:
            return {"ok": False, "error": "elodin binary not found"}
        db_path = db_path.resolve()
        out_png = out_png.resolve()
        out_png.parent.mkdir(parents=True, exist_ok=True)
        if out_png.exists():
            out_png.unlink()

        port, _ = allocate_port_pair()
        cmd = [
            str(self.config.elodin_bin),
            "editor",
            "--addr",
            f"127.0.0.1:{port}",
            "--offline",
        ]
        if schematic_path and schematic_path.exists():
            cmd.extend(["--schematic", str(schematic_path.resolve())])
        cmd.append(str(db_path))

        env_extra = {
            "ELODIN_SCREENSHOT": str(out_png),
            "ELODIN_SCREENSHOT_DELAY": str(int(delay_s)),
            "ELODIN_SCREENSHOT_EXIT": "1",
            # Explicit ELODIN_SCREENSHOT_TIME avoids blank swapchain frame-0 captures on Metal
            "ELODIN_SCREENSHOT_TIME": str(sim_time_s if sim_time_s is not None else 0.5),
        }

        rc, out, err, elapsed = self._run_proc(
            cmd,
            cwd=db_path.parent,
            env_extra=env_extra,
            timeout=timeout,
        )
        exists = out_png.exists() and out_png.stat().st_size > 1000
        return {
            "ok": exists,
            "png_path": str(out_png) if exists else None,
            "size_bytes": out_png.stat().st_size if exists else 0,
            "elapsed_s": round(elapsed, 2),
            "exit_code": rc,
            "error": None if exists else (err or out)[-800:],
        }

    def launch_native_editor(
        self,
        db_path: Path,
        *,
        schematic_path: Optional[Path] = None,
    ) -> dict[str, Any]:
        """Spawn the interactive native Elodin 3D Editor detached for the user."""
        if not self.config.elodin_bin:
            return {"ok": False, "error": "elodin binary not found"}
        port, _ = allocate_port_pair()
        cmd = [str(self.config.elodin_bin), "editor", "--addr", f"127.0.0.1:{port}", "--offline"]
        if schematic_path and schematic_path.exists():
            cmd.extend(["--schematic", str(schematic_path.resolve())])
        cmd.append(str(db_path.resolve()))
        env = self.config.build_subprocess_env()
        proc = subprocess.Popen(
            cmd,
            cwd=str(db_path.parent),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        return {"ok": True, "pid": proc.pid, "port": port, "db_path": str(db_path), "command": " ".join(cmd)}
