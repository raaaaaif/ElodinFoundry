"""Elodin Workbench configuration, binary resolution, and defaults."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HARNESS_LEDGER = REPO_ROOT / ".harness" / "ledger.json"


def find_binary(name: str) -> Optional[Path]:
    """Locate elodin / elodin-db binary in repo .tools/bin, env, or PATH."""
    env_override = os.environ.get(f"ELODIN_WORKBENCH_{name.upper().replace('-', '_')}_BIN")
    if env_override:
        p = Path(env_override).expanduser().resolve()
        if p.exists():
            return p
    local_bin = REPO_ROOT / ".tools" / "bin" / name
    if local_bin.exists():
        return local_bin
    found = shutil.which(name)
    return Path(found).resolve() if found else None


def find_python() -> Path:
    """Locate the Python interpreter that has elodin installed."""
    venv_py = REPO_ROOT / ".venv" / "bin" / "python"
    if venv_py.exists():
        return venv_py
    return Path(sys.executable).resolve()


def load_env_file_key(var_name: str, env_file: Optional[Path] = None) -> Optional[str]:
    """Load an API key from process env or local .env.elodin-eval without logging it."""
    val = os.environ.get(var_name)
    if val:
        return val.strip()
    candidates = []
    if env_file is not None:
        candidates.append(env_file)
    candidates.extend([
        REPO_ROOT / ".env.elodin-eval",
        Path.cwd() / ".env.elodin-eval",
        Path.home() / ".elodin-workbench" / ".env",
    ])
    for path in candidates:
        if path.exists() and path.is_file():
            for raw_line in path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[len("export "):].strip()
                if "=" in line:
                    k, v = line.split("=", 1)
                    if k.strip() == var_name:
                        return v.strip().strip('"').strip("'")
    return None


class WorkbenchConfig(BaseModel):
    """Runtime configuration for Elodin Workbench."""

    workspace_root: Path = Field(default_factory=lambda: REPO_ROOT / "workbench_projects")
    state_db_path: Path = Field(default_factory=lambda: REPO_ROOT / ".workbench_state" / "workbench.sqlite")
    ledger_path: Path = Field(default_factory=lambda: DEFAULT_HARNESS_LEDGER)
    elodin_bin: Optional[Path] = Field(default_factory=lambda: find_binary("elodin"))
    elodin_db_bin: Optional[Path] = Field(default_factory=lambda: find_binary("elodin-db"))
    python_bin: Path = Field(default_factory=find_python)

    default_provider: str = "openai"
    default_model: str = "gpt-6-luna"
    default_task_budget_usd: float = 0.25
    max_task_budget_usd: float = 2.50
    max_steps_per_task: int = 18
    sim_timeout_seconds: int = 120
    tool_output_max_chars: int = 7500
    allow_frontier_escalation: bool = False

    def ensure_dirs(self) -> None:
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        self.state_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)

    def build_subprocess_env(self) -> dict[str, str]:
        """Return clean subprocess env with Elodin tools on PATH and NO API keys leaked."""
        env = {
            k: v
            for k, v in os.environ.items()
            if not any(
                s in k.upper()
                for s in ("API_KEY", "SECRET", "TOKEN", "PASSWORD", "CREDENTIAL")
            )
        }
        path_parts = []
        if self.elodin_bin:
            path_parts.append(str(self.elodin_bin.parent))
        if self.elodin_db_bin and str(self.elodin_db_bin.parent) not in path_parts:
            path_parts.append(str(self.elodin_db_bin.parent))
        path_parts.append(str(self.python_bin.parent))
        if env.get("PATH"):
            path_parts.append(env["PATH"])
        env["PATH"] = os.pathsep.join(path_parts)
        return env
