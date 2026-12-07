"""Standards-compliant Model Context Protocol (MCP) stdio JSON-RPC 2.0 server for Elodin Workbench."""

from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path
from typing import Any

from elodin_workbench.config import WorkbenchConfig
from elodin_workbench.elodin_bridge import ElodinRunner
from elodin_workbench.knowledge import KnowledgeBase, WorkflowLibrary
from elodin_workbench.runtime.store import DurableStore
from elodin_workbench.tools import ToolContext, build_default_registry

_IMAGE_PATH_KEYS: tuple[str, ...] = (
    "path",
    "plot_path",
    "convergence_plot",
    "dispersion_plot",
    "artifact_path",
    "screenshot_path",
)
_IMAGE_EXTS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp"})


def _extract_jailed_image_paths(
    res_dict: dict[str, Any],
    workspace_dir: Path,
    *,
    max_images: int = 2,
) -> list[Path]:
    """Collect up to max_images existing visual artifact paths strictly inside workspace_dir."""
    ws_root = workspace_dir.resolve()
    found: list[Path] = []
    seen: set[Path] = set()

    def _visit(obj: Any, depth: int = 0) -> None:
        if depth > 3 or len(found) >= max_images:
            return
        if isinstance(obj, dict):
            for k, v in obj.items():
                if len(found) >= max_images:
                    return
                if isinstance(v, str) and k in _IMAGE_PATH_KEYS:
                    cand = Path(v)
                    if not cand.is_absolute():
                        cand = (ws_root / cand).resolve()
                    else:
                        cand = cand.resolve()
                    try:
                        in_ws = cand.is_relative_to(ws_root)
                    except AttributeError:
                        in_ws = str(cand).startswith(str(ws_root))
                    if in_ws and cand.is_file() and cand.suffix.lower() in _IMAGE_EXTS and cand not in seen:
                        seen.add(cand)
                        found.append(cand)
                elif isinstance(v, (dict, list)):
                    _visit(v, depth + 1)
        elif isinstance(obj, list):
            for item in obj[:10]:
                if len(found) >= max_images:
                    return
                if isinstance(item, (dict, list)):
                    _visit(item, depth + 1)

    _visit(res_dict)
    return found


def encode_mcp_image_block(
    img_path: Path,
    *,
    max_dim: int = 1280,
    max_bytes: int = 260_000,
) -> dict[str, Any] | None:
    """Encode a local PNG/JPEG into a bounded MCP image content block for multimodal clients."""
    try:
        from PIL import Image
    except Exception:
        raw = img_path.read_bytes()
        if len(raw) > max_bytes * 2:
            return None
        mime = "image/jpeg" if img_path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
        return {"type": "image", "data": base64.b64encode(raw).decode("ascii"), "mimeType": mime}

    try:
        with Image.open(img_path) as im:
            im.load()
            w, h = im.size
            if max(w, h) > max_dim:
                scale = max_dim / float(max(w, h))
                im = im.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.LANCZOS)

            buf = io.BytesIO()
            im.save(buf, format="PNG", optimize=True)
            data = buf.getvalue()
            mime = "image/png"

            if len(data) > max_bytes:
                rgb = im.convert("RGB")
                for quality in (86, 76, 65):
                    jbuf = io.BytesIO()
                    rgb.save(jbuf, format="JPEG", quality=quality, optimize=True)
                    data = jbuf.getvalue()
                    mime = "image/jpeg"
                    if len(data) <= max_bytes:
                        break
                if len(data) > max_bytes:
                    rw, rh = rgb.size
                    small = rgb.resize(
                        (max(1, int(round(rw * 0.7))), max(1, int(round(rh * 0.7)))),
                        Image.Resampling.LANCZOS,
                    )
                    jbuf = io.BytesIO()
                    small.save(jbuf, format="JPEG", quality=68, optimize=True)
                    data = jbuf.getvalue()
                    mime = "image/jpeg"

            return {
                "type": "image",
                "data": base64.b64encode(data).decode("ascii"),
                "mimeType": mime,
            }
    except Exception:
        return None


class ElodinMCPServer:
    """Exposes the typed Elodin semantic tools over MCP JSON-RPC 2.0 (stdio or Streamable HTTP)."""

    SUPPORTED_PROTOCOL_VERSIONS: tuple[str, ...] = (
        "2024-11-05",
        "2025-03-26",
        "2025-06-18",
        "2025-11-25",
        "2026-07-28",
    )
    DEFAULT_PROTOCOL_VERSION: str = "2025-03-26"
    SERVER_INSTRUCTIONS: str = (
        "Elodin Foundry runs local Elodin v0.21.1 physics simulations, Auto-Ontology causal/sensor-isolation "
        "audits, parallel closed-loop design optimization, Monte Carlo qualification, telemetry analysis, "
        "native Metal 3D captures, and independent SHA-256 contract verification on the user's machine. "
        "Work autonomously like a senior simulation engineer: inspect workspaces and retrieve Elodin v0.21.1 "
        "KB/playbook rules before authoring custom simulations, iterate proactively on validation or physics "
        "anomalies, verify acceptance criteria independently, and visually inspect returned plot and native "
        "Metal 3D image blocks when evaluating trajectories or camera framing."
    )

    def __init__(self, config: WorkbenchConfig, workspace_id: str = "default"):
        self.config = config
        self.config.ensure_dirs()
        ws_dir = (self.config.workspace_root / workspace_id).resolve()
        ws_dir.mkdir(parents=True, exist_ok=True)
        self.ctx = ToolContext(
            config=self.config,
            store=DurableStore(self.config.state_db_path),
            runner=ElodinRunner(self.config),
            kb=KnowledgeBase(),
            workflows=WorkflowLibrary(),
            workspace_id=workspace_id,
            workspace_dir=ws_dir,
        )
        self.registry = build_default_registry(self.ctx)

    def negotiate_protocol_version(self, requested: Any) -> str:
        if isinstance(requested, str) and requested in self.SUPPORTED_PROTOCOL_VERSIONS:
            return requested
        return self.DEFAULT_PROTOCOL_VERSION

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any] | None:
        method = str(req.get("method") or "")
        req_id = req.get("id")
        params = req.get("params") or {}
        if not isinstance(params, dict):
            params = {}

        if method.startswith("notifications/"):
            return None

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "initialize":
            negotiated = self.negotiate_protocol_version(params.get("protocolVersion"))
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": negotiated,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "elodin-workbench", "version": "0.1.0"},
                    "instructions": self.SERVER_INSTRUCTIONS,
                },
            }

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": self.registry.mcp_schemas()},
            }

        if method == "resources/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"resources": []},
            }

        if method == "prompts/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"prompts": []},
            }

        if method == "tools/call":
            name = params.get("name", "")
            arguments = params.get("arguments") or {}
            res_dict, res_text, _ms = self.registry.execute(name, arguments)
            content_blocks: list[dict[str, Any]] = [{"type": "text", "text": res_text}]
            if res_dict.get("ok") and name in ("render_visual", "sim_sweep"):
                for img_path in _extract_jailed_image_paths(res_dict, self.ctx.workspace_dir):
                    img_block = encode_mcp_image_block(img_path)
                    if img_block is not None:
                        content_blocks.append(img_block)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": content_blocks,
                    "isError": not bool(res_dict.get("ok")),
                },
            }

        if "id" not in req:
            return None

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def serve_stdio(self) -> None:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                resp = self.handle_request(req)
                if resp is not None:
                    sys.stdout.write(json.dumps(resp) + "\n")
                    sys.stdout.flush()
            except BrokenPipeError:
                break
            except Exception as exc:
                err = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse/internal error: {exc}"},
                }
                try:
                    sys.stdout.write(json.dumps(err) + "\n")
                    sys.stdout.flush()
                except BrokenPipeError:
                    break
