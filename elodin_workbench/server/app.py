"""FastAPI backend & SSE live telemetry/execution server for Elodin Workbench."""

from __future__ import annotations

import asyncio
import json
import os
import queue
import re
import secrets
import threading
import uuid
from pathlib import Path
from typing import Any, Optional

from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from elodin_workbench.analysis import (
    compare_runs,
    ensure_parquet_export,
    list_exported_components,
    load_component_table,
    summarize_component,
)
from elodin_workbench.config import WorkbenchConfig
from elodin_workbench.elodin_bridge import (
    ElodinRunner,
    TEMPLATE_CATALOG,
    render_simulation_template,
    write_schematic_for_db,
)
from elodin_workbench.knowledge import KnowledgeBase, WorkflowLibrary
from elodin_workbench.mcp_server import ElodinMCPServer
from elodin_workbench.providers import MODEL_PRICING, SharedAPILedger
from elodin_workbench.providers.registry import MODEL_CAPABILITIES, PROVIDER_ENDPOINTS
from elodin_workbench.runtime import AgentEngine, DurableStore
from elodin_workbench.safety import (
    SafetyViolation,
    check_objective_safety,
    check_python_code_safety,
    resolve_jailed_path,
)


PROVIDER_MODEL_SUGGESTIONS: dict[str, list[str]] = {
    "openai": ["gpt-6-luna", "gpt-5.4-nano", "gpt-4.1-mini", "gpt-6-sol", "gpt-6-astra"],
    "gemini": ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"],
    "grok": ["grok-3-mini", "grok-3", "grok-4"],
    "xai": ["grok-3-mini", "grok-3", "grok-4"],
    "ollama": ["qwen3:14b", "qwen2.5-coder:14b", "llama3.3:70b", "deepseek-r1:14b"],
    "local": ["qwen3:14b", "local-model"],
    "vllm": ["Qwen/Qwen2.5-Coder-14B-Instruct", "meta-llama/Llama-3.3-70B-Instruct"],
}


class CreateWorkspaceReq(BaseModel):
    workspace_id: str = Field(..., min_length=1, max_length=64)
    template: Optional[str] = None


class CreateTaskReq(BaseModel):
    objective: str = Field(..., min_length=2)
    workspace_id: str = "default"
    provider: str = "openai"
    model: str = "gpt-6-luna"
    budget_usd: float = Field(default=0.25, gt=0.0, le=2.5)
    max_steps: int = Field(default=16, ge=2, le=30)
    allow_frontier: bool = False


class ClarifyReq(BaseModel):
    reply: str = Field(..., min_length=1)


class WriteFileReq(BaseModel):
    path: str
    content: str


class NativeScreenshotReq(BaseModel):
    schematic_path: Optional[str] = None


class CompareRunsReq(BaseModel):
    run_ids: list[str] = Field(..., min_length=2, max_length=8)
    entity: str
    component: str = "world_pos"


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _downsample_xyz(
    xs: list[Any], ys: list[Any], zs: list[Any], max_points: int = 300
) -> list[list[float]]:
    """Build finite [x, y, z] trajectory triplets downsampled cleanly to <= max_points."""
    pts = [
        [float(x), float(y), float(z)]
        for x, y, z in zip(xs, ys, zs)
        if x is not None and y is not None and z is not None
    ]
    n = len(pts)
    if n <= max_points:
        return pts
    indices = sorted({int(round(i * (n - 1) / (max_points - 1))) for i in range(max_points)})
    return [pts[i] for i in indices]


def _classify_workspace_file(rel: Path) -> str:
    suf = rel.suffix.lower()
    name_low = rel.name.lower()
    if suf == ".kdl" or (suf == ".py" and "schematic" in name_low):
        return "schematic"
    if suf == ".py":
        return "python"
    if rel.parts and rel.parts[0] == "artifacts":
        return "artifact"
    return "file"


def _provider_catalog() -> dict[str, dict[str, Any]]:
    return {
        name: {
            "base_url": url,
            "env_var": env_var,
            "requires_api_key": env_var is not None,
            "suggested_models": PROVIDER_MODEL_SUGGESTIONS.get(name, []),
        }
        for name, (url, env_var) in PROVIDER_ENDPOINTS.items()
    }


def _safe_ws_id(ws_id: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_-]", "_", ws_id.strip())
    if not clean:
        raise HTTPException(status_code=400, detail="Invalid workspace_id")
    return clean


def _attach_mcp_http_routes(
    app: FastAPI,
    *,
    mcp_server: ElodinMCPServer,
    mcp_http_enabled: bool,
    resolved_mcp_token: Optional[str],
    blocked_http_tools: set[str],
) -> None:
    """Mount token-protected Streamable HTTP JSON-RPC 2.0 MCP endpoints onto a FastAPI app."""

    def _verify_mcp_http_access(path_token: Optional[str], request: Request) -> None:
        if not mcp_http_enabled or not resolved_mcp_token:
            raise HTTPException(
                status_code=404,
                detail="Streamable HTTP MCP bridge is disabled. Start with --enable-mcp-http or ELODIN_WORKBENCH_ENABLE_MCP_HTTP=1.",
            )
        provided: Optional[str] = path_token
        if not provided:
            auth = request.headers.get("authorization", "").strip()
            parts = auth.split(None, 1)
            if len(parts) == 2 and parts[0].lower() == "bearer":
                provided = parts[1].strip()
        if not provided or not secrets.compare_digest(provided, resolved_mcp_token):
            raise HTTPException(status_code=403, detail="Invalid or missing MCP session token.")

    async def _dispatch_one(
        msg: dict[str, Any], header_ver: str
    ) -> tuple[Optional[dict[str, Any]], Optional[str], Optional[JSONResponse]]:
        meta = msg.get("_meta")
        if header_ver and isinstance(meta, dict):
            meta_ver = meta.get("io.modelcontextprotocol/protocolVersion")
            if isinstance(meta_ver, str) and meta_ver.strip() and header_ver != meta_ver.strip():
                return (
                    None,
                    None,
                    JSONResponse(
                        status_code=400,
                        content={
                            "jsonrpc": "2.0",
                            "id": msg.get("id"),
                            "error": {
                                "code": -32600,
                                "message": "MCP-Protocol-Version header does not match _meta protocolVersion.",
                            },
                        },
                    ),
                )

        method = str(msg.get("method") or "")
        req_id = msg.get("id")
        params = msg.get("params") or {}

        if method == "tools/call":
            tool_name = str(params.get("name") or "") if isinstance(params, dict) else ""
            if tool_name in blocked_http_tools:
                err_body = {
                    "ok": False,
                    "error": (
                        f"Tool '{tool_name}' is disabled over Streamable HTTP MCP by default "
                        "(set ELODIN_WORKBENCH_MCP_ALLOW_SANDBOX=1 to opt in)."
                    ),
                }
                return (
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{"type": "text", "text": json.dumps(err_body)}],
                            "isError": True,
                        },
                    },
                    None,
                    None,
                )

        resp = await asyncio.to_thread(mcp_server.handle_request, msg)
        if resp is None:
            return None, None, None

        negotiated_ver: Optional[str] = None
        if method == "initialize" and isinstance(resp.get("result"), dict):
            pv = resp["result"].get("protocolVersion")
            if isinstance(pv, str) and pv:
                negotiated_ver = pv

        if method == "tools/list" and isinstance(resp.get("result"), dict):
            tools = resp["result"].get("tools")
            if isinstance(tools, list) and blocked_http_tools:
                resp = {
                    **resp,
                    "result": {
                        **resp["result"],
                        "tools": [t for t in tools if t.get("name") not in blocked_http_tools],
                    },
                }

        return resp, negotiated_ver, None

    async def _handle_mcp_http_post(request: Request, path_token: Optional[str] = None) -> Response:
        _verify_mcp_http_access(path_token, request)
        try:
            payload = await request.json()
        except Exception as exc:
            return JSONResponse(
                status_code=400,
                content={
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                },
            )

        header_ver = request.headers.get("mcp-protocol-version", "").strip()

        if isinstance(payload, dict):
            resp, negotiated_ver, err_resp = await _dispatch_one(payload, header_ver)
            if err_resp is not None:
                return err_resp
            if resp is None:
                return Response(status_code=202)
            resp_headers: dict[str, str] = {}
            out_ver = negotiated_ver or header_ver
            if out_ver:
                resp_headers["MCP-Protocol-Version"] = out_ver
            return JSONResponse(content=resp, headers=resp_headers)

        if isinstance(payload, list) and len(payload) > 0:
            responses: list[dict[str, Any]] = []
            negotiated_ver = None
            for item in payload:
                if not isinstance(item, dict):
                    return JSONResponse(
                        status_code=400,
                        content={
                            "jsonrpc": "2.0",
                            "id": None,
                            "error": {
                                "code": -32600,
                                "message": "Invalid Request: batch elements must be JSON-RPC objects.",
                            },
                        },
                    )
                resp, n_ver, err_resp = await _dispatch_one(item, header_ver)
                if err_resp is not None:
                    return err_resp
                if n_ver:
                    negotiated_ver = n_ver
                if resp is not None:
                    responses.append(resp)
            if not responses:
                return Response(status_code=202)
            resp_headers = {}
            out_ver = negotiated_ver or header_ver
            if out_ver:
                resp_headers["MCP-Protocol-Version"] = out_ver
            return JSONResponse(content=responses, headers=resp_headers)

        return JSONResponse(
            status_code=400,
            content={
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Invalid Request: expected JSON-RPC object or non-empty batch."},
            },
        )

    @app.post("/mcp")
    async def mcp_http_bearer(request: Request):
        return await _handle_mcp_http_post(request, path_token=None)

    @app.post("/mcp/{token}")
    async def mcp_http_token(token: str, request: Request):
        return await _handle_mcp_http_post(request, path_token=token)

    @app.get("/mcp")
    async def mcp_http_get_bearer(request: Request):
        _verify_mcp_http_access(None, request)
        return Response(status_code=405, headers={"Allow": "POST, DELETE"})

    @app.get("/mcp/{token}")
    async def mcp_http_get_token(token: str, request: Request):
        _verify_mcp_http_access(token, request)
        return Response(status_code=405, headers={"Allow": "POST, DELETE"})

    @app.delete("/mcp")
    async def mcp_http_delete_bearer(request: Request):
        _verify_mcp_http_access(None, request)
        return Response(status_code=204)

    @app.delete("/mcp/{token}")
    async def mcp_http_delete_token(token: str, request: Request):
        _verify_mcp_http_access(token, request)
        return Response(status_code=204)


def create_mcp_bridge_app(
    config: Optional[WorkbenchConfig] = None,
    *,
    mcp_token: Optional[str] = None,
    mcp_workspace_id: str = "default",
    mcp_allow_sandbox: Optional[bool] = None,
) -> FastAPI:
    """Create a hardened MCP-only FastAPI app for ChatGPT Web tunnels (exposes zero Web UI/file APIs)."""
    cfg = config or WorkbenchConfig()
    cfg.ensure_dirs()
    allow_sandbox_http = (
        bool(mcp_allow_sandbox)
        if mcp_allow_sandbox is not None
        else _env_flag("ELODIN_WORKBENCH_MCP_ALLOW_SANDBOX", False)
    )
    resolved_mcp_token = (
        (mcp_token or "").strip()
        or os.environ.get("ELODIN_WORKBENCH_MCP_TOKEN", "").strip()
        or secrets.token_urlsafe(24)
    )
    blocked_http_tools: set[str] = set() if allow_sandbox_http else {"sandbox_python"}
    mcp_ws = _safe_ws_id(mcp_workspace_id)
    mcp_server = ElodinMCPServer(cfg, workspace_id=mcp_ws)

    app = FastAPI(
        title="Elodin Workbench MCP Bridge",
        version="0.1.0",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.mcp_http_enabled = True
    app.state.mcp_http_token = resolved_mcp_token
    app.state.mcp_workspace_id = mcp_ws
    app.state.mcp_allow_sandbox = allow_sandbox_http
    app.state.mcp_only = True

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["POST", "GET", "DELETE", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["MCP-Protocol-Version", "Mcp-Session-Id"],
    )

    @app.get("/health")
    def bridge_health():
        return {
            "status": "ok",
            "mode": "mcp-only",
            "transport": "streamable-http",
            "protocol_version": ElodinMCPServer.DEFAULT_PROTOCOL_VERSION,
            "workspace_id": mcp_ws,
            "sandbox_python_enabled": allow_sandbox_http,
        }

    _attach_mcp_http_routes(
        app,
        mcp_server=mcp_server,
        mcp_http_enabled=True,
        resolved_mcp_token=resolved_mcp_token,
        blocked_http_tools=blocked_http_tools,
    )
    return app


def create_app(
    config: Optional[WorkbenchConfig] = None,
    *,
    enable_mcp_http: Optional[bool] = None,
    mcp_token: Optional[str] = None,
    mcp_workspace_id: str = "default",
    mcp_allow_sandbox: Optional[bool] = None,
) -> FastAPI:
    cfg = config or WorkbenchConfig()
    cfg.ensure_dirs()
    store = DurableStore(cfg.state_db_path)
    runner = ElodinRunner(cfg)
    kb = KnowledgeBase()
    workflows = WorkflowLibrary()
    engine = AgentEngine(cfg, store=store, kb=kb, workflows=workflows)

    # Opt-in localhost Streamable HTTP MCP bridge state (disabled by default)
    mcp_http_enabled = (
        bool(enable_mcp_http)
        if enable_mcp_http is not None
        else _env_flag("ELODIN_WORKBENCH_ENABLE_MCP_HTTP", False)
    )
    allow_sandbox_http = (
        bool(mcp_allow_sandbox)
        if mcp_allow_sandbox is not None
        else _env_flag("ELODIN_WORKBENCH_MCP_ALLOW_SANDBOX", False)
    )
    resolved_mcp_token: Optional[str] = None
    if mcp_http_enabled:
        resolved_mcp_token = (
            (mcp_token or "").strip()
            or os.environ.get("ELODIN_WORKBENCH_MCP_TOKEN", "").strip()
            or secrets.token_urlsafe(24)
        )
    blocked_http_tools: set[str] = set() if allow_sandbox_http else {"sandbox_python"}
    mcp_ws = _safe_ws_id(mcp_workspace_id)
    mcp_server = ElodinMCPServer(cfg, workspace_id=mcp_ws)

    # Ensure a clean default workspace exists for instant first-time user experience
    default_ws = cfg.workspace_root / "default"
    default_ws.mkdir(parents=True, exist_ok=True)

    event_queues: dict[str, list[queue.Queue[dict[str, Any]]]] = {}
    eq_lock = threading.Lock()

    def publish(task_id: str, event: dict[str, Any]) -> None:
        with eq_lock:
            qs = list(event_queues.get(task_id, []))
        for q in qs:
            try:
                q.put_nowait(event)
            except Exception:
                pass

    app = FastAPI(title="Elodin Workbench", version="0.1.0")
    app.state.mcp_http_enabled = mcp_http_enabled
    app.state.mcp_http_token = resolved_mcp_token
    app.state.mcp_workspace_id = mcp_ws
    app.state.mcp_allow_sandbox = allow_sandbox_http

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["MCP-Protocol-Version", "Mcp-Session-Id"],
    )

    ui_dir = Path(__file__).resolve().parents[1] / "ui"
    if ui_dir.exists():
        app.mount("/static", StaticFiles(directory=str(ui_dir)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index():
        idx = ui_dir / "index.html"
        if not idx.exists():
            return HTMLResponse("<h1>Elodin Workbench UI not built yet</h1>")
        return HTMLResponse(idx.read_text(encoding="utf-8"))

    @app.get("/api/health")
    def health():
        return {
            "status": "ok",
            "version": "0.1.0",
            "elodin_bin": str(cfg.elodin_bin) if cfg.elodin_bin else None,
            "elodin_db_bin": str(cfg.elodin_db_bin) if cfg.elodin_db_bin else None,
            "workspace_root": str(cfg.workspace_root),
            "default_provider": cfg.default_provider,
            "default_model": cfg.default_model,
            "templates": sorted(TEMPLATE_CATALOG.keys()),
            "models": MODEL_CAPABILITIES,
            "providers": _provider_catalog(),
            "mcp_http_enabled": mcp_http_enabled,
        }

    @app.get("/api/mcp-status")
    def mcp_status():
        schemas = [
            t for t in mcp_server.registry.mcp_schemas() if t["name"] not in blocked_http_tools
        ]
        read_only_tools = [
            t["name"] for t in schemas if (t.get("annotations") or {}).get("readOnlyHint") is True
        ]
        write_tools = [
            t["name"] for t in schemas if not ((t.get("annotations") or {}).get("readOnlyHint") is True)
        ]
        return {
            "enabled": mcp_http_enabled,
            "transport": "streamable-http",
            "protocol_version": ElodinMCPServer.DEFAULT_PROTOCOL_VERSION,
            "workspace_id": mcp_ws,
            "sandbox_python_enabled": allow_sandbox_http,
            "read_only_tools": read_only_tools,
            "write_tools": write_tools,
        }

    _attach_mcp_http_routes(
        app,
        mcp_server=mcp_server,
        mcp_http_enabled=mcp_http_enabled,
        resolved_mcp_token=resolved_mcp_token,
        blocked_http_tools=blocked_http_tools,
    )

    @app.get("/api/ledger")
    def get_ledger():
        s = SharedAPILedger(cfg.ledger_path).summary()
        s["pricing_per_1m"] = MODEL_PRICING
        return s

    @app.get("/api/workspaces")
    def list_workspaces():
        cfg.workspace_root.mkdir(parents=True, exist_ok=True)
        out = []
        for p in sorted(cfg.workspace_root.iterdir()):
            if p.is_dir() and not p.name.startswith("."):
                runs = store.list_sim_runs(workspace_id=p.name, limit=50)
                tasks = store.list_tasks(workspace_id=p.name, limit=50)
                py_files = [
                    str(f.relative_to(p))
                    for f in sorted(p.glob("*.py"))
                ]
                out.append(
                    {
                        "workspace_id": p.name,
                        "path": str(p),
                        "py_files": py_files,
                        "run_count": len(runs),
                        "task_count": len(tasks),
                    }
                )
        return {"workspaces": out}

    @app.post("/api/workspaces")
    def create_workspace(req: CreateWorkspaceReq):
        ws_id = _safe_ws_id(req.workspace_id)
        ws_dir = cfg.workspace_root / ws_id
        ws_dir.mkdir(parents=True, exist_ok=True)
        if req.template:
            if req.template not in TEMPLATE_CATALOG:
                raise HTTPException(status_code=400, detail=f"Unknown template '{req.template}'")
            (ws_dir / "main.py").write_text(render_simulation_template(req.template), encoding="utf-8")
        return {"workspace_id": ws_id, "path": str(ws_dir)}

    @app.get("/api/workspaces/{workspace_id}/files")
    def list_workspace_files(workspace_id: str):
        ws_id = _safe_ws_id(workspace_id)
        ws_dir = cfg.workspace_root / ws_id
        if not ws_dir.exists():
            raise HTTPException(status_code=404, detail="Workspace not found")
        files = []
        for p in sorted(ws_dir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(ws_dir)
            top = rel.parts[0]
            if top in (".checkpoints", "__pycache__") or p.name.startswith(".env"):
                continue
            if top == "runs":
                # Only expose human-readable .kdl / *_schematic.py files under runs/, never DB blobs
                suf_low = p.suffix.lower()
                is_run_schematic = (
                    len(rel.parts) <= 3
                    and (suf_low == ".kdl" or (suf_low == ".py" and "schematic" in p.name.lower()))
                )
                if not is_run_schematic:
                    continue
            files.append(
                {
                    "path": str(rel),
                    "size_bytes": p.stat().st_size,
                    "suffix": p.suffix,
                    "kind": _classify_workspace_file(rel),
                }
            )
        return {"workspace_id": ws_id, "files": files}

    @app.get("/api/workspaces/{workspace_id}/file")
    def read_workspace_file(workspace_id: str, path: str = Query(...)):
        ws_id = _safe_ws_id(workspace_id)
        ws_dir = cfg.workspace_root / ws_id
        try:
            fp = resolve_jailed_path(ws_dir, path)
        except Exception as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        if not fp.exists():
            raise HTTPException(status_code=404, detail="File not found")
        if not fp.is_file():
            raise HTTPException(status_code=400, detail="Target path is not a file")
        rel = fp.relative_to(ws_dir.resolve())
        return {
            "path": path,
            "content": fp.read_text(encoding="utf-8", errors="replace"),
            "suffix": fp.suffix,
            "kind": _classify_workspace_file(rel),
        }

    def _save_workspace_file(workspace_id: str, req: WriteFileReq) -> dict[str, Any]:
        ws_id = _safe_ws_id(workspace_id)
        ws_dir = cfg.workspace_root / ws_id
        try:
            fp = resolve_jailed_path(ws_dir, req.path)
        except Exception as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

        if fp.suffix.lower() == ".py":
            issues = check_python_code_safety(req.content)
            if issues:
                raise HTTPException(status_code=400, detail="; ".join(issues))
        else:
            try:
                check_objective_safety(req.content)
            except SafetyViolation as exc:
                raise HTTPException(status_code=400, detail=exc.message) from exc

        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(req.content, encoding="utf-8")
        return {
            "ok": True,
            "path": req.path,
            "size_bytes": len(req.content.encode("utf-8")),
            "suffix": fp.suffix,
        }

    @app.post("/api/workspaces/{workspace_id}/file")
    def write_workspace_file(workspace_id: str, req: WriteFileReq):
        return _save_workspace_file(workspace_id, req)

    @app.put("/api/workspaces/{workspace_id}/file")
    def put_workspace_file(workspace_id: str, req: WriteFileReq):
        return _save_workspace_file(workspace_id, req)

    @app.get("/api/workspaces/{workspace_id}/tasks")
    def list_tasks(workspace_id: str):
        ws_id = _safe_ws_id(workspace_id)
        return {"tasks": store.list_tasks(workspace_id=ws_id, limit=50)}

    def _launch_task(workspace_id: str, req: CreateTaskReq) -> dict[str, Any]:
        ws_id = _safe_ws_id(workspace_id)
        ws_dir = cfg.workspace_root / ws_id
        ws_dir.mkdir(parents=True, exist_ok=True)
        provider_name = (req.provider or cfg.default_provider).strip().lower() or cfg.default_provider
        model_name = (req.model or cfg.default_model).strip() or cfg.default_model
        contract = engine.create_task(
            workspace_id=ws_id,
            workspace_dir=ws_dir,
            objective=req.objective,
            provider=provider_name,
            model=model_name,
            budget_usd=req.budget_usd,
            max_steps=req.max_steps,
            allow_frontier=req.allow_frontier,
        )

        def _worker() -> None:
            try:
                engine.execute_task(
                    contract.task_id,
                    on_event=lambda e: publish(contract.task_id, e),
                )
            finally:
                publish(contract.task_id, {"type": "done", "task_id": contract.task_id})

        threading.Thread(target=_worker, daemon=True).start()
        return {"task_id": contract.task_id, "contract": contract.model_dump()}

    @app.post("/api/workspaces/{workspace_id}/tasks")
    def start_task(workspace_id: str, req: CreateTaskReq):
        return _launch_task(workspace_id, req)

    @app.post("/api/tasks")
    def start_task_default(req: CreateTaskReq):
        return _launch_task(req.workspace_id, req)

    @app.get("/api/tasks/{task_id}")
    def get_task_detail(task_id: str):
        task = store.get_task(task_id)
        if not task:
            raise HTTPException(status_code=404, detail="Task not found")
        task.pop("messages", None)
        steps = store.get_steps(task_id)
        artifacts = store.list_artifacts(task_id=task_id)
        runs = [r for r in store.list_sim_runs(workspace_id=task["workspace_id"], limit=50) if r.get("task_id") == task_id]
        return {"task": task, "steps": steps, "artifacts": artifacts, "runs": runs}

    @app.get("/api/tasks/{task_id}/events")
    async def stream_task_events(task_id: str):
        q: queue.Queue[dict[str, Any]] = queue.Queue()
        with eq_lock:
            event_queues.setdefault(task_id, []).append(q)

        async def event_gen():
            try:
                while True:
                    try:
                        ev = await asyncio.to_thread(q.get, True, 1.5)
                        yield f"data: {json.dumps(ev)}\n\n"
                        if ev.get("type") == "done":
                            break
                    except queue.Empty:
                        task = store.get_task(task_id)
                        if task and task["status"] in ("completed", "failed", "cancelled", "needs_clarification", "paused"):
                            yield f"data: {json.dumps({'type': 'done', 'status': task['status']})}\n\n"
                            break
                        yield ": keepalive\n\n"
            finally:
                with eq_lock:
                    if task_id in event_queues and q in event_queues[task_id]:
                        event_queues[task_id].remove(q)

        return StreamingResponse(event_gen(), media_type="text/event-stream")

    @app.post("/api/tasks/{task_id}/cancel")
    def cancel_task(task_id: str):
        store.request_cancel(task_id)
        return {"ok": True, "task_id": task_id}

    @app.post("/api/tasks/{task_id}/resume")
    def resume_task(task_id: str):
        if not store.get_task(task_id):
            raise HTTPException(status_code=404, detail="Task not found")

        def _worker() -> None:
            try:
                engine.execute_task(task_id, on_event=lambda e: publish(task_id, e))
            finally:
                publish(task_id, {"type": "done", "task_id": task_id})

        threading.Thread(target=_worker, daemon=True).start()
        return {"ok": True, "task_id": task_id}

    @app.post("/api/tasks/{task_id}/clarify")
    def clarify_task(task_id: str, req: ClarifyReq):
        if not store.get_task(task_id):
            raise HTTPException(status_code=404, detail="Task not found")

        def _worker() -> None:
            try:
                engine.provide_clarification_and_resume(
                    task_id, req.reply, on_event=lambda e: publish(task_id, e)
                )
            finally:
                publish(task_id, {"type": "done", "task_id": task_id})

        threading.Thread(target=_worker, daemon=True).start()
        return {"ok": True, "task_id": task_id}

    @app.get("/api/workspaces/{workspace_id}/runs")
    def list_runs(workspace_id: str):
        ws_id = _safe_ws_id(workspace_id)
        return {"runs": store.list_sim_runs(workspace_id=ws_id, limit=100)}

    @app.get("/api/runs/{run_id}/telemetry")
    def get_run_telemetry(run_id: str, points: int = Query(default=240, ge=20, le=1000)):
        rec = store.get_sim_run(run_id)
        if not rec:
            raise HTTPException(status_code=404, detail="Run not found")
        db_path = Path(rec["db_path"])
        if not db_path.exists():
            raise HTTPException(status_code=404, detail="Recorded DB missing on disk")
        ensure_parquet_export(db_path, elodin_db_bin=cfg.elodin_db_bin)
        comps = list_exported_components(db_path)

        series_data: dict[str, Any] = {}
        trajectories_3d: dict[str, Any] = {}
        trajectories: dict[str, list[list[float]]] = {}

        for c in comps:
            cname = c["component"]
            if cname.startswith("globals.") or cname.endswith((".seed", ".inertia")):
                continue
            summ = summarize_component(db_path, cname, downsample_points=points)
            series_data[cname] = summ
            if cname == "world_pos" or cname.endswith(".world_pos"):
                ent = cname.rsplit(".", 1)[0] if "." in cname else "body"
                ds = summ.get("downsampled") or summ.get("downsample") or {}
                s = ds.get("series") or {}
                x_key = next((k for k in s if k.lower().endswith(("_x", ".x")) or k.lower() == "x"), None)
                y_key = next((k for k in s if k.lower().endswith(("_y", ".y")) or k.lower() == "y"), None)
                z_key = next((k for k in s if k.lower().endswith(("_z", ".z")) or k.lower() == "z"), None)
                if x_key and y_key and z_key:
                    xs, ys, zs = s[x_key], s[y_key], s[z_key]
                    trajectories_3d[ent] = {
                        "t": ds.get("t", []),
                        "x": xs,
                        "y": ys,
                        "z": zs,
                    }
                    trajectories[ent] = _downsample_xyz(xs, ys, zs, max_points=300)

        return {
            "run": rec,
            "components": comps,
            "series": series_data,
            "trajectories_3d": trajectories_3d,
            "trajectories": trajectories,
        }

    @app.post("/api/runs/compare")
    def api_compare_runs(req: CompareRunsReq):
        db_map: dict[str, Path] = {}
        for rid in req.run_ids:
            rec = store.get_sim_run(rid)
            if not rec:
                raise HTTPException(status_code=404, detail=f"Run '{rid}' not found")
            db_map[rid] = Path(rec["db_path"])
        comp = compare_runs(db_map, entity=req.entity, component=req.component)
        # Also include aligned overlay traces for UI rendering
        overlays: dict[str, Any] = {}
        for rid, dbp in db_map.items():
            ensure_parquet_export(dbp, elodin_db_bin=cfg.elodin_db_bin)
            overlays[rid] = summarize_component(dbp, f"{req.entity}.{req.component}", downsample_points=200)
        return {"comparison": comp, "overlays": overlays}

    @app.post("/api/runs/{run_id}/native-editor")
    def open_native_editor(run_id: str):
        rec = store.get_sim_run(run_id)
        if not rec:
            raise HTTPException(status_code=404, detail="Run not found")
        db_path = Path(rec["db_path"])
        sch = Path(rec["schematic_path"]) if rec.get("schematic_path") else None
        if not sch or not sch.exists():
            sch = write_schematic_for_db(db_path, rec.get("components") or runner.list_db_components(db_path))
        return runner.launch_native_editor(db_path, schematic_path=sch)

    @app.post("/api/runs/{run_id}/native-screenshot")
    def capture_native_screenshot(
        run_id: str,
        req: Optional[NativeScreenshotReq] = Body(default=None),
    ):
        rec = store.get_sim_run(run_id)
        if not rec:
            raise HTTPException(status_code=404, detail="Run not found")
        db_path = Path(rec["db_path"])
        ws_dir = cfg.workspace_root / rec["workspace_id"]
        sch: Optional[Path] = None
        if req and req.schematic_path:
            try:
                candidate = resolve_jailed_path(ws_dir, req.schematic_path)
            except Exception as exc:
                raise HTTPException(status_code=403, detail=str(exc)) from exc
            if not candidate.exists():
                raise HTTPException(status_code=404, detail=f"Schematic file '{req.schematic_path}' not found")
            sch = candidate
        if sch is None:
            sch = Path(rec["schematic_path"]) if rec.get("schematic_path") else None
        if not sch or not sch.exists():
            sch = write_schematic_for_db(db_path, rec.get("components") or runner.list_db_components(db_path))
        art_dir = ws_dir / "artifacts"
        art_dir.mkdir(parents=True, exist_ok=True)
        out_png = art_dir / f"native_editor_{run_id}_{uuid.uuid4().hex[:5]}.png"
        cap = runner.capture_native_editor_screenshot(db_path, out_png, schematic_path=sch, delay_s=6)
        if cap.get("ok"):
            art_id = f"art_{uuid.uuid4().hex[:8]}"
            store.record_artifact(
                artifact_id=art_id,
                workspace_id=rec["workspace_id"],
                task_id=rec.get("task_id"),
                run_id=run_id,
                kind="native_editor_screenshot",
                title=f"Native Elodin 3D Editor — {run_id}",
                path=str(out_png),
                metadata={"schematic_path": str(sch)},
            )
            cap["artifact_id"] = art_id
        return cap

    @app.get("/api/workspaces/{workspace_id}/artifacts")
    def list_artifacts(workspace_id: str):
        ws_id = _safe_ws_id(workspace_id)
        return {"artifacts": store.list_artifacts(workspace_id=ws_id, limit=100)}

    @app.get("/api/artifacts/{artifact_id}/file")
    def get_artifact_file(artifact_id: str):
        arts = store.list_artifacts(limit=500)
        art = next((a for a in arts if a["artifact_id"] == artifact_id), None)
        if not art:
            raise HTTPException(status_code=404, detail="Artifact not found")
        p = Path(art["path"])
        if not p.exists():
            raise HTTPException(status_code=404, detail="Artifact file missing")
        return FileResponse(str(p))

    @app.get("/api/workspaces/{workspace_id}/checkpoints")
    def list_checkpoints(workspace_id: str):
        ws_id = _safe_ws_id(workspace_id)
        return {"checkpoints": store.list_checkpoints(ws_id)}

    @app.get("/api/knowledge")
    def get_knowledge():
        return {
            "elodin_version": "0.21.1",
            "docs": kb.list_index(),
            "workflows": workflows.list_workflows(),
        }

    @app.get("/api/knowledge/{doc_id}")
    def get_knowledge_doc(doc_id: str):
        doc = kb.get_doc(doc_id)
        if not doc:
            raise HTTPException(status_code=404, detail="Knowledge doc not found")
        return doc.model_dump()

    return app
