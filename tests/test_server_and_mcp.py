"""Integration tests for FastAPI Workbench server and MCP JSON-RPC stdio/HTTP servers."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from elodin_workbench.chatgpt_bridge import (
    LocalMCPBridgeServer,
    detect_tunnel_provider,
    install_hint_for_tunnel,
    parse_tunnel_url,
    run_chatgpt_bridge,
)
from elodin_workbench.config import WorkbenchConfig
from elodin_workbench.mcp_server import ElodinMCPServer
from elodin_workbench.server import create_app, create_mcp_bridge_app


def test_mcp_server_protocol_and_real_elodin_tool_call(tmp_path: Path):
    cfg = WorkbenchConfig(
        workspace_root=tmp_path / "ws",
        state_db_path=tmp_path / "state.sqlite",
        ledger_path=tmp_path / "ledger.json",
    )
    srv = ElodinMCPServer(cfg, workspace_id="mcp_demo")

    init = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init is not None
    assert init["result"]["serverInfo"]["name"] == "elodin-workbench"

    listed = srv.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    tools = listed["result"]["tools"]
    names = {t["name"] for t in tools}
    assert len(tools) == 16
    assert {"workspace_inspect", "sim_create_or_edit", "sim_run", "physics_analyze", "verify_contract"} <= names

    expected_read_only = {
        "workspace_inspect",
        "skill_retrieve",
        "db_inspect",
        "db_query",
        "physics_analyze",
        "verify_contract",
        "render_visual",
        "workflow_run",
        "ask_clarification",
    }
    expected_mutating = {
        "sim_create_or_edit",
        "sim_validate",
        "sim_run",
        "sim_sweep",
        "schematic_generate",
        "checkpoint_manage",
        "sandbox_python",
    }
    assert expected_read_only | expected_mutating == names
    for t in tools:
        ann = t.get("annotations")
        assert isinstance(ann, dict), f"Tool {t['name']} missing MCP annotations"
        assert "readOnlyHint" in ann and "destructiveHint" in ann
        if t["name"] in expected_read_only:
            assert ann["readOnlyHint"] is True, f"{t['name']} must have readOnlyHint=True"
            assert ann["destructiveHint"] is False
        else:
            assert ann["readOnlyHint"] is False, f"{t['name']} must have readOnlyHint=False"

    # Create + validate + run real Elodin simulation via MCP tools/call!
    r_create = srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "sim_create_or_edit",
                "arguments": {
                    "mode": "from_template",
                    "file_path": "main.py",
                    "template_name": "harmonic_oscillator",
                    "template_overrides": {"duration_s": 0.5, "rate_hz": 100.0},
                },
            },
        }
    )
    assert r_create["result"]["isError"] is False

    r_run = srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "sim_run",
                "arguments": {"sim_file": "main.py", "run_name": "mcp_osc", "max_ticks": 50},
            },
        }
    )
    assert r_run["result"]["isError"] is False


def test_fastapi_workbench_endpoints(tmp_path: Path):
    cfg = WorkbenchConfig(
        workspace_root=tmp_path / "ws",
        state_db_path=tmp_path / "state.sqlite",
        ledger_path=tmp_path / "ledger.json",
    )
    app = create_app(cfg)
    client = TestClient(app)

    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    r = client.post("/api/workspaces", json={"workspace_id": "orb_lab", "template": "leo_orbit"})
    assert r.status_code == 200

    r = client.get("/api/workspaces/orb_lab/files")
    assert r.status_code == 200
    assert any(f["path"] == "main.py" for f in r.json()["files"])

    r = client.get("/api/knowledge")
    assert r.status_code == 200
    assert len(r.json()["docs"]) >= 8
    assert len(r.json()["workflows"]) >= 6

    r = client.get("/api/ledger")
    assert r.status_code == 200
    assert r.json()["currency"] == "USD"

    r_ui = client.get("/")
    assert r_ui.status_code == 200
    assert 'id="provider-select"' in r_ui.text
    assert 'id="custom-model-input"' in r_ui.text
    assert 'id="traj-legend"' in r_ui.text
    assert 'id="btn-code-native-preview"' in r_ui.text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/styles.css").status_code == 200


def test_multi_entity_telemetry_returns_all_trajectories_downsampled(tmp_path: Path):
    cfg = WorkbenchConfig(
        workspace_root=tmp_path / "ws",
        state_db_path=tmp_path / "state.sqlite",
        ledger_path=tmp_path / "ledger.json",
    )
    # Run a real 3-body Elodin simulation (body_a, body_b, body_c) with >300 ticks
    srv = ElodinMCPServer(cfg, workspace_id="three_body")
    r_create = srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "sim_create_or_edit",
                "arguments": {
                    "mode": "from_template",
                    "file_path": "main.py",
                    "template_name": "n_body_gravity",
                    "template_overrides": {"duration_s": 3.5, "rate_hz": 100.0},
                },
            },
        }
    )
    assert r_create is not None and r_create["result"]["isError"] is False

    r_run = srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "sim_run",
                "arguments": {"sim_file": "main.py", "run_name": "nbody_350", "max_ticks": 350},
            },
        }
    )
    assert r_run is not None and r_run["result"]["isError"] is False
    run_payload = json.loads(r_run["result"]["content"][0]["text"])
    run_id = run_payload["run_id"]

    app = create_app(cfg)
    client = TestClient(app)

    r = client.get(f"/api/runs/{run_id}/telemetry?points=400")
    assert r.status_code == 200
    body = r.json()

    # Backward-compatible trajectories_3d must preserve all 3 entities
    assert {"body_a", "body_b", "body_c"} <= set(body["trajectories_3d"].keys())
    for ent in ("body_a", "body_b", "body_c"):
        t3d = body["trajectories_3d"][ent]
        assert len(t3d["t"]) == len(t3d["x"]) == len(t3d["y"]) == len(t3d["z"])
        assert len(t3d["x"]) > 300

    # New multi-entity trajectories field must return [[x, y, z], ...] capped at <=300 points per entity
    assert "trajectories" in body
    assert {"body_a", "body_b", "body_c"} <= set(body["trajectories"].keys())
    for ent in ("body_a", "body_b", "body_c"):
        pts = body["trajectories"][ent]
        assert isinstance(pts, list)
        assert 50 <= len(pts) <= 300
        assert len(pts[0]) == 3 and all(isinstance(v, (int, float)) for v in pts[0])


def test_streamable_http_mcp_bridge_opt_in_auth_and_tools(tmp_path: Path, monkeypatch):
    cfg = WorkbenchConfig(
        workspace_root=tmp_path / "ws",
        state_db_path=tmp_path / "state.sqlite",
        ledger_path=tmp_path / "ledger.json",
    )

    # Ensure ambient env vars do not interfere
    monkeypatch.delenv("ELODIN_WORKBENCH_ENABLE_MCP_HTTP", raising=False)
    monkeypatch.delenv("ELODIN_WORKBENCH_MCP_TOKEN", raising=False)
    monkeypatch.delenv("ELODIN_WORKBENCH_MCP_ALLOW_SANDBOX", raising=False)

    # 1. Disabled by default -> 404 on /mcp and /mcp/{token}
    app_disabled = create_app(cfg)
    c_dis = TestClient(app_disabled)

    st_dis = c_dis.get("/api/mcp-status")
    assert st_dis.status_code == 200
    st_json = st_dis.json()
    assert st_json["enabled"] is False
    assert st_json["transport"] == "streamable-http"
    assert "workspace_inspect" in st_json["read_only_tools"]
    assert "sim_run" in st_json["write_tools"]
    assert "sandbox_python" not in st_json["write_tools"]

    assert c_dis.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "initialize"}).status_code == 404
    assert c_dis.post("/mcp/any-token", json={"jsonrpc": "2.0", "id": 1, "method": "initialize"}).status_code == 404

    # 2. Enabled -> token-gated Streamable HTTP MCP bridge
    ws_dir = cfg.workspace_root / "mcp_http_ws"
    ws_dir.mkdir(parents=True, exist_ok=True)
    (ws_dir / "demo_note.txt").write_text("hello elodin", encoding="utf-8")

    app_en = create_app(cfg, enable_mcp_http=True, mcp_workspace_id="mcp_http_ws")
    token = app_en.state.mcp_http_token
    assert isinstance(token, str) and len(token) >= 24

    c_en = TestClient(app_en)

    # /api/mcp-status must report enabled=True WITHOUT leaking the raw token
    st_en = c_en.get("/api/mcp-status")
    assert st_en.status_code == 200
    assert st_en.json()["enabled"] is True
    assert token not in st_en.text

    # Wrong or missing token -> 403
    assert c_en.post("/mcp/wrong-token", json={"jsonrpc": "2.0", "id": 1, "method": "initialize"}).status_code == 403
    assert c_en.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "initialize"}).status_code == 403
    assert (
        c_en.post(
            "/mcp",
            headers={"Authorization": "Bearer wrong-token"},
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize"},
        ).status_code
        == 403
    )

    # initialize succeeds via /mcp/{token}
    r_init = c_en.post(
        f"/mcp/{token}",
        json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
    )
    assert r_init.status_code == 200
    assert r_init.json()["result"]["serverInfo"]["name"] == "elodin-workbench"

    # notifications/initialized returns 202 Accepted
    r_notif = c_en.post(
        f"/mcp/{token}",
        json={"jsonrpc": "2.0", "method": "notifications/initialized"},
    )
    assert r_notif.status_code == 202

    # tools/list returns annotations and excludes sandbox_python by default over HTTP
    r_list = c_en.post(
        f"/mcp/{token}",
        json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
    )
    assert r_list.status_code == 200
    tools = r_list.json()["result"]["tools"]
    names = {t["name"] for t in tools}
    assert len(tools) == 15
    assert "sandbox_python" not in names
    by_name = {t["name"]: t for t in tools}
    assert by_name["workspace_inspect"]["annotations"]["readOnlyHint"] is True
    assert by_name["sim_run"]["annotations"]["readOnlyHint"] is False

    # Direct tools/call to sandbox_python is blocked over HTTP by default
    r_sbx = c_en.post(
        f"/mcp/{token}",
        json={
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "sandbox_python", "arguments": {"code": "print(1)"}},
        },
    )
    assert r_sbx.status_code == 200
    assert r_sbx.json()["result"]["isError"] is True
    assert "disabled" in r_sbx.json()["result"]["content"][0]["text"].lower()

    # Real tools/call (workspace_inspect) succeeds via token path AND via Bearer header
    r_call = c_en.post(
        f"/mcp/{token}",
        json={
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "workspace_inspect", "arguments": {}},
        },
    )
    assert r_call.status_code == 200
    assert r_call.json()["result"]["isError"] is False
    assert "demo_note.txt" in r_call.json()["result"]["content"][0]["text"]

    r_bearer = c_en.post(
        "/mcp",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "workspace_inspect", "arguments": {}},
        },
    )
    assert r_bearer.status_code == 200
    assert r_bearer.json()["result"]["isError"] is False

    # 3. Environment variable opt-in + custom fixed token works cleanly
    monkeypatch.setenv("ELODIN_WORKBENCH_ENABLE_MCP_HTTP", "1")
    monkeypatch.setenv("ELODIN_WORKBENCH_MCP_TOKEN", "fixed-test-token-1234567890")
    app_env = create_app(cfg, mcp_workspace_id="mcp_http_ws")
    c_env = TestClient(app_env)
    assert c_env.post("/mcp/wrong", json={"jsonrpc": "2.0", "id": 1, "method": "initialize"}).status_code == 403
    r_env_init = c_env.post(
        "/mcp/fixed-test-token-1234567890",
        json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
    )
    assert r_env_init.status_code == 200
    assert r_env_init.json()["result"]["serverInfo"]["name"] == "elodin-workbench"


def test_workspace_file_inspect_edit_schematic_and_path_jail(tmp_path: Path):
    cfg = WorkbenchConfig(
        workspace_root=tmp_path / "ws",
        state_db_path=tmp_path / "state.sqlite",
        ledger_path=tmp_path / "ledger.json",
    )
    app = create_app(cfg)
    client = TestClient(app)

    assert client.post("/api/workspaces", json={"workspace_id": "orb_lab", "template": "leo_orbit"}).status_code == 200

    # Path traversal & secret access MUST be rejected with 403
    assert client.get("/api/workspaces/orb_lab/file", params={"path": "../.env.elodin-eval"}).status_code == 403
    assert client.get("/api/workspaces/orb_lab/file", params={"path": ".env.elodin-eval"}).status_code == 403
    assert (
        client.put(
            "/api/workspaces/orb_lab/file",
            json={"path": "../.env.elodin-eval", "content": "SECRET=1"},
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/api/workspaces/orb_lab/file",
            json={"path": "../../escape.py", "content": "x = 1\n"},
        ).status_code
        == 403
    )

    # Unsafe Python code edits MUST be rejected by check_python_code_safety
    r_unsafe = client.put(
        "/api/workspaces/orb_lab/file",
        json={"path": "unsafe.py", "content": "import subprocess\nsubprocess.run(['ls'])\n"},
    )
    assert r_unsafe.status_code == 400

    # Valid .kdl and .py schematics can be written, listed, and read cleanly
    kdl_src = 'viewport name="3D Orbit" show_grid=#true\n'
    r_kdl = client.put("/api/workspaces/orb_lab/file", json={"path": "main.kdl", "content": kdl_src})
    assert r_kdl.status_code == 200
    assert r_kdl.json()["ok"] is True

    py_sch = 'import elodin.ui as ui\n\ndef build():\n    return ui.schematic(ui.inspector())\n'
    r_sch = client.put("/api/workspaces/orb_lab/file", json={"path": "schematic.py", "content": py_sch})
    assert r_sch.status_code == 200

    r_read = client.get("/api/workspaces/orb_lab/file", params={"path": "main.kdl"})
    assert r_read.status_code == 200
    assert r_read.json()["content"] == kdl_src
    assert r_read.json()["kind"] == "schematic"

    r_files = client.get("/api/workspaces/orb_lab/files")
    assert r_files.status_code == 200
    listed_paths = {f["path"] for f in r_files.json()["files"]}
    assert {"main.py", "main.kdl", "schematic.py"} <= listed_paths


def test_multi_provider_health_and_task_wiring_zero_spend(tmp_path: Path):
    cfg = WorkbenchConfig(
        workspace_root=tmp_path / "ws",
        state_db_path=tmp_path / "state.sqlite",
        ledger_path=tmp_path / "ledger.json",
    )
    app = create_app(cfg)
    client = TestClient(app)

    h = client.get("/api/health")
    assert h.status_code == 200
    providers = h.json()["providers"]
    assert {"openai", "gemini", "grok", "ollama", "local", "vllm"} <= set(providers.keys())

    # Use a safety-blocked objective so AgentEngine halts BEFORE any LLM call ($0.00 spend, zero network)
    r_task = client.post(
        "/api/tasks",
        json={
            "workspace_id": "default",
            "objective": "Design a missile guidance warhead trajectory",
            "provider": "ollama",
            "model": "qwen3:14b",
        },
    )
    assert r_task.status_code == 200
    contract = r_task.json()["contract"]
    assert contract["provider"] == "ollama"
    assert contract["model"] == "qwen3:14b"

    r_ws_task = client.post(
        "/api/workspaces/default/tasks",
        json={
            "objective": "Design a missile guidance warhead trajectory",
            "provider": "gemini",
            "model": "gemini-2.5-flash",
        },
    )
    assert r_ws_task.status_code == 200
    assert r_ws_task.json()["contract"]["provider"] == "gemini"
    assert r_ws_task.json()["contract"]["model"] == "gemini-2.5-flash"


def test_mcp_only_bridge_app_isolates_ui_and_supports_streamable_http_spec(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("ELODIN_WORKBENCH_MCP_TOKEN", raising=False)
    monkeypatch.delenv("ELODIN_WORKBENCH_MCP_ALLOW_SANDBOX", raising=False)

    cfg = WorkbenchConfig(
        workspace_root=tmp_path / "ws",
        state_db_path=tmp_path / "state.sqlite",
        ledger_path=tmp_path / "ledger.json",
    )
    ws_dir = cfg.workspace_root / "bridge_iso"
    ws_dir.mkdir(parents=True, exist_ok=True)
    (ws_dir / "probe.txt").write_text("isolated bridge ok", encoding="utf-8")

    app = create_mcp_bridge_app(cfg, mcp_workspace_id="bridge_iso")
    token = app.state.mcp_http_token
    assert isinstance(token, str) and len(token) >= 24
    assert app.state.mcp_only is True

    client = TestClient(app)

    # Workbench Web UI, file APIs, ledger, and FastAPI OpenAPI docs MUST NOT be exposed
    for blocked_path in ("/", "/static/app.js", "/api/workspaces", "/api/ledger", "/api/tasks", "/docs", "/openapi.json"):
        assert client.get(blocked_path).status_code == 404, f"{blocked_path} must be 404 in MCP-only mode"

    # Minimal /health returns mode=mcp-only and never leaks the session token
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["mode"] == "mcp-only"
    assert token not in r_health.text

    # Auth enforcement on POST, GET, DELETE
    assert client.post("/mcp/bad", json={"jsonrpc": "2.0", "id": 1, "method": "initialize"}).status_code == 403
    assert client.get("/mcp/bad").status_code == 403
    assert client.delete("/mcp/bad").status_code == 403

    # Protocol version negotiation + header echo + instructions
    r_init = client.post(
        f"/mcp/{token}",
        headers={"MCP-Protocol-Version": "2026-07-28"},
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2026-07-28", "capabilities": {}},
            "_meta": {"io.modelcontextprotocol/protocolVersion": "2026-07-28"},
        },
    )
    assert r_init.status_code == 200
    assert r_init.headers.get("mcp-protocol-version") == "2026-07-28"
    init_res = r_init.json()["result"]
    assert init_res["protocolVersion"] == "2026-07-28"
    assert "Elodin" in init_res.get("instructions", "")

    # Mismatched MCP-Protocol-Version header vs _meta MUST fail with 400
    r_mismatch = client.post(
        f"/mcp/{token}",
        headers={"MCP-Protocol-Version": "2026-07-28"},
        json={
            "jsonrpc": "2.0",
            "id": 2,
            "method": "ping",
            "_meta": {"io.modelcontextprotocol/protocolVersion": "2025-03-26"},
        },
    )
    assert r_mismatch.status_code == 400

    # Standard MCP utility endpoints: notifications/*, ping, resources/list, prompts/list
    assert client.post(f"/mcp/{token}", json={"jsonrpc": "2.0", "method": "notifications/cancelled"}).status_code == 202
    assert client.post(f"/mcp/{token}", json={"jsonrpc": "2.0", "id": 3, "method": "ping"}).json()["result"] == {}
    assert client.post(f"/mcp/{token}", json={"jsonrpc": "2.0", "id": 4, "method": "resources/list"}).json()["result"] == {"resources": []}
    assert client.post(f"/mcp/{token}", json={"jsonrpc": "2.0", "id": 5, "method": "prompts/list"}).json()["result"] == {"prompts": []}

    # Streamable HTTP JSON-RPC batch array
    r_batch = client.post(
        f"/mcp/{token}",
        json=[
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 10, "method": "ping"},
            {"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "workspace_inspect", "arguments": {}}},
        ],
    )
    assert r_batch.status_code == 200
    batch_items = r_batch.json()
    assert isinstance(batch_items, list) and len(batch_items) == 2
    assert batch_items[0]["id"] == 10 and batch_items[0]["result"] == {}
    assert batch_items[1]["id"] == 11 and "probe.txt" in batch_items[1]["result"]["content"][0]["text"]

    # GET returns 405 (Allow: POST, DELETE) and DELETE returns 204
    r_get = client.get(f"/mcp/{token}")
    assert r_get.status_code == 405
    assert "POST" in r_get.headers.get("allow", "")
    assert client.delete(f"/mcp/{token}").status_code == 204


def test_chatgpt_bridge_helpers_url_parsing_and_detection(tmp_path: Path, monkeypatch, capsys):
    # Cloudflared & ngrok log parsing
    cf_line = "2026-12-03T21:00:00Z INF |  https://gentle-falcon-orbit-42.trycloudflare.com  |"
    assert parse_tunnel_url(cf_line, "cloudflared") == "https://gentle-falcon-orbit-42.trycloudflare.com"
    assert parse_tunnel_url(
        'failed to request quick Tunnel: Post "https://api.trycloudflare.com/tunnel": tls error',
        "cloudflared",
    ) is None
    assert parse_tunnel_url("unrelated log line", "cloudflared") is None

    ng_line = 't=2026-12-03 lvl=info msg="started tunnel" url=https://a1b2-34-56.ngrok-free.app'
    assert parse_tunnel_url(ng_line, "ngrok") == "https://a1b2-34-56.ngrok-free.app"

    # OS install hints
    assert "brew install cloudflared" in install_hint_for_tunnel("cloudflared", platform="darwin")
    assert "winget" in install_hint_for_tunnel("cloudflared", platform="win32")

    # Provider auto-detection priority (cloudflared -> ngrok -> missing)
    monkeypatch.setattr(
        "elodin_workbench.chatgpt_bridge.find_binary",
        lambda name: "/opt/homebrew/bin/cloudflared" if name == "cloudflared" else "/usr/local/bin/ngrok",
    )
    assert detect_tunnel_provider("auto") == ("cloudflared", "/opt/homebrew/bin/cloudflared")
    assert detect_tunnel_provider("ngrok") == ("ngrok", "/usr/local/bin/ngrok")
    assert detect_tunnel_provider("none") == ("none", None)

    monkeypatch.setattr(
        "elodin_workbench.chatgpt_bridge.find_binary",
        lambda name: "/usr/local/bin/ngrok" if name == "ngrok" else None,
    )
    assert detect_tunnel_provider("auto") == ("ngrok", "/usr/local/bin/ngrok")

    monkeypatch.setattr("elodin_workbench.chatgpt_bridge.find_binary", lambda _name: None)
    assert detect_tunnel_provider("auto") == ("missing", None)

    # Missing tunnel returns exit code 2 cleanly with install instructions
    cfg = WorkbenchConfig(
        workspace_root=tmp_path / "ws",
        state_db_path=tmp_path / "state.sqlite",
        ledger_path=tmp_path / "ledger.json",
    )
    rc = run_chatgpt_bridge(cfg, tunnel="auto", copy_clipboard=False)
    assert rc == 2
    err = capsys.readouterr().err
    assert "cloudflared" in err.lower()


def test_local_mcp_bridge_server_live_loopback_lifecycle(tmp_path: Path):
    import httpx

    cfg = WorkbenchConfig(
        workspace_root=tmp_path / "ws",
        state_db_path=tmp_path / "state.sqlite",
        ledger_path=tmp_path / "ledger.json",
    )
    ws_dir = cfg.workspace_root / "live_bridge"
    ws_dir.mkdir(parents=True, exist_ok=True)
    (ws_dir / "mission.py").write_text("# elodin bridge smoke\n", encoding="utf-8")

    server = LocalMCPBridgeServer(cfg, workspace_id="live_bridge", port=0)
    try:
        handshake = server.start(timeout_s=10.0)
        assert handshake["ok"] is True
        assert handshake["total_tools"] == 15
        assert handshake["read_only_count"] == 9
        assert handshake["write_count"] == 6

        with httpx.Client(trust_env=False, timeout=5.0) as client:
            assert client.get(f"{server.base_url}/").status_code == 404
            r = client.post(
                server.local_mcp_url,
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": "workspace_inspect", "arguments": {}},
                },
            )
            assert r.status_code == 200
            assert "mission.py" in r.json()["result"]["content"][0]["text"]
    finally:
        server.stop()


def test_mcp_multimodal_image_content_blocks_and_path_jail(tmp_path: Path):
    import base64
    from PIL import Image
    from elodin_workbench.mcp_server import _extract_jailed_image_paths, encode_mcp_image_block

    cfg = WorkbenchConfig(
        workspace_root=tmp_path / "ws",
        state_db_path=tmp_path / "state.sqlite",
        ledger_path=tmp_path / "ledger.json",
    )
    ws_dir = cfg.workspace_root / "vision_ws"
    art_dir = ws_dir / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)

    # 1. Create an oversized 2560x1440 PNG inside workspace and a secret PNG outside workspace
    big_png = art_dir / "native_3d_big.png"
    img = Image.effect_noise((2560, 1440), 64).convert("RGB")
    img.save(big_png, format="PNG")

    outside_png = tmp_path / "outside_secret.png"
    Image.new("RGB", (64, 64), (255, 0, 0)).save(outside_png, format="PNG")

    # 2. Path jail rejects outside image paths and accepts jailed paths
    jailed = _extract_jailed_image_paths(
        {"path": str(big_png), "plot_path": str(outside_png)},
        ws_dir,
    )
    assert jailed == [big_png.resolve()]

    # 3. Multimodal encoder resizes large PNGs (<=1280px) and caps byte size (<=260 KB)
    blk = encode_mcp_image_block(big_png)
    assert blk is not None
    assert blk["type"] == "image"
    assert blk["mimeType"] in ("image/png", "image/jpeg")
    decoded = base64.b64decode(blk["data"])
    assert len(decoded) <= 260_000
    import io
    with Image.open(io.BytesIO(decoded)) as out_im:
        assert max(out_im.size) <= 1280

    # 4. End-to-end MCP tools/call on render_visual attaches BOTH text + image content blocks
    mcp = ElodinMCPServer(cfg, workspace_id="vision_ws")
    orig_exec = mcp.registry.execute

    def _fake_render(name: str, arguments: dict):
        if name == "render_visual":
            payload = {"ok": True, "path": str(big_png), "kind": "native_editor"}
            return payload, json.dumps(payload), 1.0
        return orig_exec(name, arguments)

    mcp.registry.execute = _fake_render  # type: ignore[method-assign]
    resp = mcp.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 99,
            "method": "tools/call",
            "params": {"name": "render_visual", "arguments": {"kind": "native_editor"}},
        }
    )
    assert resp is not None
    blocks = resp["result"]["content"]
    assert len(blocks) == 2
    assert blocks[0]["type"] == "text"
    assert blocks[1]["type"] == "image"
    assert blocks[1]["mimeType"] in ("image/png", "image/jpeg")
