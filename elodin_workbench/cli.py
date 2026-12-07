"""Elodin Workbench CLI entrypoint (`elodin-workbench`)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from elodin_workbench.chatgpt_bridge import (
    DEFAULT_BRIDGE_PORT,
    detect_tunnel_provider,
    install_hint_for_tunnel,
    run_chatgpt_bridge,
)
from elodin_workbench.config import WorkbenchConfig
from elodin_workbench.mcp_server import ElodinMCPServer
from elodin_workbench.providers import SharedAPILedger
from elodin_workbench.runtime import AgentEngine


def cmd_doctor(config: WorkbenchConfig) -> int:
    print("Elodin Workbench Environment Doctor")
    print(f"  Python:        {config.python_bin}")
    print(f"  elodin:        {config.elodin_bin or 'NOT FOUND'}")
    print(f"  elodin-db:     {config.elodin_db_bin or 'NOT FOUND'}")
    print(f"  Workspace dir: {config.workspace_root}")
    print(f"  State DB:      {config.state_db_path}")
    print(f"  API Ledger:    {config.ledger_path}")
    tunnel_name, tunnel_bin = detect_tunnel_provider("auto")
    if tunnel_bin:
        print(f"  ChatGPT tunnel:{' '}{tunnel_name} ({tunnel_bin})")
    else:
        print(f"  ChatGPT tunnel: NOT FOUND (optional for ChatGPT Web: {install_hint_for_tunnel('cloudflared')})")
    if config.ledger_path.exists():
        s = SharedAPILedger(config.ledger_path).summary()
        print(f"  Budget used:   ${s['total_spent_usd']:.6f} / ${s['authorized_ceiling_usd']:.2f} USD")
    ok = bool(config.elodin_bin and config.elodin_db_bin)
    print(f"  Status:        {'READY' if ok else 'DEGRADED (missing elodin binaries)'}")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="elodin-workbench",
        description="Agent-native engineering workbench for Elodin simulations, telemetry, and verification.",
    )
    sub = parser.add_subparsers(dest="command")

    p_serve = sub.add_parser("serve", help="Launch the Elodin Workbench web interface & API server")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8420)
    p_serve.add_argument("--workspace-root", type=Path, default=None)
    p_serve.add_argument(
        "--enable-mcp-http",
        action="store_true",
        default=False,
        help="Opt-in: expose token-protected Streamable HTTP MCP JSON-RPC bridge at /mcp/<token>",
    )
    p_serve.add_argument(
        "--mcp-workspace",
        default="default",
        help="Workspace ID used by the Streamable HTTP MCP bridge (default: default)",
    )

    p_run = sub.add_parser("run", help="Execute a natural-language engineering objective")
    p_run.add_argument("objective", help="Engineering objective in plain language")
    p_run.add_argument("--workspace", default="default", help="Workspace name")
    p_run.add_argument("--provider", default="openai")
    p_run.add_argument("--model", default="gpt-6-luna")
    p_run.add_argument("--budget", type=float, default=0.25, help="Per-task USD budget ceiling")
    p_run.add_argument("--max-steps", type=int, default=16)

    p_resume = sub.add_parser("resume", help="Resume a paused or interrupted durable task")
    p_resume.add_argument("task_id", help="Persisted task ID")
    p_resume.add_argument("--reply", default=None, help="Optional clarification answer")

    p_mcp = sub.add_parser("mcp", help="Run the Elodin Workbench MCP stdio server")
    p_mcp.add_argument("--workspace", default="default")

    p_bridge = sub.add_parser(
        "chatgpt-bridge",
        help="One-command MCP-only server + free HTTPS tunnel for ChatGPT Web Chat Mode",
    )
    p_bridge.add_argument("--workspace", default="default", help="Workspace ID to expose over MCP (default: default)")
    p_bridge.add_argument("--workspace-root", type=Path, default=None)
    p_bridge.add_argument(
        "--port",
        type=int,
        default=None,
        help=f"Local loopback port for the MCP-only server (default: {DEFAULT_BRIDGE_PORT}, auto-fallback if busy)",
    )
    p_bridge.add_argument(
        "--tunnel",
        choices=("auto", "cloudflared", "ngrok", "openai-tunnel", "none"),
        default="auto",
        help="Tunnel mode: auto (cloudflared->ngrok), cloudflared, ngrok, openai-tunnel, or none",
    )
    p_bridge.add_argument(
        "--token",
        default=None,
        help="Optional fixed MCP session secret (defaults to ELODIN_WORKBENCH_MCP_TOKEN or a fresh 192-bit token)",
    )
    p_bridge.add_argument(
        "--no-copy",
        action="store_true",
        default=False,
        help="Do not copy the generated ChatGPT MCP URL to the system clipboard",
    )
    p_bridge.add_argument(
        "--allow-sandbox",
        action="store_true",
        default=False,
        help="Opt-in: expose sandbox_python over HTTP MCP (disabled by default)",
    )

    sub.add_parser("doctor", help="Check Elodin binaries, SDK, and budget status")

    args = parser.parse_args(argv)
    config = WorkbenchConfig()

    if args.command == "doctor":
        return cmd_doctor(config)

    if args.command == "mcp":
        ElodinMCPServer(config, workspace_id=args.workspace).serve_stdio()
        return 0

    if args.command == "chatgpt-bridge":
        if getattr(args, "workspace_root", None):
            config.workspace_root = args.workspace_root.resolve()
        explicit_port = args.port is not None
        bridge_port = int(args.port) if explicit_port else DEFAULT_BRIDGE_PORT
        return run_chatgpt_bridge(
            config,
            workspace_id=args.workspace,
            port=bridge_port,
            explicit_port=explicit_port,
            tunnel=args.tunnel,
            token=args.token,
            copy_clipboard=not bool(args.no_copy),
            allow_sandbox=bool(args.allow_sandbox),
        )

    if args.command == "run":
        engine = AgentEngine(config)
        ws_dir = config.workspace_root / args.workspace
        contract = engine.create_task(
            workspace_id=args.workspace,
            workspace_dir=ws_dir,
            objective=args.objective,
            provider=args.provider,
            model=args.model,
            budget_usd=args.budget,
            max_steps=args.max_steps,
        )
        res = engine.execute_task(
            contract.task_id,
            on_event=lambda e: print(f"[event] {json.dumps(e)}", file=sys.stderr),
        )
        print(json.dumps({k: v for k, v in res.items() if k != "messages"}, indent=2))
        return 0 if res.get("status") == "completed" else 1

    if args.command == "resume":
        engine = AgentEngine(config)
        if args.reply:
            res = engine.provide_clarification_and_resume(args.task_id, args.reply)
        else:
            res = engine.execute_task(args.task_id)
        print(json.dumps({k: v for k, v in res.items() if k != "messages"}, indent=2))
        return 0 if res.get("status") == "completed" else 1

    if args.command == "serve" or args.command is None:
        if getattr(args, "workspace_root", None):
            config.workspace_root = args.workspace_root.resolve()
        import uvicorn
        from elodin_workbench.server.app import create_app

        cli_enable_mcp = bool(getattr(args, "enable_mcp_http", False))
        env_enable_mcp = os.environ.get("ELODIN_WORKBENCH_ENABLE_MCP_HTTP", "").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        enable_mcp_http = cli_enable_mcp or env_enable_mcp
        mcp_workspace = getattr(args, "mcp_workspace", "default") or "default"

        app = create_app(
            config,
            enable_mcp_http=enable_mcp_http,
            mcp_workspace_id=mcp_workspace,
        )
        host = getattr(args, "host", "127.0.0.1")
        port = getattr(args, "port", 8420)
        print(f"Elodin Workbench running at http://{host}:{port}")
        if app.state.mcp_http_enabled and app.state.mcp_http_token:
            tok = app.state.mcp_http_token
            sandbox_state = "ENABLED" if app.state.mcp_allow_sandbox else "DISABLED (default)"
            print(f"Streamable HTTP MCP bridge ENABLED (workspace: {app.state.mcp_workspace_id}):")
            print(f"  Local MCP URL (token path): http://{host}:{port}/mcp/{tok}")
            print(f"  Local MCP URL (Bearer):     http://{host}:{port}/mcp  (Authorization: Bearer {tok})")
            print(f"  sandbox_python over HTTP:   {sandbox_state}")
            if host not in ("127.0.0.1", "localhost", "::1"):
                print("  WARNING: Bound to non-loopback host; keep behind HTTPS and keep session token secret.")
            print("ChatGPT Web Chat Mode zero-hosting tunnel options:")
            print(f"  Path A (Recommended, outbound-only): openai/tunnel-client -> http://{host}:{port}/mcp/{tok}")
            print(f"  Path B (Ephemeral HTTPS tunnel):     cloudflared tunnel --url http://{host}:{port}")
            print(f"                                       then add https://<subdomain>.trycloudflare.com/mcp/{tok}")
            print("  Guide: docs/CHATGPT_WEB_MCP.md")
        uvicorn.run(app, host=host, port=port, log_level="info")
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
