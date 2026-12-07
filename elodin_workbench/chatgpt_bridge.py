"""One-command zero-hosting ChatGPT Web Chat Mode MCP bridge launcher.

Starts a hardened MCP-only Streamable HTTP server bound strictly to 127.0.0.1
(zero Workbench UI or file-API exposure), verifies the local MCP handshake,
optionally opens a free ephemeral HTTPS tunnel (cloudflared / ngrok), copies
the ready-to-paste ChatGPT MCP URL to the clipboard, and tears down cleanly
on Ctrl+C.
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Optional

import httpx
import uvicorn

from elodin_workbench.config import WorkbenchConfig
from elodin_workbench.server.app import create_mcp_bridge_app

TRYCLOUDFLARE_URL_RE = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
NGROK_URL_RE = re.compile(r"https://[a-zA-Z0-9.-]+\.ngrok(?:-free)?\.(?:app|io|dev)")

DEFAULT_BRIDGE_PORT = 8421


def find_binary(name: str) -> Optional[str]:
    """Find a CLI binary on PATH or common macOS/Linux package manager directories."""
    found = shutil.which(name)
    if found:
        return found
    extra_dirs = [
        Path("/opt/homebrew/bin"),
        Path("/usr/local/bin"),
        Path.home() / ".local" / "bin",
    ]
    for d in extra_dirs:
        candidate = d / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def detect_tunnel_provider(preferred: str = "auto") -> tuple[str, Optional[str]]:
    """Resolve the tunnel provider and binary path based on user preference."""
    pref = (preferred or "auto").strip().lower()
    if pref == "none":
        return ("none", None)
    if pref == "openai-tunnel":
        return ("openai-tunnel", find_binary("tunnel-client"))
    if pref == "cloudflared":
        return ("cloudflared", find_binary("cloudflared"))
    if pref == "ngrok":
        return ("ngrok", find_binary("ngrok"))
    # auto: prefer cloudflared (100% free, zero account), fallback to ngrok
    cf = find_binary("cloudflared")
    if cf:
        return ("cloudflared", cf)
    ng = find_binary("ngrok")
    if ng:
        return ("ngrok", ng)
    return ("missing", None)


def install_hint_for_tunnel(provider: str = "cloudflared", platform: Optional[str] = None) -> str:
    """Return a crisp, OS-specific one-line install instruction for a free tunnel tool."""
    plat = platform or sys.platform
    if provider == "ngrok":
        if plat == "darwin":
            return "brew install ngrok/ngrok/ngrok"
        if plat.startswith("win"):
            return "winget install ngrok.ngrok"
        return "See https://ngrok.com/download"
    # Default: cloudflared (free, no account required)
    if plat == "darwin":
        return "brew install cloudflared"
    if plat.startswith("win"):
        return "winget install Cloudflare.cloudflared"
    return "See https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/"


TRYCLOUDFLARE_RESERVED_HOSTS = frozenset({"api.trycloudflare.com", "www.trycloudflare.com"})


def parse_tunnel_url(line: str, provider: str) -> Optional[str]:
    """Extract the public HTTPS base URL from a tunnel log line."""
    if not line:
        return None
    if provider == "cloudflared":
        for m in TRYCLOUDFLARE_URL_RE.finditer(line):
            url = m.group(0)
            host = url.removeprefix("https://").lower()
            if host not in TRYCLOUDFLARE_RESERVED_HOSTS:
                return url
        return None
    if provider == "ngrok":
        m = NGROK_URL_RE.search(line)
        return m.group(0) if m else None
    return None


def copy_to_clipboard(text: str) -> bool:
    """Best-effort clipboard copy across macOS, Linux, and Windows. Never raises."""
    if not text:
        return False
    cmds: list[list[str]]
    if sys.platform == "darwin":
        cmds = [["pbcopy"]]
    elif sys.platform.startswith("win"):
        cmds = [["clip"]]
    else:
        cmds = [
            ["wl-copy"],
            ["xclip", "-selection", "clipboard"],
            ["xsel", "--clipboard", "--input"],
        ]
    for cmd in cmds:
        exe = find_binary(cmd[0])
        if not exe:
            continue
        try:
            res = subprocess.run(
                [exe, *cmd[1:]],
                input=text,
                text=True,
                capture_output=True,
                timeout=3.0,
                check=False,
            )
            if res.returncode == 0:
                return True
        except Exception:
            continue
    return False


def pick_loopback_port(preferred_port: int = DEFAULT_BRIDGE_PORT, *, allow_fallback: bool = True) -> int:
    """Return preferred_port if free on 127.0.0.1, else pick an ephemeral loopback port."""
    if preferred_port > 0:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", preferred_port))
                return preferred_port
            except OSError:
                if not allow_fallback:
                    raise
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_for_local_health(host: str, port: int, timeout_s: float = 15.0) -> bool:
    """Poll GET /health on loopback (bypassing HTTP_PROXY) until ready."""
    deadline = time.monotonic() + timeout_s
    url = f"http://{host}:{port}/health"
    with httpx.Client(trust_env=False, timeout=1.5) as client:
        while time.monotonic() < deadline:
            try:
                r = client.get(url)
                if r.status_code == 200 and r.json().get("status") == "ok":
                    return True
            except Exception:
                pass
            time.sleep(0.15)
    return False


def verify_mcp_handshake(base_url: str, token: str, timeout_s: float = 10.0) -> dict[str, Any]:
    """Verify initialize + tools/list locally before exposing the endpoint."""
    endpoint = f"{base_url.rstrip('/')}/mcp/{token}"
    with httpx.Client(trust_env=False, timeout=timeout_s) as client:
        r_init = client.post(
            endpoint,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "elodin-self-check", "version": "0.1.0"}},
            },
        )
        if r_init.status_code != 200:
            raise RuntimeError(f"MCP initialize failed with HTTP {r_init.status_code}: {r_init.text[:200]}")
        init_result = r_init.json().get("result") or {}

        r_list = client.post(
            endpoint,
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        )
        if r_list.status_code != 200:
            raise RuntimeError(f"MCP tools/list failed with HTTP {r_list.status_code}: {r_list.text[:200]}")
        tools = (r_list.json().get("result") or {}).get("tools") or []
        read_only = sum(1 for t in tools if (t.get("annotations") or {}).get("readOnlyHint") is True)
        write_gated = len(tools) - read_only
        return {
            "ok": True,
            "server_name": (init_result.get("serverInfo") or {}).get("name", "elodin-workbench"),
            "protocol_version": init_result.get("protocolVersion", "2025-03-26"),
            "total_tools": len(tools),
            "read_only_count": read_only,
            "write_count": write_gated,
        }


class LocalMCPBridgeServer:
    """Runs the MCP-only FastAPI app on 127.0.0.1 inside a managed background thread."""

    def __init__(
        self,
        config: WorkbenchConfig,
        *,
        workspace_id: str = "default",
        port: int = DEFAULT_BRIDGE_PORT,
        allow_port_fallback: bool = True,
        token: Optional[str] = None,
        allow_sandbox: bool = False,
        log_level: str = "warning",
    ) -> None:
        self.config = config
        self.workspace_id = workspace_id
        self.host = "127.0.0.1"
        self.port = pick_loopback_port(port, allow_fallback=allow_port_fallback)
        self.app = create_mcp_bridge_app(
            config,
            mcp_token=token,
            mcp_workspace_id=workspace_id,
            mcp_allow_sandbox=allow_sandbox,
        )
        self.token: str = str(self.app.state.mcp_http_token)
        self.sandbox_enabled: bool = bool(self.app.state.mcp_allow_sandbox)
        self._uv_config = uvicorn.Config(
            self.app,
            host=self.host,
            port=self.port,
            log_level=log_level,
            access_log=False,
        )
        self._server = uvicorn.Server(self._uv_config)
        # Main thread owns SIGINT/SIGTERM so both server + tunnel exit cleanly.
        self._server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
        self._thread: Optional[threading.Thread] = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def local_mcp_url(self) -> str:
        return f"{self.base_url}/mcp/{self.token}"

    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, timeout_s: float = 15.0) -> dict[str, Any]:
        self._thread = threading.Thread(target=self._server.run, name="elodin-mcp-bridge", daemon=True)
        self._thread.start()
        if not wait_for_local_health(self.host, self.port, timeout_s=timeout_s):
            self.stop()
            raise RuntimeError(f"Local MCP bridge server failed to become healthy on {self.base_url}")
        return verify_mcp_handshake(self.base_url, self.token, timeout_s=10.0)

    def stop(self) -> None:
        self._server.should_exit = True
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5.0)

    def __enter__(self) -> "LocalMCPBridgeServer":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


def _poll_ngrok_api_url(timeout_s: float = 1.0) -> Optional[str]:
    try:
        with httpx.Client(trust_env=False, timeout=timeout_s) as client:
            r = client.get("http://127.0.0.1:4040/api/tunnels")
            if r.status_code == 200:
                for t in r.json().get("tunnels") or []:
                    pub = str(t.get("public_url") or "")
                    if pub.startswith("https://"):
                        return pub.rstrip("/")
    except Exception:
        pass
    return None


def _start_tunnel_subprocess(
    provider: str,
    binary: str,
    local_port: int,
    timeout_s: float = 25.0,
) -> tuple[subprocess.Popen[str], str, deque[str]]:
    """Launch cloudflared or ngrok targeting 127.0.0.1:local_port and capture its HTTPS URL."""
    if provider == "cloudflared":
        cmd = [binary, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{local_port}"]
    elif provider == "ngrok":
        cmd = [binary, "http", f"127.0.0.1:{local_port}", "--log", "stdout"]
    else:
        raise ValueError(f"Unsupported tunnel subprocess provider: {provider}")

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    recent_lines: deque[str] = deque(maxlen=40)
    url_holder: dict[str, Optional[str]] = {"url": None}
    found_evt = threading.Event()

    def _reader() -> None:
        assert proc.stdout is not None
        for raw in proc.stdout:
            line = raw.rstrip("\r\n")
            if line:
                recent_lines.append(line)
                if not found_evt.is_set():
                    parsed = parse_tunnel_url(line, provider)
                    if parsed:
                        url_holder["url"] = parsed.rstrip("/")
                        found_evt.set()

    reader_thread = threading.Thread(target=_reader, name=f"elodin-{provider}-reader", daemon=True)
    reader_thread.start()

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if found_evt.is_set() and url_holder["url"]:
            return proc, url_holder["url"], recent_lines
        if provider == "ngrok":
            api_url = _poll_ngrok_api_url(timeout_s=0.5)
            if api_url:
                return proc, api_url, recent_lines
        if proc.poll() is not None:
            break
        time.sleep(0.15)

    _terminate_process(proc)
    tail = "\n".join(list(recent_lines)[-8:])
    raise RuntimeError(
        f"{provider} did not return a public HTTPS tunnel URL within {int(timeout_s)}s."
        + (f"\nRecent {provider} output:\n{tail}" if tail else "")
    )


def _terminate_process(proc: Optional[subprocess.Popen[str]]) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=3.0)
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=2.0)
        except Exception:
            pass


def _print_ready_banner(
    *,
    mcp_url: str,
    copied: bool,
    workspace_id: str,
    local_base_url: str,
    tunnel_label: str,
    handshake: dict[str, Any],
    sandbox_enabled: bool,
    is_public_tunnel: bool,
    extra_instructions: Optional[list[str]] = None,
) -> None:
    sandbox_str = "ON" if sandbox_enabled else "OFF (default)"
    copy_tag = " (copied to clipboard!)" if copied else ""
    bar = "=" * 72
    print(f"\n{bar}")
    print("Elodin Foundry -> ChatGPT Web Chat Mode Bridge READY")
    print(bar)
    print("  Mode:         MCP-only (Workbench Web UI is NOT exposed publicly)")
    print(f"  Workspace:    {workspace_id}")
    print(f"  Local target: {local_base_url}")
    print(f"  Tunnel:       {tunnel_label}")
    print(
        f"  Tools:        {handshake['total_tools']} enabled "
        f"({handshake['read_only_count']} read-only, {handshake['write_count']} write-gated; "
        f"sandbox_python {sandbox_str})"
    )
    print(f"\n  ChatGPT MCP URL{copy_tag}:")
    print(f"    {mcp_url}\n")
    if extra_instructions:
        for line in extra_instructions:
            print(f"  {line}")
    elif is_public_tunnel:
        print("  Connect in ChatGPT Web (3 steps):")
        print("    1. Open https://chatgpt.com -> Settings -> Apps & Connectors (enable Developer Mode)")
        print('    2. Click "Add custom MCP server" -> Paste the URL above -> Auth: "No Auth" -> Save')
        print("    3. Start chatting! Press Ctrl+C here when done to close the tunnel immediately.")
        print("\n  Tip: You can still run ./launch_workbench.sh locally (port 8420) at the same time")
        print("       to inspect workspaces and 3D trajectories privately on your machine.")
        print("  Security: Treat this URL like a password (do not share or screenshot it).")
    else:
        print("  Local MCP-only bridge is running on loopback (no public tunnel opened).")
        print("  Press Ctrl+C here when done to stop the bridge.")
    print(f"{bar}\n", flush=True)


def run_chatgpt_bridge(
    config: WorkbenchConfig,
    *,
    workspace_id: str = "default",
    port: int = DEFAULT_BRIDGE_PORT,
    explicit_port: bool = False,
    tunnel: str = "auto",
    token: Optional[str] = None,
    copy_clipboard: bool = True,
    allow_sandbox: bool = False,
) -> int:
    """Start the MCP-only local server + optional free tunnel and block until Ctrl+C."""
    provider, binary = detect_tunnel_provider(tunnel)

    if provider == "missing":
        hint = install_hint_for_tunnel("cloudflared")
        print("No local HTTPS tunnel tool found (checked: cloudflared, ngrok).", file=sys.stderr)
        print("\nTo connect Elodin Foundry to ChatGPT Web for $0 (no account needed):", file=sys.stderr)
        print(f"  1. Install cloudflared:  {hint}", file=sys.stderr)
        print("  2. Re-run:               ./launch_chatgpt_bridge.sh", file=sys.stderr)
        print("\nOther options:", file=sys.stderr)
        print("  - Outbound-only OpenAI tunnel (Path A): elodin-workbench chatgpt-bridge --tunnel openai-tunnel", file=sys.stderr)
        print("  - Local MCP-only server without tunnel: elodin-workbench chatgpt-bridge --tunnel none", file=sys.stderr)
        return 2

    if provider in ("cloudflared", "ngrok") and not binary:
        hint = install_hint_for_tunnel(provider)
        print(f"Requested tunnel '{provider}' is not installed.", file=sys.stderr)
        print(f"Install it with:  {hint}", file=sys.stderr)
        return 2

    try:
        bridge = LocalMCPBridgeServer(
            config,
            workspace_id=workspace_id,
            port=port,
            allow_port_fallback=not explicit_port,
            token=token,
            allow_sandbox=allow_sandbox,
        )
    except OSError as exc:
        print(f"Could not bind local MCP bridge on 127.0.0.1:{port}: {exc}", file=sys.stderr)
        return 1

    stop_event = threading.Event()
    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _on_signal(_signum: int, _frame: Any) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    tunnel_proc: Optional[subprocess.Popen[str]] = None
    try:
        print(f"Starting Elodin Foundry MCP-only server on {bridge.base_url} (workspace: {workspace_id})...", flush=True)
        handshake = bridge.start()

        if provider in ("cloudflared", "ngrok"):
            assert binary is not None
            print(f"Opening free ephemeral HTTPS tunnel via {provider}...", flush=True)
            tunnel_proc, public_base_url, _recent = _start_tunnel_subprocess(provider, binary, bridge.port)
            # Brief grace pause so Cloudflare/ngrok edge routing propagates before user pastes.
            time.sleep(1.0)
            full_url = f"{public_base_url}/mcp/{bridge.token}"
            copied = copy_to_clipboard(full_url) if copy_clipboard else False
            _print_ready_banner(
                mcp_url=full_url,
                copied=copied,
                workspace_id=workspace_id,
                local_base_url=bridge.base_url,
                tunnel_label=f"{provider} (free, ephemeral HTTPS)",
                handshake=handshake,
                sandbox_enabled=bridge.sandbox_enabled,
                is_public_tunnel=True,
            )
        elif provider == "openai-tunnel":
            local_url = bridge.local_mcp_url
            copied = copy_to_clipboard(local_url) if copy_clipboard else False
            extra = [
                "Connect via Path A (Official openai/tunnel-client, zero public URL):",
                f"  - HTTP target (running now): {local_url}",
                f"  - Or stdio target (no port): .venv/bin/elodin-workbench mcp --workspace {workspace_id}",
                "  - Attach your tunnel in ChatGPT Web -> Settings -> Apps & Connectors.",
                "  - Press Ctrl+C here when done to stop the local MCP server.",
            ]
            _print_ready_banner(
                mcp_url=local_url,
                copied=copied,
                workspace_id=workspace_id,
                local_base_url=bridge.base_url,
                tunnel_label="openai/tunnel-client (outbound-only, local target ready)",
                handshake=handshake,
                sandbox_enabled=bridge.sandbox_enabled,
                is_public_tunnel=False,
                extra_instructions=extra,
            )
        else:
            local_url = bridge.local_mcp_url
            copied = copy_to_clipboard(local_url) if copy_clipboard else False
            _print_ready_banner(
                mcp_url=local_url,
                copied=copied,
                workspace_id=workspace_id,
                local_base_url=bridge.base_url,
                tunnel_label="none (loopback only)",
                handshake=handshake,
                sandbox_enabled=bridge.sandbox_enabled,
                is_public_tunnel=False,
            )

        while not stop_event.is_set():
            if not bridge.is_alive():
                print("Local MCP bridge server exited unexpectedly.", file=sys.stderr)
                return 1
            if tunnel_proc is not None and tunnel_proc.poll() is not None:
                print(
                    f"Tunnel process ({provider}) exited unexpectedly (code {tunnel_proc.returncode}).",
                    file=sys.stderr,
                )
                return 1
            stop_event.wait(timeout=0.4)

        print("\nShutting down ChatGPT MCP bridge and closing tunnel...", flush=True)
        return 0
    except KeyboardInterrupt:
        print("\nShutting down ChatGPT MCP bridge and closing tunnel...", flush=True)
        return 0
    except Exception as exc:
        print(f"ChatGPT MCP bridge error: {exc}", file=sys.stderr)
        return 1
    finally:
        _terminate_process(tunnel_proc)
        bridge.stop()
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)
