# Connecting Elodin Foundry to ChatGPT Web Chat Mode (Zero-Hosting MCP Guide)

Elodin Foundry runs locally on your machine using your own unmodified **Elodin v0.21.1** binaries, CPU/JAX execution, and Metal GPU 3D editor. You can connect it directly to **ChatGPT Web Chat Mode (`chatgpt.com`)** using your own paid ChatGPT subscription — with **zero cloud hosting required from the repository author**.

---

## 1. How ChatGPT Web Custom MCP Connectors Work

Unlike local desktop MCP clients (Claude Desktop, Cursor, Antigravity, Codex CLI), **`chatgpt.com` runs in OpenAI's cloud** and cannot spawn local `stdio` processes or call `http://127.0.0.1:...` directly.

To connect a local MCP server to ChatGPT Web Chat Mode:

- **Plan eligibility**:
  - **Plus & Pro**: Enable Developer Mode / Custom Connectors under **Settings → Apps & Connectors → Add custom MCP server** for personal workflows.
  - **Business, Enterprise, & Edu**: Full read + write custom MCP connectors with workspace admin governance and RBAC.
  - **Free / Go**: Cannot attach arbitrary custom MCP servers (directory connectors only).
- **Transport**: **Streamable HTTP** JSON-RPC 2.0 (`POST /mcp` or `POST /mcp/<session-token>` over HTTPS). Legacy `stdio` (`elodin-workbench mcp`) only reaches ChatGPT Web if bridged through a tunnel client that supports stdio (such as `openai/tunnel-client` in Path A below).
- **Read vs. Write Tool Confirmations (`readOnlyHint`)**:
  - ChatGPT inspects each tool's MCP `annotations.readOnlyHint` and `annotations.destructiveHint`.
  - Tools marked `readOnlyHint: true` execute smoothly as read-only inspection/analysis calls.
  - Tools marked `readOnlyHint: false` trigger ChatGPT's interactive write-confirmation prompt (with per-conversation approval memory).

### Elodin Foundry MCP Tool Classification

Elodin Foundry exports its typed `ToolRegistry` directly over both `stdio` and opt-in Streamable HTTP with explicit MCP annotations:

| Category | Tools | `readOnlyHint` | Enabled over HTTP MCP by default? |
| :--- | :--- | :---: | :---: |
| **Read-Only Inspection, Analysis, & Verification** (9) | `ask_clarification`, `db_inspect`, `db_query`, `physics_analyze`, `render_visual`, `skill_retrieve`, `verify_contract`, `workflow_run`, `workspace_inspect` | `true` | Yes |
| **Write / Simulation Execution** (6) | `checkpoint_manage`, `schematic_generate`, `sim_create_or_edit`, `sim_run`, `sim_sweep`, `sim_validate` | `false` | Yes (confirmation-gated in ChatGPT) |
| **Arbitrary Python Sandbox** (1) | `sandbox_python` | `false` | **No (Disabled by default)** — opt in only via `ELODIN_WORKBENCH_MCP_ALLOW_SANDBOX=1` |

> **Note:** Over local `stdio` (`elodin-workbench mcp`), all 16 tools are exposed. Over Streamable HTTP (`/mcp`), `sandbox_python` is withheld from both `tools/list` and `tools/call` unless explicitly enabled via `ELODIN_WORKBENCH_MCP_ALLOW_SANDBOX=1`.
>
> **Multimodal Visual Feedback (`type: "image"`):** Whenever `render_visual` or `sim_sweep` produces a workspace-jailed PNG (trajectory plot, telemetry timeseries, optimizer convergence curve, Monte Carlo dispersion histogram, or native Metal Bevy 3D Editor screenshot), `ElodinMCPServer` automatically attaches a resized (`<= 1280px`), compressed (`<= 260 KB`) MCP `image` content block alongside the JSON telemetry payload so ChatGPT Web can visually inspect Elodin outputs directly — and you can run `./launch_workbench.sh` (`http://127.0.0.1:8420`) simultaneously as a live interactive 3D Mission Control mirror.

---

## 2. Quickest Way: One-Command Bridge (`./launch_chatgpt_bridge.sh`)

You do **not** need to run two terminals or risk exposing the local Workbench Web UI. Elodin Foundry includes a dedicated **MCP-only bridge launcher** that:

1. Starts a hardened **MCP-only** Streamable HTTP server on `127.0.0.1:8421` (the Workbench Web UI `/` and file APIs return `404` and are never exposed over the tunnel — you can still run `./launch_workbench.sh` privately on port `8420` at the same time!).
2. Automatically opens a free ephemeral HTTPS tunnel via `cloudflared` (zero Cloudflare account needed; falls back to `ngrok` if installed).
3. Verifies the local MCP handshake and copies the ready-to-paste `https://.../mcp/<session-token>` URL directly to your clipboard.
4. Tears down both the tunnel and local MCP server cleanly when you press `Ctrl+C`.

### One-Time Install (Free, No Account)

On macOS (Homebrew):

```bash
brew install cloudflared
```

*(Windows: `winget install Cloudflare.cloudflared`; Linux: install `cloudflared` from Cloudflare downloads.)*

### Launch & Connect (~60 Seconds)

```bash
./launch_chatgpt_bridge.sh
# or directly:
.venv/bin/elodin-workbench chatgpt-bridge --workspace default
```

Then in **ChatGPT Web (`chatgpt.com`)**:
1. Go to **Settings → Apps & Connectors** (enable **Developer Mode**) → **Add custom MCP server**.
2. Paste the copied `https://<random>.trycloudflare.com/mcp/<session-token>` URL.
3. Choose **No Auth** → click **Save** and start chatting!
4. Press **`Ctrl+C`** in your terminal when done to close the tunnel immediately.

**Useful options:**
- `--workspace <name>`: Choose which workspace ChatGPT works in (default: `default`).
- `--tunnel openai-tunnel`: Start the MCP-only loopback target for Path A (`openai/tunnel-client`, zero public URL).
- `--tunnel none`: Start the MCP-only loopback server without opening an external tunnel (for local `curl` testing or a custom tunnel).
- `--token <secret>` (or `ELODIN_WORKBENCH_MCP_TOKEN`): Reuse a fixed secret instead of generating a fresh 192-bit token per session.

---

## 3. Manual / Advanced Zero-Hosting Connection Paths

Choose either **Path A** (most secure, outbound-only via OpenAI's tunnel relay) or **Path B** (manual two-terminal tunnel).

### Path A (Recommended for Security): Official `openai/tunnel-client`

OpenAI's open-source `openai/tunnel-client` runs locally alongside Elodin Foundry and opens an **outbound-only HTTPS connection** to OpenAI's tunnel relay (`/v1/mcp/{tunnel_id}`).

**Why choose Path A:**
- Zero open inbound ports and zero public URLs exposed to the internet.
- Supports **both** local `stdio` (`elodin-workbench mcp`) and local Streamable HTTP (`elodin-workbench serve --enable-mcp-http`).
- Integrates natively in ChatGPT Web (**Settings → Apps & Connectors → Tunnel**).

**Prerequisites:** An OpenAI Platform account to create a `tunnel_id` and scoped `CONTROL_PLANE_API_KEY` (Tunnels Read+Use).

#### Option A1 — Bridge directly to local `stdio` (no HTTP port needed)

Point `openai/tunnel-client` at Elodin Foundry's `stdio` entrypoint:

```bash
.venv/bin/elodin-workbench mcp --workspace default
```

#### Option A2 — Bridge to local Streamable HTTP `/mcp`

1. Start Elodin Foundry bound strictly to loopback with HTTP MCP enabled:

   ```bash
   .venv/bin/elodin-workbench serve --host 127.0.0.1 --port 8420 --enable-mcp-http
   ```

2. Copy the printed session URL (`http://127.0.0.1:8420/mcp/<session-token>` or `http://127.0.0.1:8420/mcp` with `Authorization: Bearer <session-token>`) into your `openai/tunnel-client` target configuration.
3. Attach the tunnel in ChatGPT Web (**Settings → Apps & Connectors**).

---

### Path B (Zero-Account Instant Local Tunnel): `--enable-mcp-http` + `cloudflared` or `ngrok`

If you want to connect directly from ChatGPT Web without creating an OpenAI Platform tunnel key:

1. **Start Elodin Foundry with the opt-in Streamable HTTP bridge** (bound to `127.0.0.1` only):

   ```bash
   .venv/bin/elodin-workbench serve --host 127.0.0.1 --port 8420 --enable-mcp-http
   ```

   Or via environment variable:

   ```bash
   ELODIN_WORKBENCH_ENABLE_MCP_HTTP=1 .venv/bin/elodin-workbench serve
   ```

   Startup prints a cryptographically random 192-bit URL-safe session token (`secrets.token_urlsafe(24)`), for example:

   ```text
   Elodin Workbench running at http://127.0.0.1:8420
   Streamable HTTP MCP bridge ENABLED (workspace: default):
     Local MCP URL (token path): http://127.0.0.1:8420/mcp/<session-token>
     Local MCP URL (Bearer):     http://127.0.0.1:8420/mcp  (Authorization: Bearer <session-token>)
     sandbox_python over HTTP:   DISABLED (default)
   ```

   *(To reuse a stable token across restarts for an existing connector, set `ELODIN_WORKBENCH_MCP_TOKEN=<your-high-entropy-secret>` before starting.)*

2. **Open an ephemeral HTTPS tunnel to `127.0.0.1:8420`** in a second terminal:

   - **Cloudflare Quick Tunnel (free, no account required):**
     ```bash
     cloudflared tunnel --url http://127.0.0.1:8420
     ```
   - **Or ngrok:**
     ```bash
     ngrok http 8420
     ```

3. **Register the connector in ChatGPT Web**:
   - Open `chatgpt.com` → **Settings → Apps & Connectors** (with Developer Mode enabled) → **Add custom MCP server**.
   - **MCP Server URL:**
     ```text
     https://<ephemeral-subdomain>.trycloudflare.com/mcp/<session-token>
     ```
   - **Authentication:** Select **No Auth** (ChatGPT Web's custom MCP UI supports **No Auth** or **OAuth 2.1**, not static `Authorization: Bearer` headers; authentication is enforced by the unguessable high-entropy `/mcp/<session-token>` path segment).
   - Save and start chatting — ChatGPT can now inspect workspaces, author Elodin simulations, run `elodin-db` locally on your machine, analyze telemetry, and independently verify engineering contracts.

4. **Shut down when done:** Stop `cloudflared`/`ngrok` (`Ctrl+C`) to immediately close the tunnel.

---

## 4. Verifying Your Local Streamable HTTP Endpoint

Before starting a tunnel, verify the local endpoint with `curl`:

```bash
# 1. Inspect non-secret MCP bridge status (never exposes the session token)
curl -s http://127.0.0.1:8420/api/mcp-status | jq .

# 2. Verify JSON-RPC initialize against your token-protected path
curl -s -X POST "http://127.0.0.1:8420/mcp/<session-token>" \
  -H "Content-Type: application/json" \
  -d '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}' | jq .

# 3. Verify tools/list (annotations + sandbox_python excluded by default)
curl -s -X POST "http://127.0.0.1:8420/mcp/<session-token>" \
  -H "Content-Type: application/json" \
  -d '{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}' | jq '.result.tools | map({name, annotations})'

# 4. Run a read-only workspace inspection
curl -s -X POST "http://127.0.0.1:8420/mcp/<session-token>" \
  -H "Content-Type: application/json" \
  -d '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"workspace_inspect","arguments":{}}}' | jq .
```

Requests without `--enable-mcp-http` return **HTTP 404**. Requests with a missing or mismatched token return **HTTP 403**.

---

## 5. Optional Future Upgrade: OpenAI Apps SDK Inline 3D Widgets (`ui://`)

> **Status: Optional roadmap upgrade (not yet bundled in this release).**

ChatGPT Web supports the **OpenAI Apps SDK** over Streamable HTTP MCP, which allows an MCP server to register HTML UI resources (`ui://widget/trajectory.html`, `mimeType: "text/html+skybridge"`) that read structured results from `window.openai.toolOutput`.

In a future update, Elodin Foundry can expose a lightweight `ui://widget/trajectory.html` resource referencing our multi-entity 3D trajectory canvas and verification badge payload so that whenever ChatGPT calls `sim_run` or `verify_contract` over your local tunnel, **ChatGPT renders an interactive 3D trajectory viewport and SHA-256 verification summary inline inside the chat thread** while all physics computation remains local.

---

## 6. Security Model & Caveats

Exposing local engineering tools to a cloud chat client demands defense-in-depth. Elodin Foundry enforces the following boundaries:

1. **Loopback bind by default (`127.0.0.1`)**: Never bind to `0.0.0.0` unless you explicitly know what network perimeter protects it.
2. **Strict opt-in**: The Streamable HTTP `/mcp` bridge is **disabled by default** (returns HTTP `404`) and only activates when `--enable-mcp-http` or `ELODIN_WORKBENCH_ENABLE_MCP_HTTP=1` is passed.
3. **High-entropy session token protection**: Generates a fresh 24-byte URL-safe secret (`secrets.token_urlsafe(24)`) per session unless `ELODIN_WORKBENCH_MCP_TOKEN` is set, checked in constant time via `secrets.compare_digest`. The raw token is **never** returned by `/api/mcp-status` or `/api/health`.
4. **`sandbox_python` disabled over HTTP by default**: Remote HTTP MCP callers cannot run arbitrary Python snippets unless the local operator explicitly sets `ELODIN_WORKBENCH_MCP_ALLOW_SANDBOX=1`.
5. **Existing Elodin Foundry invariants remain active**:
   - **Workspace path jail** (`resolve_jailed_path`): blocks `../` path traversal and refuses access to `.env`, `.env.elodin-eval`, and SSH keys.
   - **Static code & domain safety filters** (`check_objective_safety`, `check_python_code_safety`): enforces non-weaponized, non-live-actuation simulation boundaries and blocks `subprocess`, network clients, and credential access inside authored simulations.
   - **Sandboxed DuckDB telemetry queries**: `enable_external_access = false`, read-only `SELECT`/`WITH` only, locked configuration.
   - **Reversible checkpoints & overwrite gates**: automatic pre-edit snapshots and explicit approval checks on destructive actions.
   - **Secret scrubbing**: `scrub_dict` / `redact_secrets` scrub accidental API key patterns from tool outputs.

**Operational caveats for Path B (public quick tunnels):**
- Treat the full tunnel URL (`https://<subdomain>.trycloudflare.com/mcp/<session-token>`) like a private password — do not paste it into screenshots, shared logs, or public chats.
- Prefer **`./launch_chatgpt_bridge.sh`** (which runs in **MCP-only mode** on port `8421` and blocks `/`, `/static`, `/docs`, and `/api/*` with `404`) rather than tunneling the full Workbench UI server (`8420`). When running on untrusted networks, prefer **Path A (`openai/tunnel-client`)**, and shut down quick tunnels immediately after your session ends.

---

## 7. Comparison: ChatGPT Web vs. Native Desktop MCP Clients

| Client | Transport | Tunnel Required? | Setup Command |
| :--- | :--- | :---: | :--- |
| **Claude Desktop / Cursor / Antigravity / Codex** | Local `stdio` | No | `.venv/bin/elodin-workbench mcp --workspace default` |
| **ChatGPT Web (`chatgpt.com`) — One-Command Bridge** | MCP-only Streamable HTTP (`/mcp/<token>`) | Auto free HTTPS (`cloudflared` / `ngrok`) | `./launch_chatgpt_bridge.sh` (or `elodin-workbench chatgpt-bridge`) |
| **ChatGPT Web (`chatgpt.com`) — Path A** | `stdio` or MCP-only HTTP | Outbound-only (`openai/tunnel-client`) | `elodin-workbench mcp` or `elodin-workbench chatgpt-bridge --tunnel openai-tunnel` |
| **ChatGPT Web (`chatgpt.com`) — Manual Path B** | Streamable HTTP (`/mcp/<token>`) | Ephemeral HTTPS (`cloudflared` / `ngrok`) | `elodin-workbench serve --enable-mcp-http` + `cloudflared tunnel --url http://127.0.0.1:8420` |
