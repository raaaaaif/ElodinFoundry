# ChatGPT Web Chat Mode & MCP Plugin Integration Research (2026)

## Verdict: YES — Possible With Zero Author Hosting (Open-Source Local Bridge)

A user with their own paid ChatGPT subscription (**Plus, Pro, Business, Enterprise, or Edu**) CAN connect an open-source, locally installed **Elodin Foundry** MCP server directly to **`chatgpt.com` Web Chat Mode** (not Codex!), with **zero cloud hosting required from the repo author**.

## 1. How ChatGPT Web Custom MCP Servers Work (2025–2026)
- **Where users enable it**: ChatGPT Web -> Settings -> Apps/Connectors (Developer Mode) or `chatgpt.com/plugins` -> **Add custom MCP server**.
- **Transport required**: **Streamable HTTP** (`/mcp` endpoint over HTTPS; legacy SSE also supported, but Streamable HTTP is standard in 2026). Plain `stdio` MCP (`elodin-workbench mcp`) cannot be called directly by `chatgpt.com` because ChatGPT Web runs in OpenAI's cloud and rejects `http://localhost:...` as an unsafe URL.
- **Plan eligibility**:
  - **Free / Go**: Cannot attach custom MCP servers (directory apps only).
  - **Plus & Pro**: Can enable Developer Mode / Add custom MCP servers for personal workflows. Note: some personal tiers distinguish read vs. write tool confirmations strictly.
  - **Business / Enterprise / Edu**: Full read + write custom MCP connectors with admin governance / RBAC.
- **Read vs. Write Tool Annotations (`readOnlyHint`)**:
  - ChatGPT inspects MCP tool `annotations.readOnlyHint`. Any tool WITHOUT `readOnlyHint: true` is treated as a **write/mutating action** and triggers an interactive user confirmation prompt in chat (with per-conversation approval memory).
  - Therefore, cleanly annotating Elodin Foundry's 8 read-only tools (`workspace_inspect`, `skill_retrieve`, `db_inspect`, `db_query`, `physics_analyze`, `verify_contract`, `render_visual`, `workflow_run`) with `readOnlyHint: true` while keeping mutating tools (`sim_create_or_edit`, `sim_run`, `sim_sweep`, `schematic_generate`, `checkpoint_manage`, `sandbox_python`) write-gated yields dramatically smoother AND safer ChatGPT UX!

## 2. Three Zero-Hosting Architecture Paths for Open-Source Users

### Path A (Recommended for Security): Official `openai/tunnel-client` (Secure MCP Tunnel)
- **How it works**: OpenAI's open-source `openai/tunnel-client` runs locally on the user's machine alongside Elodin Foundry and opens an **outbound-only HTTPS connection** to OpenAI's tunnel relay (`/v1/mcp/{tunnel_id}`).
- **Why it's great**:
  - Zero inbound ports, zero public IP, zero hosting by repo author.
  - Supports **both** local stdio (`elodin-workbench mcp`) AND local HTTP MCP (`/mcp`)!
  - Works natively in ChatGPT Web (`chatgpt.com/#settings/Connectors` -> Tunnel).
- **Friction**: User needs an OpenAI Platform account to create a `tunnel_id` and scoped `CONTROL_PLANE_API_KEY` (Tunnels Read+Use).

### Path B (Zero-Account Instant Local Tunnel): Streamable HTTP `/mcp` + `cloudflared` or `ngrok`
- **How it works**:
  1. User runs local Elodin Foundry with Streamable HTTP MCP enabled: `elodin-workbench serve --enable-mcp-http` (bound to `127.0.0.1:8420`, exposing `/mcp`).
  2. User runs a one-line ephemeral HTTPS tunnel:
     - `cloudflared tunnel --url http://127.0.0.1:8420` (free, zero account!) or `ngrok http 8420`.
  3. User pastes `https://<ephemeral-subdomain>.trycloudflare.com/mcp/<ephemeral-secret>` into ChatGPT Web -> **Add custom MCP server** (Streamable HTTP, No Auth — secured by unguessable session path token + strict workspace path jail + safety filters!).
- **Auth nuance**: ChatGPT Web custom MCP UI supports **No Auth** or **OAuth 2.1 (PKCE + DCR/CIMD)**, NOT arbitrary static `Authorization: Bearer` headers. Thus, for Path B without setting up a full OAuth IdP, an ephemeral high-entropy URL prefix (`/mcp/<token>`) OR a built-in minimal localhost OAuth 2.1 consent screen (user clicks "Approve ChatGPT" once on localhost!) protects the local machine from unauthorized callers.

### Path C (Optional Upgrade): OpenAI Apps SDK Inline 3D & Telemetry Widgets (`ui://`)
- Because ChatGPT Web supports **OpenAI Apps SDK** over Streamable HTTP MCP, Elodin Foundry can register `ui://widget/trajectory.html` (`mimeType: "text/html+skybridge"`) using `window.openai.toolOutput`.
- Result: Whenever ChatGPT calls `sim_run` or `verify_contract` over the user's tunnel, **ChatGPT renders an interactive 3D trajectory viewer, verification badge, and telemetry chart inline inside the ChatGPT chat thread**, while Elodin computes everything locally on the user's CPU/Metal GPU!

## 3. Security Guardrails Required Before Exposing Any Local Tunnel
1. Bind local server strictly to `127.0.0.1` (never `0.0.0.0` by default).
2. Require explicit opt-in flag (`--enable-mcp-http` or `ELODIN_WORKBENCH_ENABLE_MCP_HTTP=1`) + generate a cryptographically random per-session path token (or OAuth 2.1 consent) so nobody scanning tunnel domains can call local tools.
3. Preserve all existing Elodin Foundry security invariants: non-weaponized safety filter, workspace path jail, DuckDB `enable_external_access=false`, AST sandbox, zero `.env` exposure, and `checkpoint_manage` overwrite approval gate.
4. Keep `sandbox_python` optional/disabled-by-default over remote HTTP MCP unless explicitly enabled.

## 4. Comparison vs. Native Desktop MCP Clients
- **Claude Desktop / Cursor / Antigravity / Codex**: Already work TODAY over local `stdio` (`elodin-workbench mcp`) with zero tunnels.
- **ChatGPT Web (`chatgpt.com`)**: Requires Streamable HTTP `/mcp` + local tunnel (`openai/tunnel-client` or `cloudflared`/`ngrok`), enabling **bring-your-own ChatGPT subscription** in browser chat mode with zero author hosting!
