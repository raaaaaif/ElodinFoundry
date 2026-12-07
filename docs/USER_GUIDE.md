# Elodin Foundry (Elodin Workbench) — Daily User Guide

Elodin Foundry lets you describe physics, aerospace, robotics, structural, or scientific simulation objectives in plain English and get back independently verified **Elodin v0.21.1** simulations, telemetry, closed-loop design optimizations, Monte Carlo campaigns, plots, and native Metal 3D views without memorizing Elodin's SDK or KDL syntax.

---

## 1. Launching the Workbench

From the repository root:

```bash
./launch_workbench.sh
```

Then open **http://127.0.0.1:8420**. Confirm the top-right status indicator reads **Elodin Ready** with your live API ledger total.

### Configuring Credentials & Models
- **OpenAI (`gpt-6-luna`, `gpt-5.4-nano`, `gpt-4.1-mini`, `gpt-6-sol`)**: Set `OPENAI_API_KEY` in your shell or place it in `.env.elodin-eval` in the repo root (excluded from Git and agent context).
- **Multi-Provider & Local Models**: Click the compact model chip in the composer (`gpt-6-luna · $0.25 ▾`) to switch between `openai`, `gemini`, `grok`, `ollama`, `local`, or `vllm` (with `$0.00` inference cost on local Ollama/vLLM).
- **Per-Task Spending Cap**: Adjust the per-task USD cap in the composer popover or via `--budget` on CLI. Ordinary tasks on `gpt-6-luna` typically cost **$0.001–$0.005**.

### Zero-API-Spend ChatGPT Web Chat Mode (`./launch_chatgpt_bridge.sh`)
If you have a ChatGPT Plus/Pro/Business subscription, you can drive all 15 local Elodin Foundry tools directly from `chatgpt.com` at **$0.00 API cost** using the MCP-only bridge:

```bash
./launch_chatgpt_bridge.sh --workspace my_mission
```

See [docs/CHATGPT_WEB_MCP.md](CHATGPT_WEB_MCP.md) for the 3-step connector setup.

---

## 2. First-Use Workflow (Zero Prior Elodin Experience)

1. **Create or Select a Workspace**: Click the workspace selector in the top bar (or open the left slide-out drawer) and click **+ New** to create a clean workspace.
2. **Describe Your Objective**: Type what you want in ordinary language on the welcome screen, or pick a starter card. Examples:
   - *Novice*: `"Simulate a 500 km circular Earth orbit for 5700 s, check Kepler period and energy conservation, render a 3D plot, and verify eccentricity < 0.01."`
   - *Power User (V5 Closed-Loop Optimizer)*: `"Optimize a quadcopter PID hover controller (KP, KD, KI) to hit 10 m with < 5% overshoot and minimal settling time using closed-loop optimization, then verify."`
   - *Power User (V5 Monte Carlo & GNC)*: `"Build a noisy-radar Kalman filter hover vehicle with strict estimate-only guidance (zero ground-truth leak), verify Auto-Ontology sensor isolation, and run a 16-trial 3-sigma Monte Carlo."`
3. **Inspect Real Results in the Right Engineering Workbench**:
   - **Viewport**: Orbit, zoom, toggle entities/grid, and scrub synchronized multi-body 3D trajectories + SVG telemetry signals.
   - **Split 3D + Code**: Edit `main.py` directly beneath a live 3D trajectory preview.
   - **Code**: Multi-file folder tree (`artifacts/`, `runs/`, `.kdl` schematics), open tabs, dual side-by-side split editor, `⌘S` save, reversible checkpoints, and **Metal 3D** preview.
   - **Verify**: Tamper-evident `PASS/FAIL` checks, Auto-Ontology causal ECS DAG & sensor-isolation audit, and SHA-256 `evidence_hash`.
   - **Compare**: Multi-run L2 RMSE, Linf max deviation, and per-axis final deltas.
   - **Artifacts**: High-resolution Palantir-dark plots, optimization convergence curves, Monte Carlo dispersion charts, and native Metal GPU 3D renders from `elodin editor`.
   - **Open in Elodin ↗**: Launches Elodin's native Bevy 3D Metal Editor directly against the recorded `elodin-db` with an auto-generated `elodin.ui` schematic.

---

## 3. Clarification, Cancellation, Checkpoints & Recovery

- **Clarification**: If an objective is underspecified or physically contradictory, the agent pauses cleanly (`needs_clarification`) without wasting tokens guessing or fabricating numbers.
- **Cancellation & Resume**: Cancel any running task and resume later from its exact SQLite WAL checkpoint (`elodin-workbench resume <task_id>`).
- **Reversible Checkpoints**: Every file edit creates an automatic snapshot under **Code**, enabling 1-click rollback (destructive overwrites require explicit approval).

---

## 4. Safety Boundaries & Engineering Validity

- Elodin Foundry is strictly scoped to isolated, non-weaponized simulation and scientific analysis and does not connect to live hardware or physical actuation.
- **Engineering Caveat**: Passing `verify_contract` confirms numerical finiteness, conservation invariants, Auto-Ontology structural proofs, and agreement with specified mathematical/ODE models within Elodin—it does **not** constitute real-world flight certification or hardware qualification. Always review the explicit **Assumptions** recorded in every verification report.
