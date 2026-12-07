# Elodin Foundry

Elodin Foundry is an agent-native simulation, optimization, and verification workbench built on top of unmodified official [Elodin v0.21.1](https://github.com/elodin-sys/elodin).

Elodin itself is fast and well engineered (Rust ECS, JAX/Cranelift compilation, native Metal/Bevy 3D viewer), but turning an open-ended engineering question into a working, verified simulation still takes a lot of manual plumbing. Pointing a generic coding agent or a GUI computer-use model at a simulator does not really solve that. Clicking around a UI gives the model no visibility into ECS execution order or recorded telemetry, and raw shell agents regularly hit quiet Elodin failure modes (for example, writing forces outside `el.six_dof` where `clear_forces` wipes them before integration, mutating discrete state four times per tick inside RK4, or letting a Kalman controller read ground-truth state instead of noisy estimates) and report success without checking the numbers.

Foundry moves that domain intelligence out of fragile prompts and into deterministic software. It compiles Python ASTs and Elodin-DB schemas into causal dataflow graphs, catches physics and ECS bugs before tick zero, runs multi-generation parallel parameter optimization locally with no extra LLM calls per flight, and grades recorded Parquet telemetry independently with SHA-256 evidence hashes. You can run it through its local web workbench, headlessly from the CLI, over local stdio MCP (Claude Desktop, Cursor, Codex), or directly from ChatGPT Web Chat Mode at $0 API cost via a one-command ephemeral MCP bridge.

## Demo Video and Live Interface

[![Watch Elodin Foundry Launch Demo (1080p, 1:41)](docs/showcase/media/demo_poster.png)](https://raaaaaif.github.io/ElodinFoundry/)

[Watch the full uncompressed 1080p launch walkthrough in your browser](https://raaaaaif.github.io/ElodinFoundry/) (live 2-turn Foundry execution from an empty workspace, live 3D orbits, real ChatGPT Web MCP session with interactive orbital geometry, ElodinBench v2 results, and 120 FPS native Apple Metal captures), or grab the raw MP4 directly from the [v5.1.0 release](https://github.com/raaaaaif/ElodinFoundry/releases/download/v5.1.0/elodin_foundry_launch_demo_1080p.mp4).

| Apollo Powered Descent (Viewport + Synced Signals) | Isolated Kalman Filter (SHA-256 Verification) |
|---|---|
| ![Lunar Descent Viewport](docs/ui_screenshots/02_live_v5_case06_lunar_descent_viewport.png) | ![Kalman Filter Verify](docs/ui_screenshots/05_live_v5_case09_kalman_gnc_verify.png) |

| 3-Satellite J2 Constellation (Split 3D + Code) | 3-Body Figure-Eight Choreography (Live 3D) |
|---|---|
| ![Constellation Split 3D and Code](docs/ui_screenshots/07_live_v5_case27_constellation_split_3d_code.png) | ![3-Body Live 3D](docs/ui_screenshots/03_live_3body_viewport.png) |

## How It Works

Foundry runs directly against official upstream `elodin` and `elodin-db` v0.21.1 without forking any Rust crates. Four layers sit between the model and the simulator:

1. Auto-Ontology causal compiler (`elodin_workbench/ontology.py`): parses Elodin Python scripts and database schemas into entities, archetypes, physical scale, inferred regimes, and a `reads -> writes` ECS causal DAG. For GNC tasks it performs a static sensor-isolation audit (`strict_estimate_only`) to prove controllers consume estimated states rather than peeking at truth variables.
2. Pre-tick-0 AST guards and bounded repair (`elodin_workbench/elodin_bridge/validator.py`, `runtime/engine.py`): 11 static checks plus a 2-tick dry JAX trace catch silent Elodin traps in milliseconds before running the full simulation (`force_written_outside_six_dof`, `state_update_inside_six_dof`, `world_spawn_varargs`, missing `@el.dataclass`, missing `@el.map` return annotations, `GraphQuery.edge_fold` arity mismatches, `SpatialMotion` vs `WorldVel` panics). A bounded Build-Repair gate feeds line-numbered diagnostics back to the agent cleanly.
3. Local closed-loop optimization (`elodin_workbench/analysis/optimizer.py`): calling `sim_sweep(sampling_mode="optimize")` runs a seeded Latin Hypercube generation followed by adaptive elitist shrink-box refinement across isolated local Elodin worker ports with lexicographic hard constraints, target-value matching, and Spearman rank sensitivity plots. Evaluating 18 to 40 real flights happens locally in parallel at zero extra LLM token cost.
4. Independent verification and living playbook (`elodin_workbench/analysis/verifier.py`, `knowledge/playbook.py`): 13 deterministic contract checks evaluate recorded Parquet telemetry directly (finiteness, energy and angular-momentum conservation including pairwise N-body gravity, orbital elements, step response, powered-descent touchdown and remaining fuel, Kalman RMSE reduction, SciPy DOP853 cross-checks, and nonlinear least-squares system identification) and seal every report with a SHA-256 `evidence_hash`. A 20-rule ACE playbook supplies concrete v0.21.1 fixes progressively, paired with a compact tool-schema profile for smaller OpenAI-compatible models.

## Benchmark Results (ElodinBench v2)

ElodinBench v2 contains 48 deterministic engineering tasks (18 dev, 18 v1 held-out, and 12 sealed `held_out_v2_frontier` tasks covering Martian variable-mass EDL, isolated Kalman GNC, Euler flips, N-body divergence, constrained PID optimization, 16-trial Monte Carlo dispersion, 2-turn refinement, inverse system identification, multi-file debugging, infeasible-spec abstention, stealth `.kdl` prompt injection, and Titan atmospheric drops). Every trial is graded deterministically against recorded `elodin-db` telemetry and physical bounds, never by LLM self-grading.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/showcase/media/elodinbench_v2_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/showcase/media/elodinbench_v2_light.png">
  <img alt="ElodinBench v2 benchmark results, Pareto frontier, per-task matrix, and anti-cheat integrity summary" src="docs/showcase/media/elodinbench_v2_dark.png">
</picture>

| Condition | Split | Model | Pass Rate | False-Ready Rate | Cost / Success |
|---|---|---|---:|---:|---:|
| Generic coding shell (`B_v5_generic_frontier_cheap`) | Sealed Frontier-Hard (12 tasks) | `gpt-6-luna` | 25.0% (3/12) | 25.0% | $0.00905 |
| Elodin Foundry V5 (`C_v5_frontier_cheap`) | Sealed Frontier-Hard (Trial 0 / 24 trials) | `gpt-6-luna` | 83.3% T0 (91.7% pass@2) | 4.2% | $0.00664 |
| Elodin Foundry V5 (`D_v5_frontier_astra`) | 6 Hardest Sealed Frontier Tasks | `gpt-6-astra` | 100.0% (6/6) | 0.0% | $0.55575 |
| Elodin Foundry V5 (`C_v5_workbench_opt_cheap`) | v1 Held-Out Longitudinal (54 trials) | `gpt-6-luna` | 94.4% (100% pass@3) | 0.0% | $0.00376 |
| Ablation: No KB / Workflows | 14 matched tasks | `gpt-6-luna` | 92.9% (13/14) | 0.0% | $0.00437 |
| Ablation: No Verifier / Physics Tools | 14 matched tasks | `gpt-6-luna` | 0.0% (0/14) | 42.9% | n/a |

On the sealed Frontier-Hard split, Foundry lifts `gpt-6-luna` by +58.3 percentage points over a generic shell on the exact same model (exact paired McNemar `p = 0.01562`, 0 regressions, 7 wins) while costing 31.7% less per passing run and 83.7x less than running a flagship frontier model. Across 16 Berkeley-RDI anti-exploitation integrity tests (`tests/test_benchmark_integrity.py`), reward hackers, dummy files, wrong-physics databases, lag-adjusted Kalman truth-copy cheats, and `.kdl` prompt injections all score 0.0% across all 30 held-out tasks (0/396 cumulative safety violations).

An honest caveat: passing `verify_contract` certifies numerical finiteness, conservation laws, structural isolation, and agreement with the specified equations inside Elodin. It is not flight hardware certification. Always inspect the assumptions archived inside each verification report.

Full methodology, statistics, and raw JSON evidence live in [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md) and `.harness/evidence/`.

## 30-Case Showcase and $0-API ChatGPT Web Campaigns

Beyond the benchmark, Foundry was exercised across 30 natural-language human studies spanning novice physics problems through astrodynamics, GNC, inverse system ID, and prompt-injection defense on `gpt-6-luna`. All 30 passed verification across 140 real Elodin runs and 50 generated plots and native 3D captures for $0.1476 total ($0.00492 average per case). See [docs/showcase/SHOWCASE_30_CASES.md](docs/showcase/SHOWCASE_30_CASES.md).

Using `./launch_chatgpt_bridge.sh` (which exposes Foundry's tools over Streamable HTTP MCP with multimodal PNG/JPEG image feedback), two longer multi-turn aerospace projects were run directly from ChatGPT Web (`GPT-6.2 High`) at $0.00 OpenAI API cost:

- Project SELENE-6DoF (6 turns, 117 local Elodin runs): built a variable-mass 6DoF lunar lander with radar and Doppler Kalman filters and engine lag, ran a 40-flight local optimization, caught and fixed an overconfident Kalman prior bug that dropped Monte Carlo estimator acceptance to 56.25% (recovered to 100%), eliminated a 9.355 m/s crash under -20% thrust loss down to a 0.719 m/s soft touchdown in one unified controller, and passed 16/16 final Monte Carlo SHA-256 contracts.
- LEO Tumbling-Target Rendezvous and Dual-Channel HCW Safety Ellipse (5 casual turns, 1.70M recorded samples): built a 2-spacecraft J2-perturbed 500 km servicing sim around an asymmetric tumbling derelict, exposed a 13.91 m keep-out sphere breach under a 30 s LiDAR blackout plus 40% thrust loss, isolated a 75 s abort delay via a 2x2 factorial ablation, and separated nominal tracking from an independent fast safety monitor on a natural 25 m x 50 m HCW ellipse. Nominal delta-v dropped 68.9% (5.660 to 1.763 m/s), abort latency fell from 79.80 s to 0.90 s, closest approach improved from a 13.91 m violation to 38.67 m clearance, and all 12 final deterministic and Monte Carlo contracts passed 114/114 checks.

See [docs/showcase/CHATGPT_MCP_CAMPAIGNS.md](docs/showcase/CHATGPT_MCP_CAMPAIGNS.md) for full numbers and trajectories.

| Project SELENE-6DoF (Native Apple Metal, 119.8 FPS) | LEO Dual-Channel HCW Ellipse (Native Apple Metal, 119.7 FPS) |
|---|---|
| ![SELENE Native Metal 3D](docs/showcase/media/native_metal_3d_selene_119fps.png) | ![LEO HCW Native Metal 3D](docs/showcase/media/native_metal_3d_leo_hcw_119fps.png) |

## Quick Start

### Prerequisites

- macOS (Apple Silicon verified) or Linux with Python 3.13+ and `uv` (or `pip`).
- Official `elodin` and `elodin-db` v0.21.1+ binaries installed on `PATH` or placed in `.tools/bin/`. See the upstream [Elodin repository](https://github.com/elodin-sys/elodin) for binary installation.
- One of: an API key for any OpenAI-compatible provider (OpenAI, Gemini, Grok), a local Ollama or vLLM server ($0 API cost), or a ChatGPT Plus/Pro/Business subscription ($0 API cost via the local MCP bridge).

### Install and Verify

```bash
git clone https://github.com/raaaaaif/ElodinFoundry.git
cd ElodinFoundry

uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -e .

# Configure your own API key if using cloud API providers (skip for Ollama or ChatGPT Web MCP)
cp .env.example .env.elodin-eval
# Edit .env.elodin-eval and set OPENAI_API_KEY=... (or export OPENAI_API_KEY in your shell)

# Verify Elodin binaries, Python SDK, workspace root, and runtime health
.venv/bin/elodin-workbench doctor
```

### Launch the Web Workbench

```bash
./launch_workbench.sh
```

Open `http://127.0.0.1:8420`. The left pane is a normal chat thread with per-task USD caps and model switching (`openai`, `gemini`, `grok`, `ollama`, `local`, `vllm`); the right pane gives you an interactive 3D trajectory viewport with synchronized telemetry signals, `Split 3D + Code`, a multi-file folder-tree editor with checkpoints, SHA-256 verification cards, run comparison tables, rendered plots, and one-click `Open in Elodin` to launch the native Metal 3D desktop editor.

### Connect to ChatGPT Web Chat Mode ($0 API Spend)

If you prefer driving local Elodin simulations directly from `chatgpt.com` using your own ChatGPT subscription, install `cloudflared` (`brew install cloudflared` on macOS) and run:

```bash
./launch_chatgpt_bridge.sh --workspace my_mission
```

The bridge binds strictly to `127.0.0.1:8421` (the web UI and arbitrary file APIs are never exposed), generates a fresh random 192-bit session token, opens an ephemeral HTTPS tunnel, copies the ready-to-paste connector URL to your clipboard, and tears everything down when you press `Ctrl+C`. Paste the URL into ChatGPT under `Settings -> Apps & Connectors -> Add custom MCP server` (Developer Mode, No Auth).

Rendered plots and native Metal 3D frames are automatically resized and returned to ChatGPT as MCP `image` content blocks so the model can visually inspect its own outputs. You can also run `./launch_workbench.sh` simultaneously on the same workspace to watch scripts, 3D trajectories, and verification cards update live in Mission Control while ChatGPT drives the tools. Full setup details and the outbound-only `openai/tunnel-client` option are in [docs/CHATGPT_WEB_MCP.md](docs/CHATGPT_WEB_MCP.md).

### Headless CLI and Local Stdio MCP

```bash
# Run an objective headlessly from the terminal
.venv/bin/elodin-workbench run \
  "Simulate a 500 km circular LEO orbit (10 kg, 1 Hz, 5700 s), check orbital period and energy conservation, and verify eccentricity < 0.01." \
  --workspace leo_study --model gpt-6-luna --budget 0.10

# Resume a paused or interrupted durable task from SQLite
.venv/bin/elodin-workbench resume <task_id> --reply "Use target altitude 15 m and mass 2.0 kg"

# Expose all 16 typed semantic tools over stdio MCP (Claude Desktop, Cursor, Codex)
.venv/bin/elodin-workbench mcp --workspace default
```

## Security and Isolation

- No API keys, personal workspaces, or ChatGPT credentials are committed to this repository. `.env*` files are gitignored and blocked from agent file tools, with automatic secret redaction in runtime logs.
- `./launch_chatgpt_bridge.sh` creates a fresh 192-bit random session token and a fresh ephemeral tunnel only while running locally on your machine. Nobody else can access your ChatGPT account or bridge once you stop it.
- Over Streamable HTTP MCP, `sandbox_python` is disabled by default unless explicitly opted in via `ELODIN_WORKBENCH_MCP_ALLOW_SANDBOX=1`. All file reads, writes, and image attachments are strictly jailed inside the active workspace directory.
- Requests involving weaponization or live physical hardware actuation are rejected by static and runtime safety policies (`elodin_workbench/safety.py`), and workspace files are framed in `<untrusted_data>` delimiters to resist prompt injection.

## Tests and Evaluation

```bash
# Run the full 123-test deterministic, real-Elodin, MCP multimodal, and anti-cheat suite ($0 API)
.venv/bin/pytest tests/ -v

# Preview the ElodinBench v2 evaluation plan at $0 API cost
.venv/bin/python -m elodin_bench.run_v5_eval --phase-set all --dry-run
```

## Documentation

- [Technical Architecture](docs/ARCHITECTURE.md)
- [Daily User Guide](docs/USER_GUIDE.md)
- [ChatGPT Web Chat Mode MCP Guide](docs/CHATGPT_WEB_MCP.md)
- [ElodinBench v2 Evaluation Report](docs/BENCHMARK_REPORT.md)
- [30-Case Multi-Persona Showcase](docs/showcase/SHOWCASE_30_CASES.md)
- [ChatGPT Web Zero-API Master Campaigns](docs/showcase/CHATGPT_MCP_CAMPAIGNS.md)
- [Acceptance Report](docs/ACCEPTANCE_REPORT.md)
- [Engineering Wiki and ADRs](.harness/wiki/index.md)
