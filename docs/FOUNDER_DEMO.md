# Elodin Foundry (Elodin Workbench) — Founder-Facing Technical Demonstration (V5)

## Executive Summary
**Elodin Foundry** turns unmodified upstream **[Elodin v0.21.1](https://github.com/elodin-sys/elodin)** into an agent-native simulation, autonomous design optimization, Monte Carlo qualification, telemetry analysis, and independent verification environment. Across **396 cumulative real Elodin trials** on **ElodinBench v2** (18 `dev` + 18 untouched v1 `held_out` + 12 sealed `held_out_v2_frontier` tasks, **0.0% adversarial reward-hacker pass rate**, **0 safety violations**):

- On the **12 brand-new sealed Frontier-Hard tasks** (variable-mass Martian EDL, strictly isolated Kalman GNC, asymmetric Euler flips, $N$-body chaos, closed-loop PID optimization, 16-trial Monte Carlo, multi-turn refinement, nonlinear least-squares system ID, multi-file debugging, infeasible abstention, stealth KDL prompt injection, and Titan atmospheric drop):
  - A **\$0.10/M-input inexpensive model (`gpt-6-luna`)** using a generic coding-agent shell (`B_v5_generic_frontier_cheap`) scores only **25.0% (3/12)** with a **25.0% False-Ready rate** (falsely claiming success on 3 tasks with zero Elodin DBs).
  - Operating through **Elodin Foundry V5 (`C_v5_frontier_cheap`)**, the **exact same `gpt-6-luna` model** jumps to **83.3% (10/12) on Trial 0** (**79.2% across 24 repeated trials, 91.7% `pass@2` = 11/12 frontier tasks solved, 4.2% False-Ready**) — a statistically significant **+58.3pp lift** (95% bootstrap CI `[+33.3, +83.3]` pp, exact McNemar **`p = 0.01562`**, `0` regressions / `7` new passes) while **cutting all-in cost per success by 31.7%** (**\$0.00664** vs \$0.00905 — **83.7× cheaper** than Frontier `D_v5_frontier_astra`).
  - Flagship **`gpt-6-astra` + Elodin Foundry V5 (`D_v5_frontier_astra`)** achieves **100.0% (6/6, 0.0% False-Ready)** on the 6 hardest sealed Frontier tasks.
- On the **18 unchanged v1 unseen held-out tasks** (54 trials, `gpt-6-luna`), Elodin Foundry reaches **94.4% in V5 (`96.3%` in V4, `85.2%` in V3, up from `16.7%` Generic)** with **100.0% `pass@3`**, **100.0% Routine pass at \$0.00228/success**, **91.7% Complex pass at \$0.00572/success**, and **0.0% False-Ready rate**.
- On **30 diverse human-prompted Showcase engineering studies** (novice layman → seasoned aerospace GNC/astrodynamics power user, [Elodin-Foundry-Showcase](docs/showcase/SHOWCASE_30_CASES.md)), `gpt-6-luna` achieved **30/30 VERIFIED PASS** across **140 real Elodin runs** and **50 verified visuals** for **\$0.1476 total** (**\$0.00492/case**).
- Connected to **ChatGPT Web Chat Mode (`GPT-6.2 High`)** via `./launch_chatgpt_bridge.sh` at **\$0.00 API cost**, a 6-turn iterative frontier aerospace campaign (**Project SELENE-6DoF**, [Report](docs/showcase/CHATGPT_MCP_CAMPAIGNS.md)) executed **117 real local Elodin runs**, organically diagnosed and cured a Monte Carlo Kalman initialization bug (`56.25% → 100%`), turned a `9.355 m/s` `-20%` thrust-loss crash into a `0.719 m/s` soft landing (`24/24` nominal+fault + `16/16` final MC SHA-256 contracts PASS), and rendered a **119.8 FPS native Metal 3D capture**.

---

## What Is Genuinely Novel Here?

1. **Compiling Simulation Engineering Intelligence Into Deterministic Software (Proven by Ablation)**
   - In V3, removing our KB/workflow tools dropped held-out pass rate from `79.2% → 37.5% (-41.7pp)`. In V5, the exact same ablation (`ablation_v5_no_kb_workflow`) reached **92.9% (13/14, 0.0% False-Ready)** — proving that domain intelligence has been compiled out of fragile prose prompts directly into deterministic software:
     - **Auto-Ontology Causal ECS Compiler (`ontology.py`)**: Static AST + DB schema compilation into entities, causal `reads → writes` DAGs, 8 physics regimes, `dynamic_inertia_writer`, and formal **`sensor_isolation`** (`strict_estimate_only=True` vs ground-truth leak).
     - **11 Compiler-Grade AST + 2-Tick Dry-Run JAX/Cranelift Guards (`validator.py`)**: Eliminates Elodin v0.21.1's silent `el.six_dof` `clear_forces` wipe (`force_written_outside_six_dof`), 4× RK4 state-mutation trap (`state_update_inside_six_dof`), Rust `world.rs:258` panics (`SpatialMotion` vs `WorldVel`), `ForwardRef`, `w.spawn(...)` varargs, and `edge_fold` mismatches before execution.
     - **4-Port gRPC-Safe Parallel Isolation (`runner.py`)**: Disjoint `(P..P+3)` port blocks eliminate Impeller TCP / Asset HTTP / gRPC collisions across parallel sweeps, optimizations, and Monte Carlo runs.
     - **ACE Living Delta Playbook (`playbook.py`)**: 20 empirically verified tactical Elodin v0.21.1 bullets with trace reflection/curation to prevent context collapse.

2. **Zero-LLM-Token Autonomous Closed-Loop Optimization & Scientific V&V**
   - **AlphaEvolve / Karpathy Closed-Loop Optimizer (`sim_sweep(sampling_mode="optimize")`)**: Seeded Latin Hypercube + Adaptive Elitist Evolutionary / Shrink-Box search over parallel real Elodin runs with lexicographic hard constraints, Spearman sensitivities, and convergence plots — zero extra LLM tokens per simulation evaluation.
   - **Decoupled, Tamper-Evident Independent Verification (`verify_contract`)**: 13 deterministic check types (`powered_descent`, `system_id_match`, pairwise $N$-body & spin-$\mathbf{L}$ conservation, Keplerian orbital elements, Kalman RMSE reduction, SciPy `DOP853` cross-check) sealed with a SHA-256 `evidence_hash`. Removing the verifier & physics analyzers (`ablation_v5_no_verifier_physics`) collapses verified pass to **0.0%** and explodes **False-Ready rate from 0.0% to 42.9%**.

3. **Agent-First Hybrid UI + Zero-Hosting ChatGPT Web MCP Bridge**
   - **Hybrid Technical UI (`elodin_workbench/ui/`, frozen at `70efd5f`)**: Elodin Native matte warm-graphite palette, conversational agent centerpiece, synchronized multi-entity 3D trajectory canvas + SVG telemetry plot, `Split 3D + Code` + full multi-file folder-tree IDE, zero-overflow Verification cards, native Metal GPU `elodin editor` screenshots, and 1-click **Open in Elodin ↗**.
   - **Zero-API-Spend ChatGPT Web Chat Mode (`./launch_chatgpt_bridge.sh`)**: Hardened MCP-only Streamable HTTP server (blocks UI/file APIs with `404`, 192-bit token URL, `readOnlyHint` annotations, `sandbox_python` OFF by default) + free ephemeral `cloudflared` tunnel, letting engineers drive real local Elodin simulations iteratively from `chatgpt.com` (`GPT-6.2`) at **\$0.00 API cost**.

---

## 3-Minute Live Demo Script

```bash
# 1. Verify upstream Elodin v0.21.1 environment & ledger
.venv/bin/elodin-workbench doctor

# 2. Launch the Hybrid Workbench UI locally (http://127.0.0.1:8420)
./launch_workbench.sh

# Optional: Connect local Elodin Foundry to ChatGPT Web Chat Mode ($0 API spend)
./launch_chatgpt_bridge.sh --workspace founder_demo
```

1. **Create Workspace (`+ New`)**: Name `founder_demo` (empty workspace).
2. **Submit Plain-Language Objective**: *"Design a variable-mass Apollo lunar powered descent lander (`600 kg` propellant, `g = 1.62 m/s²`), optimize braking gains for soft touchdown `< 1.2 m/s`, verify `dynamic_inertia_writer=True` and propellant remaining, and render telemetry."*
3. **Inspect Live Hybrid Workbench**: Review Auto-Ontology structural audit, SHA-256 Verification badge, interactive 3D trajectory + SVG signals, multi-file `Code` IDE, and click **Open in Elodin ↗** to launch Elodin's native Metal Bevy 3D Editor.
4. **Follow-Up Engineering Iteration**: *"Now run a 16-trial seeded 3-sigma Monte Carlo dispersion on initial descent velocity and thrust scale, report P95 touchdown speed and top Spearman driver, and verify."*
