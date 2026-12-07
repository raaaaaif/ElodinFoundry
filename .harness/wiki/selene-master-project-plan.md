# Project SELENE-6DoF — Frontier ChatGPT Web Chat Mode Master Project Plan

**Purpose:** Demonstrate a genuine frontier-level aerospace engineering campaign driven via **ChatGPT Web Chat Mode (`chatgpt.com`, GPT-6.2, `$0.00` API spend)** connected through Elodin Foundry's one-command MCP-only bridge (`./launch_chatgpt_bridge.sh`), illustrating unambiguously why Elodin Foundry beats raw Elodin for both master aerospace engineers and teams.

**Target Workspace:** `docs/showcase/chatgpt_web_master_project/selene_6dof_gnc`

## Why Elodin Foundry Beats Raw Elodin Here
Raw Elodin v0.21.1 gives a blazing-fast JAX + Cranelift + Bevy ECS engine, but leaves an engineer to manually:
- Guard against silent Elodin v0.21.1 footguns (`el.six_dof` `clear_forces` wiping forces written outside `six_dof(sys=...)`; RK4 evaluating effectors 4×/tick and corrupting discrete KF/fuel state).
- Audit ECS causal graphs for subtle GNC truth leaks (controller accidentally reading `el.WorldPos` instead of `EstAlt`).
- Orchestrate port-isolated (`P..P+3`) parallel runs for evolutionary constrained optimization and seeded Monte Carlo qualification.
- Post-process binary `elodin-db` Parquet telemetry into powered-descent metrics, Kalman RMSE ratios, Spearman sensitivities, comparison plots, `elodin.ui` schematics, Metal 3D renders, and tamper-evident SHA-256 verification reports.

Elodin Foundry compiles every one of those capabilities into 15 typed MCP tools over Streamable HTTP so GPT-6.2 collaborates iteratively with real local Elodin execution.

## 6-Turn Iterative Engineering Protocol (Human Master-User Prompting)
1. **Turn 1 — Combined Variable-Mass + Strictly Isolated Kalman 3D Lunar Descent Authoring:**
   - Retrieve v0.21.1 GNC/variable-mass KB & ACE Playbook, author `main.py` combining dynamic `el.SpatialInertia(mass=...)` depletion + onboard Joseph-form discrete Kalman filter + horizontal & vertical terminal flare (`z0=500 m, vx0=18 m/s, vz0=-30 m/s, dry=400 kg, fuel=600 kg, Isp=300 s, sigma_z=0.5 m`), run `sim_validate` + `workspace_inspect`, and verify Auto-Ontology proves `strict_estimate_only=True`, `dynamic_inertia_writer=True`, and zero `force_written_outside_six_dof` hazards.
2. **Turn 2 — Baseline Flight Telemetry, Estimation Audit & Verification:**
   - Execute nominal flight (`sim_run`), compute `powered_descent` & `estimation_error` metrics, render baseline trajectory & timeseries plots, and run baseline `verify_contract`.
3. **Turn 3 — Autonomous Closed-Loop Fuel-Optimal Design Optimization:**
   - Run `sim_sweep(sampling_mode="optimize")` over braking/flare/PID gains to maximize remaining propellant subject to `touchdown_speed_m_s <= 1.2` and `max_decel_g <= 0.8`; checkpoint `main.py` and apply the optimal design parameters.
4. **Turn 4 — 16-Trial Seeded 3-Sigma Monte Carlo Qualification:**
   - Run `sim_sweep(sampling_mode="monte_carlo")` dispersing `V0_Z`, `Z0`, `THRUST_SCALE`, and `SIGMA_Z`; inspect P05/P50/P95/3-sigma touchdown speeds, pass rate, and Spearman sensitivity drivers.
5. **Turn 5 — Off-Nominal Fault Injection (`-20%` Thrust + `2×` Radar Noise) & Redesign Iteration:**
   - Run fault case (`THRUST_SCALE=0.80, SIGMA_Z=1.0`), diagnose degradation, checkpoint and tune guidance/KF robustness until BOTH nominal AND fault cases land safely (`< 1.8 m/s`) while preserving `strict_estimate_only=True`.
6. **Turn 6 — Executive Flight-Readiness Package:**
   - Compare nominal vs. fault runs (`physics_analyze(compare_runs)` + `render_visual(kind="comparison")`), generate `elodin.ui` schematic (`schematic_generate`), capture native Metal 3D render (`render_visual(kind="native_editor")`), and seal final SHA-256 `verify_contract` reports.
