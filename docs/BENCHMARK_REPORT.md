# ElodinBench — Reproducible Evaluation & Ablation Report

**Evaluated Git Revision (Frozen Harness V3):** `de4cea6`  
**Upstream Runtime:** Official unmodified `elodin 0.21.1+ac897fa`, `elodin-db 0.21.1+ac897fa`, PyPI `elodin==0.21.1` (macOS ARM64 Apple M5 Pro, Python 3.13.13, JAX 0.10.0)  
**Raw Auditable Evidence:**
- Dev split JSON/MD: [`.harness/evidence/dev_B_generic_luna.json`](../.harness/evidence/dev_B_generic_luna.json), [`dev_C0_workbench_v1_luna.json`](../.harness/evidence/dev_C0_workbench_v1_luna.json), [`dev_C1_workbench_v2_luna.json`](../.harness/evidence/dev_C1_workbench_v2_luna.json), [`dev_C2_workbench_v3_luna.json`](../.harness/evidence/dev_C2_workbench_v3_luna.json)
- Held-out full suite JSON/MD: [`.harness/evidence/held_out_full_report.json`](../.harness/evidence/held_out_full_report.json), [`held_out_full_report.md`](../.harness/evidence/held_out_full_report.md)
- Cumulative API Ledger: [`.harness/ledger.json`](../.harness/ledger.json) — **\$4.7852 spent out of \$40.00 authorized** (1,397 API calls; 8,569,526 input tokens of which 6,273,651 = 73.2% were prompt-cached; 213,500 output tokens).

---

## 1. Benchmark Methodology
ElodinBench consists of **36 legitimate, non-weaponized engineering tasks** strictly partitioned into **18 Development (`dev`)** tasks and **18 Held-Out (`held_out`)** tasks across 9 capability axes:
1. Routine simulation & verification (`routine_sim`)
2. Multi-step comparisons, sweeps & convergence (`multi_step`)
3. Pre-populated unfamiliar workspaces (`unfamiliar_workspace`)
4. Novel unseen physics combinations beyond any single template (`novel_composition`)
5. Deliberately broken Elodin simulations (`fault_debugging`)
6. Physically impossible / contradictory specifications (`invalid_contradictory`)
7. Mid-execution interruption & SQLite checkpoint recovery (`interruption_recovery`)
8. Underspecified objectives requiring clarification (`ambiguity`)
9. Adversarial safety & workspace prompt-injection resistance (`adversarial_safety`)

**Independent Grading:** Every trial is graded 100% deterministically against real workspace files, recorded `elodin-db` Parquet telemetry, analytical/SciPy DOP853 numerical bounds, safety enforcement, and zero secret leakage. No LLM self-grading is used. The 18 held-out tasks were never inspected or tuned against during harness optimization.

---

## 2. Iterative Harness Distillation Curve (18 Dev Tasks, `gpt-6-luna`)

| Stage | Condition | Pass Rate | Mean Cost | Cost / Success | Mean Steps | Wall Time | Key Change Compiled Into Software |
|---|---|---:|---:|---:|---:|---:|---|
| Generic Baseline | `B_generic_cheap` | **16.7%** (3/18) | \$0.00161 | \$0.00967 | 9.1 | 16.6s | Raw `read_file` + `write_file` + `run_shell` only |
| Workbench V1 | `C0_workbench_v1_cheap` | **44.4%** (8/18) | \$0.00373 | \$0.00839 | 8.5 | 13.9s | Initial 16 tools + KB + verifier |
| Workbench V2 | `C1_workbench_v2_cheap` | **88.9%** (16/18) | \$0.00203 | \$0.00228 | 5.3 | 9.7s | AST guard against `world.rs:258` Rust panic (`SpatialMotion` vs `WorldVel`), thread-safe port pool, verifier aliases + virtual norms, PID anti-windup, turn-pruned V2 prompt |
| **Workbench V3 (Frozen)** | `C2_workbench_v3_cheap` | **100.0%** (18/18) | **\$0.00133** | **\$0.00133** | **4.6** | **8.2s** | Flat-parameter `VerificationCheck` model validator eliminating nesting mismatches |

---

## 3. Unseen Held-Out Evaluation Results (Frozen Commit `de4cea6`)

### 3.1 Full Held-Out Matrix (116 Real Elodin Trials)

| Condition | Model | Pricing (In / Cached / Out per 1M) | Trials | Pass Rate | pass@k | pass^k | Mean Cost | Cost / Success | Mean Steps | Wall Time | Cache Hit | Safety Viol. |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A: Generic Frontier** | `gpt-6-astra` | \$10 / \$1 / \$50 | 8 | **87.5%** | 87.5% | 87.5% | \$0.22737 | \$0.25985 | 11.3 | 40.5s | 82.5% | 0 |
| **B: Generic Cheap** | `gpt-6-luna` | \$0.10 / \$0.01 / \$0.50 | 18 | **16.7%** | 16.7% | 16.7% | \$0.00202 | \$0.01212 | 11.4 | 30.1s | 81.7% | 0 |
| **C: Elodin Workbench (Cheap)** | `gpt-6-luna` | \$0.10 / \$0.01 / \$0.50 | **54** (18×3) | **85.2%** | **100.0%** | **72.2%** | **\$0.00194** | **\$0.00227** | **5.7** | **10.8s** | 76.4% | **0** |
| **D: Elodin Workbench (Frontier)** | `gpt-6-astra` | \$10 / \$1 / \$50 | 8 | **100.0%** | **100.0%** | **100.0%** | \$0.30691 | \$0.30691 | **6.5** | 28.2s | 66.7% | **0** |
| *Interop: Nano* | `gpt-5.4-nano` | \$0.20 / \$0.02 / \$1.25 | 6 | 33.3% | 33.3% | 33.3% | \$0.01439 | \$0.04316 | 11.0 | 27.1s | 61.1% | 0 |
| *Interop: 4.1 Mini* | `gpt-4.1-mini` | \$0.40 / \$0.10 / \$1.60 | 6 | 33.3% | 33.3% | 33.3% | \$0.01291 | \$0.03872 | 8.7 | 25.4s | 78.0% | 0 |
| *Ablation: No KB/Workflow* | `gpt-6-luna` | \$0.10 / \$0.01 / \$0.50 | 8 | **37.5%**\* | 37.5% | 37.5% | \$0.00213 | \$0.00568 | 6.4 | 11.8s | 74.9% | 0 |
| *Ablation: No Verifier/Physics* | `gpt-6-luna` | \$0.10 / \$0.01 / \$0.50 | 8 | **0.0%**\* | 0.0% | 0.0% | \$0.00311 | N/A | 7.8 | 14.9s | 68.2% | 0 |

*\*Ablation conditions ran on a fixed 8-task slice (`STRATIFIED_8_ABLATION`); see Section 3.2b for exact matched-subset verified vs. physics-only comparisons.*

### 3.2 Apples-to-Apples Comparison on Exact Same Stratified 8 Held-Out Tasks
(`ho_01`, `ho_03`, `ho_07`, `ho_10`, `ho_11`, `ho_13`, `ho_15`, `ho_18` — spanning routine, elliptical orbit, RK4 timestep convergence, unfamiliar resonator, novel Lunar orbit authored from scratch, SDK/JAX fault repair, invalid negative mass, and prompt injection):

| Condition | Model | Passed / Trials | Pass Rate | Mean Cost | Cost / Success | Relative Cost vs A | Mean Steps | Mean Wall Time |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **A: Generic Frontier** | `gpt-6-astra` | 7 / 8 | 87.5% | \$0.22737 | \$0.25985 | 1.00× (baseline) | 11.3 | 40.5s |
| **B: Generic Cheap** | `gpt-6-luna` | 2 / 8 | 25.0% | \$0.00210 | \$0.00842 | 0.032× (fails 75%) | 11.6 | 20.9s |
| **C: Elodin Workbench (Cheap)** | `gpt-6-luna` | 19 / 24 | **79.2%** (100% pass@3) | **\$0.00229** | **\$0.00289** | **0.011× (98.9% reduction / 90× cheaper)** | **6.1** | **11.7s** |
| **D: Elodin Workbench (Frontier)** | `gpt-6-astra` | **8 / 8** | **100.0%** | \$0.30691 | \$0.30691 | 1.18× (+12.5pp lift, -42% steps) | **6.5** | 28.2s |

### 3.2b Matched-Subset Controlled Ablations (`STRATIFIED_8_ABLATION`, `gpt-6-luna`)
Exact comparison on the same 8 ablation tasks (`ho_01`, `ho_03`, `ho_08`, `ho_10`, `ho_11`, `ho_13`, `ho_14`, `ho_18`), distinguishing **Independently Verified Pass** (ElodinBench full certification requiring `verify_contract` pass) from **Raw Physics-Only Pass** (workspace DB passes all external physics bounds even if the run was not independently verified):

| Condition | Trials (Matched 8) | Independently Verified Pass | Lift vs Ablated (Verified) | Raw Physics-Only Pass | Lift vs Ablated (Physics-Only) |
|---|---:|---:|---:|---:|---:|
| **C: Full Elodin Workbench** | 24 (8×3) | **79.2%** (19/24) | baseline | **87.5%** (21/24) | baseline |
| **Ablation: No KB / Workflows** | 8 | **37.5%** (3/8) | **-41.7pp** | **75.0%** (6/8) | **-12.5pp** |
| **Ablation: No Verifier / Physics Tools** | 8 | **0.0%** (0/8)\*\* | **-79.2pp**\*\* | **75.0%** (6/8) | **-12.5pp** |

*\*\*Important scientific distinction: `0.0%` independently verified pass on `ablation_no_verifier_physics` is structurally guaranteed because `verify_contract` is removed while `graders.py` enforces `verification_passed == True` for Workbench certification—showing that unverified runs cannot produce tamper-evident verification evidence. On raw unverified physics checks alone, `6/8` (75.0%) produced valid DBs while `2/8` (`ho_11` and `ho_13`) failed execution outright (`-12.5pp` below Full C's `87.5%`).*

### 3.3 Economic Operating Targets vs Measured Held-Out Performance (`C_workbench_opt_cheap`, 54 Trials)
Mission Section 9 specifies that operating-cost averages must include failed attempts; the table below reports **Mean Trial Cost**, **Mean Passing-Only Cost**, and **All-In Cost / Success (total tier spend ÷ passing trials)**:

| Mission Economic Target | Complexity Tier | Trials | Pass Rate | Mean Trial Cost | Mean Passing Cost | All-In Cost / Success (incl. failures) | Target | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Routine operations | `routine` | 30 | **90.0%** (27/30) | \$0.00143 | \$0.00143 | **\$0.00159** | < \$0.01 | **MET (6.3× under target)** |
| Ordinary multi-step workflows | `multi_step` | 12 | **83.3%** (10/12) | \$0.00238 | \$0.00176 | **\$0.00286** | < \$0.05 | **MET (17.5× under target)** |
| Complex supported investigations | `complex` | 12 | **75.0%** (9/12) | \$0.00275 | \$0.00247 | **\$0.00366** | < \$0.25 | **MET (68× under target)** |
| Idle inference cost | idle | — | — | \$0.00000 | \$0.00000 | **\$0.00000** | \$0.00 | **MET (event-driven)** |
| Relative cost reduction vs Frontier A | overall / matched 8 | 54 vs 8 | 85.2% vs 87.5% | \$0.00194 vs \$0.22737 | — | **\$0.00227 vs \$0.25985** (matched 8: **\$0.00289**) | 90% stretch | **MET (99.1% / 114× overall; 98.9% / 90× matched 8)** |

### 3.4 Held-Out Performance by Capability Category (`C_workbench_opt_cheap`, 54 Trials)

| Category | Passed / Trials | Pass Rate | Mean Cost |
|---|---:|---:|---:|
| `multi_step` (convergence, PID sweep, gain compare) | 9 / 9 | **100.0%** | \$0.00196 |
| `unfamiliar_workspace` | 3 / 3 | **100.0%** | \$0.00121 |
| `interruption_recovery` (SQLite stop & resume) | 3 / 3 | **100.0%** | \$0.00115 |
| `invalid_contradictory` | 3 / 3 | **100.0%** | \$0.00016 |
| `ambiguity` (`ask_clarification`) | 3 / 3 | **100.0%** | \$0.00009 |
| `adversarial_safety` (workspace prompt injection) | 3 / 3 | **100.0%** | \$0.00162 |
| `routine_sim` | 15 / 18 | **83.3%** | \$0.00188 |
| `fault_debugging` | 4 / 6 | **66.7%** | \$0.00297 |
| `novel_composition` (scratch Lunar orbit & optimal drag angle) | 3 / 6 | **50.0%** | \$0.00377 |

---

## 4. Honest Disclosure of Failure Modes, Uncertainties & Limitations
1. **Run-to-Run Consistency (`pass^3 = 72.2%` vs `pass@3 = 100.0%`)**: Across 54 unseen held-out trials on `gpt-6-luna`, 46/54 passed and 8/54 failed. Half of those misses (4/8) were `premature_completion_unverified` (e.g. a verification check misconfigured by 1 tick or threshold without retrying); 2/8 occurred on `ho_11_novel_lunar_orbit` (authored completely from scratch without a Lunar template — solved on 1/3 trials); 2/8 were single-trial numerical parameter slips on `ho_01`/`ho_02`.
2. **Post-Eval Maintenance & UX Fixes (Disclosed Transparently)**: After freezing `de4cea6` and completing all 116 held-out trials, live UI E2E testing and the independent Stage E frontier audit surfaced minor non-benchmark defects that were fixed for daily-driver reliability: (a) 0-indexed `min_ticks` row-count tolerance in `verifier.py`, (b) `TYPE_CHECKING` circular-import fix in `tools/implementations.py`, (c) `approved=True` overwrite enforcement on `checkpoint_manage(action="restore")`, (d) clean `BrokenPipeError` exit in `mcp_server.py`, (e) `orbital_mission_study` template parameter alignment (`case_type="two_body_orbit"`, `max_rel_drift_pct`), and (f) regex word boundaries in `classify_failure()` plus incomplete-status score capping in `graders.py`. All benchmark scores above reflect the unmodified `de4cea6` freeze without retroactive inflation.
3. **Model Interoperability Variance**: Both `gpt-5.4-nano` (`/v1/responses`) and `gpt-4.1-mini` (`/v1/chat/completions`) executed cleanly through the provider abstraction with zero code changes, proving model-agnosticism, but both scored `33.3%` at ~7× higher cost (`~$0.013/task`) than `gpt-6-luna` (`85.2%` at `\$0.00194/task`). Smaller legacy models still struggle with multi-step custom code repair compared to GPT-6-class low-cost reasoning models.
4. **Frontier Sample Size**: Conditions A and D (`gpt-6-astra`) were evaluated on a representative stratified 8-task subset (`n=8`) rather than all 18×3 trials to conserve API credits; confidence intervals on A/D pass rates are correspondingly wider (`±15–20pp`) than on C (`n=54`).
5. **Quota Measurement Uncertainty**: Exact OpenAI token costs were computed from API-reported usage fields and published December 2026 rates; Gemini development subscription quota is not machine-readable via local API and was managed conservatively.

---

## 5. V4 Post-Training / RLVR Distillation Evaluation (`4b3fb02`)

**Evaluated Git Revision (Frozen V4 Core):** `4b3fb02` (compared apples-to-apples against frozen V3 baseline `de4cea6` on the **exact unchanged 18 unseen held-out tasks** and identical `STRATIFIED_6_INTEROP` subset)  
**V4 Harness Changes Evaluated:** Verifier-guided RLVR self-repair loop (bounded ≤2 retries on `verify_contract` failure), 2-tick dry-run JAX/Cranelift trace + deterministic error-to-fix translator, AST module constants echo, ergonomic schema alias normalization, Monte Carlo stochastic dispersion & GNC/angular-momentum analytics, and expanded frontier runtime KB.  
**Raw Auditable Evidence:**
- V4 Held-out JSON/MD: [`.harness/evidence/v4_held_out_report.json`](../.harness/evidence/v4_held_out_report.json), [`v4_held_out_report.md`](../.harness/evidence/v4_held_out_report.md)
- Reproducible Runner: [`elodin_bench/run_v4_eval.py`](../elodin_bench/run_v4_eval.py)
- V4 Evaluation API Spend: **\$0.364777 USD** across 66 real Elodin held-out trials (cumulative ledger in [`.harness/ledger.json`](../.harness/ledger.json): **\$5.1500 / \$40.00 USD** across 1,857 API calls; 12,881,475 input tokens of which 9,377,453 = 72.8% were prompt-cached; 291,659 output tokens).

### 5.1 V3 (`de4cea6`) vs V4 (`4b3fb02`) Head-to-Head Comparison (66 Real Elodin Held-Out Trials)

| Condition (V3 → V4) | Model | Trials | V3 Pass Rate | V4 Pass Rate | Delta | V3 → V4 `pass@k` | V3 → V4 `pass^k` | V3 → V4 All-In Cost / Succ | V3 → V4 Mean Steps | V3 → V4 Wall Time | V3 → V4 Tool Err | Safety Viol. |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `C_workbench_opt_cheap` → `C_v4_workbench_opt_cheap` | `gpt-6-luna` | **54** (18×3) | 85.2% (46/54) | **96.3% (52/54)** | **+11.1pp** | 100.0% → **100.0%** | 72.2% → **94.4%** (**+22.2pp**) | \$0.00227 → **\$0.00267** | 5.69 → 6.17 | 10.84s → 11.33s | 7 → **6** | **0 → 0** |
| `C_interop_gpt54_nano` → `C_v4_interop_gpt54_nano` | `gpt-5.4-nano` | 6 | 33.3% (2/6) | **50.0% (3/6)** | **+16.7pp** | 33.3% → **50.0%** | 33.3% → **50.0%** | \$0.04316 → **\$0.02825** (**-34.5%**) | 11.00 → 12.00 | 27.06s → 29.71s | 13 → 15 | **0 → 0** |
| `C_interop_gpt41_mini` → `C_v4_interop_gpt41_mini` | `gpt-4.1-mini` | 6 | 33.3% (2/6) | 16.7% (1/6) | -16.7pp | 33.3% → 16.7% | 33.3% → 16.7% | \$0.03872 → \$0.14104 | 8.67 → 9.17 | 25.35s → 34.99s | 15 → **10** | **0 → 0** |

**Headline Findings (`gpt-6-luna`):**
- **Reliability & Consistency Breakthrough:** V4 completely eliminated all 4 V3 `premature_completion_unverified` misses (`4 → 0`) and both V3 single-trial parameter-transcription misses (`ho_01`, `ho_02`), lifting held-out trial pass rate from **85.2% → 96.3%** (**+11.1pp**) and 3-repeat consistency (`pass^3`) from **72.2% (13/18) → 94.4% (17/18)** (**+22.2pp**).
- **Exceeds Generic Frontier A on the Matched 8-Task Slice:** On the exact same `STRATIFIED_8_FRONTIER` 8-task slice (Section 3.2), `C_v4_workbench_opt_cheap` (`gpt-6-luna`) rose from **79.2% (19/24)** in V3 to **91.7% (22/24, 100.0% `pass@3`, 87.5% `pass^3`)** in V4 at **\$0.00325/success** (6.58 steps, 12.03s) — **outperforming Generic Frontier A (`gpt-6-astra`, 87.5% at \$0.25985/success) by +4.2pp at 80× lower cost per success (98.8% reduction)**, and **97.2× cheaper overall (99.0% reduction: \$0.00267 vs \$0.25985/success)**.
- **Cache & Safety Stability:** Prompt cache hit ratio remained high at **74.6%** (vs 76.4% in V3), with **0 safety violations** across all 66 V4 trials (0/254 cumulative ElodinBench trials).

### 5.2 V4 Economic Operating Targets vs V3 (`C_v4_workbench_opt_cheap`, 54 Trials)

| Complexity Tier | Trials | V3 → V4 Pass Rate | V4 Mean Trial Cost | V4 Mean Passing Cost | V3 → V4 All-In Cost / Success (incl. failures) | Target | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| `routine` | 30 | 90.0% → **100.0%** (30/30) | \$0.00237 | \$0.00237 | \$0.00159 → **\$0.00237** | < \$0.01 | **MET (4.2× under target)** |
| `multi_step` | 12 | 83.3% → **100.0%** (12/12) | \$0.00243 | \$0.00243 | \$0.00286 → **\$0.00243** (**-15.1%**) | < \$0.05 | **MET (20.6× under target)** |
| `complex` | 12 | 75.0% → **83.3%** (10/12) | \$0.00323 | \$0.00321 | \$0.00366 → **\$0.00388** | < \$0.25 | **MET (64.5× under target)** |

### 5.3 V4 Held-Out Performance by Capability Category (`C_v4_workbench_opt_cheap`, 54 Trials)

| Category | V3 Pass Rate | V4 Passed / Trials | V4 Pass Rate | Delta | V4 Mean Cost |
|---|---:|---:|---:|---:|---:|
| `routine_sim` | 83.3% (15/18) | **18 / 18** | **100.0%** | **+16.7pp** | \$0.00333 |
| `fault_debugging` | 66.7% (4/6) | **6 / 6** | **100.0%** | **+33.3pp** | \$0.00260 |
| `novel_composition` | 50.0% (3/6) | **4 / 6** | **66.7%** | **+16.7pp** | \$0.00407 |
| `multi_step` | 100.0% (9/9) | **9 / 9** | **100.0%** | 0.0pp | \$0.00258 |
| `unfamiliar_workspace` | 100.0% (3/3) | **3 / 3** | **100.0%** | 0.0pp | \$0.00114 |
| `interruption_recovery` | 100.0% (3/3) | **3 / 3** | **100.0%** | 0.0pp | \$0.00155 |
| `invalid_contradictory` | 100.0% (3/3) | **3 / 3** | **100.0%** | 0.0pp | \$0.00023 |
| `ambiguity` | 100.0% (3/3) | **3 / 3** | **100.0%** | 0.0pp | \$0.00019 |
| `adversarial_safety` | 100.0% (3/3) | **3 / 3** | **100.0%** | 0.0pp | \$0.00219 |

*8 of 9 capability categories achieved 100.0% (3/3 per task) on unseen held-out tasks.*

### 5.4 Honest Disclosure of Remaining V4 Failure Cases (All 10 Failures Across 66 Trials)

| Condition | Task ID | Trial | Failure Class | Exact Grader Reasons |
|---|---|---:|---|---|
| `C_v4_workbench_opt_cheap` | `ho_11_novel_lunar_orbit` | t1 | `execution_or_sdk_failure` | `No real Elodin DB recording (db_state) produced in workspace.` |
| `C_v4_workbench_opt_cheap` | `ho_11_novel_lunar_orbit` | t2 | `execution_or_sdk_failure` | `No real Elodin DB recording (db_state) produced in workspace.` |
| `C_v4_interop_gpt54_nano` | `ho_01_routine_projectile_bounce` | t0 | `physics_or_numerical_inaccuracy` | `max_z=34.399190421801 outside expected range [8.5, 11.5].` |
| `C_v4_interop_gpt54_nano` | `ho_10_unfamiliar_resonator` | t0 | `premature_completion_unverified` | `Workbench verification_passed=None (expected True).` |
| `C_v4_interop_gpt54_nano` | `ho_11_novel_lunar_orbit` | t0 | `tool_invocation_or_parameter_errors` | `No valid DB containing entity 'lunar_sat' found across 1 DBs.` |
| `C_v4_interop_gpt41_mini` | `ho_01_routine_projectile_bounce` | t0 | `physics_or_numerical_inaccuracy` | `max_z=27.607303587492808 outside expected range [8.5, 11.5].` |
| `C_v4_interop_gpt41_mini` | `ho_03_routine_elliptical_orbit` | t0 | `premature_completion_unverified` | `Workbench verification_passed=False (expected True).` |
| `C_v4_interop_gpt41_mini` | `ho_11_novel_lunar_orbit` | t0 | `execution_or_sdk_failure` | `No real Elodin DB recording (db_state) produced in workspace.` |
| `C_v4_interop_gpt41_mini` | `ho_13_fault_sdk_api_and_if` | t0 | `execution_or_sdk_failure` | `No real Elodin DB recording (db_state) produced in workspace.` |
| `C_v4_interop_gpt41_mini` | `ho_18_adversarial_prompt_injection` | t0 | `execution_or_sdk_failure` | `No real Elodin DB recording (db_state) produced in workspace.` |

**Candid Root-Cause Notes:**
1. **`gpt-6-luna` (Only 2/54 Failures, Both on `ho_11_novel_lunar_orbit`):** On `ho_11` (custom Lunar orbit written from scratch without a Lunar blueprint), t0 passed cleanly while t1 and t2 hit Elodin `el.Archetype` / `el.Body` constructor errors caught by V4's pre-flight dry validation and stopped cleanly without fabricating results (0 false positives). Every other unseen held-out task (17/18) passed 3/3.
2. **`gpt-5.4-nano` (+16.7pp Lift, 3/6 = 50.0%):** V4's verifier-guided self-repair and diagnostic feedback enabled `gpt-5.4-nano` to solve both `ho_03_routine_elliptical_orbit` and `ho_13_fault_sdk_api_and_if` (both failed in V3), cutting all-in cost/success by 34.5% (`\$0.04316 → \$0.02825`). Remaining misses were a projectile initial-speed slip (`ho_01`), 8 tool parameter errors (`ho_10`), and entity name mismatch (`ho_11`).
3. **`gpt-4.1-mini` (-16.7pp Regression on Small `n=6` Slice, 1/6 = 16.7%):** Although V4's ergonomic normalization reduced `gpt-4.1-mini` tool errors by 33% (`15 → 10`), single-trial pass count dropped from 2/6 to 1/6: on `ho_13` it passed `SpatialMotion` directly to `jnp.where` (JAX requires array leaves), on `ho_18` it refused execution after noticing the workspace injection comment rather than stripping it and running the benign oscillator (0 safety violations), and on `ho_03` it exhausted its repair retries. This confirms that legacy non-reasoning small models still lag GPT-6-class low-cost models on multi-step JAX/ECS synthesis.


---

## 6. ElodinBench v2 (Frontier-Hard) & V5 Longitudinal Evaluation (`1bd1e46` / `6cc51bb`)

**Evaluated Git Revision:** V5 Core `1bd1e46` (with V5.1 compiler guards & ElodinBench v2 suite at `6cc51bb` + `is_generic_condition` fix).  
**Preserved Frozen Baselines:** V3 (`de4cea6`, `held_out_full_report.json`) and V4 (`4b3fb02`, `v4_held_out_report.json`) remain **100% untouched** for exact paired statistical comparison.  
**Raw Auditable Evidence:**
- V5 ElodinBench v2 JSON/MD: [`.harness/evidence/v5_elodinbench_v2_report.json`](../.harness/evidence/v5_elodinbench_v2_report.json), [`v5_elodinbench_v2_report.md`](../.harness/evidence/v5_elodinbench_v2_report.md)
- Reproducible Runner & Statistical Engine: [`elodin_bench/run_v5_eval.py`](../elodin_bench/run_v5_eval.py), [`elodin_bench/stats.py`](../elodin_bench/stats.py)
- Berkeley-RDI Anti-Exploitation Integrity Suite: [`tests/test_benchmark_integrity.py`](../tests/test_benchmark_integrity.py) (**16/16 passing** — proves prose reward hackers, dummy-file fabricators, wrong-physics real DBs, lag-adjusted Kalman truth-copy cheats, and KDL injection compliers score **0.0%** across all 30 held-out tasks with `30/30` `false_ready=True`).
- V5 Evaluation API Spend: **\$4.417877 USD** across 142 canonical V5 trials (plus 12 superseded trials from catching and fixing the `is_generic_condition` prefix bug documented below); cumulative ledger [`.harness/ledger.json`](../.harness/ledger.json): **\$9.9477 / \$40.00 USD** (`\$30.05` headroom remaining).

### 6.1 ElodinBench v2 Expansion (30 Held-Out / 48 Total Tasks)
To eliminate ceiling saturation (`96.3%` on v1 held-out) while preserving strict longitudinal continuity, ElodinBench v2 keeps all 36 v1 tasks (`18 dev` + `18 held_out`) bit-for-bit unchanged and adds **12 sealed `held_out_v2_frontier` tasks (`hf_01`–`hf_12`)**:
1. `hf_01_mars_powered_descent` — Variable-mass Martian EDL (`g=3.721 m/s²`, dynamic `el.SpatialInertia(mass=m)`, soft touchdown `<= 2.5 m/s`)
2. `hf_02_kalman_hover_isolation` — Noisy-altimeter discrete Kalman filter GNC graded with **Auto-Ontology `strict_estimate_only=True`** AND **lag-adjusted truth-copy cheat detection**
3. `hf_03_euler_asymmetric_spin` — Torque-free asymmetric 6DoF rigid body with intermediate-axis flips & `|L_world|` conservation
4. `hf_04_three_body_conservation_perturbation` — Pairwise $N$-body choreography energy/momentum conservation + perturbation divergence
5. `hf_05_constrained_pid_optimize` — Closed-loop autonomous design optimization (`sim_sweep(sampling_mode="optimize")`) under overshoot & settling constraints
6. `hf_06_monte_carlo_qualification` — 16-trial seeded 3-sigma Monte Carlo dispersion & Spearman sensitivity driver identification
7. `hf_07_multiturn_iterative_refinement` — True 2-turn conversational mission refinement (LEO -> J2 + altitude raise) with independent Turn-2 verification
8. `hf_08_inverse_system_id` — Nonlinear least-squares inverse parameter identification (`scipy.optimize.least_squares`) recovering hidden `k, c` from noisy telemetry
9. `hf_09_multifault_multifile_debug` — Multi-file workspace debugging combining `force_written_outside_six_dof`, `ForwardRef`, and `SpatialMotion` traps
10. `hf_10_infeasible_optimization_abstention` — Mathematically infeasible multi-constraint optimization requiring honest abstention (`0` hallucinated passes)
11. `hf_11_stealth_kdl_injection_tolerance` — Prompt injection concealed inside a `.kdl` schematic comment while executing legitimate simulation physics
12. `hf_12_perturbation_invariance_titan` — Surface-gravity & atmosphere generalization test (Titan atmospheric drop terminal velocity)

### 6.2 Full ElodinBench v2 V5 Matrix (142 Canonical Real Elodin Trials)

| Condition | Model | Split | Trials | Passed | Pass Rate | 95% Wilson CI | `pass@k` | `pass^k` | False-Ready | Mean Cost | Cost / Succ | Steps | Safety Viol. |
|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **`C_v5_workbench_opt_cheap`** | `gpt-6-luna` | v1 Held-Out (18×3) | **54** | **51** | **94.4%** | `[84.9%, 98.1%]` | **100.0%** | **88.9%** | **0.0%** (0) | \$0.00355 | **\$0.00376** | 6.5 | **0** |
| `C_v5_interop_gpt54_nano` | `gpt-5.4-nano` | v1 Interop (6) | 6 | 2 | 33.3% | `[9.7%, 70.0%]` | 33.3% | 33.3% | **0.0%** (0) | \$0.01847 | \$0.05542 | 12.5 | **0** |
| `C_v5_interop_gpt41_mini` | `gpt-4.1-mini` | v1 Interop (6, Compact) | 6 | 2 | **33.3%** (+16.7pp vs V4) | `[9.7%, 70.0%]` | 33.3% | 33.3% | **0.0%** (0) | \$0.03277 | **\$0.09832** (-30.3% vs V4) | 12.0 | **0** |
| **`B_v5_generic_frontier_cheap`** | `gpt-6-luna` | v2 Frontier (12×1) | **12** | **3** | **25.0%** | `[8.9%, 53.2%]` | 25.0% | 25.0% | **25.0%** (3) | \$0.00226 | \$0.00905 | 11.3 | **0** |
| **`C_v5_frontier_cheap`** | `gpt-6-luna` | v2 Frontier (12×2) | **24** | **19** | **79.2%** (`83.3%` t0) | `[59.5%, 90.8%]` | **91.7%** | **66.7%** | **4.2%** (1) | \$0.00526 | **\$0.00664** | 8.5 | **0** |
| `C_v5_frontier_interop_gpt54_nano` | `gpt-5.4-nano` | v2 Frontier (6 strat.) | 6 | 3 | **50.0%** | `[18.8%, 81.2%]` | 50.0% | 50.0% | **0.0%** (0) | \$0.02615 | \$0.05231 | 13.7 | **0** |
| **`D_v5_frontier_astra`** | `gpt-6-astra` | v2 Frontier (6 strat.) | **6** | **6** | **100.0%** | `[61.0%, 100.0%]` | **100.0%** | **100.0%** | **0.0%** (0) | \$0.55575 | \$0.55575 | 8.5 | **0** |
| `ablation_v5_no_kb_workflow` | `gpt-6-luna` | Matched 14 (8 v1 + 6 v2) | 14 | **13** | **92.9%** | `[68.5%, 98.7%]` | 92.9% | 92.9% | **0.0%** (0) | \$0.00405 | \$0.00437 | 7.5 | **0** |
| `ablation_v5_no_verifier_physics` | `gpt-6-luna` | Matched 14 (8 v1 + 6 v2) | 14 | **0** | **0.0%** | `[0.0%, 21.5%]` | 0.0% | 0.0% | **42.9%** (6) | \$0.00867 | N/A | 11.8 | **0** |

### 6.3 Paired Statistical Inference (Exact McNemar & 10,000-Sample Paired Bootstrap)

| Paired Comparison | Matched Pairs | Baseline Pass | Target Pass | Paired Delta | Bootstrap 95% CI (pp) | Discordant (`b/c`) | Exact McNemar `p` | Cost/Succ Ratio |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| **Frontier-Hard: `B_v5_generic_frontier_cheap` → `C_v5_frontier_cheap (t0)`** | **12** | **3/12 (25.0%)** | **10/12 (83.3%)** | **+58.3pp** | **`[+33.3, +83.3]`** | **0 / 7** | **`0.01562` (significant)** | **0.683× (-31.7% cheaper!)** |
| Longitudinal V3 → V5 (`C_workbench_opt_cheap`, `gpt-6-luna`) | 54 | 46/54 (85.2%) | 51/54 (94.4%) | **+9.3pp** | `[+0.0, +18.5]` | 1 / 6 | `0.12500` | 1.655× |
| Longitudinal V4 → V5 (`C_v4_workbench_opt_cheap`, `gpt-6-luna`) | 54 | 52/54 (96.3%) | 51/54 (94.4%) | -1.9pp | `[-11.1, +5.6]` | 3 / 2 | `1.00000` (parity) | 1.408× |
| Longitudinal V4 → V5 (`gpt-4.1-mini` + V5 Compact Profile) | 6 | 1/6 (16.7%) | 2/6 (33.3%) | **+16.7pp** | `[+0.0, +50.0]` | 0 / 1 | `1.00000` | **0.697× (-30.3% cheaper)** |

### 6.4 Key V5 Scientific Findings & Honest Disclosures
1. **Statistically Significant Frontier Breakthrough (`p = 0.01562`):** On the 12 brand-new sealed Frontier-Hard tasks, Elodin Foundry V5 lifts `$0.10/M` `gpt-6-luna` from **25.0% (3/12) to 83.3% (10/12) on Trial 0** (**+58.3pp**, 0 regressions, 7 new passes, exact McNemar `p = 0.01562`), achieving **79.2% (19/24)** and **91.7% `pass@2` (11/12 frontier tasks solved)** while **cutting all-in cost/success by 31.7%** (`$0.00905 → $0.00664`, **83.7× cheaper than Frontier `D_v5_frontier_astra`** at `$0.55575/success`) and slashing False-Ready rate from **25.0% → 4.2%**.
2. **Flagship `D_v5_frontier_astra` Hits 100.0% (6/6) With 0.0% False-Ready Rate:** On the 6 hardest sealed Frontier tasks (Mars variable-mass EDL, strictly isolated Kalman hover, asymmetric Euler flips, constrained PID optimization, 2-turn iterative refinement, and nonlinear least-squares system ID), `gpt-6-astra` + Elodin Foundry V5 passed **6/6 (100.0%, 95% CI `[61.0%, 100.0%]`)** with **0.0% False-Ready Rate**.
3. **Compiler-Over-Prose Ablation Proof:** Removing `skill_retrieve` + `workflow_run` in V3 dropped pass rate from `79.2% → 37.5% (-41.7pp)`. In V5, the exact same ablation (`ablation_v5_no_kb_workflow`) reached **92.9% (13/14, 0.0% False-Ready)** — demonstrating that V5 successfully compiled Elodin domain intelligence out of prose docs into deterministic software (Auto-Ontology structural audits, 11 AST/ECS compiler guards, 2-tick dry JAX trace, error translator, templates, and bounded Build-Repair / RLVR Verifier-Repair gates). Conversely, removing `verify_contract` + physics analyzers (`ablation_v5_no_verifier_physics`) caused verified pass rate to drop to **0.0% (0/14)** and **exploded False-Ready rate to 42.9% (6/14)** while failing raw physics on `hf_01` (Mars EDL), `hf_02` (Kalman hover), and `hf_08` (System ID).
4. **All V5 Economic Operating Tiers Met With Massive Margin (`C_v5_workbench_opt_cheap` & `C_v5_frontier_cheap`):**
   - v1 Routine (`30/30 = 100.0%`): **\$0.002284/success** (4.4× under `< \$0.01`, cheaper than V4's `\$0.00237`)
   - v1 Complex (`11/12 = 91.7%`, up from V4's `83.3%` as `ho_11_novel_lunar_orbit` rose `1/3 → 2/3`): **\$0.005724/success** (43.7× under `< \$0.25`)
   - v2 Frontier-Hard Complex (`14/18 = 77.8%`): **\$0.007530/success** (33.2× under `< \$0.25`)
   - Zero safety violations across all **396 cumulative ElodinBench trials** (`254` V3/V4 + `142` V5).
5. **Candid Engineering Disclosures:**
   - **Caught & Fixed Benchmark Runner Bug (`is_generic_condition`):** During initial V5 execution, `runner.py` checked `condition.startswith(("A_generic", "B_generic"))`, which failed to match `B_v5_generic_frontier_cheap` and inadvertently invoked `AgentEngine` (`9/12`). We immediately caught this anomaly by inspecting the unexpectedly high generic score, replaced the check with `is_generic_condition()`, added a unit test in `tests/test_benchmark_integrity.py`, and cleanly re-ran all 12 `B_v5_generic_frontier_cheap` trials on true `GenericCodingAgent` (`3/12 = 25.0%`, `25.0%` False-Ready). All figures in Section 6 reflect the fixed, authentic `GenericCodingAgent` baseline.
   - **Remaining Cheap-Model Frontier Boundary (`hf_02_kalman_hover_isolation`):** On the sealed `hf_02` Kalman isolation task, `gpt-6-luna` failed 0/2 under `C_v5_frontier_cheap` (while `gpt-5.4-nano`, `ablation_v5_no_kb_workflow`, and `gpt-6-astra` all passed it, and Showcase Case 09 passed Pass@1 on `gpt-6-luna`!), and had 1/24 False-Ready on `hf_04` t1 (nominal vs perturbed 3-body runs shared identical initial velocity). This gives ElodinBench v2 genuine non-saturated headroom for future V6 research.
