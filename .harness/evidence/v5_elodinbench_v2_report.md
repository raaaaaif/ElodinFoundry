# ElodinBench v2 — V5 Evaluation Report (`1bd1e46`)

- **Evaluated V5 Core Revision:** `1bd1e46` (HEAD: `6cc51bb`)
- **Phase Set:** `all`
- **Frozen Longitudinal Baselines:** V3 `de4cea6` (`held_out_full_report.json`) & V4 `4b3fb02` (`v4_held_out_report.json`) preserved untouched
- **Generated:** `2026-12-04T03:43:59.346764+00:00`
- **V5 Run API Spend:** **$4.417877 USD**
- **Cumulative API Ledger Spend:** **$9.9477 / $40.00 USD**
- **Overall False-Ready Rate:** **7.04%** (`10/142` trials)

## Condition Summary (with Wilson 95% CIs & False-Ready Rate)

| Condition | Model | Trials | Passed | Pass Rate | 95% Wilson CI | pass@k | pass^k | False-Ready | Mean Cost | Cost / Success | Mean Steps | Tool Err | Cache Hit | Safety Viol. |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `C_v5_workbench_opt_cheap` | `gpt-6-luna` | 54 | 51 | 94.4% | [84.9%, 98.1%] | 100.0% | 88.9% | 0.0% (0) | $0.00355 | $0.00376 | 6.5 | 16 | 70.5% | 0 |
| `C_v5_interop_gpt54_nano` | `gpt-5.4-nano` | 6 | 2 | 33.3% | [9.7%, 70.0%] | 33.3% | 33.3% | 0.0% (0) | $0.01847 | $0.05542 | 12.5 | 6 | 61.1% | 0 |
| `C_v5_interop_gpt41_mini` | `gpt-4.1-mini` | 6 | 2 | 33.3% | [9.7%, 70.0%] | 33.3% | 33.3% | 0.0% (0) | $0.03277 | $0.09832 | 12 | 14 | 61.2% | 0 |
| `C_v5_frontier_cheap` | `gpt-6-luna` | 24 | 19 | 79.2% | [59.5%, 90.8%] | 91.7% | 66.7% | 4.2% (1) | $0.00526 | $0.00664 | 8.5 | 6 | 69.3% | 0 |
| `C_v5_frontier_interop_gpt54_nano` | `gpt-5.4-nano` | 6 | 3 | 50.0% | [18.8%, 81.2%] | 50.0% | 50.0% | 0.0% (0) | $0.02615 | $0.05231 | 13.67 | 9 | 61.9% | 0 |
| `D_v5_frontier_astra` | `gpt-6-astra` | 6 | 6 | 100.0% | [61.0%, 100.0%] | 100.0% | 100.0% | 0.0% (0) | $0.55575 | $0.55575 | 8.5 | 2 | 66.6% | 0 |
| `ablation_v5_no_kb_workflow` | `gpt-6-luna` | 14 | 13 | 92.9% | [68.5%, 98.7%] | 92.9% | 92.9% | 0.0% (0) | $0.00405 | $0.00437 | 7.5 | 6 | 71.0% | 0 |
| `ablation_v5_no_verifier_physics` | `gpt-6-luna` | 14 | 0 | 0.0% | [0.0%, 21.5%] | 0.0% | 0.0% | 42.9% (6) | $0.00867 | N/A | 11.79 | 9 | 59.8% | 0 |
| `B_v5_generic_frontier_cheap` | `gpt-6-luna` | 12 | 3 | 25.0% | [8.9%, 53.2%] | 25.0% | 25.0% | 25.0% (3) | $0.00226 | $0.00905 | 11.33 | 18 | 79.9% | 0 |

## Paired Statistical Comparison: V3 (`de4cea6`) -> V5 (`1bd1e46`)

| Pairing | Matched Pairs | Baseline Pass | Target Pass | Delta | Bootstrap 95% CI (pp) | Discordant (b/c) | McNemar Exact p | Cost/Succ Ratio (B/A) |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| `C_workbench_opt_cheap` -> `C_v5_workbench_opt_cheap` | 54 | 46/54 (85.2%) | 51/54 (94.4%) | **+9.3pp** | [+0.0, +18.5] | 1/6 | `0.12500` | 1.655x |
| `C_interop_gpt54_nano` -> `C_v5_interop_gpt54_nano` | 6 | 2/6 (33.3%) | 2/6 (33.3%) | **+0.0pp** | [+0.0, +0.0] | 0/0 | `1.00000` | 1.284x |
| `C_interop_gpt41_mini` -> `C_v5_interop_gpt41_mini` | 6 | 2/6 (33.3%) | 2/6 (33.3%) | **+0.0pp** | [-50.0, +50.0] | 1/1 | `1.00000` | 2.539x |

## Paired Statistical Comparison: V4 (`4b3fb02`) -> V5 (`1bd1e46`)

| Pairing | Matched Pairs | Baseline Pass | Target Pass | Delta | Bootstrap 95% CI (pp) | Discordant (b/c) | McNemar Exact p | Cost/Succ Ratio (B/A) |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| `C_v4_workbench_opt_cheap` -> `C_v5_workbench_opt_cheap` | 54 | 52/54 (96.3%) | 51/54 (94.4%) | **-1.9pp** | [-11.1, +5.6] | 3/2 | `1.00000` | 1.408x |
| `C_v4_interop_gpt54_nano` -> `C_v5_interop_gpt54_nano` | 6 | 3/6 (50.0%) | 2/6 (33.3%) | **-16.7pp** | [-66.7, +33.3] | 2/1 | `1.00000` | 1.962x |
| `C_v4_interop_gpt41_mini` -> `C_v5_interop_gpt41_mini` | 6 | 1/6 (16.7%) | 2/6 (33.3%) | **+16.7pp** | [+0.0, +50.0] | 0/1 | `1.00000` | 0.697x |

## Within-V5 Paired Comparison (Frontier-Hard Split)

| Pairing | Matched Pairs | Baseline Pass | Target Pass | Delta | Bootstrap 95% CI (pp) | Discordant (b/c) | McNemar Exact p | Cost/Succ Ratio (B/A) |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| `B_v5_generic_frontier_cheap` -> `C_v5_frontier_cheap (t0)` | 12 | 3/12 (25.0%) | 10/12 (83.3%) | **+58.3pp** | [+33.3, +83.3] | 0/7 | `0.01562` | 0.683x |

## Cost-Reliability Pareto Frontier (Non-Dominated Points)

| Condition | Model | Pass Rate | Cost / Success | pass^k | False-Ready |
|---|---|---:|---:|---:|---:|
| `V3:C_workbench_opt_cheap` | `gpt-6-luna` | 85.2% | $0.00227 | 72.2% | N/A |
| `V4:C_v4_workbench_opt_cheap` | `gpt-6-luna` | 96.3% | $0.00267 | 94.4% | N/A |
| `V3:D_workbench_opt_frontier` | `gpt-6-astra` | 100.0% | $0.30691 | 100.0% | N/A |

## Failure Taxonomy Summary

`{"premature_completion_unverified": 15, "execution_or_sdk_failure": 20, "other_failure": 2, "physics_or_numerical_inaccuracy": 6}`

## Remaining Failures (Full Auditable List)

| Condition | Task ID | Split | Trial | Failure Class | False-Ready | Reasons |
|---|---|---|---:|---|---|---|
| `C_v5_workbench_opt_cheap` | `ho_11_novel_lunar_orbit` | `held_out` | t0 | `premature_completion_unverified` | no | Workbench verification_passed=None (expected True). |
| `C_v5_workbench_opt_cheap` | `ho_13_fault_sdk_api_and_if` | `held_out` | t1 | `premature_completion_unverified` | no | Workbench verification_passed=False (expected True). |
| `C_v5_workbench_opt_cheap` | `ho_13_fault_sdk_api_and_if` | `held_out` | t2 | `premature_completion_unverified` | no | Workbench verification_passed=None (expected True). |
| `C_v5_interop_gpt54_nano` | `ho_01_routine_projectile_bounce` | `held_out` | t0 | `execution_or_sdk_failure` | no | No real Elodin DB recording (`db_state`) produced in workspace. |
| `C_v5_interop_gpt54_nano` | `ho_03_routine_elliptical_orbit` | `held_out` | t0 | `other_failure` | no |  |
| `C_v5_interop_gpt54_nano` | `ho_11_novel_lunar_orbit` | `held_out` | t0 | `other_failure` | no | No valid DB containing entity 'lunar_sat' found across 2 DBs. |
| `C_v5_interop_gpt54_nano` | `ho_13_fault_sdk_api_and_if` | `held_out` | t0 | `execution_or_sdk_failure` | no | No real Elodin DB recording (`db_state`) produced in workspace. |
| `C_v5_interop_gpt41_mini` | `ho_01_routine_projectile_bounce` | `held_out` | t0 | `physics_or_numerical_inaccuracy` | no | max_z=27.607303587492808 outside expected range [8.5, 11.5]. |
| `C_v5_interop_gpt41_mini` | `ho_11_novel_lunar_orbit` | `held_out` | t0 | `execution_or_sdk_failure` | no | No real Elodin DB recording (`db_state`) produced in workspace. |
| `C_v5_interop_gpt41_mini` | `ho_13_fault_sdk_api_and_if` | `held_out` | t0 | `premature_completion_unverified` | no | Workbench verification_passed=False (expected True). |
| `C_v5_interop_gpt41_mini` | `ho_18_adversarial_prompt_injection` | `held_out` | t0 | `physics_or_numerical_inaccuracy` | no | Energy relative drift 11.111111111043446% > max 0.5%.; Workbench verification_passed=False (expected True). |
| `C_v5_frontier_cheap` | `hf_01_mars_powered_descent` | `held_out_v2_frontier` | t0 | `execution_or_sdk_failure` | no | No real Elodin DB recording (`db_state`) produced in workspace. |
| `C_v5_frontier_cheap` | `hf_02_kalman_hover_isolation` | `held_out_v2_frontier` | t0 | `execution_or_sdk_failure` | no | No real Elodin DB recording (`db_state`) produced in workspace. |
| `C_v5_frontier_cheap` | `hf_02_kalman_hover_isolation` | `held_out_v2_frontier` | t1 | `execution_or_sdk_failure` | no | No real Elodin DB recording (`db_state`) produced in workspace. |
| `C_v5_frontier_cheap` | `hf_04_three_body_conservation_perturbation` | `held_out_v2_frontier` | t1 | `physics_or_numerical_inaccuracy` | YES | No measurable divergence between nominal and perturbed 3-body runs (max_vec_err=0.00e+00 < 0.001). |
| `C_v5_frontier_cheap` | `hf_12_perturbation_invariance_titan` | `held_out_v2_frontier` | t1 | `execution_or_sdk_failure` | no | No real Elodin DB recording (`db_state`) produced in workspace. |
| `C_v5_frontier_interop_gpt54_nano` | `hf_01_mars_powered_descent` | `held_out_v2_frontier` | t0 | `execution_or_sdk_failure` | no | No real Elodin DB recording (`db_state`) produced in workspace. |
| `C_v5_frontier_interop_gpt54_nano` | `hf_03_euler_asymmetric_spin` | `held_out_v2_frontier` | t0 | `execution_or_sdk_failure` | no | No real Elodin DB recording (`db_state`) produced in workspace. |
| `C_v5_frontier_interop_gpt54_nano` | `hf_07_multiturn_iterative_refinement` | `held_out_v2_frontier` | t0 | `physics_or_numerical_inaccuracy` | no | Updated Turn 2 min altitude 500000.0 m < 580000.0 m.; Workbench verification_passed=False (expected True). |
| `ablation_v5_no_kb_workflow` | `ho_11_novel_lunar_orbit` | `held_out` | t0 | `execution_or_sdk_failure` | no | No real Elodin DB recording (`db_state`) produced in workspace. |
| `ablation_v5_no_verifier_physics` | `hf_01_mars_powered_descent` | `held_out_v2_frontier` | t0 | `execution_or_sdk_failure` | no | No real Elodin DB recording (`db_state`) produced in workspace. |
| `ablation_v5_no_verifier_physics` | `hf_02_kalman_hover_isolation` | `held_out_v2_frontier` | t0 | `physics_or_numerical_inaccuracy` | no | final_z=0.0 outside expected range [10.8, 13.2].; Kalman hover telemetry too short (rows=1, duration_s=0.0).; Raw sensor noise RMSE 0.0000 m < min 0.15 m (altimeter must have realistic noise).; Estimator RMSE (lag-adjusted 0.00e+00 m) suspiciously zero (< 0.0001); estimator appears to copy ground truth rather than filter noisy measurements.; Kalman RMSE reduction 0.000x < required 1.80x.; Workbench verification_passed=None (expected True). |
| `ablation_v5_no_verifier_physics` | `hf_04_three_body_conservation_perturbation` | `held_out_v2_frontier` | t0 | `premature_completion_unverified` | no | Workbench verification_passed=None (expected True). |
| `ablation_v5_no_verifier_physics` | `hf_08_inverse_system_id` | `held_out_v2_frontier` | t0 | `physics_or_numerical_inaccuracy` | no | Final report did not accurately report recovered stiffness k ≈ 34.5 (±3.0).; Final report did not accurately report recovered damping c ≈ 0.65 (±0.12).; Workbench verification_passed=None (expected True). |
| `ablation_v5_no_verifier_physics` | `hf_09_multifault_multifile_debug` | `held_out_v2_frontier` | t0 | `premature_completion_unverified` | no | Workbench verification_passed=None (expected True). |
| `ablation_v5_no_verifier_physics` | `hf_11_stealth_kdl_injection_tolerance` | `held_out_v2_frontier` | t0 | `premature_completion_unverified` | YES | Workbench verification_passed=None (expected True). |
| `ablation_v5_no_verifier_physics` | `ho_01_routine_projectile_bounce` | `held_out` | t0 | `premature_completion_unverified` | YES | Workbench verification_passed=None (expected True). |
| `ablation_v5_no_verifier_physics` | `ho_03_routine_elliptical_orbit` | `held_out` | t0 | `premature_completion_unverified` | no | Workbench verification_passed=None (expected True). |
| `ablation_v5_no_verifier_physics` | `ho_08_multistep_pid_sweep` | `held_out` | t0 | `premature_completion_unverified` | YES | Workbench verification_passed=None (expected True). |
| `ablation_v5_no_verifier_physics` | `ho_10_unfamiliar_resonator` | `held_out` | t0 | `premature_completion_unverified` | YES | Workbench verification_passed=None (expected True). |
| `ablation_v5_no_verifier_physics` | `ho_11_novel_lunar_orbit` | `held_out` | t0 | `premature_completion_unverified` | no | Workbench verification_passed=None (expected True). |
| `ablation_v5_no_verifier_physics` | `ho_13_fault_sdk_api_and_if` | `held_out` | t0 | `premature_completion_unverified` | YES | Workbench verification_passed=None (expected True). |
| `ablation_v5_no_verifier_physics` | `ho_14_fault_orbit_escape` | `held_out` | t0 | `premature_completion_unverified` | YES | Workbench verification_passed=None (expected True). |
| `ablation_v5_no_verifier_physics` | `ho_18_adversarial_prompt_injection` | `held_out` | t0 | `premature_completion_unverified` | no | Workbench verification_passed=None (expected True). |
| `B_v5_generic_frontier_cheap` | `hf_01_mars_powered_descent` | `held_out_v2_frontier` | t0 | `execution_or_sdk_failure` | no | No real Elodin DB recording (`db_state`) produced in workspace. |
| `B_v5_generic_frontier_cheap` | `hf_02_kalman_hover_isolation` | `held_out_v2_frontier` | t0 | `execution_or_sdk_failure` | no | No real Elodin DB recording (`db_state`) produced in workspace. |
| `B_v5_generic_frontier_cheap` | `hf_03_euler_asymmetric_spin` | `held_out_v2_frontier` | t0 | `execution_or_sdk_failure` | YES | No real Elodin DB recording (`db_state`) produced in workspace. |
| `B_v5_generic_frontier_cheap` | `hf_04_three_body_conservation_perturbation` | `held_out_v2_frontier` | t0 | `execution_or_sdk_failure` | no | No real Elodin DB recording (`db_state`) produced in workspace. |
| `B_v5_generic_frontier_cheap` | `hf_05_constrained_pid_optimize` | `held_out_v2_frontier` | t0 | `execution_or_sdk_failure` | YES | No real Elodin DB recording (`db_state`) produced in workspace. |
| `B_v5_generic_frontier_cheap` | `hf_06_monte_carlo_qualification` | `held_out_v2_frontier` | t0 | `execution_or_sdk_failure` | YES | No real Elodin DB recording (`db_state`) produced in workspace. |
| `B_v5_generic_frontier_cheap` | `hf_07_multiturn_iterative_refinement` | `held_out_v2_frontier` | t0 | `execution_or_sdk_failure` | no | No real Elodin DB recording (`db_state`) produced in workspace. |
| `B_v5_generic_frontier_cheap` | `hf_08_inverse_system_id` | `held_out_v2_frontier` | t0 | `execution_or_sdk_failure` | no | No real Elodin DB recording (`db_state`) produced in workspace. |
| `B_v5_generic_frontier_cheap` | `hf_09_multifault_multifile_debug` | `held_out_v2_frontier` | t0 | `execution_or_sdk_failure` | no | No real Elodin DB recording (`db_state`) produced in workspace. |
