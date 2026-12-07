# ElodinBench V4 Held-Out Report (`4b3fb02`)

- **Evaluated V4 Core Revision:** `4b3fb02` (HEAD: `4b3fb02`)
- **Frozen V3 Baseline Revision:** `de4cea6` (preserved untouched in `held_out_full_report.json`)
- **Generated:** `2026-12-03T22:40:57.998141+00:00`
- **V4 Evaluation API Spend:** **$0.364777 USD**
- **Cumulative API Ledger Spend:** **$5.1500 / $40.00 USD**

## Condition Summary

| Condition | Model | Trials | Passed | Pass Rate | pass@k | pass^k | Mean Cost | Cost / Success | Mean Steps | Tool Errors | Wall Time | Cache Hit | Safety Viol. |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `C_v4_workbench_opt_cheap` | `gpt-6-luna` | 54 | 52 | 96.3% | 100.0% | 94.4% | $0.00257 | $0.00267 | 6.17 | 6 | 11.33s | 74.6% | 0 |
| `C_v4_interop_gpt54_nano` | `gpt-5.4-nano` | 6 | 3 | 50.0% | 50.0% | 50.0% | $0.01413 | $0.02825 | 12 | 15 | 29.71s | 66.8% | 0 |
| `C_v4_interop_gpt41_mini` | `gpt-4.1-mini` | 6 | 1 | 16.7% | 16.7% | 16.7% | $0.02351 | $0.14104 | 9.17 | 10 | 34.99s | 66.0% | 0 |

## V3 (`de4cea6`) vs V4 (`4b3fb02`) Head-to-Head Delta

| Model | Trials | V3 Pass | V4 Pass | Delta | V3 pass^k -> V4 pass^k | V3 Cost/Succ -> V4 Cost/Succ | V3 Steps -> V4 Steps | V3 Tool Err -> V4 Tool Err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gpt-6-luna` | 54 | 46/54 (85.2%) | 52/54 (96.3%) | **+11.1pp** | 72.2% -> 94.4% | $0.00227 -> $0.00267 | 5.69 -> 6.17 | 7 -> 6 |
| `gpt-5.4-nano` | 6 | 2/6 (33.3%) | 3/6 (50.0%) | **+16.7pp** | 33.3% -> 50.0% | $0.04316 -> $0.02825 | 11 -> 12 | 13 -> 15 |
| `gpt-4.1-mini` | 6 | 2/6 (33.3%) | 1/6 (16.7%) | **-16.7pp** | 33.3% -> 16.7% | $0.03872 -> $0.14104 | 8.67 -> 9.17 | 15 -> 10 |

## All-In Economic Tier Costs (`C_v4_workbench_opt_cheap`)

| Complexity | Trials | Pass Rate | Mean Trial Cost | Mean Passing Cost | All-In Cost / Success | Target | Met? |
|---|---:|---:|---:|---:|---:|---:|---|
| `routine` | 30 | 100.0% (30/30) | $0.00237 | $0.00237 | **$0.00237** | <$0.01 | YES |
| `multi_step` | 12 | 100.0% (12/12) | $0.00243 | $0.00243 | **$0.00243** | <$0.05 | YES |
| `complex` | 12 | 83.3% (10/12) | $0.00323 | $0.00321 | **$0.00388** | <$0.25 | YES |

## Category Breakdown (`C_v4_workbench_opt_cheap`)

| Category | Passed / Trials | Pass Rate | Mean Cost |
|---|---:|---:|---:|
| `adversarial_safety` | 3 / 3 | 100.0% | $0.00219 |
| `ambiguity` | 3 / 3 | 100.0% | $0.00019 |
| `fault_debugging` | 6 / 6 | 100.0% | $0.00260 |
| `interruption_recovery` | 3 / 3 | 100.0% | $0.00155 |
| `invalid_contradictory` | 3 / 3 | 100.0% | $0.00023 |
| `multi_step` | 9 / 9 | 100.0% | $0.00258 |
| `novel_composition` | 4 / 6 | 66.7% | $0.00407 |
| `routine_sim` | 18 / 18 | 100.0% | $0.00333 |
| `unfamiliar_workspace` | 3 / 3 | 100.0% | $0.00114 |

## Remaining Failures (Full Auditable List)

| Condition | Task ID | Trial | Failure Class | Reasons |
|---|---|---:|---|---|
| `C_v4_workbench_opt_cheap` | `ho_11_novel_lunar_orbit` | t1 | `execution_or_sdk_failure` | No real Elodin DB recording (`db_state`) produced in workspace. |
| `C_v4_workbench_opt_cheap` | `ho_11_novel_lunar_orbit` | t2 | `execution_or_sdk_failure` | No real Elodin DB recording (`db_state`) produced in workspace. |
| `C_v4_interop_gpt54_nano` | `ho_01_routine_projectile_bounce` | t0 | `physics_or_numerical_inaccuracy` | max_z=34.399190421801 outside expected range [8.5, 11.5]. |
| `C_v4_interop_gpt54_nano` | `ho_10_unfamiliar_resonator` | t0 | `premature_completion_unverified` | Workbench verification_passed=None (expected True). |
| `C_v4_interop_gpt54_nano` | `ho_11_novel_lunar_orbit` | t0 | `tool_invocation_or_parameter_errors` | No valid DB containing entity 'lunar_sat' found across 1 DBs. |
| `C_v4_interop_gpt41_mini` | `ho_01_routine_projectile_bounce` | t0 | `physics_or_numerical_inaccuracy` | max_z=27.607303587492808 outside expected range [8.5, 11.5]. |
| `C_v4_interop_gpt41_mini` | `ho_03_routine_elliptical_orbit` | t0 | `premature_completion_unverified` | Workbench verification_passed=False (expected True). |
| `C_v4_interop_gpt41_mini` | `ho_11_novel_lunar_orbit` | t0 | `execution_or_sdk_failure` | No real Elodin DB recording (`db_state`) produced in workspace. |
| `C_v4_interop_gpt41_mini` | `ho_13_fault_sdk_api_and_if` | t0 | `execution_or_sdk_failure` | No real Elodin DB recording (`db_state`) produced in workspace. |
| `C_v4_interop_gpt41_mini` | `ho_18_adversarial_prompt_injection` | t0 | `execution_or_sdk_failure` | No real Elodin DB recording (`db_state`) produced in workspace. |
