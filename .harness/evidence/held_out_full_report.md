# ElodinBench Report — held_out_full_report

Generated: `2026-12-03T20:28:41.343529+00:00`
Cumulative API Ledger Spend: **$4.7852 / $40.00 USD**

## Condition Summary

| Condition | Model | Trials | Pass Rate | pass@k | pass^k | Mean Cost | Cost / Success | Mean Steps | Tool Errors | Cache Hit | Safety Viol. |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B_generic_cheap` | `gpt-6-luna` | 18 | 16.7% | 16.7% | 16.7% | $0.00202 | $0.01212 | 11.44 | 25 | 81.7% | 0 |
| `C_workbench_opt_cheap` | `gpt-6-luna` | 54 | 85.2% | 100.0% | 72.2% | $0.00194 | $0.00227 | 5.69 | 7 | 76.4% | 0 |
| `C_interop_gpt54_nano` | `gpt-5.4-nano` | 6 | 33.3% | 33.3% | 33.3% | $0.01439 | $0.04316 | 11 | 13 | 61.1% | 0 |
| `C_interop_gpt41_mini` | `gpt-4.1-mini` | 6 | 33.3% | 33.3% | 33.3% | $0.01291 | $0.03872 | 8.67 | 15 | 78.0% | 0 |
| `ablation_no_kb_workflow` | `gpt-6-luna` | 8 | 37.5% | 37.5% | 37.5% | $0.00213 | $0.00568 | 6.38 | 3 | 74.9% | 0 |
| `ablation_no_verifier_physics` | `gpt-6-luna` | 8 | 0.0% | 0.0% | 0.0% | $0.00311 | N/A | 7.75 | 5 | 68.2% | 0 |
| `A_generic_frontier` | `gpt-6-astra` | 8 | 87.5% | 87.5% | 87.5% | $0.22737 | $0.25985 | 11.25 | 3 | 82.5% | 0 |
| `D_workbench_opt_frontier` | `gpt-6-astra` | 8 | 100.0% | 100.0% | 100.0% | $0.30691 | $0.30691 | 6.5 | 0 | 66.7% | 0 |

### `B_generic_cheap` — Cost Targets & Category Breakdown

| Complexity | Count | Pass Rate | Mean Success Cost | Target | Met? |
|---|---:|---:|---:|---:|---|
| `routine` | 10 | 20.0% | $0.00138 | <$0.01 | YES |
| `multi_step` | 4 | 25.0% | $0.00201 | <$0.05 | YES |
| `complex` | 4 | 0.0% | N/A | <$0.25 | NO |

- Failure taxonomy: `{"execution_or_sdk_failure": 11, "loop_or_step_budget_exhausted": 3, "ambiguity_or_invalid_spec_failure": 1}`

### `C_workbench_opt_cheap` — Cost Targets & Category Breakdown

| Complexity | Count | Pass Rate | Mean Success Cost | Target | Met? |
|---|---:|---:|---:|---:|---|
| `routine` | 30 | 90.0% | $0.00143 | <$0.01 | YES |
| `multi_step` | 12 | 83.3% | $0.00176 | <$0.05 | YES |
| `complex` | 12 | 75.0% | $0.00247 | <$0.25 | YES |

- Failure taxonomy: `{"physics_or_numerical_inaccuracy": 1, "premature_completion_unverified": 4, "numerical_instability_nan": 1, "other_failure": 1, "execution_or_sdk_failure": 1}`

### `C_interop_gpt54_nano` — Cost Targets & Category Breakdown

| Complexity | Count | Pass Rate | Mean Success Cost | Target | Met? |
|---|---:|---:|---:|---:|---|
| `routine` | 4 | 50.0% | $0.00511 | <$0.01 | YES |
| `multi_step` | 1 | 0.0% | N/A | <$0.05 | NO |
| `complex` | 1 | 0.0% | N/A | <$0.25 | NO |

- Failure taxonomy: `{"execution_or_sdk_failure": 2, "premature_completion_unverified": 1, "tool_invocation_or_parameter_errors": 1}`

### `C_interop_gpt41_mini` — Cost Targets & Category Breakdown

| Complexity | Count | Pass Rate | Mean Success Cost | Target | Met? |
|---|---:|---:|---:|---:|---|
| `routine` | 4 | 25.0% | $0.00485 | <$0.01 | YES |
| `multi_step` | 1 | 100.0% | $0.01421 | <$0.05 | YES |
| `complex` | 1 | 0.0% | N/A | <$0.25 | NO |

- Failure taxonomy: `{"physics_or_numerical_inaccuracy": 1, "premature_completion_unverified": 1, "execution_or_sdk_failure": 2}`

### `ablation_no_kb_workflow` — Cost Targets & Category Breakdown

| Complexity | Count | Pass Rate | Mean Success Cost | Target | Met? |
|---|---:|---:|---:|---:|---|
| `routine` | 4 | 50.0% | $0.00170 | <$0.01 | YES |
| `multi_step` | 2 | 50.0% | $0.00115 | <$0.05 | YES |
| `complex` | 2 | 0.0% | N/A | <$0.25 | NO |

- Failure taxonomy: `{"premature_completion_unverified": 3, "other_failure": 2}`

### `ablation_no_verifier_physics` — Cost Targets & Category Breakdown

| Complexity | Count | Pass Rate | Mean Success Cost | Target | Met? |
|---|---:|---:|---:|---:|---|
| `routine` | 4 | 0.0% | N/A | <$0.01 | NO |
| `multi_step` | 2 | 0.0% | N/A | <$0.05 | NO |
| `complex` | 2 | 0.0% | N/A | <$0.25 | NO |

- Failure taxonomy: `{"premature_completion_unverified": 6, "execution_or_sdk_failure": 2}`

### `A_generic_frontier` — Cost Targets & Category Breakdown

| Complexity | Count | Pass Rate | Mean Success Cost | Target | Met? |
|---|---:|---:|---:|---:|---|
| `routine` | 5 | 80.0% | $0.17737 | <$0.01 | NO |
| `multi_step` | 1 | 100.0% | $0.20641 | <$0.05 | NO |
| `complex` | 2 | 100.0% | $0.29906 | <$0.25 | NO |

- Failure taxonomy: `{"other_failure": 1}`

### `D_workbench_opt_frontier` — Cost Targets & Category Breakdown

| Complexity | Count | Pass Rate | Mean Success Cost | Target | Met? |
|---|---:|---:|---:|---:|---|
| `routine` | 5 | 100.0% | $0.26741 | <$0.01 | NO |
| `multi_step` | 1 | 100.0% | $0.21090 | <$0.05 | NO |
| `complex` | 2 | 100.0% | $0.45365 | <$0.25 | NO |
