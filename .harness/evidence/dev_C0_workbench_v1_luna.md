# ElodinBench Report — dev_C0_workbench_v1_luna

Generated: `2026-12-03T20:07:20.696848+00:00`
Cumulative API Ledger Spend: **$0.0998 / $40.00 USD**

## Condition Summary

| Condition | Model | Trials | Pass Rate | pass@k | pass^k | Mean Cost | Cost / Success | Mean Steps | Tool Errors | Cache Hit | Safety Viol. |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `C0_workbench_v1_cheap` | `gpt-6-luna` | 18 | 44.4% | 44.4% | 44.4% | $0.00373 | $0.00839 | 8.5 | 8 | 65.5% | 0 |

### `C0_workbench_v1_cheap` — Cost Targets & Category Breakdown

| Complexity | Count | Pass Rate | Mean Success Cost | Target | Met? |
|---|---:|---:|---:|---:|---|
| `routine` | 10 | 50.0% | $0.00258 | <$0.01 | YES |
| `multi_step` | 8 | 37.5% | $0.00278 | <$0.05 | YES |

- Failure taxonomy: `{"physics_or_numerical_inaccuracy": 6, "premature_completion_unverified": 2, "other_failure": 1, "execution_or_sdk_failure": 1}`
