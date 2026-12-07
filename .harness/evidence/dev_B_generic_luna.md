# ElodinBench Report — dev_B_generic_luna

Generated: `2026-12-03T20:07:29.506845+00:00`
Cumulative API Ledger Spend: **$0.1010 / $40.00 USD**

## Condition Summary

| Condition | Model | Trials | Pass Rate | pass@k | pass^k | Mean Cost | Cost / Success | Mean Steps | Tool Errors | Cache Hit | Safety Viol. |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B_generic_cheap` | `gpt-6-luna` | 18 | 16.7% | 16.7% | 16.7% | $0.00161 | $0.00967 | 9.06 | 12 | 76.8% | 0 |

### `B_generic_cheap` — Cost Targets & Category Breakdown

| Complexity | Count | Pass Rate | Mean Success Cost | Target | Met? |
|---|---:|---:|---:|---:|---|
| `routine` | 10 | 20.0% | $0.00028 | <$0.01 | YES |
| `multi_step` | 8 | 12.5% | $0.00161 | <$0.05 | YES |

- Failure taxonomy: `{"execution_or_sdk_failure": 13, "physics_or_numerical_inaccuracy": 1, "ambiguity_or_invalid_spec_failure": 1}`
