# ElodinBench Report — dev_C1_workbench_v2_luna

Generated: `2026-12-03T20:12:17.030515+00:00`
Cumulative API Ledger Spend: **$0.1375 / $40.00 USD**

## Condition Summary

| Condition | Model | Trials | Pass Rate | pass@k | pass^k | Mean Cost | Cost / Success | Mean Steps | Tool Errors | Cache Hit | Safety Viol. |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `C1_workbench_v2_cheap` | `gpt-6-luna` | 18 | 88.9% | 88.9% | 88.9% | $0.00203 | $0.00228 | 5.28 | 3 | 71.7% | 0 |

### `C1_workbench_v2_cheap` — Cost Targets & Category Breakdown

| Complexity | Count | Pass Rate | Mean Success Cost | Target | Met? |
|---|---:|---:|---:|---:|---|
| `routine` | 10 | 80.0% | $0.00130 | <$0.01 | YES |
| `multi_step` | 8 | 100.0% | $0.00242 | <$0.05 | YES |

- Failure taxonomy: `{"premature_completion_unverified": 2}`
