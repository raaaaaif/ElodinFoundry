---
id: "04_db_eql_and_analysis"
title: "Elodin-DB Inspection, EQL Queries, Parquet Export & DuckDB Analysis"
elodin_version: "0.21.1"
tags: ["elodin-db", "eql", "sql", "duckdb", "parquet", "export", "query", "info", "list-components", "mono-us"]
summary: "Offline elodin-db info/query/export commands, EQL syntax, DuckDB table naming, and bounded telemetry analysis."
---

# Elodin-DB, EQL & Offline Analysis

All `elodin-db` inspection, query, and export commands work **directly offline on a DB directory** — no running database server is required.

## Core `elodin-db` Commands (v0.21.1)

```bash
# 1. Inspect database metadata, time step, and recording state
elodin-db info ./sim_db

# 2. List all component names (-l adds first/last timestamp & sample counts)
elodin-db list-components ./sim_db
elodin-db list-components -l ./sim_db

# 3. Bounded EQL query (CSV or table, flattened scalar columns, time in seconds)
elodin-db query --eql "ball.world_pos" --limit 20 --flatten -f csv --time-format seconds ./sim_db

# Tail query: last 10 rows (negative offset counts from end; also accepts durations like -2.5s)
elodin-db query --eql "ball.world_pos" --offset -10 --limit 10 --flatten -f csv ./sim_db

# 4. Raw SQL query directly via elodin-db (DataFusion)
elodin-db query --sql "SELECT time, ball_world_pos FROM ball_world_pos LIMIT 10" -f csv ./sim_db

# 5. Export full DB to flattened Parquet with integer microsecond timestamps
elodin-db export --format parquet --flatten --mono-us -o ./exported_parquet ./sim_db
```

### Useful `elodin-db export` Flags

| Flag | Effect |
|------|--------|
| `--format parquet \| csv \| arrow-ipc \| mcap` | Output format (default `parquet`; `mcap` for Foxglove) |
| `--flatten` | Splits vector columns into scalar columns using `element_names` (e.g., `.q0..q3,.x,.y,.z`) |
| `--mono-us` / `--mono-ns` | Replaces `Timestamp(Microsecond)` `time` with `Int64` `time_us` / `time_ns` |
| `--pattern "sat.*"` | Glob filter to export only matching components |
| `--join` | Joins components sharing a prefix (`sat.*`) on time into one file per entity |
| `--include-private` | Includes components marked `metadata={"private": "true"}` |

## EQL (Elodin Query Language) Syntax

- **Component reference**: `entity.component` (e.g., `sat.world_pos`, `drone.world_vel`).
- **0-based element indexing** or named elements:
  - `ball.world_pos[4]`, `ball.world_pos[5]`, `ball.world_pos[6]` (or `ball.world_pos.x`, `.y`, `.z`)
  - `ball.world_pos[0..3]` are quaternion components `q0, q1, q2, q3` (`[qx, qy, qz, qw]`)
  - `ball.world_vel[0..2]` are angular `ωx, ωy, ωz`; `[3..5]` are linear `vx, vy, vz`
- **Tuple & math expressions**:
  - `"(ball.world_pos[4], ball.world_pos[5], ball.world_pos[6])"`
  - `"(ball.world_vel[3], ball.world_vel[4], ball.world_vel[5]).norm()"`
  - Built-in math: `sqrt()`, `abs()`, `sign()`, `degrees()`, `arccos()`, `clip(min, max)`, `atan2(x)`, `norm()`.
- Pass `-v` to `elodin-db query --eql ...` to print the generated SQL on stderr.

## SQL & DuckDB Table Naming

- Inside `elodin-db query --sql` (and `elodin.db.Client.sql`), every dot in `entity.component` becomes an underscore:
  - `rocket.world_pos` -> table `rocket_world_pos`
  - `drone.imu.accel` -> table `drone_imu_accel`
  - Helper in Python: `elodin.db.sql_table_name("drone.imu.accel")` -> `"drone_imu_accel"`.
- When analyzing exported `--format parquet --flatten --mono-us` files in DuckDB or PyArrow:
  - Each component exports to `<out_dir>/<entity>.<component>.parquet`.
  - Columns are `time_us` (`Int64`) plus flattened columns named `<entity>.<component>.<elem>` (e.g., `"sat.world_pos.x"` — quote dotted column names in DuckDB SQL!).
  - Convert elapsed seconds via `(time_us - MIN(time_us) OVER ()) * 1e-6`.

```python
import duckdb

con = duckdb.connect()
row = con.execute("""
    SELECT
        COUNT(*) AS n_rows,
        MIN("sat.world_pos.z") AS min_z,
        MAX("sat.world_pos.z") AS max_z,
        (MAX(time_us) - MIN(time_us)) * 1e-6 AS duration_s
    FROM read_parquet('exported_parquet/sat.world_pos.parquet')
""").fetchone()
```

## Context-Efficient Inspection Protocol (Avoid Token Bloat)

1. **Schema first**: run `elodin-db info` and `elodin-db list-components -l` to discover exact entity names, component names, and row counts.
2. **Never dump full time series into LLM context**: keep EQL previews bounded (`--limit 10` to `30`, or `--offset -10` for final state).
3. **Compute aggregates in code**: export to `--format parquet --flatten --mono-us` and compute min/max/RMSE/energy/FFT/checks in NumPy/DuckDB/SciPy, returning only concise numerical summaries.
4. **Watch for sparse recording**: Elodin's default `Recording.on_change()` only writes rows when bytes change. Constant components (e.g., `inertia` or an unactuated axis) will have `1` row; align on `time_us` or use `record_every_tick="true"` if dense rows are required.
5. **Sparse DB disk size**: Elodin preallocates 8 GB sparse component files on disk; run `elodin-db compact <db_dir>` after recording stops before archiving or copying DBs.
