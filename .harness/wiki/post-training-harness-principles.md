# Post-Training & Test-Time Harness Engineering Principles (V3 -> V4)

Synthesized from current agent optimization research (RLVR, Agent-RLVR, GEPA, AWM, Test-Time Harness Evolution / HarnessFlow, CMU `2607.08938`) and empirical failure traces from ElodinBench V3 (`de4cea6`, 188 trials).

## 1. Empirical V3 Failure Diagnosis (`held_out_full_report.json`)
- **`C_workbench_opt_cheap` (`gpt-6-luna`, 46/54 = 85.2%, `pass^3` = 72.2%)**:
  1. **4/8 failures (`premature_completion_unverified`)** (`ho_02` t0, `ho_12` t0, `ho_13` t0 & t2): Agent ran `verify_contract`, received `passed=False`, and STILL terminated with `status="completed"` because `engine.py` only gated `ctx.last_verification is None`, not `passed is False`!
  2. **2/8 failures (`ho_11_novel_lunar_orbit`)**: Novel custom physics written from scratch failed JAX tracing or entity-naming alignment during `sim_run` because `sim_validate` only checked AST + `sim.py components` (ECS graph only — never traced JAX/Cranelift step execution!).
  3. **2/8 failures (`ho_01` t2, `ho_02` t1)**: Single-trial numerical parameter transcription slips (`v0`, `k`, `x0`) went unnoticed because `sim_run` did not echo parsed module constants alongside telemetry summary.
- **Multi-Model Interop (`gpt-5.4-nano` 2/6, `gpt-4.1-mini` 2/6)**:
  - Both models got **perfect orbital physics** on `ho_03` (`e = 0.150000`, energy drift `6.5e-13%`) yet failed solely due to `premature_completion_unverified`!
  - `gpt-4.1-mini` hit 11 tool parameter validation errors on `ho_01` and `gpt-5.4-nano` hit 4–5 tool errors on `ho_11`/`ho_13` from brittle nested-argument mismatches and cryptic raw Rust/JAX errors.

## 2. Actionable Post-Training Principles Compiled Into V4 Software (Zero Weight Fine-Tuning)
1. **Guidance-Augmented RLVR (Verifier-in-the-Loop Self-Repair)**:
   - Programmatic physics verifiers provide zero-reward-hacking ground truth. When `verify_contract` returns `passed=False`, inject a structured deterministic repair prompt listing exact failed checks (`observed` vs `expected` + `detail`) and force bounded self-repair (`<= 2` attempts) before exit, while explicitly forbidding tolerance weakening.
2. **Search Compression via Fast Pre-Flight Dry Execution (`2-tick JAX/Cranelift trace`)**:
   - Compressing search into pass@1 requires catching compilation/tracing errors at creation time rather than mid-experiment. For custom (`write_file` / `patch_replace`) simulations, run a fast 2-tick dry trace (with temporary DB in `/tmp` cleaned immediately) and translate raw JAX/Rust tracebacks through a deterministic `diagnose_elodin_error()` rule engine into exact 1-line fixes.
3. **Grounded Observation Echo (`AST Constants Echo`)**:
   - Small models occasionally mis-transcribe scalar constants into generated Python. Extracting top-level scalar/vector constants (`MASS`, `V0`, `K`, `C`, `MU`, `TARGET_ALT`, `DT`, `MAX_TICKS`, etc.) via AST and echoing them in `sim_create_or_edit` and `sim_run` responses gives immediate self-check grounding at ~25 tokens cost.
4. **Model-Agnostic Ergonomic Schema Normalization**:
   - Normalize harmless parameter aliases in tool handlers (`run_id` fallback to latest run if obvious, `verify_contract` forgiving check normalization for common aliases like `max_error`/`tolerance`/`expected`/`upper`/`lower`/`entity_name`, `sim_create_or_edit` accepting `code` alias for `content` if coerced in pre-validation) so weaker tool-callers (`gpt-5.4-nano`, `gpt-4.1-mini`, Ollama Qwen/Llama) stop burning turns on schema nits.
5. **Deterministic Scientific Primitives Over Prompt Bloat**:
   - Move hard math out of LLM reasoning into verified deterministic routines: seeded **Monte Carlo dispersion sampling** (Gaussian/Uniform/LogNormal + mean/std/P95/CEP/pass-rate/Spearman sensitivity) in `sim_sweep`, **step-response / settling-time / overshoot**, **estimation error RMSE reduction** (for Kalman/observer loops), and **angular momentum + rotational energy** diagnostics in `physics_analyze` & `verifier.py`.
