# ChatGPT Web MCP Campaigns ($0.00 API Spend)

Using `./launch_chatgpt_bridge.sh`, ChatGPT Web Chat Mode (`chatgpt.com`) can drive local Elodin Foundry tools directly on your own machine with zero OpenAI API billing and zero cloud hosting. Each session generates a fresh random 192-bit token over an ephemeral tunnel that shuts down on `Ctrl+C`.

Below are two complete multi-turn aerospace campaigns executed live through the local MCP bridge.

## Campaign 1: Project SELENE-6DoF (Lunar Powered Descent)

Six iterative turns across 117 real local Elodin v0.21.1 runs, 13 reversible checkpoints, 22 SHA-256 verification contracts, and a native 119.8 FPS Apple Metal 3D render:

- Turn 1 built a variable-mass 6DoF lunar lander with a Joseph-form altitude Kalman filter (7/7 checks passed, 7.01x RMSE reduction, 0.768 m/s touchdown, 571.74 kg propellant remaining).
- Turn 2 added noisy Doppler lateral Kalman filters and 80 ms exponential engine lag (12/12 checks passed, quantifying the fidelity delta at +51.38 g fuel).
- Turn 3 ran a 40-flight AlphaEvolve 5D optimization loop locally, reducing touchdown speed to 0.713 m/s and identifying `KD_Z` (-0.80) and `FLARE_ALT` (-0.72) as the dominant sensitivities via Spearman rank correlation.
- Turn 4 ran a 16-trial 3-sigma Monte Carlo sweep and surfaced a real GNC defect: an overconfident initial covariance `P0 = diag([4, 4])` dropped altitude estimator acceptance to 56.25% under +/-45 m initial altitude dispersion.
- Turn 5 fixed tick-0 filter initialization (recovering 48/48 = 100% estimator acceptance with dispersed PRNG seeds), then injected a severe compound fault (-20% thrust, 140 ms lag, 2x sensor noise, -33 m/s hot entry) that crashed the pre-redesign build at 9.355 m/s. A single unified controller brought both nominal (0.716 m/s) and compound-fault (0.719 m/s, 92.3% impact reduction) landings inside limits.
- Turn 6 ran a final 16-trial dispersed Monte Carlo campaign (16/16 SHA-256 contracts passed, 0.724 +/- 0.034 m/s, P95 0.769 m/s), verified Auto-Ontology `strict_estimate_only=True`, and rendered a 119.8 FPS native Apple Metal 3D capture.

![Project SELENE-6DoF Native Apple Metal 3D Render (119.8 FPS)](media/native_metal_3d_selene_119fps.png)

## Campaign 2: LEO Tumbling-Target Rendezvous and Dual-Channel HCW Safety Ellipse

Five informal, human-paced engineering turns building a 500 km J2-perturbed 6DoF orbital servicing simulation (an 800 kg asymmetric tumbling derelict satellite doing Dzhanibekov wobble plus a 350 kg chaser approaching from 150 m outside a 15 m keep-out sphere):

| Stage | Nominal Delta-v | 2x Noise Delta-v | Compound-Fault Abort Lag | Compound-Fault Min Range | Outcome |
|---|---:|---:|---:|---:|---|
| Turn 2: Forced circular inspection | 5.660 m/s | 8.812 m/s (+55.7%) | Untested | Untested | Baseline |
| Turn 3-4: Tuned circular inspection | 3.010 m/s | 3.010 m/s (~0%) | 79.80 s | 13.906 m (-1.094 m breach) | FAIL (226 breach samples) |
| Turn 5: Dual-channel HCW ellipse | 1.763 m/s (-68.9%) | 1.781 m/s (+1.01%) | 0.90 s | 38.667 m (+23.67 m margin) | PASS (12/12 contracts, 114/114 checks) |

During Turn 4 fault testing (30 s LiDAR blackout + 40% thrust degradation + 1.9 m/s hot closing speed), the tuned single-channel controller penetrated the 15 m keep-out sphere for 11.3 seconds. ChatGPT autonomously ran a 2x2 factorial ablation proving the slow economy observer bandwidth (not the command smoother) delayed abort triggering by 75 seconds.

In Turn 5, it separated nominal tracking (`alpha=0.004, beta=7e-6`) from an independent fast safety monitor (`alpha=0.080, beta=0.003` + 0.5 s measurement-age watchdog + non-resetting latched abort) on a natural 25 m x 50 m Hill-Clohessy-Wiltshire ellipse over 142,001 ticks (118.3 minutes, nonlinear J2 dynamics). All 12 final contracts (4 deterministic + 4 dispersed nominal MC + 4 dispersed compound-fault MC, 1,704,012 total recorded samples) passed 114/114 independent checks with zero keep-out violations, and rendered at 119.7 FPS in native Elodin Editor.

![LEO Dual-Channel HCW Safety Ellipse Native Apple Metal 3D Render (119.7 FPS)](media/native_metal_3d_leo_hcw_119fps.png)
