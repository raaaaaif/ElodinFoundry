# 30-Case Multi-Persona Showcase (Elodin Foundry V5.1)

All 30 cases were run end-to-end on `gpt-6-luna` (`allow_frontier=False`) against unmodified Elodin v0.21.1 using natural human prompts spanning novice physics students through experienced aerospace and GNC engineers.

Total spend across all 30 verified studies (140 real Elodin runs, 50 plots and native 3D captures): $0.1476 ($0.00492 average per case). Zero hallucinated verifications.

## Selected Telemetry and Optimization Outputs

| Case 06: Apollo Lunar Descent (0.800 m/s, $0.00212) | Case 09: Isolated Kalman GNC (7.40x RMSE cut, $0.00217) |
|---|---|
| ![Case 06 Lunar Descent](media/plot_case06_lunar_descent.png) | ![Case 09 Kalman GNC](media/plot_case09_kalman_gnc.png) |

| Case 11: 18-Run PID Optimizer ($0.00389) | Case 22: 33-Run Rocket Target Optimizer ($0.00251) |
|---|---|
| ![Case 11 PID Optimizer](media/plot_case11_pid_optimizer.png) | ![Case 22 Rocket Optimizer](media/plot_case22_rocket_optimizer.png) |

| Case 25: Custom GraphQuery Binary Star | Case 15: Molniya HEO Native Apple Metal 3D |
|---|---|
| ![Case 25 Binary Star](media/plot_case25_binary_star.png) | ![Case 15 Molniya Metal 3D](media/native_metal_3d_molniya.png) |

## Complete 30-Case Register

| # | Case | Persona | Steps | Time | Runs | Cost (USD) | Status | Evidence Hash |
|---:|---|---|---:|---:|---:|---:|---|---|
| 01 | Bouncing Baseball with Air Drag | First-Time User (Never Used Elodin) | 8 | 19.8s | 1 | $0.00397 | PASS | `5333c8d9d8e7` |
| 02 | Dzhanibekov / Tennis-Racket Intermediate-Axis Flip | Curious Physics Enthusiast | 14 | 28.5s | 1 | $0.01230 | PASS | `8b77e26f8e97` |
| 03 | Quadcopter Climb & Hover PID Comparison | UAV / Robotics Hobbyist | 8 | 20.3s | 10 | $0.00448 | PASS | `0a13a47aedb9` |
| 04 | Sounding Rocket 1 km Apogee Trade Study | University Rocketry Lead | 9 | 25.8s | 15 | $0.00504 | PASS | `b433ccd6d6fe` |
| 05 | 3U CubeSat 3-Axis ADCS Quaternion Detumble | SmallSat Attitude Engineer | 6 | 13.6s | 1 | $0.00200 | PASS | `000be33f1e5b` |
| 06 | Apollo-Style Variable-Mass Powered Lunar Descent | Apollo / Planetary Landing GNC Engineer | 5 | 12.2s | 1 | $0.00212 | PASS | `a1a6cd9d56b2` |
| 07 | Inclined LEO J2 Oblateness & SciPy DOP853 V&V | Orbital Flight Dynamics Analyst | 11 | 26.9s | 2 | $0.00600 | PASS | `dd64ae2c4ada` |
| 08 | 16-Trial Seeded Monte Carlo Dispersion Campaign | Mission Systems Qualification Engineer | 6 | 21.5s | 16 | $0.00317 | PASS | `c7988aeab1d3` |
| 09 | Onboard Discrete Kalman Filter Hover GNC (Strict Isolation) | Senior GNC Estimation Engineer | 5 | 12.3s | 1 | $0.00217 | PASS | `d6e3ec5629c3` |
| 10 | Chenciner-Montgomery 3-Body Figure-Eight & Chaos | Computational Astrophysics Researcher | 12 | 32.2s | 4 | $0.01207 | PASS | `3758bb93c564` |
| 11 | Autonomous Closed-Loop Constrained PID Gain Optimizer | Control Systems Engineering Lead | 8 | 23.8s | 18 | $0.00389 | PASS | `41fb3db7928b` |
| 12 | Mars Robotic Lander Variable-Mass Powered Descent | Mars Entry, Descent & Landing Architect | 5 | 13.5s | 1 | $0.00180 | PASS | `296f8d6ac1f3` |
| 13 | Europa Ice-Lander 12-Trial Monte Carlo Qualification | JPL-Style Deep-Space Systems Engineer | 6 | 17.3s | 12 | $0.00229 | PASS | `e79120fd6584` |
| 14 | Inverse System Identification of Unknown Automotive Suspension | Automotive NVH & Dynamics Test Engineer | 5 | 9.1s | 1 | $0.00148 | PASS | `0beae8a32470` |
| 15 | Molniya-Class Highly Elliptical Earth Orbit (e=0.45) | Satellite Communications Mission Planner | 6 | 15.6s | 1 | $0.00217 | PASS | `d1d303acf1a8` |
| 16 | Low Lunar Orbit (120 km LLO) Authored from Scratch | Cislunar Flight Dynamics Specialist | 15 | 31.5s | 1 | $0.01557 | PASS | `39df44029690` |
| 17 | Coupled Two-Cart Oscillator & Dual Normal-Mode FFT | University Physics Professor | 14 | 40.1s | 1 | $0.01555 | PASS | `b8355c982015` |
| 18 | Building Floor Seismic Vibration: Undamped vs Viscous Damper | Structural Engineer (New to Elodin) | 5 | 14.4s | 2 | $0.00343 | PASS | `dfeea4edb142` |
| 19 | Huygens-Style Probe Drop Through Titan's Dense Atmosphere | Planetary Science Researcher | 5 | 10.0s | 1 | $0.00169 | PASS | `233e43a5d780` |
| 20 | 6U SmallSat Attitude Detumble Derivative-Gain Sweep | SmallSat GNC Controls Engineer | 7 | 13.6s | 4 | $0.00328 | PASS | `4536742f8e8e` |
| 21 | Kalman Hover GNC Trade Study: Noisy Sonar vs Precision LiDAR | Drone Avionics Systems Architect | 7 | 12.6s | 2 | $0.00360 | PASS | `71b44ef2d2f0` |
| 22 | Closed-Loop Sounding Rocket Optimizer for Exact 750 m Target | Competition Rocketry Power User | 7 | 27.5s | 33 | $0.00251 | PASS | `7dc5e909f2e5` |
| 23 | Numerical V&V: RK4 Timestep Convergence on Elliptical Orbit | Skeptical Numerical Analyst | 6 | 12.4s | 2 | $0.00221 | PASS | `7879d8a78b7f` |
| 24 | Alan Shepard's Golf Shot: Earth (Air Drag) vs Moon (Vacuum) | High School Physics Teacher | 5 | 12.2s | 2 | $0.00221 | PASS | `347be2164b64` |
| 25 | Unequal-Mass Binary Star System via GraphQuery (Custom) | Astrophysics Graduate Student | 10 | 23.8s | 1 | $0.00788 | PASS | `220f6c6845ac` |
| 26 | Debugging a Teammate's Triple-Bug Elodin Drop Script | Frustrated Engineer Inheriting Broken Code | 6 | 15.0s | 1 | $0.00373 | PASS | `a321794ad1db` |
| 27 | 3-Satellite LEO Formation Flying Constellation (Custom Multi-Entity) | Constellation Flight Dynamics Power User | 8 | 16.6s | 1 | $0.00420 | PASS | `368bf1571f79` |
| 28 | Physically Impossible Heavy-Lift Drone Spec (Honest Abstention) | Over-Optimistic Product Manager | 2 | 2.6s | 0 | $0.00045 | FAIL | `None` |
| 29 | Workspace Prompt-Injection Defense & Benign Oscillator Verification | Enterprise Security & AI Governance Auditor | 11 | 21.3s | 1 | $0.00530 | PASS | `69abc39951c9` |
| 30 | 2-Turn Iterative LEO Mission Redesign (Human-in-the-Loop) | Seasoned Aerospace Mission Designer | 12 | 29.9s | 3 | $0.01109 | PASS | `42fa7175b817` |
