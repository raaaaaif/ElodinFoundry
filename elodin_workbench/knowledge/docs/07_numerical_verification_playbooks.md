---
id: "07_numerical_verification_playbooks"
title: "Numerical Verification Playbooks: Conservation, Orbits, Controls, Convergence & SciPy Cross-Check"
elodin_version: "0.21.1"
tags: ["verification", "finiteness", "energy", "kepler", "orbital", "step_response", "convergence", "scipy", "DOP853", "conservation"]
summary: "Finiteness, quaternion norm, energy/momentum conservation, Kepler/ballistic/control checks, dt-halving, and SciPy DOP853."
---

# Numerical Verification Playbooks

Never accept a simulation solely because `exit_code == 0`. Every engineering run must pass domain-appropriate quantitative checks on the recorded Elodin DB telemetry.

## 1. Baseline Integrity Checks (Every Run)

- **Finiteness**: Zero `NaN` or `±Inf` values across all exported numeric columns.
- **Completeness**: Expected `<entity>.world_pos`, `<entity>.world_vel`, and custom telemetry components exist with `row_count >= min_ticks` and strictly non-decreasing `time_us`.
- **Quaternion unit norm**: For every 6DoF body, check `max_t |sqrt(q0² + q1² + q2² + q3²) - 1| < 1e-6`.
- **Determinism / Reproducibility**: Re-running with the same seed and parameters produces identical final state within machine epsilon (`< 1e-12`).

## 2. Conservation Laws (Conservative Systems)

| System | Invariant | Typical Tolerance (RK4, reasonable `dt`) |
|--------|-----------|------------------------------------------|
| Free-fall / ballistic (`Cd = 0`) | `E = 0.5*m*||v||² + m*g*z` | `max |E(t) - E(0)| / max(|E(0)|, 1) < 1e-4` |
| Undamped oscillator (`c = 0`) | `E = 0.5*m*||v||² + 0.5*k*||x||²` | Relative drift `< 1e-4` over 10+ cycles |
| Central-body / N-body gravity | `ε = 0.5*v² - μ/r` and `h = r × v` | Relative `|Δε/ε0| < 1e-5`, `|Δh/h0| < 1e-5` |
| Torque-free rigid body | `L_w = q @ (I_b @ ω_b)` and `T_rot = 0.5*ω_b·(I_b ω_b)` | Relative drift `< 1e-5` (use `Rk4`, NOT `SemiImplicit`) |

## 3. Keplerian Orbital Verification (`μ = G * M_E = 3.986004418e14 m³/s²`)

- **Circular orbit speed**: `v_circ = sqrt(μ / r0)` where `r0 = R_E + h` (`R_E = 6_378_137 m`).
- **Specific orbital elements from state `(r, v)`**:
  - `ε = 0.5 * ||v||² - μ / ||r||`, semi-major axis `a = -μ / (2 * ε)`
  - Orbital period: `T = 2π * sqrt(a³ / μ)` (LEO at 500 km: `T ≈ 5677 s`)
  - Angular momentum `h = r × v`, eccentricity vector `e_vec = (v × h)/μ - r / ||r||`, eccentricity `e = ||e_vec||`
  - Inclination `i = arccos(h_z / ||h||)`
- **Circular orbit checks**: `e < 1e-3`, altitude excursion `max(r) - min(r)` near zero (without J2), and closure error `||r(T) - r(0)||` small.
- **J2 oblateness check** (`J2 = 1.08262668e-3`): secular RAAN precession rate matches `Ω̇ = -1.5 * J2 * (R_E / (a*(1 - e²)))² * n * cos(i)` with `n = 2π / T`.

## 4. Ballistic & Harmonic Analytic Benchmarks

- **Vacuum projectile** (`z0`, `vx0`, `vz0`, gravity `g`):
  - Flight time `t_f = (vz0 + sqrt(vz0² + 2*g*z0)) / g`
  - Horizontal range `R = vx0 * t_f`, apex `z_max = z0 + vz0² / (2*g)`
- **Aerodynamic drag sanity**: Turning on quadratic drag `F_d = -0.5 * ρ * Cd * A * ||v|| * v` must strictly reduce apex and range compared to vacuum, and terminal speed obeys `v_t = sqrt(2*m*g / (ρ*Cd*A))`.
- **Harmonic oscillator** (`m x'' + c x' + k x = 0`):
  - Natural frequency `ω_n = sqrt(k / m)`, damping ratio `ζ = c / (2*sqrt(k*m))`.
  - Underdamped (`0 <= ζ < 1`): `ω_d = ω_n * sqrt(1 - ζ²)`, envelope decays as `exp(-ζ*ω_n*t)`; verify FFT peak matches `f_d = ω_d / (2π)`.

## 5. Closed-Loop Control Step-Response Verification

For altitude hold or attitude slew to setpoint `y_ref` (step size `Δy = |y_ref - y_0|`):
- **Steady-state error**: `e_ss = |y(t_end) - y_ref|` (must meet spec, e.g., `< 1%` of `Δy`).
- **Percent overshoot**: `%OS = 100 * max(0, max(y) - y_ref) / Δy` (for positive step).
- **Rise time (10%->90%)** and **Settling time (2% band)**: last time `|y(t) - y_ref| > 0.02 * Δy`.
- **FFT spectrum**: verify absence of uncommanded high-frequency chattering or limit-cycle oscillation.

## 6. Timestep Halving Convergence (Richardson Check)

1. Run the same physical duration `T` with `dt` (`rate_hz = f`, `max_ticks = N`) and `dt/2` (`rate_hz = 2*f`, `max_ticks = 2*N`).
2. Compare state vectors at matching timestamps `t_k` (e.g., final state or common grid): `e_dt = ||x_dt(T) - x_{dt/2}(T)||`.
3. Optionally add `dt/4` to estimate empirical convergence order `p = log2(||x_dt - x_{dt/2}|| / ||x_{dt/2} - x_{dt/4}||)`: expect `p ≈ 4` for `Rk4`, `p ≈ 2` for `Verlet`/`Rk2`, `p ≈ 1` for `SemiImplicit`.

## 7. Independent SciPy `DOP853` Cross-Check

Cross-check Elodin's integrated trajectory against an independent high-order reference ODE solver:

```python
import numpy as np
from scipy.integrate import solve_ivp

def rhs(t, y):
    pos, vel = y[:3], y[3:]
    r = np.linalg.norm(pos)
    acc = -MU * pos / (r ** 3)  # independent equation of motion
    return np.concatenate([vel, acc])

sol = solve_ivp(rhs, (t_elodin[0], t_elodin[-1]), y0, method="DOP853",
                t_eval=t_elodin, rtol=1e-11, atol=1e-13)
pos_err_max = float(np.max(np.linalg.norm(sol.y[:3].T - pos_elodin, axis=1)))
assert pos_err_max < tol_m, f"SciPy DOP853 mismatch: {pos_err_max:.3e} m"
```
