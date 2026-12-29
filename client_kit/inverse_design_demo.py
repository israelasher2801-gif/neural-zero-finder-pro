"""
NZF-INVERSE v26.0 — Executive Demo: Bifurcation-Safe Fast-Charge Optimization
Finds the maximum safe charging rate p* = [C_rate] for a 10-cell thermal battery stack
subject to exact coupled nonlinear thermal equilibrium F(u, p) = 0 and stability margin sigma_min(J_u) >= 1.50.
"""
import numpy as np
from nzf_inverse_v26 import inverse_design_solve

def battery_thermal_physics(u, p):
    c_rate = p[0]
    n = len(u)
    inv_h2 = (n + 1.0) ** 2
    ul = np.concatenate(([0.0], u[:-1]))
    ur = np.concatenate((u[1:], [0.0]))
    joule_heat = 0.18 * (c_rate ** 2) * np.exp(np.clip(4.2 * u, -30.0, 30.0))
    return -(ul - 2.0 * u + ur) * inv_h2 - joule_heat

def maximize_charging_speed_objective(u, p):
    c_rate = p[0]
    return -c_rate + 0.05 * float(np.max(u))

if __name__ == "__main__":
    print("=== NZF-INVERSE v26.0 — BIFURCATION-SAFE INVERSE DESIGN DEMO ===\n")
    res = inverse_design_solve(
        physics_fn=battery_thermal_physics,
        objective_fn=maximize_charging_speed_objective,
        u0=np.zeros(10),
        p0=np.array([1.20]),
        p_bounds=[(0.5, 2.5)],
        stability_margin=1.50,
        max_iter=35,
    )
    print(f"Optimization Status   : {'CONVERGED' if res.success else 'FAILED'}")
    print(f"Optimal Charge Rate   : C* = {res.x[0]:.4f} C (discovered automatically without runaway)")
    print(f"Peak Cell Temperature : T_max = {np.max(res.u):.4f} (normalized)")
    print(f"Stability Margin      : sigma_min(J_u) = {res.stability_margin:.4f} (target >= 1.50)")
    print(f"Physics Residual      : ||F(u*, p*)||_2 = {res.physics_residual:.2e}")
    print(f"Total Runtime         : {res.runtime_ms:.2f} ms\n")
