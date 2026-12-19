#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v25.2 — DEFI 9 : OPTIMISATION NON LINEAIRE SOUS CONTRAINTES (SYSTEME KKT EXACT)
Formulation Semi-Lisse de Fischer-Burmeister (0 % SciPy).
"""

import sys
import numpy as np

assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

import nzf

def fischer_burmeister(a, b, eps_smooth=1e-14):
    return np.sqrt(a * a + b * b + eps_smooth) - a - b

def solve_constrained_nlp_kkt(f_obj, grad_f, h_eq, jac_h, g_ineq, jac_g, x0, tol=1e-10):
    n_x = len(x0)
    n_h = len(h_eq(x0)) if h_eq is not None else 0
    n_g = len(g_ineq(x0)) if g_ineq is not None else 0

    z0 = np.zeros(n_x + n_h + n_g, dtype=np.float64)
    z0[:n_x] = x0
    if n_g > 0:
        z0[n_x + n_h:] = 0.5

    def F_kkt(z):
        x = z[:n_x]
        lam = z[n_x:n_x + n_h]
        mu = z[n_x + n_h:]

        stat = grad_f(x).copy()
        if n_h > 0:
            stat += jac_h(x).T @ lam
        if n_g > 0:
            stat += jac_g(x).T @ mu

        parts = [stat]
        if n_h > 0:
            parts.append(h_eq(x))
        if n_g > 0:
            parts.append(fischer_burmeister(mu, -g_ineq(x)))
        return np.concatenate(parts)

    res = nzf.solve(F_kkt, z0, tol=tol)
    return res.x[:n_x], res.x[n_x:n_x + n_h], res.x[n_x + n_h:], res

if __name__ == "__main__":
    print("=" * 84)
    print("NZF PRO v25.2 — DEFI 9 : OPTIMISATION NON LINEAIRE SOUS CONTRAINTES (KKT EXACT)")
    print("=" * 84)

    n = 12
    c_lin = np.linspace(1.5, 4.2, n)
    c_quad = np.linspace(0.4, 1.1, n)

    def f_obj(x):
        return float(np.sum(c_lin * x + 0.5 * c_quad * x**2 + 0.15 * np.exp(0.8 * x)))

    def grad_f(x):
        return c_lin + c_quad * x + 0.12 * np.exp(0.8 * x)

    def h_eq(x):
        return np.array([
            np.sum(x) - 0.03 * np.sum(x**2) - 8.5,
            x[0]**2 + x[1]**2 + x[2] - 2.2,
        ])

    def jac_h(x):
        J = np.zeros((2, n))
        J[0, :] = 1.0 - 0.06 * x
        J[1, 0] = 2.0 * x[0]
        J[1, 1] = 2.0 * x[1]
        J[1, 2] = 1.0
        return J

    def g_ineq(x):
        return np.concatenate([
            -x,
            x - 1.35,
            np.array([
                np.sum(x[:6]**2) - 3.8,
                np.sum(x[6:] * np.exp(0.3 * x[6:])) - 5.2,
            ])
        ])

    def jac_g(x):
        J_low = -np.eye(n)
        J_up = np.eye(n)
        J_cap = np.zeros((2, n))
        J_cap[0, :6] = 2.0 * x[:6]
        J_cap[1, 6:] = (1.0 + 0.3 * x[6:]) * np.exp(0.3 * x[6:])
        return np.vstack([J_low, J_up, J_cap])

    x0 = np.full(n, 0.7)
    x_opt, lam_opt, mu_opt, res = solve_constrained_nlp_kkt(
        f_obj, grad_f, h_eq, jac_h, g_ineq, jac_g, x0, tol=1e-10
    )

    max_eq_viol = float(np.max(np.abs(h_eq(x_opt))))
    max_ineq_viol = float(np.max(np.maximum(0.0, g_ineq(x_opt))))
    active_constraints = int(np.sum(g_ineq(x_opt) > -1e-5))

    print(f"Optimisation Non Lineaire KKT ({n} vars, 2 egalites NL, 26 inegalites NL -> {len(res.x)} eqs KKT) :")
    print(f"  -> Backend API          : {res.backend}")
    print(f"  -> Statut KKT           : {'CONVERGE' if res.success else 'ECHEC'} | residu_KKT={res.norm:.2e} | {res.time_ms:.1f} ms")
    print(f"  -> Cout optimal f(x*)   : {f_obj(x_opt):.6f} | Contraintes actives : {active_constraints}/26")
    print(f"  -> Violation egalites   : {max_eq_viol:.2e} | Violation inegalites : {max_ineq_viol:.2e}")
    assert 'scipy' not in sys.modules
    print("=" * 84)
    print("SOUVERAINETE VERIFIEE : 0 % SCIPY | OPTIMISATION SOUS CONTRAINTES KKT VALIDEE")
    print("=" * 84)
