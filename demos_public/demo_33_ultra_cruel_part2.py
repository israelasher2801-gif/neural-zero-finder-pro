#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v25.2.0 — BATTERIE ULTRA-CRUELLE PART II (4 TORTURES AVANCEES)
Cible : Convection extreme Pe=10^5, Zone grise routage n=350, Pieges oscillatoires, DAE contraint.
"""

import sys
import time
import warnings
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

import nzf

# ==============================================================================
# TORTURE 9 : PIEGE OSCILLATOIRE HAUTE FREQUENCE + BARRIERE EXPONENTIELLE
# ==============================================================================
def test_torture_9():
    def F(x):
        return np.array([
            np.sin(25.0 * x[0]) + 1.8 * x[0] - 1.2,
            np.cos(20.0 * x[1]) + 1.5 * x[1] + 0.4 * x[0] - 0.8,
            np.exp(np.clip(18.0 * (x[2] - 0.7), -30, 30)) + 0.5 * np.sin(15.0 * x[2]) - 4.0,
        ])
    x0 = np.array([-1.5, 1.8, -0.5])
    res = nzf.solve(F, x0, tol=1e-9)
    return "09. Piege Oscillatoire sin(25x)+Exp (3v)", F, x0, res

# ==============================================================================
# TORTURE 10 : CONVECTION EXTREME PECLET = 10^5 SUR GRILLE CREUSE (solve_sparse)
# ==============================================================================
def test_torture_10():
    n = 500
    indptr = [0]
    indices = []
    for i in range(n):
        cols = [c for c in (i - 1, i, i + 1) if 0 <= c < n]
        indices.extend(cols)
        indptr.append(len(indices))
    sparsity = (np.array(indptr, dtype=np.int32), np.array(indices, dtype=np.int32))

    # Diffusion minuscule (1e-4) vs Convection enorme (10.0) -> Pe = 10^5
    nu = 1e-4
    vel = 10.0
    h = 1.0 / (n - 1)

    def F_adv_diff(u):
        r = np.zeros(n)
        diff = nu * (2.0 * u[1:-1] - u[:-2] - u[2:]) / (h * h)
        # Convection upwind conservative + reaction cubique non lineaire
        conv = vel * (u[1:-1] - u[:-2]) / h
        r[1:-1] = diff + conv + 2.0 * (u[1:-1] ** 3) - 1.5
        r[0] = u[0] - 0.0
        r[-1] = u[-1] - 1.0
        return r

    x0 = np.linspace(0.0, 1.0, n)
    res = nzf.solve_sparse(F_adv_diff, x0, sparsity=sparsity, tol=1e-9, max_iter=35)
    return "10. Convection Extreme Pe=10^5 CSR (500v)", F_adv_diff, x0, res

# ==============================================================================
# TORTURE 11 : SYSTEME DAE CONTRAINT (PENDULE EN COORDONNEES CARTESIENNES)
# ==============================================================================
def test_torture_11():
    # Vrai systeme DAE M * dz/dt = f(z, t) avec M = diag(1, 1, 1, 1, 0) (contrainte algebrique stricte x^2+y^2-1=0)
    g = 9.81
    def rhs_pendulum(z, t):
        x, y, vx, vy, lam = z
        return np.array([
            vx,
            vy,
            -lam * x,
            -lam * y - g,
            x * x + y * y - 1.0,
        ])

    th0 = -np.pi / 4.0
    z0 = np.array([np.cos(th0), np.sin(th0), 0.0, 0.0, -g * np.sin(th0)])
    t0 = time.perf_counter()
    try:
        out = nzf.integrate_dae(
            rhs_pendulum, z0, t_span=(0.0, 1.5), dt_init=5e-3, dt_max=2e-2, tol=1e-10,
            mass_diag=[1.0, 1.0, 1.0, 1.0, 0.0]
        )
        xf, yf = out["u"][-1, 0], out["u"][-1, 1]
        drift_radius = abs(float(xf * xf + yf * yf - 1.0))
        ok = drift_radius < 1e-4
    except Exception:
        drift_radius, ok = float("inf"), False
    ms = (time.perf_counter() - t0) * 1000.0
    return "11. DAE Pendule Cartesien Contraint (5v)", ok, drift_radius, ms

# ==============================================================================
# TORTURE 12 : ZONE GRISE DE ROUTAGE n = 350 MATRICE PLEINE MAL CONDITIONNEE
# ==============================================================================
def test_torture_12():
    n = 350
    rng = np.random.default_rng(350)
    # Matrice pleine non creuse avec conditionnement ~ 10^8
    U, _ = np.linalg.qr(rng.standard_normal((n, n)))
    V, _ = np.linalg.qr(rng.standard_normal((n, n)))
    s_vals = np.geomspace(1e4, 1e-4, n)
    A = (U * s_vals) @ V.T
    x_true = np.sin(np.linspace(0.0, 6.0, n))
    b = A @ x_true + 0.5 * (x_true ** 3)

    def F_dense_350(x):
        return A @ x + 0.5 * (x ** 3) - b

    x0 = np.zeros(n)
    res = nzf.solve(F_dense_350, x0, tol=1e-8)
    return "12. Zone Grise Dense Pleine n=350 (kappa=10^8)", F_dense_350, x0, res

if __name__ == "__main__":
    print("=" * 98)
    print("NZF PRO v25.2.0 — BATTERIE ULTRA-CRUELLE PART II (4 TORTURES AVANCEES)")
    print("=" * 98)

    t9_name, F9, x09, r9 = test_torture_9()
    t10_name, F10, x010, r10 = test_torture_10()
    t11_name, ok11, err11, ms11 = test_torture_11()
    t12_name, F12, x012, r12 = test_torture_12()

    import scipy.optimize

    score_nzf = 0
    score_sp = 0

    for name, F, x0, res_n in [(t9_name, F9, x09, r9), (t10_name, F10, x010, r10), (t12_name, F12, x012, r12)]:
        try:
            sp = scipy.optimize.root(F, x0, method="hybr" if len(x0) <= 350 else "krylov", tol=1e-8)
            norm_s = float(np.linalg.norm(F(sp.x)))
            ok_s = bool(np.isfinite(norm_s) and norm_s < 1e-7)
        except Exception:
            norm_s, ok_s = float("inf"), False

        if res_n.success: score_nzf += 1
        if ok_s: score_sp += 1
        print(f"  {name:45s} | SciPy: {'OK' if ok_s else 'ECHEC':5s} ({norm_s:.1e}) | NZF: {'CONVERGE' if res_n.success else 'ECHEC':8s} ({res_n.norm:.1e}, {res_n.time_ms:6.1f}ms)")

    if ok11: score_nzf += 1
    print(f"  {t11_name:45s} | SciPy: N/A (root)    | NZF: {'CONVERGE' if ok11 else 'ECHEC':8s} (derive={err11:.1e}, {ms11:6.1f}ms)")

    print("-" * 98)
    print(f"  SCORE PART II                                 | SciPy: {score_sp}/3 comparables | NZF PRO v25.2.0: {score_nzf}/4")
    print("=" * 98)
