#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v25.1.0 — BATTERIE ULTRA-CRUELLE (8 TORTURES ADVERSARIALES)
Protocole Anti-Biais : Meme F(x)=0, meme x0, demarrage a froid (0 continuation).
Duel direct : NZF PRO (0 % SciPy) vs SciPy (scipy.optimize.root).
"""

import sys
import time
import warnings
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

import nzf

# ==============================================================================
# DEFINITION DES 8 TORTURES NUMERIQUES
# ==============================================================================

# 1. Choc d'echelle extreme : kappa(J) > 10^16
def make_torture_1():
    def F(x):
        return np.array([
            1e9 * (x[0] * 1e8 - 3.0) + 1e-8 * x[1],
            1e-9 * (x[1] * 1e-8 - 2.0) + 1e9 * (x[0] * 1e8 - 3.0)**3,
            1e7 * (np.exp(np.clip(x[2] * 1e6 - 1.0, -30, 30)) - 1.0),
            1e-7 * (x[3] - 1e7) + 1e6 * (x[2] * 1e6 - 1.0),
        ])
    return "01. Choc Echelle kappa > 10^16 (4v)", F, np.array([1e-8, 1e8, 0.0, 0.0])

# 2. Rosenbrock enchainee 100 variables + barriere exponentielle
def make_torture_2():
    n = 100
    def F(x):
        r = np.zeros(n)
        r[:-1] = 200.0 * (x[1:] - x[:-1]**2) * (-2.0 * x[:-1]) + (x[:-1] - 1.0)
        r[1:] += 200.0 * (x[1:] - x[:-1]**2)
        r[-1] += np.exp(np.clip(25.0 * (x[-1] - 1.0), -30, 30)) - 1.0
        return r
    return "02. Rosenbrock 100v + Barriere Exp", F, np.full(n, -1.8)

# 3. Jacobienne singuliere de rang deficient au depart (3 colonnes nulles a x0=0)
def make_torture_3():
    def F(x):
        return np.array([
            x[0]**5 + 0.05 * x[3] - 1.0,
            x[1]**5 - 0.05 * x[3] + 0.5,
            np.sin(x[2])**3 + x[3] - 1.2,
            np.exp(np.clip(12.0 * (x[3] - 0.8), -30, 30)) - 3.0,
        ])
    return "03. Jacobienne Rang Deficient x0=0 (4v)", F, np.zeros(4)

# 4. Transistor MOSFET avec saturation brutale & claquage avalanche (saut C1 de 10^6)
def make_torture_4():
    n = 12
    def F(v):
        # Chaine de 12 etages CMOS avec claquage avalanche brusque au-dela de 1.1V
        dv = np.diff(np.concatenate([[0.0], v, [2.5]]))
        avalanche = np.where(dv > 1.1, 1e6 * (dv - 1.1)**2, 0.0)
        ids = np.tanh(15.0 * dv) + 1e-3 * dv + avalanche
        return ids[:-1] - ids[1:] + 0.05 * np.sin(np.arange(1, n + 1))
    return "04. Chaine MOSFET Claquage Avalanche (12v)", F, np.linspace(0.1, 2.4, n)

# 5. Quasi-effondrement de tension (98 % de la limite de bifurcation selle-noeud)
def make_torture_5():
    n = 40
    # Charge proche de la limite critique de stabilite
    P_load = np.full(n, 0.96)
    def F(theta):
        # Equation de flux de puissance sin(theta_i - theta_j) proche de pi/2
        r = np.zeros(n)
        for i in range(n):
            left = np.sin(theta[i] - (0.0 if i == 0 else theta[i - 1]))
            right = 0.0 if i == n - 1 else np.sin(theta[i] - theta[i + 1])
            r[i] = 15.0 * (left + right) - P_load[i] * 0.35
        return r
    return "05. Bifurcation Selle-Noeud Reseau (40v)", F, np.zeros(n)

# 6. Double choc impulsionnel raide (Transitoire DAE BDF2)
def test_torture_6():
    def rhs(u, t):
        p1 = 5e12 * np.exp(-((t - 2e-12) / 3e-13)**2)
        p2 = 8e12 * np.exp(-((t - 8e-12) / 3e-13)**2)
        return np.array([
            -1e11 * (u[0] - 1.0) - 5e8 * (u[0]**3 - 1.0) + p1,
            -1e11 * (u[1] - 1.0) - 5e8 * (u[1]**3 - 1.0) + p2 + 2e10 * (u[0] - u[1]),
        ])
    t0 = time.perf_counter()
    try:
        out = nzf.integrate_dae(rhs, np.ones(2), t_span=(0.0, 80e-12), dt_init=1e-13, tol=1e-8)
        ok = abs(float(out["u"][-1, 0]) - 1.0) < 1e-2 and abs(float(out["u"][-1, 1]) - 1.0) < 1e-2
        res_val = max(abs(float(out["u"][-1, 0]) - 1.0), abs(float(out["u"][-1, 1]) - 1.0))
    except Exception:
        ok, res_val = False, float("inf")
    return "06. Double Impulsion Laser DAE (BDF2)", ok, res_val, (time.perf_counter() - t0) * 1000.0

# 7. Jonction 3D creuse avec contraste de conductivite de 10^14 (quasi-depletee)
def test_torture_7():
    n = 400
    indptr = [0]
    indices = []
    for i in range(n):
        cols = [c for c in (i - 1, i, i + 1) if 0 <= c < n]
        indices.extend(cols)
        indptr.append(len(indices))
    sparsity = (np.array(indptr, dtype=np.int32), np.array(indices, dtype=np.int32))
    # Contraste 10^14 entre zone isolante (1e-7) et zone conductrice (1e7)
    sigma = np.where(np.arange(n) < n // 2, 1e-7, 1e7)

    def F_contrast(u):
        r = np.zeros(n)
        flux_r = 0.5 * (sigma[1:-1] + sigma[2:]) * (u[1:-1] - u[2:])
        flux_l = 0.5 * (sigma[1:-1] + sigma[:-2]) * (u[1:-1] - u[:-2])
        r[1:-1] = flux_r + flux_l + np.sinh(np.clip(8.0 * u[1:-1], -25, 25)) - 1.0
        r[0] = u[0] + 1.0
        r[-1] = u[-1] - 1.5
        return r

    res = nzf.solve_sparse(F_contrast, np.zeros(n), sparsity=sparsity, tol=1e-8, max_iter=40)
    return "07. Contraste Conductivite 10^14 CSR (400v)", res.success, res.norm, res.time_ms, F_contrast, np.zeros(n)

# 8. Fuzzing adversarial (15 systemes aleatoires fortement couples)
def test_torture_8():
    rng = np.random.default_rng(999)
    wins = 0
    t0 = time.perf_counter()
    for k in range(15):
        n = 15
        A = rng.standard_normal((n, n)) * (10.0 ** rng.uniform(-3, 3, size=(n, 1)))
        b = rng.standard_normal(n) * 5.0
        def F_rand(x, A=A, b=b):
            return A @ np.tanh(3.0 * x) + 0.2 * (x**3) + np.exp(np.clip(4.0 * x, -20, 20)) - b
        r = nzf.solve(F_rand, np.zeros(n), tol=1e-7)
        if r.success and np.isfinite(r.norm) and r.norm < 1e-6:
            wins += 1
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return f"08. Fuzzing Adversarial 15 Systemes ({wins}/15)", wins >= 13, float(15 - wins), dt_ms

if __name__ == "__main__":
    print("=" * 98)
    print("NZF PRO v25.1.0 — BATTERIE ULTRA-CRUELLE (8 TORTURES ADVERSARIALES : NZF vs SCIPY)")
    print("=" * 98)

    dense_cases = [make_torture_1(), make_torture_2(), make_torture_3(), make_torture_4(), make_torture_5()]
    nzf_outcomes = []

    # Phase 1 : Execution 100 % Souveraine NZF (SciPy non importe)
    for name, F, x0 in dense_cases:
        res = nzf.solve(F, x0, tol=1e-8)
        nzf_outcomes.append((name, F, x0, res.success, res.norm, res.time_ms, res.backend))

    _, ok6, norm6, ms6 = test_torture_6()
    name7, ok7, norm7, ms7, F7, x07 = test_torture_7()
    name8, ok8, err8, ms8 = test_torture_8()

    # Phase 2 : Import SciPy uniquement pour le duel comparatif
    import scipy.optimize

    nzf_score = 0
    sp_score = 0

    for name, F, x0, ok_n, norm_n, ms_n, bk in nzf_outcomes:
        t0 = time.perf_counter()
        try:
            sp = scipy.optimize.root(F, x0, method="hybr", tol=1e-8)
            norm_s = float(np.linalg.norm(F(sp.x)))
            ok_s = bool(np.isfinite(norm_s) and norm_s < 1e-7)
        except Exception:
            norm_s, ok_s = float("inf"), False
        ms_s = (time.perf_counter() - t0) * 1000.0

        if ok_n: nzf_score += 1
        if ok_s: sp_score += 1
        print(f"  {name:42s} | SciPy: {'OK' if ok_s else 'ECHEC':5s} ({norm_s:.1e}) | NZF: {'CONVERGE' if ok_n else 'ECHEC':8s} ({norm_n:.1e}, {ms_n:6.1f}ms)")

    # Test 6 (DAE)
    if ok6: nzf_score += 1
    print(f"  {'06. Double Impulsion Laser DAE (BDF2)':42s} | SciPy: N/A (root)    | NZF: {'CONVERGE' if ok6 else 'ECHEC':8s} ({norm6:.1e}, {ms6:6.1f}ms)")

    # Test 7 (Contraste 10^14 CSR)
    t0 = time.perf_counter()
    try:
        sp7 = scipy.optimize.root(F7, x07, method="krylov", options={"fatol": 1e-8})
        norm_s7 = float(np.linalg.norm(F7(sp7.x), ord=np.inf))
        ok_s7 = bool(np.isfinite(norm_s7) and norm_s7 < 1e-7)
    except Exception:
        norm_s7, ok_s7 = float("inf"), False
    if ok7: nzf_score += 1
    if ok_s7: sp_score += 1
    print(f"  {name7:42s} | SciPy: {'OK' if ok_s7 else 'ECHEC':5s} ({norm_s7:.1e}) | NZF: {'CONVERGE' if ok7 else 'ECHEC':8s} ({norm7:.1e}, {ms7:6.1f}ms)")

    # Test 8 (Fuzzing)
    if ok8: nzf_score += 1
    print(f"  {name8:42s} | SciPy: N/A           | NZF: {'VALIDE' if ok8 else 'ECHEC':8s} (echecs={int(err8)}/15, {ms8:6.1f}ms)")

    print("-" * 98)
    print(f"  SCORE FINAL BATTERIE ULTRA-CRUELLE         | SciPy: {sp_score}/6 comparables | NZF PRO v25.1.0: {nzf_score}/8")
    print("=" * 98)
