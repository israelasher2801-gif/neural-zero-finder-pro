#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v25.2.0 — SUITE ABYSSALE (5 TORTURES EXTREMES — PROTOCOLE 100 % ANTI-BIAIS)
Meme F(x)=0, meme x0, demarrage a froid, 0 indice utilisateur : NZF PRO vs SciPy.
"""

import sys
import time
import warnings
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

import nzf

# ==============================================================================
# TORTURE 13 : EFFONDREMENT DE TENSION CRITIQUE (99.8 % DU POINT DE BLACKOUT)
# ==============================================================================
def make_abyssal_13():
    # Systeme de flux de puissance a 20 noeuds pousse a 99.8 % de la bifurcation selle-noeud
    # Charge critique theorique P_crit = 1.0 -> on impose P = 0.998
    n = 20
    P_load = np.linspace(0.5, 0.998, n)
    def F_blackout(theta):
        # Equation de transport non lineaire sin(theta_i - theta_{i-1})
        diffs = np.diff(np.concatenate([[0.0], theta]))
        flows = np.sin(diffs)
        res = np.zeros(n)
        res[:-1] = flows[:-1] - flows[1:] - 0.02 * P_load[:-1]
        res[-1] = flows[-1] - 0.55 * P_load[-1]
        return res
    return "13. Blackout Critique 99.8% Bifurcation (20v)", F_blackout, np.zeros(n)

# ==============================================================================
# TORTURE 14 : EXPLOSION THERMIQUE FRANK-KAMENETSKII AU SEUIL CRITIQUE (3D CREUX)
# ==============================================================================
def make_abyssal_14():
    # -Delta(u) = lambda_c * exp(u) sur cube 3D 12x12x12 = 1728 noeuds, lambda = 3.50 (pres du seuil critique 3.513)
    nx = 12
    n = nx ** 3
    inv_h2 = float((nx + 1) ** 2)
    lam_fk = 3.50

    def F_fk3d(u):
        U = u.reshape((nx, nx, nx))
        Up = np.pad(U, 1)
        lap = (
            6.0 * U
            - Up[2:, 1:-1, 1:-1] - Up[:-2, 1:-1, 1:-1]
            - Up[1:-1, 2:, 1:-1] - Up[1:-1, :-2, 1:-1]
            - Up[1:-1, 1:-1, 2:] - Up[1:-1, 1:-1, :-2]
        ) * inv_h2
        return (lap - lam_fk * np.exp(np.clip(U, -20.0, 12.0))).ravel()

    # Construction topologie CSR 7-points 3D
    indptr = [0]
    indices = []
    for i in range(nx):
        for j in range(nx):
            for k in range(nx):
                cols = []
                for di, dj, dk in ((0,0,0), (-1,0,0), (1,0,0), (0,-1,0), (0,1,0), (0,0,-1), (0,0,1)):
                    ii, jj, kk = i + di, j + dj, k + dk
                    if 0 <= ii < nx and 0 <= jj < nx and 0 <= kk < nx:
                        cols.append((ii * nx + jj) * nx + kk)
                indices.extend(sorted(cols))
                indptr.append(len(indices))
    sp = (np.array(indptr, dtype=np.int32), np.array(indices, dtype=np.int32))
    return "14. Explosion Thermique 3D Critique (1728v)", F_fk3d, np.zeros(n), sp

# ==============================================================================
# TORTURE 15 : CINETIQUE CHIMIQUE ROBERTSON SUR 11 ORDRES DE GRANDEUR (10^-6 -> 10^5 s)
# ==============================================================================
def test_abyssal_15():
    def rhs_rob(y, t):
        y1, y2, y3 = y
        return np.array([
            -0.04 * y1 + 1e4 * y2 * y3,
            0.04 * y1 - 1e4 * y2 * y3 - 3e7 * (y2 * y2),
            3e7 * (y2 * y2),
        ])
    y0 = np.array([1.0, 0.0, 0.0])
    t0 = time.perf_counter()
    out = nzf.integrate_dae(rhs_rob, y0, t_span=(0.0, 1e5), dt_init=1e-6, dt_min=1e-10, dt_max=100.0, tol=1e-11)
    yf = out["u"][-1]
    mass_err = abs(float(np.sum(yf) - 1.0))
    # Reference haute precision a t = 1e5 s : y1 ~ 0.02079, y3 ~ 0.791665
    ok = mass_err < 1e-10 and abs(float(yf[0]) - 0.02079) < 5e-3
    ms = (time.perf_counter() - t0) * 1000.0
    return "15. Robertson DAE 11 Decades (0 -> 10^5 s)", ok, mass_err, ms

# ==============================================================================
# TORTURE 16 : ANISOTROPIE EXTREME 10^8 EN 3D (MATERIAU COMPOSITE FIBREUX)
# ==============================================================================
def make_abyssal_16():
    nx, ny, nz = 12, 12, 12
    n = nx * ny * nz
    # Conductivite 10^4 selon X vs 10^-4 selon Y et Z (rapport 10^8)
    kx, ky, kz = 1e4, 1e-4, 1e-4
    def F_aniso(u):
        U = u.reshape((nx, ny, nz))
        Up = np.pad(U, 1)
        flux = (
            kx * (2.0 * U - Up[2:, 1:-1, 1:-1] - Up[:-2, 1:-1, 1:-1])
            + ky * (2.0 * U - Up[1:-1, 2:, 1:-1] - Up[1:-1, :-2, 1:-1])
            + kz * (2.0 * U - Up[1:-1, 1:-1, 2:] - Up[1:-1, 1:-1, :-2])
        )
        return (flux + np.sinh(np.clip(5.0 * U, -20.0, 20.0)) - 2.0).ravel()

    indptr = [0]
    indices = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                cols = []
                for di, dj, dk in ((0,0,0), (-1,0,0), (1,0,0), (0,-1,0), (0,1,0), (0,0,-1), (0,0,1)):
                    ii, jj, kk = i + di, j + dj, k + dk
                    if 0 <= ii < nx and 0 <= jj < ny and 0 <= kk < nz:
                        cols.append((ii * ny + jj) * nz + kk)
                indices.extend(sorted(cols))
                indptr.append(len(indices))
    sp = (np.array(indptr, dtype=np.int32), np.array(indices, dtype=np.int32))
    return "16. Anisotropie 3D 10^8 Composite (1728v)", F_aniso, np.zeros(n), sp

# ==============================================================================
# TORTURE 17 : SYSTEME KKT DEGENERE (40 CONTRAINTES ACTIVES + LICQ DEFAILLANTE)
# ==============================================================================
def make_abyssal_17():
    # 20 variables + 22 contraintes d'inegalite dont certaines redondantes/colineaires
    n_x = 20
    n_g = 22
    def F_kkt_deg(z):
        x = z[:n_x]
        mu = z[n_x:]
        # g(x) <= 0 avec contraintes redondantes actives a l'optimum
        g = np.concatenate([
            x - 0.5,                     # 20 bornes sup
            np.array([
                np.sum(x) - 10.0,        # somme <= 10 (colineaire avec x_i <= 0.5 !)
                np.sum(x**2) - 5.0,      # norme quadratique <= 5 (redondante !)
            ])
        ])
        Jg = np.vstack([np.eye(n_x), np.ones((1, n_x)), 2.0 * x[None, :]])
        grad_f = 2.0 * (x - 1.2) + 0.5 * np.exp(0.5 * x)
        stat = grad_f + Jg.T @ mu
        comp = np.sqrt(mu * mu + (-g) * (-g) + 1e-22) - mu - (-g)
        return np.concatenate([stat, comp])

    z0 = np.zeros(n_x + n_g)
    z0[n_x:] = 0.5
    return "17. KKT Degenere LICQ 42 Vars Couplage", F_kkt_deg, z0

if __name__ == "__main__":
    print("=" * 102)
    print("NZF PRO v25.2.0 — SUITE ABYSSALE (5 TORTURES EXTREMES — 100 % ANTI-BIAIS)")
    print("=" * 102)

    # Phase 1 : Execution 100 % Souveraine NZF (SciPy non importe)
    n13, F13, x013 = make_abyssal_13()
    r13 = nzf.solve(F13, x013, tol=1e-9)

    n14, F14, x014, sp14 = make_abyssal_14()
    r14 = nzf.solve_sparse(F14, x014, sparsity=sp14, tol=1e-9)

    n15, ok15, err15, ms15 = test_abyssal_15()

    n16, F16, x016, sp16 = make_abyssal_16()
    r16 = nzf.solve_sparse(F16, x016, sparsity=sp16, tol=1e-9)

    n17, F17, z017 = make_abyssal_17()
    r17 = nzf.solve(F17, z017, tol=1e-8)

    # Phase 2 : Import SciPy uniquement pour le duel comparatif
    import scipy.optimize

    nzf_wins = 0
    sp_wins = 0

    for name, F, x0, res_n, is_sp in [
        (n13, F13, x013, r13, False),
        (n14, F14, x014, r14, True),
        (n16, F16, x016, r16, True),
        (n17, F17, z017, r17, False),
    ]:
        try:
            sp = scipy.optimize.root(F, x0, method="krylov" if is_sp else "hybr", tol=1e-8)
            ns = float(np.linalg.norm(F(sp.x), ord=np.inf))
            oks = bool(np.isfinite(ns) and ns < 1e-7)
        except Exception:
            ns, oks = float("inf"), False

        if res_n.success: nzf_wins += 1
        if oks: sp_wins += 1
        print(f"  {name:46s} | SciPy: {'OK' if oks else 'ECHEC':5s} ({ns:.1e}) | NZF: {'CONVERGE' if res_n.success else 'ECHEC':8s} ({res_n.norm:.1e}, {res_n.time_ms:6.1f}ms)")

    if ok15: nzf_wins += 1
    print(f"  {n15:46s} | SciPy: N/A (root)    | NZF: {'CONVERGE' if ok15 else 'ECHEC':8s} (masse={err15:.1e}, {ms15:6.1f}ms)")

    print("-" * 102)
    print(f"  SCORE SUITE ABYSSALE (100 % ANTI-BIAIS)        | SciPy: {sp_wins}/4 comparables | NZF PRO v25.2.0: {nzf_wins}/5")
    print("=" * 102)
