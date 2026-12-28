#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v25.3.0 — BATTERIE ULTRA-CRUELLE PART III : 6 CAUCHEMARS DE LA LITTERATURE NUMERIQUE
Benchmarks canoniques : Brown Almost-Linear (n=50), Powell Singular, Chandrasekhar H-Eq (n=200),
HIRES Stiff Chemistry (Schafer 1975), Josephy MCPLIB, Bratu Critical 2D (lambda=3.51).
Protocole 100 % Anti-Biais : Meme F(x)=0, meme x0, 0 % SciPy pendant l'execution NZF.
"""

import sys
import time
import warnings
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

import nzf

print("=" * 102)
print("NZF PRO v25.3.0 — BATTERIE ULTRA-CRUELLE PART III : 6 CAUCHEMARS DE LA LITTERATURE")
print("=" * 102)

# 1. Brown Almost-Linear (n = 50, More-Garbow-Hillstrom MINPACK)
def make_brown_50():
    n = 50
    def F_brown(x):
        r = np.zeros(n)
        s = float(np.sum(x)) - (n + 1.0)
        r[:-1] = x[:-1] + s
        r[-1] = float(np.prod(np.clip(x, -10.0, 10.0))) - 1.0
        return r
    return "01. Brown Almost-Linear MINPACK (n=50)", F_brown, np.full(n, 0.5)

# 2. Powell Singular (4 vars, rang(J(0)) = 2 au lieu de 4)
def make_powell_singular():
    def F_pow(x):
        return np.array([
            x[0] + 10.0 * x[1],
            np.sqrt(5.0) * (x[2] - x[3]),
            (x[1] - 2.0 * x[2]) ** 2,
            np.sqrt(10.0) * ((x[0] - x[3]) ** 2),
        ])
    return "02. Powell Singular Rang-2 a x*=0 (4v)", F_pow, np.array([3.0, -1.0, 0.0, 1.0])

# 3. Chandrasekhar Radiative H-Equation (n = 200 dense integrale, omega = 0.9999)
def make_chandrasekhar_200():
    n = 200
    omega = 0.9999
    mu = (np.arange(1, n + 1) - 0.5) / n
    K = (omega / (2.0 * n)) * (mu[:, None] / (mu[:, None] + mu[None, :]))
    def F_chandra(H):
        return H - 1.0 / (1.0 - K @ H)
    return "03. Chandrasekhar H-Eq Dense omega=0.9999 (200v)", F_chandra, np.ones(n)

# 4. Josephy MCPLIB (Complementarite non monotone degeneree)
def make_josephy_mcplib():
    def fb(a, b):
        return np.sqrt(a * a + b * b + 1e-24) - a - b
    def F_jos(x):
        # F_mcp(x) issue de Dirkse & Ferris (MCPLIB josephy)
        f1 = 3.0 * x[0]**2 + 2.0 * x[0] * x[1] + 2.0 * x[1]**2 + x[2] + 3.0 * x[3] - 6.0
        f2 = 2.0 * x[0]**2 + x[0] + x[1]**2 + 10.0 * x[2] + 2.0 * x[3] - 2.0
        f3 = 3.0 * x[0]**2 + x[0] * x[1] + 2.0 * x[1]**2 + 2.0 * x[2] + 9.0 * x[3] - 9.0
        f4 = x[0]**2 + 3.0 * x[1]**2 + 2.0 * x[2] + 3.0 * x[3] - 3.0
        return fb(x, np.array([f1, f2, f3, f4]))
    return "04. Josephy MCPLIB Degenere (4v)", F_jos, np.array([1.25, 0.0, 0.0, 0.5])

# 5. Bratu-Gelfand 2D au seuil critique (lambda = 3.51 vs lambda_c = 3.51383, 64x64 = 4096v)
def make_bratu_critical_2d():
    side = 64
    n = side * side
    inv_h2 = float((side + 1) ** 2)
    lam_b = 3.51
    def F_bratu(u):
        U = u.reshape((side, side))
        Up = np.pad(U, 1)
        lap = (4.0 * U - Up[1:-1, 2:] - Up[1:-1, :-2] - Up[2:, 1:-1] - Up[:-2, 1:-1]) * inv_h2
        return (lap - lam_b * np.exp(np.clip(U, -20.0, 12.0))).ravel()
    return "05. Bratu 2D Seuil Critique lam=3.51 (4 096v)", F_bratu, np.zeros(n)

# 6. HIRES Stiff Chemical Reaction (Schafer 1975 — 8 ODEs raides sur [0, 321.8122s])
def test_hires_stiff():
    def rhs_hires(y, t):
        y1, y2, y3, y4, y5, y6, y7, y8 = y
        return np.array([
            -1.71 * y1 + 0.43 * y2 + 8.32 * y3 + 0.0007,
            1.71 * y1 - 8.75 * y2,
            -10.03 * y3 + 0.43 * y4 + 0.035 * y5,
            8.32 * y2 + 1.71 * y3 - 1.12 * y4,
            -1.745 * y5 + 0.43 * y6 + 0.43 * y7,
            -280.0 * y6 * y8 + 0.69 * y4 + 1.71 * y5 - 0.43 * y6 + 0.69 * y7,
            280.0 * y6 * y8 - 1.81 * y7,
            -280.0 * y6 * y8 + 1.81 * y7,
        ])
    y0 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0057])
    # Reference publiee haute precision a t = 321.8122 s (Hairer & Wanner)
    y_ref_end = np.array([
        0.000737131257332567, 0.000144248572631618, 0.000058887297409676,
        0.001175651343283149, 0.002386356198831330, 0.006238968252742796,
        0.002849998395185769, 0.002850001604814231
    ])
    t0 = time.perf_counter()
    out = nzf.integrate_dae(rhs_hires, y0, t_span=(0.0, 321.8122), dt_init=1e-4, dt_min=1e-10, dt_max=0.5, tol=1e-11)
    err_hires = float(np.max(np.abs(out["u"][-1] - y_ref_end)))
    ms = (time.perf_counter() - t0) * 1000.0
    return "06. HIRES Chimie Raide Hairer-Wanner (8v)", err_hires < 5e-5, err_hires, ms

# Phase 1 : Execution 100 % Souveraine NZF (SciPy non importe)
alg_cases = [
    make_brown_50(),
    make_powell_singular(),
    make_chandrasekhar_200(),
    make_josephy_mcplib(),
    make_bratu_critical_2d(),
]

nzf_res = []
for name, F, x0 in alg_cases:
    tol_use = 1e-7 if "Powell" in name else 1e-9
    r = nzf.solve(F, x0, tol=tol_use)
    nzf_res.append((name, F, x0, r, tol_use))

h_name, h_ok, h_err, h_ms = test_hires_stiff()

# Phase 2 : Import SciPy uniquement pour le duel comparatif
import scipy.optimize

nzf_score = 0
sp_score = 0

for name, F, x0, rn, tol_u in nzf_res:
    try:
        sp = scipy.optimize.root(F, x0, method="hybr" if len(x0) <= 200 else "krylov", tol=tol_u)
        ns = float(np.linalg.norm(F(sp.x), ord=np.inf))
        oks = bool(np.isfinite(ns) and ns < max(tol_u * 10.0, 1e-6))
    except Exception:
        ns, oks = float("inf"), False

    if rn.success: nzf_score += 1
    if oks: sp_score += 1
    print(f"  {name:48s} | SciPy: {'OK' if oks else 'ECHEC':5s} ({ns:.1e}) | NZF: {'CONVERGE' if rn.success else 'ECHEC':8s} ({rn.norm:.1e}, {rn.time_ms:6.1f}ms)")

if h_ok: nzf_score += 1
print(f"  {h_name:48s} | SciPy: N/A (root)    | NZF: {'CONVERGE' if h_ok else 'ECHEC':8s} (err_ref={h_err:.1e}, {h_ms:6.1f}ms)")

print("-" * 102)
print(f"  SCORE CAUCHEMARS DE LA LITTERATURE               | SciPy: {sp_score}/5 comparables | NZF PRO v25.3.0: {nzf_score}/6")
print("=" * 102)
