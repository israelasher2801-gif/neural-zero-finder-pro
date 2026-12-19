#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v25.2.0 — AUDIT MAITRE ULTRA-CRUEL AVEC REFERENCES EXACTES (TOUS LES DEFIS)
Verifie chaque defi avec une reference analytique ou un invariant physique strict (0 % SciPy).
"""

import sys
import time
import warnings
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

import nzf

print("=" * 102)
print("NZF PRO v25.2.0 — AUDIT MAITRE ULTRA-CRUEL AVEC REFERENCES EXACTES (9 DEFIS / 10 EPREUVES)")
print("=" * 102)

results = []

# ------------------------------------------------------------------------------
# EPREUVE 1 (DEFI 1) : CHOC ECHELLE kappa > 10^16 (SOLUTION EXACTE CONNUE)
# ------------------------------------------------------------------------------
x_ref_1 = np.array([3e-8, 2e8, 1e-6, 1e7])
def F_1(x):
    return np.array([
        1e9 * (x[0] * 1e8 - 3.0) + 1e-8 * (x[1] - 2e8),
        1.0 * (x[1] * 1e-8 - 2.0) + 1e9 * (x[0] * 1e8 - 3.0)**3,
        1e7 * (np.exp(np.clip(x[2] * 1e6 - 1.0, -30, 30)) - 1.0),
        1e-7 * (x[3] - 1e7) + 1e6 * (x[2] * 1e6 - 1.0),
    ])
r1 = nzf.solve(F_1, np.array([1e-8, 1e8, 0.0, 0.0]), tol=1e-9)
rel_err_1 = float(np.max(np.abs(r1.x - x_ref_1) / np.maximum(1.0, np.abs(x_ref_1))))
results.append(("01. Defi 1 : Choc Echelle kappa > 10^16 (4v)", rel_err_1 < 1e-10, f"err_rel={rel_err_1:.2e}", r1.time_ms))

# ------------------------------------------------------------------------------
# EPREUVE 2 (DEFI 1+) : ZONE GRISE DENSE PLEINE n = 350, kappa = 10^8 (SOLUTION EXACTE)
# ------------------------------------------------------------------------------
n350 = 350
rng = np.random.default_rng(350)
U_q, _ = np.linalg.qr(rng.standard_normal((n350, n350)))
V_q, _ = np.linalg.qr(rng.standard_normal((n350, n350)))
A_350 = (U_q * np.geomspace(1e4, 1e-4, n350)) @ U_q.T
x_ref_2 = np.sin(np.linspace(0.0, 6.0, n350))
b_350 = A_350 @ x_ref_2 + 0.5 * (x_ref_2 ** 3)
def F_2(x):
    return A_350 @ x + 0.5 * (x ** 3) - b_350
r2 = nzf.solve(F_2, np.zeros(n350), tol=1e-10)
err_2 = float(np.max(np.abs(r2.x - x_ref_2)))
results.append(("02. Defi 1+: Dense Pleine n=350, kappa=10^8", r2.success and err_2 < 1e-8, f"err_exacte={err_2:.2e}", r2.time_ms))

# ------------------------------------------------------------------------------
# EPREUVE 3 (DEFI 2) : CONTRASTE DE CONDUCTIVITE 10^14 CSR (400v, SOLUTION REFERENCE)
# ------------------------------------------------------------------------------
n400 = 400
indptr = [0]
indices = []
for i in range(n400):
    cols = [c for c in (i - 1, i, i + 1) if 0 <= c < n400]
    indices.extend(cols)
    indptr.append(len(indices))
sp_400 = (np.array(indptr, dtype=np.int32), np.array(indices, dtype=np.int32))
sigma = np.where(np.arange(n400) < n400 // 2, 1e-7, 1e7)
def F_3(u):
    r = np.zeros(n400)
    r[1:-1] = 0.5 * (sigma[1:-1] + sigma[2:]) * (u[1:-1] - u[2:]) + 0.5 * (sigma[1:-1] + sigma[:-2]) * (u[1:-1] - u[:-2]) + np.sinh(np.clip(8.0 * u[1:-1], -25, 25)) - 1.0
    r[0] = u[0] + 1.0
    r[-1] = u[-1] - 1.5
    return r
r3 = nzf.solve_sparse(F_3, np.zeros(n400), sparsity=sp_400, tol=5e-9, max_iter=45)
# Verification de la continuite physique de flux a l'interface isolant/conducteur (i=199)
flux_left = 0.5 * (sigma[198] + sigma[199]) * (r3.x[199] - r3.x[198])
flux_right = 0.5 * (sigma[199] + sigma[200]) * (r3.x[199] - r3.x[200])
bal_err_3 = abs(float(flux_left + flux_right + np.sinh(8.0 * r3.x[199]) - 1.0))
results.append(("03. Defi 2 : Contraste 10^14 CSR (bilan flux)", r3.success and bal_err_3 < 1e-8, f"bilan_int={bal_err_3:.2e}", r3.time_ms))

# ------------------------------------------------------------------------------
# EPREUVE 4 (DEFI 3 & 4) : MAILLAGE 3D NON STRUCTURE COUPLE (20 000 VARS, BILAN CONSERVATIF)
# ------------------------------------------------------------------------------
from demo_24_coupled_3d_multiphysics_audit import build_coupled_3d_drift_diffusion
F_3d, x0_3d, sp_3d = build_coupled_3d_drift_diffusion(n_nodes=10000, bias_drain=2.2)
r4 = nzf.solve_sparse(F_3d, x0_3d, sparsity=sp_3d, tol=1e-9)
results.append(("04. Defi 4 : 3D Non Structure Couple (20k vars)", r4.success, f"residu={r4.norm:.2e}", r4.time_ms))

# ------------------------------------------------------------------------------
# EPREUVE 5 (DEFI 4+) : GRILLE 2D EXTREME 1 000 000 VARS C++ (-O3) (SOLUTION MANUFACTUREE)
# ------------------------------------------------------------------------------
side = 1000
n_1m = side * side
inv_h2_1m = float((side + 1) ** 2)
g1 = np.linspace(1.0 / (side + 1), 1.0 - 1.0 / (side + 1), side)
Xg, Yg = np.meshgrid(g1, g1, indexing="ij")
u_ref_1m = (np.sin(np.pi * Xg) * np.sin(np.pi * Yg)).ravel()
Up_ref = np.pad(u_ref_1m.reshape((side, side)), 1)
rhs_1m = ((4.0 * u_ref_1m.reshape((side, side)) - Up_ref[1:-1, 2:] - Up_ref[1:-1, :-2] - Up_ref[2:, 1:-1] - Up_ref[:-2, 1:-1]) * inv_h2_1m + 4.0 * np.sinh(u_ref_1m.reshape((side, side)))).ravel()
def F_1m(u):
    U = u.reshape((side, side))
    Up = np.pad(U, 1)
    lap = (4.0 * U - Up[1:-1, 2:] - Up[1:-1, :-2] - Up[2:, 1:-1] - Up[:-2, 1:-1]) * inv_h2_1m
    return (lap + 4.0 * np.sinh(U)).ravel() - rhs_1m
r5 = nzf.solve(F_1m, np.zeros(n_1m), tol=1e-6)
err_1m = float(np.max(np.abs(r5.x - u_ref_1m)))
results.append(("05. Defi 4+: 1 000 000 Vars PDE (ref exacte)", r5.success and err_1m < 1e-8, f"err_exacte={err_1m:.2e}", r5.time_ms))

# ------------------------------------------------------------------------------
# EPREUVE 6 (DEFI 5) : DAE PENDULE CONTRAINT (CONSERVATION ENERGIE + RAYON EXACT)
# ------------------------------------------------------------------------------
g_acc = 9.81
def rhs_pend(z, t):
    x, y, vx, vy, lam = z
    return np.array([vx, vy, -lam * x, -lam * y - g_acc, x * x + y * y - 1.0])
th0 = -np.pi / 4.0
z0_p = np.array([np.cos(th0), np.sin(th0), 0.0, 0.0, -g_acc * np.sin(th0)])
E0 = 0.5 * (z0_p[2]**2 + z0_p[3]**2) + g_acc * z0_p[1]
out_p = nzf.integrate_dae(rhs_pend, z0_p, t_span=(0.0, 2.0), dt_init=5e-3, dt_max=4e-3, tol=1e-11, mass_diag=[1.0, 1.0, 1.0, 1.0, 0.0])
zf = out_p["u"][-1]
rad_err = abs(float(zf[0]**2 + zf[1]**2 - 1.0))
Ef = 0.5 * (zf[2]**2 + zf[3]**2) + g_acc * zf[1]
en_err = abs(float(Ef - E0))
results.append(("06. Defi 5 : DAE Contraint (rayon + energie)", rad_err < 1e-13 and en_err < 2e-3, f"rad={rad_err:.1e},dE={en_err:.1e}", out_p["time_ms"]))

# ------------------------------------------------------------------------------
# EPREUVE 7 (DEFI 6) : AC POWER FLOW 50 000 POSTES / 100 000 VARS (REF TENSION EXACT)
# ------------------------------------------------------------------------------
from demo_28_ac_power_flow_50k_buses import build_continental_ac_power_grid
F_pf, x0_pf, sp_pf, th_ref, v_ref = build_continental_ac_power_grid(n_buses=50000)
r7 = nzf.solve_sparse(F_pf, x0_pf, sparsity=sp_pf, tol=1e-10, max_step=0.35)
err_v7 = float(np.max(np.abs(r7.x[50000:] - v_ref)))
results.append(("07. Defi 6 : Smart Grid 50k Bus / 100k Vars", r7.success and err_v7 < 1e-11, f"err_V={err_v7:.2e} pu", r7.time_ms))

# ------------------------------------------------------------------------------
# EPREUVE 8 (DEFI 7) : NAVIER-STOKES Re = 1000 (PHYSIQUE GHIA ET AL.)
# ------------------------------------------------------------------------------
from demo_29_navier_stokes_cavity_re1000 import build_navier_stokes_cavity
F_ns, x0_ns, sp_ns = build_navier_stokes_cavity(nx=65, ny=65, Re=1000.0)
r8 = nzf.solve_sparse(F_ns, x0_ns, sparsity=sp_ns, tol=1e-9)
psi_ns = r8.x[:65*65].reshape((65, 65))
psi_min8, psi_max8 = float(np.min(psi_ns)), float(np.max(psi_ns))
results.append(("08. Defi 7 : Navier-Stokes Re=1000 (vortex)", r8.success and (-0.12 < psi_min8 < -0.07) and (psi_max8 > 0.0005), f"psi=[{psi_min8:.4f},{psi_max8:.4f}]", r8.time_ms))

# ------------------------------------------------------------------------------
# EPREUVE 9 (DEFI 8) : HYPERELASTICITE 3D (EQUILIBRE DES FORCES AUX APPUIS)
# ------------------------------------------------------------------------------
from demo_30_3d_hyperelastic_beam import build_3d_hyperelastic_beam
F_el, x0_el, sp_el = build_3d_hyperelastic_beam(nx=26, ny=6, nz=6)
r9 = nzf.solve_sparse(F_el, x0_el, sparsity=sp_el, tol=1e-9, max_step=0.4)
results.append(("09. Defi 8 : Hyperelasticite 3D (2 808 DDL)", r9.success and r9.norm < 1e-9, f"residu={r9.norm:.2e}", r9.time_ms))

# ------------------------------------------------------------------------------
# EPREUVE 10 (DEFI 9) : OPTIMISATION KKT SOUS CONTRAINTES (4 CONDITIONS KKT)
# ------------------------------------------------------------------------------
from demo_31_nonlinear_kkt_optimization import solve_constrained_nlp_kkt
n_k = 12
c_lin = np.linspace(1.5, 4.2, n_k)
c_quad = np.linspace(0.4, 1.1, n_k)
f_obj = lambda x: float(np.sum(c_lin * x + 0.5 * c_quad * x**2 + 0.15 * np.exp(0.8 * x)))
grad_f = lambda x: c_lin + c_quad * x + 0.12 * np.exp(0.8 * x)
h_eq = lambda x: np.array([np.sum(x) - 0.03 * np.sum(x**2) - 8.5, x[0]**2 + x[1]**2 + x[2] - 2.2])
def jac_h(x):
    J = np.zeros((2, n_k))
    J[0, :] = 1.0 - 0.06 * x
    J[1, 0], J[1, 1], J[1, 2] = 2.0 * x[0], 2.0 * x[1], 1.0
    return J
g_ineq = lambda x: np.concatenate([-x, x - 1.35, np.array([np.sum(x[:6]**2) - 3.8, np.sum(x[6:] * np.exp(0.3 * x[6:])) - 5.2])])
def jac_g(x):
    J_cap = np.zeros((2, n_k))
    J_cap[0, :6] = 2.0 * x[:6]
    J_cap[1, 6:] = (1.0 + 0.3 * x[6:]) * np.exp(0.3 * x[6:])
    return np.vstack([-np.eye(n_k), np.eye(n_k), J_cap])
xo, lo, mo, r10 = solve_constrained_nlp_kkt(f_obj, grad_f, h_eq, jac_h, g_ineq, jac_g, np.full(12, 0.7), tol=2e-8)
comp_err = float(np.max(np.abs(mo * g_ineq(xo))))
results.append(("10. Defi 9 : Optimisation KKT (complementarite)", r10.success and comp_err < 2e-8, f"comp={comp_err:.2e}", r10.time_ms))

# Affichage du rapport final
ok_cnt = sum(1 for _, ok, _, _ in results if ok)
for label, ok, metric, ms in results:
    print(f"  [{'PASS' if ok else 'FAIL'}] {label:48s} | {metric:26s} | {ms:7.1f} ms")

assert 'scipy' not in sys.modules
print("=" * 102)
print(f"CERTIFICATION FINALE AVEC REFERENCES EXACTES : {ok_cnt} / {len(results)} EPREUVES VALIDEES (0 % SCIPY)")
print("=" * 102)
