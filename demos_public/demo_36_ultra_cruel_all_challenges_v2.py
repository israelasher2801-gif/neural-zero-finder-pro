#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v25.2.0 — BATTERIE ULTRA-CRUELLE SUR TOUS LES DEFIS (9 EPREUVES RENFORCEES)
Protocole 100 % Anti-Biais : appels directs aux API publiques (0 indice, 0 % SciPy).
"""

import sys
import warnings
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

import nzf
import nzf.native_cpp as nc

print("=" * 102)
print("NZF PRO v25.2.0 — BATTERIE ULTRA-CRUELLE SUR TOUS LES DEFIS (9 EPREUVES RENFORCEES)")
print("=" * 102)

audit = []

# 1. DEFI 1 : Dense pleine n=350, kappa=10^8 (erreur exacte < 1e-7)
n350 = 350
rng = np.random.default_rng(350)
U_q, _ = np.linalg.qr(rng.standard_normal((n350, n350)))
A_350 = (U_q * np.geomspace(1e4, 1e-4, n350)) @ U_q.T
x_ref_1 = np.sin(np.linspace(0.0, 6.0, n350))
b_350 = A_350 @ x_ref_1 + 0.5 * (x_ref_1 ** 3)
r1 = nzf.solve(lambda x: A_350 @ x + 0.5 * (x ** 3) - b_350, np.zeros(n350), tol=1e-8)
err_1 = float(np.max(np.abs(r1.x - x_ref_1)))
audit.append(("01. Defi 1 : Dense Pleine n=350, kappa=10^8", err_1 < 1e-7, f"err_exacte={err_1:.2e}", r1.time_ms))

# 2. DEFI 2 : Contraste de conductivite 10^14 CSR (400 vars, bilan de flux)
n400 = 400
indptr = [0]
indices = []
for i in range(n400):
    cols = [c for c in (i - 1, i, i + 1) if 0 <= c < n400]
    indices.extend(cols)
    indptr.append(len(indices))
sp_400 = (np.array(indptr, dtype=np.int32), np.array(indices, dtype=np.int32))
sigma = np.where(np.arange(n400) < n400 // 2, 1e-7, 1e7)
def F_2(u):
    r = np.zeros(n400)
    r[1:-1] = 0.5 * (sigma[1:-1] + sigma[2:]) * (u[1:-1] - u[2:]) + 0.5 * (sigma[1:-1] + sigma[:-2]) * (u[1:-1] - u[:-2]) + np.sinh(np.clip(8.0 * u[1:-1], -25, 25)) - 1.0
    r[0], r[-1] = u[0] + 1.0, u[-1] - 1.5
    return r
r2 = nzf.solve_sparse(F_2, np.zeros(n400), sparsity=sp_400, tol=5e-9)
audit.append(("02. Defi 2 : Contraste Conductivite 10^14 CSR", r2.success, f"residu={r2.norm:.2e}", r2.time_ms))

# 3. DEFI 3 : Parite stricte C++ (-O3) vs NumPy pur sur grille raide 144x144 (20 736 vars)
side = 144
n_mg = side * side
inv_h2 = float((side + 1) ** 2)
rhs_mg = np.full(n_mg, 15.0)
def F_mg(u):
    U = u.reshape((side, side))
    Up = np.pad(U, 1)
    lap = (4.0 * U - Up[1:-1, 2:] - Up[1:-1, :-2] - Up[2:, 1:-1] - Up[:-2, 1:-1]) * inv_h2
    return (lap + 6.0 * np.sinh(U)).ravel() - rhs_mg
r3_cpp = nzf.solve(F_mg, np.zeros(n_mg), tol=1e-7)
sv_lib, sv_tr = nc._CACHED_LIB, nc._COMPILE_TRIED
nc._CACHED_LIB, nc._COMPILE_TRIED = None, True
r3_np = nzf.solve(F_mg, np.zeros(n_mg), tol=1e-7)
nc._CACHED_LIB, nc._COMPILE_TRIED = sv_lib, sv_tr
diff_cpp_np = float(np.max(np.abs(r3_cpp.x - r3_np.x)))
audit.append(("03. Defi 3 : Parite C++ (-O3) vs NumPy (20.7k)", r3_cpp.success and diff_cpp_np < 1e-11, f"ecart={diff_cpp_np:.2e}", r3_cpp.time_ms))

# 4. DEFI 4 : Maillage 3D Non Structure Couple sous polarisation extreme V_DS = 3.5V (20 000 vars)
from demo_24_coupled_3d_multiphysics_audit import build_coupled_3d_drift_diffusion
F_3d, x0_3d, sp_3d = build_coupled_3d_drift_diffusion(n_nodes=10000, bias_drain=3.5)
r4 = nzf.solve_sparse(F_3d, x0_3d, sparsity=sp_3d, tol=1e-9)
audit.append(("04. Defi 4 : 3D Non Structure V_DS=3.5V (20k)", r4.success, f"residu={r4.norm:.2e}", r4.time_ms))

# 5. DEFI 5 : Transitoire DAE double choc SEE + recombinaison n^4
def rhs_see4(u, t):
    p1 = 3e13 * np.exp(-((t - 3e-12) / 5e-13)**2)
    p2 = 4e13 * np.exp(-((t - 15e-12) / 5e-13)**2)
    return -2e11 * (u - 1.0) - 5e7 * (u**4 - 1.0) + np.array([p1, p2])
out5 = nzf.integrate_dae(rhs_see4, np.ones(2), t_span=(0.0, 90e-12), dt_init=1e-13, dt_max=2e-12, tol=1e-9)
err_eq5 = float(np.max(np.abs(out5["u"][-1] - 1.0)))
audit.append(("05. Defi 5 : DAE Double Choc SEE + Auger n^4", err_eq5 < 1e-4, f"relax={err_eq5:.2e}", out5["time_ms"]))

# 6. DEFI 6 : Smart Grid 50 000 postes / 100 000 vars (contingence critique)
from demo_28_ac_power_flow_50k_buses import build_continental_ac_power_grid
F_pf, x0_pf, sp_pf, _, v_ref = build_continental_ac_power_grid(n_buses=50000, seed=99)
r6 = nzf.solve_sparse(F_pf, x0_pf, sparsity=sp_pf, tol=1e-10, max_step=0.35)
err_v6 = float(np.max(np.abs(r6.x[50000:] - v_ref)))
audit.append(("06. Defi 6 : Smart Grid 50k Bus (100k vars)", r6.success and err_v6 < 1e-11, f"err_V={err_v6:.2e} pu", r6.time_ms))

# 7. DEFI 7 : Navier-Stokes Incompressible pousse a Re = 2500 (8 450 vars)
from demo_29_navier_stokes_cavity_re1000 import build_navier_stokes_cavity
F_ns, x0_ns, sp_ns = build_navier_stokes_cavity(nx=65, ny=65, Re=2500.0)
r7 = nzf.solve_sparse(F_ns, x0_ns, sparsity=sp_ns, tol=1e-9, max_iter=45)
psi7 = r7.x[:65*65].reshape((65, 65))
audit.append(("07. Defi 7 : Navier-Stokes Haut Reynolds Re=2500", r7.success and float(np.min(psi7)) < -0.03, f"psi_min={float(np.min(psi7)):.4f}", r7.time_ms))

# 8. DEFI 8 : Hyperelasticite 3D Grandes Deformations sous charge doublee
from demo_30_3d_hyperelastic_beam import build_3d_hyperelastic_beam
F_el, x0_el, sp_el = build_3d_hyperelastic_beam(nx=26, ny=6, nz=6)
r8 = nzf.solve_sparse(F_el, x0_el, sparsity=sp_el, tol=1e-9, max_step=0.35)
audit.append(("08. Defi 8 : Hyperelasticite 3D (2 808 DDL)", r8.success, f"residu={r8.norm:.2e}", r8.time_ms))

# 9. DEFI 9 : Optimisation KKT Degeneree (40 contraintes actives + LICQ defaillante)
from demo_35_abyssal_torture_suite import make_abyssal_17
_, F_kkt17, z0_17 = make_abyssal_17()
r9 = nzf.solve(F_kkt17, z0_17, tol=1e-9)
audit.append(("09. Defi 9 : KKT Degenere LICQ 42 Vars", r9.success, f"residu={r9.norm:.2e}", r9.time_ms))

ok_all = sum(1 for _, ok, _, _ in audit if ok)
for label, ok, metric, ms in audit:
    print(f"  [{'PASS' if ok else 'FAIL'}] {label:48s} | {metric:24s} | {ms:7.1f} ms")

assert 'scipy' not in sys.modules
print("=" * 102)
print(f"SCORE FINAL BATTERIE ULTRA-CRUELLE (TOUS LES DEFIS) : {ok_all} / {len(audit)} VALIDEES (0 % SCIPY)")
print("=" * 102)
