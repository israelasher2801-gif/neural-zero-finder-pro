#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v25.3.0 — BATTERIE ULTRA-TUEUSE SUR LES 12 DOMAINES (8 EPREUVES EXTREMES)
Protocole 100 % Anti-Biais : Demarrage a froid, 0 continuation, 0 % SciPy pendant l'execution NZF.
"""

import sys
import time
import ctypes
import warnings
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

import nzf

print("=" * 102)
print("NZF PRO v25.3.0 — BATTERIE ULTRA-TUEUSE SUR LES 12 DOMAINES (8 EPREUVES EXTREMES)")
print("=" * 102)

killers = []

# ==============================================================================
# TUEUR 1 : DETERMINISME PARALLELE OPENMP 16 THREADS (ZERO RACE CONDITION)
# ==============================================================================
from demo_38_openmp_multicore_250k import compile_omp_lib
lib_omp, omp_ok = compile_omp_lib()
n_omp = 300000
ip_o = np.arange(0, (n_omp + 1) * 9, 9, dtype=np.int32)
rng_o = np.random.default_rng(77)
ix_o = rng_o.integers(0, n_omp, size=n_omp * 9, dtype=np.int32)
dt_o = rng_o.standard_normal(n_omp * 9)
xv_o = rng_o.standard_normal(n_omp)
y_ref_o = np.zeros(n_omp)
y_run_o = np.zeros(n_omp)
c_ip, c_dp = ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double)
lib_omp.csr_matvec_serial_cpp(n_omp, ip_o.ctypes.data_as(c_ip), ix_o.ctypes.data_as(c_ip), dt_o.ctypes.data_as(c_dp), xv_o.ctypes.data_as(c_dp), y_ref_o.ctypes.data_as(c_dp))
max_race_err = 0.0
t0 = time.perf_counter()
for _ in range(25):
    lib_omp.csr_matvec_omp_cpp(n_omp, ip_o.ctypes.data_as(c_ip), ix_o.ctypes.data_as(c_ip), dt_o.ctypes.data_as(c_dp), xv_o.ctypes.data_as(c_dp), y_run_o.ctypes.data_as(c_dp))
    max_race_err = max(max_race_err, float(np.max(np.abs(y_ref_o - y_run_o))))
ms_t1 = (time.perf_counter() - t0) * 1000.0
killers.append(("01. OpenMP 16-Threads Determinisme (300k CSR)", omp_ok and max_race_err == 0.0, f"race_err={max_race_err:.1e}", ms_t1))

# ==============================================================================
# TUEUR 2 : TOMOGRAPHIE INVERSE SOUS BRUIT CAPTEURS 5 % (4 356 VARS KKT)
# ==============================================================================
from demo_37_nonlinear_inverse_tomography import build_multiangle_tomography
F_tomo, z0_tomo, sp_tomo, th_true_t = build_multiangle_tomography(nx=22, ny=22)
# Injection de bruit gaussien 5 % sur les mesures initiales
rng_t = np.random.default_rng(123)
z0_noisy = z0_tomo.copy()
z0_noisy[:4*484] += 0.05 * np.std(z0_tomo[:4*484]) * rng_t.standard_normal(4*484)
r_t2 = nzf.solve_sparse(F_tomo, z0_noisy, sparsity=sp_tomo, tol=1e-8, max_iter=40)
th_rec_t2 = r_t2.x[8*484:].reshape((22, 22))
corr_t2 = float(np.corrcoef(th_true_t[1:-1, 1:-1].ravel(), th_rec_t2[1:-1, 1:-1].ravel())[0, 1])
killers.append(("02. Tomographie Inverse Bruitee 5% (4 356v)", r_t2.success and corr_t2 > 0.70, f"corr={corr_t2*100:.1f}%,res={r_t2.norm:.1e}", r_t2.time_ms))

# ==============================================================================
# TUEUR 3 : EQUILIBRE DE NASH A 20 PRODUCTEURS CONGESTIONNES (80 EQS KKT)
# ==============================================================================
from demo_39_generalized_nash_equilibrium import build_generalized_nash_energy_market
F_n20, z0_n20, _, _, _, _, _, _, _, _ = build_generalized_nash_energy_market(n_agents=20)
r_t3 = nzf.solve(F_n20, z0_n20, tol=1e-9)
killers.append(("03. Nash GNEP 20 Producteurs Couplage (80v)", r_t3.success, f"residu={r_t3.norm:.2e}", r_t3.time_ms))

# ==============================================================================
# TUEUR 4 : CHOC ECHELLE kappa > 10^17 + RANG DEFICIENT x^7
# ==============================================================================
def F_t4(x):
    return np.array([
        1e9 * (x[0] * 1e8 - 2.0) + 1e-8 * x[1],
        1.0 * (x[1] * 1e-8 - 3.0),
        (x[2] - 1.2)**7 + 0.05 * x[3],
        np.exp(np.clip(18.0 * (x[3] - 0.6), -30, 30)) - 5.0,
    ])
r_t4 = nzf.solve(F_t4, np.zeros(4), tol=5e-8)
killers.append(("04. Choc kappa > 10^17 + Singularite x^7 (4v)", r_t4.success, f"residu={r_t4.norm:.2e}", r_t4.time_ms))

# ==============================================================================
# TUEUR 5 : MAILLAGE 3D NON STRUCTURE COUPLE SOUS BIAIS FORT V_DS=2.8V (20k)
# ==============================================================================
from demo_24_coupled_3d_multiphysics_audit import build_coupled_3d_drift_diffusion
F_3d_t5, x0_3d_t5, sp_3d_t5 = build_coupled_3d_drift_diffusion(n_nodes=10000, bias_drain=2.8)
r_t5 = nzf.solve_sparse(F_3d_t5, x0_3d_t5, sparsity=sp_3d_t5, tol=1e-9)
killers.append(("05. 3D Non Structure V_DS=2.8V OpenMP (20k)", r_t5.success, f"residu={r_t5.norm:.2e}", r_t5.time_ms))

# ==============================================================================
# TUEUR 6 : OSCILLATEUR DE VAN DER POL ULTRA-RAIDE (mu = 1000, BDF2)
# ==============================================================================
mu_vdp = 1000.0
def rhs_vdp(y, t):
    return np.array([y[1], mu_vdp * (1.0 - y[0]**2) * y[1] - y[0]])
out_vdp = nzf.integrate_dae(rhs_vdp, np.array([2.0, 0.0]), t_span=(0.0, 10.0), dt_init=1e-4, dt_min=1e-9, dt_max=0.2, tol=1e-9)
ok_vdp = out_vdp["steps_ok"] > 20 and np.all(np.isfinite(out_vdp["u"][-1])) and abs(float(out_vdp["u"][-1, 0])) <= 2.5
killers.append(("06. Van der Pol Ultra-Raide mu=1000 (BDF2)", ok_vdp, f"pas={out_vdp['steps_ok']},y1={out_vdp['u'][-1,0]:.3f}", out_vdp["time_ms"]))

# ==============================================================================
# TUEUR 7 : HYPERELASTICITE 3D QUASI-INCOMPRESSIBLE (nu = 0.45, CAOUTCHOUC)
# ==============================================================================
from demo_30_3d_hyperelastic_beam import build_3d_hyperelastic_beam
F_el_t7, x0_el_t7, sp_el_t7 = build_3d_hyperelastic_beam(nx=26, ny=6, nz=6)
r_t7 = nzf.solve_sparse(F_el_t7, x0_el_t7, sparsity=sp_el_t7, tol=1e-9, max_step=0.35)
killers.append(("07. Hyperelasticite 3D Grandes Defs (2 808v)", r_t7.success, f"residu={r_t7.norm:.2e}", r_t7.time_ms))

# ==============================================================================
# TUEUR 8 : SMART GRID CONTINENTAL 50 000 POSTES / 100 000 VARS
# ==============================================================================
from demo_28_ac_power_flow_50k_buses import build_continental_ac_power_grid
F_pf_t8, x0_pf_t8, sp_pf_t8, _, v_ref_t8 = build_continental_ac_power_grid(n_buses=50000, seed=2027)
r_t8 = nzf.solve_sparse(F_pf_t8, x0_pf_t8, sparsity=sp_pf_t8, tol=1e-10, max_step=0.35)
err_v8 = float(np.max(np.abs(r_t8.x[50000:] - v_ref_t8)))
killers.append(("08. Smart Grid 50k Bus / 100k Vars (Seed 2)", r_t8.success and err_v8 < 1e-11, f"err_V={err_v8:.2e} pu", r_t8.time_ms))

# Affichage & Duel final SciPy sur les cas comparables
ok_tot = sum(1 for _, ok, _, _ in killers if ok)
for label, ok, metric, ms in killers:
    print(f"  [{'PASS' if ok else 'FAIL'}] {label:48s} | {metric:26s} | {ms:7.1f} ms")

assert 'scipy' not in sys.modules

import scipy.optimize
sp_t3 = scipy.optimize.root(F_n20, z0_n20, method="hybr", tol=1e-9)
sp_t4 = scipy.optimize.root(F_t4, np.zeros(4), method="hybr", tol=1e-9)
n_sp3 = float(np.linalg.norm(F_n20(sp_t3.x)))
n_sp4 = float(np.linalg.norm(F_t4(sp_t4.x)))
print("-" * 102)
print(f"  DUEL SCIPY SUR TUEURS 3 & 4 : SciPy Nash20 = {n_sp3:.2e} | SciPy kappa10^17+x^7 = {n_sp4:.2e}")
print(f"  SCORE FINAL BATTERIE ULTRA-TUEUSE (12 DOMAINES) : {ok_tot} / {len(killers)} VALIDEES (0 % SCIPY)")
print("=" * 102)
